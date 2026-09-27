"""Real host forward / sampling boundary over two CPU Gloo ranks."""

import contextlib
from isoexec.ops.table import OpTable as ImplementationTable
import copy
from dataclasses import replace
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
from types import SimpleNamespace as NS

import torch

#: A dense, attention-only, two-row model: the shape ``sequence_parallel._model_refusal`` admits.
#: Built from the shipped tiny config with the hybrid interval collapsed to every-row-full and the
#: MTP row dropped, so it is the FLEET's own importer and the fleet's own components -- not a model
#: assembled in a test file to have the properties the test wants.
def _hf(kv_heads: int) -> dict:
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF

    hf = copy.deepcopy(TINY_DENSE_HF)
    hf["text_config"].update(
        full_attention_interval=1,
        num_hidden_layers=2,
        mtp_num_hidden_layers=0,
        num_key_value_heads=kv_heads,
    )
    return hf


def _worker(rank, port, directory):
    import torch.distributed as dist

    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.models.qwen3_5_35b_a3b import Model
    from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
    from isoexec.nn import inventory
    from isoexec.ops import _dispatch
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.tests.test_seq_parallel_cpu import _install_cpu_shims, _install_fake_pik_linear
    from isoexec.runtimes import parallel as parallel
    from isoexec.runtimes.engine_surface import engine_surface
    from isoexec.runtimes.vllm.sequence_parallel import EngineSequenceParallel
    from isoexec.runtimes.vllm.wrapper import ENGINE_PROVIDER, UnifiedModelVLLMWrapper
    from isoexec.schema import Axis, Placement

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    _install_fake_pik_linear(_install_cpu_shims())
    tp_tree._reduction_plan = lambda _: object()
    torch.cuda.is_current_stream_capturing = lambda: False
    # The tiny geometry has no sm90 kernel and this file runs the forward on a CPU, so the
    # arithmetic underneath the layout is the reference composition. The ONE exception is the
    # row-parallel reduction: ``_seams.row_parallel`` REFUSES a sequence-parallel reduce-scatter on
    # a host that serves collectives from the reference table, because there is no plain-torch
    # reduce-scatter to fall back to and recording pik's id from one would be a false-equal. This
    # worker supplies the missing kernels instead -- ``_install_fake_pik_linear`` above is a
    # plain-matmul twin of pik's two folds over the REAL fixed trees -- and says so by answering
    # the arch-selection call for that op alone. Same stand-in the Stack arm of this file used
    # before the port, at the one seam that needs it.
    _dispatch.ARCH = NON_ACCELERATOR_ARCH
    class CpuLayoutTable(ImplementationTable):
        """Use reference arithmetic with the explicitly installed CPU collective shims."""

        def bind(self, op, **kwargs):
            return ImplementationTable(mode="reference").bind(op, **kwargs)

        def require_production(self, op, *, site):
            if op != "collectives.row_parallel":
                raise AssertionError(f"unexpected simulated production operation: {site}: {op}")

    table = CpuLayoutTable()
    one, tp = Axis(1, 0), Axis(2, rank, dist.group.WORLD)
    placement = Placement(tp=tp, ep=one, dp=one, pp=one, etp=tp, cp=one, side="engine", leaves=8)
    records = []
    try:
        # KV1 exercises engine-side head replication below the TP degree; KV2 is ordinary TP.
        for kv_heads in (1, 2):
            cfg = import_hf(_hf(kv_heads))
            models = []
            for enabled in (False, True):
                live = replace(placement, sp=enabled)
                model = Model(cfg)
                parallel.shard_component(model, live, device="cpu", weights=None, op_table=table)
                # Replicated parameters (notably norms and a below-TP KV head) must agree.
                # Equal local shards are a valid repeated-block global model.
                torch.manual_seed(173)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.uniform_(-0.25, 0.25)
                host = UnifiedModelVLLMWrapper.__new__(UnifiedModelVLLMWrapper)
                torch.nn.Module.__init__(host)
                host.core_model = model
                # The engine reaches its logical model through the tier surface, and fills the
                # three slots ``isoexec.nn`` leaves it: each row's cache-bearing core and the
                # head's two scoring stages. The core here is the family's own varlen one rather
                # than a paged kernel -- this file runs a forward on a CPU and compares its bits
                # against itself, so what the core reads its keys from is not the subject.
                surface = engine_surface(model, inventory=inventory(model), snapshot=None)
                for row in surface.rows:
                    row.attach_core(row.block.mixer._op_table.bind("attention.core.gqa", site=f"{row.ns}.mixer.core"))
                # At TP>1 the vocabulary is column-split, but this rank's head holds its own shard
                # and the wrapper's ``compute_logits`` gathers before it trims, exactly as in
                # production; the normalizer's group is the same one the wrapper hands over.
                surface.attach_head_stages(provider=ENGINE_PROVIDER, group=placement.tp.group)
                host.surface = surface
                host.placement = live
                host.engine_sp = enabled
                host.stage_rows = None
                host.is_last_stage = True
                host._isoexec_checks = NS(weight_version="cpu-v1")
                if enabled:
                    host._engine_sp_layout = EngineSequenceParallel(live)
                models.append(host)
            trace = io.StringIO()
            cases = [
                (actual, phase, exact_metadata)
                for exact_metadata in (False, True)
                for actual, phase in ((1, "decode"), (3, "prefill"), (6, "prefill"), (3, "decode"))
            ]
            for actual, phase, exact_metadata in cases:
                padded = (actual + 1) // 2 * 2
                torch.manual_seed(42 + actual)
                hidden = torch.randn(padded, cfg.hidden).to(torch.bfloat16)
                if exact_metadata:
                    # Native metadata ends at ACTUAL tokens, even though the runner pads model inputs.
                    # Poison unused rows to catch any accidental cross-row dependence.
                    hidden[actual:] = float("nan")
                metadata_tokens = actual if exact_metadata else padded
                positions = torch.arange(padded)
                metadata = NS(
                    query_start_loc=(
                        torch.arange(metadata_tokens + 1) if phase == "decode" else torch.tensor([0, metadata_tokens])
                    ),
                    max_query_len=1 if phase == "decode" else metadata_tokens,
                    max_seq_len=metadata_tokens,
                    num_actual_tokens=actual,
                )
                results = []
                for host in models:
                    host._step_metadata = lambda: metadata
                    host._isoexec_checks.weight_version = "cpu-v2" if exact_metadata else "cpu-v1"
                    with torch.inference_mode(), contextlib.redirect_stdout(trace):
                        out = host.forward(positions=positions, inputs_embeds=hidden)
                        # vLLM selects global rows BEFORE calling the host head. Reorder as well.
                        selected = torch.tensor([actual - 1, 0] if actual > 1 else [0])
                        logits = host.compute_logits(out[selected])
                    results.append((out, logits))
                assert results[0][0].shape == results[1][0].shape == hidden.shape
                compared = actual if exact_metadata else padded
                assert torch.isfinite(results[1][0][:actual]).all()
                assert torch.equal(
                    results[0][0][:compared].view(torch.uint8), results[1][0][:compared].view(torch.uint8)
                )
                assert results[1][1].shape == (len(selected), cfg.vocab), "head must not gather token rows twice"
                assert torch.isfinite(results[1][1]).all()
                assert torch.equal(results[0][1].view(torch.uint8), results[1][1].view(torch.uint8))
                # The observation is a HOOK the layout installs and removes; a hook left behind
                # would fire on every later forward and grow the note list without bound.
                for block in models[1].core_model.lm.layers:
                    assert not block.pre_attn_norm._forward_hooks
                    assert not block.pre_mlp_norm._forward_hooks
            notes = [
                json.loads(line.split("] ", 1)[1])
                for line in trace.getvalue().splitlines()
                if line.startswith("[ISOEXEC-ENGINE-SP]")
            ]
            assert {note["phase"] for note in notes} == {"prefill", "decode"}
            assert {note["weight_version"] for note in notes} == {"cpu-v1", "cpu-v2"}
            for note in notes:
                chunk = note["padded_tokens"] // 2
                assert note["chunk"] == [rank * chunk, (rank + 1) * chunk]
                assert len(note["norms"]) == 4
                assert all(item["tokens"] == chunk for item in note["norms"])
            records.append({"kv_heads": kv_heads, "cases": 8, "bit_mismatches": 0, "notes": notes})
        Path(directory, f"rank{rank}.json").write_text(json.dumps(records))
    finally:
        dist.destroy_process_group()


def test_engine_sp_reconstructs_full_hidden_before_sample_selection(tmp_path):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_worker, args=(rank, port, str(tmp_path))) for rank in range(2)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=120)
        assert [process.exitcode for process in processes] == [0, 0]
        for rank in range(2):
            reports = json.loads((tmp_path / f"rank{rank}.json").read_text())
            assert [report["kv_heads"] for report in reports] == [1, 2]
            assert all(report["cases"] == 8 and report["bit_mismatches"] == 0 for report in reports)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
