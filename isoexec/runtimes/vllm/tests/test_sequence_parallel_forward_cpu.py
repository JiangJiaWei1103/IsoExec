"""Real host forward / sampling boundary over two CPU Gloo ranks.

The model/block/normalization code and byte collectives are real. Only CUDA's
leaf GEMM and fixed-tree launch are replaced by the existing CPU test twins.
This proves layout and call-path correctness, not H100 kernel bit equivalence.
"""

import contextlib
from dataclasses import replace
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
from types import SimpleNamespace as NS

import torch


def _worker(rank, port, directory):
    import torch.distributed as dist

    from isoexec.ops.collectives.tests.test_seq_parallel_cpu import _install_cpu_shims, _install_fake_pik_linear
    from isoexec.runtimes import parallel as parallel
    from isoexec.runtimes.tests.test_shard_names_cpu import _meta
    from isoexec.runtimes.vllm.sequence_parallel import EngineSequenceParallel
    from isoexec.runtimes.vllm.tests.test_refusals_cpu import CFG_ATTENTION_ONLY
    from isoexec.runtimes.vllm.wrapper import UnifiedModelVLLMWrapper
    from isoexec.schema import Axis, Placement

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    _install_fake_pik_linear(_install_cpu_shims())
    parallel._reduction_plan = lambda _: object()
    torch.cuda.is_current_stream_capturing = lambda: False
    one, tp = Axis(1, 0), Axis(2, rank, dist.group.WORLD)
    placement = Placement(tp=tp, ep=one, dp=one, pp=one, etp=tp, cp=one, side="engine", leaves=8)
    records = []
    try:
        # KV1 exercises engine-side head replication below the TP degree; KV2 is ordinary TP.
        for kv_heads in (1, 2):
            mixer, mlp = CFG_ATTENTION_ONLY.layers[0]
            cfg = replace(CFG_ATTENTION_ONLY, layers=((replace(mixer, num_kv_heads=kv_heads), mlp),) * 2)
            models = []
            for enabled in (False, True):
                live = replace(placement, sp=enabled)
                model = parallel.materialize(parallel.shard_meta(_meta(cfg), live), "cpu")
                # Replicated parameters (notably norms and a below-TP KV head) must agree.
                # Equal local shards are a valid repeated-block global model.
                torch.manual_seed(173)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.uniform_(-0.25, 0.25)
                host = UnifiedModelVLLMWrapper.__new__(UnifiedModelVLLMWrapper)
                torch.nn.Module.__init__(host)
                host.core_model = model
                host.placement = live
                host.engine_sp = enabled
                host.stage_rows = None
                host.is_last_stage = True
                host._isoexec_checks = NS(weight_version="cpu-v1")
                if enabled:
                    host._engine_sp_layout = EngineSequenceParallel(live)
                models.append(host)
            trace = io.StringIO()
            for actual, phase in ((1, "decode"), (3, "prefill"), (6, "prefill"), (3, "decode")):
                padded = (actual + 1) // 2 * 2
                torch.manual_seed(42 + actual)
                hidden = torch.randn(padded, cfg.hidden).to(torch.bfloat16)
                positions = torch.arange(padded)
                metadata = NS(
                    query_start_loc=(torch.arange(padded + 1) if phase == "decode" else torch.tensor([0, padded])),
                    max_query_len=1 if phase == "decode" else padded,
                    max_seq_len=padded,
                    num_actual_tokens=actual,
                )
                results = []
                for host in models:
                    host._step_metadata = lambda: metadata
                    with torch.inference_mode(), contextlib.redirect_stdout(trace):
                        out = host.forward(positions=positions, inputs_embeds=hidden)
                        # vLLM selects global rows BEFORE calling the host head. Reorder as well.
                        selected = torch.tensor([actual - 1, 0] if actual > 1 else [0])
                        logits = host.compute_logits(out[selected])
                    results.append((out, logits))
                assert results[0][0].shape == results[1][0].shape == hidden.shape
                assert torch.equal(results[0][0].view(torch.uint8), results[1][0].view(torch.uint8))
                assert results[1][1].shape == (len(selected), cfg.vocab), "head must not gather token rows twice"
                assert torch.equal(results[0][1].view(torch.uint8), results[1][1].view(torch.uint8))
                assert all(block.trace is None for block in models[1].core_model.lm.layers)
            notes = [
                json.loads(line.split("] ", 1)[1])
                for line in trace.getvalue().splitlines()
                if line.startswith("[ISOEXEC-ENGINE-SP]")
            ]
            assert {note["phase"] for note in notes} == {"prefill", "decode"}
            for note in notes:
                chunk = note["padded_tokens"] // 2
                assert note["chunk"] == [rank * chunk, (rank + 1) * chunk]
                assert len(note["norms"]) == 4
                assert all(item["tokens"] == chunk for item in note["norms"])
            records.append({"kv_heads": kv_heads, "cases": 4, "bit_mismatches": 0, "notes": notes})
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
            process.join(timeout=60)
        assert [process.exitcode for process in processes] == [0, 0]
        for rank in range(2):
            reports = json.loads((tmp_path / f"rank{rank}.json").read_text())
            assert [report["kv_heads"] for report in reports] == [1, 2]
            assert all(report["cases"] == 4 and report["bit_mismatches"] == 0 for report in reports)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
