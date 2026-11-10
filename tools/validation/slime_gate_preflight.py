"""CPU preflight for the slime gate: versions, every external call's signature, and slime's own launch path.

Run inside the gate venv from the slime checkout:
``python slime_gate_preflight.py SPEC.json`` with ``{"slime_args": [...]}``. Prints ``PREFLIGHT=<json>`` and exits
nonzero if any check failed. Nothing here needs a GPU; anything that does is left to the GPU run.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import traceback
from importlib import import_module, metadata

# The registry reads this at its first import; slime's train.py is a top-level script of the cwd checkout.
os.environ.setdefault("SGLANG_EXTERNAL_MODEL_PACKAGE", "isoexec.runtimes.sglang")
sys.path.insert(0, os.getcwd())

RESULTS: dict[str, str] = {}

# Exact pins the gate image must hold (torch/triton/flashinfer from IsoExec's environment; SGLang's own pins).
VERSIONS = {"torch": "2.14.", "triton": "3.8.", "sglang": "0.5.23", "sglang-kernel": "0.4.10",
            "transformers": "5.22.0", "flashinfer-python": "0.7.2", "megatron-core": "0.20.0", "ray": "2.57."}


def check(name):
    def wrap(fn):
        try:
            detail = fn()
            RESULTS[name] = "ok" if detail is None else f"ok: {detail}"
        except Exception as error:  # noqa: BLE001 -- every failure is reported, the run stops after all checks
            if "CUDA driver is a stub library" in str(error):
                # The CPU preflight's loader stub: the path reached a CUDA call. The GPU run repeats every
                # check with a driver before training, so this one is decided there.
                RESULTS[name] = f"needs GPU: {type(error).__name__}\n{traceback.format_exc()}"
            else:
                RESULTS[name] = f"FAIL {type(error).__name__}: {error}\n{traceback.format_exc()}"
        return fn
    return wrap


def bind(fn, *args, **kwargs):
    """Raise unless ``fn`` accepts exactly this call shape (the mistake a GPU run would hit late)."""
    inspect.signature(fn).bind(*args, **kwargs)


def has(obj, *names):
    missing = [name for name in names if not hasattr(obj, name)]
    if missing:
        raise AttributeError(f"{obj!r} lacks {missing}")


def source_contains(fn, *needles):
    text = inspect.getsource(fn)
    missing = [needle for needle in needles if needle not in text]
    if missing:
        raise AssertionError(f"{fn.__qualname__} no longer contains {missing}")


@check("versions")
def _versions():
    found = {}
    for name, prefix in VERSIONS.items():
        version = metadata.version(name)
        found[name] = version
        if not version.startswith(prefix):
            raise AssertionError(f"{name}=={version}, expected {prefix}*")
    return found


@check("sglang.registry_finds_entry")
def _registry():
    registry = import_module("sglang.srt.models.registry")
    classes = registry.import_model_classes("isoexec.runtimes.sglang", strict=True)
    from isoexec.runtimes.sglang.entry import NATIVE_ARCH, SglangModel

    if classes.get(NATIVE_ARCH) is not SglangModel:
        raise AssertionError(f"registry maps {NATIVE_ARCH} to {classes.get(NATIVE_ARCH)}")


@check("sglang.model_construction_surface")
def _construction():
    from sglang.srt.distributed import parallel_state
    from sglang.srt.distributed.utils import get_pp_indices
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_loader import loader

    has(parallel_state, "get_attn_tp_group", "get_world_group", "get_dcp_group", "get_pp_group")
    bind(get_pp_indices, 24, 0, 1)
    bind(RadixAttention.__init__, None, 8, 256, 0.0625, 2, layer_id=3, prefix="body.layers.3.attn.core")
    source_contains(loader._initialize_model, '"config": model_config.hf_config', '"quant_config": quant_config')


@check("sglang.forward_surface")
def _forward():
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, KVWriteLoc, MHATokenToKVPool
    from sglang.srt.model_executor import forward_context
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
    from sglang.srt.runtime_context import get_parallel

    del get_parallel
    has(forward_context, "get_attn_backend")
    has(KVWriteLoc, "for_batch")
    bind(KVWriteLoc, "loc", physical=True)
    for pool in (MHATokenToKVPool, HybridLinearKVPool):
        bind(pool.set_kv_buffer, None, "layer", "loc", "k", "v", dcp_kv_mask=None)
    fields = set(getattr(ForwardBatch, "__dataclass_fields__", {})) or set(dir(ForwardBatch))
    needed = {"forward_mode", "batch_size", "input_ids", "req_pool_indices", "req_pool_indices_cpu", "seq_lens",
              "seq_lens_cpu", "extend_seq_lens_cpu", "extend_prefix_lens_cpu", "out_cache_loc",
              "out_cache_loc_is_physical", "positions"}
    if needed - fields:
        raise AttributeError(f"ForwardBatch lacks {sorted(needed - fields)}")
    PPProxyTensors({"hidden_states": None})


@check("sglang.logits_processor_surface")
def _logits():
    from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput

    bind(LogitsProcessor.__init__, None, "config", skip_all_gather=True)
    bind(LogitsProcessor._compute_lm_head, None, "hidden", "lm_head", None, out=None)
    bind(LogitsProcessor.forward, None, "input_ids", "hidden", "lm_head", "forward_batch")
    if "customized_info" not in LogitsProcessorOutput.__dataclass_fields__:
        raise AttributeError("LogitsProcessorOutput has no customized_info")


@check("sglang.weight_session_surface")
def _session():
    from sglang.srt.managers import io_struct
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.model_executor.model_runner_components import weight_exporter

    has(SchedulerWeightUpdaterManager, "begin_weight_update", "end_weight_update", "_select_runners")
    from sglang.srt.model_executor.model_runner import ModelRunner

    bind(ModelRunner.sample, None, "logits_output", "forward_batch")
    tp_worker = inspect.getsource(import_module("sglang.srt.managers.tp_worker"))
    if "model_runner.sample(" not in tp_worker and ".sample(" not in tp_worker:
        raise AssertionError("tp_worker no longer samples through ModelRunner.sample")
    io_struct.BeginWeightUpdateReqOutput(success=False, message="x")
    io_struct.EndWeightUpdateReqOutput(success=False, message="x")
    io_struct.UpdateWeightVersionReqInput(new_version="1")
    io_struct.GetWeightsByNameReqInput(name="n", truncate_size=1)
    source_contains(weight_exporter.WeightExporter.get_weights_by_name, "get_weights_by_name(", "tp_size=")
    http = import_module("sglang.srt.entrypoints.http_server")
    routes = {route.path for route in http.app.routes}
    missing = {"/begin_weight_update", "/end_weight_update", "/update_weight_version", "/model_info",
               "/get_weights_by_name", "/update_weights_from_tensor", "/pause_generation",
               "/continue_generation", "/flush_cache"} - routes
    if missing:
        raise AssertionError(f"SGLang HTTP routes missing: {sorted(missing)}")


@check("sglang.cp_surface")
def _cp():
    from sglang.srt.layers.cp import base, utils

    has(utils, "cp_materialize_global_token_order")
    has(base, "get_cp_strategy")
    eager = import_module("sglang.srt.model_executor.runner.eager_runner")
    source_contains(eager.EagerRunner._execute_extend_cp if hasattr(eager, "EagerRunner") else
                    next(obj for obj in vars(eager).values() if hasattr(obj, "_execute_extend_cp"))._execute_extend_cp,
                    "prepare_cp_inputs", "model.model(", "model.logits_processor(", "model.lm_head")


@check("isoexec.kernel_surfaces")
def _isoexec():
    from isoexec.integrations.full_distribution import decode_full_rows, pack_full_row
    from isoexec.ops.gdn.shared.gdn_recurrent_state import RecurrentGDN
    from isoexec.runtimes.megatron import factory
    from isoexec.runtimes.trainer_installs import compute_full_logprobs_for_check, compute_full_logprobs_for_check_shard

    import numpy as np

    row = np.arange(5, dtype="<f4")
    if decode_full_rows([pack_full_row(row)])[0].tobytes() != row.tobytes():
        raise AssertionError("full-row codec changed bits")
    bind(RecurrentGDN.__init__, None, capacity=5, slot_map_hint=5, on_alloc=None, conv_weight=None, conv_bias=None,
         A_log=None, dt_bias=None, num_k_heads=1, head_k_dim=128, num_v_heads=1, head_v_dim=128, activation="silu",
         dtype=None, device="cpu")
    bind(RecurrentGDN.prefill, None, "slots", [1], "x", "a", "b", [0, 1], has_initial_state=[False],
         conv_metadata=None, prefill_query_start_loc=None)
    bind(RecurrentGDN.decode, None, "slots", "x", "a", "b")
    bind(compute_full_logprobs_for_check, "logits", 1.0)
    bind(compute_full_logprobs_for_check_shard, "logits", 1.0, vocab_start_index=0, vocab_end_index=1, group=None)
    if "model_cls" not in inspect.signature(factory.build_model).parameters:
        raise AttributeError("build_model has no model_cls")
    integration = inspect.getsource(import_module("isoexec.ops.logprobs.logprobs_sm90.integration"))
    if "def full_logprobs(logits, *, src_dtype=None, reference=None, temperature=None)" not in integration:
        raise AssertionError("ops.logprobs full_logprobs signature changed")
    gqa = inspect.getsource(import_module("isoexec.ops.attention.gqa_sm90.integration"))
    for needle in ("def paged_core(q, k_cache, v_cache, *, cu_seqlens_q, seqused_k, block_table", "PAGED_IMPL"):
        if needle not in gqa:
            raise AssertionError(f"gqa_sm90 integration lacks {needle!r}")


@check("slime.host_surfaces")
def _slime():
    import train as slime_train
    from slime.backends.megatron_utils import actor, loss, model
    from slime.backends.megatron_utils.data import get_data_iterator
    from slime.backends.megatron_utils.update_weight import create_weight_updater
    from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
    from slime.backends.sglang_utils.sglang_engine import SGLangEngine

    from isoexec.integrations.slime.actor import IsoExecMegatronTrainRayActor

    del get_data_iterator, named_params_and_buffers
    bind(slime_train.main, "args", "plan", actor_cls=IsoExecMegatronTrainRayActor)
    for name in ("initialize_model_and_optimizer", "create_weight_updater", "before_optimizer_step",
                 "after_optimizer_step", "compute_log_prob", "train_actor", "train", "update_weights"):
        if not callable(getattr(actor.MegatronTrainRayActor, name, None)):
            raise AttributeError(f"MegatronTrainRayActor.{name} is missing")
    bind(actor.MegatronTrainRayActor.compute_log_prob, None, "it", [1], store_prefix="", use_rollout_top_p_replay=True)
    bind(model.forward_only, "f", "args", "model", "it", [1], store_prefix="", use_rollout_top_p_replay=True)
    bind(model.get_optimizer_param_scheduler, "args", "optimizer")
    bind(loss.get_log_probs_and_entropy, "logits", args=None, unconcat_tokens=[], total_lengths=[],
         response_lengths=[], with_entropy=False)
    bind(create_weight_updater, "args", "model", lambda: {}, model_name="m", quantization_config=None,
         weight_source=None)
    has(SGLangEngine, "begin_weight_update", "end_weight_update", "update_weight_version", "get_weights_by_name",
        "get_weight_version")


@check("megatron.surfaces")
def _megatron():
    from megatron.core.process_groups_config import ProcessGroupCollection

    has(ProcessGroupCollection, "use_mpu_process_groups")


def _init_tokenizer(model_path: str, settings: dict) -> str:
    """Exercise the HTTP process's real tokenizer initialization without spawning a scheduler."""
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.parser.template_detection import resolve_auto_parsers
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import publish, restore_context, snapshot_context
    from sglang.srt.server_args import ServerArgs

    previous = snapshot_context()
    try:
        server = ServerArgs(model_path=model_path, tokenizer_path=model_path, device="cuda",
                            trust_remote_code=True, **settings)
        server.resolve_once()
        load_plugins()
        server.check_server_args()
        resolve_auto_parsers(server)
        publish(server, role="tokenizer")
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.server_args = server
        manager.init_model_config()
        manager.init_tokenizer_and_processor()
        return type(manager.tokenizer).__name__
    finally:
        restore_context(previous)


def _launch(slime_args: list[str]):
    """slime's own parse, IsoExec's prepare, and slime's ServerArgs construction for engine rank 0."""
    from slime.backends.sglang_utils import sglang_engine
    from slime.utils.arguments import parse_args

    from isoexec.integrations.slime.config import add_arguments, prepare_args

    import torch

    if not torch.cuda.is_available():
        # Megatron's validate_args reads the device arch for some layouts (TP with SP); the gate runs on H100.
        from megatron.training import arguments as megatron_arguments
        from megatron.training.utils import common_utils

        common_utils.get_device_arch_version = megatron_arguments.get_device_arch_version = lambda: 9
    sys.argv = ["train.py", *slime_args]
    args, _ = parse_args(add_arguments, return_restore_plan=True)
    prepare_args(args)
    for name in ("json_model_override_args", "disable_radix_cache", "chunked_prefill_size", "max_running_requests",
                 "cuda_graph_backend_decode", "cuda_graph_max_bs_decode", "page_size", "attention_backend"):
        if not hasattr(args, f"sglang_{name}"):
            raise AttributeError(f"slime has no sglang_{name}")
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig

    from isoexec.integrations.slime.megatron import _dataclass_kwargs

    DistributedDataParallelConfig(**_dataclass_kwargs(DistributedDataParallelConfig, args,
                                                      grad_reduce_in_fp32="accumulate_allreduce_grads_in_fp32",
                                                      check_for_nan_in_grad="check_for_nan_in_loss_and_grad",
                                                      bucket_size="ddp_bucket_size"))
    OptimizerConfig(**_dataclass_kwargs(OptimizerConfig, args))
    from sglang.srt.server_args import ServerArgs

    from isoexec.runtimes.sglang.registration import server_settings

    fields = set(ServerArgs.__struct_fields__)
    ours = server_settings({"package": args.isoexec["source"]["package"]}, args.isoexec["raw_config"],
                           max_running_requests=int(args.sglang_max_running_requests), capture_max_tokens=16)
    unknown = sorted(set(ours) - fields)
    if unknown:
        raise AttributeError(f"server_settings writes fields ServerArgs lacks: {unknown}")
    tokenizer = _init_tokenizer(args.hf_checkpoint, ours)
    if not torch.cuda.is_available():
        # slime resolves its accelerator inside _compute_server_args; the GPU run takes this step.
        return {"server_args": "fields checked; construction needs a GPU", "tokenizer": tokenizer,
                "isoexec_keys": sorted(args.isoexec)}
    kwargs, _ = sglang_engine._compute_server_args(args, 0, "127.0.0.1:29500", 29501, "127.0.0.1", 30000,
                                                   base_gpu_id=0)
    if kwargs["json_model_override_args"] != args.sglang_json_model_override_args:
        raise AssertionError("slime did not carry the IsoExec model override into ServerArgs")
    unknown = sorted(set(kwargs) - fields)
    if unknown:
        raise AttributeError(f"ServerArgs has no fields {unknown}")
    try:
        ServerArgs(**kwargs)
        constructed = "constructed"
    except Exception as error:  # noqa: BLE001 -- resolution may probe CUDA; report, decide by message
        if "cuda" not in str(error).lower() and "gpu" not in str(error).lower():
            raise
        constructed = f"needs a GPU to resolve ({type(error).__name__})"
    return {"server_args": constructed, "tokenizer": tokenizer, "isoexec_keys": sorted(args.isoexec),
            "rollout_env": sorted(args.rollout_env_vars)}


def main() -> None:
    from pathlib import Path

    spec = json.loads(Path(sys.argv[1]).read_text())
    check("slime.launch_path")(lambda: _launch(spec["slime_args"]))
    print("PREFLIGHT=" + json.dumps(RESULTS, sort_keys=True))
    failed = sorted(name for name, value in RESULTS.items() if value.startswith("FAIL"))
    for name in failed:
        print(f"--- {name}\n{RESULTS[name]}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
