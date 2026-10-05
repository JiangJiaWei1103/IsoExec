"""Compat INVENTORY of the Megatron-core surface the unified-model host binds (design 04 section 3
items 8-9, ruling A26).

The host runs at STAGE-MODULE altitude (A38): mcore's schedules / DDP / distributed optimizer /
dist-checkpointing run ABOVE ``IsoExecModel``; nothing of mcore runs inside it. The
version-specific surface is therefore (a) the stage-module ABI symbols, (b) the two PP-slicing free
functions, (c) the DDP / optimizer / finalize entry points, and (d) the pinned config-field table the
loop writes into and the schedules read from. A26 kills the Megatron host if (a)-(c) exceed
``A26_CEILING`` symbols; ``count_symbols()`` is what the test asserts.

Counting rule (recorded so the number is reproducible): one entry per importable mcore NAME the
host code (``host.py`` / ``checkpoint.py``) imports or subclasses. The pinned
config-field table is a separate table (its fields are asserted to EXIST on the installed
``TransformerConfig``). Two related dependencies are listed but NOT counted, with the reason:
``get_forward_backward_func`` (the schedule entry point is owned by the SkyRL worker /
``MegatronModelWrapper``, which binds it today; the M6 gate drives it) and
``model_parallel_cuda_manual_seed`` (the RNG tracker is initialized by the host PROCESS -- the worker
does this at init -- not by the stage module; the module only asserts it is initialized).

This module imports nothing from mcore at import time (A20); ``resolve_inventory()`` imports lazily.
"""

from __future__ import annotations

import dataclasses
import base64
import hashlib
import importlib
from importlib import metadata
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from packaging.version import Version

# The source's public API release and installed artifact build are distinct.
# package_info adds a local Git version only inside a checkout, not a wheel.
MCORE_VERSION_VERIFIED = "0.20.0"
MCORE_DISTRIBUTION_VERIFIED = "0.20.0+b3393bbb0"
A26_CEILING = 15


@dataclass(frozen=True)
class CompatSymbol:
    name: str  # attribute name
    module: str  # importable module path
    role: str  # which part of the surface it belongs to
    counted: bool = True
    why_not_counted: str = ""


INVENTORY: tuple[CompatSymbol, ...] = (
    # (a) the stage-module ABI
    CompatSymbol("MegatronModule", "megatron.core.transformer.module", "abi: base class (config attr)"),
    CompatSymbol("TransformerConfig", "megatron.core.transformer.transformer_config", "abi: the mutable config"),
    CompatSymbol("ModelType", "megatron.core.enums", "abi: model_type = encoder_or_decoder"),
    CompatSymbol("make_viewless_tensor", "megatron.core.utils", "abi: viewless stage output"),
    CompatSymbol("ShardedTensor", "megatron.core.dist_checkpointing.mapping", "abi: sharded_state_dict entries"),
    # (b) PP slicing free functions
    CompatSymbol("get_num_layers_to_build", "megatron.core.transformer.transformer_block", "pp: local row count"),
    CompatSymbol("get_transformer_layer_offset", "megatron.core.transformer.transformer_layer", "pp: local row offset"),
    # recompute seam
    CompatSymbol("checkpoint", "megatron.core.tensor_parallel.random", "recompute: layer-span closures"),
    CompatSymbol("is_checkpointing", "megatron.core.tensor_parallel.random", "recompute: trainer_recompute hook"),
    # (c) mcore ABOVE the module
    CompatSymbol("DistributedDataParallel", "megatron.core.distributed", "above: DDP wrap"),
    CompatSymbol("DistributedDataParallelConfig", "megatron.core.distributed", "above: DDP config"),
    CompatSymbol("finalize_model_grads", "megatron.core.distributed", "above: config.finalize_model_grads_func"),
    CompatSymbol("get_megatron_optimizer", "megatron.core.optimizer", "above: distributed optimizer"),
    CompatSymbol("OptimizerConfig", "megatron.core.optimizer", "above: optimizer config"),
    CompatSymbol(
        "PackedSeqParams",
        "megatron.core.packed_seq_params",
        "input carrier: qkv_format / cu_seqlens_q(_padded) / max_seqlen_q read off the worker's object",
    ),
    # listed, not counted
    CompatSymbol(
        "get_forward_backward_func",
        "megatron.core.pipeline_parallel",
        "schedule entry point",
        counted=False,
        why_not_counted="owned by the SkyRL worker (MegatronModelWrapper binds it today); the M6 gate drives it",
    ),
    CompatSymbol(
        "model_parallel_cuda_manual_seed",
        "megatron.core.tensor_parallel.random",
        "RNG tracker init",
        counted=False,
        why_not_counted="host-PROCESS setup (the worker seeds the tracker at init); the module only asserts it",
    ),
)

# (d) the config-field pin table (design 04 section 3 item 6 + the round-5 "Config-field contract").
# Values are what the host WRITES into its TransformerConfig; the reason records what reads the field.
PINNED_CONFIG_FIELDS: dict[str, tuple[object, str]] = {
    "qk_layernorm": (False, "finalize TP-all-reduces grads of params named q_layernorm/k_layernorm (+ name lint)"),
    "defer_embedding_wgrad_compute": (False, "its buffer protocol reaches for attrs we do not expose"),
    "distribute_saved_activations": (False, "recompute wraps our own spans; no TP-split of saved activations"),
    "sequence_parallel": (False, "shard() owns SP; mcore SP lives inside its parallel linears"),
    "variable_seq_lengths": (True, "variable T under thd packing; per-p2p shape exchange"),
    "moe_router_enable_expert_bias": (False, "bias update is trainer-side (design 03); mcore updater off"),
    "gradient_accumulation_fusion": (False, "main_grad is installed by DDP's backward post-hook"),
    "bf16": (True, "carrier / params dtype policy is the host's"),
    "params_dtype": ("torch.bfloat16", "distributed optimizer dtype constraint (bf16 dense params)"),
    "pipeline_dtype": ("torch.bfloat16", "the PP carrier dtype"),
    "deallocate_pipeline_outputs": (True, "asserts stage output._base is None -> make_viewless_tensor"),
    "pipeline_model_parallel_layout": (
        None,
        "audit B2: a custom PP layout reads the parallel_state globals to decide the stage slice "
        "(pipeline_parallel_layer_layout.py:159-160); the host owns that slice via stage_rows",
    ),
    "virtual_pipeline_model_parallel_size": (None, "A43: VPP unsupported in v1"),
    "recompute_granularity": (None, "mcore's own recompute dispatch is never engaged"),
    "calculate_per_token_loss": (False, "loss normalization is composed by the trainer loop"),
    "hidden_dropout": (0.0, "no dropout anywhere in the unified model"),
    "attention_dropout": (0.0, "no dropout anywhere in the unified model"),
    "num_layers": ("<len(decoder_rows(cfg))>", "the two slicing free functions compute from it"),
    "hidden_size": ("<cfg.hidden>", "PP tensor shapes [s, b, hidden]"),
    "normalization": ("RMSNorm", "informational; nothing of mcore's norm code runs"),
    "moe_token_dispatcher_type": (
        "alltoall",
        "TransformerConfig.__post_init__ refuses variable_seq_lengths with the allgather dispatcher; "
        "nothing of mcore's dispatcher runs (production uses alltoall too)",
    ),
    # The five below are what makes `MegatronModule.set_is_first_microbatch` (module.py:110-121) a
    # PROVABLY dead branch rather than an accidentally dead one, and what keeps mcore's schedule the
    # schedule we think it is. The host writes none of them, so each pins the mcore default and the
    # table is a tautology today -- which is the point: it turns a silent composition change into a
    # loud one at make_transformer_config.
    "fp8": (None, "set_is_first_microbatch + combined_1f1b's outer fp8 autocast; our kernels are not fp8"),
    "fp4": (None, "same set_is_first_microbatch predicate as fp8"),
    "use_kitchen": (False, "third arm of the same predicate; kitchen would own quantization level"),
    "mtp_num_layers": (
        None,
        "non-None installs MTPLossAutoScaler (schedules.py:333) the composed loss never routes through",
    ),
    "overlap_moe_expert_parallel_comm": (
        False,
        "True REPLACES the schedule with combined_1f1b (schedules.py:705), a microbatch-splitting "
        "protocol the unified forward does not speak",
    ),
}

# Config fields the SCHEDULES read as PLAIN ATTRIBUTES -- no ``getattr`` default, no ``hasattr``
# guard -- so a config object missing one raises ``AttributeError`` several frames inside mcore
# instead of here (audit A5 "plain-attribute reads"). Every name is verified against
# megatron-core 0.19.0 ``pipeline_parallel/schedules.py``:
#   ``timers``               :320, :690, :1039, :2199  (also a LOOP_WRITTEN_CALLBACK: the loop
#                                                       writes it, the schedules read it)
#   ``barrier_with_L1_time`` :690, :1039, :2199  -- the argument of ``timers(...).start(barrier=)``
#   ``enable_autocast``      :465                -- gates the autocast context manager
#   ``autocast_dtype``       :466                -- read only when ``enable_autocast`` is true, but
#                                                   the attribute lookup itself is unguarded
#   ``hidden_size``          :702, :1138, :2097  -- the PP carrier's [s, b, h] shape
# They are NOT pins (mcore owns their defaults and we write none of them); the list exists so the
# CPU test asserts the attributes are PRESENT on the config the host constructs.
SCHEDULE_READ_CONFIG_FIELDS: tuple[str, ...] = (
    "timers",
    "barrier_with_L1_time",
    "enable_autocast",
    "autocast_dtype",
    "hidden_size",
)

# Callbacks the training loop WRITES into model.config (schedules read them raising).
LOOP_WRITTEN_CALLBACKS: tuple[str, ...] = (
    "grad_scale_func",
    "timers",
    "no_sync_func",
    "grad_sync_func",
    "param_sync_func",
    "finalize_model_grads_func",
)

# Stage-module attributes the schedules / finalize / DDP / optimizer read off the model object.
ABI_ATTRIBUTES: tuple[str, ...] = (
    "set_input_tensor",
    "model_type",
    "config",
    "pre_process",
    "post_process",
    "vp_stage",
    "pg_collection",
    "share_embeddings_and_output_weights",
    "shared_embedding_or_output_weight",
    "sharded_state_dict",
)


def count_symbols() -> int:
    return sum(1 for s in INVENTORY if s.counted)


def installed_mcore_version() -> str:
    mod = importlib.import_module("megatron.core")
    return str(getattr(mod, "__version__", "?"))


class _ModuleArtifact(TypedDict):
    path: str
    sha256: str


class _McoreProvenance(TypedDict):
    module_version: str
    distribution_version: str
    modules: dict[str, _ModuleArtifact]


def installed_mcore_provenance() -> _McoreProvenance:
    """Bind loaded inventory sources to their installed wheel, not a version label.

    This explicit qualification query requires a hash-bearing wheel RECORD.
    Source-only/editable installations need their own source artifact proof.
    Ordinary runtime inventory resolution remains unchanged.
    """
    distribution = metadata.distribution("megatron-core")
    module_version = installed_mcore_version()
    release, build = Version(module_version), Version(distribution.version)
    if Version(release.public) != Version(build.public) or (release.local is not None and release.local != build.local):
        raise ImportError("Loaded Megatron API version differs from its installed distribution build")
    files = distribution.files
    if files is None:
        raise ImportError("Megatron source qualification requires an installed distribution RECORD")
    owned = {Path(str(distribution.locate_file(entry))).resolve(): entry for entry in files}
    names = {"megatron.core", *(symbol.module for symbol in INVENTORY)}
    for symbol in INVENTORY:
        facade = importlib.import_module(symbol.module)
        value = getattr(facade, symbol.name)
        definition = getattr(value, "__module__", None)
        if not isinstance(definition, str) or not (definition == "megatron.core" or definition.startswith("megatron.core.")):
            raise ImportError(f"{symbol.module}.{symbol.name}: inventory symbol has no native definition owner")
        names.add(definition)
    modules = {}
    for name in sorted(names):
        module = importlib.import_module(name)
        filename, spec = getattr(module, "__file__", None), getattr(module, "__spec__", None)
        origin = getattr(spec, "origin", None)
        if not isinstance(filename, str) or not isinstance(origin, str) or Path(filename).resolve() != Path(origin).resolve():
            raise ImportError(f"{name}: loaded module has no consistent source origin")
        source = Path(filename).resolve()
        entry = owned.get(source)
        record_hash = None if entry is None else entry.hash
        if record_hash is None or record_hash.mode != "sha256":
            raise ImportError(f"{name}: loaded source is not hash-owned by the installed Megatron distribution")
        digest = hashlib.sha256(source.read_bytes()).digest()
        if base64.urlsafe_b64encode(digest).decode().rstrip("=") != record_hash.value:
            raise ImportError(f"{name}: loaded source bytes differ from the installed distribution RECORD")
        modules[name] = {"path": str(source), "sha256": digest.hex()}
    return {"module_version": module_version, "distribution_version": distribution.version, "modules": modules}


def resolve_inventory() -> dict[str, object]:
    """Import every inventory symbol from the installed mcore; a missing one raises ImportError with
    the symbol named (the compat check IS this import)."""
    out: dict[str, object] = {}
    for s in INVENTORY:
        mod = importlib.import_module(s.module)
        try:
            out[s.name] = getattr(mod, s.name)
        except AttributeError:
            raise ImportError(f"megatron-core {installed_mcore_version()} has no {s.module}.{s.name}") from None
    return out


def missing_pinned_fields() -> list[str]:
    """Pinned config fields that do not exist on the installed ``TransformerConfig`` (quiet-if-missed
    pins are exactly the failure mode this guards)."""
    tc = importlib.import_module("megatron.core.transformer.transformer_config").TransformerConfig
    names = {f.name for f in dataclasses.fields(tc)}
    return sorted(k for k in PINNED_CONFIG_FIELDS if k not in names)


def inventory_report() -> dict:
    return {
        "mcore_version_verified": MCORE_VERSION_VERIFIED,
        "mcore_version_installed": installed_mcore_version(),
        "mcore_distribution_verified": MCORE_DISTRIBUTION_VERIFIED,
        "a26_ceiling": A26_CEILING,
        "counted_symbols": count_symbols(),
        "symbols": [dataclasses.asdict(s) for s in INVENTORY],
        "pinned_config_fields": {k: v[0] for k, v in PINNED_CONFIG_FIELDS.items()},
        "schedule_read_config_fields": list(SCHEDULE_READ_CONFIG_FIELDS),
        "loop_written_callbacks": list(LOOP_WRITTEN_CALLBACKS),
        "abi_attributes": list(ABI_ATTRIBUTES),
    }


__all__ = [
    "MCORE_VERSION_VERIFIED",
    "MCORE_DISTRIBUTION_VERIFIED",
    "A26_CEILING",
    "CompatSymbol",
    "INVENTORY",
    "PINNED_CONFIG_FIELDS",
    "SCHEDULE_READ_CONFIG_FIELDS",
    "LOOP_WRITTEN_CALLBACKS",
    "ABI_ATTRIBUTES",
    "count_symbols",
    "installed_mcore_version",
    "installed_mcore_provenance",
    "resolve_inventory",
    "missing_pinned_fields",
    "inventory_report",
]
