"""Public model construction, registration, weight transfer and conformance APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Protocol, cast

from isoexec.checks.handshake import (  # noqa: F401 -- public re-exports
    check,
    handshake,
    process_model,
    record_weights,
)
from isoexec.models.precision import DEFAULT_VARIANT
from isoexec.schema import Axis, ModelConfig, Placement, PlacementSpec

if TYPE_CHECKING:
    from torch import nn

    from isoexec.model.v2 import ModelSource
    from isoexec.model.v2.text import CaptureInputs
    from isoexec.schema.vocabulary import TiedHeadConfig

    class _NamedParameterModel(Protocol):
        @property
        def cfg(self) -> TiedHeadConfig: ...

        def named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]: ...

# Engine hosts use registration; trainer hosts construct models directly.
HOSTS = ("eager", "megatron", "fsdp", "fsdp2", "vllm", "sglang")

# Hosts whose model object this process constructs.
TRAINER_HOSTS = ("eager", "megatron", "fsdp", "fsdp2")

# Hosts whose model object the serving framework constructs from its own config.
ENGINE_HOSTS = ("vllm", "sglang")

# Use BF16 for deployment and FP32 for finite-difference reference checks.
PRECISIONS = {"bf16": "bfloat16", "fp32": "float32"}

# Accept only the declared host options so stale arguments and typos fail early.
BUILD_OPTS: dict[str, tuple[str, ...]] = {
    "eager": ("component_model", "precision_variant", "scoring", "checks"),
    "megatron": (
        "topo",  # a HostTopology the caller already built (the worker carries expt_dp_rank on it)
        "pre_process",
        "post_process",
        "recompute",
        "recompute_span",
        "micro_batch_size",
        "pg_collection",
        "vp_stage",
        "freeze_mtp",
        "component_model",
        # Carry the declared precision variant and scoring owner into the final compatibility record.
        "precision_variant",
        "scoring",
        "checks",
        "deterministic_mode",
    ),
    "fsdp2": (
        "component_model",
        "run_config",
        "device_mesh",  # defaults to ``placement.host_groups``, which IS the mesh (placement_from_mesh)
        "recompute",
        "recompute_span",
        "reshard_after_forward",
        "mp_policy",
        "freeze_mtp",
    ),
    "fsdp": (
        "component_model", "run_config", "device_mesh", "recompute", "recompute_span",
        "reshard_after_forward", "mp_policy", "freeze_mtp", "cpu_offload",
    ),
    "vllm": (),
    "sglang": (),
}


class ApiError(ValueError):
    """A call this surface refuses: an unknown host, an unknown host option, a host that cannot do
    what was asked. Never raised for anything a host itself refuses -- those refusals keep their own
    types and their own messages, which name the fix."""


def _check_host(host: str, *, admitted: tuple[str, ...] = HOSTS) -> str:
    if host not in admitted:
        raise ApiError(f"unknown host {host!r}; this build ships {list(admitted)}")
    return host


def _check_opts(host: str, opts: Mapping[str, Any]) -> dict[str, Any]:
    """The closed per-host table. An unknown key REFUSES, and the refusal lists what the host takes."""
    allowed = BUILD_OPTS[host]
    unknown = [k for k in opts if k not in allowed]
    if unknown:
        raise ApiError(
            f"api.build(host={host!r}): unknown option(s) {sorted(unknown)}. This host takes "
            f"{list(allowed)}; every other input is a model fact (``model``/``checkpoint``), an axis "
            f"(``placement``) or the carrier (``precision``). If a host really needs a new input, add "
            f"it to api.BUILD_OPTS[{host!r}] where the closed set can be read."
        )
    return dict(opts)


def _config_of(model: "str | ModelConfig") -> "ModelConfig":
    """The canonical ``ModelConfig`` for a checkpoint directory, or the one already in hand."""
    if isinstance(model, ModelConfig):
        return model
    from isoexec.models import config_for

    return config_for(model)


def _require_runtime_source[T](model: T | ModelSource, *, host: str, operation: str) -> T:
    """Refuse V2 execution before the V1 config and runtime installers are entered."""
    from isoexec.model.v2 import ModelSource

    if isinstance(model, ModelSource):
        raise ApiError(
            f"api.{operation}(host={host!r}): V2 source {model.package!r} cannot execute yet; "
            "Stage preparation and the V2 runtime adapter are not connected. "
            "Use source.build_meta(raw_config) for unplaced meta construction only."
        )
    return model


def _model_path(model: "str | ModelConfig | None") -> str | None:
    """The checkpoint directory when ``model`` names one -- what the cuBLASLt shape census and the
    trainer env stamp key on. ``None`` when the caller handed in a config object, in which case the
    installs must already have run (``install_trainer_kernels`` refuses to guess a path)."""
    return model if isinstance(model, str) else None


def _carrier(precision: str):
    import torch

    if precision not in PRECISIONS:
        raise ApiError(
            f"precision={precision!r}: this build ships {list(PRECISIONS)}. The deployment carrier is "
            "pinned by the host config-field contract (params_dtype/pipeline_dtype) and by every "
            "recorded oracle; a third carrier is a new gate, not a new argument value."
        )
    return getattr(torch, PRECISIONS[precision])


def _device(device):
    if device is not None:
        return device
    import torch

    if not torch.cuda.is_available():
        raise ApiError("api.build needs a device: no CUDA device is available and none was passed")
    return torch.cuda.current_device()


def destination(spec: PlacementSpec, *, rank: int = 0, ep_rank: int = 0) -> Placement:
    """Describe one destination rank without process-group handles."""
    from isoexec.runtimes.parallel import placement_from_spec

    one = Axis(1, 0, None)
    return placement_from_spec(
        spec,
        tp=Axis(spec.tp, rank, None),
        ep=Axis(spec.ep, ep_rank, None),
        dp=Axis(spec.dp, 0, None),
        pp=one,
        etp=Axis(spec.etp, rank if spec.etp > 1 else 0, None),
        cp=one,
    )


def _require_component_model(host: str, component_model: nn.Module | None) -> nn.Module:
    """Require an unplaced component model built from the checkpoint config."""
    if component_model is None:
        raise ApiError(
            f"api.build(host={host!r}) needs component_model=: the model is an ``isoexec.nn`` tree a "
            "model folder ships, and the caller constructs it from the checkpoint's own config -- "
            "``models.build_component_model(folder, raw_hf_config)``, or ``models.component_model_for"
            "(path)`` when a directory is in hand. ``cfg`` beside it is the CARRIER config (the "
            "published precision variant, the vocabulary a scoring caller reads), not a second "
            "statement of what the model is."
        )
    return component_model


def build(
    model: "str | ModelConfig | ModelSource",
    *,
    host: str,
    placement: Placement,
    precision: str = "bf16",
    checkpoint: "str | Mapping[str, Any] | None" = None,
    device=None,
    score_temperature: float = 1.0,
    raw_config: Mapping[str, object] | None = None,
    capture_inputs: CaptureInputs | None = None,
    **host_opts,
) -> object:
    """Build and return the framework-native model at the requested placement."""
    _check_host(host)
    if host in ENGINE_HOSTS:
        raise ApiError(
            f"api.build(host={host!r}): the engine constructs its own model -- vLLM from its "
            "``vllm_config`` while resolving the architecture, SGLang from the ``hf_config`` its "
            "loader hands the entry class. Call api.register(host, ...) instead: it installs the "
            "class and returns the engine kwargs that make the framework build OUR model."
        )
    import math

    if not math.isfinite(score_temperature) or score_temperature <= 0:
        raise ApiError("score_temperature must be finite and positive")
    from isoexec.model.v2 import ModelSource

    if isinstance(model, ModelSource):
        if host not in ("eager", "megatron"):
            raise ApiError(f"V2 build is implemented for eager/Megatron; host={host!r} needs its own V2 adapter")
        if raw_config is None or not isinstance(checkpoint, str):
            raise ApiError(f"V2 source {model.package!r} build requires raw_config= and checkpoint=; config.py parses the raw model data")
        from isoexec.model.v2.build import build_source
        import torch

        selected = _device(device)
        selected = torch.device("cuda", selected) if isinstance(selected, int) else torch.device(selected)
        result = build_source(model, raw_config=raw_config, checkpoint=checkpoint, host=host,
                              placement=placement, device=selected, carrier_dtype=_carrier(precision),
                              examples=capture_inputs, score_temperature=score_temperature, **host_opts)
        setattr(result, "score_temperature", score_temperature)
        return result
    if raw_config is not None or capture_inputs is not None:
        raise ApiError("raw_config/capture_inputs select the explicit V2 ModelSource construction path")
    model = _require_runtime_source(model, host=host, operation="build")
    opts = _check_opts(host, host_opts)
    carrier = _carrier(precision)
    cfg = _config_of(model)
    weights = checkpoint if checkpoint is not None else _model_path(model)
    dev = _device(device)

    if host == "eager":
        result = _build_eager(cfg, placement=placement, weights=weights, device=dev, **opts)
    elif host == "megatron":
        result = _build_megatron(cfg, placement=placement, weights=weights, device=dev, carrier=carrier, **opts)
    elif host == "fsdp2":
        result = _build_fsdp2(cfg, placement=placement, weights=weights, device=dev, **opts)
    else:
        from isoexec.runtimes.fsdp.host import _build_fsdp_model

        mesh = opts.pop("device_mesh", placement.host_groups)
        if mesh is None:
            raise ApiError("api.build(host='fsdp'): device_mesh is required")
        _require_component_model("fsdp", opts.get("component_model"))
        result = _build_fsdp_model(
            cfg, opts.pop("run_config", None), mesh,
            leaves=placement.leaves, leaf_dtype=placement.leaf_dtype,
            weights=weights, device=dev, **opts,
        )
    if score_temperature != 1.0:
        from isoexec.checks.handshake import state_of

        state_of(result).score_temperature = float(score_temperature)
    return result


def _build_eager(
    cfg,
    *,
    placement: Placement,
    weights,
    device,
    precision_variant: str = DEFAULT_VARIANT,
    scoring: str = "contracted",
    checks: bool = True,
    component_model: nn.Module | None = None,
):
    """Build the eager reference model with the trainer operators and shared sharding rules."""
    from isoexec.runtimes.eager.host import _build_eager_model
    from isoexec.runtimes.trainer_installs import pik_leaves

    component_model = _require_component_model("eager", component_model)

    if placement.pp.size != 1:
        raise ApiError(
            f"api.build(host='eager') at pp={placement.pp.size}: the eager composition has no pipeline "
            "stage split (no StageRows, no set_input_tensor); that is the megatron host."
        )
    # Validate against the live leaf plan, including environment overrides.
    leaves = pik_leaves()
    if placement.leaves != leaves:
        raise ApiError(
            f"api.build(host='eager') with leaves={placement.leaves}: the installed trainer kernels use "
            f"leaves={leaves} on collectives.row_parallel and collectives.tree_all_reduce "
            "(the ReductionPlan ISOEXEC_PIK_LEAVES builds), and the manifest compares that pin by value."
        )
    return _build_eager_model(
        cfg,
        weights,
        device,
        component_model=component_model,
        placement=placement,
        precision_variant=precision_variant,
        scoring=scoring,
        checks=checks,
    )


def _build_megatron(
    cfg,
    *,
    placement: Placement,
    weights,
    device,
    carrier,
    topo=None,
    pre_process=None,
    post_process=None,
    recompute: bool = False,
    recompute_span: int = 1,
    micro_batch_size: int = 1,
    pg_collection=None,
    vp_stage=None,
    freeze_mtp: bool = True,
    precision_variant: str = DEFAULT_VARIANT,
    scoring: str = "contracted",
    checks: bool = True,
    component_model: nn.Module | None = None,
    deterministic_mode: bool = False,
):
    """The mcore stage module. ``topo`` defaults to ``HostTopology.from_placement(placement)`` and
    ``pg_collection`` to ``placement.host_groups`` -- the two inputs the sixteen-parameter
    constructor made the caller derive twice, once for the Placement and once for the host."""
    component_model = _require_component_model("megatron", component_model)
    from isoexec.runtimes.megatron.host import _build_megatron_host_model
    if pg_collection is None:
        pg_collection = placement.host_groups
    return _build_megatron_host_model(
        cfg,
        weights=weights,
        device=device,
        topo=topo,
        placement=placement,
        pre_process=pre_process,
        post_process=post_process,
        recompute=recompute,
        recompute_span=recompute_span,
        micro_batch_size=micro_batch_size,
        pg_collection=pg_collection,
        vp_stage=vp_stage,
        carrier_dtype=carrier,
        freeze_mtp=freeze_mtp,
        precision_variant=precision_variant,
        scoring=scoring,
        checks=checks,
        component_model=component_model,
        deterministic_mode=deterministic_mode,
    )


def _build_fsdp2(
    cfg,
    *,
    placement: Placement,
    weights,
    device,
    run_config=None,
    device_mesh=None,
    recompute: bool = False,
    recompute_span: int = 1,
    reshard_after_forward: bool = True,
    mp_policy=None,
    freeze_mtp: bool = True,
    component_model: nn.Module | None = None,
):
    """Build the FSDP2 host using the placement derived from its device mesh."""
    from isoexec.runtimes.fsdp2.host import _build_fsdp2_model

    component_model = _require_component_model("fsdp2", component_model)

    mesh = device_mesh if device_mesh is not None else placement.host_groups
    if mesh is None:
        raise ApiError(
            "api.build(host='fsdp2') needs the DeviceMesh: FSDP2 chunks its storage over the mesh's dp "
            "dim and shard() plans over its tp dim. Pass placement=placement_from_mesh(mesh, ...) "
            "(which carries the mesh on host_groups) or device_mesh=mesh."
        )
    return _build_fsdp2_model(
        cfg,
        run_config,
        mesh,
        leaves=placement.leaves,
        leaf_dtype=placement.leaf_dtype,
        weights=weights,
        device=device,
        recompute=recompute,
        recompute_span=recompute_span,
        reshard_after_forward=reshard_after_forward,
        mp_policy=mp_policy,
        freeze_mtp=freeze_mtp,
        component_model=component_model,
    )


def register(host: str, **build_kwargs) -> dict[str, Any]:
    """Register this process and return the required engine settings."""
    _check_host(host)
    from isoexec.model.v2 import ModelSource

    source = build_kwargs.get("model")
    if isinstance(source, ModelSource):
        if host != "vllm":
            raise ApiError(f"V2 register is implemented for vLLM; host={host!r} needs its own V2 registration")
        raw = build_kwargs.pop("raw_config", None)
        checkpoint = build_kwargs.pop("checkpoint", None)
        build_kwargs.pop("model")
        if raw is None or not isinstance(raw, Mapping) or not isinstance(checkpoint, str):
            raise ApiError(f"V2 source {source.package!r} registration requires raw_config= and checkpoint=")
        from isoexec.runtimes.vllm.v2 import register_v2
        from inspect import signature

        try:
            signature(register_v2).bind(source, raw, checkpoint=checkpoint, **build_kwargs)
        except TypeError as exc:
            raise ApiError(f"api.register('vllm') V2 arguments: {exc}") from exc
        return register_v2(source, raw, checkpoint=checkpoint, **build_kwargs)
    _require_runtime_source(build_kwargs.get("model"), host=host, operation="register")
    if host in ("vllm", "sglang"):
        from inspect import signature

        install = _register_vllm if host == "vllm" else _register_sglang
        try:
            signature(install).bind(**build_kwargs)
        except TypeError as exc:
            raise ApiError(f"api.register({host!r}): {exc}") from exc
        return install(**build_kwargs)
    return _register_trainer(host, **build_kwargs)


def _register_trainer(host: str, *, model: "str | ModelConfig | None" = None, **ignored) -> dict[str, Any]:
    """The trainer hosts' per-process install: the kernel installs the op tables refuse to be built
    without. Returns ``{}``; there is no engine to configure."""
    if ignored:
        raise ApiError(f"api.register({host!r}) takes only ``model``; got {sorted(ignored)}")
    from isoexec.runtimes.trainer_installs import install_trainer_kernels

    install_trainer_kernels(_model_path(model) if model is not None else None)
    return {}


def _register_vllm(
    *,
    model: "str | ModelConfig | None" = None,
    cfg: "ModelConfig | None" = None,
    engine_kwargs: "Mapping[str, Any] | None" = None,
    enable_prefix_caching: bool = False,
    enable_chunked_prefill: bool = False,
    cudagraph_mode: str | None = None,
    placement: Placement | None = None,
    isoexec_config: Any = None,
) -> dict[str, Any]:
    """Register the host and resolve engine kwargs from explicit deployment settings."""
    from isoexec.runtimes.vllm.registration import (
        DEFAULT_CUDAGRAPH_MODE,
        _engine_kwargs_for_model,
        register_plugin,
    )

    if placement is not None and placement.side != "engine":
        raise ApiError(
            f"api.register('vllm', placement=...) with side={placement.side!r}: an engine host's "
            "placement is the ENGINE side (it decides the below-units policy the paged cache holds)"
        )
    after = dict(engine_kwargs or {})

    register_plugin()
    if cfg is None:
        if model is None:
            raise ApiError("api.register('vllm') needs ``model`` (a checkpoint path) or ``cfg``")
        cfg = _config_of(model)
    if isoexec_config is not None:
        import math

        temperature = isoexec_config.score_temperature
        if not math.isfinite(temperature) or temperature <= 0:
            raise ApiError("score_temperature must be finite and positive")
        additional = dict(after.get("additional_config") or {})
        settings = dict(additional.get("isoexec") or {})
        settings["score_temperature"] = float(temperature)
        if isoexec_config.full_distribution_comparison:
            settings["full_distribution_comparison"] = True
        if int(isoexec_config.engine_ep or 1) > 1:
            # Use IsoExec expert dispatch over the engine group; disable vLLM's separate dispatch.
            settings["engine_ep"] = int(isoexec_config.engine_ep)
            after["enable_expert_parallel"] = False
        additional["isoexec"] = settings
        after["additional_config"] = additional
        enable_prefix_caching = isoexec_config.enable_prefix_caching
        enable_chunked_prefill = isoexec_config.enable_chunked_prefill
        cudagraph_mode = isoexec_config.cudagraph_mode
        if isoexec_config.max_model_len < 0 or isoexec_config.max_num_batched_tokens < 0:
            raise ApiError("trainer.isoexec.max_model_len and max_num_batched_tokens must be nonnegative")
        if isoexec_config.max_model_len:
            after["max_model_len"] = isoexec_config.max_model_len
        if isoexec_config.max_num_batched_tokens:
            after["max_num_batched_tokens"] = isoexec_config.max_num_batched_tokens
    _engine_kwargs_for_model(
        after,
        cfg,
        enable_prefix_caching=enable_prefix_caching,
        enable_chunked_prefill=enable_chunked_prefill,
        cudagraph_mode=DEFAULT_CUDAGRAPH_MODE if cudagraph_mode is None else cudagraph_mode,
    )
    from isoexec.runtimes.vllm.sequence_parallel import configure as configure_engine_sp

    configure_engine_sp(after, cfg, enabled=getattr(isoexec_config, "engine_sp", False))
    return after


def _register_sglang(
    *,
    model: "str | ModelConfig | None" = None,
    cfg: "ModelConfig | None" = None,
    model_path: str | None = None,
    engine_kwargs: "Mapping[str, Any] | None" = None,
    run_config=None,
    verify: bool = True,
    placement: Placement | None = None,
) -> dict[str, Any]:
    """Register the SGLang model and attention backend before its registry is imported.

    Takes no model folder: the engine routes it from the checkpoint it is pointed at
    (``runtimes/sglang/wrapper.component_model_folder`` -> ``models.component_folder_for``), the
    same fact and the same function the trainer's launcher uses. A parameter here could only
    restate that answer, or contradict it.
    """
    from isoexec.runtimes.sglang.entry import (
        _engine_kwargs_for_model,
        _register_model_to_sglang,
    )

    if placement is not None and placement.side != "engine":
        raise ApiError(
            f"api.register('sglang', placement=...) with side={placement.side!r}: an engine host's "
            "placement is the ENGINE side"
        )
    path = model_path if model_path is not None else _model_path(model)
    if path is None:
        raise ApiError(
            "api.register('sglang') needs the checkpoint PATH: SGLang's model loader takes it off the "
            "hf_config through --json-model-override-args, and the wrapper builds from it"
        )
    _register_model_to_sglang(verify=verify)
    if engine_kwargs is None:
        return {}
    if cfg is None:
        cfg = _config_of(model if model is not None else path)
    after = dict(engine_kwargs)
    _engine_kwargs_for_model(after, cfg, path, run_config)
    return after


def weights(
    model,
    *,
    dst: Placement,
    dialect: str | None = None,
    synced_buffers: "Iterable[str] | None" = None,
    full_provider=None,
) -> Iterator[tuple[str, "Any"]]:
    """Yield `(logical name, tensor)` for destination rank `dst` -- this rank's half of a resync."""
    from isoexec.runtimes.parallel import placement_spec_of
    from isoexec.sync.weights import DECLARED_SYNCED_BUFFERS, extract_weights

    if dialect is not None:
        raise ApiError(
            f"api.weights(dialect={dialect!r}): only the logical dialect ships. An HF-named stream is "
            "the torchtitan direction (design section 2.3) and no gate has run it; a dialect argument "
            "that silently fell back to logical names would make the caller believe otherwise."
        )
    from isoexec.runtimes.host_protocol import StorageWeightHost, canonical_weight_host

    canonical = canonical_weight_host(model)
    if canonical is not None:
        return canonical.canonical_weight_transfer.stream_weights(
            dst=dst, synced_buffers=synced_buffers, full_provider=full_provider,
        )
    if isinstance(model, StorageWeightHost):
        return model.stream_weights(
            dst=dst,
            synced_buffers=DECLARED_SYNCED_BUFFERS if synced_buffers is None else synced_buffers,
            full_provider=full_provider,
        )
    from isoexec.runtimes.host_protocol import logical_model
    return extract_weights(
        logical_model(model),
        dst_placement_spec=placement_spec_of(dst),
        dst_rank=dst.tp.rank,
        dst_ep_rank=dst.ep.rank,
        synced_buffers=DECLARED_SYNCED_BUFFERS if synced_buffers is None else synced_buffers,
        full_provider=full_provider,
    )


def weights_metadata(model, *, dst: Placement) -> Iterator[tuple[str, str, list[int]]]:
    """``(name, dtype name, LOCAL shape)`` of exactly what :func:`weights` will send -- analytic, no
    collective, safe on a rank-0-only call. The sender advertises the stream before it opens it
    (``megatron_worker.get_weight_metadata``), and "before" here means "without the group"."""
    from isoexec.runtimes.host_protocol import canonical_weight_host

    canonical = canonical_weight_host(model)
    if canonical is not None:
        return canonical.canonical_weight_transfer.weight_metadata(dst=dst)
    from isoexec.runtimes.parallel import placement_spec_of
    from isoexec.sync.weights import resharded_metadata

    from isoexec.runtimes.host_protocol import logical_model
    return resharded_metadata(
        logical_model(model), dst_placement_spec=placement_spec_of(dst), dst_rank=dst.tp.rank, dst_ep_rank=dst.ep.rank
    )


def load(model, weights: "Iterable[tuple[str, Any]]", *, strict: bool = True, layout: str = "local") -> int:
    """Copy matching shard bytes in place; reject shape or dtype changes."""
    from isoexec.runtimes.host_protocol import canonical_weight_host

    canonical = canonical_weight_host(model)
    if canonical is not None:
        return canonical.canonical_weight_transfer.load_weights(weights, strict=strict, layout=layout)
    from isoexec.sync.weights import load_weights, local_weights
    from isoexec.runtimes.host_protocol import StorageWeightHost, logical_model

    if isinstance(model, StorageWeightHost):
        raise ApiError("api.load(model): FSDP storage hosts require checkpoint restore into persistent shards; "
                       "loading transient export views is unsupported")
    model = logical_model(model)
    if layout not in ("local", "full"):
        raise ApiError(f"api.load(layout={layout!r}): expected 'local' or 'full'")
    if layout == "full":
        weights = local_weights(model, weights)
    return len(load_weights(model, weights, strict=strict))


def names(model: object) -> tuple[str, ...]:
    """Return canonical parameter names this host owns for emission."""
    from isoexec.runtimes.host_protocol import logical_model, weight_emission_host

    emitter = weight_emission_host(model)
    if emitter is not None:
        return emitter.emitted_parameter_names()
    from isoexec.schema import ties_for
    from isoexec.sync.native_weight_sync import emits_under_ties

    # Preserve the existing V1 configuration and tie-emission contract.
    owner = cast("_NamedParameterModel", logical_model(model))
    ties = ties_for(owner.cfg)
    out = {n for n, _ in owner.named_parameters() if emits_under_ties(n, ties)}
    return tuple(sorted(out))


__all__ = [
    "HOSTS",
    "TRAINER_HOSTS",
    "ENGINE_HOSTS",
    "PRECISIONS",
    "BUILD_OPTS",
    "ApiError",
    "build",
    "register",
    "weights",
    "weights_metadata",
    "load",
    "names",
    "handshake",
    "check",
    "process_model",
    "record_weights",
    "destination",
]
