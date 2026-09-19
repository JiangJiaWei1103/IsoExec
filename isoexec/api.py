"""Public model construction, registration, weight transfer and conformance APIs.

Frameworks call ``build`` and ``register`` to install a model, ``weights`` and
``load`` to transfer logical tensors, and ``names``, ``handshake`` and ``check``
to verify compatible execution and weight state. Receiver integrations use
``process_model`` and ``record_weights`` to access and attest the installed model.

Runtime imports stay inside function bodies. Importing this module must not
import a training or inference framework or initialize CUDA, because inference
plugins can load it before a worker has selected its device. Host constructors
and weight-transfer implementations remain in their respective modules.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator, Mapping

from .checks.handshake import (  # noqa: F401 -- public re-exports
    check,
    handshake,
    process_model,
    record_weights,
)
from .models.precision import DEFAULT_VARIANT
from .schema import Axis, ModelConfig, Placement, PlacementSpec

#: The hosts ``build`` / ``register`` know. Two of them (``vllm``, ``sglang``) are ENGINE hosts: the
#: framework constructs the model, so ``build()`` is never called for them and ``register()`` is.
HOSTS = ("eager", "megatron", "fsdp", "fsdp2", "vllm", "sglang")

#: Hosts whose model object this process constructs.
TRAINER_HOSTS = ("eager", "megatron", "fsdp", "fsdp2")

#: Hosts whose model object the serving framework constructs from its own config.
ENGINE_HOSTS = ("vllm", "sglang")

#: ``precision`` -> the CARRIER dtype the host allocates its parameters at.
#:
#: ``bf16`` is the deployment carrier -- what the host's config-field contract pins
#: (``params_dtype``/``pipeline_dtype``) and what every recorded oracle was produced at. ``fp32`` is
#: not a second deployment: it is the finite-difference REFERENCE carrier (``gate_megatron``'s
#: check (f) builds the model in fp32 against the reference OpTable, because a bf16 carrier cannot
#: resolve a directional derivative). A third value is a new gate, not a new argument.
PRECISIONS = {"bf16": "bfloat16", "fp32": "float32"}

#: ``build(host=...)`` -> the CLOSED set of extra keyword arguments that host accepts.
#:
#: Closed on purpose. The alternative -- ``**host_opts`` forwarded straight into the constructor --
#: turns every typo into a ``TypeError`` five frames deep in a host module, and every REMOVED
#: constructor parameter into a silently ignored argument at the call site that still passes it.
#: Each key here is a genuinely host-shaped input that is not a model fact and not an axis: how the
#: host recomputes, which stage ends it owns, which mesh it shards its storage over.
BUILD_OPTS: dict[str, tuple[str, ...]] = {
    # ``table`` is on every trainer host: a gate hands in an INSTRUMENTED OpTable (gate_fsdp2's
    # ``observed_table``) to record which binding each region actually reached, and that has to be
    # expressible without reaching past the surface for the constructor.
    "eager": ("table", "precision_variant", "scoring", "checks"),
    "megatron": (
        "table",
        "topo",  # a HostTopology the caller already built (the worker carries expt_dp_rank on it)
        "pre_process",
        "post_process",
        "recompute",
        "recompute_span",
        "micro_batch_size",
        "pg_collection",
        "vp_stage",
        "freeze_mtp",
        # What the deployment DECLARES about itself, carried to `checks.handshake.state_for` at the
        # end of install: which published precision variant both sides materialize, and who owns the
        # scoring chain. Neither is a model fact and neither is an axis, so neither can be derived.
        "precision_variant",
        "scoring",
        "checks",
    ),
    "fsdp2": (
        "table",
        "run_config",
        "device_mesh",  # defaults to ``placement.host_groups``, which IS the mesh (placement_from_mesh)
        "recompute",
        "recompute_span",
        "reshard_after_forward",
        "mp_policy",
        "freeze_mtp",
    ),
    "fsdp": (
        "table", "run_config", "device_mesh", "recompute", "recompute_span",
        "reshard_after_forward", "mp_policy", "freeze_mtp", "cpu_offload",
    ),
    "vllm": (),
    "sglang": (),
}


class ApiError(ValueError):
    """A call this surface refuses: an unknown host, an unknown host option, a host that cannot do
    what was asked. Never raised for anything a host itself refuses -- those refusals keep their own
    types and their own messages, which name the fix."""


# ======================================================================================================
# helpers
# ======================================================================================================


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
    from .models import config_for

    return config_for(model)


def _model_path(model: "str | ModelConfig") -> str | None:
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
    """The handle-less ``Placement`` of ONE destination rank -- what :func:`weights` takes as ``dst``.

    ``weights()`` used to take the spec, the tp rank and the ep rank as three separate arguments, so
    a caller could pass a rank that belonged to a different spec. They are one object here, and it
    is the same object the source side is described by, which is what lets ``destination_plan`` read
    it directly. No group handles: a destination plan is pure layout arithmetic and issues no
    collective, so there is nothing for a handle to be used for (and a handle to a group this
    process is not in is exactly what one would have to invent)."""
    from .runtimes.parallel import placement_from_spec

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


# ======================================================================================================
# build
# ======================================================================================================


def build(
    model: "str | ModelConfig",
    *,
    host: str,
    placement: Placement,
    precision: str = "bf16",
    checkpoint: "str | Mapping[str, Any] | None" = None,
    device=None,
    score_temperature: float = 1.0,
    **host_opts,
) -> object:
    """Build the unified model on ``host`` at ``placement`` and return THE HOST'S OWN OBJECT.

    Not a wrapper, not a facade: ``build(host="megatron")`` returns the ``IsoExecModel`` mcore's DDP
    and distributed optimizer expect, ``build(host="fsdp2")`` returns the ``FSDP2UnifiedModel``, and
    ``build(host="eager")`` returns the ``Stack``. A framework that has to reach for a host-specific
    method still can; what this signature removes is having to know the constructor.

    ``model`` is the checkpoint directory (its ``config.json`` is imported through the model folder's
    own ``import_hf``) or a ``ModelConfig`` already in hand. ``checkpoint`` is where the WEIGHTS come
    from and defaults to ``model`` when that is a path: a safetensors file or directory, an HF-keyed
    state dict, or ``None`` for a model that will be weight-synced before it is run. ``placement`` is
    the live :class:`~.schema.Placement` -- every axis with its size, its rank and its group handle.
    ``host_opts`` is CLOSED per host (:data:`BUILD_OPTS`); an unknown key refuses by name.

    **``build`` does not install anything.** The process-wide trainer installs -- the aten mm/addmm
    overrides, batch-invariant mode, the cuBLASLt pinned provider census, FA3, pik -- are
    ``api.register(host, model=...)``'s job, and the split is not cosmetic: a caller can legitimately
    want the model WITHOUT them. ``gate_megatron``'s finite-difference check (f) is exactly that
    caller. It builds an fp32 reference in a subprocess whose whole point is "no trainer kernel
    installs; tf32 off; float32_matmul_precision=highest", because a finite difference has to be
    taken against arithmetic that is not the deployment's. An earlier draft of this function called
    ``install_trainer_kernels`` for the caller's convenience; it moved (f)'s fp32 reference loss from
    7.6530692818931545 to 7.652985869000137 and turned the gate red. Convenience that changes
    arithmetic is not convenience.
    """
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
    opts = _check_opts(host, host_opts)
    carrier = _carrier(precision)  # the cheap refusals first: neither touches the filesystem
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
        from .runtimes.fsdp.host import _build_fsdp_model

        mesh = opts.pop("device_mesh", placement.host_groups)
        if mesh is None:
            raise ApiError("api.build(host='fsdp'): device_mesh is required")
        result = _build_fsdp_model(
            cfg, opts.pop("run_config", None), mesh,
            leaves=placement.leaves, leaf_dtype=placement.leaf_dtype,
            weights=weights, device=dev, **opts,
        )
    if score_temperature != 1.0:
        from .checks.handshake import state_of

        state_of(result).score_temperature = float(score_temperature)
    return result


def _build_eager(
    cfg,
    *,
    placement: Placement,
    weights,
    device,
    table=None,
    precision_variant: str = DEFAULT_VARIANT,
    scoring: str = "contracted",
    checks: bool = True,
):
    """The A19 reference oracle's composition: ``build_unified_model`` with the trainer OpTable, then
    the ONE ``shard()`` transform at ``placement``.

    At the trivial placement this IS the oracle -- the single-process reference every other host is
    compared against. At TP>1 / EP>1 it is the same composition on a parallel placement, which is
    what ``gate_tensor_parallel`` and ``gate_ep`` measure: the eager host is a COMPOSITION (which kernels), not
    a topology, and pinning it to one axis size is what made both gates write the three-line body out
    by hand. ``host="megatron"`` / ``host="fsdp2"`` differ from this by their op TABLE and by the
    framework module they hand back, not by their placement."""
    from .runtimes.eager.host import PIK_LEAVES, _build_eager_model

    if placement.pp.size != 1:
        raise ApiError(
            f"api.build(host='eager') at pp={placement.pp.size}: the eager composition has no pipeline "
            "stage split (no StageRows, no set_input_tensor); that is the megatron host."
        )
    if placement.leaves != PIK_LEAVES:
        raise ApiError(
            f"api.build(host='eager') with leaves={placement.leaves}: the trainer OpTable pins "
            f"leaves={PIK_LEAVES} on collectives.row_parallel and collectives.tree_all_reduce "
            "(host.PIK_LEAVES), and the manifest compares that pin by value."
        )
    return _build_eager_model(
        cfg,
        weights,
        device,
        table=table,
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
    table=None,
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
):
    """The mcore stage module. ``topo`` defaults to ``HostTopology.from_placement(placement)`` and
    ``pg_collection`` to ``placement.host_groups`` -- the two inputs the sixteen-parameter
    constructor made the caller derive twice, once for the Placement and once for the host."""
    from .runtimes.megatron.host import _build_megatron_host_model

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
        table=table,
        micro_batch_size=micro_batch_size,
        pg_collection=pg_collection,
        vp_stage=vp_stage,
        carrier_dtype=carrier,
        freeze_mtp=freeze_mtp,
        precision_variant=precision_variant,
        scoring=scoring,
        checks=checks,
    )


def _build_fsdp2(
    cfg,
    *,
    placement: Placement,
    weights,
    device,
    table=None,
    run_config=None,
    device_mesh=None,
    recompute: bool = False,
    recompute_span: int = 1,
    reshard_after_forward: bool = True,
    mp_policy=None,
    freeze_mtp: bool = True,
):
    """The FSDP2 host. The mesh is ``placement.host_groups`` -- which is where
    ``fsdp2.placement_from_mesh`` put it -- so the two objects cannot disagree; a caller with only a
    mesh passes ``device_mesh=`` and lets the host derive the Placement from it, which is the same
    derivation."""
    from .runtimes.fsdp2.host import _build_fsdp2_model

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
        table=table,
        reshard_after_forward=reshard_after_forward,
        mp_policy=mp_policy,
        freeze_mtp=freeze_mtp,
    )


# ======================================================================================================
# register
# ======================================================================================================


def register(host: str, **build_kwargs) -> dict[str, Any]:
    """Install this host in THIS process and return the engine kwargs the framework must set.

    The return value is the whole point. An engine host is not built by us -- vLLM resolves the
    architecture while building its engine config, SGLang's loader instantiates the entry class the
    registry names -- so the only lever we have on what gets built is the engine's own configuration,
    and it is not optional: the CUSTOM varlen backend, the ``isoexec`` no-op loader, the raw
    (pre-truncation) logprobs, the capture posture, the mamba cache lattice. Handing those back as a
    dict makes them the CALLER's to apply, and a framework that cannot apply them is refused there
    rather than served a model whose numerics are nobody's contract (design section 3.0).

    Idempotent and per-process: vLLM's plugin runs it again in every worker, and SGLang's registry
    must be pointed at this package before ``sglang.srt.models.registry`` is first imported.

    ``register()`` initializes NO CUDA and has no import-time side effect: it is called from inside a
    vLLM plugin, before the worker's device is chosen.

    The three trainer hosts answer ``{}`` -- there is no engine to configure -- but they are still
    registered here, because ``install_trainer_kernels`` is the same kind of per-process install and
    a symmetric entry point is what lets a framework treat the four hosts alike.
    """
    _check_host(host)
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
    from .runtimes.eager.host import install_trainer_kernels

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
    """Register the host and resolve engine kwargs from explicit deployment settings.

    Production actors pass ``trainer.isoexec`` directly. Standalone gates can supply the same
    settings as keyword arguments; both paths use the same builder and never inherit env posture.
    """
    from .runtimes.vllm.registration import (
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
            # Expert parallelism on this host is IsoExec's own dispatch (Placement.ep over vLLM's EP
            # group), never vLLM's all2all: the request travels in additional_config and vLLM's own
            # switch is forced off (install_refusals would refuse it anyway).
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
    from .runtimes.vllm.sequence_parallel import configure as configure_engine_sp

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
    """Point SGLang's registry at this package, install our attention backend, and return the
    ``sglang.Engine(**kwargs)`` keys.

    The registry pointer (``SGLANG_EXTERNAL_MODEL_PACKAGE``) must be set BEFORE
    ``sglang.srt.models.registry`` is first imported -- the module-level ``ModelRegistry.register``
    reads the variable once -- and the install VERIFIES that it took: ``import_model_classes``
    swallows every import error under ``strict=False`` and ``_normalize_archs`` then silently appends
    ``TransformersForCausalLM``, so an unverified registration can serve the checkpoint on a
    different model with different numerics and never say so.

    The returned dict includes ``attention_backend="isoexec"`` (M7-S1: the deployment and the kernel
    are the same object), ``max_running_requests`` and ``disable_cuda_graph_padding`` -- the three
    keys the SGLang report calls out as load-bearing and not derivable by the caller.

    ``engine_kwargs=None`` means INSTALL ONLY, and returns ``{}``. This host is the one that needs
    it: the registry pointer has to be set before anything imports ``sglang``, and a caller whose
    engine kwargs are not knowable until after that import (``gate_sglang_engine`` reads its canonical
    config through ``runtimes.sglang.wrapper``, which imports sglang) has no way to do both at once.
    The install is idempotent, so such a caller calls ``register`` twice and the second call -- the
    one that carries ``engine_kwargs`` -- is the one that answers with the dict.
    """
    from .runtimes.sglang.entry import (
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


# ======================================================================================================
# weights / load / names
# ======================================================================================================


def weights(
    model,
    *,
    dst: Placement,
    dialect: str | None = None,
    synced_buffers: "Iterable[str] | None" = None,
    full_provider=None,
) -> Iterator[tuple[str, "Any"]]:
    """Yield ``(logical name, tensor)`` for destination rank ``dst`` -- this rank's half of a resync.

    ``dst`` is a whole :class:`~.schema.Placement` (:func:`destination` builds one from a
    ``PlacementSpec`` and a rank), not a spec plus two loose rank integers: the destination's ``side``
    and ``etp`` decide the below-units policy and the expert split, so a spec that has drifted from
    the ranks it is paired with reshards silently rather than refusing.

    COLLECTIVE on the source TP/EP group whenever any tensor has to be gathered, and the schedule is
    decided analytically on every rank from the plan, so every rank of the source group must call
    this and must iterate it to exhaustion. ``full_provider`` replaces the gather for a
    single-process host that already holds the full tensor.

    FSDP hosts lend one storage group at a time: consume each yielded tensor
    before advancing this iterator. Closing the iterator releases the active group.

    ``dialect=None`` yields the LOGICAL names -- the names both sides' declarations use, which is what
    makes the sync a byte copy. ``dialect="hf"`` is the torchtitan direction (section 2.3) and is
    refused until a gate has run it.
    """
    from .runtimes.parallel import placement_spec_of
    from .sync.weights import DECLARED_SYNCED_BUFFERS, extract_weights

    if dialect is not None:
        raise ApiError(
            f"api.weights(dialect={dialect!r}): only the logical dialect ships. An HF-named stream is "
            "the torchtitan direction (design section 2.3) and no gate has run it; a dialect argument "
            "that silently fell back to logical names would make the caller believe otherwise."
        )
    from .common.host_protocol import StorageWeightHost
    if isinstance(model, StorageWeightHost):
        return model.stream_weights(
            dst=dst,
            synced_buffers=DECLARED_SYNCED_BUFFERS if synced_buffers is None else synced_buffers,
            full_provider=full_provider,
        )
    from .common.host_protocol import logical_model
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
    from .runtimes.parallel import placement_spec_of
    from .sync.weights import resharded_metadata

    from .common.host_protocol import logical_model
    return resharded_metadata(
        logical_model(model), dst_placement_spec=placement_spec_of(dst), dst_rank=dst.tp.rank, dst_ep_rank=dst.ep.rank
    )


def load(model, weights: "Iterable[tuple[str, Any]]", *, strict: bool = True, layout: str = "local") -> int:
    """Copy ``(logical name, tensor)`` pairs into a sharded model IN PLACE and return the count.

    Byte-preserving: the shapes must be this rank's local shapes and the dtypes must be the held
    dtypes. A dtype mismatch REFUSES rather than casting -- weight sync ships bytes, not values
    (design section 2.7), and a cast here is a rounding the sender never performed and the weight
    digest, which hashes the bytes on both sides, cannot see. That is the whole reason the two engine
    hosts' hand-rolled copy loops are gone: one of them cast silently.

    ``strict=False`` is for a CHUNKED receiver, which sees a fraction of the stream per call and
    cannot be asked whether every held parameter was covered; the sender's own end-of-sync check is
    what closes that.
    """
    from .sync.weights import load_weights, local_weights
    from .common.host_protocol import StorageWeightHost, logical_model

    if isinstance(model, StorageWeightHost):
        raise ApiError("api.load(model): FSDP storage hosts require checkpoint restore into persistent shards; "
                       "loading transient export views is unsupported")
    model = logical_model(model)
    if layout not in ("local", "full"):
        raise ApiError(f"api.load(layout={layout!r}): expected 'local' or 'full'")
    if layout == "full":
        weights = local_weights(model, weights)
    return len(load_weights(model, weights, strict=strict))


def names(model) -> tuple[str, ...]:
    """The logical parameter names this rank EMITS, sorted, with the tied aliases removed.

    One computation, where there were three (``wrapper._param_names``, the sync layer's
    plan walk, and every gate's own ``sorted(dict(model.named_parameters()))``)."""
    from .common.vocabulary import ties_for
    from .sync.native_weight_sync import emits_under_ties

    from .common.host_protocol import logical_model
    model = logical_model(model)
    ties = ties_for(model.cfg)
    out = {n for n, _ in model.named_parameters() if emits_under_ties(n, ties)}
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
