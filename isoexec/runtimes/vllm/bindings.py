"""vLLM bindings for the unified model (design 04 section 2).

Three things live here, all host-side and free of model math:

* **StateSpec -> vLLM allocator projection.** Each stateful row's ``StateSpec``s (``common/state.py``)
  carry concrete dims; they are divided per their ``ShardAxis`` for the engine TP degree through the
  SAME ``local_state_shape`` the trainer's sharding uses, then expressed in the shapes vLLM's
  ``MambaSpec``/``FullAttentionSpec`` want. Nothing is pattern-matched off the HF config: the
  projection is a fold over the declared specs.
* **SequenceContext translation.** vLLM hands the model ``input_ids [T]`` and ``positions`` (``[T]``,
  or MRoPE ``[3, T]`` which is collapsed with the text-only guard); ``cu_seqlens`` comes from the
  attention metadata's ``query_start_loc``. The result is the ONE ``SequenceContext`` of schema
  section 8 -- the same object the trainer builds from its packing.
* **The two bindings.** ``PagedAttentionBinding`` runs vLLM's paged attention (the CUSTOM varlen-ns1
  backend, ``ops/attention/varlen_backend.py``) through the exact seam vLLM's own ``Attention.forward``
  uses -- KV-cache write + ``unified_attention_with_output`` -- into a CALLER-ALLOCATED ``out`` (A12
  narrowing). ``CprStatePoolBinding`` exposes the cpr state machine's pools (``ops/gdn/gdn_cpr_state``)
  through the ``StatePoolBinding`` read/write protocol, keyed by layer_ref and state name.

Importing this module has no side effects (A20); vLLM is imported lazily inside the functions that
need it so the projection and translation are CPU-testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from ...ops.attention.paged_kv import split_paged_kv_cache

from ...common.state import gdn_state_specs
from ...schema import GDN as GdnSpec
from ...schema import (
    Attn,
    ModelConfig,
    SequenceContext,
    ShardAxis,
    StateSpec,
    col,
    decoder_rows,
    layer_ns,
)

# The engine cases this host serves (design 04 section 2 item 5).
ENGINE_CASES: tuple[str, str] = ("engine_prefill", "engine_decode")

# A36: the kv_dtype pin on attention.core.* -- bf16 near-term; the binding refuses anything else.
KV_DTYPE = "bf16"


class BindingError(RuntimeError):
    """A binding could not be honoured (unknown layer_ref, unresolvable spec, refused shape)."""


# ======================================================================================================
# StateSpec -> vLLM projection
# ======================================================================================================


def divide_sharded(n: int, tp: int, shard: ShardAxis) -> int:
    """Local extent of a dimension of size ``n`` under ``shard`` at TP degree ``tp`` -- THE SAME rule
    ``runtimes/parallel.py::shard()`` applies (``colwise_ranges``): a sharded axis splits over ``tp``;
    with ``units`` below the TP degree the UNITS replicate per rank -- the engine branch of decision 1
    (kv heads at TP > heads: each rank holds one whole unit, shared by ``tp // units`` ranks), never
    the whole tensor and never half a head.
    """
    if tp < 1:
        raise BindingError(f"tp must be >= 1, got {tp}")
    if shard.kind == "replicated" or tp == 1:
        return n
    from ..parallel import ShardError, colwise_ranges, ranges_extent

    try:
        return ranges_extent(colwise_ranges(n, tp, 0, stride=shard.stride, units=shard.units, below_units="replicate"))
    except ShardError as e:
        raise BindingError(str(e)) from e


@dataclass(frozen=True)
class ProjectedGDNState:
    """One GDN record's state, in the layout the cpr pool / vLLM allocator use.

    ``conv_shape`` is vLLM's conv-state page shape (``(channels, taps)`` for the DS layout, transposed
    for SD); ``ssm_shape`` is the pool's ``(num_value_heads, value_head_dim, key_head_dim)`` -- NOTE the
    axis order: the declared ``ssm`` StateSpec is ``(num_value_heads, key_head_dim, value_head_dim)``
    and the adapter's declared mapping onto the kernel's ``[HV, V, K]`` state is recorded in ``ssm_axes``.
    ``taps`` is ``conv_kernel - 1``: the declared conv specs cover the full ``conv_kernel`` window while
    the allocator stores the ``W-1`` carried taps (the current token is the kernel's input, not state).
    """

    layer_ref: str
    conv_shape: tuple[int, int]
    ssm_shape: tuple[int, int, int]
    conv_dtype: str
    ssm_dtype: str
    conv_channels: int
    taps: int
    conv_layout: str
    ssm_axes: tuple[str, str, str]
    local: Mapping[str, int]  # this rank's head counts and head dims
    specs: tuple[StateSpec, ...]


def project_gdn_state(
    cfg: ModelConfig, index: int, spec: GdnSpec, *, tp: int, conv_layout: str = "DS"
) -> ProjectedGDNState:
    """Project a GDN row's ``StateSpec``s onto the cpr pool / vLLM ``MambaSpec`` shapes."""
    from ..parallel import local_state_shape

    if not isinstance(spec, GdnSpec):
        raise BindingError(f"row {index} is not a linear mixer")
    if conv_layout not in ("DS", "SD"):
        raise BindingError(f"conv_layout must be 'DS' or 'SD', got {conv_layout!r}")
    m = spec
    specs = gdn_state_specs(m)
    by_name = {s.name: s for s in specs}
    for need in ("conv_q", "conv_k", "conv_v", "ssm"):
        if need not in by_name:
            raise BindingError(f"row {index}: GDN StateSpecs lack {need!r} (have {sorted(by_name)})")
    W = m.conv_kernel
    channels = 0
    conv_dtypes = set()
    for name in ("conv_q", "conv_k", "conv_v"):
        s = by_name[name]
        heads, dim, taps_full = local_state_shape(s, tp)
        if taps_full != W:
            raise BindingError(f"{name}: declared window {taps_full} != conv_kernel {W}")
        if s.granularity != "per_request_slot" or s.reuse != "align":
            raise BindingError(f"{name}: cpr pools need per_request_slot/align, got {s.granularity}/{s.reuse}")
        channels += heads * dim
        conv_dtypes.add(s.dtype)
    if len(conv_dtypes) != 1:
        raise BindingError(f"conv specs disagree on dtype: {sorted(conv_dtypes)}")
    ssm = by_name["ssm"]
    # declared order (num_value_heads, key_head_dim, value_head_dim)
    hv_local, dk, dv = local_state_shape(ssm, tp)
    if ssm.granularity != "per_request_slot" or ssm.reuse != "align":
        raise BindingError(f"ssm: cpr pools need per_request_slot/align, got {ssm.granularity}/{ssm.reuse}")
    taps = W - 1
    conv_shape = (channels, taps) if conv_layout == "DS" else (taps, channels)
    hk_local = local_state_shape(by_name["conv_q"], tp)[0]
    local = {
        "num_key_heads": hk_local,
        "num_value_heads": hv_local,
        "key_head_dim": m.key_head_dim,
        "value_head_dim": m.value_head_dim,
        "conv_kernel": W,
    }
    return ProjectedGDNState(
        layer_ref=layer_ns(cfg, index),
        conv_shape=conv_shape,
        ssm_shape=(hv_local, dv, dk),
        conv_dtype=next(iter(conv_dtypes)),
        ssm_dtype=ssm.dtype,
        conv_channels=channels,
        taps=taps,
        conv_layout=conv_layout,
        ssm_axes=("num_value_heads", "value_head_dim", "key_head_dim"),
        local=local,
        specs=specs,
    )


@dataclass(frozen=True)
class ProjectedAttentionKV:
    """A ``softmax_gqa`` record's paged-KV facts for vLLM's ``Attention``/``FullAttentionSpec``."""

    layer_ref: str
    num_q_heads_local: int
    num_kv_heads_local: int
    head_dim: int
    v_head_dim: int
    kv_dtype: str


def project_attention_kv(cfg: ModelConfig, index: int, spec: Attn, *, tp: int) -> ProjectedAttentionKV:
    """Project a softmax row's paged KV onto vLLM's ``FullAttentionSpec`` geometry."""
    from ...common.state import attention_state_specs
    from ..parallel import local_state_shape

    if not isinstance(spec, Attn):
        raise BindingError(f"row {index} is not a softmax attention mixer")
    (kv,) = attention_state_specs(spec)
    if kv.dtype != KV_DTYPE:
        raise BindingError(f"attention.core kv_dtype pin is {KV_DTYPE!r}; the spec declares {kv.dtype} (A36)")
    if kv.granularity != "per_token_paged":
        raise BindingError(f"kv: paged attention needs per_token_paged, got {kv.granularity}")
    hk_local, d = local_state_shape(kv, tp)
    hq_local = divide_sharded(spec.num_q_heads, tp, col())
    return ProjectedAttentionKV(
        layer_ref=layer_ns(cfg, index),
        num_q_heads_local=hq_local,
        num_kv_heads_local=hk_local,
        head_dim=d,
        # one KV geometry: the key and the value entry share (kv heads, head dim) on every shipped
        # model, which is what the single ``kv`` StateSpec states.
        v_head_dim=d,
        kv_dtype=KV_DTYPE,
    )


def gdn_rows(cfg: ModelConfig) -> tuple[tuple[int, GdnSpec], ...]:
    """``(row index, spec)`` for every GDN decoder row -- what a host allocates cpr state for."""
    return tuple((i, m) for i, (m, _) in enumerate(decoder_rows(cfg)) if isinstance(m, GdnSpec))


def attention_rows(cfg: ModelConfig) -> tuple[tuple[int, Attn], ...]:
    """``(row index, spec)`` for every softmax decoder row -- what a host allocates paged KV for."""
    return tuple((i, m) for i, (m, _) in enumerate(decoder_rows(cfg)) if isinstance(m, Attn))


def vllm_mamba_state_shapes(cfg: ModelConfig, *, tp: int, conv_layout: str = "DS"):
    """``(conv_state_shape, temporal_state_shape)`` for vLLM's ``get_mamba_state_shape_from_config``.

    vLLM sizes ONE mamba page shape per model, so every GDN row must project to the same shapes;
    a hybrid whose GDN rows differ refuses (the design's per-(kind, shape-key) uniformity). Returns
    ``None`` for a model with no GDN rows (a dense hybrid-less model is never ``is_hybrid``).
    """
    rows = gdn_rows(cfg)
    if not rows:
        return None
    projs = [project_gdn_state(cfg, i, m, tp=tp, conv_layout=conv_layout) for i, m in rows]
    shapes = {(p.conv_shape, p.ssm_shape) for p in projs}
    if len(shapes) != 1:
        raise BindingError(f"GDN rows project to different state shapes: {sorted(shapes)}")
    conv_shape, ssm_shape = next(iter(shapes))
    return conv_shape, ssm_shape


def vllm_mamba_state_dtypes(cfg: ModelConfig):
    """``(conv dtype, ssm dtype)`` as torch dtypes, from the declared ``StateSpec`` dtypes."""
    from ...common.vocabulary import torch_dtype

    rows = gdn_rows(cfg)
    if not rows:
        return None
    projs = {(p.conv_dtype, p.ssm_dtype) for p in (project_gdn_state(cfg, i, m, tp=1) for i, m in rows)}
    if len(projs) != 1:
        raise BindingError(f"GDN rows disagree on state dtypes: {sorted(projs)}")
    conv_dt, ssm_dt = next(iter(projs))
    return torch_dtype(conv_dt), torch_dtype(ssm_dt)


def cpr_chunk_size(cfg: ModelConfig) -> int:
    """The ONE chunk size every GDN row pins (A28: the chunk phase anchors at per-request pos 0)."""
    sizes = {m.chunk_size for _, m in gdn_rows(cfg)}
    if len(sizes) != 1:
        raise BindingError(f"GDN rows pin different chunk sizes: {sorted(sizes)}")
    return int(next(iter(sizes)))


# ======================================================================================================
# SequenceContext translation
# ======================================================================================================


def collapse_mrope_positions(positions: torch.Tensor, *, check: bool = True) -> torch.Tensor:
    """vLLM feeds MRoPE positions as ``[3, T]``; for text-only requests the three rows coincide and the
    1-D ``Rope`` entry is exact (sharp edge 5). Refuses a request whose rows differ (image/video
    positions) unless ``check`` is off (stream capture forbids the D2H compare; the request TYPE guard
    still runs on every real forward)."""
    if positions.ndim == 2 and positions.shape[0] == 3:
        if check and not (torch.equal(positions[0], positions[1]) and torch.equal(positions[0], positions[2])):
            raise BindingError(
                "MRoPE sections differ -- this request carries image/video positions; the unified-model vLLM "
                "host is text-only in v1 (multimodal=None)"
            )
        return positions[0]
    if positions.ndim != 1:
        raise BindingError(f"positions must be [T] or [3, T], got {tuple(positions.shape)}")
    return positions


def cu_seqlens_from_query_start_loc(query_start_loc: torch.Tensor | None, num_tokens: int, device) -> torch.Tensor:
    """``[R+1]`` int32 request boundaries. With no metadata (vLLM's profiling/dummy run) the batch is
    one pseudo-request -- the dummy run's numerics are never observed, only its shapes."""
    if query_start_loc is None:
        return torch.tensor([0, int(num_tokens)], dtype=torch.int32, device=device)
    cu = query_start_loc
    if cu.ndim != 1 or cu.numel() < 2:
        raise BindingError(f"query_start_loc must be [R+1] with R >= 1, got {tuple(cu.shape)}")
    return cu.to(dtype=torch.int32)


def engine_sequence_context(
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    *,
    query_start_loc: torch.Tensor | None,
    max_query_len: int | None,
    max_seq_len: int | None = None,
    num_tokens: int,
    check_mrope: bool = True,
) -> SequenceContext:
    """Build the model's ``SequenceContext`` from what vLLM hands the model.

    ``max_query_len`` / ``max_seq_len`` are vLLM's own host-side numbers off the attention metadata.
    Without metadata (vLLM's profiling / dummy run) the batch is one pseudo-request of every token,
    whose numerics are never observed -- only its shapes.
    """
    from ...common import make_sequence_context

    pos = collapse_mrope_positions(positions, check=check_mrope)
    if pos.shape[0] != num_tokens:
        raise BindingError(f"positions [{pos.shape[0]}] != num_tokens {num_tokens}")
    cu = cu_seqlens_from_query_start_loc(query_start_loc, num_tokens, pos.device)
    max_q = int(max_query_len) if max_query_len is not None else int(num_tokens)
    return make_sequence_context(
        pos.to(torch.int64),
        cu,
        max_q=max_q,
        max_kv=None if max_seq_len is None else max(int(max_seq_len), max_q),
        input_ids=input_ids,
    )


def metadata_facts(attn_metadata) -> tuple[torch.Tensor | None, int | None, int | None, int | None]:
    """``(query_start_loc, max_query_len, max_seq_len, num_actual_tokens)`` read off ONE layer's
    metadata object -- a FlashAttention-style object (``query_start_loc``) or a GDN one
    (``non_spec_query_start_loc``)."""
    if attn_metadata is None:
        return None, None, None, None
    qsl = getattr(attn_metadata, "query_start_loc", None)
    if qsl is None:
        qsl = getattr(attn_metadata, "non_spec_query_start_loc", None)
    mql = getattr(attn_metadata, "max_query_len", None)
    if mql is None and qsl is not None:
        n_dec = getattr(attn_metadata, "num_decodes", None)
        n_pre = getattr(attn_metadata, "num_prefills", None)
        if n_dec is not None and n_pre is not None:
            mql = 1 if (n_pre == 0 and n_dec > 0) else None
    msl = getattr(attn_metadata, "max_seq_len", None)
    nat = getattr(attn_metadata, "num_actual_tokens", None)
    return (
        qsl,
        (int(mql) if mql is not None else None),
        (int(msl) if msl is not None else None),
        (int(nat) if nat is not None else None),
    )


# ======================================================================================================
# The attention binding over vLLM paged attention (CUSTOM varlen-ns1 backend)
# ======================================================================================================


class PagedAttentionBinding:
    """``(q, k, v, *, layer_ref, seq, out) -> None`` over vLLM's paged KV.

    Per layer_ref it holds vLLM's ``Attention`` module (which owns the KV cache and the backend impl;
    the CUSTOM varlen backend supplies the metadata builder and the paged layout). The call does the
    KV-cache write through vLLM's own seam (``unified_kv_cache_update``), then runs THE TRAINER'S KERNEL
    -- ``torch.nn.attention.varlen.varlen_attn_out`` on the FA3 impl, ``num_splits=1`` -- over the paged
    cache (``block_table`` / ``seqused_k`` from the metadata) into the CALLER'S ``out`` (A12 narrowing).

    Why the torch kernel and not vLLM's ``vllm_flash_attn`` FA3 (the bridge engine's kernel): TWO
    reasons, and the second is the one that holds for this model.

    * 2026-09-03 (M5, 98ac272): the seam probe ``examples/validation/gate_vllm_attention.py``
      showed the fork's decode-shaped call (q_len 1) diverging from the trainer's varlen at KV > 128
      keys for head_dim 64 (paged) and at any head_dim non-paged. That hazard is REAL but it is a
      head_dim-64 fact: Qwen3.5-35B-A3B and -9B have head_dim 256, and the 2026-09-06 re-probe at the
      production shards (hq 2/4/8/16 x hk 1/2/4 x d 256, block 16, shuffled block tables, prefill,
      chunked-prefill continuation, decode at every KV tile edge to 10240, decode and mixed batches --
      92 probes per geometry, negative controls red) found BOTH kernels bitwise at every d >= 128
      geometry and the d 64 red reproducing. The fork is not unsafe here.
    * The fork is also NOT FASTER here. Timed interleaved at the 35B's TP 8 shard (hq 2, hk 1, d 256,
      B 512): decode ctx 1024 208.6 vs 215.1 us, ctx 4096 734.8 vs 739.9 us, R 64/ctx 1024 47.1 vs
      47.6 us, prefill 5x2048 68.4 vs 71.4 us, 1x10240 243.2 vs 243.9 us, continuation 161.7 vs
      161.7 us (fork vs torch) -- and at the DAPO log-uniform 128..8192 decode mix the torch kernel is
      the faster one, 363.4 vs 427.7 us. The "3x at light decode" figure came from a geometry this
      model does not have.

    So the pin survives on the SIMPLER ground: one kernel at every site, the same wheel the trainer
    runs, nothing to discharge, no second path to gate -- not because the alternative was shown
    unsafe at this geometry. The kernel is a PINNED constant of this binding, not an env choice.
    """

    impl_id = "torch_varlen_fa3_ns1_paged"
    pins = {
        "kernel": "torch.nn.attention.varlen.varlen_attn_out",
        "num_splits": 1,
        "flash_impl": "FA3",
        "kv_dtype": KV_DTYPE,
        "backend": "CUSTOM",
        "window": "(-1, 0)",
    }

    def __init__(self) -> None:
        self._layers: dict[str, Any] = {}

    def bind(self, layer_ref: str, attn) -> None:
        if layer_ref in self._layers:
            raise BindingError(f"attention already bound for {layer_ref!r}")
        self._layers[layer_ref] = attn

    def layer(self, layer_ref: str):
        try:
            return self._layers[layer_ref]
        except KeyError:
            raise BindingError(f"no paged attention bound for layer_ref {layer_ref!r}") from None

    def layer_refs(self) -> tuple[str, ...]:
        return tuple(self._layers)

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, layer_ref: str, seq, out: torch.Tensor
    ) -> None:
        del seq  # vLLM's forward context carries this step's metadata; the seam is metadata-driven
        attn = self.layer(layer_ref)
        import torch.nn.attention.varlen as tv
        from torch.nn.attention import current_flash_attention_impl
        from vllm.model_executor.layers.attention.attention import (
            _encode_layer_name,
            get_attention_context,
            unified_kv_cache_update,
        )

        T = q.shape[0]
        query = q.reshape(T, attn.num_heads, attn.head_size)
        key = k.reshape(T, attn.num_kv_heads, attn.head_size)
        value = v.reshape(T, attn.num_kv_heads, attn.head_size_v)
        output = out.view(T, attn.num_heads, attn.head_size_v)
        if getattr(attn, "kv_sharing_target_layer_name", None) is not None:
            raise BindingError("cross-layer KV sharing is not part of the unified-model host")
        if getattr(attn, "calculate_kv_scales", False):
            raise BindingError("kv-scale calibration (fp8 KV) contradicts the bf16 kv_dtype pin (A36)")
        # 1. the KV-cache write, through vLLM's own seam (same op Attention.forward uses)
        if not attn.attn_backend.forward_includes_kv_cache_update:
            if attn.use_direct_call:
                unified_kv_cache_update(key, value, attn.layer_name)
            else:
                torch.ops.vllm.unified_kv_cache_update(key, value, _encode_layer_name(attn.layer_name))
        # 2. the trainer's kernel over the paged cache
        md, _layer, kv_cache, _slot = get_attention_context(attn.layer_name)
        if md is None:  # vLLM's metadata-less dummy run: shapes only
            output.zero_()
            return
        if current_flash_attention_impl() != "FA3":
            raise BindingError(f"torch flash impl is {current_flash_attention_impl()!r}; the pin is FA3")
        if not getattr(md, "causal", True) or getattr(md, "use_cascade", False):
            raise BindingError("non-causal / cascade attention is outside this binding")
        if str(getattr(attn, "kv_cache_dtype", "auto")).startswith("fp8"):
            raise BindingError("fp8 KV contradicts the bf16 kv_dtype pin (A36)")
        n = int(md.num_actual_tokens)
        key_cache, value_cache = split_paged_kv_cache(
            kv_cache,
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_size,
        )
        tv.varlen_attn_out(
            output[:n],
            query[:n],
            key_cache,
            value_cache,
            md.query_start_loc,
            None,
            int(md.max_query_len),
            int(md.max_seq_len),
            scale=float(attn.impl.scale),
            window_size=(-1, 0),
            enable_gqa=attn.num_heads > attn.num_kv_heads,
            seqused_k=md.seq_lens,
            block_table=md.block_table,
            num_splits=1,
        )
        if n < T:
            output[n:].zero_()

    def describe(self) -> dict:
        return {"impl_id": self.impl_id, "pins": dict(self.pins), "layers": list(self._layers)}


# ======================================================================================================
# StatePoolBinding over the cpr pools
# ======================================================================================================


#: State names the binding serves -> how they map onto the cpr pool tensors.
CPR_STATE_NAMES = ("conv_q", "conv_k", "conv_v", "ssm", "ssm_entry")


class CprStatePoolBinding:
    """``StatePoolBinding``: read/write the cpr state machine's per-request pools by (layer_ref, name).

    ``layer_ref -> state layer`` (an object exposing ``pool()`` -> ``CprGDN`` or None, and
    ``projection``). Rows are the engine slot ids of this step's requests, resolved through the
    pool's slot map: a caller that already knows them (SGLang's ``req_pool_indices``, unit tests,
    offline harnesses) passes ``state_slots=``; otherwise they come from this step's GDN metadata in
    vLLM's forward context.

    Names: ``conv_q``/``conv_k``/``conv_v`` are channel segments of the conv pool ``[rows, D, W-1]``
    viewed ``[N, heads, dim, W-1]``; ``ssm`` is the running fp32 state ``[N, HV, V, K]``; ``ssm_entry`` is
    the fp32 chunk-boundary entry state of the same shape (the cpr chain's ``reuse="align"`` anchor).
    """

    impl_id = "cpr_pool"

    def __init__(self) -> None:
        self._layers: dict[str, Any] = {}

    def bind(self, layer_ref: str, state_layer) -> None:
        if layer_ref in self._layers:
            raise BindingError(f"state pool already bound for {layer_ref!r}")
        self._layers[layer_ref] = state_layer

    def layer(self, layer_ref: str):
        try:
            return self._layers[layer_ref]
        except KeyError:
            raise BindingError(f"no state pool bound for layer_ref {layer_ref!r}") from None

    def layer_refs(self) -> tuple[str, ...]:
        return tuple(self._layers)

    def pool(self, layer_ref: str):
        """This layer's cpr pool. Always present: the state layer allocates it in ``__init__``
        (M7 V9 / design 00 section 2.5 "Pools"), so there is no not-yet-built state to guard."""
        return self.layer(layer_ref).pool()

    # -- row resolution -------------------------------------------------------------------------------
    def _slots(self, layer_ref: str, state_slots) -> torch.Tensor:
        if state_slots is not None:
            return torch.as_tensor(state_slots).to(torch.long)
        from .gdn_engine_patch import gdn_metadata

        md = gdn_metadata(self.layer(layer_ref).prefix)
        if md is None:
            raise BindingError("no GDN metadata in the forward context and no explicit state_slots argument")
        parts = []
        if md.num_decodes:
            parts.append(md.non_spec_state_indices_tensor[: md.num_decodes])
        if md.num_prefills and md.prefill_state_indices is not None:
            parts.append(md.prefill_state_indices)
        if not parts:
            raise BindingError("GDN metadata names no requests")
        return torch.cat(parts).to(torch.long)

    def rows(self, layer_ref: str, state_slots=None) -> torch.Tensor:
        """Pool rows (int64, device) of this step's requests; unknown slots resolve to the null row 0."""
        cc = self.pool(layer_ref)
        slots = self._slots(layer_ref, state_slots).to(cc.ssm_state.device)
        return cc._rows(slots)

    def _segment(self, layer_ref: str, name: str) -> tuple[int, int, int, int]:
        p = self.layer(layer_ref).projection
        hk, hv = p.local["num_key_heads"], p.local["num_value_heads"]
        dk, dv = p.local["key_head_dim"], p.local["value_head_dim"]
        kd = hk * dk
        if name == "conv_q":
            return 0, kd, hk, dk
        if name == "conv_k":
            return kd, 2 * kd, hk, dk
        if name == "conv_v":
            return 2 * kd, 2 * kd + hv * dv, hv, dv
        raise BindingError(f"{name!r} is not a conv segment")

    # -- protocol -------------------------------------------------------------------------------------
    def read(self, layer_ref: str, name: str, *, state_slots=None) -> torch.Tensor:
        if name not in CPR_STATE_NAMES:
            raise BindingError(f"unknown state name {name!r}; served: {CPR_STATE_NAMES}")
        cc = self.pool(layer_ref)
        rows = self.rows(layer_ref, state_slots)
        if name == "ssm":
            return cc.ssm_state[rows]
        if name == "ssm_entry":
            return cc.entry_state[rows]
        lo, hi, heads, dim = self._segment(layer_ref, name)
        seg = cc.conv_state[rows][:, lo:hi]  # [N, heads*dim, W-1]
        return seg.reshape(rows.shape[0], heads, dim, seg.shape[-1])

    def write(self, layer_ref: str, name: str, value: torch.Tensor, *, state_slots=None) -> None:
        if name not in CPR_STATE_NAMES:
            raise BindingError(f"unknown state name {name!r}; served: {CPR_STATE_NAMES}")
        cc = self.pool(layer_ref)
        rows = self.rows(layer_ref, state_slots)
        if bool((rows == 0).any()):
            raise BindingError("refusing to write the null row (a request with no mapped state row)")
        if name == "ssm":
            cc.ssm_state[rows] = value.to(cc.ssm_state.dtype)
            return
        if name == "ssm_entry":
            cc.entry_state[rows] = value.to(cc.entry_state.dtype)
            return
        lo, hi, heads, dim = self._segment(layer_ref, name)
        cur = cc.conv_state[rows]  # gather (copy)
        cur[:, lo:hi] = value.reshape(rows.shape[0], heads * dim, -1).to(cur.dtype)
        cc.conv_state[rows] = cur

    def describe(self) -> dict:
        return {"impl_id": self.impl_id, "layers": list(self._layers), "names": list(CPR_STATE_NAMES)}


__all__ = [
    "ENGINE_CASES",
    "KV_DTYPE",
    "BindingError",
    "divide_sharded",
    "ProjectedGDNState",
    "ProjectedAttentionKV",
    "project_gdn_state",
    "project_attention_kv",
    "gdn_rows",
    "attention_rows",
    "vllm_mamba_state_shapes",
    "vllm_mamba_state_dtypes",
    "cpr_chunk_size",
    "collapse_mrope_positions",
    "cu_seqlens_from_query_start_loc",
    "engine_sequence_context",
    "metadata_facts",
    "PagedAttentionBinding",
    "CprStatePoolBinding",
    "CPR_STATE_NAMES",
]
