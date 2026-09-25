"""vLLM bindings for the unified model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from ...ops.attention.spec import KV_DTYPE
from ...ops.attention.paged_kv import split_paged_kv_cache

from ...schema.state import gdn_state_specs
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

# The one engine refusal, declared beside the engine-neutral machinery rather than in either
# host's package: ``sglang/bindings.py`` used to take it out of THIS module, which made one host
# the home of the other host's refusal class.
from ..engine_ops import BindingError

# The engine cases this host serves (design 04 section 2 item 5).
ENGINE_CASES: tuple[str, str] = ("engine_prefill", "engine_decode")


# Project declared state into vLLM layouts.


def divide_sharded(n: int, tp: int, shard: ShardAxis) -> int:
    """Compute a local dimension using the same split or unit-replication policy as sharding."""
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
    """Describe GDN state using the recurrent pool and vLLM allocator layouts."""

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
        if s.granularity != "per_request" or s.reuse != "align":
            raise BindingError(f"{name}: cpr pools need per_request/align, got {s.granularity}/{s.reuse}")
        channels += heads * dim
        conv_dtypes.add(s.dtype)
    if len(conv_dtypes) != 1:
        raise BindingError(f"conv specs disagree on dtype: {sorted(conv_dtypes)}")
    ssm = by_name["ssm"]
    # declared order (num_value_heads, key_head_dim, value_head_dim)
    hv_local, dk, dv = local_state_shape(ssm, tp)
    if ssm.granularity != "per_request" or ssm.reuse != "align":
        raise BindingError(f"ssm: cpr pools need per_request/align, got {ssm.granularity}/{ssm.reuse}")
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
    from ...schema.state import attention_state_specs
    from ..parallel import local_state_shape

    if not isinstance(spec, Attn):
        raise BindingError(f"row {index} is not a softmax attention mixer")
    (kv,) = attention_state_specs(spec)
    if kv.dtype != KV_DTYPE:
        raise BindingError(f"attention.core kv_dtype pin is {KV_DTYPE!r}; the spec declares {kv.dtype} (A36)")
    if kv.granularity != "per_token":
        raise BindingError(f"kv: paged attention needs per_token, got {kv.granularity}")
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
    """Return the convolution and temporal state shapes expected by vLLM."""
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
    from ...schema import torch_dtype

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


# Translate sequence metadata.


def collapse_mrope_positions(positions: torch.Tensor, *, check: bool = True) -> torch.Tensor:
    """Collapse identical text-only MRoPE position rows to one dimension."""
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
    """Build the model's `SequenceContext` from what vLLM hands the model."""
    from ...schema import make_sequence_context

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


# Bind attention to vLLM's paged cache.


class PagedAttentionBinding:
    """Run attention against vLLM's paged KV cache."""

    impl_id = "torch_varlen_fa3_ns1_paged"
    #: Report material only: the impl declares no inputs, so none of this enters the digest.
    pins = {
        "kernel": "torch.nn.attention.varlen.varlen_attn_out",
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


# Bind recurrent state to per-request pools.


#: State names the binding serves -> how they map onto the cpr pool tensors.
CPR_STATE_NAMES = ("conv_q", "conv_k", "conv_v", "ssm", "ssm_entry")


class CprStatePoolBinding:
    """Read and update per-request recurrent state through the bound GDN pool."""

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
