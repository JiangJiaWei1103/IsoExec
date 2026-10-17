"""SGLang step metadata, paged attention and recurrent-state adapters. Pools use engine-owned slots
while component bindings retain IsoExec numerical recipes; engine imports are lazy.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from isoexec.ops.attention.spec import KV_DTYPE, NUM_SPLITS
from isoexec.schema import SequenceContext
from isoexec.runtimes.engine_surface import GdnLive
from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.projection import ProjectedGDNState
from isoexec.runtimes.vllm.bindings import (
    ENGINE_CASES,
    CprStatePoolBinding,
    ProjectedAttentionKV,
    attention_rows,
    cpr_chunk_size,
    divide_sharded,
    gdn_rows,
    project_attention_kv,
    project_gdn_state,
)

logger = logging.getLogger(__name__)

#: head dims at which the M7 seam gate certified sgl-kernel FA3 (prefill- and decode-shaped, page_size 1,
#: num_splits=1) bitwise against the trainer's varlen kernel up to 600 keys. head_dim 64 is RED (decode
#: beyond 128 keys) and therefore refused for the rider binding.
SGL_FA3_BITWISE_HEAD_DIMS: tuple[int, ...] = (128,)
SGL_FA3_RED_HEAD_DIMS: tuple[int, ...] = (64,)

#: forward modes this host serves; everything else refuses at forward time (A7: no spec decode; no idle
#: DP padding steps, A8; no split prefill).
SERVED_MODES: tuple[str, ...] = ("EXTEND", "DECODE")


# ForwardBatch -> step facts -> SequenceContext


@dataclass(frozen=True)
class StepFacts:
    """Everything the bindings need from one ``ForwardBatch``, read once."""

    mode: str  # "extend" | "decode"
    num_tokens: int
    batch_size: int
    req_pool_indices: torch.Tensor  # [B] device int -- the state slot ids
    req_pool_indices_cpu: tuple[int, ...]
    seq_lens: torch.Tensor  # [B] device int32: tokens per request including this step's
    seq_lens_cpu: tuple[int, ...]
    out_cache_loc: torch.Tensor  # [T] device: KV rows written this step
    positions: torch.Tensor  # [T] int64 absolute positions
    extend_seq_lens_cpu: tuple[int, ...] | None  # extend only: new tokens per request
    extend_prefix_lens_cpu: tuple[int, ...] | None  # extend only: cached prefix per request
    forward_batch: Any = None  # the live batch (SGLang's backends want it); never read by tests

    @property
    def query_lens(self) -> tuple[int, ...]:
        return self.extend_seq_lens_cpu if self.mode == "extend" else tuple([1] * self.batch_size)

    @property
    def max_query_len(self) -> int:
        return max(self.query_lens) if self.query_lens else 0

    @property
    def max_seq_len(self) -> int:
        return max(self.seq_lens_cpu) if self.seq_lens_cpu else 0

    @property
    def cu_seqlens_list(self) -> list[int]:
        return [0] + list(itertools.accumulate(self.query_lens))


def _as_int_tuple(x, n: int | None = None) -> tuple[int, ...]:
    if x is None:
        return tuple()
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    out = tuple(int(v) for v in x)
    if n is not None and len(out) != n:
        raise BindingError(f"expected {n} per-request entries, got {len(out)}")
    return out


def forward_mode_name(forward_mode) -> str:
    """``ForwardMode`` -> its name (an Enum in SGLang; anything with ``.name`` in tests)."""
    name = getattr(forward_mode, "name", None)
    if name is None:
        name = str(forward_mode).split(".")[-1]
    return str(name).upper()


def step_facts(forward_batch, *, allow_cached_prefix: bool = False) -> StepFacts:
    """Read ForwardBatch once into immutable step facts and reject unsupported modes. Cached-prefix
    extension is allowed only for models without GDN rows.
    """
    mode_name = forward_mode_name(forward_batch.forward_mode)
    if mode_name not in SERVED_MODES:
        raise BindingError(
            f"forward mode {mode_name} is not served by the unified-model SGLang host (served: {SERVED_MODES}; "
            "MIXED needs chunked prefill, TARGET_VERIFY/DRAFT_* need spec decode (A7), IDLE is a DP padding step (A8))"
        )
    mode = "extend" if mode_name == "EXTEND" else "decode"
    B = int(forward_batch.batch_size)
    input_ids = forward_batch.input_ids
    T = int(input_ids.shape[0])
    rpi = forward_batch.req_pool_indices
    seq_lens = forward_batch.seq_lens
    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    seq_lens_cpu_t = _as_int_tuple(seq_lens_cpu if seq_lens_cpu is not None else seq_lens, B)
    positions = forward_batch.positions
    if positions is None or int(positions.shape[0]) != T:
        raise BindingError(f"positions must be [T={T}], got {None if positions is None else tuple(positions.shape)}")
    ext_lens = ext_prefix = None
    if mode == "extend":
        ext_lens = _as_int_tuple(
            (
                forward_batch.extend_seq_lens_cpu
                if getattr(forward_batch, "extend_seq_lens_cpu", None) is not None
                else forward_batch.extend_seq_lens
            ),
            B,
        )
        pre = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if pre is None:
            pre = getattr(forward_batch, "extend_prefix_lens", None)
        ext_prefix = _as_int_tuple(pre, B) if pre is not None else tuple([0] * B)
        if sum(ext_lens) != T:
            raise BindingError(f"extend lengths {ext_lens} sum to {sum(ext_lens)} != num_tokens {T}")
        if any(p != 0 for p in ext_prefix) and not allow_cached_prefix:
            raise BindingError(
                f"an extend step carries cached prefixes {ext_prefix}: prefix caching / chunked prefill are refused "
                "for a config with GDN rows (the cpr chain cannot resume a prefix it did not scan; M7-S8 admits "
                "them for attention-only configs)"
            )
        for q, p, s in zip(ext_lens, ext_prefix, seq_lens_cpu_t):
            if q + p != s:
                raise BindingError(
                    f"extend length {q} + cached prefix {p} != seq_len {s} -- inconsistent batch "
                    "(seq_lens must count the cached prefix, which is what seqused_k hands the kernel)"
                )
    else:
        if T != B:
            raise BindingError(f"a decode step must carry one token per request: num_tokens={T}, batch_size={B}")
    return StepFacts(
        mode=mode,
        num_tokens=T,
        batch_size=B,
        req_pool_indices=rpi,
        req_pool_indices_cpu=_as_int_tuple(rpi, B),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens_cpu_t,
        out_cache_loc=forward_batch.out_cache_loc,
        positions=positions,
        extend_seq_lens_cpu=ext_lens,
        extend_prefix_lens_cpu=ext_prefix,
        forward_batch=forward_batch,
    )


def cu_seqlens_for(facts: StepFacts, device) -> torch.Tensor:
    return torch.tensor(facts.cu_seqlens_list, dtype=torch.int32, device=device)


def sequence_context(
    facts: StepFacts, input_ids: torch.Tensor | None, cu_seqlens: torch.Tensor | None = None
) -> SequenceContext:
    """Build sequence context from host-side step lengths and positions. An optional caller-owned
    cu_seqlens tensor must match the facts; captured decode supplies persistent offsets to avoid
    allocation and pageable H2D copies.
    """
    from isoexec.schema import make_sequence_context

    pos = facts.positions
    if pos.ndim != 1:
        raise BindingError(f"positions must be [T], got {tuple(pos.shape)}")
    if cu_seqlens is None:
        cu = cu_seqlens_for(facts, pos.device)
    else:
        cu = cu_seqlens
        want = facts.cu_seqlens_list
        if tuple(cu.shape) != (len(want),) or cu.dtype != torch.int32:
            raise BindingError(
                f"the supplied cu_seqlens is {tuple(cu.shape)}/{cu.dtype}; this step needs " f"[{len(want)}]/int32"
            )
    return make_sequence_context(
        pos.to(torch.int64),
        cu,
        max_q=facts.max_query_len,
        max_kv=max(facts.max_seq_len, facts.max_query_len),
        input_ids=input_ids,
    )


# paged-KV geometry over SGLang's token pool


def page_table_for(
    req_to_token: torch.Tensor, req_pool_indices: torch.Tensor, max_seq_len: int, page_size: int
) -> torch.Tensor:
    """Return int32 ``[B, ceil(max_seq_len / page_size)]`` page IDs. Sample page-aligned token rows
    and divide by page_size; at page_size=1, token rows are page IDs.
    """
    if page_size < 1:
        raise BindingError(f"page_size must be >= 1, got {page_size}")
    n_pages = (int(max_seq_len) + page_size - 1) // page_size
    rows = req_to_token[req_pool_indices.to(torch.long), : n_pages * page_size]
    if page_size == 1:
        return rows.to(torch.int32)
    return (rows[:, ::page_size] // page_size).to(torch.int32)


class DecodeCaptureBuffers(nn.Module):
    """Persistent decode geometry refilled in place outside the captured graph.

    The page table is capacity-sized; columns beyond seqused_k are unread. cu_q is a fixed
    arange buffer because decode has one query per request. max_seqlen_k is the static capacity
    bound, while seqused_k carries actual lengths; this widening is qualified for num_splits=1.
    """

    def __init__(self, *, max_bs: int, max_pages: int, page_size: int, device) -> None:
        super().__init__()
        if max_bs < 1 or max_pages < 1 or page_size < 1:
            raise BindingError(
                f"capture buffers need max_bs/max_pages/page_size >= 1, got {max_bs}/{max_pages}/{page_size}"
            )
        self.max_bs = int(max_bs)
        self.max_pages = int(max_pages)
        self.page_size = int(page_size)
        self.register_buffer(
            "page_table",
            torch.zeros((self.max_bs, self.max_pages), dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "cu_q",
            torch.arange(0, self.max_bs + 1, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "seqused_k",
            torch.zeros((self.max_bs,), dtype=torch.int32, device=device),
            persistent=False,
        )
        self.fills = 0

    @property
    def max_seqlen_k(self) -> int:
        """The static upper bound handed to the kernel in place of this step's true maximum."""
        return self.max_pages * self.page_size

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.page_table, self.cu_q, self.seqused_k))

    def fill(self, facts: StepFacts, req_to_token: torch.Tensor) -> None:
        """Refill the buffers in place for this decode step. Outside the graph, always."""
        if facts.mode != "decode":
            raise BindingError(f"the decode capture buffers were filled for a {facts.mode!r} step")
        B = facts.batch_size
        if B > self.max_bs:
            raise BindingError(
                f"decode batch {B} exceeds the captured maximum {self.max_bs}; the runner's "
                "can_run_graph must have routed this batch to the eager path"
            )
        n_pages = (int(facts.max_seq_len) + self.page_size - 1) // self.page_size
        if n_pages > self.max_pages:
            raise BindingError(
                f"a request holds {facts.max_seq_len} tokens, i.e. {n_pages} pages, but the page "
                f"table was built for {self.max_pages} (req_to_token's own width). The engine let a "
                "sequence past its context length"
            )
        idx = facts.req_pool_indices.to(torch.long)
        if self.page_size == 1:
            # The token rows are the page ids. One launch: index_select writes through the strided
            # view of the persistent table (verified: torch accepts a non-contiguous ``out``).
            torch.index_select(req_to_token[:, :n_pages], 0, idx, out=self.page_table[:B, :n_pages])
        else:
            rows = req_to_token[idx, : n_pages * self.page_size]
            self.page_table[:B, :n_pages].copy_(rows[:, :: self.page_size] // self.page_size)
        self.seqused_k[:B].copy_(facts.seq_lens)
        self.fills += 1

    def views(self, batch_size: int):
        """``(page_table, cu_q, seqused_k)`` for a batch of ``batch_size`` -- views of the same
        storage every step, which is what makes the captured kernel's pointers stay valid."""
        B = int(batch_size)
        return self.page_table[:B], self.cu_q[: B + 1], self.seqused_k[:B]

    def describe(self) -> dict:
        return {
            "max_bs": self.max_bs,
            "max_pages": self.max_pages,
            "page_size": self.page_size,
            "max_seqlen_k": self.max_seqlen_k,
            "bytes": self.bytes(),
            "fills": self.fills,
        }


def paged_kv_view(k_buffer: torch.Tensor, page_size: int, num_heads: int, head_dim: int) -> torch.Tensor:
    """``[N, H, D]`` (or ``[N, H*D]``) pool buffer -> ``[N / page_size, page_size, H, D]`` pages."""
    if k_buffer.shape[0] % page_size:
        raise BindingError(f"pool rows {k_buffer.shape[0]} are not a multiple of page_size {page_size}")
    return k_buffer.view(-1, page_size, num_heads, head_dim)


# The attention binding: the trainer's torch FA3 varlen kernel over SGLang's token pool (pinned)


class TorchVarlenOverSGLangKV:
    """Write step K/V through the engine pool and run the pinned paged-varlen kernel into
    caller-owned output. ``begin_step`` supplies pools and geometry; layer descriptors supply
    attention metadata.
    """

    impl_id = "torch_varlen_fa3_ns1_paged"
    #: Report material only: the impl declares no inputs, so none of this enters the digest.
    pins = {
        "kernel": "torch.nn.attention.varlen.varlen_attn_out",
        "kv_layout": "sglang_token_pool",
        "window": "(-1, 0)",
        "bitwise_equal_to": "varlen_custom",
        "evidence": "gate_sglang_attention.py: torch_paged1 BITWISE at every probed geometry/length",
    }

    def __init__(self) -> None:
        self._layers: dict[str, Any] = {}
        self._step: StepFacts | None = None
        self._pool = None
        self._req_to_token = None
        self._page_size = 1
        self._page_table: torch.Tensor | None = None
        self._cu_q: torch.Tensor | None = None
        self._seqused_k: torch.Tensor | None = None
        self._max_seqlen_k: int | None = None
        self._capture: DecodeCaptureBuffers | None = None
        self.calls = 0

    def bind(self, layer_ref: str, attn) -> None:
        if layer_ref in self._layers:
            raise BindingError(f"attention already bound for {layer_ref!r}")
        self._layers[layer_ref] = attn

    def layer(self, layer_ref: str):
        try:
            return self._layers[layer_ref]
        except KeyError:
            raise BindingError(f"no attention bound for layer_ref {layer_ref!r}") from None

    def layer_refs(self) -> tuple[str, ...]:
        return tuple(self._layers)

    def begin_step(
        self,
        facts: StepFacts,
        pool,
        req_to_token: torch.Tensor,
        page_size: int,
        capture: "DecodeCaptureBuffers | None" = None,
    ) -> None:
        """Publish pools and step geometry. Refill persistent decode-capture buffers in place when
        supplied; eager mode allocates step-local geometry.
        """
        self._step, self._pool, self._req_to_token, self._page_size = facts, pool, req_to_token, int(page_size)
        self._page_table = self._cu_q = self._seqused_k = None
        self._max_seqlen_k = None
        self._capture = capture
        if capture is None:
            return
        if capture.page_size != self._page_size:
            raise BindingError(f"capture buffers are page_size {capture.page_size}, this step is {self._page_size}")
        capture.fill(facts, req_to_token)
        self._page_table, self._cu_q, self._seqused_k = capture.views(facts.batch_size)
        # The STATIC bound, not this step's true maximum: a python int is baked into the captured
        # kernel. `seqused_k` carries the truth (see DecodeCaptureBuffers).
        self._max_seqlen_k = capture.max_seqlen_k

    def end_step(self) -> None:
        self._step = self._pool = self._req_to_token = None
        self._page_table = self._cu_q = self._seqused_k = None
        self._max_seqlen_k = None
        self._capture = None

    def _geometry(self, device):
        st = self._step
        if st is None:
            raise BindingError("attention reached outside a step (begin_step not called)")
        if self._page_table is None:
            self._page_table = page_table_for(self._req_to_token, st.req_pool_indices, st.max_seq_len, self._page_size)
            self._cu_q = cu_seqlens_for(st, device)
            self._seqused_k = st.seq_lens.to(torch.int32)
            self._max_seqlen_k = int(st.max_seq_len)
        return st, self._page_table, self._cu_q, self._seqused_k, self._max_seqlen_k

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, layer_ref: str, seq, out: torch.Tensor
    ) -> None:
        """By ``layer_ref``. Kept for callers that hold the reference rather than the descriptor."""
        del seq  # the step facts carry this step's geometry
        self.run(q, k, v, self.layer(layer_ref), out)

    def run(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn, out: torch.Tensor) -> None:
        """Execute attention for a RadixAttention descriptor. Output may be ``[T, hq, dv]`` or its
        flattened view; the kernel writes the same storage.
        """
        import torch.nn.attention.varlen as tv
        from torch.nn.attention import current_flash_attention_impl

        st, bt, cu_q, seqused_k, max_seqlen_k = self._geometry(q.device)
        T = q.shape[0]
        hq, hk, d, dv = attn.tp_q_head_num, attn.tp_k_head_num, attn.qk_head_dim, attn.v_head_dim
        query = q.reshape(T, hq, d)
        key = k.reshape(T, hk, d)
        value = v.reshape(T, hk, dv)
        output = out.view(T, hq, dv)
        if current_flash_attention_impl() != "FA3":
            raise BindingError(f"torch flash impl is {current_flash_attention_impl()!r}; the pin is FA3")
        if key.dtype != torch.bfloat16 or getattr(self._pool, "dtype", torch.bfloat16) != torch.bfloat16:
            raise BindingError(
                f"kv_dtype pin is {KV_DTYPE} (A36); got k {key.dtype} / pool {getattr(self._pool, 'dtype', None)}"
            )
        # 1. the KV write, through SGLang's own pool seam (what its backends call)
        self._pool.set_kv_buffer(attn, st.out_cache_loc, key, value)
        # 2. the trainer's kernel over the pool viewed as pages
        k_buf, v_buf = self._pool.get_kv_buffer(attn.layer_id)
        kc = paged_kv_view(k_buf, self._page_size, hk, d)
        vc = paged_kv_view(v_buf, self._page_size, hk, dv)
        tv.varlen_attn_out(
            output,
            query,
            kc,
            vc,
            cu_q,
            None,
            int(st.max_query_len),
            int(max_seqlen_k),
            scale=float(attn.scaling),
            window_size=(-1, 0),
            enable_gqa=hq > hk,
            seqused_k=seqused_k,
            block_table=bt,
            num_splits=NUM_SPLITS,
        )
        self.calls += 1

    def describe(self) -> dict:
        return {"impl_id": self.impl_id, "pins": dict(self.pins), "layers": list(self._layers), "calls": self.calls}


# The attention binding riding SGLang's own FA3 backend (design 04 section 4 item 3), evidence-gated


def sgl_fa3_admissible(head_dim: int) -> str | None:
    """Reason the SGLang-FA3 rider is refused for ``head_dim`` (None = admitted). The domain is the seam
    gate's evidence, nothing else."""
    if head_dim in SGL_FA3_BITWISE_HEAD_DIMS:
        return None
    if head_dim in SGL_FA3_RED_HEAD_DIMS:
        return (
            f"sgl-kernel FA3 decode-shaped attention is NOT bitwise with the trainer kernel at head_dim {head_dim} "
            "beyond 128 keys (gate_sglang_attention.py); the pinned binding is torch_varlen_fa3_ns1_paged"
        )
    return f"sgl-kernel FA3 has no seam evidence at head_dim {head_dim}; certified: {SGL_FA3_BITWISE_HEAD_DIMS}"


class SGLangFA3Binding:
    """The attention binding riding SGLang's FA3 backend (``get_attn_backend().forward``: KV write + kernel),
    admitted only inside the seam gate's evidence domain."""

    impl_id = "sgl_fa3_kvcache_ns1"
    #: Report material only: the impl declares no inputs, so none of this enters the digest.
    pins = {
        "kernel": "sgl_kernel.flash_attn.flash_attn_with_kvcache",
        "deterministic_inference": True,
        "bitwise_equal_to": "varlen_custom",
        "evidence_domain": {"head_dim": list(SGL_FA3_BITWISE_HEAD_DIMS)},
    }

    def __init__(self) -> None:
        self._layers: dict[str, Any] = {}
        self._step: StepFacts | None = None
        self.calls = 0

    def bind(self, layer_ref: str, attn) -> None:
        reason = sgl_fa3_admissible(int(attn.qk_head_dim))
        if reason:
            raise BindingError(f"{layer_ref}: {reason}")
        if layer_ref in self._layers:
            raise BindingError(f"attention already bound for {layer_ref!r}")
        self._layers[layer_ref] = attn

    def layer(self, layer_ref: str):
        try:
            return self._layers[layer_ref]
        except KeyError:
            raise BindingError(f"no attention bound for layer_ref {layer_ref!r}") from None

    def layer_refs(self) -> tuple[str, ...]:
        return tuple(self._layers)

    def begin_step(self, facts: StepFacts, pool=None, req_to_token=None, page_size: int = 1) -> None:
        del pool, req_to_token, page_size
        self._step = facts

    def end_step(self) -> None:
        self._step = None

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, layer_ref: str, seq, out: torch.Tensor
    ) -> None:
        del seq
        from sglang.srt.model_executor.forward_context import get_attn_backend

        attn = self.layer(layer_ref)
        if self._step is None:
            raise BindingError("attention reached outside a step (begin_step not called)")
        T = q.shape[0]
        o = get_attn_backend().forward(
            q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1), attn, self._step.forward_batch, save_kv_cache=True
        )
        out.view(T, -1).copy_(o.view(T, -1))
        self.calls += 1

    def describe(self) -> dict:
        return {"impl_id": self.impl_id, "pins": dict(self.pins), "layers": list(self._layers), "calls": self.calls}


ATTENTION_BINDINGS = {
    TorchVarlenOverSGLangKV.impl_id: TorchVarlenOverSGLangKV,
    SGLangFA3Binding.impl_id: SGLangFA3Binding,
}
DEFAULT_ATTENTION_IMPL = TorchVarlenOverSGLangKV.impl_id


# the GDN state layer: one record's cpr pool keyed by SGLang's req_pool_indices


class SGLangGDNStateLayer(nn.Module):
    """Own one CPR pool keyed by SGLang request-pool indices. Allocate from live local geometry and
    pinned request capacity during model load.

    Register every pool tensor as a nonpersistent buffer so memory accounting and release/resume
    include it without adding checkpoint state. SGLang's separate mamba pool remains allocated
    for hybrid scheduling but is unused by this core.
    """

    def __init__(
        self,
        *,
        prefix: str,
        live: GdnLive,
        projection: ProjectedGDNState,
        chunk_size: int,
        capacity: int,
        lazy_resync: bool = False,
    ):
        super().__init__()
        self.prefix = prefix
        # a list, not a submodule: the mixer's params must not be double-registered
        self._live = [live]
        self.projection = projection
        self.chunk_size = int(chunk_size)
        self.capacity = int(capacity)
        self.lazy_resync = bool(lazy_resync)
        self.calls = {"prefill": 0, "decode": 0}
        # name on the pool -> name of the buffer registered for it, filled by `_register_pool_tensor`
        # while the pool constructor runs (see `_build_pool`).
        self._pool_buffers: dict[str, str] = {}
        self._cc = self._build_pool()

    def pool(self):
        return self._cc

    def _build_pool(self):
        """Allocate the pool once after sharding, using live local head geometry and pinned
        capacity. Request-pool indices must remain within that capacity.
        """
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

        from isoexec.ops.gdn import build_state_pool as build_pool

        if int(FLA_CHUNK_SIZE) != self.chunk_size:
            raise BindingError(
                f"{self.prefix}: selected gdn.core chunk_size {self.chunk_size} "
                f"!= SGLang's pinned chunk {FLA_CHUNK_SIZE}"
            )
        live = self._live[0]
        conv_weight = live.conv_weight()  # [D, W]
        if conv_weight.is_meta:
            raise BindingError(
                f"{self.prefix}: the pool is allocated in __init__ and sized off the LIVE parameters, "
                "so the state layer must be constructed after shard() (bind(), not build)"
            )
        dk, dv = live.key_head_dim, live.value_head_dim
        hk_local, hv_local = live.key_heads, live.value_heads
        cc = build_pool(
            max_num_seqs=self.capacity,
            slot_map_hint=self.capacity,
            chunk_size=self.chunk_size,
            on_alloc=self._register_pool_tensor,
            conv_weight=conv_weight,
            conv_bias=None,
            A_log=live.a_log(),
            dt_bias=live.dt_bias(),
            num_k_heads=hk_local,
            head_k_dim=dk,
            num_v_heads=hv_local,
            head_v_dim=dv,
            activation="silu",
            dtype=conv_weight.dtype,
            device=conv_weight.device,
        )
        # Capture mode moves boundary resync to the pre-forward driver; eager mode
        # keeps the pool's device-to-host boundary check inside decode.
        cc.lazy_resync = self.lazy_resync
        logger.info(
            "[isoexec-sglang] %s: %s pool built in __init__ "
            "(C=%d, capacity=%d, buffers=%d, bytes=%d, lazy_resync=%s)",
            self.prefix,
            type(cc).__name__,
            self.chunk_size,
            self.capacity,
            len(self._pool_buffers),
            self._pool_bytes_of(cc),
            self.lazy_resync,
        )
        return cc

    def _register_pool_tensor(self, name: str, tensor: torch.Tensor) -> None:
        """Register each pool allocation as a nonpersistent buffer, replacing prior registrations
        when republished. named_buffers retains it for release/resume while state_dict excludes
        request scratch.
        """
        buf = "cpr_" + name.lstrip("_")
        self.register_buffer(buf, tensor, persistent=False)
        self._pool_buffers[name] = buf

    def assert_pool_buffers_current(self) -> None:
        """Check buffer identity against the live pool before execution so release/resume cannot
        restore stale tensors.
        """
        for name, buf in self._pool_buffers.items():
            if getattr(self._cc, name) is not self._buffers[buf]:
                raise BindingError(
                    f"{self.prefix}: the cpr pool's {name!r} is no longer the tensor registered as "
                    f"buffer {buf!r}. Something assigned it without going through "
                    "RecurrentGDN._publish, so release/resume would export and restore the wrong tensor"
                )

    def _pool_bytes_of(self, cc) -> int:
        seen, total = set(), 0
        for name in self._pool_buffers:
            t = getattr(cc, name)
            key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
            if key in seen:
                continue
            seen.add(key)
            total += t.numel() * t.element_size()
        return total

    def pool_bytes(self) -> int:
        """Device bytes this layer's pool holds -- what the weight-load memory delta now includes."""
        return self._pool_bytes_of(self._cc)

    def pool_with_live_weights(self):
        """Rebind live mixer weights before returning the pool for boundary resync. Weight updates
        must reach A_log/dt_bias preprocessing.
        """
        return self._state()

    def _state(self):
        """The pool, with the mixer's live weights rebound.

        Read every call rather than captured at build: weight sync rebinds ``.data``, and a captured
        tensor would pin the pre-update weights (design 04 section 6: derived caches follow
        weight_version). Allocates nothing.
        """
        self.assert_pool_buffers_current()
        live = self._live[0]
        self._cc.conv_weight, self._cc.conv_bias = live.conv_weight(), None
        self._cc.A_log, self._cc.dt_bias = live.a_log(), live.dt_bias()
        return self._cc

    @torch.no_grad()
    def core(self, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, facts: StepFacts) -> torch.Tensor:
        """``mixed_qkv [T, D]`` PRE-conv (q|k|v), ``a``/``b`` ``[T, HV]`` -> ``o [T, HV, DV]``."""
        from isoexec.ops.gdn import defer_ab

        cc = self._state()
        if not defer_ab(cc):
            a, b = a.contiguous(), b.contiguous()
        slots = facts.req_pool_indices.to(torch.long)
        if facts.mode == "decode":
            self.calls["decode"] += 1
            return cc.decode(slots, mixed_qkv, a, b)
        self.calls["prefill"] += 1
        qsl = facts.cu_seqlens_list
        has_init = [p > 0 for p in (facts.extend_prefix_lens_cpu or ())]
        if any(has_init):
            raise BindingError("cpr prefill with a cached prefix (refused at step_facts; unreachable)")
        cu = torch.tensor(qsl, dtype=torch.int32, device=mixed_qkv.device)
        return cc.prefill(
            slots,
            list(facts.req_pool_indices_cpu),
            mixed_qkv,
            a,
            b,
            qsl,
            has_initial_state=has_init,
            conv_metadata=None,
            prefill_query_start_loc=cu,
        )

    def describe(self) -> dict:
        return {
            "prefix": self.prefix,
            "chunk_size": self.chunk_size,
            "capacity": self.capacity,
            "lazy_resync": self.lazy_resync,
            "built": self._cc is not None,
            "pool_buffers": len(self._pool_buffers),
            "pool_bytes": self.pool_bytes(),
            "calls": dict(self.calls),
        }


__all__ = [
    "ENGINE_CASES",
    "KV_DTYPE",
    "BindingError",
    "CprStatePoolBinding",
    "ProjectedAttentionKV",
    "ProjectedGDNState",
    "attention_rows",
    "cpr_chunk_size",
    "divide_sharded",
    "gdn_rows",
    "project_attention_kv",
    "project_gdn_state",
    "SERVED_MODES",
    "SGL_FA3_BITWISE_HEAD_DIMS",
    "SGL_FA3_RED_HEAD_DIMS",
    "StepFacts",
    "forward_mode_name",
    "step_facts",
    "cu_seqlens_for",
    "sequence_context",
    "page_table_for",
    "paged_kv_view",
    "DecodeCaptureBuffers",
    "TorchVarlenOverSGLangKV",
    "SGLangFA3Binding",
    "sgl_fa3_admissible",
    "ATTENTION_BINDINGS",
    "DEFAULT_ATTENTION_IMPL",
    "SGLangGDNStateLayer",
]
