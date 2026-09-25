"""SGLang bindings for the unified model (design 04 section 4).

Host-side, free of model math. REUSED from the vLLM host (``runtimes/vllm/bindings.py``) because
the seams are the same: the StateSpec projections (``project_gdn_state`` / ``project_attention_kv``),
``CprStatePoolBinding`` (rows come from the ``state_slots`` this host passes explicitly),
``divide_sharded``. NEW here:

* **Step facts.** SGLang hands the model ``input_ids [T]``, ``positions [T]`` and a ``ForwardBatch``;
  ``step_facts`` reads the batch ONCE into a frozen ``StepFacts`` (mode, request slots, lengths, KV write
  locations) that every binding of the step consumes -- pure attribute reads, CPU-testable on a
  namespace-shaped batch. ``sequence_context`` turns it into the ONE ``SequenceContext`` of schema section 8
  (``cu_seqlens`` from the extend lengths; a decode step is one token per request).
* **Attention.** ``TorchVarlenOverSGLangKV`` (the PINNED binding, impl ``torch_varlen_fa3_ns1_paged``):
  the KV write goes through SGLang's own pool seam (``token_to_kv_pool.set_kv_buffer``), then THE TRAINER'S
  KERNEL -- ``torch.nn.attention.varlen.varlen_attn_out`` on FA3, ``num_splits=1`` -- reads the pool as
  ``page_size``-sized pages (``page_table`` from ``req_to_token``) into the CALLER'S ``out`` (A12).
  ``SGLangFA3Binding`` (impl ``sgl_fa3_kvcache_ns1``) rides SGLang's FA3 backend as design 04 section 4
  item 3 allows, but only where the seam gate certified it bitwise (``SGL_FA3_BITWISE_HEAD_DIMS``): the
  M7 probe (the SGLang attention gate retained on the ``debug`` branch) found sgl-kernel's FA3 decode-shaped
  call (q_len 1) diverges from the trainer kernel at head_dim 64 beyond 128 keys -- the same class of red
  M5 found in vLLM's fork -- while head_dim 128 was bitwise at every probed length.
* **GDN state.** ``SGLangGDNStateLayer`` owns one record's cpr pool (``ops/gdn/gdn_sm90/gdn_cpr_state``, REUSED:
  chunk phase anchored at per-request position 0, A28) keyed by SGLang's ``req_pool_indices`` as the
  slot id, and drives ``prefill`` / ``decode`` straight off the step facts (no vLLM metadata shim).

Importing this module has no side effects (A20); SGLang is imported lazily inside the calls that need it.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ...ops.attention.spec import KV_DTYPE, NUM_SPLITS
from ...schema import SequenceContext
from ..engine_surface import GdnLive
from ..engine_ops import BindingError
from ..vllm.bindings import (
    ENGINE_CASES,
    CprStatePoolBinding,
    ProjectedAttentionKV,
    ProjectedGDNState,
    attention_rows,
    cpr_chunk_size,
    divide_sharded,
    gdn_rows,
    project_attention_kv,
    project_gdn_state,
)

logger = logging.getLogger(__name__)

#: head dims at which the M7 seam gate certified sgl-kernel FA3 (prefill- AND decode-shaped, page_size 1,
#: num_splits=1) bitwise against the trainer's varlen kernel up to 600 keys. head_dim 64 is RED (decode
#: beyond 128 keys) and therefore refused for the rider binding.
SGL_FA3_BITWISE_HEAD_DIMS: tuple[int, ...] = (128,)
SGL_FA3_RED_HEAD_DIMS: tuple[int, ...] = (64,)

#: forward modes this host serves; everything else refuses at forward time (A7: no spec decode; no idle
#: DP padding steps, A8; no split prefill).
SERVED_MODES: tuple[str, ...] = ("EXTEND", "DECODE")


# ======================================================================================================
# ForwardBatch -> step facts -> SequenceContext
# ======================================================================================================


@dataclass(frozen=True)
class StepFacts:
    """Everything the bindings need from one ``ForwardBatch``, read once."""

    mode: str  # "extend" | "decode"
    num_tokens: int
    batch_size: int
    req_pool_indices: torch.Tensor  # [B] device int -- the state slot ids
    req_pool_indices_cpu: tuple[int, ...]
    seq_lens: torch.Tensor  # [B] device int32: tokens per request INCLUDING this step's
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
    """Read one ``ForwardBatch`` into ``StepFacts``. Refuses modes outside ``SERVED_MODES``.

    ``allow_cached_prefix`` is the model's answer, not a knob: ``False`` (the default, and what every
    config with GDN rows gets) refuses any extend carrying a cached prefix, because the cpr chain
    cannot resume a prefix it did not scan and a prefix reaching here would mean the scheduler snuck
    one in past ``install_refusals``. ``True`` is set by the attention backend for an attention-only
    config (M7-S8), where a cached prefix is exactly the shape the paged varlen kernel already
    serves: the page table names the cached rows, ``seqused_k`` carries the full length, and
    ``cu_seqlens`` carries only this step's new tokens.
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
    """The model's ``SequenceContext`` for this step.

    ``max_q`` / ``max_kv`` are ``StepFacts``' own host-side numbers (SGLang keeps the per-request
    query and sequence lengths on the CPU), so no attention layer ever reduces ``cu_seqlens`` on the
    device. The request slot ids are NOT carried here: they ride ``StepFacts.req_pool_indices``,
    which the GDN core closure already receives.

    ``cu_seqlens`` overrides the per-step ``torch.tensor(...)`` build with a caller-owned tensor. A
    captured decode graph needs that: building the offsets from a python list is a pageable H2D copy,
    which is not stream-capturable, and a fresh tensor would give the captured kernels an address that
    dies with the step. ``DecodeCaptureBuffers.cu_q`` is the persistent tensor the backend passes, and
    it is ``arange(bs + 1)`` -- exactly what this function would have built for a decode step, which is
    why the override cannot move a value. Refused when it disagrees with ``facts``.
    """
    from ...schema import make_sequence_context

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


# ======================================================================================================
# paged-KV geometry over SGLang's token pool
# ======================================================================================================


def page_table_for(
    req_to_token: torch.Tensor, req_pool_indices: torch.Tensor, max_seq_len: int, page_size: int
) -> torch.Tensor:
    """``[B, ceil(max_seq_len / page_size)]`` int32 page ids for the trainer's paged varlen kernel.

    SGLang stores KV per TOKEN (``req_to_token[req, i]`` is token i's row in the pool) and allocates
    page-aligned when ``page_size > 1``: a page's tokens occupy ``page_size`` consecutive rows, so the page id
    is ``row // page_size`` sampled at every ``page_size``-th token. With ``page_size == 1`` the token rows ARE
    the page ids -- the layout the M7 seam gate certified bitwise for the torch kernel.
    """
    if page_size < 1:
        raise BindingError(f"page_size must be >= 1, got {page_size}")
    n_pages = (int(max_seq_len) + page_size - 1) // page_size
    rows = req_to_token[req_pool_indices.to(torch.long), : n_pages * page_size]
    if page_size == 1:
        return rows.to(torch.int32)
    return (rows[:, ::page_size] // page_size).to(torch.int32)


class DecodeCaptureBuffers(nn.Module):
    """The decode geometry the CAPTURED graph reads by ADDRESS, allocated once (M7-S1 capture).

    A CUDA graph records the pointers its kernels were given, not the tensors. ``_geometry`` built a
    fresh page table, a fresh ``cu_seqlens`` and a fresh ``seqused_k`` on every step, so a captured
    replay would read three buffers that belonged to the capture-time step and have since been freed
    or reused. Every one of them therefore moves into a tensor that is allocated ONCE, at
    ``init_cuda_graph_state(max_bs, max_num_tokens)``, and refilled IN PLACE outside the graph
    (``init_forward_metadata_out_graph``, which the runner calls at capture, at replay and eagerly).

    Three things about the shapes are load-bearing:

    * ``page_table`` is ``[max_bs, max_pages]`` with ``max_pages = req_to_token.shape[1]`` (SGLang's
      per-request token capacity, i.e. ``max_context_len`` in pages). The kernel reads only
      ``ceil(seqused_k[b] / page_size)`` entries of row ``b``, so the columns past this step's longest
      sequence are never read and may hold an earlier step's ids. The fill is ONE launch --
      ``torch.index_select(..., out=page_table[:B, :n])`` writes straight into the strided view --
      so capture costs no extra launch here.
    * ``cu_q`` is ``arange(max_bs + 1)`` and is **never refilled**: a decode step is one query token
      per request, so its offsets are ``[0, 1, ..., B]`` for every step at that batch size. Both the
      attention kernel's ``cu_seqlens_q`` and the model's ``SequenceContext.cu_seqlens`` read
      ``cu_q[: B + 1]``, which removes the two per-step pageable H2D copies the eager path pays.
    * ``max_seqlen_k`` is the STATIC bound ``max_pages * page_size``, not this step's true maximum. A
      python int is baked into the captured kernel, so it must be a bound no schedule may depend on;
      ``seqused_k`` carries the truth. That widening is bitwise at ``num_splits=1`` -- measured over
      160 geometry/length cases (M7-SGLANG-REPORT-part3 section 1.2) -- and the gate re-proves it end to end.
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
        """Refill the buffers in place for THIS decode step. Outside the graph, always."""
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
            # The token rows ARE the page ids. One launch: index_select writes through the strided
            # view of the persistent table (verified: torch accepts a non-contiguous ``out``).
            torch.index_select(req_to_token[:, :n_pages], 0, idx, out=self.page_table[:B, :n_pages])
        else:
            rows = req_to_token[idx, : n_pages * self.page_size]
            self.page_table[:B, :n_pages].copy_(rows[:, :: self.page_size] // self.page_size)
        self.seqused_k[:B].copy_(facts.seq_lens)
        self.fills += 1

    def views(self, batch_size: int):
        """``(page_table, cu_q, seqused_k)`` for a batch of ``batch_size`` -- views of the SAME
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


# ======================================================================================================
# The attention binding: the trainer's torch FA3 varlen kernel over SGLang's token pool (PINNED)
# ======================================================================================================


class TorchVarlenOverSGLangKV:
    """``(q, k, v, *, layer_ref, seq, out) -> None`` over SGLang's paged KV.

    Per layer_ref it holds SGLang's ``RadixAttention`` (no parameters; the ``layer_id`` / head geometry /
    scale the pool and backends key on). Per step the wrapper calls ``begin_step(facts, pool, req_to_token,
    page_size)``; the call writes this step's K/V rows through the pool's own seam and runs the trainer's
    kernel over the pages into the caller's ``out``.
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
        """Publish this step's pools and geometry source.

        ``capture`` is the backend's persistent :class:`DecodeCaptureBuffers` and is passed for a
        DECODE step of a capturing deployment -- at capture, at replay, and for a decode batch size
        with no captured graph. The buffers are refilled HERE, in place, so the addresses the
        captured kernel holds stay the live ones; ``None`` keeps the per-step allocation the eager
        deployment has always used, which is what makes "capture off" byte-for-byte the old path.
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
        """The kernel, by ``RadixAttention`` descriptor -- what the registered ``AttentionBackend``
        (``attn_backend.IsoExecAttentionBackend``) calls from ``forward_extend`` / ``forward_decode``.

        The backend receives the descriptor, not a layer reference, so this is the entry that does the
        work; ``__call__`` is a thin lookup in front of it. ``out`` may be ``[T, hq, dv]`` or
        ``[T, hq*dv]`` -- the same storage either way, and the kernel writes through the ``[T, hq, dv]``
        view below, so which one the caller allocated cannot move a bit.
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


# ======================================================================================================
# The attention binding riding SGLang's own FA3 backend (design 04 section 4 item 3), evidence-gated
# ======================================================================================================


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


# ======================================================================================================
# the GDN state layer: one record's cpr pool keyed by SGLang's req_pool_indices
# ======================================================================================================


class SGLangGDNStateLayer(nn.Module):
    """One GDN row's engine state: the cpr pool (fp32 entry chain + open-chunk buffers + conv window),
    with SGLang's ``req_pool_indices`` as the slot-id source and ``prefill`` / ``decode`` driven straight
    off the step facts. SGLang's own mamba pool (built from the HF config, the config-shaping rung of the
    A9 impersonation ladder) is left allocated and unused -- it is what licenses the hybrid scheduler.

    The pool is built HERE, in ``__init__`` (which the wrapper runs from ``_bind()``, i.e. inside
    ``load_model``), and every device tensor in it is a registered buffer with ``persistent=False``
    (design 00 section 2.5 "Pools": *allocated in materialize as a registered buffer, never lazily on
    first forward*). The vLLM host's ``GDNStateLayer`` does exactly this; the two mechanisms
    that depend on it are SGLang's, not vLLM's, but they are the same two:

    * **weight accounting and the memory-saver region.** ``ModelRunner.load_model`` measures
      ``weight_load_mem_usage = before_avail - after_avail`` around the load, and the load runs inside
      ``memory_saver_adapter.region(GPU_MEMORY_TYPE_WEIGHTS)``
      (``model_runner_components/load_model_utils.py``). A pool built on the first forward is outside
      BOTH: invisible to the arithmetic that sizes the KV cache, and never freed by a
      ``release_memory_occupation(["weights"])``. Moving the allocation moves the reported weight
      footprint -- that is the point, not a regression.
    * **release / resume.** ``Scheduler.release_memory_occupation`` stashes
      ``_export_static_state(model)`` = ``model.named_buffers()`` cloned, and
      ``resume_memory_occupation`` writes them back in place
      (``managers/scheduler_components/weight_updater.py``). ``named_buffers()`` is the ONLY thing it
      carries: a plain attribute holding a tensor is neither exported nor restored, so after a
      release/resume the pool would be reading pages the memory saver had recycled.

    The capacity is the PINNED ``ServerArgs.max_running_requests`` (M7-S6), read by the wrapper; there
    is no widen-on-first-step any more, because there is no "before the first build" any more.

    ``live`` is the tier-neutral view of the row's GDN tensors and LOCAL head geometry
    (:class:`~isoexec.runtimes.engine_surface.GdnLive`). The pool is sized off the live parameters, so
    it is built from the row that was sharded rather than from the config, on either model tier; the
    chunk length comes with the view because the component tier deliberately holds no model-side copy
    of it (it is a property of the core's ``(impl, version)``, and ``surface._fla_chunk_size`` reads
    it off the kernel that pins it).
    """

    def __init__(
        self,
        *,
        prefix: str,
        live: GdnLive,
        projection: ProjectedGDNState,
        capacity: int,
        lazy_resync: bool = False,
    ):
        super().__init__()
        self.prefix = prefix
        # a list, not a submodule: the mixer's params must not be double-registered
        self._live = [live]
        self.projection = projection
        self.chunk_size = int(live.chunk_size)
        self.capacity = int(capacity)
        self.lazy_resync = bool(lazy_resync)
        self.calls = {"prefill": 0, "decode": 0}
        # name on the pool -> name of the buffer registered for it, filled by `_register_pool_tensor`
        # WHILE the pool constructor runs (see `_build_pool`).
        self._pool_buffers: dict[str, str] = {}
        self._cc = self._build_pool()

    def pool(self):
        return self._cc

    def _build_pool(self):
        """Allocate this layer's GDN pool. Called once, from ``__init__``, after ``shard()``.

        Every size comes from the LIVE sharded parameters (``m.k`` / ``m.v`` head counts) and from the
        pinned capacity; nothing here needs SGLang's ``req_to_token_pool``, which is built after
        ``load_model`` returns. ``slot_map_hint`` is the capacity because SGLang's slot ids are
        ``req_pool_indices``, bounded by ``req_to_token_pool.size <= max_running_requests``.
        """
        from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE

        from ...ops.gdn import build_state_pool as build_pool

        if int(FLA_CHUNK_SIZE) != self.chunk_size:
            raise BindingError(
                f"{self.prefix}: GDN.chunk_size {self.chunk_size} != the cpr kernel's pinned chunk {FLA_CHUNK_SIZE}"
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
        # Where the boundary resync runs. OFF (the default): inside decode, which reads the crossing
        # mask back to the host and is therefore uncapturable -- the eager deployment's path, byte for
        # byte what it has always been. ON: `runtimes/sglang/gdn_driver.CprBoundaryDriver` fires the
        # same resync pre-forward from the scheduler's batch facts, which is what lets decode() be
        # recorded into a CUDA graph. The flag is the deployment's capture posture, decided by the
        # wrapper at bind, never an env read.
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
        """``on_alloc`` for the pool: register one owned device tensor as a buffer of THIS module.

        Called by ``RecurrentGDN._publish`` at the moment each tensor is allocated, so the model owns
        its state as registered buffers at the point of allocation rather than by mirroring a
        hand-written list of the pool's attribute names afterwards. A re-publication (``CprGDN``
        replaces the two tensors its base class allocated) re-registers, because ``register_buffer``
        overwrites an existing buffer name.

        ``persistent=False``: this is engine state, not checkpoint content, and must not appear in
        ``state_dict()`` -- ``weights.direct_loader`` matches on parameter names and a persistent
        buffer would put per-request scratch into that namespace. ``named_buffers()`` still sees it,
        which is exactly what release/resume needs.
        """
        buf = "cpr_" + name.lstrip("_")
        self.register_buffer(buf, tensor, persistent=False)
        self._pool_buffers[name] = buf

    def assert_pool_buffers_current(self) -> None:
        """Every registered buffer IS still the pool's tensor of that name.

        Cheap (a dict lookup and an identity test per tensor, no device work) and run from ``_state()``,
        i.e. once per layer per forward. Allocation-time registration is the mechanism; this is the
        check that nothing bypassed it with a direct ``pool.<attr> = ...``. A stale buffer would be a
        silent fault: release/resume would export and restore a tensor the kernels no longer read.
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
        """The pool with the mixer's LIVE weights rebound -- what the boundary driver must resync on.

        The same object ``core`` runs against, through the same rebinding: the native-core resync
        recomputes the matched prep from ``A_log`` / ``dt_bias``, and a weight sync between two decode
        steps must reach it (design 04 section 6: derived caches follow ``weight_version``)."""
        return self._state()

    def _state(self):
        """The pool, with the mixer's LIVE weights rebound.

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
        from ...ops.gdn import defer_ab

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
