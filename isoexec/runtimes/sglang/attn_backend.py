"""The unified model's SGLang ``AttentionBackend`` (design 04 section 3.2 decision 5; M7-S1).

Until now the KV write and the attention kernel ran **inside the model's forward**: the wrapper held a
``TorchVarlenOverSGLangKV``, published the step's geometry to it from ``forward``, and each mixer's
``core`` called it directly. The kernel was right and the numbers were right, but the seam was in the
wrong place: every capture path SGLang has --- decode CUDA graphs, spec-decode verify, piecewise
prefill --- is driven through *backend* hooks (``base_attn_backend.py``: ``init_forward_metadata``,
``init_forward_metadata_out_graph``, ``init_forward_metadata_in_graph``, ``init_cuda_graph_state``,
``get_cuda_graph_seq_len_fill_value``), and a model that does its own attention outside them cannot be
captured, cannot serve a radix hit, and cannot be chunk-prefilled.

So this module registers ``"isoexec"`` in SGLang's public attention registry
(``layers/attention/attention_registry.register_attention_backend``) and the model's ``RadixAttention``
descriptors route to it the way every in-tree model's do --- ``RadixAttention.forward`` ->
``get_attn_backend().forward`` -> ``forward_extend`` / ``forward_decode``. What runs there is
**exactly** what ran in the model before: the same ``token_to_kv_pool.set_kv_buffer`` write, the same
``get_kv_buffer(layer_id)`` read (through the pool's own getter, so its transfer barrier runs), the
same ``torch.nn.attention.varlen.varlen_attn_out`` on FA3 with ``num_splits=1``, over the same
``page_size == 1`` NHD page table. The kernel object is unchanged and unmoved
(``bindings.TorchVarlenOverSGLangKV``); only its *driver* moved, from the model's forward to the
backend's hooks. That is what makes the pass-through bitwise by construction.

One thing genuinely changes hands: **``StepFacts`` is now built once per step by the backend**, in
``init_forward_metadata``, and the model reads the published facts instead of parsing the
``ForwardBatch`` itself (SGLang audit 2026-09-05, S1: "it exposes the pools so ``StepFacts`` is built
once per step off the backend rather than off the model"). The runner calls
``attn_backend.init_forward_metadata(forward_batch)`` before the model forward, which is both earlier
and the only point that is also reached on a CUDA-graph replay.

Registration is a FUNCTION CALL, never an import-time decorator: importing any module of this package
must have no side effects (A20) --- SGLang's model registry imports every module of it looking for
``EntryClass``, and a module-scope ``@register_attention_backend`` would need ``sglang`` at import
time, inside that very import loop. ``install_attention_backend()`` applies the decorator to the
factory by hand, which is the same registry API, and is idempotent so both the launching process
(where the deterministic allow-list is read) and the scheduler process (where the factory is looked
up) can call it.
"""

from __future__ import annotations

import logging
from typing import Any

from ..engine_ops import BindingError
from .bindings import DecodeCaptureBuffers, step_facts

logger = logging.getLogger(__name__)

#: The value of ``ServerArgs.attention_backend`` that selects this backend.
BACKEND_NAME = "isoexec"

#: SGLang keeps four module-level lists that gate a backend name, each with a public ``extend``/
#: ``append`` alias for out-of-tree backends. ``install_attention_backend`` adds ``"isoexec"`` to the
#: three that apply to this host; ``CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS`` is deliberately
#: NOT extended (chunked prefix cache reads a layout this backend does not implement; S8 admits plain
#: chunked prefill, which is a different list).
_CHOICE_LISTS: tuple[str, ...] = (
    "ATTENTION_BACKEND_CHOICES",
    "DETERMINISTIC_ATTENTION_BACKEND_CHOICES",
    "RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND",
)

_INSTALLED: dict[str, Any] = {}
_BACKEND_CLS = None


# ======================================================================================================
# registration
# ======================================================================================================


def install_attention_backend() -> dict:
    """Register ``"isoexec"`` with SGLang and admit the name where SGLang gates on it. Idempotent.

    Must run (a) in the launching process before ``ServerArgs`` resolves --- ``handle_deterministic_
    inference`` raises ``ValueError`` for an ``attention_backend`` outside
    ``DETERMINISTIC_ATTENTION_BACKEND_CHOICES``, and turns the radix cache off for one outside
    ``RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND`` --- and (b) in the scheduler process before
    ``ModelRunner.init_attention_backends``, which looks the factory up in ``ATTENTION_BACKENDS``.
    ``entry._register_model_to_sglang`` covers (a); the wrapper's ``__init__`` covers (b), because it
    runs inside ``load_model``, which is strictly before the backends are built
    (``model_runner.init_attention_backends``).
    """
    if _INSTALLED.get("done"):
        return dict(_INSTALLED)
    from sglang.srt import server_args as sa_mod
    from sglang.srt.layers.attention.attention_registry import (
        ATTENTION_BACKENDS,
        register_attention_backend,
    )

    # The decorator, applied by hand. `register_attention_backend(name)` returns a decorator that
    # stores the FACTORY (not the class) under `name`; the factory is called with the ModelRunner.
    register_attention_backend(BACKEND_NAME)(create_isoexec_attention_backend)
    if ATTENTION_BACKENDS.get(BACKEND_NAME) is not create_isoexec_attention_backend:
        raise BindingError(
            f"registering the {BACKEND_NAME!r} attention backend did not take: "
            f"ATTENTION_BACKENDS[{BACKEND_NAME!r}] is {ATTENTION_BACKENDS.get(BACKEND_NAME)!r}"
        )
    lists = {}
    for name in _CHOICE_LISTS:
        # A plain attribute read, never a getattr default: these are the lists the refusals and
        # SGLang's own gates are written against, and a rename must be loud (check 8 rule 3).
        lst = getattr(sa_mod, name)
        if BACKEND_NAME not in lst:
            lst.append(BACKEND_NAME)
        lists[name] = tuple(lst)
    _INSTALLED.update({"done": True, "backend": BACKEND_NAME, "choice_lists": lists})
    logger.info("[isoexec-sglang] attention backend %r registered and admitted", BACKEND_NAME)
    return dict(_INSTALLED)


def installed() -> dict:
    return dict(_INSTALLED)


def create_isoexec_attention_backend(model_runner):
    """The registry factory: ``ATTENTION_BACKENDS["isoexec"](model_runner)``."""
    return backend_class()(model_runner)


def find_host(model):
    """The ``UnifiedModelSGLangWrapper`` behind a ``ModelRunner.model``.

    The runner's model IS our wrapper (SGLang's loader instantiates the arch class directly), so this
    is an identity check rather than a search: a duck-typed match would happily accept some other
    model that happens to have an ``attention_binding``, and then bind the backend to it.
    """
    from .wrapper import UnifiedModelSGLangWrapper

    if isinstance(model, UnifiedModelSGLangWrapper):
        return model
    raise BindingError(
        f"the {BACKEND_NAME!r} attention backend serves the unified model only; ModelRunner.model is "
        f"{type(model).__module__}.{type(model).__name__}. This backend writes KV through the host's "
        "own pinned kernel and reads the host's StepFacts; it is not a general-purpose backend."
    )


# ======================================================================================================
# the backend
# ======================================================================================================


def backend_class():
    """``IsoExecAttentionBackend``, defined lazily so importing this module does not import sglang."""
    global _BACKEND_CLS
    if _BACKEND_CLS is not None:
        return _BACKEND_CLS
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    class IsoExecAttentionBackend(AttentionBackend):
        """The unified model's attention: the engine owns the KV write, the trainer owns the kernel.

        The four hooks SGLang's runner drives, in the names the PINNED checkout declares
        (``base_attn_backend.py``). The audit's ``init_forward_metadata_capture_cuda_graph`` /
        ``init_forward_metadata_replay_cuda_graph`` are GONE from the ABC at this checkout --- its
        docstring says they are "fully deprecated and removed" and that out-of-tree backends "must
        migrate to ``init_forward_metadata_out_graph(fb, in_capture)``" --- so this class implements
        the pair that replaced them, not the pair the audit named.
        """

        # This backend reads `seq_lens_cpu` and `extend_seq_lens_cpu` (StepFacts is host-side by
        # design: the varlen kernel's `max_seqlen_q` / `max_seqlen_k` are python ints, and reducing
        # `cu_seqlens` on the device would be a sync inside a captured graph).
        needs_cpu_seq_lens: bool = True
        # No spec decode (A7), no chunked-prefix MHA, no breakable-graph metadata: each of those is a
        # separate contract, and a backend that silently claimed them would be captured wrong.
        supports_ragged_verify_graph: bool = False
        supports_full_cuda_graph_chunked_prefix: bool = False

        def __init__(self, model_runner):
            super().__init__()
            self.host = find_host(model_runner.model)
            self.binding = self.host.attention_binding
            # Pool refs captured at construction, as every in-tree backend does (the ForwardBatch
            # fields they mirror are deleted between steps).
            self.req_to_token_pool = model_runner.req_to_token_pool
            self.token_to_kv_pool = model_runner.token_to_kv_pool
            self.req_to_token = model_runner.req_to_token_pool.req_to_token
            self.kv_index_translator = model_runner.kv_index_translator
            self.kv_cache_dtype = model_runner.kv_cache_dtype
            self.max_context_len = int(model_runner.model_config.context_len)
            self.device = model_runner.device
            self.page_size = int(model_runner.page_size)
            from .mla import LatentSGLangBinding
            has_mla = isinstance(self.binding, LatentSGLangBinding)
            expected_page = 16 if has_mla else 1
            if self.page_size != expected_page:
                raise BindingError(
                    f"page_size={self.page_size}: this model requires SGLang pool page_size={expected_page}"
                )
            self.forward_metadata = None
            self.steps = {"extend": 0, "decode": 0}
            # M7-S4. This constructor is the FIRST of this host's code to run after SGLang would have
            # installed its own process-wide aten override library: `ModelRunner.initialize` runs
            # `load_model` (where this host's `__init__` installs the refusal) and then
            # `maybe_enable_batch_invariant_mode`, and the backends are built later still, from
            # `Scheduler` -> `tp_worker.init_attention_backends`. Checking at construction time
            # instead would be checking before the hazard.
            from . import install as sgl_install

            self.aten_overrides = sgl_install.assert_batch_invariant_library_absent(
                f"{BACKEND_NAME} attention backend construction"
            )
            # M7-S8: whether a cached prefix may reach `step_facts` is a fact about the MODEL, read
            # once here off the host's config, not a per-step flag.
            self.allow_cached_prefix = self.host.allows_cached_prefix()
            # Decode CUDA graphs (M7-S1 part 3). `capture` is None until the runner calls
            # `init_cuda_graph_state`; it is the ONE object that makes the geometry addresses stable
            # across a replay, and its presence is also how `_begin` decides whether a decode step
            # goes through the persistent buffers at all.
            self.capture: DecodeCaptureBuffers | None = None
            self.capture_replays = 0
            self.replays_by_bs: dict[int, int] = {}
            self.captures = 0
            self.in_capture = False
            self.host.attach_attention_backend(self)
            from .engagement import after_sampling

            model_runner.sample = after_sampling(model_runner.sample, self.host)

        # -- the per-step metadata: ONE StepFacts, built here, read by the model ----------------------
        def _begin(self, forward_batch) -> None:
            facts = step_facts(forward_batch, allow_cached_prefix=self.allow_cached_prefix)
            self.forward_metadata = facts
            self.steps[facts.mode] += 1
            # The persistent capture buffers serve every DECODE step of a capturing deployment --
            # capture, replay, and a decode batch size the runner found no graph for -- so the eager
            # and the replayed step run the same geometry code and the gate's capture-on/capture-off
            # comparison is a comparison of the graph, not of two different code paths. Extend keeps
            # the per-step build: its query lengths are ragged and it is never captured here.
            capture = self.capture if (self.capture is not None and facts.mode == "decode") else None
            self.binding.begin_step(facts, self.token_to_kv_pool, self.req_to_token, self.page_size, capture)
            self.host.on_step_begin(facts)

        def init_forward_metadata(self, forward_batch):
            """Eager entry point. The base class's default splits into ``_out_graph`` + ``_in_graph``;
            this backend keeps one body because every one of its per-step reads is a host read.

            Only the EAGER runner reaches this method (the graph runner calls the two halves), so
            clearing ``in_capture`` here is what returns the host's step seam to one-prep-one-forward
            after the capture pass is over."""
            self.in_capture = False
            self._begin(forward_batch)

        def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
            """Per-iter prep outside ``graph.capture()``: capture-time (``in_capture=True``), replay,
            and (via the ABC's default ``init_forward_metadata``) eager. All of this backend's work is
            host-side dynamic-shape work, so it all belongs here."""
            # Capture and replay build the same facts from the same batch fields; the flag is
            # recorded (it is what `describe()` reports as the capture census) and drives nothing.
            self.in_capture = bool(in_capture)
            if in_capture:
                self.captures += 1
            elif self.capture is not None:
                # Only the graph runner reaches `_out_graph`: this class overrides
                # `init_forward_metadata` with its own body, so an eager step (extend, or a decode
                # batch size with no captured graph) never lands here. The counter is therefore the
                # replay census, not a step count -- which is what makes it evidence that the graphs
                # were built AND used rather than silently declined by `can_run_graph`.
                self.capture_replays += 1
                bs = int(forward_batch.batch_size)
                if bs not in self.replays_by_bs:
                    # One line the FIRST time each captured shape is replayed. Which shapes actually
                    # replay is the fact a capture claim rests on -- `can_run_graph` returning False
                    # for every batch is not an error anywhere in SGLang, and a gate that only asserts
                    # bits would pass on an engine whose graphs were built and never used.
                    print(
                        f"[ISOEXEC-ISOEXEC-SGLANG] decode GRAPH REPLAY at bs={bs} (first; "
                        f"{self.captures} shape prep(s) captured; static max_seqlen_k="
                        f"{self.capture.max_seqlen_k})",
                        flush=True,
                    )
                self.replays_by_bs[bs] = self.replays_by_bs.get(bs, 0) + 1
            self._begin(forward_batch)

        def init_forward_metadata_in_graph(self, forward_batch):
            """Graph-recordable static-shape GPU op. This backend has none: the page table, the
            cu_seqlens and the seqused_k are built in ``_out_graph`` into tensors whose addresses the
            captured kernel then reads, so there is nothing to record here."""

        # -- cuda graph state --------------------------------------------------------------------------
        def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
            """Allocate the decode geometry the captured graphs will read by address. Called ONCE,
            from ``DecodeCudaGraphRunner.__init__``, before any shape is captured.

            ``max_num_tokens`` is ``max_bs * captured_req_width``; this host serves no speculative
            decode (A7), so the width is 1 and a decode step is one token per request. Anything else
            is refused rather than silently sized for.

            The page table's width is ``req_to_token.shape[1]`` -- SGLang's own per-request token
            capacity -- and not ``model_config.context_len``: they are the same number by
            construction, but the one the gather reads from is the one that must bound it, and taking
            it from the tensor makes a future divergence an allocation-time error instead of an
            out-of-bounds read inside a captured kernel.
            """
            if int(max_num_tokens) != int(max_bs):
                raise BindingError(
                    f"init_cuda_graph_state(max_bs={max_bs}, max_num_tokens={max_num_tokens}): this "
                    "host captures plain decode, one token per request (A7: no speculative decode, so "
                    "captured_req_width must be 1)"
                )
            if self.capture is not None:
                raise BindingError("init_cuda_graph_state ran twice; the capture buffers are allocated once")
            width = int(self.req_to_token.shape[1])
            if width < self.max_context_len:
                raise BindingError(
                    f"req_to_token is {width} tokens wide but the model's context length is "
                    f"{self.max_context_len}: a sequence at full context would index past the page table"
                )
            self.capture = DecodeCaptureBuffers(
                max_bs=int(max_bs),
                max_pages=(width + self.page_size - 1) // self.page_size,
                page_size=self.page_size,
                device=self.device,
            )
            self.host.on_capture_state_init(self.capture)
            print(
                f"[ISOEXEC-ISOEXEC-SGLANG] decode capture buffers: max_bs={max_bs} "
                f"max_pages={self.capture.max_pages} page_size={self.page_size} "
                f"static max_seqlen_k={self.capture.max_seqlen_k} bytes={self.capture.bytes()}",
                flush=True,
            )

        def decode_cu_seqlens(self, facts):
            """The persistent ``[B+1]`` int32 offsets for a captured decode step, else ``None``.

            The model's ``SequenceContext`` needs the same offsets the attention kernel gets, and for
            a decode step they are ``arange(B + 1)`` -- a constant per batch size, which is why the
            buffer is filled once at allocation and never again. Handing the model this tensor removes
            the per-step pageable H2D copy ``cu_seqlens_for`` would do, and that copy is not
            stream-capturable in the first place.
            """
            if self.capture is None or facts.mode != "decode":
                return None
            return self.capture.views(facts.batch_size)[1]

        def on_after_cuda_graph_warmup(self):
            """Between the runner's warmup passes and the capture itself. Nothing to undo: this
            backend's per-step state is the three buffers, and they are rewritten from the same
            ``forward_batch`` before every one of those passes."""

        def get_cuda_graph_seq_len_fill_value(self):
            """The value SGLang writes into the padded tail of ``seq_lens`` under capture.

            1, not 0: the padded rows still run the kernel, and ``seqused_k = 0`` would make
            ``varlen_attn_out`` read an empty key range. The padded rows are not observable anyway --
            ``--disable-cuda-graph-padding`` is pinned for this model (it reads ``input_ids``) -- but
            the value is part of the contract the runner reads at capture time, so it is stated.
            """
            return 1

        # -- the per-layer entry ---------------------------------------------------------------------
        def _run(self, q, k, v, layer, out_dtype):
            import torch

            T = q.shape[0]
            out = torch.empty((T, layer.tp_q_head_num * layer.v_head_dim), dtype=out_dtype, device=q.device)
            self.binding.run(q, k, v, layer, out)
            return out

        def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs):
            self._check(save_kv_cache, kwargs, "extend")
            return self._run(q, k, v, layer, v.dtype)

        def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache: bool = True, **kwargs):
            self._check(save_kv_cache, kwargs, "decode")
            return self._run(q, k, v, layer, v.dtype)

        @staticmethod
        def _check(save_kv_cache, kwargs, where: str) -> None:
            if not save_kv_cache:
                raise BindingError(
                    f"{where}: save_kv_cache=False asks this backend to run attention WITHOUT writing "
                    "the step's KV rows. The unified-model host has one attention path and it owns the "
                    "write; a read-only variant would be a second, uncontracted kernel"
                )
            if kwargs:
                raise BindingError(
                    f"{where}: the isoexec attention backend takes no extra forward kwargs; got "
                    f"{sorted(kwargs)} (score_mod / rel_bias / descales / lse are each a different "
                    "kernel and none of them is discharged)"
                )

        def capture_facts(self) -> dict:
            """What this engine actually captured, for ``checks/toolchain`` and the handshake.

            ``RunConfig.capture_regime`` says what the DEPLOYMENT asked for; this says what the
            backend was handed and how often it ran. The two are different claims and a receipt that
            carries only the first cannot tell a captured engine from one whose graphs the runner
            silently declined to build (``can_run_graph`` returning False for every batch is not an
            error anywhere in SGLang).
            """
            cap = self.capture
            return {
                "regime": self.host.run_config.capture_regime,
                "buffers": None if cap is None else cap.describe(),
                "captures": self.captures,
                "replay_preps": self.capture_replays,
                "replays_by_bs": dict(sorted(self.replays_by_bs.items())),
                "static_max_seqlen_k": None if cap is None else cap.max_seqlen_k,
                "seq_len_fill_value": self.get_cuda_graph_seq_len_fill_value(),
            }

        def describe(self) -> dict:
            return {
                "name": BACKEND_NAME,
                "page_size": self.page_size,
                "allow_cached_prefix": self.allow_cached_prefix,
                "steps": dict(self.steps),
                "aten_overrides": dict(self.aten_overrides),
                "capture": self.capture_facts(),
                "binding": self.binding.describe(),
            }

    _BACKEND_CLS = IsoExecAttentionBackend
    return _BACKEND_CLS


__all__ = [
    "BACKEND_NAME",
    "install_attention_backend",
    "installed",
    "create_isoexec_attention_backend",
    "backend_class",
    "find_host",
]
