"""SGLang attention backend using the engine KV pool and IsoExec kernel bindings. Backend hooks
publish step metadata and persistent decode-capture buffers; registration is explicit and
idempotent.
"""

from __future__ import annotations

import logging
from typing import Any

from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.sglang.bindings import DecodeCaptureBuffers, step_facts

logger = logging.getLogger(__name__)

#: The value of ``ServerArgs.attention_backend`` that selects this backend.
BACKEND_NAME = "isoexec"

# Register supported deterministic backend allowlists, excluding the chunked
# prefix-cache layout that this backend does not implement.
_CHOICE_LISTS: tuple[str, ...] = (
    "ATTENTION_BACKEND_CHOICES",
    "DETERMINISTIC_ATTENTION_BACKEND_CHOICES",
    "RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND",
)

_INSTALLED: dict[str, Any] = {}
_BACKEND_CLS = None


# registration


def install_attention_backend() -> dict:
    """Register the backend and deterministic-inference allowlists idempotently. Call before
    ServerArgs resolves in the launcher and before backend construction in the scheduler.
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
    """Find the IsoExec wrapper through the runner's model nesting."""
    from isoexec.runtimes.sglang.wrapper import UnifiedModelSGLangWrapper

    if isinstance(model, UnifiedModelSGLangWrapper):
        return model
    raise BindingError(
        f"the {BACKEND_NAME!r} attention backend serves the unified model only; ModelRunner.model is "
        f"{type(model).__module__}.{type(model).__name__}. This backend writes KV through the host's "
        "own pinned kernel and reads the host's StepFacts; it is not a general-purpose backend."
    )


# the backend


def backend_class():
    """``IsoExecAttentionBackend``, defined lazily so importing this module does not import sglang."""
    global _BACKEND_CLS
    if _BACKEND_CLS is not None:
        return _BACKEND_CLS
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    class IsoExecAttentionBackend(AttentionBackend):
        """Attention and capture hooks for the installed SGLang backend API. The engine owns KV
        storage while the bound kernel computes attention.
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
            from isoexec.runtimes.sglang.mla import LatentSGLangBinding
            has_mla = isinstance(self.binding, LatentSGLangBinding)
            expected_page = 16 if has_mla else 1
            if self.page_size != expected_page:
                raise BindingError(
                    f"page_size={self.page_size}: this model requires SGLang pool page_size={expected_page}"
                )
            self.forward_metadata = None
            self.steps = {"extend": 0, "decode": 0}
            # Check after SGLang's possible process-wide aten installation, which follows load_model.
            from isoexec.runtimes.sglang import install as sgl_install

            self.aten_overrides = sgl_install.assert_batch_invariant_library_absent(
                f"{BACKEND_NAME} attention backend construction"
            )
            # M7-S8: whether a cached prefix may reach `step_facts` is a fact about the model, read
            # once here off the host's config, not a per-step flag.
            self.allow_cached_prefix = self.host.allows_cached_prefix()
            # Decode CUDA graphs (M7-S1 part 3). `capture` is None until the runner calls
            # `init_cuda_graph_state`; it is the one object that makes the geometry addresses stable
            # across a replay, and its presence is also how `_begin` decides whether a decode step
            # goes through the persistent buffers at all.
            self.capture: DecodeCaptureBuffers | None = None
            self.capture_replays = 0
            self.replays_by_bs: dict[int, int] = {}
            self.captures = 0
            self.in_capture = False
            self.host.attach_attention_backend(self)
            from isoexec.runtimes.sglang.engagement import after_sampling

            model_runner.sample = after_sampling(model_runner.sample, self.host)

        def _begin(self, forward_batch) -> None:
            facts = step_facts(forward_batch, allow_cached_prefix=self.allow_cached_prefix)
            self.forward_metadata = facts
            self.steps[facts.mode] += 1
            # Use persistent buffers for every decode step in capture-enabled deployments.
            # Extend remains eager with ragged query lengths.
            capture = self.capture if (self.capture is not None and facts.mode == "decode") else None
            self.binding.begin_step(facts, self.token_to_kv_pool, self.req_to_token, self.page_size, capture)
            self.host.on_step_begin(facts)

        def init_forward_metadata(self, forward_batch):
            """Publish eager step metadata and clear capture mode. Graph execution uses the
            out-of-graph and in-graph hooks separately.
            """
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
                # Only graph-runner calls reach this hook, so this counter records graph usage.
                self.capture_replays += 1
                bs = int(forward_batch.batch_size)
                if bs not in self.replays_by_bs:
                    # Log each captured shape's first replay to distinguish captured graphs from used graphs.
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

        def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
            """Allocate stable decode geometry once before capture. Require one query token per
            request; bound page-table width by req_to_token capacity.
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
            """Return persistent int32 ``arange(B + 1)`` offsets for captured decode, or None.
            Reusing their address avoids pageable per-step H2D copies.
            """
            if self.capture is None or facts.mode != "decode":
                return None
            return self.capture.views(facts.batch_size)[1]

        def on_after_cuda_graph_warmup(self):
            """Between the runner's warmup passes and the capture itself. Nothing to undo: this
            backend's per-step state is the three buffers, and they are rewritten from the same
            ``forward_batch`` before every one of those passes."""

        def get_cuda_graph_seq_len_fill_value(self):
            """Return one for padded sequence lengths so the kernel never sees an empty key range.
            Padded outputs are unobserved, and graph padding is disabled for this model.
            """
            return 1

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
            """Report buffers and shapes actually captured, separately from the deployment's
            requested capture regime.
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
