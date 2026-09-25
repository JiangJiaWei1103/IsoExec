"""SGLang host for the unified model: ``UnifiedModelSGLangWrapper`` (design 04 section 4).

The vLLM host's structure, seam for seam (``runtimes/vllm/wrapper.py``), with SGLang's
objects in the two places the engine owns state:

* **Construction** on ``torch.device("meta")`` from the checkpoint's own ``config.json`` through the
  generic ``models.config_for`` (never SGLang's ``hf_config``: ``--json-model-override-args`` has
  already replaced ``architectures`` and transformers has filled in its defaults, both of which the
  strict importer would rightly refuse). The OpTable is the reference host's --- the production
  trainer's kernels --- with exactly the two engine seams rebound per layer.
* **Attention** goes to the REGISTERED ``isoexec`` attention backend (``attn_backend.py``, M7-S1),
  which drives ``bindings.TorchVarlenOverSGLangKV`` --- NOT to SGLang's FA3. The M7 seam gate
  (the SGLang attention gate retained on the ``debug`` branch) measured sgl-kernel's FA3 under
  ``--enable-deterministic-inference`` against the trainer's varlen reference and found it **not
  bitwise for decode past 128 keys at head_dim 64** (red x24), while the pinned torch FA3-ns1 kernel
  over the same paged cache is bitwise everywhere. Design 04 section 4's phase-1 ``bitwise_equal_to:
  varlen_custom`` discharge therefore cannot be issued for this geometry; the remedy is the seam M5
  adopted in vLLM --- the engine owns the KV write (``token_to_kv_pool.set_kv_buffer``), our kernel
  reads its paged cache.
* **GDN state** goes to ``bindings.SGLangGDNStateLayer`` --- the same ``ops/gdn/gdn_sm90/gdn_cpr_state`` pool the
  vLLM host drives (A28: chunk phase anchored at per-request position 0), keyed by SGLang's
  ``req_pool_indices``. SGLang's own mamba pool is allocated (its hybrid config class, not the
  architecture name, is what selects the hybrid scheduler and the KV configurator) and left unused.
* **Logits.** ``compute_logits`` is the model's own fp32 head; the ``LogitsProcessorOutput`` comes from
  SGLang's own ``LogitsProcessor`` with ``_compute_lm_head`` overridden, so the prompt-logprob pruning,
  chunking and top-k bookkeeping are SGLang's while the numbers are ours. The ``log_softmax`` at the
  sampler and input-logprob sites is the rowinv leaf-tree chain (``install.pin_logprob_sites``), the
  same denominator ``trainer_score`` runs.
* **Refusals at install** are ``install.install_refusals(server_args, run_config, cfg)`` --- A25
  pre-truncation logprobs, A30 logit processors / grammar, A31 unmerged LoRA, prefix caching, chunked
  prefill, DP != 1, EP > 1, PP != 1, prefill capture, non-bf16 KV --- raised as one refusal list.

**The MODEL TIER** is a deployment declaration, read from the one door this host has:
``entry.COMPONENT_MODEL_KEY`` on the json-model-override args. Absent -- what every deployment says
today -- is the incumbent ``common.Stack`` built from a ``ModelConfig`` and an ``OpTable``; a folder
names the ``isoexec.nn`` model this engine shards, places and binds instead. Everything downstream
reads ``self.surface`` (``runtimes/engine_surface.py::EngineSurface``), which is the ENGINE half of the
record ``runtimes/megatron/host.py::StageSurface`` is the trainer half of: a frozen set of bound
callables plus the one tensor fact names cannot give, with one adapter per tier. ``_bind`` walks
``surface.rows`` and no line of it asks which tier it is on.

That record is read from here unchanged rather than copied: a second record would be a second
design, and the two engines differ in the CACHE their cores read, not in what a row is. It was
first written as ``runtimes/vllm/surface.py`` and moved up to ``runtimes/engine_surface.py`` when
this host became its second reader.

Importing this module has no side effects (A20): SGLang's registry imports EVERY module of this
package looking for ``EntryClass``, so sglang itself is imported lazily inside the calls that need it.
"""

from __future__ import annotations

import itertools
import logging
import os
from typing import Any

import torch
from torch import nn

from ...common import OpBinding, OpTable, build_unified_model
from ...models import build_component_model
from ...schema import Axis, ModelConfig, RunConfig, decoder_rows
from ..engine_surface import (
    ATTN,
    COMPONENT_TIER,
    GDN_KIND,
    MLA_KIND,
    STACK_TIER,
    component_surface,
    stack_surface,
)
from ..parallel import placement_from_spec, shard, shard_component, trivial_placement
from ..vllm.wrapper import (
    SLICE_IMPL,
    engine_resolution as vllm_engine_resolution,
    gather_vocab,
    gdn_core_resolution as vllm_gdn_core_resolution,
    lm_head_slice_sampled_rows,
    log_softmax_rowinv_full,
    read_hf_config_dict,
)
from ..vllm.wrapper import (
    engine_op_table as vllm_engine_op_table,
)
from . import install as sgl_install
from .bindings import (
    ENGINE_CASES,
    BindingError,
    CprStatePoolBinding,
    SGLangGDNStateLayer,
    StepFacts,
    TorchVarlenOverSGLangKV,
    attention_rows,
    gdn_rows,
    project_attention_kv,
    project_gdn_state,
    sequence_context,
)

logger = logging.getLogger(__name__)

HOST = "sglang"

_RUN_CONFIG_OVERRIDE: RunConfig | None = None
_MODEL_PATH_OVERRIDE: str | None = None
_CFG_CACHE: dict[str, ModelConfig] = {}


def configure(run_config: RunConfig | None = None, model_path: str | None = None) -> None:
    """Pin the ``RunConfig`` / checkpoint path the next wrapper instance in this process uses
    (harnesses that construct the model outside a live engine); ``None`` resets to deriving them."""
    global _RUN_CONFIG_OVERRIDE, _MODEL_PATH_OVERRIDE
    _RUN_CONFIG_OVERRIDE = run_config
    _MODEL_PATH_OVERRIDE = model_path


# ======================================================================================================
# what this host BINDS, stated as resolutions
# ======================================================================================================

#: The provider every core this host attaches answers under. Nothing hashes it -- a trainer and an
#: engine legitimately differ in provider -- but ``nn/attention.py::attach_core`` promises a core
#: "shows up in the identity report as the vLLM or SGLang binding it is", and that sentence is only
#: true if this host stamps its own name. The two builders below are the vLLM host's, because the
#: three facts a resolution carries (the op id, the impl id, the declared version) and the
#: ``functools.wraps`` shim that keeps ``owns`` off a shared callable are one statement with two
#: callers; the provider is the one fact that is not shared.
ENGINE_PROVIDER = "runtimes.sglang"


def engine_resolution(op: str, impl: str, fn, *, inputs=None, owns=None):
    """One binding of THIS host as a :class:`~isoexec.nn._slots.ResolvedOp`."""
    return vllm_engine_resolution(op, impl, fn, inputs=inputs, owns=owns, provider=ENGINE_PROVIDER)


def gdn_core_resolution(site: str, fn):
    """This host's state-bearing ``gdn.core``, NAMED by the kernel package the arch selected.

    The identity is asked of the family facade and never spelled here; see the vLLM twin's docstring
    for the measurement that settled it (an id written by hand made ``gdn.core``, ``gdn.l2norm`` and
    ``gdn.gating`` three per-op differences against a component trainer running the identical kernel).
    ``conv.short`` comes from the same facade for the same reason: this core reads the paged conv
    window in kernel, and what it must not do is name a different convolution from the one the peer
    ran standalone.
    """
    return vllm_gdn_core_resolution(site, fn, provider=ENGINE_PROVIDER)


# ======================================================================================================
# what the wrapper reads off SGLang's hf_config / ServerArgs
# ======================================================================================================


def resolve_model_path(hf_config) -> str:
    """The checkpoint directory this wrapper builds from.

    SGLang's ``_initialize_model`` hands the model class ONLY ``config`` and ``quant_config`` --- the
    model path is not a construction argument --- so it travels on the config as the
    ``isoexec_model_path`` json-model-override key (``entry.json_model_override_args``), with
    transformers' own ``_name_or_path`` as the fallback and ``configure()`` as the harness override.
    """
    from .entry import MODEL_PATH_KEY

    for cand in (
        _MODEL_PATH_OVERRIDE,
        getattr(hf_config, MODEL_PATH_KEY, None),
        getattr(hf_config, "_name_or_path", None),
    ):
        if cand and os.path.isfile(os.path.join(str(cand), "config.json")):
            return str(cand)
    raise BindingError(
        "the unified-model SGLang host cannot locate the checkpoint: pass it as the "
        f"{MODEL_PATH_KEY!r} json-model-override key (entry.json_model_override_args does this) "
        "or call wrapper.configure(model_path=...)"
    )


def model_config_for(model_path: str) -> ModelConfig:
    """The canonical ``ModelConfig``, through the checkpoint's OWN ``config.json`` and the generic
    ``models.config_for`` dispatch (the same object the trainer and the vLLM host build)."""
    cfg = _CFG_CACHE.get(model_path)
    if cfg is None:
        from ... import models

        cfg = models.config_for(model_path)
        _CFG_CACHE[model_path] = cfg
    return cfg


def component_model_folder(hf_config) -> str | None:
    """The model folder named by ``entry.COMPONENT_MODEL_KEY`` on the config, or ``None``.

    ``None`` is the incumbent ``common.Stack`` and is not a fallback: nothing here resolves a folder
    from the checkpoint, so a deployment either names one or gets the Stack. The key arrives the same
    way ``isoexec_model_path`` and ``isoexec_run_config`` do -- SGLang ``setattr``s every
    json-model-override key onto the ``hf_config`` verbatim -- because a model class is handed only
    ``config`` and ``quant_config`` and that is the one door this host has.
    """
    from .entry import COMPONENT_MODEL_KEY

    folder = getattr(hf_config, COMPONENT_MODEL_KEY, None)
    if folder is None:
        return None
    if not isinstance(folder, str) or not folder:
        raise BindingError(
            f"{COMPONENT_MODEL_KEY} names the model folder the component tier builds from (an "
            f"importable module path), got {folder!r}"
        )
    return folder


def component_tier_refusals(cfg: ModelConfig | None, *, folder: str) -> list[str]:
    """What the component tier does not serve YET on this engine, named by what is MISSING.

    One entry, and it is an absence in the ENGINE's row adapter rather than a decision of this host:
    ``engine_surface._component_rows`` builds an :class:`~isoexec.runtimes.engine_surface.EngineRow` for an
    ``isoexec.nn.Attention`` and for an ``isoexec.nn.GDN``, and a latent-attention row is neither --
    ``isoexec.nn`` ships no MLA component, and a model folder that writes its own (as
    ``models/glm4_7_flash_experimental`` does) writes a class this adapter has no row kind for and no
    cache-bearing core to attach. So a checkpoint with MLA rows runs the incumbent ``Stack`` by
    leaving the key out, which is what every deployment does today. The same absence refuses the same
    checkpoint on the vLLM host; the refusal names THIS host's key because a refusal names the field
    a reader has to change, and the two engines take the declaration through different doors.
    """
    from ...schema import MLA

    if cfg is not None and any(isinstance(mixer, MLA) for mixer, _ in decoder_rows(cfg)):
        from .entry import COMPONENT_MODEL_KEY

        return [
            f"{COMPONENT_MODEL_KEY}={folder!r} over a checkpoint with latent-attention (MLA) rows: the "
            "engine's component row adapter serves isoexec.nn Attention and GDN, and a latent-attention "
            "row is neither, so there is no engine row to attach a cache-bearing core to. Leave the key "
            "out to run the Stack tier, which serves MLA on this host"
        ]
    return []


def run_config_for(hf_config, server_args) -> RunConfig:
    """The RunConfig: the harness override, else the ``isoexec_run_config`` override key, else the one
    the deployment implies."""
    from .entry import RUN_CONFIG_KEY

    if _RUN_CONFIG_OVERRIDE is not None:
        return _RUN_CONFIG_OVERRIDE
    d = getattr(hf_config, RUN_CONFIG_KEY, None)
    if isinstance(d, dict) and d:
        return sgl_install.run_config_from_dict(d)
    return sgl_install.run_config_from_server_args(server_args)


def server_args_for() -> Any:
    """The live ``ServerArgs`` (a worker always has one; a bare harness must supply it)."""
    from sglang.srt.server_args import get_global_server_args

    sa = get_global_server_args()
    if sa is None:
        raise BindingError("no global ServerArgs: the unified-model SGLang host must be built inside a SGLang worker")
    return sa


# ======================================================================================================
# the engine OpTable
# ======================================================================================================


def _unbound_attention(*args, **kwargs):
    raise BindingError("attention.core.gqa reached before the host bound this layer's paged attention (bind() not run)")


def engine_op_table(cfg: ModelConfig, base: OpTable, *, chunk_size: int | None = None) -> OpTable:
    """The vLLM host's engine table (REUSED verbatim: the same subsumption of ``conv.short`` /
    ``gdn.l2norm`` / ``gdn.gating`` into ``gdn.core``, the same ``sampled_rows`` head slice, the same
    rowinv ``log_softmax``) with ``attention.core.gqa``'s impl id and pins swapped for THIS host's
    binding --- the trainer kernel over SGLang's token pool, not vLLM's paged seam."""
    table = vllm_engine_op_table(cfg, base, chunk_size=chunk_size)
    return table.with_entries(
        {
            "attention.core.gqa": OpBinding(
                _unbound_attention, TorchVarlenOverSGLangKV.impl_id, pins=dict(TorchVarlenOverSGLangKV.pins)
            )
        }
    )


# ======================================================================================================
# per-layer twins (what bind() installs as each mixer's ``core``)
# ======================================================================================================


def _attention_stage_fn(attn, facts_of):
    """``attention.core.gqa(q, k, v, cu_seqlens, max_seqlen, scale) -> o[T, hq, dv]``.

    A THIN CALL INTO THE BACKEND (M7-S1), not the attention itself: ``RadixAttention.forward`` routes
    to ``get_attn_backend().forward`` --- the registered ``isoexec`` backend for a full-attention row,
    reached through ``HybridLinearAttnBackend``'s layer-id dispatch when the config has GDN rows ---
    which writes the KV and runs the pinned kernel. Going through the descriptor rather than calling
    the backend directly is what makes this model look like every in-tree SGLang model to the capture
    machinery (``cuda_graph_setup`` walks ``layers[i].mixer.attn``; ``register_split_op`` keys on this
    forward), and it costs nothing measurable: two ``view``s that are no-ops on the shapes the mixer
    hands over, one ContextVar read, one dict-free attribute read. No extra device work at all.

    The engine allocates the output inside the backend, exactly as it did here before; the reshape
    below is a view of that same storage.
    """

    def core(q, k, v, cu_seqlens, max_seqlen, scale):
        del cu_seqlens, max_seqlen, scale  # the step facts carry this step's geometry; scale is on the layer
        o = attn.forward(q, k, v, facts_of().forward_batch, save_kv_cache=True)
        return o.view(q.shape[0], attn.tp_q_head_num, attn.v_head_dim)

    return core


def _gdn_core_stage_fn(state_layer: SGLangGDNStateLayer, facts_of):
    """``gdn.core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size) -> o[T, hv, dv]``.

    ``conv.short`` is subsumed (identity), so ``q/k/v`` arrive PRE-conv and are re-concatenated into the
    ``[T, q|k|v]`` channel layout the cpr state machine consumes (pure data movement).

    ``chunk_size`` is the ninth positional argument the ``Stack`` mixer passes and the component tier
    does not have: the chunk length is the cpr kernel's pin, implied by ``(impl, version)``, and
    ``isoexec.nn.GDN`` holds no second copy of it to hand over. It defaults so that ONE callable
    serves both call conventions -- and it is deleted unread either way, because the state layer
    reads the pinned value off the pool it built."""

    def core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size=None):
        del A_log, dt_bias, cu_seqlens, chunk_size  # read live off the mixer by the state layer
        T = q.shape[0]
        mixed = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], dim=-1)
        return state_layer.core(mixed, alpha, beta, facts_of())

    return core


# ======================================================================================================
# the LogitsProcessor: SGLang's bookkeeping, our head
# ======================================================================================================

_LP_CLS = None


def logits_processor_cls():
    """``LogitsProcessor`` --- SGLang's ``LogitsProcessor`` with ONE method replaced.

    Everything the class does around the head (pruning the rows that need logprobs, the sample-index
    bookkeeping, chunking, the top-k / token-ids gathers, ``LogitsProcessorOutput`` assembly) is
    SGLang's and is reused as-is; ``_compute_lm_head`` --- the only place the numbers are produced --- is
    the unified model's own head chain. ``skip_all_gather`` is set because a vocab-parallel head is
    gathered by ``gather_vocab`` inside the head fn (the byte copy the vLLM host runs), so SGLang must
    not gather a second time.
    """
    global _LP_CLS
    if _LP_CLS is not None:
        return _LP_CLS
    from sglang.srt.layers.logits_processor import LogitsProcessor

    class LogitsProcessor(LogitsProcessor):
        def __init__(self, config, head_fn):
            super().__init__(config, skip_all_gather=True)
            self._head_fn = head_fn

        def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None):
            if embedding_bias is not None:
                raise BindingError("the unified model's head takes no embedding bias")
            return self._head_fn(hidden_states)

    _LP_CLS = LogitsProcessor
    return _LP_CLS


def _checks_receipt(model) -> dict | None:
    """The composition this host states, for ``describe()``. ``None`` before ``attach``."""
    from ...checks.handshake import STATE_ATTR

    state = getattr(model, STATE_ATTR, None)
    if state is None:
        return None
    return {
        "config": state.config,
        "execution": state.execution,
        "topology": state.topology.as_dict(),
        "precision": state.precision,
        "scoring": state.scoring,
        "weight_version": state.weight_version,
    }


class _HeadStandIn(nn.Module):
    """The ``lm_head`` argument SGLang's ``LogitsProcessor`` threads through to ``_compute_lm_head``.

    The unified model owns its head parameter (``core_model.lm.head``), so this carries no weight; it
    exists because the processor's signature (and the LoRA / chunking probes around it) expect a
    module. Deliberately NOT exposing ``weight``: nothing may reach the head except through the
    overridden ``_compute_lm_head``.
    """


# ======================================================================================================
# the wrapper
# ======================================================================================================


class UnifiedModelSGLangWrapper(nn.Module):
    """SGLang model class hosting the unified model. ``entry.py`` subclasses it once per architecture
    string; SGLang instantiates it as ``cls(config=hf_config, quant_config=...)``."""

    ARCH = "IsoExecUnifiedModelForCausalLM"

    @property
    def logical_model(self):
        return self.core_model

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs) -> None:
        super().__init__()
        if quant_config is not None:
            raise BindingError(
                f"quantized engine weights are outside the unified-model host in v1 (quant_config={quant_config!r})"
            )
        if kwargs:
            raise BindingError(
                f"the unified-model SGLang host takes no extra construction kwargs; got {sorted(kwargs)}"
            )
        self.hf_config = config
        self.quant_config = None
        self.model_path = resolve_model_path(config)
        self.server_args = server_args_for()
        self.run_config = run_config_for(config, self.server_args)
        self.cfg = model_config_for(self.model_path)
        # The MODEL TIER, and nothing else: absent (the default) is the incumbent ``common.Stack``
        # built from ``cfg`` and an ``OpTable``; a folder names the ``isoexec.nn`` model this engine
        # shards and places instead. Everything downstream reads ``self.surface``.
        self.component_model = component_model_folder(config)
        self.model_tier = STACK_TIER if self.component_model is None else COMPONENT_TIER
        refusals = sgl_install.install_refusals(self.server_args, self.run_config, self.cfg)
        if self.component_model is not None:
            refusals += component_tier_refusals(self.cfg, folder=self.component_model)
        if refusals:
            raise RuntimeError("[isoexec-sglang] REFUSED at install:\n  - " + "\n  - ".join(refusals))
        self.tp_size = int(self.run_config.placement.tp)
        self._materialized = False
        self.load_report: dict | None = None
        self.weight_version = "init"
        self._facts: StepFacts | None = None
        # Check 6's two latches (see ``forward``): the engine's first real batch, then the check.
        self._engagement_checked = False

        # The reference host's process-wide installs (explicit, once; the SAME kernels the trainer runs),
        # then SGLang's deterministic-mode mapping: its batch-invariant aten library refused in favour of
        # the pinned trainer kernels, the sampler / input-logprob log_softmax sites routed through rowinv.
        from ..eager.host import install_trainer_kernels, trainer_op_table

        self.installs = install_trainer_kernels(self.model_path)
        self.pins = sgl_install.pin_deterministic_mode()

        # The attention backend must be in SGLang's registry before ModelRunner.init_attention_backends
        # runs, which is after load_model -- i.e. after this constructor. Registering here is what puts
        # it in the SCHEDULER process's ATTENTION_BACKENDS (the env var the registry inherits carries
        # the model package, not this dict); `entry._register_model_to_sglang` covers the launching
        # process, where the deterministic allow-list is read while ServerArgs resolves.
        from . import attn_backend as sgl_attn_backend

        self.attn_backend_install = sgl_attn_backend.install_attention_backend()
        from .memory import install_static_state_offload, install_latent_cache_wake_reset
        install_static_state_offload()
        install_latent_cache_wake_reset()
        self.attn_backend = None  # set by attach_attention_backend when the runner builds it
        self.capture_buffers = None  # set by on_capture_state_init when the decode graph runner is built
        self.cpr_driver = None  # set by _bind when the deployment captures and the config has GDN rows
        from ...schema import MLA
        from .mla import LatentSGLangBinding
        self.attention_binding = (LatentSGLangBinding() if any(isinstance(m, MLA) for m, _ in self.cfg.layers)
                                  else TorchVarlenOverSGLangKV())
        self.state_binding = CprStatePoolBinding()
        if self.model_tier == COMPONENT_TIER:
            # No ``trainer_op_table`` here, and that is a refusal rather than an omission: the
            # component tier resolves every op through ``nn.place``, so a table built beside it
            # would be a composition nothing consults. ``install_trainer_kernels`` above is what
            # this host needed from that module, and it has already run.
            from ...checks.config import config_snapshot

            self.base_table = self.table = None
            self.core_model = build_component_model(self.component_model, read_hf_config_dict(self.model_path))
            # The config half of the tree form, taken of the WHOLE meta tree before it is placed.
            # ``state_for`` takes it by TYPE and says why: a snapshot is the statement that it was
            # read before ``nn.place`` could prune the mixture's experts, and a bare digest cannot
            # say that it was.
            self._config_snapshot = config_snapshot(self.core_model)
        else:
            self.base_table = trainer_op_table(self.cfg)
            self.table = engine_op_table(self.cfg, self.base_table)
            self.core_model = build_unified_model(self.cfg, self.table)
            self._config_snapshot = None
        self.attn_layers = nn.ModuleList()
        self.state_layers = nn.ModuleList()
        self.logits_processor = logits_processor_cls()(self._text_config(), self._head_fn)
        self.lm_head = _HeadStandIn()

        # INSTALL: `shard()` then `_bind()`, which attaches this host's `CheckState` at its end.
        # It used to be sequenced by a `ContractAdapter` (build the authored contract, check its
        # claims, bind, close a ledger phase); the resolved table is the statement now.
        self._install()

    # -- config helpers -----------------------------------------------------------------------------
    def _text_config(self):
        get_text = getattr(self.hf_config, "get_text_config", None)
        return get_text() if callable(get_text) else self.hf_config

    # -- install = shard() (materialize + load + collectives) then bind (the two engine seams) --------
    def _install(self) -> None:
        self._materialize()
        self._bind()

    def _placement(self):
        """The live Placement from SGLang's TP group. ``side="engine"`` (decision 1: a below-units
        projection is replicated, not split) and ``etp`` is the TP axis, as on the vLLM host."""
        spec = self.run_config.placement
        if spec.tp == 1:
            return trivial_placement(side=spec.side, leaves=spec.leaves, leaf_dtype=spec.leaf_dtype)
        from sglang.srt.distributed import get_tp_group

        g = get_tp_group()
        if int(g.world_size) != spec.tp:
            raise BindingError(f"SGLang TP group world {g.world_size} != placement tp {spec.tp}")
        t = Axis(int(g.world_size), int(g.rank_in_group), g.device_group)
        one = Axis(1, 0, None)
        return placement_from_spec(spec, tp=t, ep=one, dp=one, pp=one, etp=t, cp=one, host_groups=g)

    def _materialize(self) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        placement = self._placement()
        if placement.tp.size > 1:
            # Same one-flag decision as the vLLM host: P2P symmetric memory on the engine (1 rank/GPU),
            # ISOEXEC_PIK_P2P=0 forces NCCL. See wrapper._materialize.
            from ...ops.collectives.pik_tp_invariant import select_engine_transport

            self.pik_transport_intent = select_engine_transport("ENGINE")
        if self.model_tier == COMPONENT_TIER:
            # The inventory is read of the WHOLE meta tree, before ``shard_component`` places it:
            # that is the only moment it describes the model rather than this rank's share of it
            # (placement prunes the experts other EP ranks own), and the weight sync needs the
            # global picture to say where a local shard sits inside it.
            from ...nn import inventory as _inventory

            whole = _inventory(self.core_model)
            shard_component(self.core_model, placement, device=device, weights=self.model_path)
            self.surface = component_surface(self.core_model, inventory=whole, snapshot=self._config_snapshot)
        else:
            from ...schema import MLA
            shard(self.core_model, placement, device=device, weights=self.model_path,
                  pack_experts_at_allocation=any(isinstance(m, MLA) for m, _ in self.cfg.layers))
            self.table = self.core_model.ops  # the sharded table (collectives installed)
            self.surface = stack_surface(self.core_model, cfg=self.cfg, table=self.table)
        self.placement = placement
        self.load_report = dict(getattr(self.core_model, "shard_report", {}))
        self._materialized = True
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] shard(): tp={placement.tp.size} rank={placement.tp.rank} report={self.load_report}",
            flush=True,
        )

    def _bind(self) -> None:
        """Give every held row its cache-bearing core, and the head the two stages the engine owes.

        The loop reads :attr:`EngineSurface.rows` and no line of it asks which model tier it is on.
        What each tier does with the resolution it is handed is that tier's own adapter: the
        ``Stack`` assigns ``mixer.core`` against the placeholder its table bound, and an
        ``isoexec.nn`` mixer takes the whole resolution through ``attach_core``, which records the
        provenance on the module that runs it and settles what the core's own ``owns`` leaves for
        the standalone convolution.
        """
        gdn = gdn_rows(self.cfg)
        if gdn:
            from ...ops.gdn import (
                pin_fla_autotune_configs,
                pin_gdn_rmsnorm_rows_per_block,
            )

            pin_fla_autotune_configs()
            pin_gdn_rmsnorm_rows_per_block()
        from sglang.srt.layers.radix_attention import RadixAttention

        capacity = self._state_capacity()
        # Where the cpr boundary resync runs is decided by the deployment's CAPTURE posture and
        # nowhere else. Eager: inside `CprGDN.decode`, which host-syncs the crossing mask -- the path
        # every gate before part 3 measured, kept byte for byte. Capturing: `lazy_resync` plus the
        # pre-forward `CprBoundaryDriver`, which is what makes decode pure device work.
        lazy_resync = self.run_config.capture_regime != "none"
        from .mla import core_for
        n_attn = n_gdn = 0
        # The mixer RECORDS, by decoder-row index: what the cache projections read. They come from
        # the carrier config on both tiers, because SGLang's KV configurator sizes its pools from
        # that same config before any model exists; ``_check_state_declarations`` is where a tier
        # that declares the cache itself has its declaration compared against this one.
        records = decoder_rows(self.cfg)
        for row in self.surface.rows:
            ns, index, mixer = row.ns, row.index, row.mixer
            if row.kind == MLA_KIND:
                spec = mixer.spec
                attn = RadixAttention(num_heads=row.local_units[0],
                    head_dim=spec.kv_lora_rank + spec.qk_rope_head_dim,
                    scaling=row.scale, num_kv_heads=1, layer_id=index,
                    v_head_dim=spec.kv_lora_rank, prefix=f"{ns}.mixer.core")
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                row.attach_core(
                    engine_resolution(
                        "attention.core.mla", self.table["attention.core.mla"].impl_id,
                        core_for(self.attention_binding, ns),
                    )
                )
                n_attn += 1
            elif row.kind == ATTN:
                pk = project_attention_kv(self.cfg, index, records[index][0], tp=self.tp_size)
                self._check_state_declarations(row, pk.layer_ref, index)
                if row.local_units != (pk.num_q_heads_local, pk.num_kv_heads_local):
                    raise BindingError(
                        f"{ns}: shard() left {row.local_units} local heads but the projection says "
                        f"({pk.num_q_heads_local}, {pk.num_kv_heads_local})"
                    )
                attn = RadixAttention(
                    num_heads=pk.num_q_heads_local,
                    head_dim=pk.head_dim,
                    scaling=row.scale,
                    num_kv_heads=pk.num_kv_heads_local,
                    layer_id=index,  # the GLOBAL decoder index: what the hybrid KV pool maps
                    v_head_dim=pk.v_head_dim,
                    prefix=f"{ns}.mixer.core",
                )
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                # No inputs, for the reason ``gdn_core_resolution`` gives at length: the kernel, the
                # backend and the causal window are implied by ``(impl, version)`` and are reported
                # by ``attention_binding.describe()``, which the receipt already carries. The impl id
                # IS written here, unlike the GDN core's: this core reads SGLang's paged pool and is
                # a different member of the ``attention.varlen_ns1`` twin class from the trainer's
                # stateless varlen one, so the binding that computes it is the thing that names it.
                row.attach_core(
                    engine_resolution(
                        "attention.core.gqa",
                        TorchVarlenOverSGLangKV.impl_id,
                        _attention_stage_fn(attn, lambda: self._require_facts()),
                    )
                )
                n_attn += 1
            elif row.kind == GDN_KIND:
                proj = project_gdn_state(self.cfg, index, records[index][0], tp=self.tp_size)
                self._check_state_declarations(row, proj.layer_ref, index)
                if row.local_units != (proj.local["num_key_heads"], proj.local["num_value_heads"]):
                    raise BindingError(f"{ns}: shard() local heads {row.local_units} != projection {proj.local}")
                st = SGLangGDNStateLayer(
                    prefix=f"{ns}.mixer.state",
                    live=row.gdn,
                    projection=proj,
                    capacity=capacity,
                    lazy_resync=lazy_resync,
                )
                self.state_layers.append(st)
                self.state_binding.bind(ns, st)
                row.attach_core(
                    gdn_core_resolution(f"{ns}.mixer", _gdn_core_stage_fn(st, lambda: self._require_facts()))
                )
                n_gdn += 1
        self._bind_head_stages()
        from ...schema import MLA
        expected_attn = len(attention_rows(self.cfg)) + sum(isinstance(m, MLA) for m, _ in records)
        if n_attn != expected_attn or n_gdn != len(gdn):
            raise BindingError(
                f"bound {n_attn} attention / {n_gdn} GDN layers; the table has {expected_attn} / {len(gdn)}"
            )
        if lazy_resync and self.state_layers:
            from .gdn_driver import CprBoundaryDriver

            self.cpr_driver = CprBoundaryDriver(self.state_layers)
            print(
                f"[ISOEXEC-ISOEXEC-SGLANG] cpr boundary driver installed: {self.cpr_driver.describe()}",
                flush=True,
            )
        pool_bytes = sum(int(st.pool_bytes()) for st in self.state_layers)
        self.bound = {
            "attention_layers": n_attn,
            "gdn_layers": n_gdn,
            "state_capacity": capacity,
            # What the cpr pools add to ModelRunner.load_model's weight_load_mem_usage now that they
            # are allocated in __init__ inside the WEIGHTS memory-saver region (M7-S5).
            "gdn_pool_bytes": pool_bytes,
        }
        self._attach_checks()
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] bound {n_attn} paged-attention layer(s) ({self.attention_binding.impl_id}) "
            f"+ {n_gdn} cpr GDN layer(s) (tp={self.tp_size}, capacity={capacity}, "
            f"pool_bytes={pool_bytes}); cases={list(ENGINE_CASES)}",
            flush=True,
        )

    def _state_capacity(self) -> int:
        """How many request slots the cpr pools must cover. SGLang's ``req_to_token_pool`` does not exist
        yet at model-construction time (the KV configurator runs after ``load_model``), so the bound is
        taken from the ServerArgs; the live pool's size is re-checked against it at the first step
        (``on_step_begin``), where a larger live pool is now a REFUSAL rather than a widening -- the pools
        are allocated in the state layer's ``__init__`` (M7-S5) and there is no pre-build window left.

        The bound is the PINNED ``max_running_requests`` and nothing else (M7-S6). It used to fall back to
        ``max_num_reqs`` (a vLLM field name that no SGLang ``ServerArgs`` has ever had, so the read could
        only ever return the default) and then to a literal 256. A guessed capacity is a pool that
        silently disagrees with ``req_to_token_pool.size``; ``entry._engine_kwargs_for_model`` pins the
        value and ``install.install_refusals`` refuses a deployment that leaves it on ``auto``, so by the
        time this runs the value is there or the build has already been refused."""
        capacity = self.server_args.max_running_requests
        if not capacity:
            raise BindingError(
                f"ServerArgs.max_running_requests is {capacity!r}: the cpr GDN state pools are sized from "
                "it and this host does not guess a capacity. Pin it (entry._engine_kwargs_for_model "
                "does, at entry.MAX_RUNNING_REQUESTS_DEFAULT)"
            )
        return int(capacity)

    def _check_state_declarations(self, row, layer_ref: str, index: int) -> None:
        """A tier that declares its own engine-side cache has it compared against the config's.

        SGLang sizes its KV pool and its (unused) mamba pool from the checkpoint's HF config -- the
        hybrid config CLASS is what selects the hybrid scheduler and the KV configurator, and the
        configurator runs after ``load_model``, from the config and not from this model. An
        ``isoexec.nn`` component declares the same cache itself, through ``state_specs()``. Two
        declarations of one cache is exactly the drift this refactor removes everywhere else, and
        here the second one cannot be removed -- the engine genuinely has to answer before it has a
        model -- so it is compared instead, at the one moment both are in hand. A row whose tier
        makes no second declaration (the ``Stack``, whose specs ARE ``common/state.py``'s) compares
        nothing, which is the true statement for it.
        """
        if not row.state_specs:
            return
        from ...common.state import row_state_specs

        declared = tuple(row_state_specs(decoder_rows(self.cfg)[index]))
        if tuple(row.state_specs) != declared:
            raise BindingError(
                f"{layer_ref}: the component declares engine state {list(row.state_specs)} and the config "
                f"fold declares {list(declared)}; SGLang's KV configurator sized its pools from the second "
                f"before this model existed, so a difference here is a cache the forward does not fit"
            )

    def _bind_head_stages(self) -> None:
        """The two scoring stages an ENGINE owes, and which side owes them.

        ``logprobs.lm_head_slice`` is ``sampled_rows`` here because SGLang's ``LogitsProcessor``
        prunes the rows that need logprobs before ``_compute_lm_head`` is ever called; the trainer's
        ``identity`` is the other member of the same ``logprobs.row_select`` twin class, and which
        rows arrived is what the two compare. ``logprobs.log_softmax`` is the family's own recipe
        carrying this rank's vocab-parallel group -- the id read off the family facade, exactly as
        ``engine_op_table`` reads it off the trainer table it adapts.

        The two are passed as THUNKS, not as built resolutions. The tier whose table already states
        both has nothing to fill and calls neither, and a resolution built for an adapter that
        discards it would be a composition nothing consults.
        """

        def slice_stage():
            return engine_resolution("logprobs.lm_head_slice", SLICE_IMPL, lm_head_slice_sampled_rows)

        def log_softmax_stage():
            from ...nn import resolve as resolve_op
            from ...nn._seams import bind_seam

            site = "lm.head.log_softmax"
            family = resolve_op("logprobs.log_softmax", site=site)
            stage = engine_resolution(family.op, family.impl, log_softmax_rowinv_full)
            if self.placement.tp.size == 1:
                return stage
            # At TP>1 the vocabulary is column-split, so the normalizer sums over columns this rank
            # does not hold. The group is a host handle a component never creates, which is why the
            # head left this slot unbound; it is handed over as the same keyword seam, under the
            # same name, that a trainer's head is handed (``nn/head.py::SEAM_GROUP``).
            return bind_seam(stage, site=site, group=self.placement.tp.group)

        self.surface.attach_head_stages(slice_stage, log_softmax_stage)

    def _attach_checks(self) -> None:
        """THE END OF INSTALL on this host (see the vLLM wrapper's twin).

        The topology comes off ``ServerArgs`` AFTER ``__post_init__``, which is the one reading that
        can be trusted here: the all-to-all MoE backends set ``ep_size = tp_size`` inside it, so a
        launch that asked for ``--ep-size 1`` runs at EP=2 and the REQUEST would have said admitted.
        """
        from ...checks.handshake import attach, state_for
        from ...models import precision_for

        variant = self.run_config.precision_variant
        # The two forms of `state_for`, one per model tier: a composition READ off an assembled
        # OpTable, or one read off the placed tree beside the snapshot taken before it was placed.
        # They fold to the same records and therefore to the same execution digest; what differs is
        # where the composition was read, and a call that named both would describe two models.
        attach(
            self,
            state_for(
                host="sglang",
                **self.surface.composition(),
                precision=precision_for(self.cfg, variant),
                scoring="contracted",
                score_temperature=self.run_config.score_temperature,
                server_args=self.server_args,
                precision_variant=variant,
            ),
        )

    # -- the step seam ---------------------------------------------------------------------------------
    def _require_facts(self) -> StepFacts:
        if self._facts is None:
            raise BindingError(
                "a bound stage ran outside a step: the isoexec attention backend's "
                "init_forward_metadata is what publishes this step's StepFacts, and the runner calls it "
                "before the model forward. Reaching a mixer without it means the model ran outside "
                "ModelRunner (or under a backend that is not ours)"
            )
        return self._facts

    def _published_facts(self, forward_batch) -> StepFacts:
        """The ``StepFacts`` the backend built for THIS batch. Never re-parses the batch: two reads
        could disagree (the scheduler mutates the ForwardBatch between the hook and the forward under
        overlap scheduling), and the whole point of S1 is that there is one read, on the backend's
        side of the seam."""
        facts = self._require_facts()
        if facts.forward_batch is not forward_batch:
            raise BindingError(
                "the StepFacts published by the attention backend belong to a different ForwardBatch "
                "than the one this forward was handed; the backend hook and the model forward have "
                "come apart"
            )
        return facts

    def allows_cached_prefix(self) -> bool:
        """May an extend step carry a cached prefix? (M7-S8.)

        A fact about the MODEL: softmax-attention rows resume from a cached prefix by construction --
        the KV rows are in the pool, the page table names them, ``seqused_k`` carries the full length
        and ``cu_seqlens`` only the new tokens -- while the cpr GDN chain cannot resume a prefix it
        never scanned. So the answer is exactly "this config has no GDN rows", and it is the same
        answer ``install.install_refusals`` uses to admit or refuse the radix cache and chunked
        prefill. Read once, by the attention backend, at construction.
        """
        return not gdn_rows(self.cfg)

    def attach_attention_backend(self, backend) -> None:
        """The registered ``isoexec`` backend hands itself over when the runner builds it.

        Ordering (SGLang audit build-step 11): ``load_model`` -> this model's ``__init__`` (which is
        where ``_bind`` allocates the cpr pools and the ``RadixAttention`` descriptors) -> the KV
        configurator -> ``init_attention_backends``. So the backend cannot exist while the model is
        being built, and the model cannot be reached from the registry factory except through
        ``model_runner.model`` -- which is this object.
        """
        if self.attn_backend is backend:
            return
        if self.attn_backend is not None:
            raise BindingError(
                f"a second attention backend attached to this model ({backend!r} after "
                f"{self.attn_backend!r}); the host serves one KV write seam per process"
            )
        self.attn_backend = backend
        from ...checks.handshake import state_of

        state_of(self).capture_facts = backend.capture_facts
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] attention backend attached: {type(backend).__name__} "
            f"(page_size={backend.page_size}, layers={list(self.attention_binding.layer_refs())})",
            flush=True,
        )

    def on_capture_state_init(self, capture) -> None:
        """The backend allocated its decode capture buffers (``init_cuda_graph_state``).

        Recorded on the model because the model is what ``describe()`` and the handshake are built
        from, and because ``forward`` reads one of the buffers itself: the ``SequenceContext`` offsets
        of a decode step are the same ``arange(B + 1)`` the attention kernel gets, and a captured
        graph cannot build them from a python list.
        """
        if self.capture_buffers is not None:
            raise BindingError("the decode capture buffers were published twice")
        self.capture_buffers = capture
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] decode capture: regime={self.run_config.capture_regime!r} "
            f"{capture.describe()}",
            flush=True,
        )

    def on_step_begin(self, facts: StepFacts) -> None:
        """Published by the backend's ``init_forward_metadata`` (M7-S1): ONE ``StepFacts`` per step,
        built off the ``ForwardBatch`` before the model forward runs, and read by every binding of the
        step. The model no longer parses the batch itself --- that read happened after the runner had
        already driven the backend hooks, which is the wrong side of the only point a CUDA-graph
        replay also reaches."""
        req_pool = self.attn_backend.req_to_token_pool
        size = int(getattr(req_pool, "size", 0) or 0)
        for st in self.state_layers:
            # The pool is allocated in the state layer's __init__ (M7-S5), so there is no
            # "widen before the first build" window any more -- and there should not be one:
            # SGLang's KV configurator can only REDUCE max_running_requests (resolve_max_num_reqs
            # caps it by the mamba state budget), so req_to_token_pool.size <= the pinned bound
            # this pool was sized from. A larger live pool means the bound moved after the model
            # was built, which would fold every slot above the capacity onto null row 0.
            if size > st.capacity:
                raise BindingError(
                    f"{st.prefix}: cpr pool built for {st.capacity} slots (the pinned "
                    f"max_running_requests) but req_to_token_pool holds {size}"
                )
        if self.cpr_driver is not None:
            # BEFORE the forward and outside every graph: this is the whole point of the lazy-resync
            # split. Under capture the runner reaches here through
            # `init_forward_metadata_out_graph`, which it calls immediately before `graph.replay()`;
            # eagerly it is the same call, one step earlier than the model. Never fails soft -- a
            # missed boundary would move logprobs with nothing to show for it.
            self.cpr_driver.service(facts)
        self._facts = facts

    def _end_step(self) -> None:
        """Close the step the backend opened. NOT while a capture is being taken.

        Every eager step is one ``init_forward_metadata`` followed by one ``forward``, so closing
        here is what makes "a mixer reached outside a step" a real error. The capture path is the one
        exception in SGLang's runner: ``capture_one_shape`` calls
        ``init_forward_metadata_out_graph(fb, in_capture=True)`` ONCE and then runs the model forward
        THREE times off it (two warmups, then the capture itself,
        ``runner_backend/full_cuda_graph_backend.capture_one``). Closing after the first of those
        would leave the next two with no published facts. The step stays open for the whole capture
        of one shape and is replaced by the next shape's prep.
        """
        if self.attn_backend is not None and self.attn_backend.in_capture:
            return
        self._facts = None
        self.attention_binding.end_step()

    # -- SGLang model protocol --------------------------------------------------------------------------
    def get_input_embeddings(self) -> nn.Module:
        return self.core_model.lm.embed

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.surface.embed_input_ids(input_ids)

    def _head_fn(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The model's OWN head chain (fp32 out, A36) on the rows SGLang's LogitsProcessor pruned; at
        TP>1 the vocab-parallel head shards are gathered in rank order (a byte copy) so the sampler sees
        the full row --- the row the trainer's leaf-tree chain sees too (leaf boundaries depend only on
        G) --- and the padding columns are dropped, exactly as the trainer's ``compute_logits`` drops them."""
        h = self.surface.lm_head_slice(hidden_states)
        local = self.surface.head_output(h)
        group = self.placement.tp.group if getattr(self, "placement", None) is not None else None
        return self.surface.trim_to_vocab(gather_vocab(local, group).to(torch.float32))

    def compute_logits(self, hidden_states: torch.Tensor, forward_batch=None) -> torch.Tensor:
        """The fp32 logits of the given rows (the head chain alone; the ``LogitsProcessorOutput`` that
        SGLang's sampler consumes is assembled by ``forward``)."""
        del forward_batch
        return self._head_fn(hidden_states)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        input_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        if kwargs.get("pp_proxy_tensors") is not None:
            raise BindingError("pipeline-parallel proxy tensors are not part of this host (A8)")
        if kwargs.get("get_embedding"):
            raise BindingError("the unified-model SGLang host is a generation host; embeddings are not served")
        facts = self._published_facts(forward_batch)
        if positions is not None and int(positions.shape[0]) != facts.num_tokens:
            raise BindingError(f"positions [{int(positions.shape[0])}] != num_tokens {facts.num_tokens}")
        seq = sequence_context(facts, input_ids, self.attn_backend.decode_cu_seqlens(facts))
        try:
            h = input_embeds if input_embeds is not None else self.surface.embed_input_ids(input_ids)
            # ``run_rows`` then ``final_norm`` is what each tier's own ``forward`` composes: the
            # ``Stack`` prepares the per-forward rope angle table before the loop, an ``isoexec.nn``
            # model lets the first attention row prepare the same table through the same
            # ``ensure_rope_freqs``, and the surface's adapter is the one line that differs.
            hidden = self.surface.final_norm(self.surface.run_rows(h, seq))
        finally:
            self._end_step()
        out = self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        return out

    # -- weights ------------------------------------------------------------------------------------------
    def get_weights_by_name(self, name: str, truncate_size: int = 100, tp_size: int = 1):
        """Expose the live check message through SGLang's existing metadata RPC."""
        import json

        from ...checks import Refusal
        from ...checks.handshake import handshake
        from ...checks.weights import SENTINEL_HANDSHAKE

        if name != SENTINEL_HANDSHAKE:
            raise Refusal(f"weight_metadata.name: unsupported {name!r}")
        message = handshake(self)
        applied = getattr(self, "_isoexec_applied_weights", None)
        if applied is not None:
            receipts = [applied]
            if self.tp_size > 1:
                from sglang.srt.distributed import get_tp_group

                receipts = [None] * self.tp_size
                torch.distributed.all_gather_object(receipts, applied, group=get_tp_group().cpu_group)
            message["weight_update"] = {"ranks": receipts}
        raw = json.dumps(message, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(raw) > truncate_size:
            raise Refusal(f"weight_metadata.truncate_size: {truncate_size} < handshake length {len(raw)}")
        return list(raw)

    def _param_names(self) -> set[str]:
        return {"core_model." + n for n, _ in self.core_model.named_parameters()}

    def on_weights_updated(self, weight_version: str, names) -> None:
        """``weights.direct_loader``'s post-update hook. The cpr pools read their weights LIVE off the
        mixer every call (design 04 section 6: derived caches follow weight_version), so nothing has to be
        rebuilt; the stamp is recorded and the boundary reported."""
        self.weight_version = weight_version
        logger.info(
            "[isoexec-sglang] weight_version=%s (%d logical tensors)", weight_version, len(list(names))
        )

    def load_weights(self, weights) -> set[str]:
        """Logical names (native sync; this rank's shards) copy into the live parameters; HF-named tensors
        are SGLang's loader re-offering the checkpoint ``shard()`` already loaded --- left unconsumed."""
        it = iter(weights)
        first = next(it, None)
        if first is None:
            return self._param_names()
        params = dict(self.core_model.named_parameters())

        def _logical(name: str) -> str | None:
            for pre in ("core_model.", "unimodel.", "module.", ""):
                if name.startswith(pre) and name[len(pre) :] in params:
                    return name[len(pre) :]
            return None

        if _logical(first[0]) is not None:
            if not self._materialized:
                raise RuntimeError(
                    "[isoexec-sglang] native-named weights arrived before the model was materialized"
                )
            from ... import api

            def logical_stream():
                for name, tensor in itertools.chain((first,), it):
                    logical = _logical(name)
                    if logical is None:
                        raise ValueError(f"{name}: not a logical tensor of this model (mixed native/HF batch)")
                    yield logical, tensor

            n = api.load(self.core_model, logical_stream(), strict=False)
            self.load_report = {"native": n}
            print(f"[ISOEXEC-ISOEXEC-SGLANG] load_weights: {n} logical tensors copied (native sync)", flush=True)
            return self._param_names()
        if not self._materialized:
            raise RuntimeError("[isoexec-sglang] HF weights arrived but shard() did not run at install")
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] load_weights: checkpoint already loaded by shard() "
            f"({(self.load_report or {}).get('loaded')} tensors); SGLang iterator left unconsumed",
            flush=True,
        )
        return self._param_names()

    # -- scoring -------------------------------------------------------------------------------------------
    def compute_logprobs(self, logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0):
        """``logprobs.log_softmax`` over ``logits / T``, through whichever tier holds the stage."""
        return self.surface.log_probs(logits_fp32, targets, temperature)

    @property
    def engagement_source(self):
        """The ``(op, impl)`` source check 6's census is keyed on -- the table, or the tree's records.

        ``checks/engagement.py`` takes either, and which one this process has is the model tier's
        answer, so it is asked of the surface rather than read off an attribute one tier does not
        set. The records are re-walked on every read rather than kept from install: the census reads
        LIVE counters keyed on the pairs, and a pair list held since install could only ever be the
        same list or a stale one.
        """
        return self.surface.engagement_source()

    # -- report material -----------------------------------------------------------------------------------
    def describe(self) -> dict:
        return {
            "arch": self.ARCH,
            "host": HOST,
            # Which MODEL TIER ran, and -- on the component tier -- which model folder it was built
            # from. The tier alone is half an answer to "what is this composition": the folder is
            # what a deployment declared and what a reader opens.
            "model_tier": self.surface.tier,
            "component_model": self.component_model,
            "run_config": {
                "profile_variant": self.run_config.profile_variant,
                "precision_variant": self.run_config.precision_variant,
                "host": self.run_config.host,
                "placement": {
                    "tp": self.run_config.placement.tp,
                    "ep": self.run_config.placement.ep,
                    "dp": self.run_config.placement.dp,
                },
                "capture_regime": self.run_config.capture_regime,
            },
            "bound": getattr(self, "bound", None),
            "vocab": {"vocab_size": self.cfg.vocab, "padded_vocab_size": self.cfg.padded_vocab},
            # The logical tensor count of the WHOLE model, as this tier reads it: a ``ModelConfig``
            # fold on one side, the modules that registered the parameters on the other.
            "inventory": len(self.surface.table),
            # What this host states to a peer, in place of the contract identities: the digests it
            # resolved, which are the things the peer compares.
            "checks": _checks_receipt(self),
            "table": self.surface.ops_report(),
            "attention": self.attention_binding.describe(),
            "attention_backend": (self.attn_backend.describe() if self.attn_backend is not None else None),
            "attention_backend_install": dict(getattr(self, "attn_backend_install", {})),
            "state": [st.describe() for st in self.state_layers],
            "cpr_driver": (self.cpr_driver.describe() if self.cpr_driver is not None else None),
            "deterministic_pins": dict(self.pins),
            "log_softmax_sites": dict(sgl_install.LOG_SOFTMAX_STATS),
            "installs": {k: v for k, v in self.installs.items() if k != "env"},
            "load": self.load_report,
            "weight_version": self.weight_version,
        }


def find_inprocess_model(engine):
    """Reach the in-process wrapper inside an ``sglang.Engine`` (offline, one worker in this process)."""
    seen: set[int] = set()

    def walk(o, d=0):
        if id(o) in seen or d > 10:
            return None
        seen.add(id(o))
        if isinstance(o, UnifiedModelSGLangWrapper):
            return o
        for a in (
            "tokenizer_manager",
            "scheduler",
            "scheduler_info",
            "tp_worker",
            "worker",
            "model_runner",
            "model",
        ):
            if hasattr(o, a):
                try:
                    r = walk(getattr(o, a), d + 1)
                except Exception:  # noqa: BLE001
                    r = None
                if r is not None:
                    return r
        return None

    return walk(engine)


__all__ = [
    "HOST",
    "configure",
    "resolve_model_path",
    "model_config_for",
    "run_config_for",
    "server_args_for",
    "engine_op_table",
    "logits_processor_cls",
    "UnifiedModelSGLangWrapper",
    "find_inprocess_model",
]
