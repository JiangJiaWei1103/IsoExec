"""SGLang wrapper around the canonical component model and shared engine surface. Backend hooks own
step metadata and cache access; component slots retain kernel provenance and the wrapper
supplies engine head stages.
"""

from __future__ import annotations

import itertools
import logging
import os
from typing import Any

import torch
from torch import nn

from isoexec.core.registry_build import build_registry
from isoexec.compiler.contract.binding import bind_stateful_op
from isoexec.compiler.contract.inference import OP_FACTS_BY_OP
from isoexec.compiler.contract.sema import build_model_contract
from isoexec.models.v1.registry import build_component_model
from isoexec.schema import Axis, ModelConfig, RunConfig, decoder_rows
from isoexec.runtimes.engine_ops import (
    gather_vocab,
    gdn_core_resolution as _gdn_core_resolution,
    mla_core_resolution as _mla_core_resolution,
)
from isoexec.runtimes.engine_ops import engine_resolution as _engine_resolution
from isoexec.runtimes.engine_surface import (
    ATTN,
    GDN_KIND,
    MLA_KIND,
    engine_surface,
)
from isoexec.runtimes.parallel import placement_from_spec, shard_component, trivial_placement
from isoexec.runtimes.vllm.wrapper import read_hf_config_dict
from isoexec.runtimes.sglang import install as sgl_install
from isoexec.runtimes.sglang.bindings import (
    ENGINE_CASES,
    BindingError,
    CprStatePoolBinding,
    StepFacts,
    TorchVarlenOverSGLangKV,
    sequence_context,
)
from isoexec.runtimes.projection import project_gdn_state
from isoexec.runtimes.sglang.projection import gqa_constructor_kwargs, mla_constructor_kwargs
from isoexec.runtimes.sglang.realization import realize_gdn_state
from isoexec.state.inference import STATE_SPECS_BY_OP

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


# what this host BINDS, stated as resolutions

# Provider provenance for cores attached by this engine.
ENGINE_PROVIDER = "runtimes.sglang"


def engine_resolution(op: str, impl: str, fn, *, inputs=None, owns=None):
    """One binding of this host as a :class:`~isoexec.core.bindings.BoundOp`."""
    return _engine_resolution(op, impl, fn, inputs=inputs, owns=owns, provider=ENGINE_PROVIDER)


def gdn_core_resolution(site: str, fn, *, table):
    """Build this host's state-bearing GDN binding from family identities, including fused
    convolution ownership.
    """
    return _gdn_core_resolution(site, fn, table=table, provider=ENGINE_PROVIDER)


def mla_core_resolution(site: str, fn, *, table):
    """This host's cache-bearing ``attention.core.mla``, named by the family facade."""
    return _mla_core_resolution(site, fn, table=table, provider=ENGINE_PROVIDER)


# what the wrapper reads off SGLang's hf_config / ServerArgs


def resolve_model_path(hf_config) -> str:
    """Read the checkpoint path from isoexec_model_path, falling back to _name_or_path or the
    configure harness override.
    """
    from isoexec.runtimes.sglang.entry import MODEL_PATH_KEY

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
    """The canonical ``ModelConfig``, through the checkpoint's own ``config.json`` and the generic
    ``models.config_for`` dispatch (the same object the trainer and the vLLM host build)."""
    cfg = _CFG_CACHE.get(model_path)
    if cfg is None:
        from isoexec.models.v1 import registry as models

        cfg = models.config_for(model_path)
        _CFG_CACHE[model_path] = cfg
    return cfg


def component_model_folder(hf_config, model_path: str) -> str:
    """Route the checkpoint's architecture to its canonical model folder. Accept an explicit
    deployment folder only when it agrees.
    """
    from isoexec.models.v1.registry import component_folder_for

    from isoexec.runtimes.sglang.entry import COMPONENT_MODEL_KEY

    routed = component_folder_for(read_hf_config_dict(model_path))
    named = getattr(hf_config, COMPONENT_MODEL_KEY, None)
    if named is None:
        return routed
    if not isinstance(named, str) or not named:
        raise BindingError(
            f"{COMPONENT_MODEL_KEY} names the model folder the component tier builds from (an "
            f"importable module path), got {named!r}"
        )
    if named != routed:
        raise BindingError(
            f"{COMPONENT_MODEL_KEY}={named!r} builds this engine out of a different model folder "
            f"than the one this checkpoint routes to ({routed!r}), which is two models in one run. "
            f"Leave the key unset: the folder is read off the checkpoint."
        )
    return routed


def run_config_for(hf_config, server_args) -> RunConfig:
    """The RunConfig: the harness override, else the ``isoexec_run_config`` override key, else the one
    the deployment implies."""
    from isoexec.runtimes.sglang.entry import RUN_CONFIG_KEY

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


# per-layer twins (what bind() installs as each mixer's ``core``)


def _attention_stage_fn(attn, facts_of):
    """Adapt component GQA calls through RadixAttention and the registered backend. The backend
    owns KV writes and kernel execution; output reshaping is a view.
    """

    def core(q, k, v, cu_seqlens, max_seqlen, scale):
        del cu_seqlens, max_seqlen, scale  # the step facts carry this step's geometry; scale is on the layer
        o = attn.forward(q, k, v, facts_of().forward_batch, save_kv_cache=True)
        return o.view(q.shape[0], attn.tp_q_head_num, attn.v_head_dim)

    return core


def _gdn_core_stage_fn(state_layer, facts_of):
    """Adapt pre-convolution q/k/v projections to the recurrent pool's concatenated channel input.
    The optional legacy chunk_size argument is ignored because the pool uses the kernel pin.
    """

    def core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size=None, *, cu_seqlens_cpu=None):
        del A_log, dt_bias, cu_seqlens, chunk_size, cu_seqlens_cpu  # read live off the mixer by the state layer
        T = q.shape[0]
        mixed = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], dim=-1)
        return state_layer.core(mixed, alpha, beta, facts_of())

    return core


# the LogitsProcessor: SGLang's bookkeeping, our head

_LP_CLS = None


def logits_processor_cls():
    """Use SGLang's row pruning and logprob bookkeeping with the model's head computation. Skip the
    processor's all-gather because the head adapter already gathers vocabulary shards.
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
    from isoexec.checks.handshake import STATE_ATTR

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
    """Parameterless module satisfying the logits processor's lm_head argument. It exposes no
    weight; computation enters through the overridden head method.
    """


# the wrapper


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
        # The model FOLDER this engine builds from, and nothing else: a deployment that named none
        # is refused below. Everything downstream reads ``self.surface``.
        self.component_model = component_model_folder(config, self.model_path)
        refusals = sgl_install.install_refusals(self.server_args, self.run_config, self.cfg)
        if refusals:
            raise RuntimeError("[isoexec-sglang] REFUSED at install:\n  - " + "\n  - ".join(refusals))
        self.tp_size = int(self.run_config.placement.tp)
        self._materialized = False
        self.load_report: dict | None = None
        self.weight_version = "init"
        self._facts: StepFacts | None = None
        # Check 6's two latches (see ``forward``): the engine's first real batch, then the check.
        self._engagement_checked = False

        # The reference host's process-wide installs (explicit, once; the same kernels the trainer runs),
        # then SGLang's deterministic-mode mapping: its batch-invariant aten library refused in favour of
        # the pinned trainer kernels, the sampler / input-logprob log_softmax sites routed through rowinv.
        from isoexec.runtimes.trainer_installs import install_trainer_kernels

        self.installs = install_trainer_kernels(self.model_path)
        self.pins = sgl_install.pin_deterministic_mode()

        # Register the backend in the scheduler before backend construction after load_model.
        from isoexec.runtimes.sglang import attn_backend as sgl_attn_backend

        self.attn_backend_install = sgl_attn_backend.install_attention_backend()
        from isoexec.runtimes.sglang.memory import install_static_state_offload, install_latent_cache_wake_reset
        install_static_state_offload()
        install_latent_cache_wake_reset()
        self.attn_backend = None  # set by attach_attention_backend when the runner builds it
        self.capture_buffers = None  # set by on_capture_state_init when the decode graph runner is built
        self.cpr_driver = None  # set by _bind when the deployment captures and the config has GDN rows
        from isoexec.schema import MLA
        from isoexec.runtimes.sglang.mla import LatentSGLangBinding
        self.attention_binding = (LatentSGLangBinding() if any(isinstance(m, MLA) for m, _ in self.cfg.layers)
                                  else TorchVarlenOverSGLangKV())
        self.state_binding = CprStatePoolBinding()
        # Placement owns operation bindings; process-wide kernel installation has already run.
        from isoexec.checks.config import config_snapshot

        self.core_model = build_component_model(self.component_model, read_hf_config_dict(self.model_path))
        self.model_contract = build_model_contract(
            self.core_model,
            op_ids=build_registry().ops,
            inference_registry=STATE_SPECS_BY_OP,
            op_facts_registry=OP_FACTS_BY_OP,
        )
        self._state_ref_by_module_id = {
            id(self.core_model.get_submodule(ref.module_path)): ref for ref in self.model_contract.state_refs
        }
        # The config half of the tree form, taken of the whole meta tree before it is placed.
        # ``state_for`` takes it by type and says why: a snapshot is the statement that it was read
        # before ``nn.place`` could prune the mixture's experts, and a bare digest cannot say that
        # it was.
        self._config_snapshot = config_snapshot(self.core_model)
        self.attn_layers = nn.ModuleList()
        self.state_layers = nn.ModuleList()
        self.logits_processor = logits_processor_cls()(self._text_config(), self._head_fn)
        self.lm_head = _HeadStandIn()

        # INSTALL: `shard()` then `_bind()`, which attaches this host's `CheckState` at its end.
        # It used to be sequenced by a `ContractAdapter` (build the authored contract, check its
        # claims, bind, close a ledger phase); the resolved table is the statement now.
        self._install()

    def _text_config(self):
        get_text = getattr(self.hf_config, "get_text_config", None)
        return get_text() if callable(get_text) else self.hf_config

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
            from isoexec.ops.collectives.pik_tp_invariant import select_engine_transport

            self.pik_transport_intent = select_engine_transport("ENGINE")
        # Capture global inventory before placement prunes remote experts.
        from isoexec.nn import inventory as _inventory

        whole = _inventory(self.core_model)
        shard_component(self.core_model, placement, device=device, weights=self.model_path)
        self.surface = engine_surface(self.core_model, inventory=whole, snapshot=self._config_snapshot)
        self.placement = placement
        self.load_report = dict(getattr(self.core_model, "shard_report", {}))
        self._materialized = True
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] shard(): tp={placement.tp.size} rank={placement.tp.rank} report={self.load_report}",
            flush=True,
        )

    def _bind(self) -> None:
        """Attach a cache-bearing core to each held row by its declared kind, preserving provenance
        and fused-operation ownership. Attach the engine head stages separately.
        """
        has_gdn = any(ref.op_id == "gdn.core" for ref in self.model_contract.state_refs)
        expected_gdn = sum(row.kind == GDN_KIND for row in self.surface.rows)
        if has_gdn:
            from isoexec.ops.gdn import (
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
        from isoexec.runtimes.sglang.mla import core_for
        n_attn = n_gdn = 0
        for row in self.surface.rows:
            ns, index = row.ns, row.index
            ref = self._state_ref_by_module_id.get(id(row.block.mixer))
            if ref is None:
                raise BindingError(f"{ns}.mixer: local execution module has no StateRef in the authored contract")
            if row.kind == MLA_KIND:
                self._check_state_declarations(row, ns, index)
                projected = mla_constructor_kwargs(self.model_contract, ref.module_path, tp=self.tp_size)
                if row.local_units[0] != projected["num_heads"]:
                    raise BindingError(
                        f"{ns}: shard() left {row.local_units[0]} local query heads but "
                        f"ModelContract projection says {projected['num_heads']}"
                    )
                attn = RadixAttention(**projected, layer_id=index, prefix=f"{ns}.mixer.core")
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                bound_op = mla_core_resolution(
                    f"{ns}.mixer", core_for(self.attention_binding, ns), table=row.block.mixer._op_table
                )
                bind_stateful_op(self.core_model, ref, bound_op)
                n_attn += 1
            elif row.kind == ATTN:
                self._check_state_declarations(row, ns, index)
                projected = gqa_constructor_kwargs(self.model_contract, ref.module_path, tp=self.tp_size)
                projected_units = (projected["num_heads"], projected["num_kv_heads"])
                if row.local_units != projected_units:
                    raise BindingError(
                        f"{ns}: shard() left {row.local_units} local heads but the projection says "
                        f"{projected_units}"
                    )
                attn = RadixAttention(
                    **projected,
                    layer_id=index,  # the global decoder index: what the hybrid KV pool maps
                    prefix=f"{ns}.mixer.core",
                )
                self.attn_layers.append(attn)
                self.attention_binding.bind(ns, attn)
                # The paged binding names its own qualified recipe; kernel-fixed properties
                # are reported by describe() rather than duplicated as inputs.
                bound_op = engine_resolution(
                    "attention.core.gqa",
                    TorchVarlenOverSGLangKV.impl_id,
                    _attention_stage_fn(attn, lambda: self._require_facts()),
                )
                bind_stateful_op(self.core_model, ref, bound_op)
                n_attn += 1
            elif row.kind == GDN_KIND:
                proj = project_gdn_state(
                    self.model_contract,
                    ref.module_path,
                    tp=self.tp_size,
                )
                if row.local_units != (proj.local["num_key_heads"], proj.local["num_value_heads"]):
                    raise BindingError(f"{ns}: shard() local heads {row.local_units} != projection {proj.local}")
                st = realize_gdn_state(
                    prefix=f"{ns}.mixer.state",
                    live=row.gdn,
                    projection=proj,
                    capacity=capacity,
                    lazy_resync=lazy_resync,
                )
                self.state_layers.append(st)
                self.state_binding.bind(ns, st)
                bound_op = gdn_core_resolution(
                    f"{ns}.mixer",
                    _gdn_core_stage_fn(st, lambda: self._require_facts()),
                    table=row.block.mixer._op_table,
                )
                bind_stateful_op(self.core_model, ref, bound_op)
                n_gdn += 1
        self._bind_head_stages()
        expected_attn = sum(row.kind in (ATTN, MLA_KIND) for row in self.surface.rows)
        if n_attn != expected_attn or n_gdn != expected_gdn:
            raise BindingError(
                f"bound {n_attn} attention / {n_gdn} GDN layers; the placed tree has "
                f"{expected_attn} / {expected_gdn}"
            )
        if lazy_resync and self.state_layers:
            from isoexec.runtimes.sglang.gdn_driver import CprBoundaryDriver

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
            # are allocated in __init__ inside the weights memory-saver region (M7-S5).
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
        """Read pinned max_running_requests before request-pool construction. The first step
        rejects a live pool larger than this preallocated bound.
        """
        capacity = self.server_args.max_running_requests
        if not capacity:
            raise BindingError(
                f"ServerArgs.max_running_requests is {capacity!r}: the cpr GDN state pools are sized from "
                "it and this host does not guess a capacity. Pin it (entry._engine_kwargs_for_model "
                "does, at entry.MAX_RUNNING_REQUESTS_DEFAULT)"
            )
        return int(capacity)

    def _check_state_declarations(self, row, layer_ref: str, index: int) -> None:
        """Compare component cache declarations with the checkpoint-derived geometry SGLang uses
        before model construction.
        """
        if not row.state_specs:
            raise BindingError(
                f"{layer_ref}: this row declares no engine state. Every kind an engine binds a core for "
                f"holds one -- paged KV, a paged latent, a cpr pool -- so a row that declares none is a "
                f"component whose cache this host cannot compare against the config fold it sized from"
            )
        from isoexec.schema import row_state_specs

        declared = tuple(row_state_specs(decoder_rows(self.cfg)[index]))
        if tuple(row.state_specs) != declared:
            raise BindingError(
                f"{layer_ref}: the component declares engine state {list(row.state_specs)} and the config "
                f"fold declares {list(declared)}; SGLang's KV configurator sized its pools from the second "
                f"before this model existed, so a difference here is a cache the forward does not fit"
            )

    def _bind_head_stages(self) -> None:
        """Attach shared engine head stages using this host's provider and rank-local vocabulary
        group.
        """
        tp = self.placement.tp
        self.surface.attach_head_stages(
            provider=ENGINE_PROVIDER, group=None if tp.size == 1 else tp.group
        )

    def _attach_checks(self) -> None:
        """Validate the effective ServerArgs after initialization, since backend setup can change
        the requested EP topology.
        """
        from isoexec.checks.handshake import attach, state_for
        from isoexec.models.v1.registry import precision_for

        variant = self.run_config.precision_variant
        attach(
            self,
            state_for(
                host="sglang",
                **self.surface.composition(),
                placement=self.placement,
                precision=precision_for(self.cfg, variant),
                scoring="contracted",
                score_temperature=self.run_config.score_temperature,
                server_args=self.server_args,
                precision_variant=variant,
            ),
        )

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
        """Read the step facts already published by the backend; do not reparse a ForwardBatch that
        scheduling may mutate.
        """
        facts = self._require_facts()
        if facts.forward_batch is not forward_batch:
            raise BindingError(
                "the StepFacts published by the attention backend belong to a different ForwardBatch "
                "than the one this forward was handed; the backend hook and the model forward have "
                "come apart"
            )
        return facts

    def allows_cached_prefix(self) -> bool:
        """Allow cached-prefix extension only when the model has no GDN rows. Attention reads
        cached KV; CPR cannot resume an unscanned prefix.
        """
        return not any(ref.op_id == "gdn.core" for ref in self.model_contract.state_refs)

    def attach_attention_backend(self, backend) -> None:
        """Attach the backend after model load and KV configuration, when the runner constructs
        attention backends.
        """
        if self.attn_backend is backend:
            return
        if self.attn_backend is not None:
            raise BindingError(
                f"a second attention backend attached to this model ({backend!r} after "
                f"{self.attn_backend!r}); the host serves one KV write seam per process"
            )
        self.attn_backend = backend
        from isoexec.checks.handshake import state_of

        state_of(self).capture_facts = backend.capture_facts
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] attention backend attached: {type(backend).__name__} "
            f"(page_size={backend.page_size}, layers={list(self.attention_binding.layer_refs())})",
            flush=True,
        )

    def on_capture_state_init(self, capture) -> None:
        """Record persistent decode buffers for the capture receipt and model sequence context."""
        if self.capture_buffers is not None:
            raise BindingError("the decode capture buffers were published twice")
        self.capture_buffers = capture
        print(
            f"[ISOEXEC-ISOEXEC-SGLANG] decode capture: regime={self.run_config.capture_regime!r} "
            f"{capture.describe()}",
            flush=True,
        )

    def on_step_begin(self, facts: StepFacts) -> None:
        """Publish the backend's single immutable StepFacts record before forward."""
        req_pool = self.attn_backend.req_to_token_pool
        size = int(getattr(req_pool, "size", 0) or 0)
        for st in self.state_layers:
            # Reject a live request pool larger than preallocated capacity; excess slots
            # would otherwise map to null row zero.
            if size > st.capacity:
                raise BindingError(
                    f"{st.prefix}: cpr pool built for {st.capacity} slots (the pinned "
                    f"max_running_requests) but req_to_token_pool holds {size}"
                )
        if self.cpr_driver is not None:
            # Service boundaries before forward and outside graph replay, using backend step facts.
            self.cpr_driver.service(facts)
        self._facts = facts

    def _end_step(self) -> None:
        """Close an eager step after forward. During shape capture, keep facts alive across both
        warmups and the capture forward; the next shape's preparation replaces them.
        """
        if self.attn_backend is not None and self.attn_backend.in_capture:
            return
        self._facts = None
        self.attention_binding.end_step()

    def get_input_embeddings(self) -> nn.Module:
        return self.core_model.lm.embed

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.surface.embed_input_ids(input_ids)

    def _head_fn(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute model logits for the processor-selected rows, gather TP vocabulary shards in
        rank order, and trim padding with fp32 output.
        """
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
            # ``run_rows`` then ``final_norm`` is what the model's own ``forward`` composes. No
            # rope table is prepared here: the first attention row builds the per-forward table
            # through ``ensure_rope_freqs`` and the rest read it off the same sequence context.
            hidden = self.surface.final_norm(self.surface.run_rows(h, seq))
        finally:
            self._end_step()
        out = self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        return out

    def get_weights_by_name(self, name: str, truncate_size: int = 100, tp_size: int = 1):
        """Expose the live check message through SGLang's existing metadata RPC."""
        import json

        from isoexec.checks import Refusal
        from isoexec.checks.handshake import handshake
        from isoexec.checks.weights import SENTINEL_HANDSHAKE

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
        """``weights.direct_loader``'s post-update hook. The cpr pools read their weights live off the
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
            from isoexec import api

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

    def compute_logprobs(self, logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0):
        """``logprobs.log_softmax`` over ``logits / T``, through whichever tier holds the stage."""
        return self.surface.log_probs(logits_fp32, targets, temperature)

    @property
    def engagement_source(self):
        """Read live operation/implementation pairs from the engine surface for engagement
        counters.
        """
        return self.surface.engagement_source()

    def describe(self) -> dict:
        return {
            "arch": self.ARCH,
            "host": HOST,
            # The model folder this engine built from: what a deployment declared and what a
            # reader opens. It replaced a ``model_tier`` field, which could only ever say
            # "component" and so said nothing a reader could act on.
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
            # The logical tensor count of the whole model, as this tier reads it: a ``ModelConfig``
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
    "component_model_folder",
    "engine_resolution",
    "gdn_core_resolution",
    "mla_core_resolution",
    "logits_processor_cls",
    "UnifiedModelSGLangWrapper",
    "find_inprocess_model",
]
