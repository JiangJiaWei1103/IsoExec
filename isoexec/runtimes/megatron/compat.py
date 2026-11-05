"""Megatron-core config fields and stage-module attributes the unified-model host relies on (design 04
section 3 items 6 and 8-9).

The host runs at STAGE-MODULE altitude (A38): mcore's schedules / DDP / distributed optimizer /
dist-checkpointing run ABOVE ``IsoExecModel``; nothing of mcore runs inside it. ``host.py`` writes
``PINNED_CONFIG_FIELDS`` into its ``TransformerConfig``; the other tables list what the schedules read
from that config and from the stage module, which the host tests assert.

This module imports nothing from mcore (A20).
"""

from __future__ import annotations


# The config-field pin table (design 04 section 3 item 6 + the round-5 "Config-field contract").
# Values are what the host WRITES into its TransformerConfig; the reason records what reads the field.
PINNED_CONFIG_FIELDS: dict[str, tuple[object, str]] = {
    "qk_layernorm": (False, "finalize TP-all-reduces grads of params named q_layernorm/k_layernorm (+ name lint)"),
    "defer_embedding_wgrad_compute": (False, "its buffer protocol reaches for attrs we do not expose"),
    "distribute_saved_activations": (False, "recompute wraps our own spans; no TP-split of saved activations"),
    "sequence_parallel": (False, "shard() owns SP; mcore SP lives inside its parallel linears"),
    "variable_seq_lengths": (True, "variable T under thd packing; per-p2p shape exchange"),
    "moe_router_enable_expert_bias": (False, "bias update is trainer-side (design 03); mcore updater off"),
    "gradient_accumulation_fusion": (False, "main_grad is installed by DDP's backward post-hook"),
    "bf16": (True, "carrier / params dtype policy is the host's"),
    "params_dtype": ("torch.bfloat16", "distributed optimizer dtype constraint (bf16 dense params)"),
    "pipeline_dtype": ("torch.bfloat16", "the PP carrier dtype"),
    "deallocate_pipeline_outputs": (True, "asserts stage output._base is None -> make_viewless_tensor"),
    "pipeline_model_parallel_layout": (
        None,
        "audit B2: a custom PP layout reads the parallel_state globals to decide the stage slice "
        "(pipeline_parallel_layer_layout.py:159-160); the host owns that slice via stage_rows",
    ),
    "virtual_pipeline_model_parallel_size": (None, "A43: VPP unsupported in v1"),
    "recompute_granularity": (None, "mcore's own recompute dispatch is never engaged"),
    "calculate_per_token_loss": (False, "loss normalization is composed by the trainer loop"),
    "hidden_dropout": (0.0, "no dropout anywhere in the unified model"),
    "attention_dropout": (0.0, "no dropout anywhere in the unified model"),
    "num_layers": ("<len(decoder_rows(cfg))>", "the two slicing free functions compute from it"),
    "hidden_size": ("<cfg.hidden>", "PP tensor shapes [s, b, hidden]"),
    "normalization": ("RMSNorm", "informational; nothing of mcore's norm code runs"),
    "moe_token_dispatcher_type": (
        "alltoall",
        "TransformerConfig.__post_init__ refuses variable_seq_lengths with the allgather dispatcher; "
        "nothing of mcore's dispatcher runs (production uses alltoall too)",
    ),
    # The five below are what makes `MegatronModule.set_is_first_microbatch` (module.py:110-121) a
    # PROVABLY dead branch rather than an accidentally dead one, and what keeps mcore's schedule the
    # schedule we think it is. The host writes none of them, so each pins the mcore default and the
    # table is a tautology today -- which is the point: it turns a silent composition change into a
    # loud one at make_transformer_config.
    "fp8": (None, "set_is_first_microbatch + combined_1f1b's outer fp8 autocast; our kernels are not fp8"),
    "fp4": (None, "same set_is_first_microbatch predicate as fp8"),
    "use_kitchen": (False, "third arm of the same predicate; kitchen would own quantization level"),
    "mtp_num_layers": (
        None,
        "non-None installs MTPLossAutoScaler (schedules.py:333) the composed loss never routes through",
    ),
    "overlap_moe_expert_parallel_comm": (
        False,
        "True REPLACES the schedule with combined_1f1b (schedules.py:705), a microbatch-splitting "
        "protocol the unified forward does not speak",
    ),
}

# Config fields the SCHEDULES read as PLAIN ATTRIBUTES -- no ``getattr`` default, no ``hasattr``
# guard -- so a config object missing one raises ``AttributeError`` several frames inside mcore
# instead of here (audit A5 "plain-attribute reads"). Every name is verified against
# megatron-core 0.19.0 ``pipeline_parallel/schedules.py``:
#   ``timers``               :320, :690, :1039, :2199  (also a LOOP_WRITTEN_CALLBACK: the loop
#                                                       writes it, the schedules read it)
#   ``barrier_with_L1_time`` :690, :1039, :2199  -- the argument of ``timers(...).start(barrier=)``
#   ``enable_autocast``      :465                -- gates the autocast context manager
#   ``autocast_dtype``       :466                -- read only when ``enable_autocast`` is true, but
#                                                   the attribute lookup itself is unguarded
#   ``hidden_size``          :702, :1138, :2097  -- the PP carrier's [s, b, h] shape
# They are NOT pins (mcore owns their defaults and we write none of them); the list exists so the
# CPU test asserts the attributes are PRESENT on the config the host constructs.
SCHEDULE_READ_CONFIG_FIELDS: tuple[str, ...] = (
    "timers",
    "barrier_with_L1_time",
    "enable_autocast",
    "autocast_dtype",
    "hidden_size",
)

# Callbacks the training loop WRITES into model.config (schedules read them raising).
LOOP_WRITTEN_CALLBACKS: tuple[str, ...] = (
    "grad_scale_func",
    "timers",
    "no_sync_func",
    "grad_sync_func",
    "param_sync_func",
    "finalize_model_grads_func",
)

# Stage-module attributes the schedules / finalize / DDP / optimizer read off the model object.
ABI_ATTRIBUTES: tuple[str, ...] = (
    "set_input_tensor",
    "model_type",
    "config",
    "pre_process",
    "post_process",
    "vp_stage",
    "pg_collection",
    "share_embeddings_and_output_weights",
    "shared_embedding_or_output_weight",
    "sharded_state_dict",
)


__all__ = [
    "PINNED_CONFIG_FIELDS",
    "SCHEDULE_READ_CONFIG_FIELDS",
    "LOOP_WRITTEN_CALLBACKS",
    "ABI_ATTRIBUTES",
]
