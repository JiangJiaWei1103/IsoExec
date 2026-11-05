"""Resolve verl's existing settings without selecting a different backend."""
from __future__ import annotations


class IntegrationError(ValueError):
    pass


def validate_model(model):
    from isoexec.models.v1.registry import config_for

    if model.model_type != "language_model":
        raise IntegrationError(f"model.model_type={model.model_type!r}: IsoExec supports language_model")
    for name in ("lora_rank", "lora_adapter_path", "use_liger", "enable_activation_offload"):
        if getattr(model, name):
            raise IntegrationError(f"model.{name}={getattr(model, name)!r}: unsupported by IsoExec")
    if (model.lora and model.lora["rank"] != 0) or model.mtp.enable:
        raise IntegrationError("model.lora and model.mtp.enable: IsoExec does not support adapters or MTP training")
    if model.override_config:
        raise IntegrationError("model.override_config: IsoExec requires the checkpoint's recorded model configuration")
    return config_for(model.local_path)


def engine_class(model_type, backend, model_config, engine_config):
    validate_model(model_config)
    if model_type != "language_model":
        raise IntegrationError(f"model_type={model_type!r}: IsoExec requires language_model")
    if backend == "fsdp":
        from .fsdp import IsoExecFSDPEngine
        return IsoExecFSDPEngine
    if backend == "fsdp2":
        from .fsdp import IsoExecFSDP2Engine
        return IsoExecFSDP2Engine
    if backend == "megatron":
        from .megatron import IsoExecMegatronEngine
        return IsoExecMegatronEngine
    raise IntegrationError(f"actor.strategy={backend!r}: IsoExec supports fsdp, fsdp2 and megatron")


def recompute_options(engine):
    overrides = engine.override_transformer_config
    allowed = {"recompute_granularity", "recompute_num_layers", "recompute_method",
               "recompute_modules", "attention_backend"}
    unsupported = sorted(set(overrides) - allowed)
    if unsupported:
        raise IntegrationError(f"actor.megatron.override_transformer_config: unsupported fields {unsupported}")
    if engine.override_mcore_model_config:
        raise IntegrationError("actor.megatron.override_mcore_model_config: checkpoint model structure is fixed")
    if overrides.get("attention_backend", "flash") not in ("flash", "auto"):
        raise IntegrationError("actor.megatron.override_transformer_config.attention_backend must be flash or auto")
    granularity = overrides.get("recompute_granularity")
    if granularity not in (None, "full"):
        raise IntegrationError("actor.megatron.override_transformer_config.recompute_granularity must be full or null")
    if granularity is None:
        return False, 1
    if overrides.get("recompute_method") not in (None, "uniform"):
        raise IntegrationError("actor.megatron.override_transformer_config.recompute_method must be uniform or null")
    span = overrides.get("recompute_num_layers")
    return True, 1 if span is None else span
