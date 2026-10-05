"""Pure, model-owned projection of explicit Qwen execution profiles."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from isoexec.models.execution_profile import ExecutionProfile


def execution_config_from_hf(raw: Mapping[str, Any], profile: ExecutionProfile) -> dict[str, Any]:
    """Keep default checkpoint semantics elsewhere; project only an explicit profile."""
    if not profile.text_only:
        raise ValueError("Qwen author packages support text-only execution profiles")
    if profile.mtp:
        # Future MTP-on support requires executable heads and an explicit loss contract.
        raise ValueError("Qwen author dataflow does not execute MTP; use an explicit MTP-off profile")
    result = deepcopy(dict(raw))
    text = result.get("text_config", result)
    if not isinstance(text, dict):
        raise ValueError("Qwen text_config must be a configuration mapping")
    if not profile.mtp:
        text["mtp_num_hidden_layers"] = 0
    return result


__all__ = ["execution_config_from_hf"]
