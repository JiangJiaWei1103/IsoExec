"""Validate model configuration, execution, toolchain, weights, numerical agreement, engagement,
topology, and code ownership. Failures raise Refusal with the mismatched field; only toolchain
checks read environment settings.
"""

from __future__ import annotations


class Refusal(RuntimeError):
    """An admission failure whose message identifies the mismatched field."""


__all__ = ["Refusal"]
