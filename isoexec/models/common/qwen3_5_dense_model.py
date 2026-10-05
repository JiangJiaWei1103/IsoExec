"""Dense-only constructor specialization of the regular Qwen author module."""

from .qwen3_5_config import Qwen35Config
from .qwen3_5_model import Block, Model as QwenModel


class Model(QwenModel):
    def __init__(self, config: Qwen35Config) -> None:
        if config.mtp_depth or config.is_moe:
            raise ValueError("This authored package executes a dense, MTP-off Qwen3.5 decoder")
        super().__init__(config)


__all__ = ["Model"]
