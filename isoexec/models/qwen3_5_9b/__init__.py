"""Qwen3.5-9B — the dense sibling of the 35B-A3B: same hybrid stack (GDN 3:1, gated GQA,
zero-centered norms, one MTP row), a dense SwiGLU MLP instead of the 256-expert MoE.

Tier 0 (design 06 section 3): no forward code, no novel op. The canonical config comes from the
FAMILY IMPORTER that lives in the base folder — `models/qwen3_5_35b_a3b/config.py::import_hf` — so
the two models cannot drift in how a checkpoint key is read; only `config()` differs, and it is the
checkpoint's own `config.json` that supplies the dims.
"""

from .config import HF_9B, MODEL_ID, config, config_from_hf

__all__ = ["MODEL_ID", "HF_9B", "config", "config_from_hf"]
