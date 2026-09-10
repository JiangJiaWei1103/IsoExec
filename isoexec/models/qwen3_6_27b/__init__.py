"""Qwen3.6-27B — a dense hybrid of the same family, expressed as a DERIVATIVE of Qwen3.5-9B
(design 06 section 2 / ruling R4): plain typed Python over the base config, with CI free to compute
the `asdict` diff as the machine-checkable delta record.

One delta is numerics, not shape: the checkpoint declares `output_gate_type: "swish"` where the
Qwen3.5 models use sigmoid. It rides `Attn.out_gate`, so the composition names a different
`attention.gate` impl (`eager_swish`) and the digests differ accordingly. Reading that key is what
stops the 27B from silently executing the 3.5 gate.
"""

from .config import HF_27B, MODEL_ID, config, config_from_hf

__all__ = ["MODEL_ID", "HF_27B", "config", "config_from_hf"]
