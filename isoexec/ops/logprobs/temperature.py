"""The ENGINES' temperature divide, in one place, for the three callers that must not part.

``logprobs.log_softmax`` divides the fp32 logits by the sampling temperature before the softmax, and
the divisor is a float32 TENSOR rather than a python float. That is not a style choice: it is what
vLLM and SGLang do, and ``x / tensor`` and ``x / float`` are not the same rounding for every
temperature. The trainer callable (``ops/logprobs/eager.py``), the reference
(``ops/logprobs/reference.py``) and the vLLM wrapper all call THIS function, so there is one
statement of the divide and nothing to keep in agreement.

It lived in ``common/stack.py`` -- beside a composition that never called it -- until the
reference arm came to sit beside its families (``docs/nn-component-api.md`` section 9, migration
step 2). The body is unchanged, character for character.
"""

from __future__ import annotations

import torch


def temperature_divide(logits_fp32: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide by an FP32 tensor temperature; scalar reciprocal multiplication changes bits."""
    if temperature == 1.0:
        return logits_fp32
    return logits_fp32 / torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)


__all__ = [
    "temperature_divide",
]
