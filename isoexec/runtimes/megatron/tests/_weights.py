"""An HF-keyed state dict for any supported checkpoint, built from the family's own dialect.

One helper rather than one per test file: what it has to get right -- which logical tensors exist,
what each one is renamed to, and how the packing recipes fold members together -- is a fact about
the model FAMILY, and ``models.weight_dialect_for`` already answers it for every family. A per-file
copy is a second answer to that question, and the thing two copies drift about is exactly the
packing.
"""

from __future__ import annotations

import torch

from isoexec.schema import sub_tensor_table, torch_dtype
from isoexec.models import weight_dialect_for


def hf_weights(cfg, *, seed: int = 7, scale: float = 0.05) -> dict[str, torch.Tensor]:
    """``{HF key: tensor}`` covering every rename target this carrier config declares."""
    dialect = weight_dialect_for(cfg).hf_dialect_map(cfg)
    table = sub_tensor_table(cfg)
    gen = torch.Generator().manual_seed(seed)
    recipes = {r.physical: r for r in dialect.recipes}
    out: dict[str, torch.Tensor] = {}

    def draw(name: str) -> torch.Tensor:
        row = table[name]
        return (torch.randn(row.shape, generator=gen) * scale).to(torch_dtype(row.dtype))

    for name, hf_key in dialect.renames:
        recipe = recipes.get(name)
        if recipe is None:
            out[hf_key] = draw(name)
            continue
        parts = [draw(member) for member in recipe.members]
        if name.endswith(("gate_up_packed", "down_packed")):
            experts = len(recipe.members) // (2 if name.endswith("gate_up_packed") else 1)
            out[hf_key] = torch.cat(parts, 0).reshape(experts, -1, parts[0].shape[-1])
        elif recipe.interleave == "gqa_grouped":
            groups = next(m.num_q_heads for m, _ in cfg.layers if hasattr(m, "num_q_heads"))
            out[hf_key] = torch.cat([p.reshape(groups, -1, p.shape[-1]) for p in parts], 1).reshape(
                -1, parts[0].shape[-1]
            )
        else:
            out[hf_key] = torch.cat(parts, 0)
    return out


__all__ = ["hf_weights"]
