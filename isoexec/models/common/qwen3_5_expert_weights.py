"""Bounded checkpoint reads of one Qwen expert and its local projection shard."""

import torch

from isoexec.model.v2.weight_recipes import SourceShapes, SourceSlice, WeightRecipe
from isoexec.runtimes.parallel import LocalSpec


def expert_projection(key: str, *, expert_id: int, experts: int, intermediate: int,
                      hidden: int, role: str) -> WeightRecipe:
    if role not in ("gate", "up", "down") or not 0 <= expert_id < experts:
        raise ValueError("Qwen expert projection requires a valid global expert and role")
    down = role == "down"
    rows, columns = (hidden, intermediate) if down else (2 * intermediate, hidden)
    part = intermediate if role == "up" else 0

    def plan(spec: LocalSpec, shapes: SourceShapes) -> tuple[SourceSlice, ...]:
        expected = (hidden, intermediate) if down else (intermediate, hidden)
        split = 1 if down else 0
        if spec.full_shape != expected or spec.dim not in (None, split):
            raise ValueError("Qwen expert local plan has the wrong global shape or split dimension")
        shape = shapes[key]
        if shape not in ((experts, rows, columns), (experts * rows, columns)):
            raise ValueError("Qwen packed experts require the declared stacked or flattened checkpoint geometry")
        ranges = ((0, expected[split]),) if spec.dim is None else spec.ranges
        pieces = []
        for start, stop in ranges:
            if not 0 <= start < stop <= expected[split]:
                raise ValueError("Qwen expert read exceeds its logical projection")
            row = slice(0, hidden) if down else slice(part + start, part + stop)
            column = slice(start, stop) if down else slice(None)
            index = ((slice(expert_id, expert_id + 1), row, column) if len(shape) == 3
                     else (slice(expert_id * rows + row.start, expert_id * rows + row.stop), column))
            pieces.append(SourceSlice(key, index))
        return tuple(pieces)

    def build(values: tuple[torch.Tensor, ...], spec: LocalSpec) -> torch.Tensor:
        del spec
        logical = tuple(value.squeeze(0) if value.ndim == 3 else value for value in values)
        return torch.cat(logical, dim=1 if down else 0)

    return WeightRecipe((key,), plan, build)


__all__ = ["expert_projection"]
