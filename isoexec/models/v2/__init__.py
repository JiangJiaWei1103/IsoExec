"""Built-in V2 packages use HF configs and existing shard-aware checkpoint mappings.

Model implementations live in ``qwen3_5`` and ``qwen2_moe``; checkpoint variants
retain separate config directories.
"""

from isoexec.model.v2 import ModelSource, ModelSourceError
from isoexec.model.v2.weights import WeightMap, WeightRef
from isoexec.model.v2.weight_recipes import (
    SourceSlice, WeightRecipe, concatenate_rows, select_rows, select_interleaved_rows,
)

__all__ = ["ModelSource", "ModelSourceError", "WeightMap", "WeightRef", "SourceSlice", "WeightRecipe",
           "concatenate_rows", "select_rows", "select_interleaved_rows"]
