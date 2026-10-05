"""Built-in V2 author packages use config.py, model.py and weight.py.

Source preparation lives in ``isoexec.model.v2``. Model implementations added
under this namespace remain independent of the V1 catalog and runtime adapters.
"""

from isoexec.model.v2 import ModelSource, ModelSourceError
from isoexec.model.v2.weights import WeightMap, WeightRef
from isoexec.model.v2.weight_recipes import (
    SourceSlice, WeightRecipe, concatenate_rows, select_rows, select_interleaved_rows,
)

__all__ = ["ModelSource", "ModelSourceError", "WeightMap", "WeightRef", "SourceSlice", "WeightRecipe",
           "concatenate_rows", "select_rows", "select_interleaved_rows"]
