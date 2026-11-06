"""Row tables the tests fold, frozen as canonical config JSON in ``fixtures/row_tables.json`` and
rebuilt through ``config_from_json``: the two tiny tables (``tiny_moe``, ``tiny_dense``) and the
released Qwen3.6-27B dense hybrid (``qwen3_6_27b``)."""

from __future__ import annotations

import json
import os

from isoexec.schema import ModelConfig, config_from_json

_FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "row_tables.json")


def row_table(name: str) -> ModelConfig:
    with open(_FIXTURE, encoding="utf-8") as f:
        return config_from_json(json.dumps(json.load(f)[name]))


def tiny_configs() -> dict[str, ModelConfig]:
    return {name: row_table(name) for name in ("tiny_moe", "tiny_dense")}
