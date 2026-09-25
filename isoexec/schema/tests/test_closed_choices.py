"""Foreign config values refuse at construction as well as at the JSON boundary."""

import json

import pytest

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import (
    Mlp,
    Mtp,
    config_from_json,
    config_json,
)


@pytest.mark.parametrize("field,value", [("activation", "gelu"), ("routing", "sigmoid_topk")])
def test_unsupported_mlp_choice_refuses_at_construction(field, value):
    with pytest.raises(ValueError, match=field):
        Mlp(intermediate_size=64, **{field: value})


def test_unsupported_mtp_projection_and_removed_chaining_refuse():
    with pytest.raises(ValueError, match="proj"):
        Mtp(depth=1, proj="separate_e_h")
    with pytest.raises(TypeError, match="chaining"):
        Mtp(depth=1, chaining="parallel")


def test_json_cannot_construct_an_unsupported_activation():
    cfg = tiny_configs()["tiny_dense"]
    doc = json.loads(config_json(cfg))
    doc["layers"][0][1]["activation"] = "gelu"
    with pytest.raises(ValueError, match="activation"):
        config_from_json(json.dumps(doc))


# What ``trainer_op_table`` BINDS for an admitted config choice moved to
# ``runtimes/eager/tests/test_config_choice_bindings_cpu.py``: it is a statement about the host
# table rather than about this file's subject, and asserting it here made ``schema/`` import
# ``common/``, which is a backward tier edge ``checks/lint.py`` now forbids.
