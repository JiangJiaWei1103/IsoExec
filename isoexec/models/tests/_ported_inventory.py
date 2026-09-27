"""Shared ordered inventory checks between composed models and the incumbent vocabulary. Families
supply ``FIXTURES``, ``MODEL`` and checkpoint cases; comparison covers names, shapes, dtypes and
shard axes.
"""

from __future__ import annotations

from isoexec.nn import inventory
from isoexec.schema import sub_tensor_table, ties_for

from isoexec.models.tests._ported_weights import assert_in_order


def test_inventory_equals_the_incumbent_vocabulary(request, hf):
    module = request.module
    cfg, incumbent_cfg = module.FIXTURES.configs(hf)
    got = list(inventory(module.MODEL(cfg)).values())
    want = list(sub_tensor_table(incumbent_cfg).values())
    assert_in_order(got, want, "row")


def test_ties_and_synced_buffers_agree_with_the_incumbent(request, hf):
    """Check parameter-identity ties and synced buffers. These families have neither; GLM supplies
    its own case for the router correction buffer.
    """
    module = request.module
    cfg, incumbent_cfg = module.FIXTURES.configs(hf)
    inv = inventory(module.MODEL(cfg))
    assert inv.ties == ties_for(incumbent_cfg) == ()
    assert inv.aliases == ()
    assert dict(inv.buffers) == {}
