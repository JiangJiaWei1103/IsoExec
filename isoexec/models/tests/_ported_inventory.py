"""PROOF 1 (L0, CPU): a composed model and the incumbent vocabulary declare the SAME tensors --
the driver, shared by the five ported folders.

``inventory(Model(cfg))`` must equal ``schema/vocabulary.py::sub_tensor_table(cfg)`` as an ORDERED
LIST -- names, full logical shapes, held dtypes and ``ShardAxis`` field for field. This is the
decisive test of a port: it says the new composition declares exactly the model the old fold
described, for the real geometry and not only for a shrunken stand-in.

A dict comparison would pass on a table whose rows are in a different order, and the order is
load-bearing: it is the order the sharder plans in, the order the checkpoint importer walks and the
order a destination plan is compared in.

Both sides are built from ONE HF dict (each folder's ``_fixtures``), so the two importers would
have to drift the same way for a case to go quietly wrong. It runs on meta -- no bytes, no device.

A folder supplies ``FIXTURES`` and ``MODEL``, an ``hf`` fixture parametrized over its two
checkpoints, and then writes the geometry and the axes that are its own.
"""

from __future__ import annotations

from isoexec.nn import inventory
from isoexec.schema import sub_tensor_table, ties_for

from ._ported_weights import assert_in_order


def test_inventory_equals_the_incumbent_vocabulary(request, hf):
    module = request.module
    cfg, incumbent_cfg = module.FIXTURES.configs(hf)
    got = list(inventory(module.MODEL(cfg)).values())
    want = list(sub_tensor_table(incumbent_cfg).values())
    assert_in_order(got, want, "row")


def test_ties_and_synced_buffers_agree_with_the_incumbent(request, hf):
    """The tie is read off parameter IDENTITY; the config side says the same thing from the config.

    These checkpoints untie, so both sides say "no ties" -- and that is the assertion, because a
    port that accidentally handed the embedding's parameter to the head would produce a model with
    one fewer tensor and the ordered comparison above would report it as a length difference rather
    than as the tie it is.

    Nothing travels as a synced buffer either: a router correction bias is the only row in the
    fleet that does, and none of the folders importing this case has one. GLM, which does, writes
    its own version of both cases.
    """
    module = request.module
    cfg, incumbent_cfg = module.FIXTURES.configs(hf)
    inv = inventory(module.MODEL(cfg))
    assert inv.ties == ties_for(incumbent_cfg) == ()
    assert inv.aliases == ()
    assert dict(inv.buffers) == {}
