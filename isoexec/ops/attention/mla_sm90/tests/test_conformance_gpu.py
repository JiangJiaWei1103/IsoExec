"""pytest entry point: every relation of the suite against ``mla_sm90`` (skips until the kernels land).

Run: ``CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. python -m pytest -q isoexec/ops/attention/mla_sm90/tests``.
Env knobs: ``ISOEXEC_MLA_SM90_SEG`` (default 512), ``ISOEXEC_MLA_SM90_HEADS`` (comma list, default 5,10,20).
A failing relation's message names the check, the shapes and the first differing index.
"""

import os

import pytest
import torch

from ._harness import cuda_ok, load_backend
from ._relations import RELATIONS, Config, run_relation

pytestmark = pytest.mark.skipif(not cuda_ok(), reason="requires an SM90 (H100) device")

SEG = int(os.environ.get("ISOEXEC_MLA_SM90_SEG", 512))
HEADS = [int(h) for h in os.environ.get("ISOEXEC_MLA_SM90_HEADS", "5,10,20").split(",")]


@pytest.fixture(scope="module")
def sm90():
    backend, why = load_backend("mla_sm90", SEG)
    if backend is None:
        pytest.skip(f"mla_sm90 forward not importable: {why}")
    return backend


_IDENTITY = {}


def _assert_outcome(o):
    ident = o.witness.get("kernel_identity")
    if ident is not None:
        first = _IDENTITY.setdefault("first", ident)
        assert ident == first, f"kernel sources changed during the session: {first} -> {ident}; rerun"
    if o.status == "n/a":
        pytest.skip("; ".join(o.notes + o.skipped) or "not applicable")
    lines = [f"{o.relation} [{o.backend}] -> {o.status}"]
    lines += [f"  {d.name}: shape={d.shape} {d.detail}" for d in o.failures[:20]]
    lines += [f"  note: {n.splitlines()[0]}" for n in o.notes[:10]]
    lines += [f"  metrics: {o.metrics.get('worst')}"] if o.metrics else []
    assert o.status == "pass", "\n".join(lines)


@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("relation", list(RELATIONS))
def test_relation(sm90, relation, heads):
    torch.backends.cuda.matmul.allow_tf32 = False
    _assert_outcome(run_relation(relation, sm90, Config(heads=heads, seg=SEG)))
