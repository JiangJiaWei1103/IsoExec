"""L0 (CPU): the SGLang cpr boundary driver --- the arithmetic that replaces a device sync.

M7-S1 part 3 step 2. ``CprGDN.decode`` decides whether to close a chunk by reading the crossing mask
back to the host (``bool(crossed.any().item())``), and that one call is what makes a hybrid decode
uncapturable. The driver replaces it with a host computation over facts SGLang already keeps on the
CPU, so the whole claim reduces to: **does it pick exactly the rows the eager branch would have?**
That is arithmetic, and it is tested here without a GPU, an engine or a pool.

The three cases that matter and are easy to get wrong:

* ``seq_lens`` on a decode step ALREADY counts this step's token (SGLang adds it in
  ``prepare_for_decode``, before the forward is built), so the position to compare against the chunk
  size is ``seq_lens - 1``. Off by one here and every boundary fires one step late -- silently, with
  plausible logprobs.
* position 0 is not a boundary. ``0 % C == 0`` is true and a fresh prompt must not be resynced.
* an extend step's position is the CACHED PREFIX, which is 0 for every config that has GDN rows
  (``step_facts`` refuses otherwise) but is read rather than assumed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.sglang.bindings import (
    BindingError,
    step_facts,
)
from isoexec.runtimes.sglang.gdn_driver import (
    CprBoundaryDriver,
)

C = 64


class _Pool:
    def __init__(self):
        self.lazy_resync = False
        self._driver_managed = False


class _Layer:
    """A stand-in for ``SGLangGDNStateLayer``: the three members the driver touches."""

    def __init__(self, chunk_size=C):
        self.chunk_size = chunk_size
        self._pool = _Pool()
        self.live_weight_reads = 0

    def pool(self):
        return self._pool

    def pool_with_live_weights(self):
        self.live_weight_reads += 1
        return self._pool


def _fb(mode="DECODE", seq_lens=(64, 65, 129), slots=(1, 2, 3), prefix=None, lens=None):
    B = len(seq_lens)
    T = B if mode == "DECODE" else sum(lens)
    return SimpleNamespace(
        forward_mode=SimpleNamespace(name=mode),
        batch_size=B,
        input_ids=torch.arange(T),
        req_pool_indices=torch.tensor(slots, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        out_cache_loc=torch.arange(T),
        positions=torch.arange(T, dtype=torch.int64),
        extend_seq_lens_cpu=None if mode == "DECODE" else list(lens),
        extend_prefix_lens_cpu=None if mode == "DECODE" else list(prefix or [0] * B),
    )


def _driver(n=3, **kw):
    return CprBoundaryDriver([_Layer() for _ in range(n)], **kw)


# ------------------------------------------------------------------------------------------------------
# construction
# ------------------------------------------------------------------------------------------------------


def test_construction_latches_lazy_resync_and_scheduler_owned_lifetime():
    d = _driver()
    assert d.chunk_size == C and d.stacked is False
    assert all(st.pool().lazy_resync for st in d.state_layers)
    assert all(st.pool()._driver_managed for st in d.state_layers), (
        "under capture the LRU stamp is written by a captured kernel with the CAPTURE-TIME clock, so "
        "an eviction decided on those stamps could steal a live request's row"
    )
    assert d.describe()["lazy_resync"] and d.describe()["driver_managed"]


def test_no_layers_and_disagreeing_chunk_sizes_are_refused():
    with pytest.raises(BindingError, match="at least one"):
        CprBoundaryDriver([])
    with pytest.raises(BindingError, match="chunk size"):
        CprBoundaryDriver([_Layer(64), _Layer(32)])


# ------------------------------------------------------------------------------------------------------
# the arithmetic
# ------------------------------------------------------------------------------------------------------


def test_a_decode_step_counts_the_tokens_BEFORE_it():
    d = _driver()
    facts = step_facts(_fb(seq_lens=(64, 65, 129)))
    assert d.tokens_before_step(facts) == (63, 64, 128), (
        "SGLang increments seq_lens in prepare_for_decode, before the forward: the position to test "
        "against the chunk size is seq_lens - 1"
    )


def test_an_extend_step_uses_the_cached_prefix():
    d = _driver()
    facts = step_facts(_fb(mode="EXTEND", seq_lens=(5, 7), slots=(1, 2), lens=(5, 7)))
    assert d.tokens_before_step(facts) == (0, 0)


def test_only_a_positive_multiple_of_the_chunk_size_is_a_boundary():
    d = _driver()
    # positions before this step: 63, 64, 128, 0, 129
    facts = step_facts(_fb(seq_lens=(64, 65, 129, 1, 130), slots=(1, 2, 3, 4, 5)))
    assert d.pending(facts) == [(2, 64), (3, 128)]


def test_position_zero_is_not_a_boundary():
    """``0 % C == 0`` is true; a fresh prompt's first decode must not resync."""
    d = _driver()
    assert d.pending(step_facts(_fb(seq_lens=(1, 1), slots=(0, 1)))) == []


def test_the_slot_is_the_request_pool_index_verbatim():
    """SGLang hands the state slot over directly; there is no block-table reconstruction to get wrong."""
    d = _driver()
    facts = step_facts(_fb(seq_lens=(65, 65), slots=(7, 0)))
    assert d.pending(facts) == [(7, 64), (0, 64)]


# ------------------------------------------------------------------------------------------------------
# the service call
# ------------------------------------------------------------------------------------------------------


def _spy(monkeypatch):
    calls = []
    from isoexec.ops.gdn_sm90 import gdn_cpr_state

    def fake(layers, slot_pos):
        calls.append((tuple(layers), list(slot_pos)))
        return len(slot_pos)

    monkeypatch.setattr(gdn_cpr_state, "layer_batched_resync", fake)
    return calls


def test_a_step_with_no_boundary_issues_no_resync(monkeypatch):
    calls = _spy(monkeypatch)
    d = _driver()
    assert d.service(step_facts(_fb(seq_lens=(10, 20, 30)))) == 0
    assert calls == []
    assert d.stats == {"steps": 1, "boundary_steps": 0, "rows": 0}


def test_the_resync_is_issued_PER_LAYER_and_on_the_live_weights(monkeypatch):
    """One call per layer, each with that layer's pool alone.

    ``layer_batched_resync`` called with a single layer degenerates to exactly the tensors, the
    ``cu_seqlens`` grid and the entry-state read that the eager ``CprGDN._resync`` builds, so the
    per-layer form is bitwise the capture-off path by construction rather than by measurement.
    """
    calls = _spy(monkeypatch)
    d = _driver(n=3)
    facts = step_facts(_fb(seq_lens=(65, 10, 129), slots=(1, 2, 3)))
    assert d.service(facts) == 3 * 2  # two boundary rows, three layers
    assert len(calls) == 3
    assert [len(layers) for layers, _ in calls] == [1, 1, 1]
    assert [pairs for _, pairs in calls] == [[(1, 64), (3, 128)]] * 3
    assert [layers[0] for layers, _ in calls] == [st.pool() for st in d.state_layers]
    assert all(st.live_weight_reads == 1 for st in d.state_layers), (
        "the resync recomputes the matched prep from A_log / dt_bias, so it must see the weights a "
        "sync between two decode steps installed"
    )
    assert d.stats == {"steps": 1, "boundary_steps": 1, "rows": 6}


def test_the_stacked_form_is_available_and_folds_every_layer_into_one_call(monkeypatch):
    calls = _spy(monkeypatch)
    d = _driver(n=3, stacked=True)
    d.service(step_facts(_fb(seq_lens=(65, 10, 129), slots=(1, 2, 3))))
    assert len(calls) == 1 and len(calls[0][0]) == 3


def test_a_ragged_batch_is_refused_rather_than_zipped_short():
    """``zip`` would silently truncate; a slot list that has come apart from the lengths must be loud."""
    import dataclasses

    d = _driver()
    facts = step_facts(_fb(seq_lens=(65, 65), slots=(1, 2)))
    with pytest.raises(BindingError, match="request slots"):
        d.pending(dataclasses.replace(facts, req_pool_indices_cpu=(1,)))
