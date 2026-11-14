"""GPU qualification of the decode grid order: which CTA evaluates a sequence changes no result bit."""

import json

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import SM90
from isoexec.ops.gdn.gdn_cpr_sm90.tests.bench_decode_late_gpu import initialize, prefix_lengths
from isoexec.ops.gdn.gdn_cpr_sm90.tests.test_decode_late_gpu import _case, _state

pytestmark = SM90


@pytest.mark.parametrize("n,hk,hv", [(1, 4, 12), (3, 2, 4), (176, 4, 12), (219, 4, 12), (400, 4, 8), (493, 4, 8)])
def test_ordered_graph_matches_lane_order_graph_across_chunk_boundaries(n, hk, hv):
    """Requests start at every row of a chunk, so each replay closes the chunk of a different set of them;
    both graphs see the same fresh inputs for 130 steps (two boundaries per request)."""
    torch.manual_seed(469424)
    args, slots, mapping, _, _, rows, count = _case(n, hk, hv, padding=False)
    plain, ordered = (_state(rows, hv, count, mapping) for _ in range(2))
    initialize(args, [plain, ordered], slots, prefix_lengths(n, True))
    if n > 2:
        slots[n // 2] = -1   # a NULL lane: neither read nor written, wherever the order puts it
    graphs, outputs = [], []
    for state, use_order in ((plain, False), (ordered, True)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            order = G.decode_order(state, slots) if use_order else None
            out = G.decode(*args, state, slots, split=1, order=order)
        graphs.append(graph)
        outputs.append(out)
    live = slots >= 0
    for step in range(130):
        for tensor in args[:5]:
            tensor.normal_(std=.1)
        row = ordered.pos[slots.clamp_min(0).long(), 0, 0] % G.C
        first = ((row == G.C - 1) & live).cpu()
        graphs[0].replay()
        graphs[1].replay()
        picked = order.cpu().long()
        assert sorted(picked.tolist()) == list(range(n)), (n, step)
        lead = int(first.sum())
        assert bool(first[picked[:lead]].all()), (n, step)
        assert picked[:lead].tolist() == sorted(picked[:lead].tolist()), (n, step)
        assert picked[lead:].tolist() == sorted(picked[lead:].tolist()), (n, step)
        assert bitwise_equal(outputs[0][live], outputs[1][live]), (n, step)
    assert bitwise_equal(plain.data, ordered.data)
    assert bitwise_equal(plain.work, ordered.work)
    print(json.dumps({"N": n, "hv": hv, "graph_replays": 130, "null_lane": n > 2, "bitwise": "passed"}), flush=True)

