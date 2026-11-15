"""fc1_gate_up (mm:cuda_wgmma_gate_up_v1) against the stock dense kernel (mm:triton_batch_invariant), raw bits,
for every built width and warpgroup count: the battery of twin class mm.dense.sm90_wgmma_v1."""

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.mm import mm_tiles
from isoexec.ops.mm.mm_sm90 import ops as G

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)


@pytest.mark.parametrize("k,n,width", [(128, 100, 40), (5120, 4352, 72), (192, 6000, 104), (64, 8704, 136)])
@pytest.mark.parametrize("scale", [1.0, 2.0 ** -65])
def test_gate_and_up_match_the_stock_kernel_under_graph_replay(k, n, width, scale):
    """Row counts on both sides of every warpgroup boundary; each graph is replayed on fresh inputs, so a result
    that depended on the capture-time operands would differ. ``scale`` 2^-65 drives the sums into FP32
    subnormals."""
    torch.manual_seed(470058)
    assert G.tile_channels(n, torch.device("cuda")) == width
    stock = mm_tiles._stock()
    gate, up = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * scale for _ in range(2))
    with torch.no_grad():
        for rows in (1, 63, 64, 65, 128, 129, 192, 219, 256):
            x = torch.empty(rows, k, device="cuda", dtype=torch.bfloat16)
            assert G.serves(x, gate, up)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = G.fc1_gate_up(x, gate, up)
            for replay in range(3):
                x.copy_(torch.randn(rows, k, device="cuda") * scale)
                graph.replay()
                for name, out, weight in (("gate", got[0], gate), ("up", got[1], up)):
                    assert bitwise_equal(out, stock(x, weight.t())), (name, rows, replay)
