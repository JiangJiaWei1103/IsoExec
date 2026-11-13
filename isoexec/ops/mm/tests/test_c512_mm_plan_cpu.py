"""Check that NUM_SMS changes only persistent tile ownership, not K splitting."""

import pytest

from isoexec.ops.mm.tests.bench_c512_mm_gpu import program_tiles, _config


@pytest.mark.parametrize("m,n,bm,bn", [(1, 4352, 64, 128), (219, 4120, 64, 128),
                                     (219, 4352, 64, 256), (493, 62080, 128, 256)])
def test_each_output_tile_has_exactly_one_program_at_every_multiplier(m, n, bm, bn):
    count = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    for mult in (1, 2, 3, 4):
        assigned = [tile for work in program_tiles(m, n, bm, bn, 132 * mult) for tile in work]
        assert sorted(assigned) == list(range(count))


def test_config_uses_the_same_small_and_large_boundaries_as_runtime():
    from types import SimpleNamespace

    key = (5120, 4352, "bf16")
    stock, decode, small, large = ({"name": name} for name in ("stock", "decode", "small", "large"))
    table = SimpleNamespace(_STOCK_CFG={"bf16": stock}, _TILE_TABLE={},
                            _DECODE_TILE_TABLE={key: decode},
                            _DECODE_SMALL_M={key: (192, small)}, _DECODE_LARGE_M={key: (384, large)})
    for m, want in ((1, small), (192, small), (193, decode), (219, decode), (383, decode), (384, large)):
        got = _config(table, m, *key)
        assert got == want and got is not want
