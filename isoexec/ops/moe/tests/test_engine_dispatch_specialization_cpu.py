"""Token geometry is runtime i32; only bounded BLOCK and model geometry specialize."""

import pytest

pytest.importorskip('triton')
from isoexec.ops.moe import engine_dispatch as E


@pytest.mark.parametrize('name,names', [
    ('_route_slots', ('R', 'CAPACITY')),
    ('_pack_routes', ('P',)), ('_restore_terms', ('R',)),
    ('_expert_input_map', ('T', 'RANK', 'CAP')), ('_expert_payload', ('P',)),
    ('_return_slots', ('START', 'R', 'CAP')), ('_return_ordinals', ('START', 'R')),
])
def test_token_geometry_never_specializes(name, names):
    kernel = getattr(E, name)
    params = {p.name: p for p in kernel.params}
    assert {p.name for p in kernel.params if p.do_not_specialize} == set(names)
    for arg in names:
        assert params[arg].annotation_type == 'i32'
        assert not params[arg].is_constexpr
    assert all(params[n].is_constexpr for n in ('BLOCK',) if n in params)
