"""Integer coverage and synchronization obligations of the opt-in persistent collective."""

import ast
import importlib

import pytest
import torch

AR = importlib.import_module("isoexec.ops.collectives.pik.allreduce")
CG = importlib.import_module("isoexec.ops.collectives.pik.codegen")


@pytest.mark.parametrize("count", [1, 2, 15, 16, 1025, 2048, 2049, 5120, 73728, 73729,
                                   225280, 280320, 281600, 252416, 524288])
def test_grid_strided_tiles_cover_every_element_once(count):
    block = AR._FUSED_BLOCK
    grid = AR._fused_grid(count, persistent=True)
    assert 1 <= grid <= 36
    intervals = []
    for pid in range(grid):
        for tile_base in range(0, count, grid * block):
            first = tile_base + pid * block
            if first < count:
                intervals.append((first, min(first + block, count)))
    end = 0
    for first, last in sorted(intervals):
        assert first == end, "overlapping or missing output element"
        end = last
    assert end == count


@pytest.mark.parametrize("world", [2, 4, 8])
def test_block_major_flags_have_one_writer_and_contiguous_peer_reads(world):
    nb = AR._PERSISTENT_GRID
    seen = set()
    for region in (0, 1):
        for pid in range(nb):
            reads = [region * world * nb + pid * world + rank for rank in range(world)]
            assert reads == list(range(reads[0], reads[0]+world))
            for rank, address in enumerate(reads):
                assert address not in seen
                seen.add(address)
                assert (address * 4) % 4 == 0
                # The producer for this word is exactly (source rank, pid, tid0).
                assert address == region * world * nb + rank + pid * world
    assert seen == set(range(2 * world * nb))


@pytest.mark.parametrize("push", [False, True])
@pytest.mark.parametrize("vec", [1, 4])
def test_source_keeps_original_float_core_and_completes_every_tile_before_trailing_ack(push, vec):
    for wire, root in ((False, False), (False, True), (True, False), (True, True)):
        source = CG._persistent_fused_ar_tmpl(4, push, wire, root, vec)
        ast.parse(source)
        assert CG._ar_core(4, push, wire, root, vec) in source
        start = source.index("for tile_base in range(0, n, tl.num_programs(0) * BLOCK)")
        assert source.index("ready0 = tl.min(") < start
        assert start < source.index("seq1 = tl.load(ep_ptr")
        assert "base + tile_base, n - tile_base, BLOCK" in source
        assert source.count("st.release.sys.global.u32") == 8
        assert source.count("ld.acquire.sys.global.u32") == 2
        assert source.count("@publish st.release.sys.global.u32") == 8
        assert source.count("is_pure=False") == 10 and source.count("~{memory}") == 10
        assert "tl.atomic_" not in source
        for region in (0, 1):
            assert f"v{region} - seq{region} >= 0" in source


def test_all_synchronization_scalars_have_one_runtime_abi():
    source = CG._persistent_fused_ar_tmpl(4, True, False, True, 4)
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "kernel")
    names = next(k.value for k in function.decorator_list[0].keywords if k.arg == "do_not_specialize")
    assert set(ast.literal_eval(names)) == {"base", "n", "NB", "my_slot0", "my_slot1", "wbase1"}
    args = {a.arg: ast.unparse(a.annotation) for a in function.args.args if a.annotation}
    assert all(args[name] == "tl.int32" for name in ast.literal_eval(names))


def test_persistent_mode_has_a_separate_admission_key(monkeypatch):
    monkeypatch.setattr(AR, "_world", lambda group: 4)
    monkeypatch.setattr(AR, "_group_key", lambda group: "communicator")
    partial = torch.zeros(219*5120)
    plan = AR._fused_plan(partial.numel(), 4, 4)
    atomic = AR._fused_key(partial, None, torch.bfloat16, plan)
    persistent = AR._fused_key(partial, None, torch.bfloat16, plan, persistent=True)
    assert atomic != persistent and persistent[-2:] == ("persistent", 36)
    probe = AR._fused_other_grid(partial, 4, plan, persistent=True)
    assert probe is not None
    assert AR._fused_grid(plan[1], persistent=True) != AR._fused_grid(probe.numel()//4, persistent=True)


def test_persistent_dispatch_is_explicit_and_new_lengths_do_not_re_admit(monkeypatch):
    from isoexec.ops.collectives.tests.test_pik_fused_barrier_cpu import _FakeDist, _reset_fused_state

    _reset_fused_state()
    fake = _FakeDist()
    monkeypatch.setattr(AR, "dist", fake)
    monkeypatch.setattr(AR, "_capturing", lambda: False)
    modes = []
    def candidate(partial, group, out, root_dtype=None, *, persistent=False):
        modes.append(persistent)
        return partial * 2
    monkeypatch.setattr(AR, "_p2p_fused", candidate)
    monkeypatch.setattr(AR, "_p2p_unfused", lambda partial, *args: partial * 2)
    AR.set_fused_enabled(True)
    AR.set_fused_persistent_enabled(True)
    try:
        AR._tree_all_reduce_p2p(torch.arange(64, dtype=torch.float32), None, None)
        votes = fake.all_reduces
        assert AR.fused_counts()["persistent_admitted"] == 1
        def no_sync(*args, **kwargs):
            raise AssertionError("new token count repeated host synchronization")
        monkeypatch.setattr(AR, "_agree", no_sync)
        for n in (128, 2048, 2064, 8192):
            AR._tree_all_reduce_p2p(torch.arange(n, dtype=torch.float32), None, None)
        assert fake.all_reduces == votes
        assert modes and all(modes)
        assert AR.fused_counts()["persistent_calls"] == 5
    finally:
        _reset_fused_state()
        AR.set_fused_enabled(False)


def test_a_peer_can_veto_persistent_mode_without_mixing_protocols(monkeypatch):
    from isoexec.ops.collectives.tests.test_pik_fused_barrier_cpu import _FakeDist, _reset_fused_state

    class ModeVeto(_FakeDist):
        def all_reduce(self, tensor, op=None, group=None):
            self.all_reduces += 1
            if self.all_reduces == 2:  # agree fused enabled, then veto persistent
                tensor.fill_(0)
    _reset_fused_state()
    monkeypatch.setattr(AR, "dist", ModeVeto())
    monkeypatch.setattr(AR, "_capturing", lambda: False)
    modes = []
    def candidate(partial, group, out, root_dtype=None, *, persistent=False):
        modes.append(persistent)
        return partial * 2
    monkeypatch.setattr(AR, "_p2p_fused", candidate)
    monkeypatch.setattr(AR, "_p2p_unfused", lambda partial, *args: partial * 2)
    AR.set_fused_enabled(True)
    AR.set_fused_persistent_enabled(True)
    try:
        AR._tree_all_reduce_p2p(torch.arange(64, dtype=torch.float32), None, None)
        assert modes and not any(modes)
        assert AR.fused_counts()["persistent_calls"] == 0
    finally:
        _reset_fused_state()
        AR.set_fused_enabled(False)


@pytest.mark.parametrize("push,wire,root,vec", [(p, w, r, v) for p in (False, True)
    for w, r in ((False, False), (False, True), (True, False), (True, True)) for v in (1, 4)])
def test_aot_stored_value_dag_keeps_peer_order_and_rounding(push, wire, root, vec):
    from isoexec.ops.collectives.tests.test_pik_ar_vec_cpu import _skeletons
    ref = _skeletons(4, push, root, vec, in_bf16=wire)
    source = CG._persistent_fused_ar_tmpl(4, push, wire, root, vec)
    got = _skeletons(4, push, root, vec, src=source, in_bf16=wire, block=2048,
                     tag=f"_persistent_dag_{int(push)}_{int(wire)}_{int(root)}_{vec}")
    assert ref == got
    assert len(got) == (4 if push else 1)
    assert sum(t == "arith.addf" for t in got[0]) == 3
    assert sum(t == "arith.truncf" for t in got[0]) == int(root)
