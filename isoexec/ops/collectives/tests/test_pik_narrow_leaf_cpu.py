"""CPU guarantees for pik's NARROW-LEAF admission -- the zero-trip k-loop class of bug.

Every pik leaf-tree kernel (``_leaf_partial_kernel`` in gemm.py, and the ``fused``/``split`` kernels
codegen.py emits from the same ``_configs``/``_prune`` pair) walks one leaf with

    for _ in range(LEAF_K // BLOCK_K)

which is a FLOOR. If BLOCK_K > LEAF_K the loop runs ZERO times and the kernel stores its untouched
zero accumulator: a GEMM that returns exact zeros, silently, at full speed -- and, because
``_bench_schedules`` picks by wall clock, a kernel that computes nothing WINS the bench and is then
cached to disk. The invariant that stands between a narrow leaf and that outcome is ``BLOCK_K | LEAF_K``,
which ``_prune`` enforces for the arch's autotune space but which its fail-open fallback config used to
violate (a hard-coded BLOCK_K=32 returned whenever the space had no divisor -- i.e. for every
LEAF_K < 32, since both arch spaces start at BLOCK_K=64).

What can be pinned without a GPU is the ADMISSION ALGEBRA, which is the entire fix:

  1. ``_prune`` never returns a config violating ``BLOCK_K | LEAF_K``, over both shipped arch spaces
     and every leaf width a ReductionPlan can produce.
  2. ``_fallback_config`` RAISES rather than returning an illegal config when no legal BLOCK_K exists.
  3. ``_sched_candidates`` offers no Triton schedule at a leaf ``triton_leaf_ok`` refuses, and
     ``_bench_schedules``' empty-result fallback stays inside the candidate list.
  4. ``autotune_cache._cfg_legal`` drops a disk entry written by an older pruner (a tuning cache is
     replayed WITHOUT re-running ``early_config_prune``, so a poisoned entry is otherwise permanent).

The bits of every shape that already had a legal BLOCK_K are untouched by construction: for
LEAF_K >= 64 the arch space itself supplies divisors and the fallback never fires, and at LEAF_K == 32
the repaired fallback returns the SAME (64, 64, 32) config it always did.

Run (CPU only):
    uv run --isolated --extra dev python -m pytest \
        isoexec/ops/collectives/tests/test_pik_narrow_leaf_cpu.py -q
"""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import types

import pytest

triton = pytest.importorskip("triton")

_PIK = pathlib.Path(__file__).resolve().parents[1] / "pik"


def _mod(name: str):
    """Import a pik submodule without running ``pik/__init__.py``, which asks for a CUDA device.

    A namespace-package stub whose ``__path__`` is the vendored pik directory is registered as ``pik``
    first, so the submodules' relative imports resolve normally and nothing touches the GPU.
    """
    if "pik" not in sys.modules or not hasattr(sys.modules["pik"], "__path__"):
        stub = types.ModuleType("pik")
        stub.__path__ = [str(_PIK)]  # type: ignore[attr-defined]
        sys.modules.setdefault("pik", stub)
    # gemm.py builds its autotune space AT IMPORT (`@triton.autotune(configs=_configs())`), and
    # `_configs` asks `arch.current()` which device this is. Pin it to Hopper for the CPU run; every
    # assertion below feeds the arch's config LIST in explicitly, so the pin decides nothing.
    a = importlib.import_module("pik.arch")
    a.current = lambda device=None: a.HOPPER  # type: ignore[assignment]
    return importlib.import_module(f"pik.{name}")


def _inject_cublas(monkeypatch, module):
    """Point pik's cuBLAS binding at a stand-in, whatever has already been imported.

    ``gemm.py`` reaches its binding with ``from . import cublas``, which reads the ``pik`` package's
    ATTRIBUTE and only falls back to ``sys.modules`` when that attribute is missing. Replacing the
    ``sys.modules`` entry alone is therefore a no-op as soon as anything in the session has really
    imported ``pik.cublas`` -- another test module earlier in the same pytest run is enough -- and the
    test then measures the host's real cuBLAS availability instead of the one it asked for. Bind both,
    so the stand-in decides regardless of import order.
    """
    monkeypatch.setitem(sys.modules, "pik.cublas", module)
    pik = sys.modules.get("pik")
    if pik is not None:
        monkeypatch.setattr(pik, "cublas", module, raising=False)


@pytest.fixture(scope="module")
def gemm():
    return _mod("gemm")


@pytest.fixture(scope="module")
def arch():
    return _mod("arch")


def _space(arch_configs):
    """The autotune space as ``_configs()`` builds it, without asking the GPU which arch we are on."""
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_warps=w, num_stages=s)
        for bm, bn, bk, w, s in arch_configs
    ]


# Every leaf width a shipped ReductionPlan can produce: K_full / G for the row-parallel sites of the
# tiny (H=256), 9B (H=4096) and 35B (H=2048) models at G in {8, 16}, plus the degenerate narrow ones.
_LEAF_WIDTHS = [4, 8, 16, 32, 64, 128, 256, 512, 768, 1536]


@pytest.mark.parametrize("arch_name", ["hopper", "blackwell"])
@pytest.mark.parametrize("leaf_k", _LEAF_WIDTHS)
def test_prune_never_returns_a_block_k_that_does_not_tile_the_leaf(gemm, arch, arch_name, leaf_k):
    space = _space(arch._HOPPER_CONFIGS if arch_name == "hopper" else arch._BLACKWELL_CONFIGS)
    if not gemm.triton_leaf_ok(leaf_k):
        with pytest.raises(ValueError, match="no legal BLOCK_K"):
            gemm._prune(space, {"LEAF_K": leaf_k})
        return
    out = gemm._prune(space, {"LEAF_K": leaf_k})
    assert out, f"LEAF_K={leaf_k} on {arch_name}: pruner returned no config at all"
    for c in out:
        bk = c.kwargs["BLOCK_K"]
        # The load-bearing assertion: LEAF_K // BLOCK_K must be at least one k-loop trip.
        assert leaf_k % bk == 0, f"{arch_name} LEAF_K={leaf_k}: BLOCK_K={bk} does not tile the leaf"
        assert leaf_k // bk >= 1, f"{arch_name} LEAF_K={leaf_k}: BLOCK_K={bk} gives a ZERO-trip k-loop"


def test_the_narrow_leaves_are_exactly_the_ones_that_used_to_be_silently_zero(gemm, arch):
    """Regression witness: both arch spaces start at BLOCK_K=64, so LEAF_K in {8, 16} reached the
    fallback and got BLOCK_K=32 -> 16 // 32 == 0 trips. 32 reached it too and was fine (1 trip)."""
    for space in (arch._HOPPER_CONFIGS, arch._BLACKWELL_CONFIGS):
        assert min(bk for _, _, bk, _, _ in space) >= 64
    assert 16 // 32 == 0  # the arithmetic that produced the zeros
    assert gemm._fallback_config(32).kwargs["BLOCK_K"] == 32  # unchanged: no bits move at LEAF_K=32
    assert gemm._fallback_config(16).kwargs["BLOCK_K"] == 16  # repaired: one trip instead of zero
    assert gemm.triton_leaf_ok(16) and gemm.triton_leaf_ok(32)
    assert not gemm.triton_leaf_ok(8) and not gemm.triton_leaf_ok(4)


def test_sched_candidates_offers_no_triton_schedule_at_a_leaf_with_no_legal_block_k(gemm, monkeypatch):
    class _FakeCublas:
        @staticmethod
        def available():
            return True

    _inject_cublas(monkeypatch, _FakeCublas)
    narrow = gemm._sched_candidates(8, 8)
    assert narrow == ["cublas"], narrow
    wide = gemm._sched_candidates(8, 64)
    assert "cublas" in wide and "fused" in wide and "split8" in wide  # s == m is full split-K

    class _NoCublas:
        @staticmethod
        def available():
            return False

    _inject_cublas(monkeypatch, _NoCublas)
    with pytest.raises(ValueError, match="no Triton schedule"):
        gemm._sched_candidates(8, 8)


def test_bench_fallback_stays_inside_the_candidate_list(gemm):
    """A schedule that computes nothing is the FASTEST; the picker must never reach one that
    ``_sched_candidates`` deliberately withheld. The old ``best or "splitk"`` did exactly that."""
    src = pathlib.Path(gemm.__file__).read_text()
    assert "return best or cands[0]" in src
    assert 'return best or "splitk"' not in src


def test_autotune_cache_drops_entries_an_older_pruner_wrote():
    ac = _mod("autotune_cache")
    poisoned = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
    legal = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
    assert not ac._cfg_legal((230, 256, 16, 8), poisoned)  # 16 % 32 -> zero-trip
    assert not ac._cfg_legal((230, 256, 8, 2), poisoned)
    assert ac._cfg_legal((230, 256, 32, 8), poisoned)  # 32 % 32 == 0
    assert ac._cfg_legal((230, 256, 512, 8), legal)
    assert ac._cfg_legal(("not", "a", "leaf", "key"), legal)  # other kernels pass through
    assert ac._cfg_legal((1, 2), {"kwargs": {}, "num_warps": 4, "num_stages": 3})


# --------------------------------------------------------------------------------------------------
# The schedule picker's correctness cross-check (`_admit_schedules`).
#
# The zero-trip k-loop above is only half the story. The other half is WHY it survived: `_bench_schedules`
# ranked candidates by wall clock and nothing else, and a kernel that computes nothing is the fastest
# kernel there is -- so the broken schedule won every bench, deterministically, and was then cached to
# disk. `_try_smallm` has had an on-device bit-compare admission since it landed and could not have
# shipped this bug; the picker had no equivalent. These cases pin the equivalent.
#
# They run on CPU by monkeypatching `_dispatch`, which is the only thing in the admission that needs a
# GPU. What is under test is the admission ALGEBRA -- who is compared against whom, who is dropped, what
# happens when nobody agrees -- not any kernel.
# --------------------------------------------------------------------------------------------------

torch = pytest.importorskip("torch")


def _fake_dispatch(table):
    """A `_dispatch` stand-in that writes a per-schedule answer supplied by the test."""

    def _d(x, w, out, leaf_k, m_leaves, sched, leaf_dtype=None):
        v = table[sched]
        if isinstance(v, Exception):
            raise v
        out.copy_(v)
        return out

    return _d


def _cublas(available: bool):
    class _C:
        @staticmethod
        def available():
            return available

    return _C


def _operands(m=4, n=3, leaf_k=16, m_leaves=2):
    torch.manual_seed(0)
    x = torch.randn(m, leaf_k * m_leaves)
    w = torch.randn(n, leaf_k * m_leaves)
    return x, w, torch.zeros(m, n)


def test_a_schedule_that_computes_nothing_is_rejected_before_it_can_win_the_bench(gemm, monkeypatch):
    """The whole point: exact zeros lose, even though they would win every wall-clock bench."""
    _inject_cublas(monkeypatch, _cublas(True))
    x, w, out = _operands()
    truth = torch.randn_like(out)
    monkeypatch.setattr(
        gemm,
        "_dispatch",
        _fake_dispatch({"cublas": truth, "fused": torch.zeros_like(out), "split1": truth, "split2": truth}),
    )
    admitted = gemm._admit_schedules(x, w, out, 16, 2, ["cublas", "fused", "split1", "split2"], torch.float32)
    assert admitted == ["cublas", "split1", "split2"]  # order preserved, only the zero producer dropped
    assert torch.equal(out, torch.zeros(4, 3))  # `out` is scratch-free: the admission never writes it


def test_when_every_candidate_agrees_the_candidate_list_is_returned_unchanged(gemm, monkeypatch):
    """Bit-neutrality, stated as a test: on a shape where the schedules already agree -- which is every
    shape that works today -- the bench receives exactly the list it received before this check existed,
    in the same order, so it makes exactly the same pick and the op returns exactly the same bits."""
    _inject_cublas(monkeypatch, _cublas(True))
    x, w, out = _operands()
    truth = torch.randn_like(out)
    cands = ["cublas", "fused", "split1", "split2", "split4"]
    monkeypatch.setattr(gemm, "_dispatch", _fake_dispatch({c: truth for c in cands}))
    assert gemm._admit_schedules(x, w, out, 64, 4, list(cands), torch.float32) == cands


def test_one_bit_of_difference_is_a_rejection_when_cublas_is_the_reference(gemm, monkeypatch):
    _inject_cublas(monkeypatch, _cublas(True))
    x, w, out = _operands()
    truth = torch.randn_like(out)
    off = truth.clone()
    off.view(-1)[0] = torch.tensor(off.view(-1)[0].item()).view(torch.int32).add(1).view(torch.float32)
    monkeypatch.setattr(gemm, "_dispatch", _fake_dispatch({"cublas": truth, "fused": off}))
    assert gemm._admit_schedules(x, w, out, 64, 2, ["cublas", "fused"], torch.float32) == ["cublas"]


def test_a_schedule_that_raises_is_a_rejection_not_a_silent_skip(gemm, monkeypatch):
    _inject_cublas(monkeypatch, _cublas(True))
    x, w, out = _operands()
    truth = torch.randn_like(out)
    monkeypatch.setattr(gemm, "_dispatch", _fake_dispatch({"cublas": truth, "fused": RuntimeError("no such kernel")}))
    assert gemm._admit_schedules(x, w, out, 64, 2, ["cublas", "fused"], torch.float32) == ["cublas"]


def test_no_candidate_agreeing_raises_rather_than_picking_one_by_wall_clock(gemm, monkeypatch):
    _inject_cublas(monkeypatch, _cublas(False))
    x, w, out = _operands()
    monkeypatch.setattr(
        gemm, "_dispatch", _fake_dispatch({"fused": torch.zeros_like(out), "split1": torch.zeros_like(out)})
    )
    with pytest.raises(ValueError, match="no schedule agrees"):
        gemm._admit_schedules(x, w, out, 16, 2, ["fused", "split1"], torch.float32)


def test_without_cublas_the_eager_leaf_tree_is_the_reference_and_still_rejects_zeros(gemm, monkeypatch):
    """No cuBLASLt means no bitwise reference exists, so the fallback is numeric -- loose enough to
    forgive backend rounding, decisive against a kernel that computes nothing (relative error 1.0)."""
    _inject_cublas(monkeypatch, _cublas(False))
    x, w, out = _operands(leaf_k=16, m_leaves=2)
    eager = gemm._eager_leaf_reference(x, w, 16, 2, torch.float32)
    monkeypatch.setattr(
        gemm,
        "_dispatch",
        _fake_dispatch({"fused": eager + 1e-6, "split1": torch.zeros_like(out), "split2": eager}),
    )
    assert gemm._admit_schedules(x, w, out, 16, 2, ["fused", "split1", "split2"], torch.float32) == [
        "fused",
        "split2",
    ]


def test_the_eager_reference_is_the_leaf_tree_with_the_plan_s_rounding_point(gemm):
    x, w, _ = _operands(m=5, n=7, leaf_k=8, m_leaves=4)
    got = gemm._eager_leaf_reference(x, w, 8, 4, torch.float32)
    lv = [x[:, j * 8 : (j + 1) * 8].float() @ w[:, j * 8 : (j + 1) * 8].float().T for j in range(4)]
    assert torch.equal(got, (lv[0] + lv[1]) + (lv[2] + lv[3]))  # balanced binary tree, not a running sum
    # bf16 leaves: the leaf is the rounding point the plan pins; the tree above it stays fp32
    bf = gemm._eager_leaf_reference(x, w, 8, 4, torch.bfloat16)
    lb = [t.bfloat16().float() for t in lv]
    assert torch.equal(bf, (lb[0] + lb[1]) + (lb[2] + lb[3]))
    assert not torch.equal(bf, got)


def test_pick_schedule_admits_before_it_benches(gemm, monkeypatch):
    """Order matters: admission must gate the bench, not filter its winner afterwards."""
    _inject_cublas(monkeypatch, _cublas(True))
    x, w, out = _operands()
    calls = []
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    monkeypatch.setattr(gemm, "_sched_candidates", lambda m, lk: ["cublas", "fused"])
    monkeypatch.setattr(
        gemm,
        "_admit_schedules",
        lambda *a, **k: (calls.append("admit"), ["cublas"])[1],
    )
    monkeypatch.setattr(
        gemm, "_bench_schedules", lambda x, w, o, lk, m, c, ld: (calls.append(("bench", tuple(c))), c[0])[1]
    )
    assert gemm._pick_schedule(x, w, out, 16, 2) == "cublas"
    assert calls == ["admit", ("bench", ("cublas",))]

    # m == 1 degenerates to a single cuBLASLt GEMM: cuBLASLt IS the reference, so there is nothing to
    # admit and nothing to time.
    calls.clear()
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    assert gemm._pick_schedule(x, w, out, 16, 1) == "cublas"
    assert calls == []


def test_benchmark_preserves_bf16_leaf_plan_with_fp32_output(gemm, monkeypatch):
    """A BF16 leaf tree has FP32 internal nodes; benchmark the same arithmetic as execution."""
    import torch
    import triton.testing

    x, w, out = _operands()
    assert out.dtype == torch.float32
    dispatched = []
    monkeypatch.setattr(gemm, "_dispatch", lambda *args: dispatched.append(args[-1]))

    def bench(fn, **kwargs):
        fn()
        return 1.0

    monkeypatch.setattr(triton.testing, "do_bench", bench)
    assert gemm._bench_schedules(x, w, out, 16, 2, ["fused"], torch.bfloat16) == "fused"
    assert dispatched == [torch.bfloat16]


def test_schedule_reuse_isolated_by_device_and_leaf_plan(gemm, monkeypatch):
    """Same shape on another device or rounding plan must pass its own admission and timing."""
    import torch

    x, w, out = _operands()
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    monkeypatch.setattr(gemm, "_sched_candidates", lambda m, lk: ["fused"])
    admitted, timed = [], []

    def admit(x, w, out, lk, m, candidates, dtype):
        admitted.append((x.device, dtype))
        return candidates

    def bench(x, w, out, lk, m, candidates, dtype):
        timed.append((x.device, dtype))
        return candidates[0]

    monkeypatch.setattr(gemm, "_admit_schedules", admit)
    monkeypatch.setattr(gemm, "_bench_schedules", bench)
    for device in (torch.device("cuda", 0), torch.device("cuda", 1)):
        # Geometry-only operands avoid allocating CUDA memory in a CPU regression.
        operand = types.SimpleNamespace(shape=x.shape, dtype=x.dtype, device=device)
        for dtype in (torch.bfloat16, torch.float32):
            for _ in range(2):
                assert gemm._pick_schedule(operand, w, out, 16, 2, dtype) == "fused"
    expected = [(torch.device("cuda", i), dtype) for i in (0, 1) for dtype in (torch.bfloat16, torch.float32)]
    assert admitted == expected
    assert timed == expected


# --------------------------------------------------------------------------------------------------
# The autotune cache's read filter.
#
# A tuning cache is replayed WITHOUT re-running `early_config_prune`, so a config written by an older,
# buggier pruner is served forever. `_cfg_legal` is the predicate that refuses one; these cases pin that
# it is applied where the file ENTERS the process (so no reader can miss it), that it is the pruner's
# whole admission rather than only its divisibility half, and that a repaired file is written back.
# --------------------------------------------------------------------------------------------------


def _fresh_cache(tmp_path, monkeypatch, payload):
    ac = _mod("autotune_cache")
    f = tmp_path / "autotune.json"
    f.write_text(json.dumps(payload))
    monkeypatch.setattr(ac, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(ac, "_CACHE_FILE", f)
    monkeypatch.setattr(ac, "_LOADED", {})
    monkeypatch.setattr(ac, "_dropped_on_read", 0)
    monkeypatch.setattr(ac, "_REGISTRY", {})
    return ac, f


_POISONED = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
_LEGAL = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
_SUBMIN = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 8, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}


def test_min_block_k_does_not_drift_from_the_kernels(gemm):
    """`autotune_cache` cannot import `gemm` (gemm imports IT, and calls `register` from its own
    decorators while half-initialized), so the constant is mirrored. This is the pin that keeps the
    mirror honest."""
    ac = _mod("autotune_cache")
    assert ac._MIN_BLOCK_K == gemm.MIN_BLOCK_K


def test_cfg_legal_is_the_pruners_whole_admission_not_only_divisibility():
    ac = _mod("autotune_cache")
    assert not ac._cfg_legal((230, 256, 16, 8), _POISONED)  # 16 % 32 -> zero trips
    assert ac._cfg_legal((230, 256, 32, 8), _POISONED)  # 32 % 32 == 1 trip, unchanged
    # divides exactly, and is still a config no pruner here would emit: tl.dot will not take BLOCK_K < 16
    assert not ac._cfg_legal((230, 256, 8, 2), _SUBMIN)
    assert not ac._cfg_legal((230, 256, 8, 2), _LEGAL)  # the LEAF itself is below MIN_BLOCK_K
    assert ac._cfg_legal((230, 256, 512, 8), _LEGAL)


def test_the_filter_is_applied_where_the_file_enters_the_process(tmp_path, monkeypatch):
    """Not at each call site: a reader added later must not be able to forget to ask."""
    ac, _ = _fresh_cache(
        tmp_path,
        monkeypatch,
        {
            "_fused_tree_m8": {"[230, 256, 16, 8]": _POISONED, "[230, 256, 512, 8]": _LEGAL},
            "_split_tree_g2": {"[230, 256, 32, 8]": _POISONED},
        },
    )
    got = ac._read()
    assert got == {
        "_fused_tree_m8": {"[230, 256, 512, 8]": _LEGAL},
        "_split_tree_g2": {"[230, 256, 32, 8]": _POISONED},  # legal at LEAF_K=32; nothing moves there
    }
    assert ac._dropped_on_read == 1


def test_a_poisoned_file_is_repaired_on_disk_even_when_nothing_new_was_tuned(tmp_path, monkeypatch):
    """`save` used to re-filter what `_read` handed it, so the repair rode on that pass. With the filter
    moved to `_read`, `save` has to be told the file needed repairing -- otherwise a process that tunes
    nothing writes nothing and the poison outlives it."""
    ac, f = _fresh_cache(tmp_path, monkeypatch, {"_fused_tree_m8": {"[230, 256, 16, 8]": _POISONED}})
    ac.save()
    assert json.loads(f.read_text()) == {"_fused_tree_m8": {}}


def test_a_clean_file_is_left_alone(tmp_path, monkeypatch):
    ac, f = _fresh_cache(tmp_path, monkeypatch, {"_fused_tree_m8": {"[230, 256, 512, 8]": _LEGAL}})
    before = f.stat().st_mtime_ns
    ac.save()
    assert f.stat().st_mtime_ns == before  # `changed` stayed False; no rewrite, no atomic replace


def test_register_seeds_only_what_the_current_pruner_would_have_produced(tmp_path, monkeypatch):
    ac, _ = _fresh_cache(
        tmp_path,
        monkeypatch,
        {"k": {"[230, 256, 16, 8]": _POISONED, "[230, 256, 128, 8]": _LEGAL}},
    )
    monkeypatch.setattr(ac, "_BUCKET_FLOOR", 1)

    class _Autotuner(triton.runtime.Autotuner):
        def __init__(self):  # a bare shell; only `.cache` is exercised
            self.cache = {}

    kern = ac.register("k", _Autotuner())
    assert [k for k in kern.cache] == [(256, 256, 128, 8)]
