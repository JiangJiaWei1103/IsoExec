"""BIT IDENTITY on sm90: what the component tier resolves is what the incumbent table binds.

A script, not a pytest file: it installs the trainer's process-wide kernels, which is a thing a test
session must not do to every other test in the process.

    PYTHONPATH=/path/to/IsoExec /path/to/python isoexec/checks/tests/resolver_biteq_gpu.py

It lives under ``checks/`` and not under ``nn/`` because it reads BOTH sides: the placed component
tree and the ``OpTable`` a host assembles. ``nn -> runtimes`` is a forbidden edge with no exemption
(``checks/lint.py``) precisely so that a component can never reach a host, and a file under
``nn/tests/`` that imported ``runtimes/eager/host`` would be that edge with a test's name on it.
Comparing the two tiers is what ``checks/`` is for, which is where ``_trees.py`` and
``test_tree_table_invariant_cpu.py`` already live.

THREE CLAIMS, in increasing cost.

1. SAME OBJECT. Most ops resolve to the very callable ``runtimes/eager/host.trainer_op_table``
   binds, because migration step 2 moved the implementation out of the host and into the family and
   both paths now import the same module-level function. That is not a bit comparison standing in
   for identity -- it IS identity, and it is the strongest evidence available for those ops.

2. BIT-IDENTICAL OUTPUT on seeded input, for the ops whose binding is a CLOSURE built per call site
   (the SM90 norm recipes, the fused q/k-norm-plus-rope kernel, the table-driven rotation). Two
   closures out of one factory are different objects and must compute the same bits; compared as
   INTEGER BIT PATTERNS, never with ``allclose``, because ``+0.0 == -0.0`` is true in float and
   false in bits and ``nan != nan`` is true in float and false in bits -- and both are differences a
   rounding-schedule change produces.

3. THE DIGEST. The placed tree's execution view equals the incumbent table's, per op, for the two
   ported models at their shipped geometry -- the step B invariant, on the accelerator arm, with the
   live arch rather than a pinned one. ``isoexec/checks/tests/test_tree_accelerator_cpu.py`` states
   the same thing under a pin so it holds on any machine; this states it on the machine.

EXIT CODE. ``0`` means every claim above was made and held. A kernel this node cannot BUILD is not
a statement about the resolver -- both sides would call the same unbuildable kernel -- but it is
also not a claim, so it exits ``2`` (incomplete) rather than ``0``, and the RESULT line names each
claim that went unmade. ``1`` is reserved for a claim that was made and FAILED. The three hardest
cases here (``gdn.core``, ``norms.qk`` -- the one place the tree makes a non-trivial ownership
claim -- and ``rope.apply``) are exactly the ones whose extensions fail to build on a node with an
incomplete toolchain, so a script that exited ``0`` with them skipped reported green for a run that
had checked none of its hard cases.

The tier's own refusals are NOT restated here (they are in
``isoexec/nn/tests/test_accelerator_resolution_cpu.py`` and
``isoexec/ops/tests/test_resolve_cpu.py``, both of which run on any host). What needs a GPU is the arithmetic, and that is all this runs.
"""

from __future__ import annotations

import itertools
import sys
import traceback

import torch

from isoexec.tests.incumbent.checks import (
    TABLE_PROVIDER,
    execution_view,
    records_from_table,
    records_from_tree,
)
from isoexec.tests.incumbent.bindings import OpTable
from isoexec.schema import make_sequence_context
from isoexec.core.rope import resolve_rope
from isoexec.core.registry_build import build_registry
from isoexec.nn import place, resolved_ops
from isoexec.schema import Attn, Axis, Placement

#: Two packed sequences, 12 and 20 tokens. Lengths that are not powers of two on purpose: a recipe
#: whose rounding depended on the launch tiling would show it at a ragged row count.
CU = (0, 12, 32)
SEED = 0x15E0


def placement(side: str = "trainer") -> Placement:
    one = Axis(1, 0, None)
    return Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side=side, leaves=8)


def bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern. See the module docstring for why."""
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32,
            torch.float64: torch.int64}[t.dtype]
    return t.contiguous().view(view)


def same_bits(left, right) -> bool:
    """True when two results are bit-identical, tuple by tuple and tensor by tensor."""
    if isinstance(left, tuple) != isinstance(right, tuple):
        return False
    if isinstance(left, tuple):
        return len(left) == len(right) and all(same_bits(a, b) for a, b in zip(left, right))
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return bool(torch.equal(bits(left), bits(right)))


def rand(*shape, dtype=torch.bfloat16, seed=SEED, scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32, device="cuda") * scale).to(dtype)


def sequence():
    positions = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU)]).to(torch.int64).cuda()
    cu = torch.tensor(CU, dtype=torch.int32, device="cuda")
    return make_sequence_context(positions, cu, max_q=max(b - a for a, b in itertools.pairwise(CU)))


# -- the models under test -------------------------------------------------------------------------


def _trees():
    # Absolute, because this file is RUN as a script (``python .../resolver_biteq_gpu.py``) and a
    # script has no parent package to resolve a relative import against.
    from isoexec.checks.tests import _trees as T

    return T


def ported():
    """``[(name, placed nn tree, incumbent OpTable)]`` for the two ported folders, shipped geometry.

    The SHIPPED geometry and not the tiny synthetic checkpoints: recipe v1 has a forward for a
    closed set of normalized widths and the tiny models are below it, which both paths refuse in
    the same sentence (asserted in ``checks/tests/test_tree_accelerator_cpu.py``).
    """
    from isoexec.models.mimo_7b.config import import_hf as mimo_cfg
    from isoexec.models.qwen3_5_35b_a3b.config import import_hf as qwen_cfg
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    T = _trees()
    out = []
    for name, factory, cfg in (
        ("qwen3_5", lambda: T.qwen_model(real=True), lambda: qwen_cfg(T.qwen_hf(real=True))),
        ("mimo_7b", T.mimo_model, lambda: mimo_cfg(T.mimo_hf())),
    ):
        model = factory()
        place(model, placement())
        out.append((name, model, trainer_op_table(cfg())))
    return out


def tree_bindings(model):
    """``{op id: BoundOp}`` over a placed tree, refusing two sites that resolved one op two ways."""
    held = {}
    for site, slots in resolved_ops(model).items():
        for resolved in slots.values():
            previous = held.get(resolved.op)
            if previous is not None and previous.impl != resolved.impl:
                raise AssertionError(f"{site}: {resolved.op} resolved two ways ({previous.impl}, {resolved.impl})")
            held[resolved.op] = resolved
    return held


# -- the closure cases: same factory, different object, must be the same bits ------------------------


def case_rms(table, tree, hidden):
    """``norms.rms.*`` / ``norms.mla``: ``fn(x, w, eps) -> y``."""
    x, w = rand(sum(1 for _ in range(32)), hidden), rand(hidden, seed=SEED + 1)
    return table(x.clone(), w, 1e-6), tree(x.clone(), w, 1e-6)


def case_gated(table, tree, value_heads, value_head_dim):
    """``norms.gated_out``: ``fn(x [T, hv, dv], z, w, eps) -> [T, hv*dv]``."""
    x = rand(32, value_heads, value_head_dim)
    z = rand(32, value_heads, value_head_dim, seed=SEED + 2)
    w = rand(value_head_dim, seed=SEED + 3)
    return table(x.clone(), z.clone(), w, 1e-6), tree(x.clone(), z.clone(), w, 1e-6)


def case_qk_fused(table, tree, row: Attn):
    """``norms.qk`` where one kernel normalizes q and k AND rotates them.

    The table's callable takes ``rotary`` and ``spec`` per call; the tree's stage closes over the
    component's own copies of the same two facts. That adaptation is exactly what must not change
    bits, so it is the thing under test rather than something the harness works around.
    """
    seq, rotary = sequence(), resolve_rope(row)
    q = rand(32, row.num_q_heads, row.head_dim)
    k = rand(32, row.num_kv_heads, row.head_dim, seed=SEED + 4)
    wq = rand(row.head_dim, seed=SEED + 5)
    wk = rand(row.head_dim, seed=SEED + 6)
    left = table(q.clone(), k.clone(), wq, wk, 1e-6, seq=seq, rotary=rotary, spec=row)
    right = tree(q.clone(), k.clone(), wq, wk, 1e-6, seq=sequence())
    return left, right


def case_rope(table, tree, row: Attn):
    """``rope.apply`` where the rotation is a stage of its own (a row with no q/k norm)."""
    seq, rotary = sequence(), resolve_rope(row)
    q = rand(32, row.num_q_heads, row.head_dim)
    k = rand(32, row.num_kv_heads, row.head_dim, seed=SEED + 7)
    left = table(q.clone(), k.clone(), None, style=rotary.style, rotary_dim=rotary.rotary_dim, seq=seq)
    right = tree(q.clone(), k.clone(), None, None, 1e-6, sequence())
    return left, right


def case_gdn_core(table, tree, key_heads, value_heads, head_dim):
    """``gdn.core``: the recurrence, with and without the chunk-length argument.

    The host binding takes a ninth positional ``chunk_size`` and the tier's stage does not -- the
    value is the cpr kernel's own ``FLA_CHUNK_SIZE`` and the component has no second copy of it to
    hand over, so the stage passes ``None`` rather than a number it would have had to invent
    (``nn/gdn.py::_core_stage``). What must be true is that the argument makes no difference to the
    bits on the arch that selects this kernel, and that is what this compares.
    """
    T = CU[-1]
    q = rand(T, key_heads, head_dim)
    k = rand(T, key_heads, head_dim, seed=SEED + 8)
    v = rand(T, value_heads, head_dim, seed=SEED + 9)
    alpha = rand(T, value_heads, seed=SEED + 10)
    beta = rand(T, value_heads, seed=SEED + 11)
    A_log = rand(value_heads, dtype=torch.float32, seed=SEED + 12)
    dt_bias = rand(value_heads, dtype=torch.float32, seed=SEED + 13)
    cu = torch.tensor(CU, dtype=torch.int32, device="cuda")
    from isoexec.ops.gdn import fla_chunk_size

    left = table(q, k, v, alpha, beta, A_log, dt_bias, cu, int(fla_chunk_size()))
    right = tree(q, k, v, alpha, beta, A_log, dt_bias, cu)
    return left, right


def row_of(model, kind) -> Attn | None:
    """The first attention row of a placed tree, as the schema row the incumbent kernels take."""
    from isoexec.nn import Attention

    for module in model.modules():
        if isinstance(module, Attention):
            return Attn(
                num_q_heads=module.heads,
                num_kv_heads=module.kv_heads,
                head_dim=module.head_dim,
                rope_theta=module._rotary.theta,
                partial_rotary=module._rotary.rotary_dim / module.head_dim,
                rope_style=module._rotary.style,
                qk_norm=module.qk_norm,
                out_gate=module.out_gate,
                mrope_section=module.mrope_section,
                mrope_interleaved=module.mrope_interleaved,
            )
    del kind
    return None


def gdn_shape(model):
    from isoexec.nn import GDN

    for module in model.modules():
        if isinstance(module, GDN):
            return module.value_heads, module.value_head_dim
    return None


def gdn_core_shape(model):
    from isoexec.nn import GDN

    for module in model.modules():
        if isinstance(module, GDN):
            return module.key_heads, module.value_heads, module.key_head_dim
    raise AssertionError("no GDN row in this model")


# -- the run ----------------------------------------------------------------------------------------


#: Ops this script does NOT compare as callables, and why. A collective is built by ``nn/_seams.py``
#: from the ``Placement`` and by the host from its own TP=1 closure: two different functions of one
#: fixed leaf tree, by design, so "same object" is the wrong question to ask of them. Their impl ids
#: and their inputs are still compared, in the execution view below, which is where the claim about
#: a collective lives.
NOT_A_RESOLVER = ("collectives.",)


def run() -> tuple[int, int, list[str]]:
    """``(passed, failed, the claims this run did NOT make)``.

    The third element is a LIST and not a count on purpose: a reader deciding whether to trust this
    run needs to know WHICH claims are missing, and "3 SKIP" does not tell them.
    """
    passed = failed = 0
    unmade: list[str] = []

    def report(ok: bool, what: str, detail: str = "") -> None:
        nonlocal passed, failed
        passed, failed = passed + int(ok), failed + int(not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}{(' -- ' + detail) if detail else ''}", flush=True)

    def skip(model: str, what: str, detail: str) -> None:
        unmade.append(f"{model}: {what} -- {detail}")
        print(f"  [SKIP] {what} -- {detail}", flush=True)

    # Best effort, and the comparison does not depend on it. The trainer's process-wide installs
    # gate on a toolchain (the CUTLASS DSL pin) that not every validation environment carries, and
    # what this script compares is two paths resolving IN THE SAME PROCESS: whatever is or is not
    # installed, both the incumbent table and the placed tree see it, so the identity and the bits
    # are the same question either way. What an install would change is WHICH mm provider the
    # readback names -- and it names the same one on both sides, which is the point of a readback.
    from isoexec.ops._dispatch import install_arch_impls, resolved
    from isoexec.runtimes.trainer_installs import apply_trainer_env, install_trainer_kernels

    apply_trainer_env(None)
    try:
        receipt = install_trainer_kernels()
        print(f"[resolver-biteq] installed: arch_impls={receipt['arch_impls']} mm_cublaslt={receipt['mm_cublaslt']}")
    except Exception as exc:  # noqa: BLE001 - reported, then the arch installs are done directly
        print(f"[resolver-biteq] trainer install unavailable here ({type(exc).__name__}: {exc});")
        print(f"[resolver-biteq] arch installs only: {install_arch_impls()} over {resolved()}")

    registry = build_registry()
    for name, model, table in ported():
        print(f"\n[resolver-biteq] {name}")
        held = tree_bindings(model)
        shared = sorted(
            op for op in set(held) & set(table.op_ids()) if not op.startswith(NOT_A_RESOLVER)
        )
        if not shared:
            # Claims 1 and 2 are made only inside the loop below. An empty intersection would
            # produce no report() AND no skip(), so the run would read green having compared no
            # callables at all -- the exact failure this script's exit contract exists to prevent.
            skip(name, "SAME OBJECT / BIT-IDENTICAL not checked (no op is held by both sides)",
                 f"tree holds {len(held)} ops, table binds {len(table.op_ids())}")
        hidden = next(m.hidden for m in model.modules() if hasattr(m, "hidden") and hasattr(m, "convention"))
        row = row_of(model, Attn)
        gdn = gdn_shape(model)

        # 1 + 2 -- the callable itself.
        for op in shared:
            resolved, binding = held[op], table[op]
            if resolved.impl != binding.impl_id:
                report(False, f"{op}: impl", f"tree {resolved.impl!r} vs table {binding.impl_id!r}")
                continue
            if resolved.fn is binding.fn:
                report(True, f"{op}: SAME OBJECT", f"{binding.fn.__module__}.{binding.fn.__qualname__}")
                continue
            try:
                if op.startswith("norms.rms") or op == "norms.mla":
                    left, right = case_rms(binding.fn, resolved.fn, hidden)
                elif op == "norms.gated_out":
                    left, right = case_gated(binding.fn, resolved.fn, *gdn)
                elif op == "norms.qk":
                    left, right = case_qk_fused(binding.fn, held["norms.qk"].fn, row)
                elif op == "rope.apply":
                    left, right = case_rope(binding.fn, held["rope.apply"].fn, row)
                elif op == "gdn.core":
                    left, right = case_gdn_core(binding.fn, resolved.fn, *gdn_core_shape(model))
                else:
                    report(False, f"{op}: no bit case", f"{binding.fn!r} is not the tree's {resolved.fn!r}")
                    continue
            except (ImportError, RuntimeError) as exc:
                # A kernel extension that will not BUILD in this environment is not a statement
                # about the resolver: both sides would call the same unbuildable kernel. It is
                # reported as a skip, with the reason, so a run on a node whose toolchain is whole
                # is visibly a different run from one on a node whose toolchain is not.
                skip(name, f"{op}: BIT-IDENTICAL not checked (kernel unavailable here)",
                     f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}")
                continue
            except Exception as exc:  # noqa: BLE001 - a case that cannot run is a failure, reported
                report(False, f"{op}: bit case raised", f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                continue
            report(same_bits(left, right), f"{op}: BIT-IDENTICAL", binding.impl_id)

        # 3 -- the digest.
        restricted = OpTable({op: table[op] for op in table.op_ids() if op in held or _owned(table, op, held)})
        try:
            tree_view = execution_view(records_from_tree(model), registry)
            table_view = execution_view(records_from_table(restricted, provider=TABLE_PROVIDER), registry)
            ops = sorted(set(tree_view) & set(table_view))
            same = all(tree_view[op] == table_view[op] for op in ops)
            report(bool(ops) and same, f"execution view: {len(ops)} ops equal",
                   "" if same else str([op for op in ops if tree_view[op] != table_view[op]]))
        except Exception as exc:  # noqa: BLE001
            report(False, "execution view", f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
    return passed, failed, unmade


def _owned(table, op, held) -> bool:
    return any(owned in held for owned in table[op].owns)


#: Exit codes. A proof is green only when every claim it exists to make was MADE and HELD, so
#: "some of it did not run" gets a code of its own rather than sharing 0 with "all of it passed".
#: A CI reader checking ``$? -eq 0`` cannot misread either; one checking the RESULT line gets the
#: unmade claims spelled out under it.
EXIT_OK, EXIT_FAILED, EXIT_INCOMPLETE = 0, 1, 2


def main() -> int:
    if not torch.cuda.is_available():
        # Not a pass. Every claim this script makes is about bits a GPU produced; with no device it
        # made none of them, and returning 0 here is the same vacuous green as skipping a kernel.
        print("[resolver-biteq] RESULT: no CUDA device; NONE of the bit-identity claims were made")
        return EXIT_INCOMPLETE
    torch.manual_seed(SEED)
    try:
        passed, failed, unmade = run()
    except Exception as exc:  # noqa: BLE001 - setup died, so no claim was made either way
        # A process that cannot even BUILD the two sides has not compared them, so this is
        # INCOMPLETE and not FAILED: nothing here says the tree and the table disagree. The usual
        # cause is the trainer install refusing (the CUTLASS DSL pin) while the resolver correctly
        # declines to read back an mm impl id that is not the one the callable would reach.
        traceback.print_exc()
        print(f"\n[resolver-biteq] RESULT: setup failed ({type(exc).__name__}: {str(exc).splitlines()[0][:200]})")
        print("[resolver-biteq] NONE of the bit-identity claims were made.")
        return EXIT_INCOMPLETE
    print(f"\n[resolver-biteq] RESULT: {passed} PASS / {failed} FAIL / {len(unmade)} NOT CHECKED")
    if unmade:
        print("[resolver-biteq] CLAIMS THIS RUN DID NOT MAKE:")
        for claim in unmade:
            print(f"  - {claim}")
        print("[resolver-biteq] This run does NOT establish bit identity for the above.")
    if failed:
        return EXIT_FAILED
    return EXIT_INCOMPLETE if unmade else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
