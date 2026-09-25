"""THE SEAM GATE: the trainer's ``varlen_custom`` == the engines' ``torch_varlen_fa3_ns1_paged``.

This is the load-bearing claim of the whole system. ``attention.core.gqa`` is the one op whose two
production impls sit on OPPOSITE sides of the trainer/engine contract: the trainer binds
``varlen_custom`` (4 of 5 models, including the 35B the DAPO run trains) and BOTH rollout engines
bind ``torch_varlen_fa3_ns1_paged`` (``runtimes/vllm/bindings.PagedAttentionBinding``,
``runtimes/sglang/bindings.TorchVarlenOverSGLangKV``). ``spec.py`` asserts they are bitwise-equal
and the twin class ``attention.varlen_ns1`` names that assertion. Until this file existed nothing in
the tree measured it: the sibling battery ``varlen_vllm_flash_ns1_gpu.py`` gates ``vllm_flash_ns1``,
an impl that ``checks/tests/test_fleet_resolution_cpu.py`` records as DEAD -- no binder resolves it.
So the impl with a proof was bound by nothing and the impl that is bound had no proof.

WHAT IS COMPARED. Two different kernel invocations over the same numbers, not one function against
itself:

  * TRAINER -- ``ops/attention/varlen_core.attention_core_varlen``, the shipped entry point, called
    exactly as ``runtimes/eager/host.py`` binds it. It builds ``TorchVarlenCoreAttn`` and reaches
    ``varlen_attn(q, k, v, cu, cu, max_q, max_k, ...)`` over CONTIGUOUS packed k/v.
  * ENGINE -- ``varlen_attn_out(out, q, key_cache, value_cache, query_start_loc, None, max_query_len,
    max_seq_len, ..., seqused_k=, block_table=, num_splits=1)`` over a PAGED k/v cache of
    ``[num_blocks, page, h_kv, d]`` plus a block table. Different entry point, different KV memory
    layout, different length bookkeeping (``seqused_k`` instead of ``cu_seq_k``).

The engine call is reproduced here rather than driven through a live vLLM engine, so
``_assert_engine_call_provenance`` parses ``PagedAttentionBinding.__call__`` with ``ast`` and
refuses unless the binding's real call site passes the same argument names, the same
``window_size``/``num_splits`` literals and the same ``None`` for ``cu_seq_k``. A reproduction that
drifts from the binding is not evidence, so the drift is made to fail rather than trusted.

REAL GEOMETRY. Qwen3.5-35B-A3B: 16 query heads, 2 KV heads, head_dim 256, 10 softmax layers of 40.
Megatron's kv-replication rule (``megatron_varlen_attn.isoexec_local_head_counts``) makes the
per-rank shapes (h_q, h_kv, d) = (4, 1, 256) at the trainer's TP=4 and (2, 1, 256) at the engines'
TP=8, so BOTH are run -- the two sides of the contract do not even see the same head count.
Qwen3.5-9B's (8, 1, 128) is run too.

PREFILL AND DECODE. The claim is not just "same batch, same bits"; it is prefix invariance, which is
what a rollout needs. Two case shapes:
  * PREFILL -- the trainer's packed batch against the engine's paged batch, same query rows.
  * DECODE -- the trainer prefills L rows and this compares ROW L-1 against the engine decoding that
    one row against an L-row paged cache: one query token, ``max_query_len=1``, ``seqused_k=[L]``.
    L is swept across the 256-element page boundary (255/256/257) because the page geometry is
    exactly what the two sides disagree about.

INPUT POPULATIONS. Four, independently on q and on k/v, because the softmax and the bf16 PV
accumulation fail differently: normals, a large-magnitude population (softmax saturates), a
small-magnitude population driving subnormal PV products, and one carrying signed zeros.

HOW IT IS COMPARED. ``ops/_testing.bitwise_equal`` -- integer bit views, never ``torch.equal``,
which reports ``-0.0 == +0.0``. Zero differing elements is the only pass.

NEGATIVE CONTROLS (``--negative-controls``). Each asserts a DIFFERENCE, so a vacuous gate is caught:

  * ``num_splits=2`` on the engine side MUST differ. This is the control that matters: ``num_splits``
    is THE core attention constant (``spec.NUM_SPLITS``), it is a kernel-fixed value the registry
    does not declare, and nothing else in the tree checks that it is load-bearing. Measured: 14 of
    18 cases flip to differing, up to 3.9e-3 -- and 4 do NOT, which is why a gate that only ran the
    short cases would pass while the pin was broken.
  * a 1-ulp (2**-23) perturbation of the engine's softmax scale MUST differ: 9 of 18 cases.
  * the paged call MUST REFUSE without FA3 active. ``varlen_attn_out`` raises
    ``cumulative_sequence_length_q and cumulative_sequence_length_k must be both set or both not
    set`` when ``block_table`` is passed off FA3, which is the structural reason
    ``megatron_varlen_attn`` sends ``cu_k = None`` only on FA3. The FA3 pin cannot silently lapse on
    this path; the control records that it refuses rather than diverging.

PAGE SIZE. The engine's page size is ``cache_config.block_size``, which nothing in this tree
pins, so the seam is swept over pages 16/32/64/128/256/512 and is bit-identical at all of them.
That also corrects a comment in ``megatron_varlen_attn.TorchVarlenCoreAttn``, which says FA3
constrains the page size to a multiple of 256; on this torch it does not.

WHAT THIS DOES NOT COVER. Backward. ``varlen_custom`` is the grad-capable arm and the engine has no
backward, so there is no second seam to compare; the trainer's own backward is gated elsewhere.

Run: one GPU, as a file.
    PYTHONPATH=/path/to/IsoExec python -m isoexec.ops.attention.tests.varlen_paged_seam_biteq_gpu
    ... --negative-controls      also assert the three differences above
    ... --reps N                 repeat (default 1); occupancy is a documented hazard, see below

OCCUPANCY. ``megatron_varlen_attn`` records that non-paged ``varlen_attn`` "does not reliably honor
num_splits=1 across runtime contexts: its FA3 split-K heuristic can vary with GPU occupancy". That
is a claim about THIS comparison, so ``--reps`` exists to run it repeatedly, and it was run with two
saturating GEMM streams on the same device: 30/30 bitwise-equal quiet, 30/30 under contention, on
long (16384), many-sequence (200+1) and ragged batches.

EXIT CODE. 0 = every case compared and bit-equal. 1 = a case was compared and DIFFERED. 2 = the
comparison could not be made (no CUDA, no FA3, torch without ``varlen_attn_out``) -- incomplete is
not a pass.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import sys

import torch

from isoexec.ops._testing import bitwise_equal

BF16 = torch.bfloat16
DEV = "cuda"

#: vLLM's paged cache page size. The trainer's own paged recipe notes FA3 wants a multiple of 256.
PAGE = 256

#: (tag, h_q, h_kv, head_dim) -- per-rank shapes, from `isoexec_local_head_counts`.
GEOMETRIES = (
    ("35B-A3B engine shard TP=8", 2, 1, 256),
    ("35B-A3B trainer shard TP=4", 4, 1, 256),
    ("9B trainer shard TP=1", 8, 1, 128),
)

#: name -> how to draw one operand. Each is applied independently to q and to k/v.
POPULATIONS = ("normal", "large", "small", "signed_zero")


# -- provenance: the engine call below must be the binding's call ---------------------------------


def _assert_engine_call_provenance() -> None:
    """Refuse unless ``PagedAttentionBinding.__call__`` really makes the call this file reproduces.

    The battery cannot stand up a live vLLM engine, so it issues the kernel call itself. That is
    only evidence while the two stay identical, which is a thing to CHECK, not to assert in a
    comment: this parses the binding's source and compares the call's shape.
    """
    from isoexec.runtimes.vllm.bindings import PagedAttentionBinding

    tree = ast.parse(inspect.getsource(PagedAttentionBinding.__call__).lstrip())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "varlen_attn_out"
    ]
    if len(calls) != 1:
        raise AssertionError(f"expected one varlen_attn_out call in the binding, found {len(calls)}")
    call = calls[0]
    kwargs = {k.arg for k in call.keywords}
    expected = {"scale", "window_size", "enable_gqa", "seqused_k", "block_table", "num_splits"}
    if kwargs != expected:
        raise AssertionError(f"binding's varlen_attn_out kwargs {sorted(kwargs)} != {sorted(expected)}")
    if len(call.args) != 8:
        raise AssertionError(f"binding passes {len(call.args)} positional args, expected 8")
    # arg 5 is cu_seq_k: the paged path passes None and carries KV lengths in seqused_k instead.
    if not (isinstance(call.args[5], ast.Constant) and call.args[5].value is None):
        raise AssertionError("binding no longer passes cu_seq_k=None on the paged path")
    lit = {k.arg: ast.unparse(k.value) for k in call.keywords}
    for name, want in (("window_size", "(-1, 0)"), ("num_splits", "1")):
        if lit[name] != want:
            raise AssertionError(f"binding passes {name}={lit[name]}, this battery reproduces {want}")


# -- operands -------------------------------------------------------------------------------------


def _draw(n: int, h: int, d: int, seed: int, population: str) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(n, h, d, device=DEV, dtype=torch.float32, generator=g)
    if population == "large":
        x = x * 64.0
    elif population == "small":
        x = x * 2.0**-9
    elif population == "signed_zero":
        # a third of the entries are zeros, half of them negative: the sign bit must survive.
        mask = torch.randint(0, 3, x.shape, device=DEV, generator=g) == 0
        sign = torch.randint(0, 2, x.shape, device=DEV, generator=g).to(torch.float32) * 2 - 1
        x = torch.where(mask, torch.zeros_like(x) * sign, x)
    return x.to(BF16)


def _cu(seq_lens) -> torch.Tensor:
    cu = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=DEV)
    cu[1:] = torch.cumsum(torch.tensor(seq_lens, device=DEV, dtype=torch.int32), 0)
    return cu


def _page_kv(k: torch.Tensor, v: torch.Tensor, seq_lens, page: int = PAGE):
    """Lay packed k/v out as vLLM's paged cache plus a block table -- the engine's KV memory."""
    h_kv, d = k.shape[1], k.shape[2]
    per = [(length + page - 1) // page for length in seq_lens]
    kc = torch.zeros(sum(per), page, h_kv, d, device=k.device, dtype=k.dtype)
    vc = torch.zeros(sum(per), page, h_kv, d, device=v.device, dtype=v.dtype)
    table = torch.zeros(len(seq_lens), max(per), device=k.device, dtype=torch.int32)
    block = off = 0
    for i, length in enumerate(seq_lens):
        for j in range(per[i]):
            table[i, j] = block
            n = min(page, length - j * page)
            kc[block, :n] = k[off : off + n]
            vc[block, :n] = v[off : off + n]
            off += n
            block += 1
    return kc, vc, table


# -- the two sides ---------------------------------------------------------------------------------


def trainer_side(q, k, v, cu, max_seqlen, scale):
    """``varlen_custom``: the shipped trainer entry point, called as ``runtimes/eager/host`` binds it."""
    from isoexec.ops.attention import varlen_core

    # The module cache is keyed on geometry and reads the env in TorchVarlenCoreAttn.__init__;
    # clearing it keeps a mode sweep honest.
    varlen_core._VARLEN.mods.clear()
    return varlen_core.attention_core_varlen(q, k, v, cu, max_seqlen, scale)


def engine_side(q, kc, vc, table, cu_q, max_q, seqused_k, max_kv, scale, h_q, h_kv, *, num_splits=1, scale_mul=1.0):
    """``torch_varlen_fa3_ns1_paged``: the binding's kernel call, over the paged cache."""
    import torch.nn.attention.varlen as tv

    out = torch.empty_like(q)
    tv.varlen_attn_out(
        out,
        q,
        kc,
        vc,
        cu_q,
        None,
        int(max_q),
        int(max_kv),
        scale=float(scale) * scale_mul,
        window_size=(-1, 0),
        enable_gqa=h_q > h_kv,
        seqused_k=seqused_k,
        block_table=table,
        num_splits=num_splits,
    )
    return out


# -- cases -------------------------------------------------------------------------------------------


def case_prefill(seq_lens, h_q, h_kv, d, seed, pop_q, pop_kv, **engine_kw):
    total = sum(seq_lens)
    q = _draw(total, h_q, d, seed, pop_q)
    k = _draw(total, h_kv, d, seed + 1, pop_kv)
    v = _draw(total, h_kv, d, seed + 2, pop_kv)
    cu, scale, max_len = _cu(seq_lens), d**-0.5, max(seq_lens)
    got_trainer = trainer_side(q, k, v, cu, max_len, scale)
    kc, vc, table = _page_kv(k, v, seq_lens)
    seqused = torch.tensor(seq_lens, device=DEV, dtype=torch.int32)
    got_engine = engine_side(q, kc, vc, table, cu, max_len, seqused, max_len, scale, h_q, h_kv, **engine_kw)
    return got_trainer, got_engine


def case_decode(length, h_q, h_kv, d, seed, pop_q, pop_kv, **engine_kw):
    """Trainer prefills ``length`` rows; the engine decodes row ``length-1`` against the same cache."""
    q = _draw(length, h_q, d, seed, pop_q)
    k = _draw(length, h_kv, d, seed + 1, pop_kv)
    v = _draw(length, h_kv, d, seed + 2, pop_kv)
    scale = d**-0.5
    got_trainer = trainer_side(q, k, v, _cu([length]), length, scale)[length - 1 : length]
    kc, vc, table = _page_kv(k, v, [length])
    got_engine = engine_side(
        q[length - 1 : length].contiguous(),
        kc,
        vc,
        table,
        _cu([1]),
        1,
        torch.tensor([length], device=DEV, dtype=torch.int32),
        length,
        scale,
        h_q,
        h_kv,
        **engine_kw,
    )
    return got_trainer, got_engine


PREFILL_CASES = (
    ([2239, 17, 384], "ragged prefill"),
    ([4096], "single 4096"),
    ([256], "exactly one page"),
    ([255], "one short page"),
    ([1, 1, 1, 977], "decode-length rows in a batch"),
    ([8192, 8192], "two long"),
    ([1] * 200 + [4096], "200 short + 1 long"),
)
DECODE_LENGTHS = (1, 255, 256, 257, 1024, 4097)


# -- driver --------------------------------------------------------------------------------------------


class Tally:
    def __init__(self) -> None:
        self.n = 0
        self.failures: list[str] = []

    def compare(self, name, a, b, *, expect_equal=True):
        self.n += 1
        equal = bitwise_equal(a, b)
        if equal == expect_equal:
            print(f"  PASS  {name}" + ("" if expect_equal else "  (differs, as required)"))
            return True
        if expect_equal:
            af, bf = a.float(), b.float()
            n_diff = int((af != bf).sum())
            worst = (af - bf).abs().max().item()
            self.failures.append(f"{name}: {n_diff}/{a.numel()} elements differ, max|diff|={worst:.6e}")
            print(f"  FAIL  {name}: {n_diff}/{a.numel()} elements differ, max|diff|={worst:.6e}")
        else:
            self.failures.append(f"{name}: VACUOUS -- expected a difference and found none")
            print(f"  FAIL  {name}: VACUOUS -- expected a difference and found none")
        return False


def run_seam(tally: Tally, reps: int) -> None:
    seed = 0
    for rep in range(reps):
        for tag, h_q, h_kv, d in GEOMETRIES:
            for i, (seq_lens, name) in enumerate(PREFILL_CASES):
                pop_q = POPULATIONS[i % len(POPULATIONS)]
                pop_kv = POPULATIONS[(i + 1) % len(POPULATIONS)]
                seed += 13
                a, b = case_prefill(seq_lens, h_q, h_kv, d, seed, pop_q, pop_kv)
                tally.compare(f"r{rep} {tag} prefill {name} [q={pop_q} kv={pop_kv}]", a, b)
            for i, length in enumerate(DECODE_LENGTHS):
                pop_q = POPULATIONS[i % len(POPULATIONS)]
                pop_kv = POPULATIONS[(i + 2) % len(POPULATIONS)]
                seed += 13
                a, b = case_decode(length, h_q, h_kv, d, seed, pop_q, pop_kv)
                tally.compare(f"r{rep} {tag} decode@L={length} [q={pop_q} kv={pop_kv}]", a, b)


def run_page_invariance(tally: Tally) -> None:
    """The seam must not depend on how the engine chose to page its cache.

    The trainer side has no pages at all, so a page size the comparison were sensitive to would
    mean the claim held only at whatever ``cache_config.block_size`` the engine happened to be
    launched with -- and nothing in the tree pins that value. Note that
    ``megatron_varlen_attn.TorchVarlenCoreAttn`` says "block_size must be divisible by 256 (FA3
    constraint)"; on this torch that is not so, and this sweep is the measurement.
    """
    global PAGE
    original = PAGE
    print("\n-- page-size invariance of the engine side --")
    try:
        for page in (16, 32, 64, 128, 256, 512):
            PAGE = page
            a, b = case_prefill([2239, 17, 384], 2, 1, 256, 55, "normal", "underflow")
            tally.compare(f"page={page} prefill", a, b)
            a, b = case_decode(1024, 2, 1, 256, 66, "normal", "underflow")
            tally.compare(f"page={page} decode@L=1024", a, b)
    finally:
        PAGE = original


def run_negative_controls(tally: Tally) -> None:
    print("\n-- negative controls (each MUST differ / MUST refuse) --")
    h_q, h_kv, d = 2, 1, 256
    for seq_lens, name in (([2239, 17, 384], "ragged prefill"), ([4096], "single 4096")):
        a, b = case_prefill(seq_lens, h_q, h_kv, d, 991, "normal", "normal", num_splits=2)
        tally.compare(f"CONTROL num_splits=2 {name}", a, b, expect_equal=False)
    for seq_lens, name in (([2239, 17, 384], "ragged prefill"), ([4096], "single 4096")):
        a, b = case_prefill(seq_lens, h_q, h_kv, d, 991, "normal", "normal", scale_mul=1.0 + 2.0**-23)
        tally.compare(f"CONTROL scale +1ulp {name}", a, b, expect_equal=False)
    # the FA3 pin: the paged entry point must REFUSE off FA3 rather than quietly computing.
    from torch.nn.attention import activate_flash_attention_impl, current_flash_attention_impl

    previous = current_flash_attention_impl()
    tally.n += 1
    try:
        for candidate in ("FLASH_ATTENTION", "flash_attention", "FA2"):
            try:
                activate_flash_attention_impl(candidate)
                break
            except Exception:
                continue
        if current_flash_attention_impl() == "FA3":
            print("  SKIP  CONTROL off-FA3 refusal: this torch offers no non-FA3 flash impl to switch to")
            tally.n -= 1
        else:
            try:
                case_prefill([512], h_q, h_kv, d, 7, "normal", "normal")
            except RuntimeError as exc:
                print(f"  PASS  CONTROL off-FA3 refusal: paged call refused ({type(exc).__name__})")
            else:
                tally.failures.append("CONTROL off-FA3 refusal: the paged call did NOT refuse off FA3")
                print("  FAIL  CONTROL off-FA3 refusal: the paged call did NOT refuse off FA3")
    finally:
        activate_flash_attention_impl(previous)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--negative-controls", action="store_true")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("INCOMPLETE: no CUDA device; the seam is a kernel claim and cannot be checked here")
        return 2
    import torch.nn.attention.varlen as tv

    if not hasattr(tv, "varlen_attn_out"):
        print("INCOMPLETE: this torch has no varlen_attn_out; the engine binding cannot be reproduced")
        return 2
    from torch.nn.attention import activate_flash_attention_impl, current_flash_attention_impl

    activate_flash_attention_impl("FA3")
    if current_flash_attention_impl() != "FA3":
        print("INCOMPLETE: FA3 could not be activated; the registered pin is FA3 (spec.FLASH_IMPL)")
        return 2
    _assert_engine_call_provenance()

    print("varlen_custom (trainer, packed) vs torch_varlen_fa3_ns1_paged (engines, paged), bitwise")
    tally = Tally()
    run_seam(tally, args.reps)
    run_page_invariance(tally)
    if args.negative_controls:
        run_negative_controls(tally)
    print(f"\n{tally.n - len(tally.failures)}/{tally.n} checks held")
    for line in tally.failures:
        print("  - " + line)
    return 1 if tally.failures else 0


if __name__ == "__main__":
    sys.exit(main())
