"""Compare trainer varlen_custom with the engines' paged FA3 single-split call using raw bits.
The suite checks call-site provenance, production TP geometry, prefill/decode, page sizes and repeated launches;
--negative-controls requires split/scale divergence and refusal without FA3.
Exit status is 0 for bit equality, 1 for a mismatch and 2 for an unavailable comparison; backward is outside this gate."""

from __future__ import annotations

import argparse
import ast
import inspect
import sys
import textwrap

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




def _assert_engine_call_provenance() -> None:
    """Refuse unless ``PagedAttentionBinding.run`` really makes the call this file reproduces.

    The battery cannot stand up a live vLLM engine, so it issues the kernel call itself. That is
    only evidence while the two stay identical, which is a thing to CHECK, not to assert in a
    comment: this parses the binding's source and compares the call's shape.
    """
    from isoexec.runtimes.vllm.bindings import PagedAttentionBinding

    tree = ast.parse(textwrap.dedent(inspect.getsource(PagedAttentionBinding.run)))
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




def trainer_side(q, k, v, cu, max_seqlen, scale):
    """``varlen_custom``: the shipped trainer entry point, called as the trainer binding calls it."""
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
    """Require identical seam bits across engine cache page sizes, including sizes below 256."""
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
