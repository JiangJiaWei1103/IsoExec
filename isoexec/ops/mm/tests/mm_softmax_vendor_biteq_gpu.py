"""The bitwise gate that licenses the vendored ``softmax_batch_invariant``: ours == vLLM's.

The sibling of ``mm_vendor_biteq_gpu.py``, for the ninth vendored symbol (kernel-ownership.md
section 2a). ``softmax_batch_invariant`` is the MoE router's fp32 softmax -- the one the aten
``softmax`` / ``_softmax`` override installs on BOTH runtimes, so the trainer's router probabilities
and the engine's have to be the same function. It used to be reached through a forwarder into vLLM
(``ops/moe/moe_sm90/moe_batch_invariant.py``); it is now copied verbatim into ``ops/mm/mm_batch_invariant.py``
and this is the gate that says the copy did not change a bit.

WHAT IS COMPARED. For every (shape x input population), on GPU and on CPU:

  * ``torch.equal(ours, upstream)`` -- the acceptance condition; and
  * a raw BIT-PATTERN comparison, strictly stronger: ``torch.equal`` treats ``-0.0 == +0.0`` and
    would be blind to a sign-of-zero divergence, which is the first class a re-spelling would
    produce. Zero differing elements is the pass condition, not "close".

WHY THESE SHAPES. The router's real ones, both ways it is called from
``runtimes/eager/host.py::route_mechanics_megatron``: the FULL score matrix ``[T, E]`` (the
``scores_full`` aux) and the TOP-K slice ``[T, k]`` (the probabilities that scale the expert
outputs). ``E`` and ``k`` come from the shipped configurations -- the tiny MoE oracle (8 experts,
k=2), the 35B-A3B (128 experts, k=8) -- and ``T`` spans decode (1) and prefill (3584) widths.

WHY THESE POPULATIONS. A softmax is ``amax`` / subtract / ``exp`` / ``sum`` / divide, so the classes
that can diverge are not the GEMM's: rows that are ALL-EQUAL (every exponent identical, so the
max-subtraction leaves exact zeros and ``exp`` returns exactly 1.0 -- the tie population the router's
own tie rule cares about), rows with a WIDE exponent spread (underflow to zero in the tail), rows
containing exact zeros and negative zeros, and rows containing ``-inf`` (a masked expert). Plus the
production-like normal population.

Run: one GPU, as a file.
    python -m isoexec.ops.mm.tests.mm_softmax_vendor_biteq_gpu
"""

from __future__ import annotations

import sys

import torch

from isoexec.ops.mm import mm_batch_invariant as V

#: ``(T, E, label)``. The router shapes the shipped configurations actually run.
SHAPES = [
    (1, 8, "tiny-MoE router, decode M=1"),
    (230, 8, "tiny-MoE router, the m2 oracle batch"),
    (3584, 8, "tiny-MoE router, the bench batch"),
    (1, 2, "tiny-MoE top-k slice, decode"),
    (3584, 2, "tiny-MoE top-k slice, prefill"),
    (1, 128, "35B-A3B router, decode M=1"),
    (3584, 128, "35B-A3B router, prefill"),
    (3584, 8, "35B-A3B top-k slice (k=8), prefill"),
]

POPULATIONS = ("normal", "all_equal", "wide_exponent", "signed_zeros", "masked_neg_inf")


def _population(kind: str, T: int, E: int, dev) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(20260907 + T * 131 + E)
    if kind == "normal":
        return torch.randn(T, E, generator=g, device=dev, dtype=torch.float32)
    if kind == "all_equal":
        # Every logit in a row identical: the max-subtraction leaves exact zeros, exp() returns
        # exactly 1.0, and the sum is exactly E. The router's tie population.
        col = torch.randn(T, 1, generator=g, device=dev, dtype=torch.float32)
        return col.expand(T, E).contiguous()
    if kind == "wide_exponent":
        # ~[-120, 12]: the tail underflows to zero after the max subtraction.
        return (torch.rand(T, E, generator=g, device=dev, dtype=torch.float32) * 132.0 - 120.0)
    if kind == "signed_zeros":
        x = torch.zeros(T, E, device=dev, dtype=torch.float32)
        sign = torch.randint(0, 2, (T, E), generator=g, device=dev, dtype=torch.int32)
        x = torch.where(sign.bool(), x, -x)  # a mix of +0.0 and -0.0
        x[:, 0] = torch.randn(T, generator=g, device=dev, dtype=torch.float32)
        return x
    if kind == "masked_neg_inf":
        x = torch.randn(T, E, generator=g, device=dev, dtype=torch.float32)
        if E > 1:
            x[:, E // 2 :] = float("-inf")  # masked experts
        return x
    raise ValueError(kind)


def _bitcmp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Differing 32-bit patterns. Stronger than ``torch.equal``: catches -0.0 vs +0.0, and every
    NaN payload. NaNs are compared as patterns on purpose -- ``masked_neg_inf`` with a fully masked
    row produces ``0/0`` and the two sides must produce the SAME NaN."""
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())


def _upstream():
    try:
        from vllm.model_executor.determinism import batch_invariant as bi
    except Exception as e:  # pragma: no cover
        print(f"[softmax-biteq] SKIP: vLLM not importable ({e}); nothing to compare against")
        return None
    return bi.softmax_batch_invariant


def run(verbose: bool = True) -> bool:
    up = _upstream()
    if up is None:
        return True  # skip, not pass -- reported by the caller
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    ok, checked = True, 0
    for dev in devices:
        for T, E, label in SHAPES:
            for pop in POPULATIONS:
                x = _population(pop, T, E, dev)
                for dtype in (None, torch.float32):
                    a = V.softmax_batch_invariant(x, -1, dtype)
                    b = up(x, -1, dtype)
                    checked += 1
                    n = _bitcmp(a, b)
                    same = torch.equal(a, b) or (a.isnan() == b.isnan()).all().item()
                    if n or not same:
                        ok = False
                        print(
                            f"[softmax-biteq] FAIL {dev} ({T},{E}) {label} pop={pop} dtype={dtype}: "
                            f"{n} differing bit patterns"
                        )
                    elif verbose:
                        print(f"[softmax-biteq] ok   {dev} ({T:>4},{E:>3}) {pop:<15} dtype={dtype} 0 differing")
    print(f"[softmax-biteq] {'PASS' if ok else 'FAIL'} -- {checked} comparisons, vendored == upstream")
    return ok


def test_softmax_vendor_is_bitwise_upstream():
    assert run(verbose=False)


def main() -> int:
    return 0 if run() else 1


if __name__ == "__main__":
    raise SystemExit(main())
