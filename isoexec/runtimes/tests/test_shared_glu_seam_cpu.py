"""L0 (CPU): the shared expert's glu epilogue is a SEAM the engine table fills with the admitted
one-launch twin, and the trainer table does not.

``host.shared_expert_glu`` / ``shared_expert_megatron`` take ``epilogue`` / ``glu_epilogue``
(default: the eager ``shared_glu_epilogue``); ``wrapper.engine_shared_expert_owner`` hands
both of its paths ``moe_preamble_o12.engine_shared_glu_epilogue``, which on a non-CUDA / non-bf16 /
non-contiguous operand IS the eager chain (fallback, counted) and records the choice as a pin the
comparator does not read.
"""

from __future__ import annotations

import inspect

import torch

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.ops.moe_sm90 import moe_preamble_o12 as O12
from isoexec.runtimes.eager.host import (
    shared_expert_glu,
    shared_expert_megatron,
    shared_glu_epilogue,
    trainer_op_table,
)
from isoexec.runtimes.vllm.wrapper import engine_op_table


def _tables():
    cfg = tiny_configs()["tiny_moe"]
    base = trainer_op_table(cfg)
    return base, engine_op_table(cfg, base)


def test_host_functions_expose_the_seam():
    assert "epilogue" in inspect.signature(shared_expert_glu).parameters
    assert "glu_epilogue" in inspect.signature(shared_expert_megatron).parameters
    x = (torch.randn(5, 12) * 0.5).to(torch.bfloat16)
    ref = shared_glu_epilogue(x)
    x_glu, x_lin = torch.chunk(x, 2, dim=-1)
    assert torch.equal(ref.view(torch.int16), (torch.nn.functional.silu(x_glu) * (x_lin + 0.0)).view(torch.int16))


def test_engine_epilogue_falls_back_bitwise_off_cuda_and_counts():
    ep = O12.engine_shared_glu_epilogue(shared_glu_epilogue)
    before = dict(O12.engine_glu_counts())
    x = (torch.randn(9, 64) * 0.5).to(torch.bfloat16)  # CPU: the kernel cannot run, the chain must
    got = ep(x)
    assert torch.equal(got.view(torch.int16), shared_glu_epilogue(x).view(torch.int16))
    after = O12.engine_glu_counts()
    assert after["calls"] == before["calls"] + 1 and after["eager"] == before["eager"] + 1
    assert after["served"] == before["served"]  # nothing served off-CUDA


def test_engine_table_hands_the_seam_to_both_paths_and_pins_it():
    base, eng = _tables()
    b = eng["moe.shared_expert"]
    assert b.impl_id == base["moe.shared_expert"].impl_id == "eager"
    assert b.pins.get("glu_epilogue") == "fused_o12_admitted"
    assert "glu_epilogue" not in (base["moe.shared_expert"].pins or {})
    # TP=1 path: the eager twin is called WITH the engine epilogue
    seen = {}

    def eager_spy(x, gate, up, down, expert_gate, *, row_parallel=None, glu_epilogue=None):
        seen["glu"] = glu_epilogue
        return shared_expert_megatron(x, gate, up, down, expert_gate, glu_epilogue=glu_epilogue)

    from isoexec.runtimes.vllm.wrapper import engine_shared_expert_owner

    fn = engine_shared_expert_owner(eager_spy)
    H, I = 16, 8
    x = (torch.randn(4, H) * 0.5).to(torch.bfloat16)
    gate, up = [(torch.randn(I, H) * 0.1).to(torch.bfloat16) for _ in range(2)]
    down = (torch.randn(H, I) * 0.1).to(torch.bfloat16)
    eg = (torch.randn(1, H) * 0.1).to(torch.bfloat16)
    try:
        fn(x, gate, up, down, eg)
    except Exception:  # noqa: BLE001 -- row_parallel_trainer needs pik/CUDA on CPU; the seam was passed before it
        pass
    assert seen.get("glu") is not None and seen["glu"].__name__ == "engine_shared_glu_epilogue"


def test_reference_eager_without_the_keyword_is_called_bare():
    from isoexec.runtimes.vllm.wrapper import engine_shared_expert_owner

    seen = {}

    def bare(x, gate, up, down, expert_gate, *, row_parallel=None):
        seen["kw"] = row_parallel
        return x

    fn = engine_shared_expert_owner(bare)
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    out = fn(x, x, x, x, None)
    assert out is x and "kw" in seen
