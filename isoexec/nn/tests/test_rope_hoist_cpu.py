"""L0 (CPU): on the nn tier too, the rope angle table is built ONCE per forward and carried.

The twin of ``isoexec/tests/test_rope_hoist_cpu.py``, which asserts the same property of the
INCUMBENT composition. That file's own docstring records why it exists: its ABSENCE let ``938372b``
delete the hoist in silence. A redundant recompute of a pure function is bit-neutral by
construction, so no bitwise gate can see it -- the only instrument that can is a call counter, and a
call counter pointed at ``common/`` counts calls nothing in production makes. The component tier is
what production runs, so it needs its own counter.

WHERE THE HOIST LIVES HERE. There is no ``Stack.forward`` on this tier and no prefill anywhere: the
one filler is ``core/rope.py::ensure_rope_freqs``, called from ``nn/attention.py::forward``'s rope
stage. The first attention row of a forward computes the table and writes it onto the
``SequenceContext``; every later row reads it. ``Model.forward`` in the shipped folders deliberately
does not build it (``models/qwen3_5_35b_a3b/model.py::Model.forward``), which is what makes
a host that drives the layer loop itself get the same one table with no host-side edit.

WHY THE COUNTER IS ON ``inv_freq`` AND NOT ON ``rotary_freqs``. Only the 1-D positions branch of
``resolve_rope`` goes through ``rotary_freqs``; the MRoPE branch ([3, T] positions -- the SHIPPED
Qwen3.5 geometry) builds its table from ``inv_freq`` directly and never touches it. A counter on
``rotary_freqs`` therefore reads zero on an MRoPE model and can no longer fail. ``inv_freq`` is the
one primitive both branches build the table from, so counting it covers both and has no blind row.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools

import pytest
import torch
from torch import nn

from isoexec.core import rope as rope_mod  # where the angle table is DEFINED, so a patch here is seen
from isoexec.nn import MLP, Attention, DecoderBlock, place
from isoexec.ops.table import OpTable
from isoexec.schema import make_sequence_context

from . import _fixtures as F

#: Two packed sequences of 9 and 14 tokens. Packed, because that is what both hosts hand a forward.
CU_SEQLENS = (0, 9, 23)

#: The rope schedule keys ``core/rope.py::stack_rope_tables`` refuses a disagreement on. The
#: component tier has no such build-time refusal (see the last test), so the same tuple is what a
#: shipped composition is checked to agree about.
SCHEDULE = ("rope_theta", "rotary_dim", "rope_style", "mrope_section", "mrope_interleaved")


class _Counter:
    """Counts every angle-table build, whoever makes it.

    ``inv_freq`` is looked up as a module global by both arms of ``resolve_rope``'s closure, so
    rebinding it here is seen by a table already constructed -- which every placed ``Attention``
    holds, built in its constructor.
    """

    def __init__(self) -> None:
        self.real, self.n = rope_mod.inv_freq, 0

    def __enter__(self):
        def counted(theta, rotary_dim, device=None):
            self.n += 1
            return self.real(theta, rotary_dim, device)

        rope_mod.inv_freq = counted
        return self

    def __exit__(self, *exc):
        rope_mod.inv_freq = self.real
        return False


# -- the pure component stack ----------------------------------------------------------------------


class _Rows(nn.Module):
    """Two decoder rows over two softmax mixers, iterated. Two, because ONE attention row can never
    show a per-row recompute -- it computes once either way -- which is exactly why a single-row
    fixture is blind to this."""

    def __init__(self, n: int = 2, *, device: str = "cpu") -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            DecoderBlock(
                mixer=F.component(F.spec(), device=device),
                mlp=MLP(hidden=F.HIDDEN, intermediate=512, device=device),
                hidden=F.HIDDEN,
                eps=F.EPS,
                device=device,
            )
            for _ in range(n)
        )

    def forward(self, h, seq, aux=None):
        for block in self.layers:
            h = block(h, seq, aux)
        return h


def _fill(module: nn.Module, *, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in module.named_parameters():
            p.copy_((torch.randn(p.shape, generator=gen) * 0.05).to(p.dtype))


def _sequence(*, mrope: bool = False):
    """A fresh packed-batch context, fields empty -- which is how a host builds one."""
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    max_q = max(b - a for a, b in itertools.pairwise(CU_SEQLENS))
    return make_sequence_context(pos.repeat(3, 1) if mrope else pos, cu, max_q=max_q)


def _rows_and_input(seed: int = 0):
    rows = _Rows()
    place(rows, F.placement(), prefix="lm", op_table=OpTable(mode="reference"))
    _fill(rows, seed=seed)
    gen = torch.Generator().manual_seed(seed + 100)
    h = (torch.randn(CU_SEQLENS[-1], F.HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)
    return rows, h


def test_two_component_rows_build_the_angle_table_exactly_once():
    """The launch-count gate. ``inv_freq`` plus the ``outer`` around it is 8 kernel launches, so
    "once per row" instead of "once per forward" costs +56 launches per 9B forward -- and not one
    bit of output, which is why nothing else in the tree can see it."""
    rows, h = _rows_and_input()
    seq = _sequence()
    assert seq.rope_freqs is None and seq.rope_cos_sin is None, "a host builds a context with the fields empty"
    with _Counter() as c, torch.no_grad():
        out = rows(h, seq, {})
    assert c.n == 1, f"two attention rows made {c.n} angle tables; the hoist is gone"

    # ... and what they were handed is bit-for-bit the table each row would have built for itself:
    # the recompute this saves was redundant, not merely cheap.
    mixer = rows.layers[0].mixer
    want = rope_mod.rotary_freqs(seq.positions, mixer.rope_theta, mixer.facts()["rotary_dim"])
    assert seq.rope_freqs is not None and seq.rope_freqs.dtype == torch.float32
    assert tuple(seq.rope_freqs.shape) == (CU_SEQLENS[-1], mixer.facts()["rotary_dim"] // 2)
    assert torch.equal(seq.rope_freqs.view(torch.int32), want.view(torch.int32))
    assert torch.isfinite(out.float()).all()


def test_carrying_the_table_moves_no_bits():
    """The same forward with the table carried and with it rebuilt per row must agree bit for bit.
    The per-row arm is produced by clearing the field between rows -- the pre-hoist behaviour."""
    rows, h = _rows_and_input(seed=2)

    def run(per_row: bool):
        seq = _sequence()
        with torch.no_grad():
            x = h
            for block in rows.layers:
                if per_row:
                    seq.rope_freqs = None
                x = block(x, seq, {})
            return x

    assert torch.equal(F.bits(run(False)), F.bits(run(True)))


def test_the_forward_writes_rope_freqs_and_nothing_else_of_the_hosts():
    """The one mutation this tier performs on a context the HOST owns. ``rope_cos_sin`` has no
    writer -- no bound ``rope.apply`` derives a second table -- so a forward that filled it would be
    paying for a field nothing reads."""
    rows, h = _rows_and_input(seed=3)
    seq = _sequence()
    before = (seq.positions, seq.cu_seqlens, seq.max_q, seq.max_kv, seq.input_ids)
    with torch.no_grad():
        rows(h, seq, {})
    after = (seq.positions, seq.cu_seqlens, seq.max_q, seq.max_kv, seq.input_ids)
    assert all(a is b for a, b in zip(before, after)), "the forward rewrote a field that is the host's"
    assert seq.rope_freqs is not None
    assert seq.rope_cos_sin is None


# -- and the shipped composition, which is the thing with several attention rows in it --------------


def _hybrid(*, full_attention_interval: int = 2):
    """The shipped Qwen3.5 hybrid, shrunk, with its full-attention interval set so that TWO rows
    rope. The stock tiny checkpoint has one, and one row cannot witness a per-row recompute.

    MRoPE is on in this geometry ([3, T] positions), so this is also the arm that would go unguarded
    under a counter on ``rotary_freqs``.
    """
    from isoexec.models.qwen3_5_35b_a3b import Model
    from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF

    hf = copy.deepcopy(TINY_MOE_HF)
    hf["text_config"]["full_attention_interval"] = full_attention_interval
    cfg = import_hf(hf)
    model = Model(cfg, device="cpu")
    place(model, F.placement(), op_table=OpTable(mode="reference"))
    _fill(model, seed=7)
    ids = torch.randint(0, cfg.vocab, (CU_SEQLENS[-1],), generator=torch.Generator().manual_seed(11))
    return cfg, model, ids


def _attention_rows(model) -> list[Attention]:
    return [m for m in model.modules() if isinstance(m, Attention) and m.site is not None]


@pytest.mark.parametrize("host_drives_the_loop", [False, True])
def test_the_shipped_hybrid_builds_one_table_for_all_its_attention_rows(host_drives_the_loop):
    """Both call shapes, because both exist: ``Model.forward`` iterates the rows, and the Megatron
    and FSDP2 stage modules iterate them themselves. Neither builds the table, so both get the one
    the first attention row writes."""
    cfg, model, ids = _hybrid()
    assert sum(t == "full_attention" for t in cfg.layer_types) >= 2, cfg.layer_types
    seq = _sequence(mrope=True)
    with _Counter() as c, torch.no_grad():
        h = model.embed_input_ids(ids)
        if host_drives_the_loop:
            for block in model.lm.layers:
                h = block(h, seq, {})
        else:
            h = model(h, seq, {})
    assert c.n == 1, f"{len(_attention_rows(model))} placed attention rows made {c.n} angle tables"
    assert seq.rope_freqs is not None and seq.rope_freqs.dtype == torch.float32


def test_every_attention_row_of_a_shipped_model_wants_the_same_angles():
    """Carrying ONE table is only correct because every softmax row of a shipped model wants the
    same one, and this is the component tier's version of that guarantee.

    The incumbent states it as a build-time REFUSAL (``core/rope.py::stack_rope_tables``, which
    reads a whole ``ModelConfig`` and rejects rows that disagree). This tier has no such refusal and
    no place to put one: each ``Attention`` builds its own ``RotaryTables`` from its own constructor
    arguments, and ``ensure_rope_freqs`` returns whatever is already on the context -- so a folder
    that gave two rows different thetas would silently serve row 0's angles to row 5. What makes
    that unreachable is the FOLDER: every shipped composition reads one ``cfg.rope_theta`` for every
    row it builds. That is a property of the composition, so it is asserted over the composition.
    """
    _cfg, model, _ids = _hybrid()
    rows = _attention_rows(model)
    assert len(rows) >= 2
    schedules = {tuple(row.facts()[k] for k in SCHEDULE) for row in rows}
    assert len(schedules) == 1, f"attention rows disagree on {SCHEDULE}: {sorted(schedules, key=repr)}"


# -- the other half of the same economy: the rows that must NOT get a table -------------------------


@pytest.mark.parametrize("positions_only", [False, True])
def test_a_positions_only_rope_binding_is_never_handed_the_per_forward_angles(positions_only, monkeypatch):
    """``rope_sm90``'s table recipe reads ``seq.positions`` and ignores the precomputed angles
    (``ops/attention/rope_sm90/integration.py`` sets ``apply.positions_only``). Building the table
    for it is the same eight launches a forward the hoist above exists to save, spent on a tensor
    the kernel never reads.

    THE TWIN OF ``isoexec/tests/test_qk_rope_stage_cpu.py``'s case of this name, which reads the
    flag off ``isoexec/tests/incumbent/rope.py::qk_rope_stage``. ``nn/attention.py`` makes the same
    decision in its own ``stage`` closure, and until this test existed, deleting the branch there
    -- ``positions_only = False``, table built on every forward -- left the whole ``pytest isoexec
    -k cpu`` lane green: the incumbent copy kept passing because the incumbent still had it.

    Both arms, because the flag's absence has to keep meaning "hand me the angles": a stage that
    stopped building the table for EVERY binding would satisfy the positions-only arm alone.
    """
    from isoexec.ops import table as _resolve

    seen: list[object] = []
    real = _resolve.OpTable.bind

    def probe(self, op, **kw):
        got = real(self, op, **kw)
        if op != "rope.apply":
            return got

        def rope(q, k, freqs, *, style, rotary_dim, seq=None):
            seen.append(freqs)
            return q, k  # the rotation itself is not what this case judges

        rope.owns = dict(getattr(got.fn, "owns", {}) or {})
        if positions_only:
            rope.positions_only = True
        return dataclasses.replace(got, fn=rope)

    monkeypatch.setattr(_resolve.OpTable, "bind", probe)
    rows, h = _rows_and_input(seed=5)
    seq = _sequence()
    with _Counter() as c, torch.no_grad():
        rows(h, seq, {})

    assert seen, "the probe binding was never called; this case resolved something else"
    assert (seen[0] is None) is positions_only, (
        f"positions_only={positions_only} but the stage handed the rope binding {type(seen[0]).__name__}"
    )
    assert (seq.rope_freqs is None) is positions_only, (
        "a positions-only binding must leave the context's angle field empty, and an ordinary one must fill it"
    )
    assert c.n == (0 if positions_only else 1), f"{c.n} angle tables built for positions_only={positions_only}"


def test_a_fused_owner_is_handed_this_rows_own_mrope_layout(monkeypatch):
    """The fused arm of the same stage: ONE kernel normalizes q and k and rotates them, and it
    reads the MRoPE layout off the narrow ``spec`` carrier ``_fused_qk_rope`` builds.

    That carrier is built from the component's own two values. If it were built from anything else
    -- a default, another row's, the folder's -- an MRoPE model would rotate on the wrong section
    split and still return finite numbers. Nothing in the CPU lane watched it on this tier: the
    equivalent case in ``isoexec/tests/test_qk_rope_stage_cpu.py`` reads the INCUMBENT stage, and
    a mutation that replaced the carrier with ``(None, False)`` left the whole lane green.
    """
    from isoexec.ops import table as _resolve

    calls: list[dict] = []
    real = _resolve.OpTable.bind

    def probe(self, op, **kw):
        got = real(self, op, **kw)
        if op != "norms.qk":
            return got

        def fused(q, k, wq, wk, eps, *, seq, rotary, spec):
            calls.append({"eps": eps, "rotary": rotary, "spec": spec})
            return q, k

        fused.owns = {"norms.qk": got.impl, "rope.apply": got.impl}
        return dataclasses.replace(got, fn=fused, owns={"norms.qk": got.impl, "rope.apply": got.impl})

    monkeypatch.setattr(_resolve.OpTable, "bind", probe)
    row = F.component(F.spec(mrope=True))
    row.apply_placement(F.placement(), site=F.SITE, op_table=OpTable(mode="reference"))
    assert row.slots.unfilled()["qk_norm"].fill_verb.startswith("nothing does:")

    _fill(row, seed=9)
    seq = _sequence(mrope=True)
    gen = torch.Generator().manual_seed(21)
    h = (torch.randn(CU_SEQLENS[-1], F.HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        row(h, seq)

    assert len(calls) == 1, f"the fused owner ran {len(calls)} times for one row"
    got = calls[0]
    assert got["eps"] == F.EPS
    assert got["spec"].mrope_section == row.mrope_section == (3, 3, 2)
    assert got["spec"].mrope_interleaved is row.mrope_interleaved is True
    assert got["rotary"] is row._rotary, "the stage must hand the kernel this row's own rotary tables"
