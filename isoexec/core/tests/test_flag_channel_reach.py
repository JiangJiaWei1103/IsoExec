"""The forwarding-channel reach check: a flag must reach every side that READS it.

``latent_split_brain`` used to ask only "is this flag forwarded at all?", and returned ``[]``
throughout while three flags were arriving on one side of a two-sided read:

* ``ISOEXEC_TRAINER_EP`` -- killed a production 35B launch at the weight-sync handshake
  (`1bc4e8a`): declared on neither channel, engine actors built an EP=1 contract against an EP=8
  trainer.
* ``ISOEXEC_AUTOFUSE`` and ``ISOEXEC_AUTOFUSE_LEDGER`` -- TRAIN only (`a777ae4`), while
  the weight-sync handshake armed the same morning compares their folded value byte-for-byte. The
  production recipe already exports a ledger path; the first time that file exists, trainer and
  engine fold different digests and the run refuses on flag plumbing rather than on a divergence.

All three were found by reading, not by a check. This file encodes the rule so the fourth is found
by CI: a flag whose ``read_sides`` include a side its ``forwarded_by`` channels do not reach.
"""

from __future__ import annotations

import dataclasses

import pytest

from isoexec.core import flags as F

# The flags that were found by hand and fixed. They must never come back on one channel only.
#
# ``ISOEXEC_TRAINER_EP`` was the third, and it is DELETED (M6.5) rather than fixed, which is
# the stronger outcome: it existed so the engine could model the trainer's expert-parallel degree
# and derive the trainer's half of an authored contract. Check 2 compares two RESOLVED tables, so
# the engine never needs to model the trainer at all; and the destination placement the trainer
# reshards to is `trainer.isoexec.engine_tp` / `engine_ep`, read from the run config where the
# deployment declares it rather than from an environment whose arrival time was the bug.
#
# ``ISOEXEC_AUTOFUSE`` and ``_AUTOFUSE_LEDGER`` are deleted too (M6.5). AUTOFUSE's last live
# effect was to decide whether a captured decode shape got its one eager warmup pass -- and since it
# defaulted ON, the branch it guarded was already taken everywhere. It is unconditional now
# (``runtimes/vllm/registration.py``), which is the outcome the flag's own note asked for: a
# switch that can silently freeze the reference kernel into every captured graph is not a switch.
FIXED_BY_HAND: tuple = ()

#: The acknowledged backlog, frozen 2026-09-05. Every one of these declares an engine-side read with
#: only the TRAIN channel. They are NOT broken in the deployment we run: TRAIN writes the job-level
#: Ray runtime env and colocated engine actors inherit it, which is why the engine kernel stack
#: engages. They are recorded because that inheritance is a property of colocation and of the Ray
#: release -- not a declared channel -- and ISOEXEC_TRAINER_EP is the proof that the informal
#: path can fail, silently, until a handshake refuses twenty minutes in.
#:
#: This set is a CEILING, not a target. Shrinking it is the point; growing it fails the test.
#: The acknowledged backlog, frozen 2026-09-05, split by failure mode (the single 66-entry list
#: overstated the danger: only the two-sided entries can make the pair DISAGREE).
#:
#: WRONG_CHANNEL -- read by BOTH sides, delivered to one. This is the TRAINER_EP shape and the one
#: that can cost the bitwise claim. NOT broken in the deployment we run: TRAIN writes the job-level
#: Ray runtime env and colocated engine actors inherit it, which is why the engine kernel stack
#: engages. Recorded because that inheritance is a property of colocation and of the Ray release --
#: not a declared channel -- and ISOEXEC_TRAINER_EP proved the informal path can fail.
#:
#: Both sets are CEILINGS, not targets. Shrinking them is the point; growing either fails.
KNOWN_WRONG_CHANNEL = frozenset(
    {
        "ISOEXEC_FUSED_ADD_NORM",
        "ISOEXEC_GDN",
        "ISOEXEC_GDN_CONFIG_INDEX",
        "ISOEXEC_GDN_KERNEL",
        "ISOEXEC_GDN_PIN_CONFIGS",
        "ISOEXEC_MM_CUBLASLT",
        "ISOEXEC_MM_TILES",
        "ISOEXEC_MM_TILES_DECODE_BUCKET",
        "ISOEXEC_MODEL_PATH",
        "ISOEXEC_MOE_BLOCK_M",
        "ISOEXEC_MOE_CHUNK_SORT",
        "ISOEXEC_MOE_FC2_INGEMM",
        "ISOEXEC_MOE_FIXED_DISPATCH",
        "ISOEXEC_MOE_FLAT_STAGE",
        "ISOEXEC_MOE_FUSED_LEAFCOMBINE",
        "ISOEXEC_MOE_INDEXED_BMM",
        "ISOEXEC_MOE_INDEXED_BMM_DW_ELEMS",
        "ISOEXEC_MOE_LEAFCOMBINE_BLOCK",
        "ISOEXEC_MOE_PACKED_EXPERTS",
        "ISOEXEC_MOE_STATIC_DECODE",
        "ISOEXEC_MOE_STATIC_MAX_ROWS",
        "ISOEXEC_MOE_TILE_CAP",
        "ISOEXEC_MOE_TILE_ROWS",
        "ISOEXEC_MOE_WEIGHT_CACHE",
        "ISOEXEC_PIK_ONESHOT_MB",
        "ISOEXEC_PIK_P2P",
        "ISOEXEC_VARLEN_OUT",
        "ISOEXEC_VARLEN_PAGED",
    }
)

KNOWN_UNREACHED_SINGLE_SIDED = frozenset(
    {
        "ISOEXEC_ENGINE_EMPTY_CACHE",
        "ISOEXEC_ENGINE_NCCL_MAX_NCHANNELS",
        "ISOEXEC_ENGINE_NCCL_UNPIN",
        "ISOEXEC_FUSED_ROPE",
        "ISOEXEC_GDN_FUSED_OUTNORM",
        "ISOEXEC_GDN_GROUP_ALIAS",
        "ISOEXEC_GDN_PADDED_DECODE",
        "ISOEXEC_GDN_SLOT_MAP_SIZE",
        "ISOEXEC_MOE_COMBINE_BLOCK_H",
        "ISOEXEC_MOE_COMBINE_SORT",
        "ISOEXEC_MOE_COMBINE_SORT_BLOCK_P",
        "ISOEXEC_MOE_COMBINE_SORT_MAX_WORK",
        "ISOEXEC_MOE_COMBINE_SORT_WARPS",
        "ISOEXEC_MOE_COMBINE_WARPS",
        "ISOEXEC_MOE_DENSE_SCATTER",
        "ISOEXEC_MOE_FUSED_BLOCKMAP",
        "ISOEXEC_MOE_FUSED_COMBINE",
        "ISOEXEC_MOE_FUSED_EPILOGUE",
        "ISOEXEC_MOE_FUSED_LEAFTREE",
        "ISOEXEC_MOE_OC_ROWS32",
        "ISOEXEC_MOE_OC_WIRE_STAGE",
        "ISOEXEC_MOE_PERMUTE_INDEX_1K",
        "ISOEXEC_MOE_PERMUTE_SORT",
        "ISOEXEC_MOE_PIK_BF16_WIRE",
        "ISOEXEC_MOE_PIK_OWNER_COMBINE",
        "ISOEXEC_MOE_PREAMBLE_O12",
        "ISOEXEC_MOE_ROUTER_O2",
        "ISOEXEC_MOE_ROUTER_SCORE",
        "ISOEXEC_MOE_ROUTER_TAIL",
        "ISOEXEC_MOE_SHARED_OWNER_FUSION",
        "ISOEXEC_PIN_WORKER_DEVICE",
        "ISOEXEC_SPLIT_LM_HEAD",
        "ISOEXEC_VARLEN_VLLM_FLASH",
    }
)

#: Empty, and enforced empty at import by ``flags._validate_sides``. Five declarations said
#: ``"train"`` where they meant ``"trainer"`` until 2026-09-05; all five were verified trainer-only
#: against their readers and corrected. Kept as an explicit constant so the assertion below reads as
#: "the vocabulary holds" rather than vanishing along with the bug.
KNOWN_MALFORMED_SIDES: frozenset = frozenset()


# -- the rule ------------------------------------------------------------------------------------


def test_no_flag_declares_a_channel_that_reaches_no_side():
    """Every channel in CHANNEL_REACH delivers somewhere, or the reach model is broken."""
    for channel, reach in F.CHANNEL_REACH.items():
        assert reach, f"channel {channel!r} reaches nothing"
        assert reach <= {"trainer", "engine"}, f"channel {channel!r} reaches {reach}"
    declared = {c for f in F.FLAGS for c in f.forwarded_by}
    assert declared <= set(F.CHANNEL_REACH), (
        f"flags declare channel(s) {sorted(declared - set(F.CHANNEL_REACH))} that CHANNEL_REACH "
        f"does not model, so their reach is silently empty"
    )


@pytest.mark.parametrize("name", FIXED_BY_HAND)
def test_the_three_found_by_hand_stay_fixed(name):
    """Regression pins. Each of these cost a debugging session or a production launch."""
    flag = F.get(name)
    assert not flag.unreached_sides, (
        f"{name} reads {sorted(flag.read_sides)} but its channels {flag.forwarded_by} reach only "
        f"{sorted(flag.reached_sides)}. This flag has regressed to the state that broke a run."
    )


def test_the_wrong_channel_backlog_does_not_grow():
    """A NEW two-sided wrong-channel flag fails here. The known ones are listed, not silenced."""
    current = {f.name for f in F.wrong_channel_split_brain()}
    new = current - KNOWN_WRONG_CHANNEL
    assert not new, (
        f"new wrong-channel flag(s): {sorted(new)}. Each declares a side that reads it and no "
        f"channel that reaches that side. Add the missing channel to the Flag's forwarded_by "
        f"tuple; only add it to KNOWN_WRONG_CHANNEL if you have a reason the informal colocated "
        f"path is sufficient, and write that reason in the Flag's notes."
    )
    fixed = KNOWN_WRONG_CHANNEL - current
    assert not fixed, (
        f"{sorted(fixed)} no longer violate the rule -- remove them from KNOWN_WRONG_CHANNEL so "
        f"the ceiling keeps falling."
    )


def test_the_malformed_sides_list_does_not_grow():
    current = {f.name for f in F.malformed_sides()}
    assert current == KNOWN_MALFORMED_SIDES, (
        f"sides-vocabulary drift: new={sorted(current - KNOWN_MALFORMED_SIDES)} "
        f"fixed={sorted(KNOWN_MALFORMED_SIDES - current)}. The documented vocabulary is "
        f"{sorted(F.SIDE_VOCABULARY)}."
    )


#: Of the five corrected on 2026-09-05, the three that still have a reader, with the file that
#: establishes each one's side. The BWD_COMPILE flags are trainer-only by the scope proof in
#: ``ops/compile/tests/test_bwd_compile_cpu.py``: every `call_region` site is reachable only from an
#: `autograd.Function.backward`, and the engine runs no backward. The other two
#: (ISOEXEC_PACKED_META_DIV_HOIST, ISOEXEC_GDN_VALIDATE_ONCE) were established by
#: ``runtimes/megatron/gdn_fla_shim.py``, deleted in v4 M1: they now have no reader on either side,
#: so there is no longer a side for this test to establish. They stay declared (see their flags.py
#: notes) but are dropped from here rather than pointed at a file that does not exist.
CORRECTED_TO_TRAINER = {
    "ISOEXEC_BWD_COMPILE": "ops/compile/bwd_compile.py",
    "ISOEXEC_BWD_COMPILE_LEDGER": "ops/compile/bwd_compile.py",
    "ISOEXEC_BWD_COMPILE_ROLE": "ops/compile/bwd_compile.py",
}


@pytest.mark.parametrize("name", sorted(CORRECTED_TO_TRAINER))
def test_the_corrected_tokens_say_trainer_and_stay_out_of_the_backlog(name):
    """Correcting a token can newly include a flag in checks that were skipping it. It did not here:
    all five read trainer-only, so the reach model's answer is unchanged and none joined the 66."""
    flag = F.get(name)
    assert flag.sides == ("trainer",), f"{name} sides={flag.sides}"
    assert flag.read_sides == frozenset({"trainer"})
    assert not flag.unreached_sides, f"{name} became a split-brain candidate when its token was fixed"
    assert name not in KNOWN_WRONG_CHANNEL


def test_the_vocabulary_is_enforced_at_import():
    """A hard raise, not a warning: the five bad tokens survived because nothing failed."""
    good = F.Flag("X", "0", ("both",), "s", F.FUNCTION, (F.TRAIN, F.ENGINE))
    bad = F.Flag("X", "0", ("train",), "s", F.FUNCTION, (F.TRAIN,))
    assert not good.has_malformed_sides and bad.has_malformed_sides
    original = list(F.FLAGS)
    try:
        F.FLAGS.append(bad)
        with pytest.raises(ValueError, match="Flag.sides must be a subset"):
            F._validate_sides()
    finally:
        F.FLAGS[:] = original
    F._validate_sides()  # the real table still validates


# -- the rule has teeth ---------------------------------------------------------------------------


def _synthetic(**kw) -> F.Flag:
    base = dict(
        name="ISOEXEC_SYNTHETIC",
        default="0",
        sides=("both",),
        selects="synthetic",
        disposition=F.FUNCTION,
        forwarded_by=(F.TRAIN, F.ENGINE),
    )
    base.update(kw)
    return F.Flag(**base)


def test_rule_catches_a_two_sided_read_on_the_trainer_channel_only():
    """The exact shape of ISOEXEC_AUTOFUSE before `a777ae4`."""
    flag = _synthetic(sides=("both",), forwarded_by=(F.TRAIN,))
    assert flag.unreached_sides == frozenset({"engine"})
    assert flag.is_wrong_channel_split_brain
    assert not flag.is_latent_split_brain, "the OLD check must still be blind to this -- that is the point"


def test_rule_catches_an_engine_read_on_the_trainer_channel():
    """Still caught -- as the single-sided class, since the trainer never reads it."""
    flag = _synthetic(sides=("engine",), forwarded_by=(F.TRAIN,))
    assert flag.unreached_sides == frozenset({"engine"})
    assert flag.is_unreached_single_sided and not flag.is_wrong_channel_split_brain


def test_rule_clears_a_correctly_declared_flag():
    assert not _synthetic().is_wrong_channel_split_brain
    assert not _synthetic(sides=("trainer",), forwarded_by=(F.TRAIN,)).is_wrong_channel_split_brain
    assert not _synthetic(sides=("engine",), forwarded_by=(F.ENGINE,)).is_wrong_channel_split_brain
    # VLLM_ENV reaches the engine, so NCCL_ALGO's (TRAIN, VLLM_ENV) covers a two-sided read.
    assert not _synthetic(sides=("both",), forwarded_by=(F.TRAIN, F.VLLM_ENV)).is_wrong_channel_split_brain


def test_rule_does_not_fire_on_a_flag_that_needs_no_forwarding():
    assert not _synthetic(sides=("both",), forwarded_by=(F.TRAIN,), should_forward=False).is_wrong_channel_split_brain


def test_a_flag_with_no_channel_stays_in_the_other_class():
    """The two classes are disjoint: no-channel is not wrong-channel."""
    flag = _synthetic(forwarded_by=())
    assert flag.is_latent_split_brain and not flag.is_wrong_channel_split_brain


def test_an_unknown_side_is_unreached_rather_than_exempt():
    """Fail closed. Before enforcement, an unmatched token made every `sides` check a no-op; the
    reach model must treat one as a side nothing delivers to, not as an absence."""
    unknown = _synthetic(sides=("frontend",))
    assert unknown.read_sides == frozenset({"frontend"}), "an unknown side must not silently vanish"
    assert unknown.unreached_sides == frozenset({"frontend"}), "an unmodelled side is unreached, not exempt"
    assert unknown.is_unreached_single_sided
    assert unknown.has_malformed_sides


# -- the widened entry point ----------------------------------------------------------------------


def test_latent_split_brain_now_returns_both_classes():
    both = F.latent_split_brain()
    assert both == F.no_channel_split_brain() + F.wrong_channel_split_brain()
    assert {f.name for f in both} == {
        f.name for f in F.wrong_channel_split_brain()
    }, "no_channel is currently empty; if that changes, this assertion is the notice"


def test_split_brain_report_shape():
    report = F.split_brain_report()
    assert set(report) == {"no_channel", "wrong_channel", "unreached_single_sided", "malformed_sides"}
    # engine-only kernel knob -> the inert class, not the divergent one
    assert report["unreached_single_sided"]["ISOEXEC_MOE_ROUTER_O2"] == ["engine"]
    # two-sided, and the one that can cost bits
    assert report["wrong_channel"]["ISOEXEC_GDN_CONFIG_INDEX"] == ["engine"]
    for bucket in ("wrong_channel", "unreached_single_sided"):
        assert all(isinstance(v, list) and v for v in report[bucket].values())


def test_flag_is_still_frozen():
    """The properties are derived, not stored: a Flag must stay hashable and immutable."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        _synthetic().name = "other"


def test_the_single_sided_backlog_does_not_grow():
    """The other failure mode, frozen separately: read by one side, not delivered to it."""
    current = {f.name for f in F.unreached_single_sided()}
    assert current == KNOWN_UNREACHED_SINGLE_SIDED, (
        f"new={sorted(current - KNOWN_UNREACHED_SINGLE_SIDED)} "
        f"fixed={sorted(KNOWN_UNREACHED_SINGLE_SIDED - current)}"
    )


def test_the_two_classes_are_disjoint_and_cover_every_unreached_flag():
    """A flag is either a pair that can disagree or a knob that does nothing -- never both, never
    neither. Without this the split could silently drop a flag from both lists."""
    sb = {f.name for f in F.wrong_channel_split_brain()}
    ss = {f.name for f in F.unreached_single_sided()}
    assert not (sb & ss)
    every = {f.name for f in F.FLAGS if f.should_forward and f.forwarded_by and f.unreached_sides}
    assert sb | ss == every


def test_a_single_sided_flag_is_not_reported_as_a_split_brain():
    """The distinction itself. An engine-only flag that misses the engine is inert, not divergent:
    the trainer never reads it, so the two sides cannot disagree about its value."""
    engine_only = _synthetic(sides=("engine",), forwarded_by=(F.TRAIN,))
    assert engine_only.is_unreached_single_sided
    assert not engine_only.is_wrong_channel_split_brain
    two_sided = _synthetic(sides=("both",), forwarded_by=(F.TRAIN,))
    assert two_sided.is_wrong_channel_split_brain
    assert not two_sided.is_unreached_single_sided


def test_moe_block_m_is_deployment_not_function():
    """Reclassified 2026-09-05: `moe_fused_experts._bi_config` argues M only relabels row ownership
    while BLOCK_K sets accumulation order, excludes it from the pinned block tuple, and says
    trainer and engine may legitimately differ. A FUNCTION label contradicted its own mechanism."""
    assert F.get("ISOEXEC_MOE_BLOCK_M").disposition == F.DEPLOYMENT


def test_moe_deterministic_declaration_is_gone():
    """Deleted 2026-09-05: no reader anywhere, no launcher exported it, and both halves of its own
    notes described a mechanism that no longer exists. A forwarded flag nothing consumes."""
    with pytest.raises(KeyError):
        F.get("ISOEXEC_MOE_DETERMINISTIC")
