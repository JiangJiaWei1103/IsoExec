"""Per-communicator NCCL channel counts for the unified trainer, and the ``ncclConfig_t`` options
the gates' own process groups take.

WHY THIS REPLACES A PROCESS-WIDE PIN. ``NCCL_ALGO=allreduce:tree`` + ``NCCL_MIN_NCHANNELS=1`` +
``NCCL_MAX_NCHANNELS=1`` is one setting for every communicator a process builds. It was chosen for
ONE property -- a reduction whose summation order does not depend on how NCCL splits the collective
across thread blocks -- and it charges that property to every group, including the ones that perform
no arithmetic at all. On the unified trainer those are the expensive ones: at the production 35B
shape the TP group's traffic is 99.5% ``all_gather_into_tensor`` + ``all_to_all_single``, which are
pik's TRANSPORT (every output byte a copy of exactly one input byte), and the EP group's is the MoE
dispatch/combine all-to-all. One channel makes those as slow as they can be for a determinism they
cannot lose.

MCore already ships the right mechanism: ``initialize_model_parallel(nccl_communicator_config_path=)``
reads a YAML and hands each of ITS OWN logical groups (``parallel_state.py``'s ``tp`` / ``ep`` /
``ep_tp`` / ...) an ``ncclConfig_t`` with per-group ``min_ctas``/``max_ctas``. ``channel_plan`` is the
plan the unified trainer writes into it. Nothing here creates a communicator, sends a collective, or
reads an environment variable.

WHAT LICENSES THE WIDENING, per group:

``tp``   The reductions that remain on this communicator after the unified bindings are: pik's fixed
         tree (NCCL only moves bytes; the expression tree is fixed by the ReductionPlan, so no
         channel count can reassociate it), a ``ReduceOp.MAX``, an all-gather, a masked-zero SUM
         (exactly one non-zero addend), an int32 ``ReduceOp.MIN``, and BACKWARD reductions, which
         reassociate by contract. ``assert_reduction_ownership`` refuses the run unless the RESOLVED
         table binds ``collectives.row_parallel`` and ``collectives.tree_all_reduce`` to
         ``pik_tree`` -- the property is checked, not assumed. M4 adds ``collectives.tp_copy``
         (whose backward SUM is that same pik tree -- which is exactly why section 0 of M4-SPEC
         chose it over a NCCL all-reduce) and ``collectives.all_gather`` (byte movement, whose
         adjoint is pik's ``tree_reduce_scatter``) to the attributed set.
``ep``   Everything on it is ``all_to_all_single`` (a byte permutation) plus the int32 MIN admission
         vote. MIN over int32 is exactly order-invariant.
``ep_tp``The expert-tensor group at ETP>1; same argument as ``tp``, same bindings.

The counts are the ones the 35B recipe's readback already ran under
(``run_qwen35_35b_dapo_isoexec.sh``): tp 8, ep 16, ep_tp 16.
"""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
from typing import Any

#: The unified trainer's per-communicator channel ceilings, by MCore config key.
TRAINER_MAX_CTAS: dict[str, int] = {"tp": 8, "ep": 16, "ep_tp": 16}

#: The floor written beside every ceiling. 1 IS NCCL's own default, so this pins nothing -- it is
#: written because ``nccl_incumbent_readback`` compares the RETAINED ``ncclConfig_t`` against the
#: requested row field by field, and a field the YAML omits reads back as NCCL's sentinel, which the
#: readback cannot tell from a value that was silently dropped. Writing the default makes the
#: readback able to say "this is exactly what was asked for".
TRAINER_MIN_CTAS = 1


def channel_plan(tp: int, ep: int, pp: int, dp: int) -> dict[str, dict[str, int]]:
    """The per-group ``max_ctas`` plan for this mesh, in MCore's own group names.

    A group of size 1 is dropped: MCore still creates the communicator, but a one-rank group has no
    transport to widen and an entry for it would put a number in the deployment digest that changes
    nothing. ``pp``/``dp`` are read for that decision and carry no entry of their own -- the DP
    communicator's traffic is mcore's own gradient reduce-scatter, whose channel count is mcore's
    call and not a bitwise question this module may answer.
    """
    for name, size in (("tp", tp), ("ep", ep), ("pp", pp), ("dp", dp)):
        if size < 1:
            raise ValueError(f"{name} size must be >= 1, got {size}")
    plan: dict[str, dict[str, int]] = {}
    if tp > 1:
        plan["tp"] = {"min_ctas": TRAINER_MIN_CTAS, "max_ctas": TRAINER_MAX_CTAS["tp"]}
    if ep > 1:
        plan["ep"] = {"min_ctas": TRAINER_MIN_CTAS, "max_ctas": TRAINER_MAX_CTAS["ep"]}
        if tp > 1:
            plan["ep_tp"] = {"min_ctas": TRAINER_MIN_CTAS, "max_ctas": TRAINER_MAX_CTAS["ep_tp"]}
    return plan


def plan_digest(plan: dict[str, dict[str, int]]) -> str:
    """One realized plan as a stable string, for the log line and the readback."""
    return json.dumps(plan, sort_keys=True, separators=(",", ":"))


def policy_digest() -> str:
    """The CEILING TABLE as a stable string -- the deployment identity's constant.

    Deliberately NOT the realized plan. A contract is built per model, not per mesh, and the realized
    plan is a function of the mesh (a TP=1 process widens nothing, a TP=8/EP=8 one widens three
    groups); putting it in the identity would make one model need one manifest per topology, and the
    mesh is already stated in the contract's topology claims. What the identity fixes is the POLICY:
    channels are configured per communicator, with these ceilings, and nothing is pinned
    process-wide. That the policy was actually REALIZED on this run's communicators is a different
    claim, checked where it can be -- ``nccl_incumbent_readback.census_original_tp_ep`` reads the
    retained ``ncclConfig_t`` back off the groups MCore built and refuses a mismatch.
    """
    return plan_digest({k: {"min_ctas": TRAINER_MIN_CTAS, "max_ctas": v} for k, v in TRAINER_MAX_CTAS.items()})


def write_channel_yaml(plan: dict[str, dict[str, int]], path: str | os.PathLike[str]) -> str:
    """Write ``plan`` as the YAML MCore's ``initialize_model_parallel`` reads, atomically.

    Atomically because every rank of a node writes the SAME path in a colocated launch: a reader
    must never observe a half-written file, and two identical writes must be indistinguishable.
    """
    import yaml

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump({k: dict(v) for k, v in plan.items()}, sort_keys=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(body)
        os.replace(tmp, p)
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise
    return str(p)


def nccl_options(max_ctas: int) -> Any:
    """``ProcessGroupNCCL.Options`` carrying this channel ceiling, for a group built by hand.

    The gates and the smoke workers build their own process group with ``init_process_group`` /
    ``init_device_mesh`` rather than through MCore, so they cannot go through the YAML; this is the
    same ``ncclConfig_t`` field by the torch API (``opts.config.max_ctas``). ``min_ctas`` is left at
    NCCL's default: the plan is a CEILING, and pinning a floor is the thing being removed.
    """
    if max_ctas < 1:
        raise ValueError(f"max_ctas must be >= 1, got {max_ctas}")
    from torch.distributed import ProcessGroupNCCL

    opts = ProcessGroupNCCL.Options()
    opts.config.max_ctas = int(max_ctas)
    return opts


def declare_and_options(*, tp: int, ep: int = 1, pp: int = 1, dp: int = 1) -> Any:
    """For a group a GATE or a smoke worker builds by hand: declare the identity, return the Options.

    The two halves have to happen together. ``declare_per_communicator`` is what makes
    ``nccl_identity.effective_identity()`` report ``per_communicator`` instead of ``unpinned`` --
    the process environment is identical between the two, and the contract's trainer entry names the
    former, so a process that applies the options without declaring them fails the fingerprint check
    it should pass. Returns ``None`` at TP=1, where there is no group to widen.
    """
    from .nccl_identity import declare_per_communicator

    plan = channel_plan(tp=tp, ep=ep, pp=pp, dp=dp)
    declare_per_communicator(plan)
    if "tp" not in plan:
        return None
    return nccl_options(plan["tp"]["max_ctas"])


__all__ = [
    "TRAINER_MAX_CTAS",
    "TRAINER_MIN_CTAS",
    "policy_digest",
    "channel_plan",
    "declare_and_options",
    "nccl_options",
    "plan_digest",
    "write_channel_yaml",
]
