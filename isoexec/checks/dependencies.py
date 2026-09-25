"""What IsoExec needs from the libraries under it, stated as RANGES and checked at startup.

WHY A RANGE AND NOT A PIN. IsoExec is one numerical model placed in someone else's training
system, and verl, slime and SkyRL each pin their own torch, NCCL and engine. A dependency stated as
an equality is a statement about the environment IsoExec happened to be built in, and every host
that pins something else is refused for a difference that may not touch a single bit. The cost of
that is not theoretical: ``nccl_channels.py`` required NCCL 23007 exactly, and SkyRL's pinned
``torch==2.13.0`` ships 22907, whose ``ncclConfig_t`` prefix is byte-identical -- a production run
died four minutes into vLLM worker startup over a difference that changes nothing.

So each entry below says what IsoExec USES the library for, which versions were MEASURED, and which
are ACCEPTED. Widening ``accepted`` is a human act: read the release's headers or changelog for the
surface named in ``uses``, confirm it is unchanged, and record it here. Widening it because a run
failed is the mistake this module exists to prevent.

VERIFIED IS NOT ACCEPTED. ``verified`` is where the test gate has actually run. ``accepted`` is
where IsoExec will consent to run. They differ today -- the gate runs in a torch 2.14 venv while
SkyRL runs torch 2.13 -- and :func:`survey` reports the gap rather than hiding it, because a claim
of bitwise agreement is only as good as the environment it was measured in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import Refusal


@dataclass(frozen=True)
class Dependency:
    """One library IsoExec's numerics rest on."""

    name: str
    #: The surface IsoExec touches. This is what a human re-reads when widening the range.
    uses: str
    #: Inclusive bounds IsoExec consents to run on, as comparable tuples.
    accepted: tuple[tuple[int, ...], tuple[int, ...]]
    #: Where the test gate has actually been run. A subset of ``accepted``, often a single point.
    verified: tuple[tuple[int, ...], ...]
    #: Reads the running version, or returns None when the library is absent.
    read: Callable[[], tuple[int, ...] | None]
    #: True when IsoExec cannot run at all without it.
    required: bool = True
    #: What a mismatch costs, which decides whether a RANGE is admissible at all.
    #:
    #: ``"abi"`` -- the library's SHAPE is what IsoExec touches (a struct layout, a symbol). Versions
    #: sharing that shape are interchangeable, so a range is correct and a pin is overreach.
    #:
    #: When set, the module that enforces this one with knowledge a static table does not have --
    #: typically which impls a MODEL actually binds. ``check`` then reports and does not raise,
    #: because refusing here would refuse deployments that never call the library.
    enforced_by: str | None = None
    #: ``"numerics"`` -- the library COMPUTES something IsoExec's bits depend on. A range is never
    #: correct here: two releases that differ by one rounding step are not interchangeable, and the
    #: peers cannot detect it between themselves because both report the same impl id. Widening a
    #: numerics entry is the manufactured-agreement failure this system exists to refuse.
    kind: str = "abi"


def _torch_version() -> tuple[int, ...] | None:
    try:
        import torch
    except ImportError:
        return None
    return tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2] if p.isdigit())


def _nccl_version() -> tuple[int, ...] | None:
    try:
        import torch

        # (major, minor) only: the CONFIG LAYOUT is what matters here and it is versioned by the
        # struct tag (ncclConfig_v21700 / _v22800 / _v23000), which never moves within a minor.
        # Comparing the full triple against a two-tuple bound also silently fails -- (2,30,7) sorts
        # ABOVE (2,30) because it is longer, which reads as "outside the range" for the very
        # version the range was written for.
        return tuple(torch.cuda.nccl.version())[:2]
    except BaseException:  # noqa: BLE001 -- absent CUDA is a legitimate answer here
        return None


def _patch_version(module: str, *, distribution: str | None = None) -> Callable[[], tuple[int, ...] | None]:
    """Version to PATCH granularity, read from installed metadata rather than an import.

    A numerics pin cannot round to (major, minor): 4.5.2 and 4.5.9 are different reductions. Reading
    the distribution also avoids importing a heavy DSL just to learn its version.
    """

    def read() -> tuple[int, ...] | None:
        from importlib import metadata

        try:
            raw = metadata.version(distribution or module)
        except BaseException:  # noqa: BLE001
            return None
        parts = raw.split("+")[0].split(".")[:3]
        return tuple(int(p) for p in parts if p.isdigit()) or None

    return read


def _importable(module: str) -> bool:
    """Can this module be imported? Some dependencies are a PRESENCE question, not a version one."""
    from importlib.util import find_spec

    try:
        return find_spec(module) is not None
    except BaseException:  # noqa: BLE001
        return False


def _module_version(module: str) -> Callable[[], tuple[int, ...] | None]:
    def read() -> tuple[int, ...] | None:
        try:
            mod = __import__(module)
        except BaseException:  # noqa: BLE001
            return None
        raw = getattr(mod, "__version__", "")
        parts = raw.split("+")[0].split(".")[:2]
        return tuple(int(p) for p in parts if p.isdigit()) or None

    return read


#: The libraries whose behaviour reaches IsoExec's numbers. Ordered by how badly a mismatch bites.
DEPENDENCIES: tuple[Dependency, ...] = (
    Dependency(
        name="nccl",
        uses="ncclConfig_t's first seven fields (through maxCTAs), written by "
             "runtimes/vllm/nccl_channels.py to bound channels per communicator",
        accepted=((2, 26), (2, 30)),
        verified=((2, 29), (2, 30)),
        read=_nccl_version,
    ),
    Dependency(
        name="torch",
        uses="aten op semantics, the cuBLAS workspace, and the autograd graph the trainer's "
             "reductions ride on",
        accepted=((2, 13), (2, 14)),
        verified=((2, 14),),
        read=_torch_version,
    ),
    Dependency(
        name="vllm",
        uses="the engine surface: sampler hooks, model loader, attention backend. The SYMBOLS are "
             "checked separately and more precisely by runtimes/vllm/compat.py",
        accepted=((0, 22), (0, 28)),
        verified=((0, 22), (0, 28)),
        read=_module_version("vllm"),
        required=False,
    ),
    Dependency(
        name="nvidia-cutlass-dsl",
        uses="the reduction behind torch.nn.functional.rms_norm, which ops/norms/eager.py binds as "
             "the trainer's RMSNorm oracle (checks/toolchain.py::require_native_rmsnorm_toolchain)",
        # EXACT, at patch granularity, and it must stay exact. 4.6.2 changes the vendored quack
        # reduction's rounding at width 128 while the engine's Triton twin still implements 4.5.2's.
        # Two peers both on 4.6.2 agree on every id and every fingerprint and still compute
        # different rows -- the one failure the handshake cannot see.
        accepted=((4, 5, 2), (4, 5, 2)),
        verified=((4, 5, 2),),
        read=_patch_version("nvidia_cutlass_dsl", distribution="nvidia-cutlass-dsl"),
        required=False,
        kind="numerics",
        # Enforced where the MODEL is known. Whether this reduction runs at all is a property of the
        # norm impls a model binds, which a static table cannot see: Qwen3.5-35B-A3B binds a fused
        # sm90 recipe at all five norm sites and never reaches F.rms_norm, while a model with a width
        # the recipe cannot serve does reach it. Refusing here would block the first for the second.
        enforced_by="checks/toolchain.py::require_native_rmsnorm_toolchain",
    ),
    Dependency(
        name="flash_attn_interface",
        uses="torch.nn.attention.activate_flash_attention_impl(FLASH_ATTENTION_3), which the TRAINER "
             "must switch on because it builds no vLLM engine and would otherwise dispatch varlen_attn "
             "to a different kernel than the engine (ops/attention/megatron_varlen_attn.py)",
        # Presence, not version: what matters is that FA3's module is importable so torch can
        # activate the impl the engine's varlen backend already uses. Absent, the trainer's attention
        # is ~1 ULP per layer off the engine's in bf16 -- a residual, not a crash, which is why this
        # is checked rather than left to surface as a number nobody trusts.
        # A PRESENCE question expressed in the same shape: present reads as (0,), absent as None,
        # so `required=True` turns absence into the refusal and the degenerate range keeps the
        # numerics rule honest -- there is no range of versions here to be wrong about.
        accepted=((0,), (0,)),
        verified=((0,),),
        read=lambda: (0,) if _importable("flash_attn_interface") else None,
        required=True,
        kind="numerics",
    ),
    Dependency(
        name="triton",
        uses="the sm90 kernels' JIT; its codegen decides the bits those kernels produce",
        accepted=((3, 7), (3, 7)),
        verified=((3, 7),),
        read=_module_version("triton"),
        required=False,
    ),
)


def _refuse_range_on_numerics() -> None:
    """A ``numerics`` dependency declared as a range is a bug in this table, not a deployment error."""
    for dep in DEPENDENCIES:
        if dep.kind == "numerics" and dep.accepted[0] != dep.accepted[1]:
            raise Refusal(
                f"dependencies.{dep.name}: declared kind='numerics' with a RANGE "
                f"{dep.accepted}. A library IsoExec's bits depend on is interchangeable across "
                f"exactly zero versions; state one, or justify the kind."
            )


def survey() -> list[dict]:
    """Every dependency's running version beside what is accepted and verified. Never raises."""
    _refuse_range_on_numerics()
    rows = []
    for dep in DEPENDENCIES:
        found = dep.read()
        low, high = dep.accepted
        rows.append({
            "name": dep.name,
            "found": found,
            "accepted": dep.accepted,
            "verified": dep.verified,
            "in_accepted": found is not None and low <= found <= high,
            "in_verified": found in dep.verified,
            "required": dep.required,
        })
    return rows


def check(*, host: str = "") -> list[dict]:
    """Refuse a dependency outside its accepted range, BEFORE a host spends minutes starting up.

    The refusal names the surface, not just the number, because a deployment that pins torch cannot
    act on "requires 2.14"; it can act on knowing which behaviour IsoExec relies on.
    """
    rows = survey()
    where = f" ({host})" if host else ""
    for row, dep in zip(rows, DEPENDENCIES):
        if row["found"] is None:
            if dep.required:
                raise Refusal(f"dependency.{dep.name}: not importable{where}, and IsoExec needs it for {dep.uses}")
            continue
        if not row["in_accepted"] and dep.enforced_by:
            print(
                f"[ISOEXEC-DEPENDENCIES] {dep.name}={_fmt(row['found'])} is outside "
                f"{_fmt(dep.accepted[0])}..{_fmt(dep.accepted[1])}; not refused here because "
                f"{dep.enforced_by} decides it from the model's own impls. IsoExec uses {dep.uses}.",
                flush=True,
            )
            continue
        if not row["in_accepted"]:
            low, high = dep.accepted
            raise Refusal(
                f"dependency.{dep.name}: {_fmt(row['found'])} is outside the accepted range "
                f"{_fmt(low)}..{_fmt(high)}{where}. IsoExec uses {dep.uses}. Confirm that surface is "
                f"unchanged in this release, then widen DEPENDENCIES in checks/dependencies.py -- "
                f"widening it because a run failed is how a silent bit difference gets in."
            )
    return rows


def _fmt(version: tuple[int, ...]) -> str:
    return ".".join(str(p) for p in version)


def unverified(rows: list[dict] | None = None) -> list[str]:
    """Accepted-but-not-gate-verified dependencies: the gap a receipt should carry."""
    return [r["name"] for r in (rows if rows is not None else survey())
            if r["found"] is not None and r["in_accepted"] and not r["in_verified"]]


__all__ = ["DEPENDENCIES", "Dependency", "check", "survey", "unverified"]
