"""Fingerprint numerical dependencies, native overrides, and process switches for peer comparison.
Unavailable versions remain explicit; GPU admission requires the pinned-wheel manifest.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import os
from typing import Any, Mapping

from isoexec.core import flags as _flags
from isoexec.core.arch import detect_arch
from isoexec.ops import _dispatch
from isoexec.checks import Refusal

UNAVAILABLE = "unavailable"
_PINNED_WHEELS_MANIFEST = "wheels.txt"
_RMSNORM_CUTLASS_VERSION = "4.5.2"


# The norm impl ids whose arithmetic is ``torch.nn.functional.rms_norm``, i.e. the ones CUTLASS's
# vendored quack reduction actually computes. ``ops/norms/eager.py`` states them.
EAGER_NORM_IMPLS = frozenset({"eager_torch_rms", "eager_zero_centered", "eager"})


def _selects_an_eager_norm(records) -> bool | None:
    """Inspect actual import-light bindings before admitting model execution."""
    if records is None:
        return None
    return any(record.op.startswith("norms.") and record.impl in EAGER_NORM_IMPLS for record in records)


def require_native_rmsnorm_toolchain(records=None) -> None:
    """Require the compiler used to qualify bound eager RMSNorm implementations. CUTLASS 4.6.2
    changes width-128 rounding relative to the 4.5.2 fused twin; unknown bindings retain the
    requirement.
    """
    if _selects_an_eager_norm(records) is False:
        return
    package = "nvidia-cutlass-dsl"
    try:
        actual = metadata.version(package)
    except metadata.PackageNotFoundError:
        actual = UNAVAILABLE
    if actual != _RMSNORM_CUTLASS_VERSION:
        raise Refusal(
            f"toolchain.native_overrides.dsls.cutedsl: {package}={actual}; "
            f"the RMSNorm eager/fused pair requires {_RMSNORM_CUTLASS_VERSION}"
        )

# Report NCCL switches alongside per-communicator channel caps.
NCCL_ENV = ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS")

# Compared numerical switches; AST checks require every relevant environment read to be
# classified.
PROCESS_SWITCHES: tuple[str, ...] = tuple(_flags.NUMERICS_SWITCHES)

# Reported so the receipt is complete, never compared -- each with the reason it cannot be (a
# filesystem location, a logging level, an engine posture the trainer has no counterpart for).
SIDE_LOCAL_SWITCHES: Mapping[str, str] = dict(_flags.SIDE_LOCAL_SWITCHES)

# SGLang ``ServerArgs`` fields that select kernels. Host-only: they are asserted locally by
# ``runtimes/sglang/install.install_refusals`` and ride the message as receipt material.
SGLANG_SWITCHES = (
    "enable_deterministic_inference",
    "rl_on_policy_target",
    "sampling_backend",
    "moe_runner_backend",
    "bf16_gemm_backend",
)


def _pinned_wheels_manifest_sha() -> str:
    """sha256 of ``pinned-wheels/wheels.txt`` -- the binaries IsoExec resolves -- found by walking up.

    Returns ``unavailable`` if absent; GPU fingerprint construction refuses that state.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        candidate = os.path.join(here, "pinned-wheels", _PINNED_WHEELS_MANIFEST)
        if os.path.isfile(candidate):
            with open(candidate, "rb") as handle:
                return hashlib.sha256(handle.read()).hexdigest()
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return UNAVAILABLE


def _versions() -> dict[str, str]:
    """``{torch, triton, cuda, nccl}`` of this process."""
    out = {"torch": UNAVAILABLE, "triton": UNAVAILABLE, "cuda": UNAVAILABLE, "nccl": UNAVAILABLE}
    try:
        import torch

        out["torch"] = str(torch.__version__)
        if getattr(torch.version, "cuda", None):
            out["cuda"] = str(torch.version.cuda)
        try:
            nccl = torch.cuda.nccl.version()
            out["nccl"] = ".".join(str(x) for x in nccl) if isinstance(nccl, (tuple, list)) else str(nccl)
        except Exception:  # noqa: BLE001 -- CPU-only torch has no NCCL to report
            pass
    except Exception:  # noqa: BLE001 -- no torch, no fingerprint
        pass
    try:
        import triton

        out["triton"] = str(triton.__version__)
    except Exception:  # noqa: BLE001
        pass
    return out


def native_overrides() -> dict:
    """Report registered torch native overrides and DSL versions. Equal torch versions alone do not
    guarantee the same installed overrides.
    """
    out: dict[str, Any] = {"ops": UNAVAILABLE, "dsls": UNAVAILABLE}
    try:
        from torch._native import registry as _registry

        out["ops"] = sorted(str(key) for key in _registry.native_decomp_table(overrides_only=True))
    except Exception:  # noqa: BLE001 -- a torch without the native registry reports so, and compares unequal
        pass
    try:
        from torch._native.dsl_registry import dsl_registry as _dsls

        out["dsls"] = {str(name): str(_dsls.get_dsl_version(name)) for name in sorted(_dsls.list_available_dsls())}
    except Exception:  # noqa: BLE001
        pass
    return out


def aten_override_owner(*, server_args: Any = None) -> str:
    """Identify live libraries overriding aten::mm and aten::_log_softmax. Report simultaneous
    owners explicitly and use declarations only when no live library is available.
    """
    vllm_on = False
    try:
        from isoexec.ops.mm.mm_runtime_seam import runtime_batch_invariant_mode_on

        vllm_on = bool(runtime_batch_invariant_mode_on())
    except Exception:  # noqa: BLE001 -- no vLLM in this process
        pass
    sglang_live = None
    try:
        from isoexec.runtimes.sglang.install import sglang_batch_invariant_library_live

        sglang_live = sglang_batch_invariant_library_live()
    except Exception:  # noqa: BLE001 -- the host package is not importable here
        pass
    if sglang_live:
        return "vllm_batch_invariant+sglang_deterministic" if vllm_on else "sglang_deterministic"
    if vllm_on:
        return "vllm_batch_invariant"
    if sglang_live is None and server_args is not None and bool(server_args.enable_deterministic_inference):
        # No library to ask (sglang is not loaded in this process): report what the deployment says.
        return "sglang_deterministic"
    return "none"


def _sglang_switches(server_args: Any) -> dict:
    """Read kernel-selecting ServerArgs fields explicitly so field renames fail validation."""
    if server_args is None:
        return {name: None for name in SGLANG_SWITCHES}
    return {
        "enable_deterministic_inference": server_args.enable_deterministic_inference,
        "rl_on_policy_target": server_args.rl_on_policy_target,
        "sampling_backend": server_args.sampling_backend,
        "moe_runner_backend": server_args.moe_runner_backend,
        "bf16_gemm_backend": server_args.bf16_gemm_backend,
    }


def engine_switches(
    *,
    host: str,
    server_args: Any = None,
    nccl_channels: Mapping[str, int] | None = None,
) -> dict:
    """Collect numerical environment settings, communicator channel limits, and live aten-override
    ownership.
    """
    out: dict[str, Any] = {name: os.environ.get(name, _flags.get(name).default) for name in PROCESS_SWITCHES}
    out["side_local"] = {name: os.environ.get(name) for name in sorted(SIDE_LOCAL_SWITCHES)}
    out["nccl"] = {
        **{name: os.environ.get(name) for name in NCCL_ENV},
        "per_communicator": {str(k): int(v) for k, v in sorted((nccl_channels or {}).items())},
    }
    out["aten_overrides"] = aten_override_owner(server_args=server_args)
    # Which kernel package each op family RESOLVED to. Compared, and the only thing that can refuse a
    # pair whose `gdn` / `conv` selections differ: those impl ids do not move when their kernels do.
    out["arch_impls"] = _dispatch.resolved()
    if host == "sglang":
        out["sglang"] = _sglang_switches(server_args)
    return out


def toolchain_fingerprint(
    *,
    host: str,
    server_args: Any = None,
    nccl_channels: Mapping[str, int] | None = None,
) -> dict:
    """Build the toolchain handshake record, including host-specific switch metadata."""
    out: dict[str, Any] = _versions()
    out["wheels"] = _pinned_wheels_manifest_sha()
    out["arch"] = detect_arch()
    if out["arch"].startswith("sm") and out["wheels"] == UNAVAILABLE:
        raise Refusal("toolchain.wheels: GPU host requires pinned-wheels/wheels.txt; provenance is unavailable")
    out["native_overrides"] = native_overrides()
    out["engine_switches"] = engine_switches(host=host, server_args=server_args, nccl_channels=nccl_channels)
    return out


# Fields compared for equality when both sides report them.
COMPARED = ("torch", "triton", "cuda", "nccl", "wheels", "arch", "native_overrides")

# Report side-local settings and NCCL transport plans without comparing them. Fixed-order
# collective implementations remain part of the execution digest.
NOT_COMPARED = ("nccl", "side_local", "sglang")


def _override_diff(ours: Any, theirs: Any) -> str:
    """Which aten overrides one side has and the other does not -- the diagnosis, not the two lists.

    An override present on one side only is the SGLang venv's missing ``cutedsl`` library exactly:
    the message has to name the op, because that is the kernel whose rounding schedule differs.
    """
    if not isinstance(ours, Mapping) or not isinstance(theirs, Mapping):
        return f"local={ours!r} peer={theirs!r}"
    mine, yours = ours.get("ops"), theirs.get("ops")
    parts = []
    if isinstance(mine, list) and isinstance(yours, list):
        only_local = sorted(set(mine) - set(yours))
        only_peer = sorted(set(yours) - set(mine))
        if only_local:
            parts.append(f"overridden here only: {only_local}")
        if only_peer:
            parts.append(f"overridden on the peer only: {only_peer}")
    elif mine != yours:
        parts.append(f"ops local={mine!r} peer={yours!r}")
    if ours.get("dsls") != theirs.get("dsls"):
        parts.append(f"dsl backends local={ours.get('dsls')!r} peer={theirs.get('dsls')!r}")
    return "; ".join(parts) or f"local={ours!r} peer={theirs!r}"


def check_toolchain(local: Mapping[str, Any], peer: Mapping[str, Any]) -> None:
    """Compare versions, wheel provenance, architecture, overrides, and mandatory numerical
    switches. Only named host-local fields may differ or be absent.
    """
    for field in COMPARED:
        if field not in local or field not in peer:
            raise Refusal(f"toolchain.{field}: missing required fingerprint field")
        ours, theirs = local[field], peer[field]
        if ours == theirs:
            continue
        if field == "native_overrides":
            raise Refusal(f"toolchain.native_overrides: {_override_diff(ours, theirs)}")
        raise Refusal(f"toolchain.{field}: local={ours!r} peer={theirs!r}")
    ours_sw = dict(local.get("engine_switches") or {})
    theirs_sw = dict(peer.get("engine_switches") or {})
    for key in PROCESS_SWITCHES:
        if key not in ours_sw or key not in theirs_sw:
            raise Refusal(f"toolchain.engine_switches.{key}: missing required numerics switch")
    for key in sorted((set(ours_sw) | set(theirs_sw)) - set(NOT_COMPARED)):
        if key not in ours_sw or key not in theirs_sw:
            raise Refusal(f"toolchain.engine_switches.{key}: unclassified one-sided switch")
        if ours_sw[key] != theirs_sw[key]:
            raise Refusal(f"toolchain.engine_switches.{key}: local={ours_sw[key]!r} peer={theirs_sw[key]!r}")


__all__ = [
    "COMPARED",
    "NOT_COMPARED",
    "NCCL_ENV",
    "PROCESS_SWITCHES",
    "SGLANG_SWITCHES",
    "SIDE_LOCAL_SWITCHES",
    "UNAVAILABLE",
    "aten_override_owner",
    "check_toolchain",
    "engine_switches",
    "native_overrides",
    "toolchain_fingerprint",
]
