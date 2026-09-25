"""Check 3 -- the toolchain fingerprint, and the ONLY module in ``checks/`` that reads environment.

Two processes on the same commit, the same config and the same op table still run different float
code if one has a different triton, or if one has ``VLLM_BATCH_INVARIANT=1`` and the other does not.
A triton-JIT kernel under one impl id is a different kernel under a different triton; a process-wide
switch that selects a kernel is part of the composition even though it appears in no table.

So this module reports environment rather than acting on it. Nothing here branches on a switch: it
reads the declared list, puts the values in the message, and :func:`check_toolchain` compares the
the mandatory numerics keys. Host-only switches (SGLang's deterministic mapping) are asserted locally
at install by ``runtimes/sglang/install.install_refusals`` and carried here only for the receipt.

Version discovery reports ``"unavailable"`` when a component cannot be queried. GPU deployments
require the pinned-wheel manifest. Numerics switches include their declared code defaults when
no environment override is present.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import os
from typing import Any, Mapping

from ..core import flags as _flags
from ..core.arch import detect_arch
from ..ops import _dispatch
from . import Refusal

UNAVAILABLE = "unavailable"
_PINNED_WHEELS_MANIFEST = "wheels.txt"
_RMSNORM_CUTLASS_VERSION = "4.5.2"


#: The norm impl ids whose arithmetic is ``torch.nn.functional.rms_norm``, i.e. the ones CUTLASS's
#: vendored quack reduction actually computes. ``ops/norms/eager.py`` states them.
EAGER_NORM_IMPLS = frozenset({"eager_torch_rms", "eager_zero_centered", "eager"})


def _selects_an_eager_norm(cfg) -> bool | None:
    """Does this model bind an eager (``F.rms_norm``) norm anywhere? ``None`` when unknowable.

    ``None`` is not ``False``: a caller that cannot answer must keep the requirement, because the
    cost of guessing wrong is a silent rounding difference, not a crash.
    """
    if cfg is None:
        return None
    try:
        from ..tests.incumbent.trainer_table import trainer_op_table

        table = trainer_op_table(cfg)
        return any(table[op].impl_id in EAGER_NORM_IMPLS
                   for op in table.op_ids() if op.startswith("norms"))
    except BaseException:  # noqa: BLE001 -- an unanswerable question keeps the requirement
        return None


def require_native_rmsnorm_toolchain(cfg=None) -> None:
    """Keep the eager RMSNorm oracle on the compiler its fused twin was certified against.

    CUTLASS 4.6.2 changes PyTorch's vendored quack reduction rounding at width
    128. Equal versions on both peers cannot detect this: the engine's Triton
    twin still implements the 4.5.2 reduction. Refuse before installing kernels.

    SCOPED TO DEPLOYMENTS THAT ACTUALLY RUN IT. The requirement is about ``F.rms_norm``, so a model
    whose every norm site resolves to a fused sm90 recipe never executes the reduction this pins --
    Qwen3.5-35B-A3B binds ``sm90_rms_v1``, ``sm90_qk_norm_rope_v1`` and ``sm90_gated_v1`` at all five
    of its norm sites. Refusing that deployment blocks a run over a library it does not call, which
    is what an unconditional check did: SkyRL pins ``nvidia-cutlass-dsl==4.6.2`` for an unrelated
    megatron/flash-attn import, and a production run died on it four minutes in.

    It is scoping, NOT relaxing. ``cfg=None`` keeps the requirement, an unanswerable resolution keeps
    it, and any model that binds an eager norm at any site keeps it -- the width the sm90 recipe
    cannot serve is exactly the width that falls back to the reduction in question.
    """
    if _selects_an_eager_norm(cfg) is False:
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

#: NCCL constants are process-wide and select a reduction schedule, but they are reported inside the
#: ``nccl`` sub-map beside the per-communicator channel caps rather than as flat switches, so a
#: reader sees one NCCL story in one place.
NCCL_ENV = ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS")

#: Every environment variable read on a numerics path, COMPARED for equality between the two sides.
#:
#: Not a literal any more. ``core/flags.NUMERICS_SWITCHES`` is derived from the READS -- a CPU test
#: walks the AST of ``ops/`` and ``runtimes/`` and fails when a key appears in neither that tuple nor
#: ``SIDE_LOCAL_SWITCHES`` -- so this list cannot drift behind a new knob the way a hand-kept literal
#: did. The previous 20-name literal covered the flags ``core/flags.FLAGS`` happened to declare; it
#: missed the vendored FLA's own switches (``FLA_USE_TMA``, ``FLA_TRIL_PRECISION``,
#: ``USE_DEFAULT_FLA_NORM``, ``GDN_RECOMPUTE_SUPPRESS_LEVEL``), every MoE tiling knob, and every pik
#: transport knob -- 83 keys in total, each of which selects a kernel or a schedule.
PROCESS_SWITCHES: tuple[str, ...] = tuple(_flags.NUMERICS_SWITCHES)

#: Reported so the receipt is complete, never compared -- each with the reason it cannot be (a
#: filesystem location, a logging level, an engine posture the trainer has no counterpart for).
SIDE_LOCAL_SWITCHES: Mapping[str, str] = dict(_flags.SIDE_LOCAL_SWITCHES)

#: SGLang ``ServerArgs`` fields that select kernels. Host-only: they are asserted locally by
#: ``runtimes/sglang/install.install_refusals`` and ride the message as receipt material.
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
    """``torch._native``'s REGISTERED override set, plus the DSL backends that made it possible.

    The hole this closes, verbatim from the field. The SGLang venv lacked
    ``nvidia_cutlass_dsl_libs_cu13``, so ``import cutlass`` failed inside torch and
    ``register_rmsnorm_overrides`` never ran; ``F.rms_norm`` then resolved to a different kernel than
    in the trainer's venv and differed by one bf16 ULP on 1 of 16384 elements. Every fingerprint this
    repository had -- torch version, triton version, cuda, wheels, arch, the op table itself -- was
    IDENTICAL across the two processes. Nothing in the tree could see it, and the gate that caught it
    caught a downstream logprob difference on one input.

    So the override set is a first-class toolchain fact: which aten ops this build of torch has had
    replaced, and by which DSL backends. Names only -- the callables are all one router closure and
    their identity says nothing -- plus each available DSL's version, because a cutedsl bump changes
    the generated kernel under an unchanged name.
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
    """Which override library owns ``aten::mm`` / ``aten::_log_softmax`` in THIS process.

    An engine's batch-invariant mode registers dispatcher overrides that SHADOW a table binding: the
    op table says one kernel and the dispatcher runs another. The table cannot see that, so the
    identity of the override library is a toolchain fact (design 00 section 2.9).

    **Evidence before declaration** (M7-S4). SGLang's half used to be inferred from
    ``server_args.enable_deterministic_inference``, which is a statement about the *deployment*, not
    about the process: the SGLang host runs deterministic mode AND refuses SGLang's own aten library
    (``runtimes/sglang/install.refuse_sglang_batch_invariant_library``) precisely so the pinned trainer
    kernels keep ``aten::mm``. The declared answer was therefore wrong for the one host that sets the
    flag, and was only masked by the vLLM branch answering first. So the live library is asked first,
    and the declaration is used only where there is no library to ask -- a process that never imported
    sglang, which is every trainer and every CPU test.

    Both-on is reported as a compound rather than collapsed to one name: two libraries registering
    ``aten::mm`` on the same dispatch key is exactly the silent-shadowing failure this field exists to
    catch, and a peer reporting either single name will refuse against it.
    """
    vllm_on = False
    try:
        from ..ops.mm.mm_runtime_seam import runtime_batch_invariant_mode_on

        vllm_on = bool(runtime_batch_invariant_mode_on())
    except Exception:  # noqa: BLE001 -- no vLLM in this process
        pass
    sglang_live = None
    try:
        from ..runtimes.sglang.install import sglang_batch_invariant_library_live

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
    """SGLang's kernel-selecting ``ServerArgs`` fields, read by NAME so the lint can pin them.

    A dict literal rather than a loop over :data:`SGLANG_SWITCHES` with a defaulted ``getattr``: the
    loop read could not fail, so a field SGLang renamed would have kept reporting ``None`` on both
    sides and compared equal forever. ``checks/tests/test_toolchain_cpu.py`` asserts the keys here
    are exactly ``SGLANG_SWITCHES``, and ``checks/lint.py``'s refusal-field rule asserts every one of
    them exists on the pinned ``ServerArgs``.
    """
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
    """The process-wide switch set: env switches, the NCCL pin set, the aten-override owner.

    ``nccl_channels`` is THE M4 SEAM: the per-communicator ``{group: max_ctas}`` map the Megatron
    host derives from its ``Placement`` (M4 section 6 makes channels per-communicator instead of
    process-wide). Until M4 lands the caller passes ``None`` and the map is empty, which is equal on
    both sides and says only what it knows.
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
    """The toolchain half of the handshake message.

    ``host`` names the framework this process is (``megatron``, ``vllm``, ``sglang``, ``fsdp2``,
    ``eager``) and decides only whether the SGLang sub-map is present -- there is no per-host
    numerics here, and peer indifference is the point of the message.
    """
    out: dict[str, Any] = _versions()
    out["wheels"] = _pinned_wheels_manifest_sha()
    out["arch"] = detect_arch()
    if out["arch"].startswith("sm") and out["wheels"] == UNAVAILABLE:
        raise Refusal("toolchain.wheels: GPU host requires pinned-wheels/wheels.txt; provenance is unavailable")
    out["native_overrides"] = native_overrides()
    out["engine_switches"] = engine_switches(host=host, server_args=server_args, nccl_channels=nccl_channels)
    return out


#: Fields compared for equality when both sides report them.
COMPARED = ("torch", "triton", "cuda", "nccl", "wheels", "arch", "native_overrides")

#: ``engine_switches`` keys that are CARRIED for the receipt and never compared, with the reason.
#:
#: ``side_local`` is the sub-map of :data:`SIDE_LOCAL_SWITCHES` -- cache paths, logging levels, the
#: engine posture the trainer has no counterpart for. Each entry carries its reason in
#: ``core/flags.SIDE_LOCAL_SWITCHES``; the map rides the message so a diff is READABLE without being
#: a refusal.
#:
#: ``nccl`` is the whole NCCL story of a process: the three process-wide constants and the
#: per-communicator ``max_ctas`` plan. The two sides of a live deployment deliberately run DIFFERENT
#: ones -- the Megatron trainer configures channels per communicator (M4: tp 8, ep 16, nothing pinned
#: process-wide) while the vLLM engine runs the process-wide ``engine_cap16`` -- and both are green.
#: What NCCL's channel count selects is TRANSPORT, and every collective whose reduction ORDER is
#: contracted is bound to ``collectives.*:pik_tree``, a fixed leaf tree that evaluates identically on
#: any channel count (M4 measured the forward bit-identical across the change). The binding IS
#: compared: it is in the execution digest. Comparing the channel plan would refuse every production
#: pair for a difference that moves no bits, which is a bug in the check and not a finding.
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
    """Refuse on the FIRST toolchain field the two sides disagree about.

    Compare versions, wheel provenance, architecture and native overrides, then require every
    numerics switch on both sides. Only the explicitly named host-local maps in ``NOT_COMPARED``
    may differ or be absent; a sender cannot hide a numerics setting by omitting its key.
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
