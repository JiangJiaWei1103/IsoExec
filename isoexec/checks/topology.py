"""Validate parallel placements against the tested topology envelope."""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

from ..core.arch import detect_arch
from . import Refusal

HOSTS = ("megatron", "vllm", "sglang", "fsdp", "fsdp2", "eager")


class Topology(NamedTuple):
    """One process's resolved parallelism. ``dp`` is carried for the receipt and never admitted on."""

    host: str
    arch: str
    tp: int
    ep: int
    etp: int
    pp: int
    cp: int
    dp: int
    #: Qualify the sequence-sharded layout separately from replicated TP execution.
    sp: bool = False

    @property
    def envelope(self) -> tuple:
        """The tuple ``ADMITTED`` is keyed by: everything but ``dp`` (and ``sp``, judged separately)."""
        return (self.host, self.arch, self.tp, self.ep, self.etp, self.pp, self.cp)

    def as_dict(self) -> dict:
        """The ``topology`` block of the handshake message."""
        return dict(self._asdict())


def _rows(host: str, arch: str, tps, *, ep: int = 1, etp: int = 1, pp: int = 1, cp: int = 1):
    return tuple((host, arch, tp, ep, etp, pp, cp) for tp in tps)


def _etp_rows(host: str, arch: str, tps):
    """The same rows with `etp == tp` -- what a `Placement` reports at EP=1."""
    return tuple((host, arch, tp, 1, tp, 1, 1) for tp in tps)


#: Trainer hosts inherit numerical qualification through their eager-reference equivalence checks.
_EAGER_SWEEP = ("gate_tensor_parallel.py --tps 1,2,4,8", "gate_ep.py")

#: Admit only placements backed by the recorded topology checks.
_EVIDENCE = "qualification:psc-bridges2/2026-09-17-parallelism"
_CAMPAIGN_PROOFS: Mapping[tuple, tuple[str, ...]] = {
    # trainer PP=2 at TP=1 (C12-a01: the pipeline trainer behind a non-colocated TP=2 engine)
    ("megatron", "sm90", 1, 1, 1, 2, 1): (f"{_EVIDENCE}/C12",),
    # trainer TP=2 x EP=2, expert TP 1, WITHOUT sequence parallelism (T10-a01)
    ("megatron", "sm90", 2, 2, 1, 1, 1): (f"{_EVIDENCE}/T10",),
    # trainer CP=2 alone (T06-a01)
    ("megatron", "sm90", 1, 1, 1, 1, 2): (f"{_EVIDENCE}/T06",),
    # trainer PP=2 x CP=2 at TP=1 (C7-a01, 384 rows x V=151680)
    ("megatron", "sm90", 1, 1, 1, 2, 2): (f"{_EVIDENCE}/C7",),
    # engine PP=2 alone (I05-a01)
    ("vllm", "sm90", 1, 1, 1, 2, 1): (f"{_EVIDENCE}/I05",),
    # engine TP=2 x PP=2 (C5-a02 and C7-a01)
    ("vllm", "sm90", 2, 1, 1, 2, 1): (f"{_EVIDENCE}/C5", f"{_EVIDENCE}/C7"),
    # Qualified engine EP uses host-owned dispatch across engine DP ranks.
    ("vllm", "sm90", 1, 2, 1, 1, 1): (f"{_EVIDENCE}/I06", f"{_EVIDENCE}/C17"),
    # the same at TP=2: TP=2 x DP=2 x EP=4, owners DP-major / TP-minor (C16-a02, colocated)
    ("vllm", "sm90", 2, 4, 1, 1, 1): (f"{_EVIDENCE}/C16",),
}
#: Record SP qualification separately, including equivalent expert-TP spellings.
TOPOLOGY_PROOFS_SP: Mapping[tuple, tuple[str, ...]] = {
    # vLLM TP=2 + IsoExec eager norm-SP (O-ISP2-a02): padded prefill and
    # singleton decode on both ranks at both acknowledged weight versions.
    ("vllm", "sm90", 2, 1, 1, 1, 1): (f"{_EVIDENCE}/O-ISP2",),
    # TP=4 + SP (B-A-a01: the RELEASED MiMo-7B-RL, 512 rows x V=151680, engine TP=4)
    ("megatron", "sm90", 4, 1, 4, 1, 1): (f"{_EVIDENCE}/B-A",),
    ("megatron", "sm90", 4, 1, 1, 1, 1): (f"{_EVIDENCE}/B-A",),
    # TP=2 + SP alone (C17-a01: the TP=2 + SP trainer behind a colocated expert-parallel engine)
    ("megatron", "sm90", 2, 1, 2, 1, 1): (f"{_EVIDENCE}/C17",),
    ("megatron", "sm90", 2, 1, 1, 1, 1): (f"{_EVIDENCE}/C17",),
    # TP=2 + SP x PP=2 (C1-a05 on the MoE, C5-a02 on the dense model)
    ("megatron", "sm90", 2, 1, 2, 2, 1): (f"{_EVIDENCE}/C1", f"{_EVIDENCE}/C5"),
    ("megatron", "sm90", 2, 1, 1, 2, 1): (f"{_EVIDENCE}/C1", f"{_EVIDENCE}/C5"),
    # TP=2 + SP x dense DP=2 with EP = TP x DP = 4, expert TP 1 (C2-a04)
    ("megatron", "sm90", 2, 4, 1, 1, 1): (f"{_EVIDENCE}/C2",),
    # TP=2 + SP x dense DP=2 with EP=2: two replicas per expert shard (C9-a01)
    ("megatron", "sm90", 2, 2, 1, 1, 1): (f"{_EVIDENCE}/C9",),
    # TP=2 + SP x PP=2 with EP=2, expert TP 1: the expert dispatch inside a pipeline stage (C10-a01)
    ("megatron", "sm90", 2, 2, 1, 2, 1): (f"{_EVIDENCE}/C10",),
    # TP=2 + SP x CP=2 (C6-a02)
    ("megatron", "sm90", 2, 1, 2, 1, 2): (f"{_EVIDENCE}/C6",),
    ("megatron", "sm90", 2, 1, 1, 1, 2): (f"{_EVIDENCE}/C6",),
}

ADMITTED: frozenset[tuple] = frozenset(
    # -- eager: the reference composition, swept by gate_tensor_parallel (TP) and gate_ep (EP x TP x DP) ------
    _rows("eager", "sm90", (1,))
    + _etp_rows("eager", "sm90", (2, 4, 8))
    + (
        ("eager", "sm90", 1, 2, 1, 1, 1),
        ("eager", "sm90", 2, 2, 1, 1, 1),
        ("eager", "sm90", 1, 4, 1, 1, 1),
        ("eager", "sm90", 4, 4, 1, 1, 1),
        ("eager", "sm90", 1, 8, 1, 1, 1),
        ("eager", "sm90", 4, 8, 1, 1, 1),
    )
    # -- megatron: gate_megatron's four lanes, smoke_worker/gate_trainer_engine at TP=4, and the
    #    35B production shape. Both etp spellings (mpu says 1, the Placement says tp at EP=1).
    + _rows("megatron", "sm90", (1, 2, 4, 8))
    + _etp_rows("megatron", "sm90", (2, 4, 8))
    + (
        ("megatron", "sm90", 2, 1, 2, 2, 1),  # gate_megatron --tp 2 --pp 2
        ("megatron", "sm90", 2, 1, 1, 2, 1),  # the same lane read through mpu
        ("megatron", "sm90", 1, 2, 1, 1, 1),  # gate_megatron --tp 1 --ep 2
        ("megatron", "sm90", 4, 8, 1, 1, 1),  # the 35B production shape
    )
    # -- vllm: its own expert parallelism is REFUSED at install (wrapper.install_refusals),
    #    and `_from_vllm` pins etp=1, so tp is the only axis a row can differ in.
    + _rows("vllm", "sm90", (1, 2, 4, 8))
    # -- sglang: `_from_server_args` pins etp=1 and ep>1 is refused.
    + _rows("sglang", "sm90", (1, 2, 4, 8))
    # -- fsdp2: the mesh's tp axis IS the expert-tensor axis (placement_from_mesh); dp is free.
    + _rows("fsdp2", "sm90", (1,))
    + _etp_rows("fsdp2", "sm90", (2,))
    # Classic FSDP: real DP1/DP2 storage, tied/untied and recompute proof.
    + _rows("fsdp", "sm90", (1,))
    # -- graduated from QUALIFYING by the SkyRL + IsoExec full-distribution campaign (CAMPAIGN_PROOFS)
    + tuple(_CAMPAIGN_PROOFS)
)

#: Which gate proved each row. Every ADMITTED row has an entry; a row with no gate is not admitted.
TOPOLOGY_PROOFS: Mapping[tuple, tuple[str, ...]] = {
    ("eager", "sm90", 1, 1, 1, 1, 1): ("gate_eager_oracle.py", "endurance.py"),
    **{row: _EAGER_SWEEP[:1] for row in _etp_rows("eager", "sm90", (2, 4, 8))},
    ("eager", "sm90", 1, 2, 1, 1, 1): ("gate_ep.py --configs tp1ep2",),
    ("eager", "sm90", 2, 2, 1, 1, 1): ("gate_ep.py --configs tp2ep2",),
    ("eager", "sm90", 1, 4, 1, 1, 1): ("gate_ep.py --configs tp1ep4",),
    ("eager", "sm90", 4, 4, 1, 1, 1): ("gate_ep.py --configs tp4ep4",),
    ("eager", "sm90", 1, 8, 1, 1, 1): ("gate_ep.py --configs tp1ep8",),
    ("eager", "sm90", 4, 8, 1, 1, 1): ("gate_ep.py --configs tp4ep8,tp4ep8dp",),
    **{row: ("gate_megatron.py",) + _EAGER_SWEEP for row in _rows("megatron", "sm90", (1, 2, 4, 8))},
    **{row: ("gate_megatron.py",) + _EAGER_SWEEP for row in _etp_rows("megatron", "sm90", (2, 4, 8))},
    ("megatron", "sm90", 2, 1, 2, 2, 1): ("gate_megatron.py --tp 2 --pp 2",),
    ("megatron", "sm90", 2, 1, 1, 2, 1): ("gate_megatron.py --tp 2 --pp 2",),
    ("megatron", "sm90", 1, 2, 1, 1, 1): ("gate_megatron.py --tp 1 --ep 2",),
    ("megatron", "sm90", 4, 8, 1, 1, 1): ("gate_ep.py", "gate_megatron.py"),
    **{row: ("gate_vllm_engine.py --tp", "gate_trainer_engine.py") for row in _rows("vllm", "sm90", (1, 2, 4, 8))},
    **{row: ("gate_sglang_engine.py",) for row in _rows("sglang", "sm90", (1, 2, 8))},
    ("sglang", "sm90", 4, 1, 1, 1, 1): (
        "gate_sglang_engine.py --tp 4 --capture --streaming-weight-sync "
        "--weight-sync-perturb --sleep-cycle --sleep-kv-cache",
    ),
    ("fsdp2", "sm90", 1, 1, 1, 1, 1): ("gate_fsdp2.py",),
    ("fsdp", "sm90", 1, 1, 1, 1, 1): ("gate_fsdp_storage.py --nproc-per-node 1,2",),
    ("fsdp2", "sm90", 2, 1, 2, 1, 1): ("gate_fsdp2.py",),
    **_CAMPAIGN_PROOFS,
}


def degrees_from_placement(placement: Any) -> dict[str, int]:
    """The parallel degrees a `Placement` carries."""
    out = {"tp": 1, "ep": 1, "etp": 1, "pp": 1, "cp": 1, "dp": 1}
    if placement is None:
        return out
    for axis in ("tp", "ep", "etp", "pp", "cp", "dp"):
        value = getattr(placement, axis, None)
        if value is None:
            continue
        out[axis] = int(getattr(value, "size", value))
    return out


def _from_mpu(mpu: Any) -> dict[str, int]:
    """Megatron's live mesh. Read from ``mpu``, never from ``torch.distributed`` globals."""
    return {
        "tp": int(mpu.get_tensor_model_parallel_world_size()),
        "ep": int(mpu.get_expert_model_parallel_world_size()),
        "etp": int(mpu.get_expert_tensor_parallel_world_size()),
        "pp": int(mpu.get_pipeline_model_parallel_world_size()),
        "cp": int(mpu.get_context_parallel_world_size()),
        "dp": int(mpu.get_data_parallel_world_size()),
    }


def _from_vllm(vllm_config: Any) -> dict[str, int]:
    """Read resolved topology directly from vLLM configuration."""
    parallel_config = vllm_config.parallel_config
    pcp = int(parallel_config.prefill_context_parallel_size)
    dcp = int(parallel_config.decode_context_parallel_size)
    if pcp != 1 or dcp != 1:
        # This PR's V1 host does not implement inference CP. Never report cp=1
        # for a resolved CP engine and let an ordinary TP row attest it.
        raise Refusal(
            "topology: inference context parallelism is not supported in this PR "
            f"(prefill_context_parallel_size={pcp}, decode_context_parallel_size={dcp}); "
            "both PCP and DCP must be 1, including when tensor parallelism is enabled"
        )
    tp = int(parallel_config.tensor_parallel_size)
    owned_ep = int(((vllm_config.additional_config or {}).get("isoexec") or {}).get("engine_ep", 1) or 1)
    return {
        "tp": tp,
        "ep": tp if bool(parallel_config.enable_expert_parallel) else owned_ep,
        "etp": 1,
        "pp": int(parallel_config.pipeline_parallel_size),
        "cp": 1,
        "dp": int(parallel_config.data_parallel_size),
    }


def _from_server_args(server_args: Any) -> dict[str, int]:
    """Read resolved topology after SGLang has finalized its server arguments."""
    return {
        "tp": int(server_args.tp_size),
        "ep": int(server_args.ep_size),
        "etp": 1,
        "pp": int(server_args.pp_size),
        "cp": 1,
        "dp": int(server_args.dp_size or 1),
    }


def resolved_topology(
    host: str,
    *,
    arch: str | None = None,
    placement: Any = None,
    mpu: Any = None,
    vllm_config: Any = None,
    server_args: Any = None,
) -> Topology:
    """This process's resolved topology, read from whichever surface the host resolves it on."""
    if host not in HOSTS:
        raise Refusal(f"topology: unknown host {host!r}; the vocabulary is {list(HOSTS)}")
    sources = [s for s in (mpu, vllm_config, server_args, placement) if s is not None]
    if len(sources) > 1:
        raise Refusal("topology: more than one source given; the resolved degrees have exactly one owner per host")
    if mpu is not None:
        degrees = _from_mpu(mpu)
    elif vllm_config is not None:
        degrees = _from_vllm(vllm_config)
    elif server_args is not None:
        degrees = _from_server_args(server_args)
    else:
        degrees = degrees_from_placement(placement)
    # SP is a layout, not a degree. The vLLM host explicitly declares its owned eager layout
    # alongside the resolved engine config, just as it declares its owned expert parallelism.
    sp = bool(getattr(placement, "sp", False)) if placement is not None else False
    if vllm_config is not None:
        sp = ((vllm_config.additional_config or {}).get("isoexec") or {}).get("engine_sp", False)
        if not isinstance(sp, bool):
            raise Refusal("topology: additional_config.isoexec.engine_sp must be a bool")
    return Topology(host=host, arch=arch or detect_arch(), **degrees, sp=sp)


def execution_topology(
    host: str,
    *,
    arch: str | None = None,
    placement: Any = None,
    mpu: Any = None,
    vllm_config: Any = None,
    server_args: Any = None,
) -> Topology:
    """Resolve the host's topology and verify the placement used for execution.

    A live placement supplies communicators for the pipeline census even when
    the host owns the authoritative degrees. It is then consistency evidence,
    not a second topology source. MPU has no sequence-layout API, so its SP
    layout still comes from the placed model.
    """
    host_sources = {"megatron": mpu, "vllm": vllm_config, "sglang": server_args}
    for owner, source in host_sources.items():
        if source is not None and owner != host:
            raise Refusal(f"topology: {owner} source cannot describe host {host!r}")
    host_owned = any(source is not None for source in host_sources.values())
    topology = resolved_topology(
        host,
        arch=arch,
        placement=None if host_owned else placement,
        mpu=mpu,
        vllm_config=vllm_config,
        server_args=server_args,
    )
    if not host_owned or placement is None:
        return topology
    for axis, actual in degrees_from_placement(placement).items():
        expected = getattr(topology, axis)
        # At EP=1 the placement aliases expert TP to dense TP, while host
        # configuration/MPU may report the unused expert-parallel degree as 1.
        equivalent_etp = (
            axis == "etp"
            and topology.ep == 1
            and actual in (1, topology.tp)
            and expected in (1, topology.tp)
        )
        if actual != expected and not equivalent_etp:
            raise Refusal(f"topology: placement.{axis}={actual} disagrees with host {axis}={expected}")
    placed_sp = bool(getattr(placement, "sp", False))
    if mpu is not None:
        return topology._replace(sp=placed_sp)
    if placed_sp != topology.sp:
        raise Refusal(f"topology: placement.sp={placed_sp} disagrees with host sp={topology.sp}")
    return topology


def _nearest(envelope: tuple) -> tuple | None:
    """The admitted row for the same host/arch that differs in the fewest degrees, for the message."""
    same_host = [row for row in ADMITTED if row[0] == envelope[0] and row[1] == envelope[1]]
    if not same_host:
        return None
    return min(same_host, key=lambda row: (sum(a != b for a, b in zip(row[2:], envelope[2:])), row))


#: Envelopes proved WITH trainer sequence parallelism: exactly the rows of :data:`TOPOLOGY_PROOFS_SP`.
ADMITTED_SP: frozenset[tuple] = frozenset(TOPOLOGY_PROOFS_SP)

#: Permit these experimental placements only with the explicit topology-qualification flag.
_CAMPAIGN = "test_examples/parallelism (SkyRL + IsoExec full-distribution campaign, Bridges-2)"
QUALIFYING: Mapping[tuple, str] = {
    # Local Qwen3.5-35B sanity run only; this row has no production admission.
    ("megatron", "sm90", 4, 8, 1, 1, 1, True): "PR15 Qwen3.5-35B TP4/EP8/SP sanity qualification",
    # TP=2 + SP x PP=2 x DP=2 with EP=4 (C13; the EP=2 shape without DP graduated with C10)
    ("megatron", "sm90", 2, 4, 1, 2, 1, True): f"{_CAMPAIGN} composite C13 (TP=2 + SP x PP=2 x DP=2, EP=4)",
    # TP=2 x dense DP=2 with EP = TP x DP = 4 WITHOUT SP (the SP row graduated with C2; this bisect shape never ran)
    ("megatron", "sm90", 2, 4, 1, 1, 1, False): f"{_CAMPAIGN} composite C2 (SP-free bisect)",
    # trainer context parallelism, degree 2: only the largest composite C8 is still open (CP=2 alone, TP=2 + SP x CP=2
    # and PP=2 x CP=2 graduated with T06 / C6 / C7)
    ("megatron", "sm90", 2, 1, 2, 2, 2, True): f"{_CAMPAIGN} composite C8 (TP=2 + SP x PP=2 x CP=2)",
    ("megatron", "sm90", 2, 1, 1, 2, 2, True): f"{_CAMPAIGN} composite C8 (TP=2 + SP x PP=2 x CP=2)",
}
#: The declared switch a HOST reads (never this module: ``checks/`` does not read the environment) and
#: hands to :func:`check_topology` as ``qualifying=True``.
QUALIFYING_ENV = "ISOEXEC_TOPOLOGY_QUALIFYING"
_QUALIFYING_NOTED: set[tuple] = set()


def check_topology(topology: Topology, *, qualifying: bool = False) -> Topology:
    """Refuse a topology outside the proven domain, naming the tuple and the nearest admitted row."""
    envelope = topology.envelope
    sp = bool(topology.sp)
    if envelope in (ADMITTED_SP if sp else ADMITTED):
        return topology
    key = envelope + (sp,)
    if key in QUALIFYING and qualifying:
        if key not in _QUALIFYING_NOTED:
            _QUALIFYING_NOTED.add(key)
            print(
                f"[ISOEXEC-TOPOLOGY] QUALIFYING (host, arch, tp, ep, etp, pp, cp, sp)={key}: admitted for this run only "
                f"because {QUALIFYING_ENV}=1; qualifying run: {QUALIFYING[key]}",
                flush=True,
            )
        return topology
    if sp:
        raise Refusal(
            f"topology: (host, arch, tp, ep, etp, pp, cp)={envelope} WITH sequence parallelism is outside the "
            f"domain the gates proved (ADMITTED_SP has {len(ADMITTED_SP)} rows)."
            + (f" It is under qualification by {QUALIFYING[key]}; set {QUALIFYING_ENV}=1 only inside that run." if key in QUALIFYING else "")
            + " A row proved with the replicated residual stream does not admit the sequence-sharded one."
        )
    nearest = _nearest(envelope)
    hint = (
        f" nearest admitted (host, arch, tp, ep, etp, pp, cp)={nearest} proved by " f"{list(TOPOLOGY_PROOFS[nearest])}"
        if nearest is not None
        else f" no row is admitted for host={topology.host!r} on {topology.arch!r}"
    )
    raise Refusal(
        f"topology: (host, arch, tp, ep, etp, pp, cp)={envelope} is outside the domain the gates "
        f"proved.{hint}. Admitting a shape means running its gate at that shape, not widening the table."
        + (f" This shape is under qualification by {QUALIFYING[key]}; set {QUALIFYING_ENV}=1 only inside that run." if key in QUALIFYING else "")
    )


__all__ = [
    "ADMITTED",
    "ADMITTED_SP",
    "QUALIFYING",
    "QUALIFYING_ENV",
    "HOSTS",
    "TOPOLOGY_PROOFS",
    "Topology",
    "check_topology",
    "degrees_from_placement",
    "resolved_topology",
]
