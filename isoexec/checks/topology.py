"""Check 7 -- the topology envelope: the resolved degrees against the domain the gates proved.

A bitwise claim is a claim about a domain. ``collectives.tree_all_reduce:pik_tree`` is proved
invariant across TP {1,2,4,8} because those are the shapes a gate ran; TP=3 is not "probably fine",
it is unproven, and an unproven parallelism is exactly where a reduction order changes.

Two properties make this more than a range check:

* It reads the host's **resolved** configuration, not what the operator asked for. SGLang's
  all-to-all MoE backends silently set ``ep_size = tp_size`` inside ``ServerArgs.__post_init__``, so
  a launch that says ``--ep-size 1`` runs at EP=2. Reading the request would have said "admitted".
* ``ADMITTED`` names the proving gate per row (:data:`TOPOLOGY_PROOFS`). A row with no gate is not a
  row: adding a shape to the envelope means running the gate at that shape, and the table is the
  place that stays honest about which shapes were actually run.

The checker also permits unverified Megatron/vLLM sm90 topologies by current
user policy, whether or not a candidate is listed in ``QUALIFYING``. They are
not added to ``ADMITTED`` or ``TOPOLOGY_PROOFS``. Hard unsupported-feature and
host/model refusals remain; permission to attempt is not a bitwise proof.

``dp`` is free on every row: data parallelism replicates, it does not change a reduction order.
"""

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
    #: Trainer sequence parallelism (``Placement.sp``): a LAYOUT on the TP axis. It is an admission
    #: dimension of its own -- a TP row proved with the replicated residual stream says nothing about
    #: the sequence-sharded one -- so it is judged against :data:`ADMITTED_SP`, never ``ADMITTED``.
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
    """The same rows with ``etp == tp`` -- what a ``Placement`` reports at EP=1.

    TWO SPELLINGS OF ONE SHAPE, and they are not a contradiction. ``etp`` in this envelope means
    "how many ranks does one expert's weight matrix span". mcore answers with
    ``get_expert_tensor_parallel_world_size()``, which this host PINS to 1
    (``TransformerConfig.expert_tensor_parallel_size``, ``HostTopology.etp_size``); the unified
    ``Placement.etp`` answers ``tp`` at EP=1, because ``shard()`` splits every expert's fc1 columns
    and fc2 rows over the TP group whatever mcore's own field says. So the SAME running process
    reports ``etp=1`` through ``_from_mpu`` and ``etp=tp`` through ``degrees_from_placement``, and
    both readings are admitted for the shapes the gates ran -- what a row admits is a proven domain,
    not a preferred vocabulary.
    """
    return tuple((host, arch, tp, 1, tp, 1, 1) for tp in tps)


#: The proof CHAIN a trainer-host row rides on, stated once because every such row uses it.
#:
#: ``gate_tensor_parallel`` and ``gate_ep`` run the EAGER host, not Megatron and not FSDP2 -- the eager host is
#: a COMPOSITION (which kernels, at which placement), and those two gates sweep it across TP and EP.
#: ``gate_megatron`` gate (a) proves the Megatron host's forward is BITWISE the eager host's at the
#: same placement, and ``gate_fsdp2`` does the same for FSDP2. So a trainer row at a shape swept by
#: gate_tensor_parallel/gate_ep and closed by gate_megatron/gate_fsdp2 is proven, and the chain is named rather than
#: implied -- the previous table credited ``gate_tensor_parallel.py`` directly to the Megatron host, which that
#: gate never builds.
_EAGER_SWEEP = ("gate_tensor_parallel.py --tps 1,2,4,8", "gate_ep.py")

#: Every ``(host, arch, tp, ep, etp, pp, cp)`` a gate has actually run. Nothing else is admitted.
#:
#: Read with :data:`TOPOLOGY_PROOFS`, which names the gate per row. Adding a shape here means running
#: its gate at that shape; it never means widening a range because the next size up "should" work.
#: Rows the SkyRL + IsoExec full-distribution campaign PROVED on Bridges-2 (8x H100, sm90) and that
#: therefore GRADUATED from :data:`QUALIFYING`. A campaign proof is an end-to-end run, not a gate
#: script: trainer (Megatron) and engine (vLLM) full-vocabulary logprob rows compared BITWISE at every
#: weight version, judged by ``tools/validation/run_skyrl_case.py`` (``gate.json`` PASS_LOCAL), re-judged
#: offline from the retrieved artifacts, with a negative control (one flipped bit must be refused by the
#: owner rank before the optimizer step). The proof names the case in the local, git-excluded campaign
#: ledger; a row whose case is pending, failed or was never run at exactly this envelope stays in
#: ``QUALIFYING``.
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
    # engine expert parallelism OWNED by this host over engine DP (TP=1 x DP=2 x EP=2): I06-a02 non-colocated
    # (NCCL broadcast, full layout) and C17-a01 colocated (CUDA IPC, local layout cut per EP destination)
    ("vllm", "sm90", 1, 2, 1, 1, 1): (f"{_EVIDENCE}/I06", f"{_EVIDENCE}/C17"),
    # the same at TP=2: TP=2 x DP=2 x EP=4, owners DP-major / TP-minor (C16-a02, colocated)
    ("vllm", "sm90", 2, 4, 1, 1, 1): (f"{_EVIDENCE}/C16",),
}
#: The same, for envelopes proved WITH the host-owned sequence-parallel layout
#: (judged against ``ADMITTED_SP``).
#: Both expert-TP spellings of one live shape graduate together, as the gate-proved rows above do.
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
    """The parallel degrees a ``Placement`` carries.

    Since M4 ``schema/run.Placement`` carries all six axes (``tp``/``ep``/``dp``/``pp``/``etp``/
    ``cp``) as ``Axis`` objects, and this reads them. It is the only reader of a placement object in
    ``checks/``, which is why widening the Placement changed nothing else in the package. A missing
    axis still reads 1 so a caller can hand in a partial stand-in (the handshake's replayed
    receipts).
    """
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
    """vLLM's resolved ``parallel_config``. ``enable_expert_parallel`` makes EP equal TP.

    Plain attribute reads, and the local is NAMED ``parallel_config`` so ``checks/lint.py``'s
    refusal-field rule sees them: this function is a comparison against the pinned wheel's resolved
    config, and a field the wheel renames must make it raise rather than quietly answer a default.

    Expert parallelism this host OWNS (``Placement.ep`` over vLLM's EP group, vLLM's own switch off)
    is stated in the same resolved object, ``additional_config["isoexec"]["engine_ep"]``; the host
    validates it against the live EP group before it attaches. Without it the handshake would say
    EP=1 for an engine that dispatches over two owners, and the qualifying row would be bypassed.
    """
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
    """SGLang's ``ServerArgs`` AFTER ``__post_init__`` -- where the A2A backends set ep_size=tp_size.

    Plain attribute reads for the same reason as :func:`_from_vllm`. ``dp_size`` used to be read
    through ``getattr(..., 1)``: a rename would have silently answered 1 and retired the comparison,
    inside the module whose entire job is to compare a RESOLVED engine configuration.
    """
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
    """This process's resolved topology, read from whichever surface the host resolves it on.

    Exactly one source may be given. ``placement`` is the host-built object every runtime already
    carries; ``mpu`` / ``vllm_config`` / ``server_args`` are the frameworks' own resolved state and
    are preferred when present, because they are what the framework will actually run.
    """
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


def _nearest(envelope: tuple) -> tuple | None:
    """The admitted row for the same host/arch that differs in the fewest degrees, for the message."""
    same_host = [row for row in ADMITTED if row[0] == envelope[0] and row[1] == envelope[1]]
    if not same_host:
        return None
    return min(same_host, key=lambda row: (sum(a != b for a, b in zip(row[2:], envelope[2:])), row))


#: Envelopes proved WITH trainer sequence parallelism: exactly the rows of :data:`TOPOLOGY_PROOFS_SP`.
ADMITTED_SP: frozenset[tuple] = frozenset(TOPOLOGY_PROOFS_SP)

#: Explicit but UNVERIFIED candidate shapes: ``envelope + (sp,)`` -> intended
#: qualification run. The 2026-09-22 policy also permits unlisted Megatron/vLLM
#: sm90 shapes, so this map records a plan, not the complete runtime allowlist.
#: None enters the proven ``ADMITTED`` / ``ADMITTED_SP`` sets until a gate passes.
#: The host's hard feature and model refusals still apply. Both etp spellings
#: are listed for Megatron (Placement reports ``tp`` at EP=1, mpu reports 1).
_CAMPAIGN = "test_examples/parallelism (SkyRL + IsoExec full-distribution campaign, Bridges-2)"
QUALIFYING: Mapping[tuple, str] = {
    # TP=2 + SP x PP=2 x DP=2 with EP=4 (C13; the EP=2 shape without DP graduated with C10)
    ("megatron", "sm90", 2, 4, 1, 2, 1, True): f"{_CAMPAIGN} composite C13 (TP=2 + SP x PP=2 x DP=2, EP=4)",
    # TP=2 x dense DP=2 with EP = TP x DP = 4 WITHOUT SP (the SP row graduated with C2; this bisect shape never ran)
    ("megatron", "sm90", 2, 4, 1, 1, 1, False): f"{_CAMPAIGN} composite C2 (SP-free bisect)",
    # trainer context parallelism, degree 2: only the largest composite C8 is still open (CP=2 alone, TP=2 + SP x CP=2
    # and PP=2 x CP=2 graduated with T06 / C6 / C7)
    ("megatron", "sm90", 2, 1, 2, 2, 2, True): f"{_CAMPAIGN} composite C8 (TP=2 + SP x PP=2 x CP=2)",
    ("megatron", "sm90", 2, 1, 1, 2, 2, True): f"{_CAMPAIGN} composite C8 (TP=2 + SP x PP=2 x CP=2)",
    # Divisible PP=2 x expert-owner layouts. Each is a candidate only; C10 proved
    # TP2+SP/EP2/PP2, not these different activation or expert-owner layouts.
    ("megatron", "sm90", 1, 2, 1, 2, 1, False): f"{_CAMPAIGN} trainer EP2 x PP2 at TP1 (not run)",
    ("megatron", "sm90", 1, 4, 1, 2, 1, False): f"{_CAMPAIGN} trainer EP4 x PP2 at TP1 (not run)",
    ("megatron", "sm90", 2, 2, 1, 2, 1, False): f"{_CAMPAIGN} trainer TP2 x EP2 x PP2 without SP (not run)",
    ("megatron", "sm90", 2, 4, 1, 2, 1, False): f"{_CAMPAIGN} trainer TP2 x EP4 x PP2 without SP (not run)",
    # vLLM TP1/2 x PP2 graduated with I05/C5/C7. TP4 x PP2 is a distinct
    # eight-worker shape and remains qualification-only until its own GPU proof.
    ("vllm", "sm90", 4, 1, 1, 2, 1, False): f"{_CAMPAIGN} engine TP4 x PP2 (not run)",
}
#: The declared switch a HOST reads (never this module: ``checks/`` does not read the environment) and
#: hands to :func:`check_topology` as ``qualifying=True``.
QUALIFYING_ENV = "ISOEXEC_TOPOLOGY_QUALIFYING"
_UNVERIFIED_NOTED: set[tuple] = set()


def check_topology(topology: Topology, *, qualifying: bool = False) -> Topology:
    """Admit proven or unverified Megatron/vLLM sm90 shapes; refuse unsupported features.

    ``qualifying`` remains the host's qualification-run signal for other checks.
    It is not required by this admission policy. Acceptance is not a claim that
    a full-prob gate has passed."""
    envelope = topology.envelope
    sp = bool(topology.sp)
    if envelope in (ADMITTED_SP if sp else ADMITTED):
        return topology
    key = envelope + (sp,)
    if key in QUALIFYING:
        if key not in _UNVERIFIED_NOTED:
            _UNVERIFIED_NOTED.add(key)
            print(
                f"[ISOEXEC-TOPOLOGY] ADMITTED_UNVERIFIED (host, arch, tp, ep, etp, pp, cp, sp)={key}: "
                f"candidate={QUALIFYING[key]}; no full-prob proof is claimed",
                flush=True,
            )
        return topology
    if topology.host in ("megatron", "vllm") and topology.arch == "sm90":
        degrees = (topology.tp, topology.ep, topology.etp, topology.pp, topology.cp, topology.dp)
        if any(degree < 1 for degree in degrees):
            raise Refusal(f"topology: parallel degrees must be positive, got {topology.as_dict()}")
        if sp and topology.tp < 2:
            raise Refusal("topology: sequence parallelism requires tensor parallelism greater than 1")
        if topology.host == "vllm" and (topology.cp != 1 or topology.etp != 1):
            raise Refusal("topology: this vLLM host does not support inference CP or expert tensor parallelism")
        if topology.host == "megatron" and (topology.cp not in (1, 2) or (topology.cp == 2 and topology.ep != 1)):
            raise Refusal("topology: Megatron CP supports degree 1 or 2, and CP2 requires EP1")
        if key not in _UNVERIFIED_NOTED:
            _UNVERIFIED_NOTED.add(key)
            print(
                "[ISOEXEC-TOPOLOGY] ADMITTED_UNVERIFIED_UNLISTED "
                f"(host, arch, tp, ep, etp, pp, cp, sp)={key}: no full-prob proof is claimed; "
                "host and model compatibility checks still apply",
                flush=True,
            )
        return topology
    if sp:
        raise Refusal(
            f"topology: (host, arch, tp, ep, etp, pp, cp)={envelope} WITH sequence parallelism is outside the "
            f"domain the gates proved (ADMITTED_SP has {len(ADMITTED_SP)} rows)."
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
