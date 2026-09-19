"""Resolved deployment configuration shared by framework adapters."""

from dataclasses import dataclass

@dataclass
class IsoExecConfig:
    """Execution choices resolved from a framework's existing configuration.

    Framework adapters enable IsoExec through their ``enable_isoexec`` field and
    supply the engine topology and execution settings. The standalone default
    requires exact agreement at every step. Legacy bridge scoring remains an
    explicit choice for conformance gates.
    """

    score_temperature: float = 1.0
    """Temperature of reported policy scores; independent of sampling truncation."""

    scoring: str = "contracted"
    """Scoring owner; contracted scoring uses the same binding on both hosts."""

    logprob_bound: float = 0.0
    """Maximum admitted scoring difference. Zero requires exact agreement.

    A negative value resolves the legacy bound from the chosen scoring owner.
    Framework integrations always declare zero explicitly.
    """

    logprob_gate_interval: int = 1
    """Audit the gate every Nth step (step 1 always). Replaces
    ``ISOEXEC_SCORING_AUDIT_INTERVAL``. A step the interval does not audit records no
    receipt -- it does not record a passing one."""

    full_distribution_comparison: bool = False
    """Return and compare complete fp32 vocabulary rows for a bounded diagnostic run.

    The default remains sampled-token scoring. Framework adapters must opt in
    explicitly because full rows have ``O(tokens * vocabulary)`` memory and wire cost.
    """

    engine_tp: int = 0
    """The engine's tensor-parallel degree, which is the DESTINATION of the weight sync's reshard.
    ``0`` means "the trainer's own TP" (no reshard). Replaces ``ISOEXEC_ENGINE_TP``; check 7
    compares it against the topology the engine itself declares."""

    engine_ep: int = 1
    """The engine's expert-parallel degree. Replaces ``ISOEXEC_ENGINE_EP``. The vLLM core_model
    host refuses its own expert parallelism, so anything but 1 is refused at the sync."""

    engine_sp: bool = False
    """Sequence-shard the vLLM host's residual/norm stream over TP ranks.

    This is IsoExec's fixed-tree eager layout, not vLLM's Inductor rewrite.
    The first qualifying envelope is TP2, PP/DP/EP1, dense attention-only, eager.
    """

    enable_prefix_caching: bool = False
    """Reuse admitted prefix cache entries; hybrid hosts validate their state lattice."""
    enable_chunked_prefill: bool = False
    """Allow the engine to split prompts across prefill steps."""
    cudagraph_mode: str = "NONE"
    """Capture mode for the installed eager kernels; compiler-generated numerics are refused."""
    max_model_len: int = 0
    """Engine context limit; zero preserves the inference engine's configured limit."""
    max_num_batched_tokens: int = 0
    """Engine token budget; zero preserves the inference engine's configured budget."""

    precision: str = "bf16_cublaslt"
    """Published precision variant; compared across hosts in the execution digest."""

    def resolved_scoring(self, enable_isoexec: bool) -> str:
        """``scoring`` with ``auto`` resolved against which model was actually built."""
        if self.scoring == "auto":
            return "contracted" if enable_isoexec else "framework_owned"
        return self.scoring

    def policy(self, enable_isoexec: bool):
        """The :class:`~isoexec.checks.logprob.LogprobPolicy` this deployment declares."""
        from isoexec.checks.logprob import (
            FRAMEWORK_OWNED_MEAN,
            LogprobPolicy,
        )

        scoring = self.resolved_scoring(enable_isoexec)
        bound = self.logprob_bound
        if bound < 0.0:
            bound = 0.0 if scoring == "contracted" else FRAMEWORK_OWNED_MEAN
        return LogprobPolicy(scoring=scoring, bound=float(bound), interval=int(self.logprob_gate_interval))
