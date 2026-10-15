"""Owner-bound weight transactions; local application is not fleet readiness."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any, TYPE_CHECKING

from isoexec.checks import Refusal
from isoexec.checks.weights import is_newer

if TYPE_CHECKING:
    from .runtime import RuntimeStage
    from .prepare import LocalStoragePreparation


class SyncPhase(Enum):
    READY = "READY"
    UPDATING = "UPDATING"
    APPLIED = "APPLIED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class UpdateAuthority:
    owner: StageSynchronization
    version: str
    source_identity: str


class StageSynchronization:
    """Keep an execution owner blocked until its local update is complete.

    Instances are worker-local and never serialized. A source/graph identity is
    mandatory; a declaration digest or a source package name alone is insufficient.
    Frameworks coordinate their workers; each worker owns its validation and readiness.
    """

    def __init__(self, runtime: RuntimeStage, identity: str, *, initial_version: str = "0",
                 training_validator: Callable[[], None] | None = None) -> None:
        if not isinstance(identity, str) or not identity:
            raise Refusal("V2 synchronization requires a prepared model/source identity")
        receipt = runtime.prepared.receipt
        if receipt is None:
            raise Refusal("V2 synchronization requires a complete initial checkpoint load")
        self.runtime = runtime
        self.prepared = runtime.prepared
        self.identity = identity
        self.version = initial_version
        self.phase = SyncPhase.READY
        self._resident = True
        self.generation = self.prepared.generation
        self._checkpoint = receipt.source
        self._authority: UpdateAuthority | None = None
        self._receipt: dict[str, Any] | None = None
        self._audit_depth: ContextVar[int] = ContextVar(f"isoexec_v2_audit_{id(self)}", default=0)
        self.training_validator = training_validator
        self._local_preparation: LocalStoragePreparation | None = None

    def require_ready(self) -> None:
        if self.phase is not SyncPhase.READY:
            raise Refusal(f"V2 weight synchronization is {self.phase.value}; generation remains blocked")
        if not self._resident:
            raise Refusal("V2 trainer storage is offloaded; onload must finish before execution/export")
        if self.prepared.generation != self.generation:
            raise Refusal("V2 weight generation changed outside its synchronization transaction")

    def require_local_admission(self) -> None:
        if self._audit_depth.get():
            return
        self.require_ready()
        if self.training_validator is not None:
            self.training_validator()

    def begin_pending(self) -> None:
        """Revoke request/direct execution before the transport header arrives."""
        if self.phase in (SyncPhase.UPDATING, SyncPhase.APPLIED, SyncPhase.VERIFIED):
            raise Refusal("V2 weight update is already active")
        self.phase = SyncPhase.UPDATING
        self._authority = None
        self._receipt = None
        self.runtime.invalidate()

    block_update = begin_pending

    @property
    def resident(self) -> bool:
        """Model storage residency; native optimizer/gradient readiness is separate."""
        return self._resident

    def begin_update(self, version: str, source_identity: str) -> UpdateAuthority:
        if self.phase is SyncPhase.READY or self.phase is SyncPhase.FAILED:
            self.begin_pending()
        if self.phase is not SyncPhase.UPDATING or self._authority is not None:
            raise Refusal("V2 weight header is duplicate or outside a pending update")
        if source_identity != self.identity:
            self.fail("model/source identity differs")
            raise Refusal("V2 weight source/graph identity differs from the receiving model")
        if not is_newer(version, self.version):
            self.fail("weight version did not advance")
            raise Refusal("V2 weight update must advance the committed version")
        authority = UpdateAuthority(self, version, source_identity)
        self._authority = authority
        # A failed partial copy revokes the old coverage receipt. Recover storage
        # from the immutable checkpoint while blocked; the new FULL update still
        # must supply and verify every required canonical tensor before commit.
        if self.prepared.receipt is None:
            try:
                self.prepared.load(self._checkpoint)
            except Exception:
                self.fail("checkpoint storage recovery failed")
                raise
        return authority

    def require_authority(self, authority: UpdateAuthority) -> None:
        if authority is not self._authority or authority.owner is not self or self.phase is not SyncPhase.UPDATING:
            raise Refusal("V2 mutation authority is stale or belongs to another execution owner")

    @contextmanager
    def audit_scope(self) -> Iterator[None]:
        """Allow owner-controlled resource audits/warmup while requests stay gated."""
        if self.phase not in (SyncPhase.UPDATING, SyncPhase.APPLIED, SyncPhase.VERIFIED):
            raise Refusal("V2 controlled audit requires an active update")
        token = self._audit_depth.set(self._audit_depth.get() + 1)
        try:
            yield
        finally:
            self._audit_depth.reset(token)

    def mark_applied(self, authority: UpdateAuthority, receipt: Mapping[str, Any]) -> dict[str, Any]:
        self.require_authority(authority)
        if receipt.get("weight_version") != authority.version or receipt.get("source_identity") != self.identity:
            self.fail("applied receipt identity differs")
            raise Refusal("V2 applied receipt does not identify the authorized model/version")
        self._receipt = dict(receipt)
        self.phase = SyncPhase.APPLIED
        return {**self._receipt, "phase": self.phase.value}

    def verify_after_wake(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        """Bind the post-wake receipt to this owner's applied or committed update.

        The receipt carries the digest retained from apply; live bytes are not
        read back after wake.
        """
        if self.phase is SyncPhase.READY and self._receipt is not None:
            if (receipt.get("weight_version") == self.version
                    and receipt.get("applied_sha256") == self._receipt.get("applied_sha256")):
                self.require_ready()
                return {**dict(receipt), "phase": self.phase.value}
            self.fail("committed post-wake receipt digest/version differ")
            raise Refusal("V2 post-wake verification differs from the committed update")
        if self.phase not in (SyncPhase.APPLIED, SyncPhase.VERIFIED) or self._receipt is None:
            raise Refusal("V2 post-wake verification requires a completed applied update")
        if (receipt.get("weight_version") != self._receipt.get("weight_version")
                or receipt.get("applied_sha256") != self._receipt.get("applied_sha256")):
            self.fail("post-wake receipt digest/version differ")
            raise Refusal("V2 post-wake receipt differs from the applied digest/version")
        self.phase = SyncPhase.VERIFIED
        self._receipt = {**dict(receipt), "phase": self.phase.value}
        return dict(self._receipt)

    def complete(self, version: str, *, publish: Callable[[], None] | None = None) -> dict[str, Any]:
        if self.phase is not SyncPhase.VERIFIED or self._receipt is None:
            raise Refusal("V2 local completion requires post-wake verification of the applied update")
        if version != self._receipt.get("weight_version"):
            raise Refusal("V2 local completion version differs from the verified update")
        try:
            with self.audit_scope():
                self.runtime.revalidate()
                if publish is not None:
                    publish()
        except Exception:
            self.fail("local completion publication failed")
            raise
        self.version, self.generation = version, self.prepared.generation
        self.phase = SyncPhase.READY
        self._authority = None
        return {**self._receipt, "phase": self.phase.value, "generation": self.generation}

    def fail(self, reason: str = "weight update failed") -> None:
        self.phase = SyncPhase.FAILED
        self._authority = None
        self.runtime.invalidate()

    def prepare_local_commit(self, authority: UpdateAuthority) -> None:
        """Complete all local rejection points before native peer agreement."""
        self.require_authority(authority)
        if self._local_preparation is None:
            raise Refusal("V2 local commit preparation requires an active native transaction")
        self._local_preparation.prepare()

    @contextmanager
    def native_residency(self, *, resident: bool) -> Iterator[UpdateAuthority]:
        """Fence a trusted native offload/onload without advancing weight version.

        Offloaded storage has no execution snapshot. The native owner preserves
        local bytes and validates replicas/masters after onload before yielding
        readiness. External Parameter rebinding cannot use re-admission alone.
        """
        if self.phase is not SyncPhase.READY or self.prepared.generation != self.generation:
            raise Refusal("V2 residency transfer requires a committed native storage generation")
        self.begin_pending()
        authority = UpdateAuthority(self, self.version, self.identity)
        self._authority = authority
        try:
            with self.runtime.distributed_update(authority, resident=resident) as preparation:
                self._local_preparation = preparation
                yield authority
            self.generation = self.prepared.generation
            self._resident = resident
            self.phase = SyncPhase.READY
            self._authority = None
        except BaseException:
            self.fail("native residency transition failed")
            raise
        finally:
            self._local_preparation = None

    @contextmanager
    def local_update(self) -> Iterator[UpdateAuthority]:
        """Fence a trainer storage transition; exported version is published later.

        This is not an engine commit and does not manufacture peer acknowledgements.
        The native optimizer owner must finalize/gather and verify replica values
        inside this context before source execution/export can resume.
        """
        self.require_ready()
        self.begin_pending()
        authority = UpdateAuthority(self, self.version, self.identity)
        self._authority = authority
        try:
            with self.runtime.distributed_update(authority) as preparation:
                self._local_preparation = preparation
                yield authority
            self.generation = self.prepared.generation
            self.phase = SyncPhase.READY
            self._authority = None
        except BaseException:
            self.fail("native optimizer/storage transition failed")
            raise
        finally:
            self._local_preparation = None


__all__ = ["StageSynchronization", "SyncPhase", "UpdateAuthority"]
