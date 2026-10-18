"""Owner-bound weight transactions; local application is not fleet readiness."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from isoexec.checks import Refusal

if TYPE_CHECKING:
    from .runtime import RuntimeStage
    from .prepare import LocalStoragePreparation


class SyncPhase(Enum):
    READY = "READY"
    UPDATING = "UPDATING"
    FAILED = "FAILED"


@dataclass(frozen=True)
class UpdateAuthority:
    owner: StageSynchronization
    version: str
    source_identity: str


class StageSynchronization:
    """Keep an execution owner blocked until its local storage transition is complete.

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
        self._authority: UpdateAuthority | None = None
        self._audit_depth: ContextVar[int] = ContextVar(f"isoexec_v2_audit_{id(self)}", default=0)
        self.training_validator = training_validator
        self._local_preparation: LocalStoragePreparation | None = None

    def require_ready(self) -> None:
        if self.phase is not SyncPhase.READY:
            raise Refusal(f"V2 storage transition is {self.phase.value}; execution remains blocked")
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
        """Revoke execution before a local storage transition begins."""
        if self.phase is SyncPhase.UPDATING:
            raise Refusal("V2 storage transition is already active")
        self.phase = SyncPhase.UPDATING
        self._authority = None
        self.runtime.invalidate()

    @property
    def resident(self) -> bool:
        """Model storage residency; native optimizer/gradient readiness is separate."""
        return self._resident

    def require_authority(self, authority: UpdateAuthority) -> None:
        if authority is not self._authority or authority.owner is not self or self.phase is not SyncPhase.UPDATING:
            raise Refusal("V2 mutation authority is stale or belongs to another execution owner")

    @contextmanager
    def audit_scope(self) -> Iterator[None]:
        """Allow owner-controlled resource audits/warmup while requests stay gated."""
        if self.phase is not SyncPhase.UPDATING:
            raise Refusal("V2 controlled audit requires an active storage transition")
        token = self._audit_depth.set(self._audit_depth.get() + 1)
        try:
            yield
        finally:
            self._audit_depth.reset(token)

    def fail(self, reason: str = "storage transition failed") -> None:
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
