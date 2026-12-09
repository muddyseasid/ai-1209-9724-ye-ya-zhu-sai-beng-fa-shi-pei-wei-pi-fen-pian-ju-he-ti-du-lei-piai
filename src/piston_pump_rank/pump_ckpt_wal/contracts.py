"""Contracts and exceptions for the SQLite WAL checkpoint and policy ledger."""

from dataclasses import dataclass


class WalLedgerError(Exception):
    """Base error for checkpoint WAL ledger operations."""


class VersionConflictError(WalLedgerError):
    """Raised when a commit targets a stale policy version or base revision."""


class IdempotencyConflictError(WalLedgerError):
    """Raised when a batch_id is replayed with a mismatched payload digest."""


class FrozenBatchError(WalLedgerError):
    """Raised when a batch_id has been frozen by a retraction or rollback."""


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    policy_version: str
    revision: int
    weights: tuple[float, ...]
    base_lr: float
    decay_rate: float
    clip_norm: float
    l2_reg: float
    cavitation_bar_floor: float
    cavitation_quarantine_ratio: float
    long_tail_pressure_bar: float
    min_scale_floor: float
    step_index: int
    created_at_ms: int
    parent_revision: int = 0


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    batch_id: str
    status: str
    policy_version: str
    previous_revision: int
    new_revision: int
    payload_digest: str
    weights: tuple[float, ...]
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FrozenBatchRecord:
    batch_id: str
    frozen_at_revision: int
    reason: str
    created_at_ms: int


@dataclass(frozen=True, slots=True)
class CommittedBatchRecord:
    batch_id: str
    policy_version: str
    base_revision: int
    new_revision: int
    payload_digest: str
    request_digest: str
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    created_at_ms: int


@dataclass(frozen=True, slots=True)
class RollbackReceipt:
    restored_revision: int
    restored_policy_version: str
    frozen_batches: tuple[str, ...]
    superseded_revisions: tuple[int, ...]
    weights: tuple[float, ...]
    withdrawn_alarm_batches: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AuditEntry:
    event_id: int
    event_type: str
    batch_id: str
    policy_version: str
    revision: int
    detail: str
    created_at_ms: int
