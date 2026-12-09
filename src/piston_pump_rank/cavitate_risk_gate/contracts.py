"""Contracts for cavitation threshold gate, parity check, and retraction enforcement."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ShardRiskAssessment:
    manifold_shard: str
    active_count: int
    cavitation_violations: int
    cavitation_ratio: float
    mean_pressure_bar: float
    multiplier: float
    disposition: str


@dataclass(frozen=True, slots=True)
class ShardRiskReport:
    policy_version: str
    base_revision: int
    assessments: tuple[ShardRiskAssessment, ...]
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    shard_multipliers: dict[str, float]


@dataclass(frozen=True, slots=True)
class GateDecision:
    batch_id: str
    accepted: bool
    status: str
    reason: str
    policy_version: str
    base_revision: int
    committed_revision: int
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    updated_weights: tuple[float, ...]
    payload_digest: str
