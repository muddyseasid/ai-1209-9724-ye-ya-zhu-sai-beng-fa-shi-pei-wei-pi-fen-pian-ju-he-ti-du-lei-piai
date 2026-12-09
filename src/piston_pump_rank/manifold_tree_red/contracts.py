"""Contracts for deterministic binary-tree reduction over masked pump-valve vectors."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VectorContribution:
    canonical_key: tuple[str, str, int]
    manifold_shard: str
    values: tuple[float, ...]
    weight: float
    active: bool = True


@dataclass(frozen=True, slots=True)
class TreeNodePayload:
    total_weight_dec: str
    sums_dec: tuple[str, ...]
    active_count: int
    depth: int


@dataclass(frozen=True, slots=True)
class TreeReductionResult:
    policy_version: str
    base_revision: int
    active_count: int
    total_weight: float
    sum_vector: tuple[float, ...]
    mean_vector: tuple[float, ...]
    tree_depth: int
    leaf_count: int
    digest: str
