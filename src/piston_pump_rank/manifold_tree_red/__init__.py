"""Deterministic balanced binary-tree vector reduction across shards and slices."""

from .contracts import (
    TreeNodePayload,
    TreeReductionResult,
    VectorContribution,
)
from .service import ManifoldTreeRedService

__all__ = [
    "ManifoldTreeRedService",
    "TreeNodePayload",
    "TreeReductionResult",
    "VectorContribution",
]
