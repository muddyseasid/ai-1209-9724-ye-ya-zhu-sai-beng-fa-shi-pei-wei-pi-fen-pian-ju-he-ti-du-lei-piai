"""Contracts for stabilized pump-valve ranking gradient accumulation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CandidateGradient:
    req_id: str
    manifold_shard: str
    candidate_idx: int
    logit: float
    prob: float
    target_prob: float
    sample_weight: float
    grad_vector: tuple[float, ...]
    active: bool


@dataclass(frozen=True, slots=True)
class SliceGradAccumulator:
    batch_id: str
    policy_version: str
    base_revision: int
    slice_index: int
    candidate_grads: tuple[CandidateGradient, ...]
    active_count: int
    total_weight: float


@dataclass(frozen=True, slots=True)
class RankingStepProposal:
    batch_id: str
    policy_version: str
    base_revision: int
    step_index: int
    effective_lr: float
    active_count: int
    total_weight: float
    raw_grad_norm: float
    clipped_grad_norm: float
    mean_grad: tuple[float, ...]
    clipped_grad: tuple[float, ...]
    updated_weights: tuple[float, ...]
    mean_loss: float
    tree_digest: str
    payload_digest: str
