"""Data contracts for hydraulic flow masking and offset-safe normalization."""

from dataclasses import dataclass

FEATURE_NAMES = (
    "displacement_cc",
    "pressure_bar",
    "flow_lpm",
    "swash_deg",
    "suction_bar",
    "viscosity_cst",
)
FEATURE_COUNT = len(FEATURE_NAMES)


@dataclass(frozen=True, slots=True)
class MomentStats:
    policy_version: str
    base_revision: int
    total_weight: float
    active_count: int
    anchors: tuple[float, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    sum_deltas: tuple[str, ...]
    sum_sq_deltas: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MaskedCandidate:
    req_id: str
    manifold_shard: str
    pump_series: str
    candidate_idx: int
    timestamp_ms: int
    raw_features: tuple[float, ...]
    norm_features: tuple[float, ...]
    relevance_label: float
    sample_weight: float
    active_mask: float
    suction_bar: float
    pressure_bar: float
    mask_reason: str

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.manifold_shard, self.req_id, self.candidate_idx)


@dataclass(frozen=True, slots=True)
class MaskedBatch:
    batch_id: str
    policy_version: str
    base_revision: int
    candidates: tuple[MaskedCandidate, ...]
    moments: MomentStats
    active_count: int
    padding_masked_count: int
    incompatible_port_count: int
    sentinel_isolated_count: int
