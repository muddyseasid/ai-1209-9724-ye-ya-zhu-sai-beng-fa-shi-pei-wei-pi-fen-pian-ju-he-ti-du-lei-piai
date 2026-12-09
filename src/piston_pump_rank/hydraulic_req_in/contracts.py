"""Data contracts for hydraulic piston pump operating request batch ingestion."""

from dataclasses import dataclass


class WindowViolationError(ValueError):
    """Raised when incoming pump request timestamps violate the batch window."""


@dataclass(frozen=True, slots=True)
class BatchWindow:
    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 5000

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise WindowViolationError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise WindowViolationError("late_grace_ms must be >= 0")

    @property
    def earliest_allowed_ms(self) -> int:
        return self.window_start_ms - self.late_grace_ms


@dataclass(frozen=True, slots=True)
class HydraulicRequestItem:
    req_id: str
    manifold_shard: str
    pump_series: str
    candidate_idx: int
    timestamp_ms: int
    displacement_cc: float
    pressure_bar: float
    flow_lpm: float
    swash_deg: float
    suction_bar: float
    viscosity_cst: float
    relevance_label: float
    port_compatible: bool = True
    is_padding: bool = False
    sample_weight: float = 1.0

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.manifold_shard, self.req_id, self.candidate_idx)


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    batch_id: str
    slice_index: int
    total_slices: int
    items: tuple[HydraulicRequestItem, ...]
    padding_count: int


@dataclass(frozen=True, slots=True)
class IngestedBatch:
    batch_id: str
    window: BatchWindow
    items: tuple[HydraulicRequestItem, ...]
    slices: tuple[MicroBatchSlice, ...]
    real_count: int
    padding_count: int
    incompatible_port_count: int
    shard_names: tuple[str, ...]
