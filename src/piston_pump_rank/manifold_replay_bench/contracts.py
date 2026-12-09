"""Contracts for five-way numerical parity, fault replay, and linear scalability bench."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParityReport:
    passed: bool
    item_count: int
    micro_batch_size: int
    max_weight_diff: float
    max_grad_diff: float
    tree_digests: dict[str, str]
    mode_weights: dict[str, tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class BenchReport:
    items_count: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    half_elapsed_ms: float
    scaling_ratio: float
    linear_ok: bool


@dataclass(frozen=True, slots=True)
class FaultScenarioResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    passed: bool
    total_scenarios: int
    passed_scenarios: int
    scenarios: tuple[FaultScenarioResult, ...]
