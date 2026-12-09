"""Five-way parity verifier, fault replay suite, and O(N) linear tracemalloc benchmark."""

from .contracts import (
    BenchReport,
    FaultReplayReport,
    FaultScenarioResult,
    ParityReport,
)
from .service import (
    ManifoldReplayBenchService,
    generate_synthetic_pump_requests,
)

__all__ = [
    "BenchReport",
    "FaultReplayReport",
    "FaultScenarioResult",
    "ManifoldReplayBenchService",
    "ParityReport",
    "generate_synthetic_pump_requests",
]
