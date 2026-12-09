from dataclasses import replace
import unittest

from piston_pump_rank.hydraulic_req_in import BatchWindow
from piston_pump_rank.manifold_replay_bench import (
    ManifoldReplayBenchService,
    generate_synthetic_pump_requests,
)
from piston_pump_rank.pump_ckpt_wal import PumpCkptWalService


class TestManifoldReplayBench(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = ManifoldReplayBenchService()
        self.wal = PumpCkptWalService(":memory:")
        self.policy = self.wal.active_policy()

    def tearDown(self) -> None:
        self.wal.close()

    def test_five_way_parity_and_padding_invariance(self) -> None:
        base_ts = 1_760_000_000_000
        items = generate_synthetic_pump_requests(28, seed=108, base_ts=base_ts)
        window = BatchWindow(window_start_ms=base_ts, window_end_ms=base_ts + 5000)
        report = self.bench.verify_five_way_parity(items, window, self.policy, micro_batch_size=4)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_grad_diff, 1e-12)
        self.assertEqual(len(set(report.tree_digests.values())), 1)

    def test_five_way_parity_holds_under_large_pressure_offset(self) -> None:
        base_ts = 1_760_000_000_000
        items = generate_synthetic_pump_requests(20, seed=209, base_ts=base_ts, pressure_offset=1e11)
        window = BatchWindow(window_start_ms=base_ts, window_end_ms=base_ts + 5000)
        report = self.bench.verify_five_way_parity(items, window, self.policy, micro_batch_size=3)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_diff, 1e-12)

    def test_linear_bench_reports_tracemalloc_and_linear_scaling(self) -> None:
        report = self.bench.run_linear_bench(items_count=300, batch_size=30)
        self.assertEqual(report.items_count, 300)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertIsInstance(report.linear_ok, bool)

    def test_fault_replay_suite_passes_all_drills(self) -> None:
        report = self.bench.run_fault_replay()
        self.assertTrue(report.passed)
        self.assertEqual(report.passed_scenarios, report.total_scenarios)
        self.assertGreaterEqual(report.total_scenarios, 6)

    def test_synthetic_generator_deterministic_across_calls(self) -> None:
        a = generate_synthetic_pump_requests(12, seed=55)
        b = generate_synthetic_pump_requests(12, seed=55)
        self.assertEqual(a, b)

    def test_five_way_parity_with_incompatible_ports_injected(self) -> None:
        base_ts = 1_760_000_000_000
        items = generate_synthetic_pump_requests(16, seed=77, base_ts=base_ts)
        items[3] = replace(items[3], port_compatible=False, sample_weight=9.0)
        items[9] = replace(items[9], port_compatible=False, sample_weight=9.0)
        window = BatchWindow(window_start_ms=base_ts, window_end_ms=base_ts + 5000)
        report = self.bench.verify_five_way_parity(items, window, self.policy, micro_batch_size=4)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_diff, 1e-12)


if __name__ == "__main__":
    unittest.main()
