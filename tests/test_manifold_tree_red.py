import random
import unittest

from piston_pump_rank.flow_zero_mask import FlowZeroMaskService
from piston_pump_rank.hydraulic_req_in import HydraulicRequestItem
from piston_pump_rank.manifold_tree_red import ManifoldTreeRedService, VectorContribution
from piston_pump_rank.pump_ckpt_wal import PumpCkptWalService


class TestManifoldTreeRed(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = ManifoldTreeRedService()

    def test_order_invariance_under_random_permutations(self) -> None:
        contribs = [
            VectorContribution(
                canonical_key=(f"shard-{i % 3}", f"REQ-{i // 2}", i),
                manifold_shard=f"shard-{i % 3}",
                values=(1e10 + i * 0.25, -1e10 + i * 0.5, 0.125 * i, 1.5, -0.75, 2.0),
                weight=1.0 + 0.1 * (i % 4),
            )
            for i in range(18)
        ]
        ref = self.tree.reduce_contributions(contribs, policy_version="pv1", base_revision=1)
        shuffled = list(contribs)
        random.Random(101).shuffle(shuffled)
        alt = self.tree.reduce_contributions(shuffled, policy_version="pv1", base_revision=1)
        self.assertEqual(ref.sum_vector, alt.sum_vector)
        self.assertEqual(ref.mean_vector, alt.mean_vector)
        self.assertEqual(ref.digest, alt.digest)

    def test_shard_split_merge_matches_unified_tree(self) -> None:
        contribs = [
            VectorContribution(
                canonical_key=(f"manifold-{i % 4}", f"REQ-{i}", i),
                manifold_shard=f"manifold-{i % 4}",
                values=(float(i), float(i * 2), 0.5, -0.25, 1.0, 0.125),
                weight=1.0,
            )
            for i in range(12)
        ]
        unified = self.tree.reduce_contributions(contribs, policy_version="pv1", base_revision=2)
        by_shard = []
        for s in range(4):
            by_shard.append([c for c in contribs if c.manifold_shard == f"manifold-{s}"])
        merged = self.tree.merge_partial_results(by_shard, policy_version="pv1", base_revision=2)
        self.assertEqual(unified.sum_vector, merged.sum_vector)
        self.assertEqual(unified.digest, merged.digest)

    def test_cancellation_resistance_high_baseline_pair(self) -> None:
        contribs = [
            VectorContribution(("s1", "r1", 0), "s1", (1e15, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0),
            VectorContribution(("s1", "r1", 1), "s1", (1.25, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0),
            VectorContribution(("s1", "r1", 2), "s1", (-1e15, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0),
        ]
        res = self.tree.reduce_contributions(contribs, policy_version="pv1", base_revision=1)
        self.assertAlmostEqual(res.sum_vector[0], 1.25, places=12)

    def test_inactive_contributions_ignored_completely(self) -> None:
        active = VectorContribution(("s1", "r1", 0), "s1", (2.0, 4.0, 6.0, 8.0, 10.0, 12.0), 2.0, active=True)
        masked = VectorContribution(("s1", "r1", 1), "s1", (999.0, 999.0, 999.0, 999.0, 999.0, 999.0), 5.0, active=False)
        res = self.tree.reduce_contributions([active, masked], policy_version="pv1", base_revision=1)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.total_weight, 2.0)
        self.assertEqual(res.sum_vector, (2.0, 4.0, 6.0, 8.0, 10.0, 12.0))

    def test_empty_contributions_returns_zero_without_error(self) -> None:
        res = self.tree.reduce_contributions([], policy_version="pv1", base_revision=1)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.total_weight, 0.0)
        self.assertEqual(res.mean_vector, (0.0,) * 6)

    def test_reduce_masked_candidates_integration(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            policy = wal.active_policy()
            items = [
                HydraulicRequestItem("R1", "s1", "A4VSO", i, 1000 + i, 60.0 + i * 15, 200.0 + i * 20, 100.0 + i * 10, 12.0, 0.95, 32.0, 1.0)
                for i in range(4)
            ]
            mb = FlowZeroMaskService().normalize_with_moments(batch_id="t", items=items, policy=policy)
            res = self.tree.reduce_masked_candidates(mb.candidates, policy_version=policy.policy_version, base_revision=policy.revision)
            self.assertEqual(res.active_count, 4)
            self.assertGreaterEqual(res.tree_depth, 3)
        finally:
            wal.close()


if __name__ == "__main__":
    unittest.main()
