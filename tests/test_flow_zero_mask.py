import math
import unittest

from piston_pump_rank.flow_zero_mask import FlowZeroMaskService
from piston_pump_rank.hydraulic_req_in import HydraulicRequestItem
from piston_pump_rank.hydraulic_req_in.service import make_padding_slot
from piston_pump_rank.pump_ckpt_wal import PumpCkptWalService


def _pump_item(
    cand: int,
    *,
    pressure: float = 200.0,
    disp: float = 80.0,
    flow: float = 110.0,
    port_ok: bool = True,
    weight: float = 1.0,
) -> HydraulicRequestItem:
    return HydraulicRequestItem(
        req_id="REQ-M",
        manifold_shard="manifold-main",
        pump_series="A4VSO",
        candidate_idx=cand,
        timestamp_ms=1000 + cand,
        displacement_cc=disp,
        pressure_bar=pressure,
        flow_lpm=flow,
        swash_deg=12.0 + cand,
        suction_bar=0.95,
        viscosity_cst=32.0,
        relevance_label=1.0 if cand == 0 else 0.1,
        port_compatible=port_ok,
        is_padding=False,
        sample_weight=weight,
    )


class TestFlowZeroMask(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = PumpCkptWalService(":memory:")
        self.policy = self.wal.active_policy()
        self.svc = FlowZeroMaskService()

    def tearDown(self) -> None:
        self.wal.close()

    def test_large_offset_moments_resist_cancellation(self) -> None:
        offset = 1e12
        items = [
            _pump_item(0, pressure=offset + 10.0, disp=offset + 1.0),
            _pump_item(1, pressure=offset + 20.0, disp=offset + 3.0),
            _pump_item(2, pressure=offset + 30.0, disp=offset + 5.0),
        ]
        stats = self.svc.compute_moments(items, self.policy)
        self.assertAlmostEqual(stats.means[1], offset + 20.0, places=4)
        self.assertAlmostEqual(stats.stds[1], math.sqrt(200.0 / 3.0), places=6)

    def test_zero_variance_column_uses_min_scale_floor(self) -> None:
        items = [
            _pump_item(0, pressure=250.0, disp=75.0, flow=120.0),
            _pump_item(1, pressure=250.0, disp=75.0, flow=120.0),
        ]
        masked = self.svc.normalize_with_moments(batch_id="flat", items=items, policy=self.policy)
        self.assertEqual(masked.moments.stds[0], self.policy.min_scale_floor)
        self.assertEqual(masked.moments.stds[1], self.policy.min_scale_floor)
        self.assertTrue(all(math.isfinite(v) for c in masked.candidates for v in c.norm_features))

    def test_sentinel_and_non_finite_units_isolated(self) -> None:
        items = [
            _pump_item(0, pressure=200.0),
            _pump_item(1, pressure=240.0),
            _pump_item(2, pressure=-999.0),
            _pump_item(3, pressure=math.nan),
            _pump_item(4, disp=-5.0),
        ]
        masked = self.svc.normalize_with_moments(batch_id="sent", items=items, policy=self.policy)
        self.assertEqual(masked.active_count, 2)
        self.assertEqual(masked.sentinel_isolated_count, 3)
        for c in masked.candidates[2:]:
            self.assertEqual(c.active_mask, 0.0)
            self.assertEqual(c.norm_features, (0.0,) * 6)

    def test_padding_and_incompatible_ports_zero_contribution(self) -> None:
        clean = [_pump_item(0, pressure=180.0), _pump_item(1, pressure=260.0)]
        dirty = clean + [
            _pump_item(2, pressure=9999.0, port_ok=False, weight=10.0),
            make_padding_slot(req_id="PAD", candidate_idx=3),
        ]
        m_clean = self.svc.normalize_with_moments(batch_id="c", items=clean, policy=self.policy)
        m_dirty = self.svc.normalize_with_moments(batch_id="d", items=dirty, policy=self.policy)
        self.assertEqual(m_dirty.padding_masked_count, 1)
        self.assertEqual(m_dirty.incompatible_port_count, 1)
        self.assertEqual(m_clean.moments.means, m_dirty.moments.means)
        self.assertEqual(m_clean.moments.stds, m_dirty.moments.stds)

    def test_merge_moments_across_shards_matches_unified(self) -> None:
        items = [_pump_item(i, pressure=160.0 + i * 25.0, disp=50.0 + i * 10.0) for i in range(6)]
        unified = self.svc.compute_moments(items, self.policy)
        left = self.svc.compute_moments(items[:2], self.policy)
        right = self.svc.compute_moments(items[2:], self.policy)
        merged = self.svc.merge_moments(left, right, self.policy.min_scale_floor)
        for a, b in zip(unified.means, merged.means):
            self.assertAlmostEqual(a, b, places=10)
        for a, b in zip(unified.stds, merged.stds):
            self.assertAlmostEqual(a, b, places=10)

    def test_mismatched_policy_version_moments_rejected(self) -> None:
        items = [_pump_item(0), _pump_item(1)]
        stats = self.svc.compute_moments(items, self.policy)
        v2 = self.wal.publish_policy("pv-2026.11-r2")
        with self.assertRaises(ValueError):
            self.svc.normalize_with_moments(batch_id="mismatch", items=items, policy=v2, moments=stats)


if __name__ == "__main__":
    unittest.main()
