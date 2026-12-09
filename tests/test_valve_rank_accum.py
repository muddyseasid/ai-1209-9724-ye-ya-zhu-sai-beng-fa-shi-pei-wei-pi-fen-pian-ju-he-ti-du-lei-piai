from dataclasses import replace
import math
import unittest

from piston_pump_rank.flow_zero_mask import FlowZeroMaskService
from piston_pump_rank.hydraulic_req_in import BatchWindow, HydraulicReqInService, HydraulicRequestItem
from piston_pump_rank.pump_ckpt_wal import PumpCkptWalService
from piston_pump_rank.valve_rank_accum import ValveRankAccumService


def _build_requests() -> list[HydraulicRequestItem]:
    items = []
    for r in range(3):
        for c in range(3):
            items.append(
                HydraulicRequestItem(
                    req_id=f"REQ-{r}",
                    manifold_shard=f"shard-{r % 2}",
                    pump_series="A10VSO",
                    candidate_idx=c,
                    timestamp_ms=1000 + r * 10 + c,
                    displacement_cc=50.0 + 20.0 * c + 5.0 * r,
                    pressure_bar=180.0 + 30.0 * c,
                    flow_lpm=95.0 + 25.0 * c,
                    swash_deg=10.0 + 2.0 * c,
                    suction_bar=0.95,
                    viscosity_cst=32.0 + 2.0 * r,
                    relevance_label=1.0 if c == (r % 3) else 0.1,
                    sample_weight=1.0 + 0.5 * (c == 0),
                )
            )
    return items


class TestValveRankAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = PumpCkptWalService(":memory:")
        self.policy = self.wal.active_policy()
        self.ingest = HydraulicReqInService()
        self.mask = FlowZeroMaskService()
        self.rank = ValveRankAccumService()

    def tearDown(self) -> None:
        self.wal.close()

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        items = _build_requests()
        window = BatchWindow(1000, 2000)
        ing_full = self.ingest.ingest_batch(batch_id="full", raw_items=items, window=window, chunk_size=len(items))
        ing_micro = self.ingest.ingest_batch(batch_id="micro", raw_items=items, window=window, chunk_size=2, pad_tail=True)

        m_full = self.mask.compute_moments(ing_full.items, self.policy)
        mb_full = self.mask.normalize_with_moments(batch_id="full", items=ing_full.items, policy=self.policy, moments=m_full)
        prop_full = self.rank.propose_from_masked_batch(mb_full, self.policy)

        micro_slices = [
            self.mask.normalize_with_moments(batch_id="micro", items=sl.items, policy=self.policy, moments=m_full).candidates
            for sl in ing_micro.slices
        ]
        accs, loss = self.rank.accumulate_slices(batch_id="micro", slices=micro_slices, policy=self.policy)
        prop_micro = self.rank.finalize_proposal(batch_id="micro", accumulators=accs, policy=self.policy, mean_loss=loss)

        for a, b in zip(prop_full.updated_weights, prop_micro.updated_weights):
            self.assertAlmostEqual(a, b, places=12)

    def test_extreme_logits_do_not_overflow_softmax(self) -> None:
        items = _build_requests()
        extreme_policy = replace(
            self.wal.publish_policy("pv-extreme"),
            weights=(5000.0, -5000.0, 5000.0, 0.0, 0.0, 0.0),
        )
        mb = self.mask.normalize_with_moments(batch_id="ext", items=items, policy=extreme_policy)
        prop = self.rank.propose_from_masked_batch(mb, extreme_policy)
        self.assertTrue(all(math.isfinite(w) for w in prop.updated_weights))
        self.assertTrue(math.isfinite(prop.mean_loss))

    def test_padding_and_incompatible_ports_zero_gradient(self) -> None:
        items = _build_requests()
        clean_mb = self.mask.normalize_with_moments(batch_id="clean", items=items, policy=self.policy)
        dirty_items = items + [
            HydraulicRequestItem(
                req_id="REQ-0",
                manifold_shard="shard-0",
                pump_series="INCOMPAT",
                candidate_idx=99,
                timestamp_ms=1001,
                displacement_cc=200.0,
                pressure_bar=350.0,
                flow_lpm=300.0,
                swash_deg=18.0,
                suction_bar=0.95,
                viscosity_cst=46.0,
                relevance_label=1.0,
                port_compatible=False,
                sample_weight=10.0,
            )
        ]
        dirty_mb = self.mask.normalize_with_moments(batch_id="dirty", items=dirty_items, policy=self.policy)
        p_clean = self.rank.propose_from_masked_batch(clean_mb, self.policy)
        p_dirty = self.rank.propose_from_masked_batch(dirty_mb, self.policy)
        for a, b in zip(p_clean.updated_weights, p_dirty.updated_weights):
            self.assertAlmostEqual(a, b, places=12)

    def test_global_l2_norm_clipping_caps_gradient_magnitude(self) -> None:
        items = _build_requests()
        tight_policy = replace(self.policy, clip_norm=0.05)
        mb = self.mask.normalize_with_moments(batch_id="clip", items=items, policy=tight_policy)
        prop = self.rank.propose_from_masked_batch(mb, tight_policy)
        self.assertLessEqual(prop.clipped_grad_norm, 0.05 + 1e-12)

    def test_decay_schedule_reduces_effective_lr_with_step_index(self) -> None:
        step0 = self.rank.effective_learning_rate(self.policy)
        step5_policy = replace(self.policy, step_index=5)
        step5 = self.rank.effective_learning_rate(step5_policy)
        self.assertAlmostEqual(step5, step0 * (self.policy.decay_rate ** 5), places=12)
        self.assertLess(step5, step0)

    def test_mismatched_accumulator_version_raises(self) -> None:
        items = _build_requests()
        mb = self.mask.normalize_with_moments(batch_id="vcheck", items=items, policy=self.policy)
        accs, loss = self.rank.accumulate_slices(batch_id="vcheck", slices=(mb.candidates,), policy=self.policy)
        v2 = self.wal.publish_policy("pv-next")
        with self.assertRaises(ValueError):
            self.rank.finalize_proposal(batch_id="vcheck", accumulators=accs, policy=v2, mean_loss=loss)


if __name__ == "__main__":
    unittest.main()
