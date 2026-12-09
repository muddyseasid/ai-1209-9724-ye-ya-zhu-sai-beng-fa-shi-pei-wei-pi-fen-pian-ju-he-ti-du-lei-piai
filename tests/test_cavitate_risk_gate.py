from dataclasses import replace
import unittest

from piston_pump_rank.cavitate_risk_gate import CavitateRiskGateService
from piston_pump_rank.flow_zero_mask import FlowZeroMaskService
from piston_pump_rank.hydraulic_req_in import HydraulicRequestItem
from piston_pump_rank.pump_ckpt_wal import PumpCkptWalService
from piston_pump_rank.valve_rank_accum import ValveRankAccumService


def _shard_items(shard: str, suction: float, pressure: float, base_req: int) -> list[HydraulicRequestItem]:
    return [
        HydraulicRequestItem(
            req_id=f"REQ-{base_req}",
            manifold_shard=shard,
            pump_series="A4VSO",
            candidate_idx=c,
            timestamp_ms=1000 + c,
            displacement_cc=65.0 + 15.0 * c,
            pressure_bar=pressure + 10.0 * c,
            flow_lpm=110.0 + 20.0 * c,
            swash_deg=11.0 + 2.0 * c,
            suction_bar=suction,
            viscosity_cst=32.0,
            relevance_label=1.0 if c == 0 else 0.1,
        )
        for c in range(3)
    ]


class TestCavitateRiskGate(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = PumpCkptWalService(":memory:")
        self.mask = FlowZeroMaskService()
        self.rank = ValveRankAccumService()
        self.gate = CavitateRiskGateService(self.wal, self.rank)

    def tearDown(self) -> None:
        self.wal.close()

    def test_cavitation_shard_quarantined_while_long_tail_downweighted(self) -> None:
        policy = self.wal.active_policy()
        items = (
            _shard_items("shard-cav", suction=0.35, pressure=220.0, base_req=1)
            + _shard_items("shard-tail", suction=0.95, pressure=360.0, base_req=2)
            + _shard_items("shard-norm", suction=0.96, pressure=210.0, base_req=3)
        )
        mb = self.mask.normalize_with_moments(batch_id="b-risk", items=items, policy=policy)
        prop = self.rank.propose_from_masked_batch(mb, policy)
        decision = self.gate.verify_and_commit(masked_batch=mb, proposal=prop)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.quarantined_shards, ("shard-cav",))
        self.assertEqual(decision.downweighted_shards, ("shard-tail",))

    def test_all_shards_quarantined_preserves_weights(self) -> None:
        policy = self.wal.active_policy()
        items = _shard_items("shard-cav", suction=0.30, pressure=200.0, base_req=1)
        mb = self.mask.normalize_with_moments(batch_id="b-all-cav", items=items, policy=policy)
        prop = self.rank.propose_from_masked_batch(mb, policy)
        decision = self.gate.verify_and_commit(masked_batch=mb, proposal=prop)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.status, "QUARANTINED_NO_ACTIVE_SHARDS")
        self.assertEqual(self.wal.active_policy().weights, policy.weights)

    def test_stale_policy_version_blocks_commit_and_preserves_weights(self) -> None:
        old_policy = self.wal.active_policy()
        items = _shard_items("shard-norm", suction=0.95, pressure=210.0, base_req=1)
        mb = self.mask.normalize_with_moments(batch_id="b-stale-v", items=items, policy=old_policy)
        prop = self.rank.propose_from_masked_batch(mb, old_policy)
        self.wal.publish_policy("pv-2026.11-r2")
        decision = self.gate.verify_and_commit(masked_batch=mb, proposal=prop)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.status, "REJECTED_STALE_VERSION")
        self.assertEqual(self.wal.active_policy().weights, old_policy.weights)

    def test_stale_base_revision_blocks_commit_without_mutation(self) -> None:
        p1 = self.wal.active_policy()
        items_a = _shard_items("shard-norm", suction=0.95, pressure=210.0, base_req=1)
        items_b = _shard_items("shard-norm", suction=0.95, pressure=225.0, base_req=2)
        mb_a = self.mask.normalize_with_moments(batch_id="b-a", items=items_a, policy=p1)
        mb_b = self.mask.normalize_with_moments(batch_id="b-b", items=items_b, policy=p1)
        prop_a = self.rank.propose_from_masked_batch(mb_a, p1)
        prop_b = self.rank.propose_from_masked_batch(mb_b, p1)

        dec_a = self.gate.verify_and_commit(masked_batch=mb_a, proposal=prop_a)
        self.assertTrue(dec_a.accepted)
        dec_b = self.gate.verify_and_commit(masked_batch=mb_b, proposal=prop_b)
        self.assertFalse(dec_b.accepted)
        self.assertEqual(dec_b.status, "REJECTED_STALE_VERSION")

    def test_parity_mismatch_rejected_before_commit(self) -> None:
        policy = self.wal.active_policy()
        items = _shard_items("shard-norm", suction=0.95, pressure=210.0, base_req=1)
        mb = self.mask.normalize_with_moments(batch_id="b-par", items=items, policy=policy)
        prop = self.rank.propose_from_masked_batch(mb, policy)
        bad_ref = replace(prop, updated_weights=(9.9, 9.9, 9.9, 9.9, 9.9, 9.9))
        dec = self.gate.verify_and_commit(masked_batch=mb, proposal=prop, reference_proposal=bad_ref)
        self.assertFalse(dec.accepted)
        self.assertEqual(dec.status, "REJECTED_PARITY_MISMATCH")

    def test_retract_and_rollback_freezes_late_batch_replay(self) -> None:
        p1 = self.wal.active_policy()
        items = _shard_items("shard-norm", suction=0.95, pressure=210.0, base_req=1)
        mb = self.mask.normalize_with_moments(batch_id="b-retract", items=items, policy=p1)
        prop = self.rank.propose_from_masked_batch(mb, p1)
        dec1 = self.gate.verify_and_commit(masked_batch=mb, proposal=prop)
        self.assertTrue(dec1.accepted)

        rb = self.gate.retract_and_rollback(target_revision=1, reason="late_fault")
        self.assertEqual(rb.restored_revision, 1)
        self.assertIn("b-retract", rb.frozen_batches)

        dec_replay = self.gate.verify_and_commit(masked_batch=mb, proposal=prop)
        self.assertFalse(dec_replay.accepted)
        self.assertEqual(dec_replay.status, "REJECTED_FROZEN_BATCH")


if __name__ == "__main__":
    unittest.main()
