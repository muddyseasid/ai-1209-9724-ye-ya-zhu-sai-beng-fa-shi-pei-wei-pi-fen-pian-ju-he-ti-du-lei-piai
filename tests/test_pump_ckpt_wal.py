import tempfile
import unittest
from pathlib import Path

from piston_pump_rank.pump_ckpt_wal import (
    IdempotencyConflictError,
    PumpCkptWalService,
    VersionConflictError,
    WalLedgerError,
)
from piston_pump_rank.pump_ckpt_wal.contracts import FrozenBatchError


class TestPumpCkptWal(unittest.TestCase):
    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "pump_wal.db")
            wal = PumpCkptWalService(db_file)
            p1 = wal.active_policy()
            wal.commit_step(
                batch_id="batch-persisted",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-1",
                new_weights=(0.5, -0.1, 0.3, 0.2, -0.1, 0.2),
            )
            wal.close()

            reopened = PumpCkptWalService(db_file)
            try:
                active = reopened.active_policy()
                self.assertEqual(active.revision, 2)
                self.assertEqual(active.weights[0], 0.5)
            finally:
                reopened.close()

    def test_idempotent_commit_replay_returns_existing_revision(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            p1 = wal.active_policy()
            r1 = wal.commit_step(
                batch_id="batch-idem",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-same",
                new_weights=(0.45, -0.15, 0.32, 0.21, -0.11, 0.27),
            )
            self.assertEqual(r1.status, "COMMITTED")
            r2 = wal.commit_step(
                batch_id="batch-idem",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-same",
                new_weights=(0.45, -0.15, 0.32, 0.21, -0.11, 0.27),
            )
            self.assertEqual(r2.status, "IDEMPOTENT_REPLAY")
            self.assertEqual(r2.new_revision, r1.new_revision)
        finally:
            wal.close()

    def test_idempotency_conflict_raises_on_digest_mismatch(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            p1 = wal.active_policy()
            wal.commit_step(
                batch_id="batch-conf",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-a",
                new_weights=p1.weights,
            )
            with self.assertRaises(IdempotencyConflictError):
                wal.commit_step(
                    batch_id="batch-conf",
                    policy_version=p1.policy_version,
                    base_revision=p1.revision,
                    payload_digest="dig-b",
                    new_weights=p1.weights,
                )
        finally:
            wal.close()

    def test_optimistic_lock_rejects_stale_base_revision(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            p1 = wal.active_policy()
            wal.commit_step(
                batch_id="batch-first",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-1",
                new_weights=(0.4, -0.1, 0.3, 0.2, -0.1, 0.2),
            )
            with self.assertRaises(VersionConflictError):
                wal.commit_step(
                    batch_id="batch-second",
                    policy_version=p1.policy_version,
                    base_revision=p1.revision,
                    payload_digest="dig-2",
                    new_weights=p1.weights,
                )
        finally:
            wal.close()

    def test_rollback_and_retraction_freeze_superseded_batches(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            p1 = wal.active_policy()
            r2 = wal.commit_step(
                batch_id="batch-r2",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-r2",
                new_weights=(0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
            )
            wal.commit_step(
                batch_id="batch-r3",
                policy_version=p1.policy_version,
                base_revision=r2.new_revision,
                payload_digest="dig-r3",
                new_weights=(0.2, 0.2, 0.2, 0.2, 0.2, 0.2),
            )
            receipt = wal.rollback_to_revision(1, retract_batches=("batch-late",), reason="drift_retract")
            self.assertEqual(receipt.restored_revision, 1)
            self.assertEqual(wal.active_policy().weights, p1.weights)
            self.assertEqual(set(receipt.frozen_batches), {"batch-late", "batch-r2", "batch-r3"})
            with self.assertRaises(FrozenBatchError):
                wal.commit_step(
                    batch_id="batch-r2",
                    policy_version=p1.policy_version,
                    base_revision=1,
                    payload_digest="dig-r2",
                    new_weights=(0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
                )
        finally:
            wal.close()

    def test_rollback_to_missing_revision_raises(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            with self.assertRaises(WalLedgerError):
                wal.rollback_to_revision(999)
        finally:
            wal.close()


if __name__ == "__main__":
    unittest.main()
