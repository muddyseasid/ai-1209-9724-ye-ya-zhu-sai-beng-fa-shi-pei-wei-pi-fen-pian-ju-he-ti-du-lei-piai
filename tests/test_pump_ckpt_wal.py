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
                request_digest="req-same",
            )
            self.assertEqual(r1.status, "COMMITTED")
            r2 = wal.commit_step(
                batch_id="batch-idem",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-same",
                new_weights=(0.45, -0.15, 0.32, 0.21, -0.11, 0.27),
                request_digest="req-same",
            )
            self.assertEqual(r2.status, "IDEMPOTENT_REPLAY")
            self.assertEqual(r2.new_revision, r1.new_revision)
        finally:
            wal.close()

    def test_retry_with_same_request_replays_despite_new_proposal_digest(self) -> None:
        """Regression: an exact retry recomputes the proposal against the moved ledger head,
        so the proposal digest differs; idempotency must key on the request digest instead."""
        wal = PumpCkptWalService(":memory:")
        try:
            p1 = wal.active_policy()
            r1 = wal.commit_step(
                batch_id="batch-retry",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="proposal-at-r1",
                new_weights=(0.45, -0.15, 0.32, 0.21, -0.11, 0.27),
                request_digest="req-retry",
            )
            p2 = wal.active_policy()
            self.assertEqual(p2.revision, p1.revision + 1)
            r2 = wal.commit_step(
                batch_id="batch-retry",
                policy_version=p2.policy_version,
                base_revision=p2.revision,
                payload_digest="proposal-at-r2-differs",
                new_weights=(0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
                request_digest="req-retry",
            )
            self.assertEqual(r2.status, "IDEMPOTENT_REPLAY")
            self.assertEqual(r2.new_revision, r1.new_revision)
            self.assertEqual(r2.weights, r1.weights)
            self.assertEqual(wal.summary_counts()["commits"], 1)
        finally:
            wal.close()

    def test_idempotency_conflict_raises_on_request_mismatch(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            p1 = wal.active_policy()
            wal.commit_step(
                batch_id="batch-conf",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-a",
                new_weights=p1.weights,
                request_digest="req-a",
            )
            with self.assertRaises(IdempotencyConflictError):
                wal.commit_step(
                    batch_id="batch-conf",
                    policy_version=p1.policy_version,
                    base_revision=p1.revision,
                    payload_digest="dig-b",
                    new_weights=p1.weights,
                    request_digest="req-b",
                )
            self.assertEqual(wal.summary_counts()["commits"], 1)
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

    def test_rollback_withdraws_alarms_of_frozen_batches(self) -> None:
        wal = PumpCkptWalService(":memory:")
        try:
            p1 = wal.active_policy()
            wal.commit_step(
                batch_id="batch-alarmed",
                policy_version=p1.policy_version,
                base_revision=p1.revision,
                payload_digest="dig-al",
                new_weights=(0.3, 0.3, 0.3, 0.3, 0.3, 0.3),
                quarantined_shards=("manifold-north",),
                downweighted_shards=("manifold-south",),
                request_digest="req-al",
            )
            wal.commit_step(
                batch_id="batch-quiet",
                policy_version=p1.policy_version,
                base_revision=2,
                payload_digest="dig-q",
                new_weights=(0.4, 0.4, 0.4, 0.4, 0.4, 0.4),
                request_digest="req-q",
            )
            receipt = wal.rollback_to_revision(1, reason="verify_alarm_withdrawal")
            self.assertEqual(receipt.withdrawn_alarm_batches, ("batch-alarmed",))
            events = wal.list_audit_events(limit=20)
            withdrawn = [e for e in events if e.event_type == "ALARM_WITHDRAWN"]
            self.assertEqual(len(withdrawn), 1)
            self.assertEqual(withdrawn[0].batch_id, "batch-alarmed")
            self.assertIn("manifold-north", withdrawn[0].detail)
            self.assertIn("manifold-south", withdrawn[0].detail)
            # A second rollback must not duplicate the withdrawal (batch already frozen).
            wal.rollback_to_revision(1, reason="again")
            events2 = wal.list_audit_events(limit=50)
            self.assertEqual(sum(1 for e in events2 if e.event_type == "ALARM_WITHDRAWN"), 1)
        finally:
            wal.close()

    def test_legacy_db_file_migrates_request_digest_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "legacy_wal.db")
            import sqlite3

            conn = sqlite3.connect(db_file)
            conn.executescript(
                """
                CREATE TABLE policy_revisions (
                    revision INTEGER PRIMARY KEY, policy_version TEXT NOT NULL, weights_json TEXT NOT NULL,
                    base_lr REAL NOT NULL, decay_rate REAL NOT NULL, clip_norm REAL NOT NULL, l2_reg REAL NOT NULL,
                    cavitation_bar_floor REAL NOT NULL, cavitation_quarantine_ratio REAL NOT NULL,
                    long_tail_pressure_bar REAL NOT NULL, min_scale_floor REAL NOT NULL,
                    step_index INTEGER NOT NULL, parent_revision INTEGER NOT NULL, created_at_ms INTEGER NOT NULL);
                CREATE TABLE ledger_head (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    active_revision INTEGER NOT NULL REFERENCES policy_revisions(revision));
                CREATE TABLE batch_commits (
                    batch_id TEXT PRIMARY KEY, policy_version TEXT NOT NULL, base_revision INTEGER NOT NULL,
                    new_revision INTEGER NOT NULL, payload_digest TEXT NOT NULL,
                    quarantined_json TEXT NOT NULL, downweighted_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
                CREATE TABLE frozen_batches (
                    batch_id TEXT PRIMARY KEY, frozen_at_revision INTEGER NOT NULL, reason TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
                CREATE TABLE audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, batch_id TEXT NOT NULL,
                    policy_version TEXT NOT NULL, revision INTEGER NOT NULL, detail TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
                """
            )
            conn.commit()
            conn.close()

            wal = PumpCkptWalService(db_file)
            try:
                cols = {row["name"] for row in wal._conn.execute("PRAGMA table_info(batch_commits)")}
                self.assertIn("request_digest", cols)
                p1 = wal.active_policy()
                wal.commit_step(
                    batch_id="batch-migrated",
                    policy_version=p1.policy_version,
                    base_revision=p1.revision,
                    payload_digest="dig-m",
                    new_weights=(0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
                    request_digest="req-m",
                )
                rec = wal.find_committed_batch("batch-migrated")
                self.assertIsNotNone(rec)
                self.assertEqual(rec.request_digest, "req-m")
            finally:
                wal.close()


if __name__ == "__main__":
    unittest.main()
