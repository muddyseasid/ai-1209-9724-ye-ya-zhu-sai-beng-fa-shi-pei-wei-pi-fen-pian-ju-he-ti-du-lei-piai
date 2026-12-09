"""SQLite WAL ledger service managing policy checkpoints, idempotent commits, and rollback."""

import json
import sqlite3
import time
from pathlib import Path
from typing import Iterable

from .contracts import (
    AuditEntry,
    CommitReceipt,
    CommittedBatchRecord,
    FrozenBatchError,
    FrozenBatchRecord,
    IdempotencyConflictError,
    PolicySnapshot,
    RollbackReceipt,
    VersionConflictError,
    WalLedgerError,
)

DEFAULT_WEIGHTS = (0.42, -0.18, 0.35, 0.24, -0.12, 0.28)
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS policy_revisions (
    revision INTEGER PRIMARY KEY, policy_version TEXT NOT NULL, weights_json TEXT NOT NULL,
    base_lr REAL NOT NULL, decay_rate REAL NOT NULL, clip_norm REAL NOT NULL, l2_reg REAL NOT NULL,
    cavitation_bar_floor REAL NOT NULL, cavitation_quarantine_ratio REAL NOT NULL,
    long_tail_pressure_bar REAL NOT NULL, min_scale_floor REAL NOT NULL,
    step_index INTEGER NOT NULL, parent_revision INTEGER NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS ledger_head (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    active_revision INTEGER NOT NULL REFERENCES policy_revisions(revision));
CREATE TABLE IF NOT EXISTS batch_commits (
    batch_id TEXT PRIMARY KEY, policy_version TEXT NOT NULL, base_revision INTEGER NOT NULL,
    new_revision INTEGER NOT NULL, payload_digest TEXT NOT NULL, request_digest TEXT NOT NULL DEFAULT '',
    quarantined_json TEXT NOT NULL, downweighted_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS frozen_batches (
    batch_id TEXT PRIMARY KEY, frozen_at_revision INTEGER NOT NULL, reason TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, batch_id TEXT NOT NULL,
    policy_version TEXT NOT NULL, revision INTEGER NOT NULL, detail TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"""


class PumpCkptWalService:
    """Thread-safe SQLite WAL store for pump-valve matching versions and checkpoints."""

    def __init__(self, db_path: str = ":memory:", initial_policy: PolicySnapshot | None = None) -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA_SQL)
        self._migrate_schema()
        self._ensure_bootstrap_policy(initial_policy)

    def _migrate_schema(self) -> None:
        """Bring pre-existing database files up to the current schema (idempotent)."""
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(batch_commits)")}
        if "request_digest" not in cols:
            self._conn.execute("ALTER TABLE batch_commits ADD COLUMN request_digest TEXT NOT NULL DEFAULT ''")

    def _ensure_bootstrap_policy(self, initial_policy: PolicySnapshot | None) -> None:
        if self._conn.execute("SELECT active_revision FROM ledger_head WHERE singleton_id = 1").fetchone():
            return
        now_ms = int(time.time() * 1000)
        snap = initial_policy or PolicySnapshot(
            "pv-2026.11-r1", 1, DEFAULT_WEIGHTS, 0.08, 0.96, 2.5, 0.001, 0.72, 0.35, 315.0, 0.0001, 0, now_ms, 0
        )
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            if not self._conn.execute("SELECT active_revision FROM ledger_head WHERE singleton_id = 1").fetchone():
                self._insert_revision(snap)
                self._conn.execute("INSERT INTO ledger_head VALUES (1, ?)", (snap.revision,))
                self._append_audit("POLICY_INIT", "", snap.policy_version, snap.revision, f"dim={len(snap.weights)}", now_ms)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def _insert_revision(self, s: PolicySnapshot) -> None:
        self._conn.execute(
            "INSERT INTO policy_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (s.revision, s.policy_version, json.dumps([float(v) for v in s.weights]), s.base_lr, s.decay_rate,
             s.clip_norm, s.l2_reg, s.cavitation_bar_floor, s.cavitation_quarantine_ratio,
             s.long_tail_pressure_bar, s.min_scale_floor, s.step_index, s.parent_revision, s.created_at_ms),
        )

    def _append_audit(self, event_type: str, batch_id: str, pv: str, rev: int, detail: str, ts: int) -> None:
        self._conn.execute(
            "INSERT INTO audit_events(event_type, batch_id, policy_version, revision, detail, created_at_ms) VALUES (?, ?, ?, ?, ?, ?)",
            (event_type, batch_id, pv, rev, detail, ts),
        )

    @staticmethod
    def _row_to_snapshot(r: sqlite3.Row) -> PolicySnapshot:
        return PolicySnapshot(
            r["policy_version"], int(r["revision"]), tuple(float(v) for v in json.loads(r["weights_json"])),
            float(r["base_lr"]), float(r["decay_rate"]), float(r["clip_norm"]), float(r["l2_reg"]),
            float(r["cavitation_bar_floor"]), float(r["cavitation_quarantine_ratio"]), float(r["long_tail_pressure_bar"]),
            float(r["min_scale_floor"]), int(r["step_index"]), int(r["created_at_ms"]), int(r["parent_revision"]),
        )

    def active_policy(self) -> PolicySnapshot:
        row = self._conn.execute(
            "SELECT pr.* FROM ledger_head lh JOIN policy_revisions pr ON pr.revision = lh.active_revision WHERE lh.singleton_id = 1"
        ).fetchone()
        if row is None:
            raise WalLedgerError("ledger_head has no active policy revision")
        return self._row_to_snapshot(row)

    def get_revision(self, revision: int) -> PolicySnapshot | None:
        row = self._conn.execute("SELECT * FROM policy_revisions WHERE revision = ?", (revision,)).fetchone()
        return None if row is None else self._row_to_snapshot(row)

    def is_batch_frozen(self, batch_id: str) -> bool:
        return self._conn.execute("SELECT 1 FROM frozen_batches WHERE batch_id = ?", (batch_id,)).fetchone() is not None

    def find_committed_batch(self, batch_id: str) -> CommittedBatchRecord | None:
        row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return CommittedBatchRecord(
            row["batch_id"], row["policy_version"], int(row["base_revision"]), int(row["new_revision"]),
            row["payload_digest"], row["request_digest"],
            tuple(json.loads(row["quarantined_json"])), tuple(json.loads(row["downweighted_json"])),
            int(row["created_at_ms"]),
        )

    def list_frozen_batches(self) -> list[FrozenBatchRecord]:
        rows = self._conn.execute("SELECT * FROM frozen_batches ORDER BY created_at_ms ASC, batch_id ASC").fetchall()
        return [FrozenBatchRecord(r["batch_id"], int(r["frozen_at_revision"]), r["reason"], int(r["created_at_ms"])) for r in rows]

    def publish_policy(
        self, new_policy_version: str, *, cavitation_bar_floor: float | None = None,
        decay_rate: float | None = None, clip_norm: float | None = None, base_lr: float | None = None,
    ) -> PolicySnapshot:
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = self.active_policy()
            next_rev = int(self._conn.execute("SELECT COALESCE(MAX(revision), 0) FROM policy_revisions").fetchone()[0]) + 1
            updated = PolicySnapshot(
                new_policy_version, next_rev, cur.weights,
                cur.base_lr if base_lr is None else float(base_lr),
                cur.decay_rate if decay_rate is None else float(decay_rate),
                cur.clip_norm if clip_norm is None else float(clip_norm), cur.l2_reg,
                cur.cavitation_bar_floor if cavitation_bar_floor is None else float(cavitation_bar_floor),
                cur.cavitation_quarantine_ratio, cur.long_tail_pressure_bar, cur.min_scale_floor,
                cur.step_index, now_ms, cur.revision,
            )
            self._insert_revision(updated)
            self._conn.execute("UPDATE ledger_head SET active_revision = ? WHERE singleton_id = 1", (next_rev,))
            self._append_audit("POLICY_PUBLISH", "", new_policy_version, next_rev, f"from {cur.policy_version}@r{cur.revision}", now_ms)
            self._conn.execute("COMMIT;")
            return updated
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def commit_step(
        self, *, batch_id: str, policy_version: str, base_revision: int, payload_digest: str,
        new_weights: Iterable[float], quarantined_shards: tuple[str, ...] = (), downweighted_shards: tuple[str, ...] = (),
        request_digest: str = "",
    ) -> CommitReceipt:
        now_ms = int(time.time() * 1000)
        weights_tuple = tuple(float(v) for v in new_weights)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            frozen = self._conn.execute("SELECT reason FROM frozen_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if frozen is not None:
                self._append_audit("COMMIT_BLOCKED_FROZEN", batch_id, policy_version, base_revision, frozen["reason"], now_ms)
                self._conn.execute("COMMIT;")
                raise FrozenBatchError(f"batch {batch_id} is frozen: {frozen['reason']}")
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if existing["request_digest"] != request_digest:
                    self._append_audit(
                        "COMMIT_REJECTED_IDEMPOTENCY_CONFLICT", batch_id, policy_version, base_revision,
                        "same batch_id submitted with a different canonical request", now_ms,
                    )
                    self._conn.execute("COMMIT;")
                    raise IdempotencyConflictError(f"batch {batch_id} already committed with a different request payload")
                restored = self.get_revision(int(existing["new_revision"]))
                self._append_audit("COMMIT_IDEMPOTENT_REPLAY", batch_id, existing["policy_version"], int(existing["new_revision"]), "duplicate request suppressed", now_ms)
                self._conn.execute("COMMIT;")
                return CommitReceipt(
                    batch_id, "IDEMPOTENT_REPLAY", existing["policy_version"], int(existing["base_revision"]),
                    int(existing["new_revision"]), existing["payload_digest"], restored.weights if restored else weights_tuple,
                    tuple(json.loads(existing["quarantined_json"])), tuple(json.loads(existing["downweighted_json"])),
                )
            cur = self.active_policy()
            if policy_version != cur.policy_version or base_revision != cur.revision:
                detail = f"expected {cur.policy_version}@r{cur.revision}, got {policy_version}@r{base_revision}"
                self._append_audit("COMMIT_REJECTED_STALE", batch_id, policy_version, base_revision, detail, now_ms)
                self._conn.execute("COMMIT;")
                raise VersionConflictError(f"stale proposal {policy_version}@r{base_revision}")
            next_rev = int(self._conn.execute("SELECT COALESCE(MAX(revision), 0) FROM policy_revisions").fetchone()[0]) + 1
            next_snap = PolicySnapshot(
                cur.policy_version, next_rev, weights_tuple, cur.base_lr, cur.decay_rate, cur.clip_norm, cur.l2_reg,
                cur.cavitation_bar_floor, cur.cavitation_quarantine_ratio, cur.long_tail_pressure_bar,
                cur.min_scale_floor, cur.step_index + 1, now_ms, cur.revision,
            )
            self._insert_revision(next_snap)
            self._conn.execute("UPDATE ledger_head SET active_revision = ? WHERE singleton_id = 1", (next_rev,))
            self._conn.execute(
                "INSERT INTO batch_commits"
                " (batch_id, policy_version, base_revision, new_revision, payload_digest, request_digest,"
                "  quarantined_json, downweighted_json, created_at_ms)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_id, cur.policy_version, cur.revision, next_rev, payload_digest, request_digest,
                 json.dumps(list(quarantined_shards)), json.dumps(list(downweighted_shards)), now_ms),
            )
            self._append_audit("BATCH_COMMIT", batch_id, cur.policy_version, next_rev, f"step={next_snap.step_index}", now_ms)
            self._conn.execute("COMMIT;")
            return CommitReceipt(batch_id, "COMMITTED", cur.policy_version, cur.revision, next_rev, payload_digest, weights_tuple, quarantined_shards, downweighted_shards)
        except Exception:
            try:
                self._conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise

    def rollback_to_revision(
        self, target_revision: int, *, retract_batches: Iterable[str] = (), reason: str = "operator_rollback",
    ) -> RollbackReceipt:
        now_ms = int(time.time() * 1000)
        explicit = {b.strip() for b in retract_batches if b and b.strip()}
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            target = self.get_revision(target_revision)
            if target is None:
                raise WalLedgerError(f"target_revision {target_revision} does not exist")
            sup = self._conn.execute("SELECT batch_id, new_revision FROM batch_commits WHERE new_revision > ? ORDER BY new_revision ASC", (target_revision,)).fetchall()
            sup_revs = tuple(sorted({int(r["new_revision"]) for r in sup}))
            to_freeze = sorted(explicit | {r["batch_id"] for r in sup})
            withdrawn: list[str] = []
            for batch_id in to_freeze:
                already = self._conn.execute("SELECT 1 FROM frozen_batches WHERE batch_id = ?", (batch_id,)).fetchone()
                self._conn.execute("INSERT OR IGNORE INTO frozen_batches VALUES (?, ?, ?, ?)", (batch_id, target_revision, reason, now_ms))
                if already is not None:
                    continue
                commit_row = self._conn.execute("SELECT quarantined_json, downweighted_json FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if commit_row is None:
                    continue
                q_shards = tuple(json.loads(commit_row["quarantined_json"]))
                d_shards = tuple(json.loads(commit_row["downweighted_json"]))
                if q_shards or d_shards:
                    self._append_audit(
                        "ALARM_WITHDRAWN", batch_id, target.policy_version, target_revision,
                        f"quarantined={list(q_shards)} downweighted={list(d_shards)}", now_ms,
                    )
                    withdrawn.append(batch_id)
            self._conn.execute("UPDATE ledger_head SET active_revision = ? WHERE singleton_id = 1", (target_revision,))
            self._append_audit("POLICY_ROLLBACK", ",".join(to_freeze), target.policy_version, target_revision, f"frozen={len(to_freeze)} alarms_withdrawn={len(withdrawn)}", now_ms)
            self._conn.execute("COMMIT;")
            return RollbackReceipt(target_revision, target.policy_version, tuple(to_freeze), sup_revs, target.weights, tuple(withdrawn))
        except Exception:
            try:
                self._conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise

    def list_audit_events(self, limit: int = 50) -> list[AuditEntry]:
        rows = self._conn.execute("SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall()
        return [AuditEntry(int(r["event_id"]), r["event_type"], r["batch_id"], r["policy_version"], int(r["revision"]), r["detail"], int(r["created_at_ms"])) for r in rows]

    def summary_counts(self) -> dict[str, int]:
        return {
            "revisions": int(self._conn.execute("SELECT COUNT(*) FROM policy_revisions").fetchone()[0]),
            "commits": int(self._conn.execute("SELECT COUNT(*) FROM batch_commits").fetchone()[0]),
            "frozen_batches": int(self._conn.execute("SELECT COUNT(*) FROM frozen_batches").fetchone()[0]),
        }

    def close(self) -> None:
        self._conn.close()
