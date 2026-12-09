"""Top-level coordinator wiring the seven hydraulic pump ranking subpackages."""

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cavitate_risk_gate.contracts import GateDecision
from .cavitate_risk_gate.service import CavitateRiskGateService
from .flow_zero_mask.service import FlowZeroMaskService
from .hydraulic_req_in.contracts import BatchWindow, WindowViolationError
from .hydraulic_req_in.service import HydraulicReqInService
from .manifold_replay_bench.service import (
    ManifoldReplayBenchService,
    generate_synthetic_pump_requests,
)
from .manifold_tree_red.service import ManifoldTreeRedService
from .pump_ckpt_wal.contracts import PolicySnapshot, WalLedgerError
from .pump_ckpt_wal.service import PumpCkptWalService
from .valve_rank_accum.service import ValveRankAccumService


def compute_request_digest(
    *,
    batch_id: str,
    window: BatchWindow,
    expected_policy_version: Any,
    expected_base_revision: Any,
    canonical_items: Sequence[Any],
) -> str:
    """Deterministic digest of the canonical request, used as the idempotency key.

    Covers the semantic payload (batch id, time window, pinned policy coordinates and every
    canonically ordered item field). Chunking parameters are excluded on purpose: micro-batch
    slicing does not change the numerical result, so resending the same data with a different
    chunk size is the same request and must replay, not conflict.
    """
    h = hashlib.sha256()
    h.update(
        f"req|{batch_id}|{window.window_start_ms}|{window.window_end_ms}|{window.late_grace_ms}"
        f"|{expected_policy_version}|{expected_base_revision}".encode("utf-8")
    )
    for it in canonical_items:
        h.update(
            (
                "|{}|{}|{}|{}|{}|{:.17g}|{:.17g}|{:.17g}|{:.17g}|{:.17g}|{:.17g}|{:.17g}|{}|{}|{:.17g}".format(
                    it.req_id, it.manifold_shard, it.pump_series, it.candidate_idx, it.timestamp_ms,
                    it.displacement_cc, it.pressure_bar, it.flow_lpm, it.swash_deg, it.suction_bar,
                    it.viscosity_cst, it.relevance_label, int(it.port_compatible), int(it.is_padding),
                    it.sample_weight,
                )
            ).encode("utf-8")
        )
    return h.hexdigest()[:24]


def load_default_policy(config_path: Path | None = None) -> PolicySnapshot | None:
    target = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    if not target.is_file():
        return None
    raw = json.loads(target.read_text(encoding="utf-8"))
    return PolicySnapshot(
        policy_version=str(raw["policy_version"]),
        revision=1,
        weights=tuple(float(v) for v in raw["initial_weights"]),
        base_lr=float(raw["base_lr"]),
        decay_rate=float(raw["decay_rate"]),
        clip_norm=float(raw["clip_norm"]),
        l2_reg=float(raw["l2_reg"]),
        cavitation_bar_floor=float(raw["cavitation_bar_floor"]),
        cavitation_quarantine_ratio=float(raw["cavitation_quarantine_ratio"]),
        long_tail_pressure_bar=float(raw["long_tail_pressure_bar"]),
        min_scale_floor=float(raw["min_scale_floor"]),
        step_index=0,
        created_at_ms=int(time.time() * 1000),
        parent_revision=0,
    )


class PumpRankCoordinator:
    """Coordinates ingestion, masking, tree reduction, ranking step, risk gate, and WAL."""

    def __init__(self, db_path: str = ":memory:", config_path: Path | None = None) -> None:
        initial = load_default_policy(config_path)
        self.wal = PumpCkptWalService(db_path=db_path, initial_policy=initial)
        self.ingest = HydraulicReqInService()
        self.mask = FlowZeroMaskService()
        self.tree = ManifoldTreeRedService()
        self.rank = ValveRankAccumService(self.tree)
        self.gate = CavitateRiskGateService(self.wal, self.rank, self.tree)
        self.bench_suite = ManifoldReplayBenchService()

    def get_state(self) -> dict[str, Any]:
        snap = self.wal.active_policy()
        counts = self.wal.summary_counts()
        frozen = [asdict(rec) for rec in self.wal.list_frozen_batches()]
        return {
            "policy_version": snap.policy_version,
            "revision": snap.revision,
            "step_index": snap.step_index,
            "weights": list(snap.weights),
            "base_lr": snap.base_lr,
            "decay_rate": snap.decay_rate,
            "clip_norm": snap.clip_norm,
            "cavitation_bar_floor": snap.cavitation_bar_floor,
            "counts": counts,
            "frozen_batches": frozen,
        }

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        snap = self.wal.active_policy()
        events = [asdict(ev) for ev in self.wal.list_audit_events(limit=limit)]
        frozen = [asdict(rec) for rec in self.wal.list_frozen_batches()]
        return {
            "active_policy_version": snap.policy_version,
            "active_revision": snap.revision,
            "counts": self.wal.summary_counts(),
            "frozen_batches": frozen,
            "events": events,
        }

    def submit_batch(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            return 422, {"error": "validation_error", "detail": "batch_id is required"}

        raw_items = payload.get("items")
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)) or not raw_items:
            return 422, {"error": "validation_error", "detail": "items must be a non-empty array"}

        chunk_size = int(payload.get("chunk_size", 8))
        pad_tail = bool(payload.get("pad_tail", False))
        expected_policy_version = payload.get("policy_version")
        expected_base_revision = payload.get("base_revision")

        timestamps = [int(item["timestamp_ms"]) for item in raw_items if not item.get("is_padding", False)]
        default_start = min(timestamps) if timestamps else 0
        default_end = max(timestamps) if timestamps else 0
        w_start = int(payload.get("window_start_ms", default_start))
        w_end = int(payload.get("window_end_ms", default_end))
        late_grace = int(payload.get("late_grace_ms", 5000))

        try:
            window = BatchWindow(window_start_ms=w_start, window_end_ms=w_end, late_grace_ms=late_grace)
            ingested = self.ingest.ingest_batch(
                batch_id=batch_id,
                raw_items=raw_items,
                window=window,
                chunk_size=chunk_size,
                pad_tail=pad_tail,
            )
        except (WindowViolationError, KeyError, TypeError, ValueError) as exc:
            return 422, {"error": "validation_error", "detail": str(exc)}

        request_digest = compute_request_digest(
            batch_id=batch_id,
            window=window,
            expected_policy_version=expected_policy_version,
            expected_base_revision=expected_base_revision,
            canonical_items=ingested.items,
        )

        active_policy = self.wal.active_policy()
        target_policy = active_policy
        if expected_policy_version is not None or expected_base_revision is not None:
            pv = str(expected_policy_version or active_policy.policy_version)
            rev = int(expected_base_revision if expected_base_revision is not None else active_policy.revision)
            if pv != active_policy.policy_version or rev != active_policy.revision:
                target_policy = PolicySnapshot(
                    policy_version=pv,
                    revision=rev,
                    weights=active_policy.weights,
                    base_lr=active_policy.base_lr,
                    decay_rate=active_policy.decay_rate,
                    clip_norm=active_policy.clip_norm,
                    l2_reg=active_policy.l2_reg,
                    cavitation_bar_floor=active_policy.cavitation_bar_floor,
                    cavitation_quarantine_ratio=active_policy.cavitation_quarantine_ratio,
                    long_tail_pressure_bar=active_policy.long_tail_pressure_bar,
                    min_scale_floor=active_policy.min_scale_floor,
                    step_index=active_policy.step_index,
                    created_at_ms=active_policy.created_at_ms,
                    parent_revision=active_policy.parent_revision,
                )

        slice_moments = [self.mask.compute_moments(sl.items, target_policy) for sl in ingested.slices]
        merged_moments = slice_moments[0]
        for nxt in slice_moments[1:]:
            merged_moments = self.mask.merge_moments(merged_moments, nxt, target_policy.min_scale_floor)

        full_masked = self.mask.normalize_with_moments(
            batch_id=batch_id,
            items=ingested.items,
            policy=target_policy,
            moments=merged_moments,
        )
        masked_slices = [
            self.mask.normalize_with_moments(
                batch_id=batch_id,
                items=sl.items,
                policy=target_policy,
                moments=merged_moments,
            ).candidates
            for sl in ingested.slices
        ]
        accs, mean_loss = self.rank.accumulate_slices(
            batch_id=batch_id,
            slices=masked_slices,
            policy=target_policy,
        )
        proposal = self.rank.finalize_proposal(
            batch_id=batch_id,
            accumulators=accs,
            policy=target_policy,
            mean_loss=mean_loss,
        )
        decision: GateDecision = self.gate.verify_and_commit(
            masked_batch=full_masked,
            proposal=proposal,
            request_digest=request_digest,
        )
        status_code = 200 if decision.accepted else 409
        return status_code, {
            "accepted": decision.accepted,
            "status": decision.status,
            "reason": decision.reason,
            "batch_id": decision.batch_id,
            "policy_version": decision.policy_version,
            "base_revision": decision.base_revision,
            "committed_revision": decision.committed_revision,
            "active_count": full_masked.active_count,
            "padding_masked_count": full_masked.padding_masked_count,
            "incompatible_port_count": full_masked.incompatible_port_count,
            "sentinel_isolated_count": full_masked.sentinel_isolated_count,
            "quarantined_shards": list(decision.quarantined_shards),
            "downweighted_shards": list(decision.downweighted_shards),
            "weights": list(decision.updated_weights),
            "mean_loss": round(proposal.mean_loss, 6),
            "payload_digest": decision.payload_digest,
            "request_digest": request_digest,
        }

    def rollback_policy(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_revision" not in payload:
            return 422, {"error": "validation_error", "detail": "target_revision is required"}
        try:
            target_rev = int(payload["target_revision"])
            retract = payload.get("retract_batches") or ()
            reason = str(payload.get("reason", "api_rollback"))
            receipt = self.gate.retract_and_rollback(
                target_revision=target_rev,
                retract_batches=retract,
                reason=reason,
            )
            return 200, {
                "status": "ROLLED_BACK",
                "restored_revision": receipt.restored_revision,
                "restored_policy_version": receipt.restored_policy_version,
                "frozen_batches": list(receipt.frozen_batches),
                "superseded_revisions": list(receipt.superseded_revisions),
                "withdrawn_alarm_batches": list(receipt.withdrawn_alarm_batches),
                "weights": list(receipt.weights),
            }
        except (WalLedgerError, TypeError, ValueError) as exc:
            return 404, {"error": "rollback_failed", "detail": str(exc)}

    def run_demo(self) -> dict[str, Any]:
        base_ts = 1_760_000_000_000
        items = generate_synthetic_pump_requests(24, seed=9724, base_ts=base_ts)
        window = BatchWindow(window_start_ms=base_ts, window_end_ms=base_ts + 10_000, late_grace_ms=5000)
        parity = self.bench_suite.verify_five_way_parity(
            items,
            window,
            self.wal.active_policy(),
            micro_batch_size=4,
        )
        raw_payload = {
            "batch_id": "demo-batch-001",
            "chunk_size": 6,
            "pad_tail": True,
            "window_start_ms": base_ts,
            "window_end_ms": base_ts + 10_000,
            "items": [
                {
                    "req_id": it.req_id,
                    "manifold_shard": it.manifold_shard,
                    "pump_series": it.pump_series,
                    "candidate_idx": it.candidate_idx,
                    "timestamp_ms": it.timestamp_ms,
                    "displacement_cc": it.displacement_cc,
                    "pressure_bar": it.pressure_bar,
                    "flow_lpm": it.flow_lpm,
                    "swash_deg": it.swash_deg,
                    "suction_bar": it.suction_bar,
                    "viscosity_cst": it.viscosity_cst,
                    "relevance_label": it.relevance_label,
                    "port_compatible": it.port_compatible,
                    "is_padding": it.is_padding,
                    "sample_weight": it.sample_weight,
                }
                for it in items
            ],
        }
        code, commit_res = self.submit_batch(raw_payload)
        return {
            "status": "ok" if code == 200 else "degraded",
            "parity_passed": parity.passed,
            "max_weight_diff": parity.max_weight_diff,
            "max_grad_diff": parity.max_grad_diff,
            "commit": commit_res,
            "state": self.get_state(),
        }

    def close(self) -> None:
        self.wal.close()
