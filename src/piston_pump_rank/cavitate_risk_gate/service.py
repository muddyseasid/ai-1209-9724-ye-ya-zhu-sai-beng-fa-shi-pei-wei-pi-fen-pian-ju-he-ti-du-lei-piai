"""Cavitation risk quarantine, long-tail downweighting, and cross-version commit gate."""

from typing import Iterable, Sequence

from ..flow_zero_mask.contracts import MaskedBatch, MaskedCandidate
from ..manifold_tree_red.service import ManifoldTreeRedService
from ..pump_ckpt_wal.contracts import (
    FrozenBatchError,
    IdempotencyConflictError,
    PolicySnapshot,
    RollbackReceipt,
    VersionConflictError,
)
from ..pump_ckpt_wal.service import PumpCkptWalService
from ..valve_rank_accum.contracts import RankingStepProposal
from ..valve_rank_accum.service import ValveRankAccumService
from .contracts import GateDecision, ShardRiskAssessment, ShardRiskReport


class CavitateRiskGateService:
    """Enforces cavitation quarantine, long-tail preservation, and version/retraction gating."""

    def __init__(
        self,
        wal_service: PumpCkptWalService,
        rank_service: ValveRankAccumService | None = None,
        tree_service: ManifoldTreeRedService | None = None,
    ) -> None:
        self._wal = wal_service
        self._tree = tree_service or ManifoldTreeRedService()
        self._rank = rank_service or ValveRankAccumService(self._tree)

    def assess_shards(
        self,
        candidates: Sequence[MaskedCandidate],
        policy: PolicySnapshot,
    ) -> ShardRiskReport:
        by_shard: dict[str, list[MaskedCandidate]] = {}
        for cand in candidates:
            if cand.active_mask > 0.0:
                by_shard.setdefault(cand.manifold_shard, []).append(cand)

        assessments: list[ShardRiskAssessment] = []
        quarantined: list[str] = []
        downweighted: list[str] = []
        multipliers: dict[str, float] = {}

        for shard in sorted(by_shard):
            items = by_shard[shard]
            count = len(items)
            cavitating = sum(1 for c in items if c.suction_bar < policy.cavitation_bar_floor)
            ratio = cavitating / count if count > 0 else 0.0
            mean_p = sum(c.pressure_bar for c in items) / count if count > 0 else 0.0

            if ratio >= policy.cavitation_quarantine_ratio:
                disposition = "quarantined"
                mult = 0.0
                quarantined.append(shard)
            elif mean_p > policy.long_tail_pressure_bar:
                excess = (mean_p - policy.long_tail_pressure_bar) / max(policy.long_tail_pressure_bar, 1.0)
                mult = max(0.25, 1.0 / (1.0 + 1.5 * excess))
                disposition = "downweighted_long_tail"
                downweighted.append(shard)
            else:
                disposition = "accepted"
                mult = 1.0

            multipliers[shard] = mult
            assessments.append(
                ShardRiskAssessment(
                    manifold_shard=shard,
                    active_count=count,
                    cavitation_violations=cavitating,
                    cavitation_ratio=ratio,
                    mean_pressure_bar=mean_p,
                    multiplier=mult,
                    disposition=disposition,
                )
            )

        return ShardRiskReport(
            policy_version=policy.policy_version,
            base_revision=policy.revision,
            assessments=tuple(assessments),
            quarantined_shards=tuple(quarantined),
            downweighted_shards=tuple(downweighted),
            shard_multipliers=multipliers,
        )

    def verify_and_commit(
        self,
        *,
        masked_batch: MaskedBatch,
        proposal: RankingStepProposal,
        reference_proposal: RankingStepProposal | None = None,
        parity_tol: float = 1e-10,
        request_digest: str = "",
    ) -> GateDecision:
        active_policy = self._wal.active_policy()

        if self._wal.is_batch_frozen(masked_batch.batch_id):
            return GateDecision(
                batch_id=masked_batch.batch_id,
                accepted=False,
                status="REJECTED_FROZEN_BATCH",
                reason="batch_id was frozen by prior retraction or rollback",
                policy_version=proposal.policy_version,
                base_revision=proposal.base_revision,
                committed_revision=active_policy.revision,
                quarantined_shards=(),
                downweighted_shards=(),
                updated_weights=active_policy.weights,
                payload_digest=proposal.payload_digest,
            )

        committed = self._wal.find_committed_batch(masked_batch.batch_id)
        if committed is not None:
            if committed.request_digest == request_digest:
                restored = self._wal.get_revision(committed.new_revision)
                return GateDecision(
                    batch_id=masked_batch.batch_id,
                    accepted=True,
                    status="IDEMPOTENT_REPLAY",
                    reason="identical request already committed; replaying recorded receipt without re-applying",
                    policy_version=committed.policy_version,
                    base_revision=committed.base_revision,
                    committed_revision=committed.new_revision,
                    quarantined_shards=committed.quarantined_shards,
                    downweighted_shards=committed.downweighted_shards,
                    updated_weights=restored.weights if restored else active_policy.weights,
                    payload_digest=committed.payload_digest,
                )
            return GateDecision(
                batch_id=masked_batch.batch_id,
                accepted=False,
                status="REJECTED_IDEMPOTENCY_CONFLICT",
                reason="batch_id already committed with a different canonical request payload",
                policy_version=proposal.policy_version,
                base_revision=proposal.base_revision,
                committed_revision=active_policy.revision,
                quarantined_shards=(),
                downweighted_shards=(),
                updated_weights=active_policy.weights,
                payload_digest=proposal.payload_digest,
            )

        if (
            proposal.policy_version != active_policy.policy_version
            or proposal.base_revision != active_policy.revision
            or masked_batch.policy_version != active_policy.policy_version
            or masked_batch.base_revision != active_policy.revision
        ):
            return GateDecision(
                batch_id=masked_batch.batch_id,
                accepted=False,
                status="REJECTED_STALE_VERSION",
                reason=(
                    f"stale snapshot {proposal.policy_version}@r{proposal.base_revision}; "
                    f"active is {active_policy.policy_version}@r{active_policy.revision}"
                ),
                policy_version=proposal.policy_version,
                base_revision=proposal.base_revision,
                committed_revision=active_policy.revision,
                quarantined_shards=(),
                downweighted_shards=(),
                updated_weights=active_policy.weights,
                payload_digest=proposal.payload_digest,
            )

        if reference_proposal is not None:
            max_diff = max(
                (abs(a - b) for a, b in zip(proposal.updated_weights, reference_proposal.updated_weights)),
                default=0.0,
            )
            if max_diff > parity_tol:
                return GateDecision(
                    batch_id=masked_batch.batch_id,
                    accepted=False,
                    status="REJECTED_PARITY_MISMATCH",
                    reason=f"weight parity diff {max_diff:.3e} exceeds tolerance {parity_tol:.3e}",
                    policy_version=proposal.policy_version,
                    base_revision=proposal.base_revision,
                    committed_revision=active_policy.revision,
                    quarantined_shards=(),
                    downweighted_shards=(),
                    updated_weights=active_policy.weights,
                    payload_digest=proposal.payload_digest,
                )

        risk_report = self.assess_shards(masked_batch.candidates, active_policy)
        effective_proposal = proposal
        if risk_report.quarantined_shards or risk_report.downweighted_shards:
            effective_proposal = self._rank.propose_from_masked_batch(
                masked_batch,
                active_policy,
                shard_multipliers=risk_report.shard_multipliers,
            )

        if effective_proposal.active_count == 0:
            return GateDecision(
                batch_id=masked_batch.batch_id,
                accepted=False,
                status="QUARANTINED_NO_ACTIVE_SHARDS",
                reason="all shards quarantined or masked; weights preserved unchanged",
                policy_version=active_policy.policy_version,
                base_revision=active_policy.revision,
                committed_revision=active_policy.revision,
                quarantined_shards=risk_report.quarantined_shards,
                downweighted_shards=risk_report.downweighted_shards,
                updated_weights=active_policy.weights,
                payload_digest=effective_proposal.payload_digest,
            )

        try:
            receipt = self._wal.commit_step(
                batch_id=masked_batch.batch_id,
                policy_version=effective_proposal.policy_version,
                base_revision=effective_proposal.base_revision,
                payload_digest=effective_proposal.payload_digest,
                new_weights=effective_proposal.updated_weights,
                quarantined_shards=risk_report.quarantined_shards,
                downweighted_shards=risk_report.downweighted_shards,
                request_digest=request_digest,
            )
        except FrozenBatchError as exc:
            return GateDecision(
                batch_id=masked_batch.batch_id,
                accepted=False,
                status="REJECTED_FROZEN_BATCH",
                reason=str(exc),
                policy_version=effective_proposal.policy_version,
                base_revision=effective_proposal.base_revision,
                committed_revision=active_policy.revision,
                quarantined_shards=risk_report.quarantined_shards,
                downweighted_shards=risk_report.downweighted_shards,
                updated_weights=active_policy.weights,
                payload_digest=effective_proposal.payload_digest,
            )
        except IdempotencyConflictError as exc:
            return GateDecision(
                batch_id=masked_batch.batch_id,
                accepted=False,
                status="REJECTED_IDEMPOTENCY_CONFLICT",
                reason=str(exc),
                policy_version=effective_proposal.policy_version,
                base_revision=effective_proposal.base_revision,
                committed_revision=active_policy.revision,
                quarantined_shards=risk_report.quarantined_shards,
                downweighted_shards=risk_report.downweighted_shards,
                updated_weights=active_policy.weights,
                payload_digest=effective_proposal.payload_digest,
            )
        except VersionConflictError as exc:
            latest = self._wal.active_policy()
            return GateDecision(
                batch_id=masked_batch.batch_id,
                accepted=False,
                status="REJECTED_STALE_VERSION",
                reason=str(exc),
                policy_version=effective_proposal.policy_version,
                base_revision=effective_proposal.base_revision,
                committed_revision=latest.revision,
                quarantined_shards=risk_report.quarantined_shards,
                downweighted_shards=risk_report.downweighted_shards,
                updated_weights=latest.weights,
                payload_digest=effective_proposal.payload_digest,
            )

        return GateDecision(
            batch_id=masked_batch.batch_id,
            accepted=True,
            status=receipt.status,
            reason="risk checks passed and checkpoint committed",
            policy_version=receipt.policy_version,
            base_revision=receipt.previous_revision,
            committed_revision=receipt.new_revision,
            quarantined_shards=receipt.quarantined_shards,
            downweighted_shards=receipt.downweighted_shards,
            updated_weights=receipt.weights,
            payload_digest=receipt.payload_digest,
        )

    def retract_and_rollback(
        self,
        *,
        target_revision: int,
        retract_batches: Iterable[str] = (),
        reason: str = "late_order_retraction",
    ) -> RollbackReceipt:
        return self._wal.rollback_to_revision(
            target_revision,
            retract_batches=retract_batches,
            reason=reason,
        )
