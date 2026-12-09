"""Stabilized ranking logit gradients, deterministic tree accumulation, and LR decay."""

import hashlib
import math
from typing import Mapping, Sequence

from ..flow_zero_mask.contracts import FEATURE_COUNT, MaskedBatch, MaskedCandidate
from ..manifold_tree_red.contracts import VectorContribution
from ..manifold_tree_red.service import ManifoldTreeRedService
from ..pump_ckpt_wal.contracts import PolicySnapshot
from .contracts import CandidateGradient, RankingStepProposal, SliceGradAccumulator


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in vec))


def _peak_shifted_probs(logits: Sequence[float]) -> tuple[float, ...]:
    if not logits:
        return ()
    peak = max(logits)
    exps = [math.exp(max(-700.0, min(0.0, z - peak))) for z in logits]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return (1.0 / len(logits),) * len(logits)
    return tuple(val / denom for val in exps)


def _target_distribution(labels: Sequence[float]) -> tuple[float, ...]:
    if not labels:
        return ()
    pos = [max(0.0, float(v)) for v in labels]
    total = sum(pos)
    return (1.0 / len(labels),) * len(labels) if total <= 0.0 else tuple(v / total for v in pos)


class ValveRankAccumService:
    """Computes listwise valve ranking gradients with deterministic micro-batch parity."""

    def __init__(self, tree_reducer: ManifoldTreeRedService | None = None) -> None:
        self._tree = tree_reducer or ManifoldTreeRedService()

    def effective_learning_rate(self, policy: PolicySnapshot) -> float:
        return float(policy.base_lr) * (float(policy.decay_rate) ** int(policy.step_index))

    def compute_candidate_gradients(
        self,
        candidates: Sequence[MaskedCandidate],
        policy: PolicySnapshot,
        *,
        shard_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[tuple[CandidateGradient, ...], float]:
        grouped: dict[str, list[MaskedCandidate]] = {}
        ordered = sorted(
            candidates,
            key=lambda c: (0 if c.active_mask > 0.0 else 1, c.manifold_shard, c.req_id, c.candidate_idx),
        )
        for cand in ordered:
            grouped.setdefault(cand.req_id, []).append(cand)
        zeros = (0.0,) * FEATURE_COUNT
        results: list[CandidateGradient] = []
        total_loss = 0.0
        loss_weight = 0.0

        for req_id in sorted(grouped):
            group = grouped[req_id]
            active_cands: list[MaskedCandidate] = []
            for c in group:
                mult = 1.0 if shard_multipliers is None else float(shard_multipliers.get(c.manifold_shard, 1.0))
                if c.active_mask > 0.0 and c.sample_weight > 0.0 and mult > 0.0:
                    active_cands.append(c)
            if not active_cands:
                for c in group:
                    results.append(
                        CandidateGradient(
                            c.req_id, c.manifold_shard, c.candidate_idx,
                            0.0, 0.0, 0.0, 0.0, zeros, False,
                        )
                    )
                continue
            logits = [
                sum(float(w) * float(x) for w, x in zip(policy.weights, c.norm_features))
                for c in active_cands
            ]
            probs = _peak_shifted_probs(logits)
            targets = _target_distribution([c.relevance_label for c in active_cands])
            active_map: dict[tuple[str, str, int], CandidateGradient] = {}
            for c, logit, prob, target in zip(active_cands, logits, probs, targets):
                mult = 1.0 if shard_multipliers is None else float(shard_multipliers.get(c.manifold_shard, 1.0))
                eff_w = float(c.sample_weight) * mult
                g_vec = tuple(eff_w * (prob - target) * float(x) for x in c.norm_features)
                total_loss += -eff_w * target * math.log(max(prob, 1e-15))
                loss_weight += eff_w
                active_map[c.canonical_key] = CandidateGradient(
                    c.req_id, c.manifold_shard, c.candidate_idx,
                    logit, prob, target, eff_w, g_vec, True,
                )
            for c in group:
                hit = active_map.get(c.canonical_key)
                if hit is not None:
                    results.append(hit)
                else:
                    results.append(
                        CandidateGradient(
                            c.req_id, c.manifold_shard, c.candidate_idx,
                            0.0, 0.0, 0.0, 0.0, zeros, False,
                        )
                    )
        mean_loss = (total_loss / loss_weight) if loss_weight > 0.0 else 0.0
        return tuple(results), mean_loss

    def accumulate_slices(
        self, *, batch_id: str, slices: Sequence[Sequence[MaskedCandidate]], policy: PolicySnapshot,
        shard_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[list[SliceGradAccumulator], float]:
        all_grads, mean_loss = self.compute_candidate_gradients([c for sl in slices for c in sl], policy, shard_multipliers=shard_multipliers)
        grad_by_key = {(g.manifold_shard, g.req_id, g.candidate_idx): g for g in all_grads}
        accumulators = []
        for idx, sl in enumerate(slices):
            sl_grads = tuple(grad_by_key[c.canonical_key] for c in sl)
            accumulators.append(SliceGradAccumulator(batch_id, policy.policy_version, policy.revision, idx, sl_grads, sum(1 for g in sl_grads if g.active), sum(g.sample_weight for g in sl_grads if g.active)))
        return accumulators, mean_loss

    def finalize_proposal(
        self, *, batch_id: str, accumulators: Sequence[SliceGradAccumulator], policy: PolicySnapshot, mean_loss: float,
    ) -> RankingStepProposal:
        for acc in accumulators:
            if acc.policy_version != policy.policy_version or acc.base_revision != policy.revision:
                raise ValueError("slice accumulator version mismatch with active policy")
        contribs = [
            VectorContribution((g.manifold_shard, g.req_id, g.candidate_idx), g.manifold_shard, g.grad_vector, g.sample_weight, g.active)
            for acc in accumulators for g in acc.candidate_grads
        ]
        reduced = self._tree.reduce_contributions(contribs, policy_version=policy.policy_version, base_revision=policy.revision, dim=FEATURE_COUNT)
        mean_grad = (0.0,) * FEATURE_COUNT if reduced.active_count == 0 else tuple(reduced.mean_vector[i] + policy.l2_reg * policy.weights[i] for i in range(FEATURE_COUNT))
        raw_norm = _l2_norm(mean_grad)
        clipped = tuple(v * (policy.clip_norm / raw_norm) for v in mean_grad) if raw_norm > policy.clip_norm > 0.0 else mean_grad
        eff_lr = self.effective_learning_rate(policy)
        updated_weights = tuple(policy.weights[i] - eff_lr * clipped[i] for i in range(FEATURE_COUNT))
        digest_src = f"{batch_id}|{policy.policy_version}|{policy.revision}|{reduced.digest}|" + ",".join(f"{w:.12g}" for w in updated_weights)
        payload_digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:24]
        return RankingStepProposal(
            batch_id, policy.policy_version, policy.revision, policy.step_index, eff_lr,
            reduced.active_count, reduced.total_weight, raw_norm, _l2_norm(clipped),
            mean_grad, clipped, updated_weights, mean_loss, reduced.digest, payload_digest,
        )

    def propose_from_masked_batch(
        self, masked_batch: MaskedBatch, policy: PolicySnapshot, *, shard_multipliers: Mapping[str, float] | None = None,
    ) -> RankingStepProposal:
        accs, mean_loss = self.accumulate_slices(batch_id=masked_batch.batch_id, slices=(masked_batch.candidates,), policy=policy, shard_multipliers=shard_multipliers)
        return self.finalize_proposal(batch_id=masked_batch.batch_id, accumulators=accs, policy=policy, mean_loss=mean_loss)
