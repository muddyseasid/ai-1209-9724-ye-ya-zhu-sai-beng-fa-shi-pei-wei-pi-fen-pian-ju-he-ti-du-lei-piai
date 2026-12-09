"""Zero-contribution masking, sentinel isolation, and anchor-shifted normalization."""

import math
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from ..hydraulic_req_in.contracts import HydraulicRequestItem
from ..pump_ckpt_wal.contracts import PolicySnapshot
from .contracts import FEATURE_COUNT, MaskedBatch, MaskedCandidate, MomentStats

SENTINEL_THRESHOLD = -900.0


def _extract_raw_vector(item: HydraulicRequestItem) -> tuple[float, ...]:
    return (
        float(item.displacement_cc), float(item.pressure_bar), float(item.flow_lpm),
        float(item.swash_deg), float(item.suction_bar), float(item.viscosity_cst),
    )


def _classify_item(item: HydraulicRequestItem) -> tuple[bool, str]:
    if item.is_padding:
        return False, "padding"
    if not item.port_compatible:
        return False, "incompatible_port"
    vec = _extract_raw_vector(item)
    if any((not math.isfinite(v)) or v <= SENTINEL_THRESHOLD for v in vec) or not (math.isfinite(item.relevance_label) and math.isfinite(item.sample_weight)):
        return False, "sentinel_non_finite"
    if item.displacement_cc <= 0.0 or item.flow_lpm <= 0.0 or item.viscosity_cst <= 0.0 or item.pressure_bar < 0.0 or item.suction_bar < 0.0 or item.sample_weight <= 0.0:
        return False, "invalid_hydraulic_bounds"
    return True, "active"


class FlowZeroMaskService:
    """Masks incompatible ports/padding and computes offset-invariant feature moments."""

    def compute_moments(self, items: Sequence[HydraulicRequestItem], policy: PolicySnapshot) -> MomentStats:
        valid_pairs = [(item, _extract_raw_vector(item)) for item in items if _classify_item(item)[0]]
        valid_pairs.sort(key=lambda pair: pair[0].canonical_key)
        if not valid_pairs:
            zeros, floors, z_dec = (0.0,) * FEATURE_COUNT, (policy.min_scale_floor,) * FEATURE_COUNT, ("0",) * FEATURE_COUNT
            return MomentStats(policy.policy_version, policy.revision, 0.0, 0, zeros, zeros, floors, z_dec, z_dec)

        anchors_f = valid_pairs[0][1]
        with localcontext() as ctx:
            ctx.prec = 34
            anchors_d = [Decimal(str(v)) for v in anchors_f]
            total_w = Decimal("0")
            sum_d = [Decimal("0") for _ in range(FEATURE_COUNT)]
            sum_sq_d = [Decimal("0") for _ in range(FEATURE_COUNT)]
            for item, vec in valid_pairs:
                w = Decimal(str(item.sample_weight))
                total_w += w
                for idx in range(FEATURE_COUNT):
                    diff = Decimal(str(vec[idx])) - anchors_d[idx]
                    sum_d[idx] += w * diff
                    sum_sq_d[idx] += w * diff * diff
            means_out, stds_out = [], []
            for idx in range(FEATURE_COUNT):
                m_delta = sum_d[idx] / total_w
                var_val = (sum_sq_d[idx] / total_w) - (m_delta * m_delta)
                means_out.append(float(anchors_d[idx] + m_delta))
                stds_out.append(max(math.sqrt(max(0.0, float(var_val))), policy.min_scale_floor))
            return MomentStats(
                policy.policy_version, policy.revision, float(total_w), len(valid_pairs), anchors_f,
                tuple(means_out), tuple(stds_out), tuple(str(v) for v in sum_d), tuple(str(v) for v in sum_sq_d),
            )

    def merge_moments(self, left: MomentStats, right: MomentStats, min_scale_floor: float) -> MomentStats:
        if left.policy_version != right.policy_version or left.base_revision != right.base_revision:
            raise ValueError("cannot merge MomentStats across mismatched policy versions or revisions")
        if left.active_count == 0:
            return right
        if right.active_count == 0:
            return left
        with localcontext() as ctx:
            ctx.prec = 34
            w_l, w_r = Decimal(str(left.total_weight)), Decimal(str(right.total_weight))
            w_tot = w_l + w_r
            means_out, stds_out, sum_d_out, sum_sq_out = [], [], [], []
            for idx in range(FEATURE_COUNT):
                a_l, a_r = Decimal(str(left.anchors[idx])), Decimal(str(right.anchors[idx]))
                s_l, s_r = Decimal(left.sum_deltas[idx]), Decimal(right.sum_deltas[idx])
                q_l, q_r = Decimal(left.sum_sq_deltas[idx]), Decimal(right.sum_sq_deltas[idx])
                shift = a_r - a_l
                s_tot = s_l + s_r + w_r * shift
                q_tot = q_l + q_r + (Decimal("2") * shift * s_r) + (w_r * shift * shift)
                m_delta = s_tot / w_tot
                means_out.append(float(a_l + m_delta))
                stds_out.append(max(math.sqrt(max(0.0, float((q_tot / w_tot) - (m_delta * m_delta)))), min_scale_floor))
                sum_d_out.append(str(s_tot))
                sum_sq_out.append(str(q_tot))
            return MomentStats(
                left.policy_version, left.base_revision, float(w_tot), left.active_count + right.active_count,
                left.anchors, tuple(means_out), tuple(stds_out), tuple(sum_d_out), tuple(sum_sq_out),
            )

    def normalize_with_moments(
        self, *, batch_id: str, items: Iterable[HydraulicRequestItem], policy: PolicySnapshot, moments: MomentStats | None = None,
    ) -> MaskedBatch:
        item_list = list(items)
        stats = moments if moments is not None else self.compute_moments(item_list, policy)
        if stats.policy_version != policy.policy_version or stats.base_revision != policy.revision:
            raise ValueError("moment stats version mismatch with active policy snapshot")
        candidates: list[MaskedCandidate] = []
        active_cnt = pad_cnt = incompat_cnt = sentinel_cnt = 0
        zeros = (0.0,) * FEATURE_COUNT
        with localcontext() as ctx:
            ctx.prec = 34
            mean_d = [Decimal(str(m)) for m in stats.means]
            std_d = [Decimal(str(max(s, policy.min_scale_floor))) for s in stats.stds]
            for item in item_list:
                ok, reason = _classify_item(item)
                if not ok:
                    if reason == "padding":
                        pad_cnt += 1
                    elif reason == "incompatible_port":
                        incompat_cnt += 1
                    else:
                        sentinel_cnt += 1
                    candidates.append(MaskedCandidate(item.req_id, item.manifold_shard, item.pump_series, item.candidate_idx, item.timestamp_ms, zeros, zeros, 0.0, 0.0, 0.0, 0.0, 0.0, reason))
                    continue
                active_cnt += 1
                raw_vec = _extract_raw_vector(item)
                norm_vec = tuple(float((Decimal(str(raw_vec[i])) - mean_d[i]) / std_d[i]) for i in range(FEATURE_COUNT))
                candidates.append(MaskedCandidate(item.req_id, item.manifold_shard, item.pump_series, item.candidate_idx, item.timestamp_ms, raw_vec, norm_vec, float(item.relevance_label), float(item.sample_weight), 1.0, float(item.suction_bar), float(item.pressure_bar), "active"))
        return MaskedBatch(batch_id, policy.policy_version, policy.revision, tuple(candidates), stats, active_cnt, pad_cnt, incompat_cnt, sentinel_cnt)
