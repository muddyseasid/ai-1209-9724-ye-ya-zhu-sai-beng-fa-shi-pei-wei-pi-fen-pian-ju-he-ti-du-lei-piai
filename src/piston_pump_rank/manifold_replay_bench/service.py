"""Five-way parity verification, O(N) tracemalloc bench, and fault replay harness."""

import math
import random
import time
import tracemalloc
from dataclasses import replace
from typing import Sequence

from ..cavitate_risk_gate.service import CavitateRiskGateService
from ..flow_zero_mask.service import FlowZeroMaskService
from ..hydraulic_req_in.contracts import BatchWindow, HydraulicRequestItem, WindowViolationError
from ..hydraulic_req_in.service import HydraulicReqInService, make_padding_slot
from ..manifold_tree_red.service import ManifoldTreeRedService
from ..pump_ckpt_wal.contracts import PolicySnapshot
from ..pump_ckpt_wal.service import PumpCkptWalService
from ..valve_rank_accum.service import ValveRankAccumService
from .contracts import BenchReport, FaultReplayReport, FaultScenarioResult, ParityReport


def generate_synthetic_pump_requests(
    count: int, *, seed: int = 9724, base_ts: int = 1_760_000_000_000,
    pressure_offset: float = 0.0, candidates_per_req: int = 4,
) -> list[HydraulicRequestItem]:
    rng = random.Random(seed)
    shards = ("manifold-north", "manifold-south", "manifold-east", "manifold-west")
    series = ("A4VSO", "A10VSO", "PVXS", "K3V112")
    items: list[HydraulicRequestItem] = []
    for idx in range(count):
        req_num, cand_idx = divmod(idx, candidates_per_req)
        disp = 45.0 + 18.0 * (cand_idx + 1) + rng.uniform(-2.0, 2.0)
        items.append(
            HydraulicRequestItem(
                req_id=f"REQ-{req_num:05d}",
                manifold_shard=shards[req_num % len(shards)],
                pump_series=series[(req_num + cand_idx) % len(series)],
                candidate_idx=cand_idx,
                timestamp_ms=base_ts + (idx % 2500),
                displacement_cc=disp,
                pressure_bar=pressure_offset + 180.0 + 35.0 * (req_num % 4) + rng.uniform(-5.0, 5.0),
                flow_lpm=disp * (1.2 + 0.1 * cand_idx) + rng.uniform(-1.5, 1.5),
                swash_deg=9.0 + 2.5 * cand_idx + rng.uniform(-0.4, 0.4),
                suction_bar=0.92 + 0.06 * (cand_idx % 3) + rng.uniform(-0.02, 0.02),
                viscosity_cst=32.0 + 4.0 * ((req_num + cand_idx) % 3) + rng.uniform(-0.8, 0.8),
                relevance_label=1.0 if cand_idx == (req_num % candidates_per_req) else 0.15 * cand_idx,
                sample_weight=1.0 + 0.1 * (cand_idx % 2),
            )
        )
    return items


class ManifoldReplayBenchService:
    """Runs 5-way parity checks, fault-replay drills, and linear O(N) memory/latency bench."""

    def __init__(self) -> None:
        self._ingest = HydraulicReqInService()
        self._mask = FlowZeroMaskService()
        self._tree = ManifoldTreeRedService()
        self._rank = ValveRankAccumService(self._tree)

    def _run_groups(
        self, batch_id: str, groups: Sequence[Sequence[HydraulicRequestItem]], policy: PolicySnapshot,
    ) -> tuple[tuple[float, ...], tuple[float, ...], str]:
        moments = [self._mask.compute_moments(grp, policy) for grp in groups]
        merged = moments[0]
        for nxt in moments[1:]:
            merged = self._mask.merge_moments(merged, nxt, policy.min_scale_floor)
        masked_slices = [
            self._mask.normalize_with_moments(batch_id=batch_id, items=grp, policy=policy, moments=merged).candidates
            for grp in groups
        ]
        accs, loss = self._rank.accumulate_slices(batch_id=batch_id, slices=masked_slices, policy=policy)
        prop = self._rank.finalize_proposal(batch_id=batch_id, accumulators=accs, policy=policy, mean_loss=loss)
        return prop.updated_weights, prop.mean_grad, prop.tree_digest

    def _run_chunked_mode(
        self, *, batch_id: str, items: Sequence[HydraulicRequestItem], window: BatchWindow,
        policy: PolicySnapshot, chunk_size: int, pad_tail: bool = False,
    ) -> tuple[tuple[float, ...], tuple[float, ...], str]:
        ing = self._ingest.ingest_batch(batch_id=batch_id, raw_items=items, window=window, chunk_size=chunk_size, pad_tail=pad_tail)
        return self._run_groups(batch_id, [sl.items for sl in ing.slices], policy)

    def verify_five_way_parity(
        self, items: Sequence[HydraulicRequestItem], window: BatchWindow, policy: PolicySnapshot,
        *, micro_batch_size: int = 4, seed: int = 73,
    ) -> ParityReport:
        shuffled = list(items)
        random.Random(seed).shuffle(shuffled)
        shards = self._ingest.split_by_manifold_shard(items)
        modes = {
            "single_item": self._run_chunked_mode(batch_id="p-single", items=items, window=window, policy=policy, chunk_size=1),
            "micro_batch": self._run_chunked_mode(batch_id="p-micro", items=items, window=window, policy=policy, chunk_size=micro_batch_size, pad_tail=True),
            "full_batch": self._run_chunked_mode(batch_id="p-full", items=items, window=window, policy=policy, chunk_size=max(1, len(items))),
            "shuffled_order": self._run_chunked_mode(batch_id="p-shuf", items=shuffled, window=window, policy=policy, chunk_size=micro_batch_size, pad_tail=True),
            "sharded_split": self._run_groups("p-shard", list(shards.values()), policy),
        }
        w_ref, g_ref, _ = modes["single_item"]
        max_w = max(max((abs(a - b) for a, b in zip(w_ref, val[0])), default=0.0) for val in modes.values())
        max_g = max(max((abs(a - b) for a, b in zip(g_ref, val[1])), default=0.0) for val in modes.values())
        return ParityReport(
            passed=(max_w <= 1e-12 and max_g <= 1e-12), item_count=len(items), micro_batch_size=micro_batch_size,
            max_weight_diff=max_w, max_grad_diff=max_g,
            tree_digests={k: v[2] for k, v in modes.items()}, mode_weights={k: v[0] for k, v in modes.items()},
        )

    def _measure_pipeline(self, items_count: int, batch_size: int) -> tuple[float, float, float]:
        base_ts = 1_760_000_000_000
        items = generate_synthetic_pump_requests(items_count, seed=9724 + items_count, base_ts=base_ts)
        window = BatchWindow(base_ts, base_ts + 10_000, 5000)
        wal = PumpCkptWalService(":memory:")
        try:
            policy = wal.active_policy()
            t0 = time.perf_counter()
            ing = self._ingest.ingest_batch(batch_id=f"bench-{items_count}", raw_items=items, window=window, chunk_size=batch_size)
            moments = self._mask.compute_moments(ing.items, policy)
            latencies: list[float] = []
            masked_slices = []
            for sl in ing.slices:
                st = time.perf_counter()
                masked_slices.append(self._mask.normalize_with_moments(batch_id=ing.batch_id, items=sl.items, policy=policy, moments=moments).candidates)
                latencies.append((time.perf_counter() - st) * 1000.0)
            accs, loss = self._rank.accumulate_slices(batch_id=ing.batch_id, slices=masked_slices, policy=policy)
            self._rank.finalize_proposal(batch_id=ing.batch_id, accumulators=accs, policy=policy, mean_loss=loss)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.sort()
            p95 = latencies[min(len(latencies) - 1, max(0, int(0.95 * len(latencies))))] if latencies else 0.0
            return elapsed_ms, p95, float(items_count) / max(elapsed_ms / 1000.0, 1e-6)
        finally:
            wal.close()

    def run_linear_bench(self, *, items_count: int = 1500, batch_size: int = 50) -> BenchReport:
        half_ms, _, _ = self._measure_pipeline(max(100, items_count // 2), batch_size)
        full_ms, p95_ms, throughput = self._measure_pipeline(items_count, batch_size)
        tracemalloc.start()
        try:
            self._measure_pipeline(items_count, batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        ratio = full_ms / max(half_ms, 0.01)
        return BenchReport(
            items_count=items_count, batch_size=batch_size, elapsed_ms=round(full_ms, 3),
            throughput_items_per_sec=round(throughput, 2), p95_batch_ms=round(p95_ms, 4),
            peak_memory_kib=round(peak_bytes / 1024.0, 2), half_elapsed_ms=round(half_ms, 3),
            scaling_ratio=round(ratio, 3), linear_ok=(ratio <= 3.5),
        )

    def run_fault_replay(self) -> FaultReplayReport:
        base_ts = 1_760_000_000_000
        window = BatchWindow(base_ts, base_ts + 10_000, 5000)
        wal = PumpCkptWalService(":memory:")
        try:
            policy = wal.active_policy()
            scenarios: list[FaultScenarioResult] = []
            parity = self.verify_five_way_parity(generate_synthetic_pump_requests(32, seed=11, base_ts=base_ts, pressure_offset=1e11), window, policy, micro_batch_size=5)
            scenarios.append(FaultScenarioResult("large_offset_five_way_parity", parity.passed, f"max_w_diff={parity.max_weight_diff:.3e}"))

            clean = generate_synthetic_pump_requests(16, seed=22, base_ts=base_ts)
            noisy = clean + [make_padding_slot(req_id="PAD-X", manifold_shard="manifold-north", candidate_idx=99, timestamp_ms=base_ts), replace(clean[0], candidate_idx=88, port_compatible=False, sample_weight=5.0)]
            p_clean = self._rank.propose_from_masked_batch(self._mask.normalize_with_moments(batch_id="c", items=clean, policy=policy), policy)
            p_noisy = self._rank.propose_from_masked_batch(self._mask.normalize_with_moments(batch_id="n", items=noisy, policy=policy), policy)
            w_diff = max(abs(a - b) for a, b in zip(p_clean.updated_weights, p_noisy.updated_weights))
            scenarios.append(FaultScenarioResult("padding_and_incompatible_port_zero_contribution", w_diff <= 1e-12, f"weight_diff={w_diff:.3e}"))

            const_base = [replace(clean[i % 4], req_id=f"REQ-Z{i // 2}", manifold_shard="manifold-flat", candidate_idx=i % 2, displacement_cc=80.0, pressure_bar=210.0, flow_lpm=120.0, swash_deg=12.0, suction_bar=0.95, viscosity_cst=32.0) for i in range(4)]
            const_base.append(replace(const_base[0], candidate_idx=9, displacement_cc=-999.0, pressure_bar=math.nan))
            z_mb = self._mask.normalize_with_moments(batch_id="z", items=const_base, policy=policy)
            z_ok = z_mb.sentinel_isolated_count == 1 and all(s >= policy.min_scale_floor for s in z_mb.moments.stds) and all(math.isfinite(v) for c in z_mb.candidates for v in c.norm_features)
            scenarios.append(FaultScenarioResult("zero_variance_and_sentinel_isolation", z_ok, f"isolated={z_mb.sentinel_isolated_count}"))

            future_rejected = False
            try:
                self._ingest.ingest_batch(batch_id="fut", raw_items=[replace(clean[0], timestamp_ms=window.window_end_ms + 1)], window=window)
            except WindowViolationError:
                future_rejected = True
            scenarios.append(FaultScenarioResult("future_window_leakage_rejection", future_rejected, "WindowViolationError raised"))

            gate = CavitateRiskGateService(wal, self._rank, self._tree)
            cav_items = [
                replace(it, suction_bar=0.35) if it.manifold_shard == "manifold-north" else (replace(it, pressure_bar=380.0) if it.manifold_shard == "manifold-south" else it)
                for it in generate_synthetic_pump_requests(12, seed=44, base_ts=base_ts)
            ]
            cav_mb = self._mask.normalize_with_moments(batch_id="cav-batch-1", items=cav_items, policy=policy)
            cav_prop = self._rank.propose_from_masked_batch(cav_mb, policy)
            dec = gate.verify_and_commit(masked_batch=cav_mb, proposal=cav_prop)
            scenarios.append(FaultScenarioResult("cavitation_quarantine_and_long_tail_preservation", dec.accepted and "manifold-north" in dec.quarantined_shards and "manifold-south" in dec.downweighted_shards, f"q={dec.quarantined_shards}"))

            gate.retract_and_rollback(target_revision=1, retract_batches=("cav-batch-1",), reason="fault_replay")
            rep = gate.verify_and_commit(masked_batch=cav_mb, proposal=cav_prop)
            scenarios.append(FaultScenarioResult("rollback_freezes_superseded_batch", (not rep.accepted) and rep.status == "REJECTED_FROZEN_BATCH", f"status={rep.status}"))

            passed_cnt = sum(1 for s in scenarios if s.passed)
            return FaultReplayReport(passed=(passed_cnt == len(scenarios)), total_scenarios=len(scenarios), passed_scenarios=passed_cnt, scenarios=tuple(scenarios))
        finally:
            wal.close()
