from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from massecuite_grad.brix_mask_align.service import BrixMaskAligner
from massecuite_grad.crystal_merge_core.service import CrystalMergeEngine
from massecuite_grad.falsegrain_gate.service import FalseGrainGate
from massecuite_grad.pan_audit_check.service import PanCalibrationWorkbench
from massecuite_grad.pan_lot_intake.contracts import IntakeWindowPolicy, PanReading, canonical_pan_key
from massecuite_grad.pan_lot_intake.service import PanLotIngestor
from massecuite_grad.pan_shard_collect import (
    ShardContributionBounds,
    ShardSessionManager,
    ShardSessionVoidedError,
)
from massecuite_grad.sugar_rule_wal.contracts import FrozenVersionError, RuleProfile
from massecuite_grad.sugar_rule_wal.service import SugarRuleLedger
from massecuite_grad.syrup_grad_sched.service import SyrupGradScheduler

from .contracts import FaultReplaySummary, FiveWayParityReport, LinearBenchReport, ShardSessionReplaySummary


class BrixReplayVerifier:
    """Verifies five-way split invariance, O(N) scaling, and fault-injection replay."""

    def __init__(self) -> None:
        self.ingestor = PanLotIngestor()
        self.aligner = BrixMaskAligner()
        self.merger = CrystalMergeEngine()
        self.scheduler = SyrupGradScheduler()
        self.gate = FalseGrainGate(self.merger)

    def generate_synthetic_lot(
        self, *, item_count: int = 48, seed: int = 42, base_ts_ms: int = 1_700_000_000_000,
        brix_offset: float = 0.0, include_faults: bool = False, include_falsegrain: bool = False,
    ) -> list[PanReading]:
        rng = random.Random(seed)
        pans = ["PAN-A1", "PAN-A2", "PAN-B1", "PAN-B2", "PAN-C1"]
        records: list[PanReading] = []

        for idx in range(item_count):
            brix_base = 76.0 + rng.uniform(-2.5, 2.5)
            temp_c = 66.0 + rng.uniform(-3.0, 4.0)
            supersat = 1.12 + rng.uniform(-0.08, 0.14) + brix_offset
            crystal = 34.0 + rng.uniform(-6.0, 8.0) + brix_offset
            vacuum = -84.0 + rng.uniform(-4.0, 4.0)
            target = (
                0.42 * (brix_base - 76.0) + 1.35 * (supersat - brix_offset - 1.12)
                + 0.18 * (crystal - brix_offset - 34.0) - 0.09 * (vacuum + 84.0) + rng.uniform(-0.03, 0.03)
            )
            records.append(PanReading(
                pan_id=pans[idx % len(pans)], lot_id=f"LOT-{idx // 10:03d}",
                sample_ts_ms=base_ts_ms + idx * 120, brix_raw=brix_base, temp_c=temp_c,
                supersaturation=supersat, crystal_pct=crystal, vacuum_kpa=vacuum,
                seeding_target=target, pan_weight=1.0 + (idx % 3) * 0.25, is_pad=False, seq_no=idx,
            ))

        if include_faults:
            records.extend([
                PanReading("PAN-A1", "LOT-BAD-1", base_ts_ms + 50, -999.0, 68.0, 1.1, 30.0, -85.0, 0.5, 1.0, seq_no=item_count + 1),
                PanReading("PAN-B2", "LOT-BAD-2", base_ts_ms + 70, 78.0, float("nan"), 1.1, 30.0, -85.0, 0.5, 1.0, seq_no=item_count + 2),
                PanReading("PAN-C1", "LOT-FUTURE", base_ts_ms + item_count * 120 + 99_999, 77.5, 68.0, 1.15, 35.0, -84.0, 0.4, 1.0, seq_no=item_count + 3),
            ])
        if include_falsegrain:
            for k in range(6):
                records.append(PanReading(
                    "PAN-FG", "LOT-FG-9", base_ts_ms + (k + 1) * 100, 77.0 + k * 0.2,
                    67.5, 1.15, 35.0, -84.0, 28.0 + k * 1.5, 1.0, seq_no=item_count + 10 + k,
                ))
        return records

    def _run_mode(self, batches: Sequence[Sequence[PanReading]], moments, rule: RuleProfile, prefix: str):
        shards = [
            self.merger.build_shard(self.aligner.align_batch(chunk, rule, moments=moments), shard_id=f"{prefix}-{idx}")
            for idx, chunk in enumerate(batches)
        ]
        merged = self.merger.merge_shards(shards, merged_id=f"{prefix}-all", rule_version=rule.rule_version)
        ridge = self.merger.solve_ridge(merged, rule)
        next_state, _ = self.scheduler.step_via_shards(shards, self.scheduler.initial_state(rule), rule)
        return ridge, next_state

    def verify_five_way_parity(
        self, readings: Sequence[PanReading], rule: RuleProfile, *, batch_size: int = 7, shuffle_seed: int = 99,
    ) -> FiveWayParityReport:
        moments = self.aligner.compute_moments(readings, rule)
        single_slices = self.ingestor.slice_micro_batches(readings, batch_size=1, pad_to_full=False)
        micro_slices = self.ingestor.slice_micro_batches(readings, batch_size=batch_size, pad_to_full=True)
        full_slices = self.ingestor.slice_micro_batches(readings, batch_size=max(1, len(readings)), pad_to_full=False)

        shuffled = list(readings)
        random.Random(shuffle_seed).shuffle(shuffled)
        shuf_step = max(2, batch_size - 2)
        modes = {
            "single_item": [sl.readings for sl in single_slices],
            "micro_batch": [sl.readings for sl in micro_slices],
            "full_batch": [sl.readings for sl in full_slices],
            "shuffled": [shuffled[i : i + shuf_step] for i in range(0, len(shuffled), shuf_step)],
            "pan_sharded": list(self.ingestor.group_by_pan(readings).values()),
        }

        ridge_results, step_results = {}, {}
        for mode_name, chunks in modes.items():
            ridge_results[mode_name], step_results[mode_name] = self._run_mode(chunks, moments, rule, mode_name)

        ref_r, ref_s = ridge_results["full_batch"], step_results["full_batch"]
        max_r_diff, max_s_diff, mode_w, mode_b = 0.0, 0.0, {}, {}
        for name in modes:
            cand_r, cand_s = ridge_results[name], step_results[name]
            mode_w[name], mode_b[name] = cand_r.weights, cand_r.bias
            r_chk = self.gate.check_cross_batch_parity(
                reference_weights=ref_r.weights, candidate_weights=cand_r.weights,
                reference_bias=ref_r.bias, candidate_bias=cand_r.bias,
            )
            s_chk = self.gate.check_cross_batch_parity(
                reference_weights=ref_s.weights, candidate_weights=cand_s.weights,
                reference_bias=ref_s.bias, candidate_bias=cand_s.bias,
            )
            max_r_diff = max(max_r_diff, r_chk.max_abs_diff)
            max_s_diff = max(max_s_diff, s_chk.max_abs_diff)

        return FiveWayParityReport(
            passed=(max_r_diff <= 1e-9 and max_s_diff <= 1e-9),
            max_ridge_diff=max_r_diff, max_step_diff=max_s_diff,
            mode_weights=mode_w, mode_biases=mode_b, active_count=moments.active_count,
        )

    def _run_bench_pass(self, items: int, batch_size: int, seed: int) -> tuple[float, float, float, float]:
        rule = RuleProfile(rule_version="bench-v1", revision=1)
        readings = self.generate_synthetic_lot(item_count=items, seed=seed)
        policy = IntakeWindowPolicy(1_700_000_000_000, 1_700_000_000_000 + items * 200, micro_batch_size=batch_size)
        t0 = time.perf_counter()
        intake = self.ingestor.ingest_records(readings, policy)
        slices = self.ingestor.slice_micro_batches(intake.accepted, batch_size=batch_size, pad_to_full=True)
        moments = self.aligner.compute_moments(intake.accepted, rule)

        batch_latencies: list[float] = []
        shards = []
        for idx, sl in enumerate(slices):
            bt0 = time.perf_counter()
            shards.append(self.merger.build_shard(self.aligner.align_batch(sl.readings, rule, moments=moments), shard_id=f"b-{idx}"))
            batch_latencies.append((time.perf_counter() - bt0) * 1000.0)

        merged = self.merger.merge_shards(shards, merged_id="bench-merged", rule_version=rule.rule_version)
        ridge = self.merger.solve_ridge(merged, rule)
        _ = self.scheduler.step_via_shards(shards, self.scheduler.initial_state(rule), rule)
        total_ms = (time.perf_counter() - t0) * 1000.0
        batch_latencies.sort()
        p95_idx = min(len(batch_latencies) - 1, max(0, int(0.95 * len(batch_latencies)) - 1))
        return total_ms, (batch_latencies[p95_idx] if batch_latencies else 0.0), ridge.fraction_decimal_gap, float(len(intake.accepted))

    def run_linear_bench(self, *, items: int = 1500, batch_size: int = 50, seed: int = 7) -> LinearBenchReport:
        small_n = max(25, items // 5)
        small_ms, _, _, _ = self._run_bench_pass(small_n, max(5, batch_size // 2), seed + 1)
        elapsed_ms, p95_ms, gap, count = self._run_bench_pass(items, batch_size, seed)

        tracemalloc.start()
        try:
            _ = self._run_bench_pass(min(items, 200), batch_size, seed)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        scale = items / max(1, small_n)
        linear_ok = (elapsed_ms / max(0.05, small_ms)) <= scale * 3.0
        return LinearBenchReport(
            items=items, batch_size=batch_size, elapsed_ms=round(elapsed_ms, 3),
            items_per_sec=round(count / max(1e-6, elapsed_ms / 1000.0), 2),
            p95_batch_ms=round(p95_ms, 3), peak_memory_kb=round(peak_bytes / 1024.0, 2),
            linear_ratio_ok=linear_ok, parity_diff=gap,
        )

    def run_fault_replay(self, *, seed: int = 19) -> FaultReplaySummary:
        rule = RuleProfile(rule_version="pan-seed-v1", revision=1)
        clean = self.generate_synthetic_lot(item_count=35, seed=seed)
        parity = self.verify_five_way_parity(clean, rule, batch_size=6, shuffle_seed=seed)
        moments_clean = self.aligner.compute_moments(clean, rule)
        moments_shift = self.aligner.compute_moments(self.generate_synthetic_lot(item_count=35, seed=seed, brix_offset=1_000_000.0), rule)
        offset_diff = max(abs(a - b) for a, b in zip(moments_clean.stds, moments_shift.stds))

        pad_only_slices = self.ingestor.slice_micro_batches(clean[:1], batch_size=4, pad_to_full=True)
        pad_slots = [s for s in pad_only_slices[0].readings if s.is_pad]
        pad_shard = self.merger.build_shard(self.aligner.align_batch(pad_slots, rule, moments=moments_clean), shard_id="pad-only")
        init_state = self.scheduler.initial_state(rule)
        pad_next, pad_receipt = self.scheduler.step_via_shards((pad_shard,), init_state, rule)
        all_pad_delta = sum(abs(a - b) for a, b in zip(init_state.weights, pad_next.weights)) + (0.0 if not pad_receipt.applied else 1.0)

        ledger = SugarRuleLedger(":memory:")
        wb = PanCalibrationWorkbench(ledger)
        try:
            mixed = self.generate_synthetic_lot(item_count=30, seed=seed + 3, include_faults=True, include_falsegrain=True)
            base_ts = 1_700_000_000_000
            out1 = wb.submit_pan_batch(batch_id="FG-BATCH-1", raw_records=mixed, window_start_ms=base_ts, window_end_ms=base_ts + 5600, batch_size=8)
            v2 = ledger.publish_rule_version("pan-seed-v2", base_lr=0.12)
            out2 = wb.submit_pan_batch(batch_id="FG-BATCH-2", raw_records=clean, window_start_ms=base_ts, window_end_ms=base_ts + 6200, batch_size=8, expected_revision=v2.revision)
            rb = wb.rollback_policy(target_version="pan-seed-v1", retract_pans=("PAN-B1",), reason="fault_replay_retraction")

            stale_blocked = False
            try:
                wb.submit_pan_batch(batch_id="FG-STALE", raw_records=clean, window_start_ms=base_ts, window_end_ms=base_ts + 6200, rule_version="pan-seed-v2", expected_revision=out2.revision)
            except FrozenVersionError:
                stale_blocked = True

            out3 = wb.submit_pan_batch(batch_id="FG-BATCH-3", raw_records=clean, window_start_ms=base_ts, window_end_ms=base_ts + 6200, batch_size=8)
            retracted_isolated = "PAN-B1" in out3.reconciliation.retracted_pans
        finally:
            wb.close()

        ok = (
            parity.passed and offset_diff < 1e-6 and math.isclose(all_pad_delta, 0.0, abs_tol=1e-12)
            and out1.reconciliation.fault_slots_isolated >= 2 and out1.reconciliation.rejected_window_records >= 1
            and "PAN-FG" in out1.reconciliation.quarantined_pans and "FG-BATCH-2" in rb.frozen_batches
            and stale_blocked and retracted_isolated
        )
        return FaultReplaySummary(
            passed=bool(ok), five_way_max_diff=max(parity.max_ridge_diff, parity.max_step_diff),
            large_offset_diff=offset_diff, all_pad_delta=all_pad_delta,
            isolated_faults=out1.reconciliation.fault_slots_isolated,
            rejected_window_items=out1.reconciliation.rejected_window_records,
            quarantined_pans=out1.reconciliation.quarantined_pans,
            frozen_batches_after_rollback=rb.frozen_batches,
            stale_commit_blocked=stale_blocked, retracted_pan_isolated=retracted_isolated,
        )

    @staticmethod
    def _peak_memory_kb(fn) -> float:
        tracemalloc.start()
        try:
            fn()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak_bytes / 1024.0

    def run_shard_session_replay(
        self, *, items: int = 1200, batch_size: int = 56, shard_count: int = 6, seed: int = 23,
        throughput_budget: float = 3.0, memory_budget: float = 3.0,
    ) -> ShardSessionReplaySummary:
        """Replays sharded brix reporting vs whole-pan direct reporting.

        Verifies: idempotent shard retries, out-of-order continuation, tail
        padding, out-of-window rejection, rollback voiding of unposted shards,
        guidance gating (send early only when missing shards cannot flip the
        seeding decision), and production time/peak-memory budgets.
        """
        base_ts = 1_700_000_000_000
        window_start, window_end = base_ts, base_ts + items * 120
        readings = self.generate_synthetic_lot(item_count=items, seed=seed, base_ts_ms=base_ts)
        junk = [
            PanReading("PAN-A1", "LOT-FUTURE", window_end + 99_999, 77.0, 68.0, 1.1, 35.0, -84.0, 0.4, 1.0, seq_no=items + 1),
            PanReading("PAN-B1", "LOT-EXPIRED", window_start - 60_000, 77.0, 68.0, 1.1, 35.0, -84.0, 0.4, 1.0, seq_no=items + 2),
        ]
        full_stream = list(readings) + junk

        ordered = sorted(readings, key=canonical_pan_key)
        quota, remainder = divmod(len(ordered), shard_count)
        shards: list[list[PanReading]] = []
        offset = 0
        for idx in range(shard_count):
            size = quota + (1 if idx < remainder else 0)
            shards.append(list(ordered[offset : offset + size]))
            offset += size
        keys = [f"shard-{idx}" for idx in range(shard_count)]
        payloads: dict[str, list[PanReading]] = {k: list(s) for k, s in zip(keys, shards)}
        payloads[keys[0]] = payloads[keys[0]] + junk  # out-of-window readings ride a shard
        max_shard_slots = max(len(s) for s in shards)

        ledger = SugarRuleLedger(":memory:")
        wb = PanCalibrationWorkbench(ledger)
        mgr = ShardSessionManager(wb)
        ledger_direct = SugarRuleLedger(":memory:")
        wb_direct = PanCalibrationWorkbench(ledger_direct)
        try:
            t0 = time.perf_counter()
            mgr.open_session(
                batch_id="S-MAIN", shard_keys=keys,
                window_start_ms=window_start, window_end_ms=window_end,
                batch_size=batch_size, seeding_threshold=0.0,
                bounds=ShardContributionBounds(
                    max_slots_per_shard=max_shard_slots,
                    max_slot_weight=2.0, target_min=-50.0, target_max=50.0,
                ),
            )
            offer_order = list(keys)
            random.Random(seed + 1).shuffle(offer_order)  # out-of-order continuation
            head, tail = offer_order[: max(1, shard_count - 2)], offer_order[max(1, shard_count - 2) :]
            for key in head:
                mgr.offer_shard("S-MAIN", key, payloads[key])
            dup_receipt = mgr.offer_shard("S-MAIN", head[0], payloads[head[0]])  # retry: no-op
            g0 = mgr.guidance("S-MAIN")
            g_wait = mgr.guidance("S-MAIN", threshold=g0.statistic)
            g_early = mgr.guidance("S-MAIN", threshold=g0.statistic - 100.0)
            for key in tail:
                mgr.offer_shard("S-MAIN", key, payloads[key])
            g_final = mgr.guidance("S-MAIN", threshold=g0.statistic - 100.0)
            fin = mgr.finalize("S-MAIN")
            shard_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            snap = mgr.session_snapshot("S-MAIN")

            t1 = time.perf_counter()
            out_direct = wb_direct.submit_pan_batch(
                batch_id="S-DIRECT", raw_records=full_stream,
                window_start_ms=window_start, window_end_ms=window_end, batch_size=batch_size,
            )
            direct_elapsed_ms = (time.perf_counter() - t1) * 1000.0

            weight_max_diff = max(
                [abs(a - b) for a, b in zip(fin.post_weights, out_direct.post_weights)]
                + [abs(fin.post_bias - out_direct.post_bias)]
            )

            # Rule rollback must immediately void the unposted stale-version session.
            ledger.publish_rule_version("pan-seed-v2", base_lr=0.12)
            mgr.open_session(
                batch_id="S-PENDING", shard_keys=("p0", "p1"),
                window_start_ms=window_start, window_end_ms=window_end, batch_size=batch_size,
            )
            mgr.offer_shard("S-PENDING", "p0", shards[0])
            mgr.rollback_policy(target_version="pan-seed-v1", reason="shard_replay_rollback")
            # White-box check: rollback itself voided the session, not a later lazy refresh.
            rollback_voided_pending = mgr._sessions["S-PENDING"].status == "voided"
            voided_offer_blocked = False
            try:
                mgr.offer_shard("S-PENDING", "p1", shards[1])
            except ShardSessionVoidedError:
                voided_offer_blocked = True
        finally:
            wb.close()
            wb_direct.close()

        def _shard_pass() -> None:
            ledger_m = SugarRuleLedger(":memory:")
            mgr_m = ShardSessionManager(PanCalibrationWorkbench(ledger_m))
            try:
                mgr_m.open_session(
                    batch_id="S-MEM", shard_keys=keys,
                    window_start_ms=window_start, window_end_ms=window_end, batch_size=batch_size,
                )
                for key in keys:
                    mgr_m.offer_shard("S-MEM", key, payloads[key])
                mgr_m.finalize("S-MEM")
            finally:
                mgr_m.close()

        def _direct_pass() -> None:
            ledger_d = SugarRuleLedger(":memory:")
            wb_d = PanCalibrationWorkbench(ledger_d)
            try:
                wb_d.submit_pan_batch(
                    batch_id="D-MEM", raw_records=full_stream,
                    window_start_ms=window_start, window_end_ms=window_end, batch_size=batch_size,
                )
            finally:
                wb_d.close()

        shard_peak_kb = self._peak_memory_kb(_shard_pass)
        direct_peak_kb = self._peak_memory_kb(_direct_pass)
        throughput_budget_ok = shard_elapsed_ms <= max(1.0, direct_elapsed_ms * throughput_budget)
        memory_budget_ok = shard_peak_kb <= direct_peak_kb * memory_budget + 512.0

        early_guidance_consistent = (
            g_early.action == "send_early"
            and g_final.action == "send_early"
            and g_early.seed_decision == g_final.seed_decision
        )
        passed = bool(
            dup_receipt.status == "duplicate"
            and snap.accepted_records == items
            and snap.rejected_window_records == len(junk)
            and fin.outcome.reconciliation.pad_slots_masked > 0
            and weight_max_diff <= 1e-9
            and early_guidance_consistent
            and g_wait.action == "wait_complete"
            and rollback_voided_pending
            and voided_offer_blocked
            and throughput_budget_ok
            and memory_budget_ok
        )
        return ShardSessionReplaySummary(
            passed=passed, items=items, shard_count=shard_count,
            duplicate_offers=snap.duplicate_offers,
            rejected_window_items=snap.rejected_window_records,
            pad_slots_masked=fin.outcome.reconciliation.pad_slots_masked,
            weight_max_diff=weight_max_diff,
            early_guidance_consistent=early_guidance_consistent,
            wait_branch_observed=g_wait.action == "wait_complete",
            rollback_voided_pending=rollback_voided_pending,
            voided_offer_blocked=voided_offer_blocked,
            shard_elapsed_ms=round(shard_elapsed_ms, 3),
            direct_elapsed_ms=round(direct_elapsed_ms, 3),
            shard_peak_memory_kb=round(shard_peak_kb, 2),
            direct_peak_memory_kb=round(direct_peak_kb, 2),
            throughput_budget_ok=throughput_budget_ok,
            memory_budget_ok=memory_budget_ok,
        )
