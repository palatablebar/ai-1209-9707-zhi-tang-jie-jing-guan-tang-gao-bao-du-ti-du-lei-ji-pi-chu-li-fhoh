import unittest

from massecuite_grad.brix_replay_bench import BrixReplayVerifier
from massecuite_grad.pan_audit_check import PanCalibrationWorkbench
from massecuite_grad.pan_lot_intake import PanReading, canonical_pan_key
from massecuite_grad.pan_shard_collect import (
    ShardConflictError,
    ShardContributionBounds,
    ShardSessionIncompleteError,
    ShardSessionManager,
    ShardSessionVoidedError,
    UnknownShardError,
)
from massecuite_grad.sugar_rule_wal import SugarRuleLedger

BASE_TS = 1_700_000_000_000


def make_shards(records, shard_count):
    ordered = sorted(records, key=canonical_pan_key)
    quota, remainder = divmod(len(ordered), shard_count)
    shards, offset = [], 0
    for idx in range(shard_count):
        size = quota + (1 if idx < remainder else 0)
        shards.append(list(ordered[offset : offset + size]))
        offset += size
    return shards


def craft_records(pan_id, count, target, *, start_ts, weight=1.0):
    return [
        PanReading(
            pan_id=pan_id,
            lot_id="LOT-G",
            sample_ts_ms=start_ts + idx * 100,
            brix_raw=76.0,
            temp_c=68.0,
            supersaturation=1.12,
            crystal_pct=34.0,
            vacuum_kpa=-84.0,
            seeding_target=target,
            pan_weight=weight,
            seq_no=idx,
        )
        for idx in range(count)
    ]


class TestShardCollectSession(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = BrixReplayVerifier()
        self.ledger = SugarRuleLedger(":memory:")
        self.wb = PanCalibrationWorkbench(self.ledger)
        self.mgr = ShardSessionManager(self.wb)

    def tearDown(self) -> None:
        self.wb.close()

    def _open_default(self, batch_id="S-1", shard_keys=("s0", "s1", "s2"), items=37):
        return self.mgr.open_session(
            batch_id=batch_id,
            shard_keys=shard_keys,
            window_start_ms=BASE_TS,
            window_end_ms=BASE_TS + items * 120 + 1000,
            batch_size=8,
        )

    def _direct_weights(self, records, items=37, batch_size=8):
        ledger = SugarRuleLedger(":memory:")
        wb = PanCalibrationWorkbench(ledger)
        try:
            out = wb.submit_pan_batch(
                batch_id="DIRECT",
                raw_records=records,
                window_start_ms=BASE_TS,
                window_end_ms=BASE_TS + items * 120 + 1000,
                batch_size=batch_size,
            )
            return out.post_weights, out.post_bias
        finally:
            wb.close()

    def test_out_of_order_shards_match_whole_pan_direct_report(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=37, seed=31)
        shards = make_shards(records, 4)
        keys = [f"s{i}" for i in range(4)]
        self.mgr.open_session(
            batch_id="S-OO",
            shard_keys=keys,
            window_start_ms=BASE_TS,
            window_end_ms=BASE_TS + 37 * 120 + 1000,
            batch_size=8,
        )
        for key, shard in reversed(list(zip(keys, shards))):  # out-of-order continuation
            receipt = self.mgr.offer_shard("S-OO", key, shard)
            self.assertEqual(receipt.status, "accepted")
        fin = self.mgr.finalize("S-OO")
        direct_w, direct_b = self._direct_weights(records)
        self.assertEqual(fin.status, "posted")
        self.assertEqual(fin.post_weights, direct_w)
        self.assertEqual(fin.post_bias, direct_b)

    def test_shard_retry_applied_exactly_once(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=21, seed=32)
        shards = make_shards(records, 3)
        self._open_default(batch_id="S-DEDUP", items=21)
        first = self.mgr.offer_shard("S-DEDUP", "s0", shards[0])
        retry = self.mgr.offer_shard("S-DEDUP", "s0", shards[0])
        self.assertEqual(retry.status, "duplicate")
        self.assertEqual(retry.accepted_records, 0)
        snap = self.mgr.session_snapshot("S-DEDUP")
        self.assertEqual(snap.accepted_records, first.accepted_records)
        self.assertEqual(snap.duplicate_offers, 1)
        self.mgr.offer_shard("S-DEDUP", "s1", shards[1])
        self.mgr.offer_shard("S-DEDUP", "s2", shards[2])
        fin = self.mgr.finalize("S-DEDUP")
        direct_w, direct_b = self._direct_weights(records, items=21)
        self.assertEqual(fin.post_weights, direct_w)
        self.assertEqual(fin.post_bias, direct_b)
        self.assertEqual(self.ledger.get_active_state().commit_count, 1)

    def test_conflicting_shard_retry_rejected(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=21, seed=33)
        shards = make_shards(records, 3)
        self._open_default(batch_id="S-CONFLICT", items=21)
        self.mgr.offer_shard("S-CONFLICT", "s0", shards[0])
        with self.assertRaises(ShardConflictError):
            self.mgr.offer_shard("S-CONFLICT", "s0", shards[1])

    def test_unknown_shard_key_rejected(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=9, seed=34)
        self._open_default(batch_id="S-UNKNOWN", items=9)
        with self.assertRaises(UnknownShardError):
            self.mgr.offer_shard("S-UNKNOWN", "not-in-plan", records)

    def test_finalize_before_complete_rejected(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=21, seed=35)
        shards = make_shards(records, 3)
        self._open_default(batch_id="S-EARLY", items=21)
        self.mgr.offer_shard("S-EARLY", "s0", shards[0])
        with self.assertRaises(ShardSessionIncompleteError):
            self.mgr.finalize("S-EARLY")

    def test_tail_padding_keeps_direct_report_parity(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=30, seed=36)
        shards = make_shards(records, 4)
        keys = [f"s{i}" for i in range(4)]
        self.mgr.open_session(
            batch_id="S-PAD",
            shard_keys=keys,
            window_start_ms=BASE_TS,
            window_end_ms=BASE_TS + 30 * 120 + 1000,
            batch_size=8,  # 30 % 8 != 0 -> tail micro-batch is padded
        )
        for key, shard in zip(keys, shards):
            self.mgr.offer_shard("S-PAD", key, shard)
        fin = self.mgr.finalize("S-PAD")
        self.assertGreater(fin.outcome.reconciliation.pad_slots_masked, 0)
        direct_w, direct_b = self._direct_weights(records, items=30)
        self.assertEqual(fin.post_weights, direct_w)
        self.assertEqual(fin.post_bias, direct_b)

    def test_out_of_window_readings_do_not_change_result(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=25, seed=37)
        window_end = BASE_TS + 25 * 120 + 1000
        junk = [
            PanReading("PAN-A1", "LOT-FUT", window_end + 99_999, 77.0, 68.0, 1.1, 35.0, -84.0, 0.4, 1.0, seq_no=101),
            PanReading("PAN-B1", "LOT-OLD", BASE_TS - 60_000, 77.0, 68.0, 1.1, 35.0, -84.0, 0.4, 1.0, seq_no=102),
        ]
        shards = make_shards(records, 3)
        self._open_default(batch_id="S-WIN", items=25)
        receipt = self.mgr.offer_shard("S-WIN", "s0", shards[0] + junk)
        self.assertEqual(receipt.rejected_window_records, 2)
        self.mgr.offer_shard("S-WIN", "s1", shards[1])
        self.mgr.offer_shard("S-WIN", "s2", shards[2])
        fin = self.mgr.finalize("S-WIN")
        snap = self.mgr.session_snapshot("S-WIN")
        self.assertEqual(snap.accepted_records, 25)
        direct_w, direct_b = self._direct_weights(records, items=25)
        self.assertEqual(fin.post_weights, direct_w)
        self.assertEqual(fin.post_bias, direct_b)

    def test_rollback_voids_unposted_shards_immediately(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=21, seed=38)
        shards = make_shards(records, 3)
        self.ledger.publish_rule_version("pan-seed-v2", base_lr=0.12)
        self._open_default(batch_id="S-V2", items=21)
        self.assertEqual(self.mgr.session_snapshot("S-V2").rule_version, "pan-seed-v2")
        self.mgr.offer_shard("S-V2", "s0", shards[0])

        self.mgr.rollback_policy(target_version="pan-seed-v1", reason="spec_rollback")
        snap = self.mgr.session_snapshot("S-V2")
        self.assertEqual(snap.status, "voided")
        with self.assertRaises(ShardSessionVoidedError):
            self.mgr.offer_shard("S-V2", "s1", shards[1])
        with self.assertRaises(ShardSessionVoidedError):
            self.mgr.finalize("S-V2")

    def test_stale_version_session_voided_lazily_after_rule_change(self) -> None:
        records = self.verifier.generate_synthetic_lot(item_count=21, seed=39)
        shards = make_shards(records, 3)
        self._open_default(batch_id="S-LAZY", items=21)
        self.mgr.offer_shard("S-LAZY", "s0", shards[0])
        self.ledger.publish_rule_version("pan-seed-v2", base_lr=0.12)
        with self.assertRaises(ShardSessionVoidedError):
            self.mgr.offer_shard("S-LAZY", "s1", shards[1])
        self.assertEqual(self.mgr.session_snapshot("S-LAZY").status, "voided")

    def test_guidance_sends_early_when_missing_shards_cannot_flip(self) -> None:
        bounds = ShardContributionBounds(
            max_slots_per_shard=4, max_slot_weight=1.0, target_min=-1.0, target_max=1.0
        )
        self.mgr.open_session(
            batch_id="S-G-EARLY",
            shard_keys=("g0", "g1"),
            window_start_ms=BASE_TS,
            window_end_ms=BASE_TS + 10_000,
            batch_size=4,
            seeding_threshold=0.0,
            bounds=bounds,
        )
        self.mgr.offer_shard("S-G-EARLY", "g0", craft_records("PAN-A1", 4, 10.0, start_ts=BASE_TS))
        guidance = self.mgr.guidance("S-G-EARLY")
        self.assertEqual(guidance.action, "send_early")
        self.assertEqual(guidance.seed_decision, "seed")
        self.assertEqual(guidance.reason, "missing_shards_cannot_flip_decision")
        self.assertGreaterEqual(guidance.interval_low, 0.0)
        # Early decision must match the decision once every shard arrived.
        self.mgr.offer_shard("S-G-EARLY", "g1", craft_records("PAN-B1", 4, -0.5, start_ts=BASE_TS + 400))
        final = self.mgr.guidance("S-G-EARLY")
        self.assertEqual(final.action, "send_early")
        self.assertEqual(final.reason, "all_shards_collected")
        self.assertEqual(final.seed_decision, guidance.seed_decision)

    def test_guidance_waits_when_missing_shards_can_flip(self) -> None:
        bounds = ShardContributionBounds(
            max_slots_per_shard=4, max_slot_weight=1.0, target_min=-1.0, target_max=1.0
        )
        self.mgr.open_session(
            batch_id="S-G-WAIT",
            shard_keys=("g0", "g1"),
            window_start_ms=BASE_TS,
            window_end_ms=BASE_TS + 10_000,
            batch_size=4,
            seeding_threshold=0.0,
            bounds=bounds,
        )
        self.mgr.offer_shard("S-G-WAIT", "g0", craft_records("PAN-A1", 4, 0.1, start_ts=BASE_TS))
        guidance = self.mgr.guidance("S-G-WAIT")
        self.assertEqual(guidance.action, "wait_complete")
        self.assertEqual(guidance.reason, "missing_shards_may_flip_decision")
        self.assertLess(guidance.interval_low, 0.0)
        self.assertGreater(guidance.interval_high, 0.0)

    def test_guidance_does_not_post_to_ledger(self) -> None:
        self._open_default(batch_id="S-G-NOPOST", items=21)
        records = self.verifier.generate_synthetic_lot(item_count=9, seed=40)
        self.mgr.offer_shard("S-G-NOPOST", "s0", records[:9])
        before = self.ledger.get_active_state()
        self.mgr.guidance("S-G-NOPOST")
        after = self.ledger.get_active_state()
        self.assertEqual(before.commit_count, after.commit_count)
        self.assertEqual(before.active_rule.revision, after.active_rule.revision)


if __name__ == "__main__":
    unittest.main()
