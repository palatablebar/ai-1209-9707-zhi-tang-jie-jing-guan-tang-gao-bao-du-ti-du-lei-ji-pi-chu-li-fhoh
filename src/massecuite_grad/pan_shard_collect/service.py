from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from typing import Iterable, Mapping

from massecuite_grad.brix_mask_align.service import BrixMaskAligner
from massecuite_grad.pan_audit_check.contracts import RollbackAuditOutcome
from massecuite_grad.pan_audit_check.service import PanCalibrationWorkbench
from massecuite_grad.pan_lot_intake.contracts import (
    IntakeWindowPolicy,
    PanReading,
    canonical_pan_key,
)
from massecuite_grad.pan_lot_intake.service import PanLotIngestor
from massecuite_grad.sugar_rule_wal.service import compute_batch_digest

from .contracts import (
    SeedingGuidance,
    ShardConflictError,
    ShardContributionBounds,
    ShardFinalizeOutcome,
    ShardOfferReceipt,
    ShardSessionError,
    ShardSessionIncompleteError,
    ShardSessionSnapshot,
    ShardSessionVoidedError,
    UnknownShardError,
)


class SeedingGuidanceGate:
    """Decides send-early vs wait-complete from the provable swing of missing shards.

    The seeding statistic is the exact weighted mean of the seeding target over
    active slots. Each missing shard can add at most
    ``max_slots_per_shard * max_slot_weight`` of weight with targets inside
    ``[target_min, target_max]``, so the final statistic is confined to a exact
    rational interval. If that interval does not straddle the seeding
    threshold, the seed/hold decision cannot be changed by the missing shards
    and guidance is sent early; otherwise the system waits for completion.
    """

    def __init__(self, aligner: BrixMaskAligner | None = None) -> None:
        self._aligner = aligner or BrixMaskAligner()

    def evaluate(
        self,
        *,
        batch_id: str,
        readings: Iterable[PanReading],
        rule,
        retracted_pans: Iterable[str],
        missing_shards: tuple[str, ...],
        bounds: ShardContributionBounds,
        threshold: float,
    ) -> SeedingGuidance:
        reading_list = list(readings)
        moments = self._aligner.compute_moments(reading_list, rule, retracted_pans=retracted_pans)
        aligned = self._aligner.align_batch(
            reading_list, rule, moments=moments, retracted_pans=retracted_pans
        )

        total_w = Fraction(0)
        weighted_target = Fraction(0)
        for slot in aligned.slots:
            if not slot.active or slot.effective_weight <= 0.0:
                continue
            w = Fraction(slot.effective_weight)
            total_w += w
            weighted_target += w * Fraction(slot.seeding_target)

        stat = weighted_target / total_w if total_w > 0 else Fraction(0)
        miss_w = (
            Fraction(bounds.max_slots_per_shard)
            * Fraction(bounds.max_slot_weight)
            * len(missing_shards)
        )
        denom = total_w + miss_w
        if denom > 0:
            low = (weighted_target + miss_w * Fraction(bounds.target_min)) / denom
            high = (weighted_target + miss_w * Fraction(bounds.target_max)) / denom
        else:
            low = high = Fraction(0)

        thr = Fraction(threshold)
        certain_seed = low >= thr
        certain_hold = high < thr
        if not missing_shards:
            action = "send_early"
            reason = "all_shards_collected"
        elif certain_seed or certain_hold:
            action = "send_early"
            reason = "missing_shards_cannot_flip_decision"
        else:
            action = "wait_complete"
            reason = "missing_shards_may_flip_decision"

        if certain_seed or (not certain_hold and stat >= thr):
            seed_decision = "seed"
        else:
            seed_decision = "hold"

        return SeedingGuidance(
            batch_id=batch_id,
            action=action,
            seed_decision=seed_decision,
            reason=reason,
            statistic=float(stat),
            interval_low=float(low),
            interval_high=float(high),
            threshold=threshold,
            received_weight=float(total_w),
            missing_weight_bound=float(miss_w),
            missing_shards=missing_shards,
        )


class _ShardSession:
    """Mutable per-batch collection state (in-memory; the WAL ledger is the durable record)."""

    def __init__(
        self,
        *,
        batch_id: str,
        rule_version: str,
        shard_keys: tuple[str, ...],
        policy: IntakeWindowPolicy,
        idempotency_key: str,
        seeding_threshold: float,
        bounds: ShardContributionBounds,
    ) -> None:
        self.batch_id = batch_id
        self.rule_version = rule_version
        self.expected_keys = shard_keys
        self.policy = policy
        self.idempotency_key = idempotency_key
        self.seeding_threshold = seeding_threshold
        self.bounds = bounds
        self.received: dict[str, str] = {}
        self.readings: list[PanReading] = []
        self.seen_reading_keys: set[tuple[str, str, int, int]] = set()
        self.status = "open"
        self.void_reason = ""
        self.duplicate_offers = 0
        self.rejected_window_records = 0
        self.final_outcome: ShardFinalizeOutcome | None = None

    def missing_keys(self) -> tuple[str, ...]:
        return tuple(k for k in self.expected_keys if k not in self.received)


class ShardSessionManager:
    """Collects pan brix shards from the batch intake until completion, then posts once.

    - Shard retries are idempotent: the same shard key with the same payload
      digest is a no-op; a conflicting payload for the same key is rejected.
    - Shards may arrive out of order; the tail shard is padded to a full
      micro-batch at finalize time, and the posted weights equal the whole-pan
      direct report because the same canonical pipeline runs over the same
      accepted record set.
    - Out-of-window readings are rejected at offer time and never enter the
      collected set, so they cannot change the result.
    - A rule rollback voids every unposted session of the stale rule version
      immediately; voided sessions reject further offers and finalization.
    """

    def __init__(
        self,
        workbench: PanCalibrationWorkbench,
        *,
        ingestor: PanLotIngestor | None = None,
        guidance_gate: SeedingGuidanceGate | None = None,
    ) -> None:
        self.workbench = workbench
        self._ingestor = ingestor or PanLotIngestor()
        self._gate = guidance_gate or SeedingGuidanceGate()
        self._sessions: dict[str, _ShardSession] = {}

    def close(self) -> None:
        self.workbench.close()

    def open_session(
        self,
        *,
        batch_id: str,
        shard_keys: Iterable[str] | None = None,
        shard_count: int | None = None,
        window_start_ms: int,
        window_end_ms: int,
        batch_size: int = 8,
        seeding_threshold: float = 0.0,
        bounds: ShardContributionBounds | None = None,
        idempotency_key: str | None = None,
        late_grace_ms: int = 5000,
        pad_to_full: bool = True,
    ) -> ShardSessionSnapshot:
        batch_id = batch_id.strip()
        if not batch_id:
            raise ShardSessionError("batch_id is required")
        existing = self._sessions.get(batch_id)
        if existing is not None and existing.status in {"open", "posted"}:
            raise ShardSessionError(
                f"Session {batch_id} already exists with status {existing.status}"
            )
        if shard_keys is None:
            if shard_count is None or shard_count <= 0:
                raise ShardSessionError("shard_keys or a positive shard_count is required")
            keys = tuple(f"{batch_id}#shard-{idx:04d}" for idx in range(shard_count))
        else:
            keys = tuple(str(k).strip() for k in shard_keys)
        if not keys or any(not k for k in keys):
            raise ShardSessionError("shard_keys must be non-empty and non-blank")
        if len(set(keys)) != len(keys):
            raise ShardSessionError("shard_keys must be unique")

        policy = IntakeWindowPolicy(
            window_start_ms, window_end_ms, late_grace_ms, batch_size, pad_to_full
        )
        active = self.workbench.ledger.get_active_state().active_rule.rule_version
        session = _ShardSession(
            batch_id=batch_id,
            rule_version=active,
            shard_keys=keys,
            policy=policy,
            idempotency_key=idempotency_key or f"idem-{batch_id}",
            seeding_threshold=seeding_threshold,
            bounds=bounds
            or ShardContributionBounds(
                max_slots_per_shard=batch_size,
                max_slot_weight=2.0,
                target_min=-50.0,
                target_max=50.0,
            ),
        )
        self._sessions[batch_id] = session
        return self._snapshot(session)

    def _get(self, batch_id: str) -> _ShardSession:
        session = self._sessions.get(batch_id)
        if session is None:
            raise KeyError(f"Unknown shard session: {batch_id}")
        return session

    def _refresh(self, session: _ShardSession) -> None:
        if session.status != "open":
            return
        active = self.workbench.ledger.get_active_state().active_rule.rule_version
        if session.rule_version != active:
            session.status = "voided"
            session.void_reason = f"rule_version_stale:active={active}"

    def _require_open(self, session: _ShardSession) -> None:
        self._refresh(session)
        if session.status == "voided":
            raise ShardSessionVoidedError(
                f"Session {session.batch_id} was voided ({session.void_reason}); "
                "unposted shards are discarded"
            )
        if session.status != "open":
            raise ShardSessionError(
                f"Session {session.batch_id} is {session.status} and accepts no more shards"
            )

    def offer_shard(
        self,
        batch_id: str,
        shard_key: str,
        records: Iterable[PanReading | Mapping[str, object]],
    ) -> ShardOfferReceipt:
        session = self._get(batch_id)
        self._require_open(session)
        shard_key = str(shard_key).strip()
        if shard_key not in session.expected_keys:
            raise UnknownShardError(
                f"Shard {shard_key} is not part of session {batch_id} plan"
            )
        raw_list = list(records)
        digest = compute_batch_digest({
            "batch_id": batch_id,
            "shard_key": shard_key,
            "items": [asdict(r) if isinstance(r, PanReading) else dict(r) for r in raw_list],
        })
        if shard_key in session.received:
            if session.received[shard_key] != digest:
                raise ShardConflictError(
                    f"Shard {shard_key} of session {batch_id} was retried with a different payload"
                )
            session.duplicate_offers += 1
            return ShardOfferReceipt(
                batch_id=batch_id,
                shard_key=shard_key,
                status="duplicate",
                accepted_records=0,
                rejected_window_records=0,
                duplicate_records=0,
                received_shards=len(session.received),
                expected_shards=len(session.expected_keys),
                missing_shards=session.missing_keys(),
            )

        intake = self._ingestor.ingest_records(raw_list, session.policy)
        accepted_new = 0
        duplicate_records = 0
        for reading in intake.accepted:
            key = canonical_pan_key(reading)
            if key in session.seen_reading_keys:
                duplicate_records += 1
                continue
            session.seen_reading_keys.add(key)
            session.readings.append(reading)
            accepted_new += 1
        session.received[shard_key] = digest
        session.rejected_window_records += intake.rejected_count
        return ShardOfferReceipt(
            batch_id=batch_id,
            shard_key=shard_key,
            status="accepted",
            accepted_records=accepted_new,
            rejected_window_records=intake.rejected_count,
            duplicate_records=duplicate_records,
            received_shards=len(session.received),
            expected_shards=len(session.expected_keys),
            missing_shards=session.missing_keys(),
        )

    def guidance(self, batch_id: str, *, threshold: float | None = None) -> SeedingGuidance:
        session = self._get(batch_id)
        self._require_open(session)
        state = self.workbench.ledger.get_active_state()
        rule = self.workbench.ledger.get_rule_profile(session.rule_version)
        return self._gate.evaluate(
            batch_id=batch_id,
            readings=tuple(session.readings),
            rule=rule,
            retracted_pans=state.retracted_pans,
            missing_shards=session.missing_keys(),
            bounds=session.bounds,
            threshold=session.seeding_threshold if threshold is None else threshold,
        )

    def finalize(self, batch_id: str) -> ShardFinalizeOutcome:
        session = self._get(batch_id)
        self._require_open(session)
        missing = session.missing_keys()
        if missing:
            raise ShardSessionIncompleteError(
                f"Session {batch_id} is missing {len(missing)} shards: {list(missing)}"
            )
        outcome = self.workbench.submit_pan_batch(
            batch_id=session.batch_id,
            raw_records=list(session.readings),
            window_start_ms=session.policy.window_start_ms,
            window_end_ms=session.policy.window_end_ms,
            batch_size=session.policy.micro_batch_size,
            idempotency_key=session.idempotency_key,
            rule_version=session.rule_version,
            late_grace_ms=session.policy.late_grace_ms,
            pad_to_full=session.policy.pad_to_full,
        )
        session.status = "posted"
        final = ShardFinalizeOutcome(
            batch_id=batch_id,
            status="deduplicated" if outcome.deduplicated else "posted",
            shard_count=len(session.received),
            record_count=len(session.readings),
            rule_version=outcome.rule_version,
            revision=outcome.revision,
            post_weights=outcome.post_weights,
            post_bias=outcome.post_bias,
            max_parity_diff=outcome.reconciliation.max_parity_diff,
            outcome=outcome,
        )
        session.final_outcome = final
        return final

    def abort_session(self, batch_id: str, reason: str = "operator_abort") -> ShardSessionSnapshot:
        session = self._get(batch_id)
        self._refresh(session)
        if session.status == "open":
            session.status = "aborted"
            session.void_reason = reason
        return self._snapshot(session)

    def rollback_policy(self, **kwargs) -> RollbackAuditOutcome:
        """Roll back the rule and immediately void every unposted stale-version session."""
        outcome = self.workbench.rollback_policy(**kwargs)
        active = self.workbench.ledger.get_active_state().active_rule.rule_version
        for session in self._sessions.values():
            if session.status == "open" and session.rule_version != active:
                session.status = "voided"
                session.void_reason = f"rule_rollback:restored={active}"
        return outcome

    def session_snapshot(self, batch_id: str) -> ShardSessionSnapshot:
        session = self._get(batch_id)
        self._refresh(session)
        return self._snapshot(session)

    def _snapshot(self, session: _ShardSession) -> ShardSessionSnapshot:
        return ShardSessionSnapshot(
            batch_id=session.batch_id,
            rule_version=session.rule_version,
            status=session.status,
            expected_shards=len(session.expected_keys),
            received_shards=len(session.received),
            accepted_records=len(session.readings),
            rejected_window_records=session.rejected_window_records,
            duplicate_offers=session.duplicate_offers,
            missing_shards=session.missing_keys(),
            void_reason=session.void_reason,
        )
