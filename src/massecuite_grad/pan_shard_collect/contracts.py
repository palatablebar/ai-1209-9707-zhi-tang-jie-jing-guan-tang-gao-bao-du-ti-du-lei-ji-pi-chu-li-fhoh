from __future__ import annotations

from dataclasses import dataclass

from massecuite_grad.pan_audit_check.contracts import BatchProcessOutcome


class ShardSessionError(RuntimeError):
    """Base error for shard collection session violations."""


class ShardSessionVoidedError(ShardSessionError):
    """Raised when an unposted shard session was voided by a rule rollback."""


class ShardConflictError(ShardSessionError):
    """Raised when a shard key is re-offered with a conflicting payload digest."""


class ShardSessionIncompleteError(ShardSessionError):
    """Raised when finalizing before every planned shard has been collected."""


class UnknownShardError(ShardSessionError):
    """Raised when an offered shard key is not part of the session plan."""


@dataclass(frozen=True, slots=True)
class ShardContributionBounds:
    """Declared worst-case contribution of one missing shard for guidance gating.

    The early-send guarantee is conditioned on these bounds holding for any
    shard that has not arrived yet.
    """

    max_slots_per_shard: int
    max_slot_weight: float
    target_min: float
    target_max: float

    def __post_init__(self) -> None:
        if self.max_slots_per_shard <= 0:
            raise ValueError("max_slots_per_shard must be positive")
        if self.max_slot_weight <= 0.0:
            raise ValueError("max_slot_weight must be positive")
        if self.target_min > self.target_max:
            raise ValueError("target_min must be <= target_max")


@dataclass(frozen=True, slots=True)
class ShardOfferReceipt:
    batch_id: str
    shard_key: str
    status: str  # "accepted" | "duplicate"
    accepted_records: int
    rejected_window_records: int
    duplicate_records: int
    received_shards: int
    expected_shards: int
    missing_shards: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SeedingGuidance:
    """Early-vs-wait seeding guidance decision.

    `action` is "send_early" when the missing shards cannot move the weighted
    mean seeding target across `threshold` (within the declared bounds), so the
    seed/hold decision is already final; otherwise "wait_complete".
    """

    batch_id: str
    action: str  # "send_early" | "wait_complete"
    seed_decision: str  # "seed" | "hold"
    reason: str
    statistic: float
    interval_low: float
    interval_high: float
    threshold: float
    received_weight: float
    missing_weight_bound: float
    missing_shards: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShardSessionSnapshot:
    batch_id: str
    rule_version: str
    status: str  # "open" | "posted" | "voided" | "aborted"
    expected_shards: int
    received_shards: int
    accepted_records: int
    rejected_window_records: int
    duplicate_offers: int
    missing_shards: tuple[str, ...]
    void_reason: str


@dataclass(frozen=True, slots=True)
class ShardFinalizeOutcome:
    batch_id: str
    status: str  # "posted" | "deduplicated"
    shard_count: int
    record_count: int
    rule_version: str
    revision: int
    post_weights: tuple[float, ...]
    post_bias: float
    max_parity_diff: float
    outcome: BatchProcessOutcome
