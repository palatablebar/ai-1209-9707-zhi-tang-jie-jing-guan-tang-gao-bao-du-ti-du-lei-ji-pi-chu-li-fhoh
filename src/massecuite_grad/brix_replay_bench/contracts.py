from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class FiveWayParityReport:
    passed: bool
    max_ridge_diff: float
    max_step_diff: float
    mode_weights: dict[str, tuple[float, ...]] = field(default_factory=dict)
    mode_biases: dict[str, float] = field(default_factory=dict)
    active_count: int = 0


@dataclass(frozen=True, slots=True)
class LinearBenchReport:
    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    linear_ratio_ok: bool
    parity_diff: float


@dataclass(frozen=True, slots=True)
class FaultReplaySummary:
    passed: bool
    five_way_max_diff: float
    large_offset_diff: float
    all_pad_delta: float
    isolated_faults: int
    rejected_window_items: int
    quarantined_pans: tuple[str, ...]
    frozen_batches_after_rollback: tuple[str, ...]
    stale_commit_blocked: bool
    retracted_pan_isolated: bool


@dataclass(frozen=True, slots=True)
class ShardSessionReplaySummary:
    passed: bool
    items: int
    shard_count: int
    duplicate_offers: int
    rejected_window_items: int
    pad_slots_masked: int
    weight_max_diff: float
    early_guidance_consistent: bool
    wait_branch_observed: bool
    rollback_voided_pending: bool
    voided_offer_blocked: bool
    shard_elapsed_ms: float
    direct_elapsed_ms: float
    shard_peak_memory_kb: float
    direct_peak_memory_kb: float
    throughput_budget_ok: bool
    memory_budget_ok: bool
