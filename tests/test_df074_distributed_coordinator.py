"""Tests for DF-074 pure-stdlib multi-worker dispatch & fault-recovery coordinator."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dataforge_workbench.studio.distributed_coordinator import (
    LEDGER_SCHEMA_VERSION,
    TRANSPORT_MODE_SIMULATION,
    ConflictingResultError,
    CoordinatorValidationError,
    DistributedCoordinator,
    StaleLeaseError,
    TaskNotFoundError,
    WorkerNotFoundError,
    compute_payload_digest,
)


def test_stale_worker_late_completion_rejected_after_reassignment() -> None:
    """Worker A loses lease -> Worker B claims with higher token -> A's late write is rejected."""
    coord = DistributedCoordinator(
        lease_ttl_s=10.0,
        worker_suspect_after_s=5.0,
        worker_offline_after_s=20.0,
    )
    coord.register_worker("worker-a", ["gpu", "lora"], total_vram_mb=24_000, now=0.0)
    coord.register_worker("worker-b", ["gpu", "lora"], total_vram_mb=24_000, now=0.0)
    coord.submit_task(
        "task-1",
        compute_payload_digest({"step": "train"}),
        required_capabilities=["gpu", "lora"],
        required_vram_mb=16_000,
        idempotency_key="idem-task-1",
        max_attempts=3,
    )

    lease_a = coord.claim_next_task("worker-a", now=1.0)
    assert lease_a is not None
    assert lease_a.worker_id == "worker-a"
    assert lease_a.fencing_token == 1
    assert coord.get_worker("worker-a").used_vram_mb == 16_000

    # Worker A stalls; Worker B stays healthy.
    coord.worker_heartbeat("worker-b", now=12.0)
    reap = coord.reap_expired_leases(now=12.0)
    assert reap.expired_task_ids == ("task-1",)
    assert reap.requeued_task_ids == ("task-1",)
    assert reap.dead_letter_task_ids == ()
    assert reap.suspect_worker_ids == ("worker-a",)
    assert reap.released_vram_mb == 16_000
    assert coord.get_worker("worker-a").used_vram_mb == 0
    assert coord.get_task("task-1").state == "PENDING"

    # Worker B claims with strictly higher fencing token.
    lease_b = coord.claim_next_task("worker-b", now=12.5)
    assert lease_b is not None
    assert lease_b.worker_id == "worker-b"
    assert lease_b.fencing_token == 2
    assert lease_b.attempt == 2
    assert coord.get_worker("worker-b").used_vram_mb == 16_000

    # Worker A wakes up and submits late heartbeat & result while B holds lease -> REJECTED.
    with pytest.raises(StaleLeaseError):
        coord.heartbeat("worker-a", "task-1", lease_a.fencing_token, now=13.0)
    with pytest.raises(StaleLeaseError):
        coord.complete_task(
            "task-1",
            "worker-a",
            lease_a.fencing_token,
            {"metrics": {"loss": 9.9}, "source": "stale-a"},
            now=13.0,
        )
    assert coord.get_result_by_task("task-1") is None
    assert coord.get_result_by_idempotency_key("idem-task-1") is None
    assert coord.get_task("task-1").state == "LEASED"

    # Worker B completes -> committed exactly once, VRAM released.
    committed = coord.complete_task(
        "task-1",
        "worker-b",
        lease_b.fencing_token,
        {"metrics": {"loss": 0.42}, "source": "winner-b"},
        now=14.0,
    )
    assert committed.worker_id == "worker-b"
    assert committed.fencing_token == 2
    assert committed.duplicate_ignored is False
    assert coord.get_worker("worker-b").used_vram_mb == 0

    # Worker A tries again AFTER Worker B committed -> still rejected even with identical payload!
    with pytest.raises(StaleLeaseError):
        coord.complete_task(
            "task-1",
            "worker-a",
            lease_a.fencing_token,
            {"metrics": {"loss": 0.42}, "source": "winner-b"},
            now=15.0,
        )

    snap = coord.cluster_snapshot(now=15.0)
    assert snap.transport_mode == TRANSPORT_MODE_SIMULATION
    assert snap.completed_tasks == 1
    assert snap.committed_results == 1
    assert snap.used_vram_mb == 0
    assert coord.get_result_by_idempotency_key("idem-task-1").worker_id == "worker-b"


def test_idempotent_replay_vs_conflicting_payload_same_task_and_cross_task() -> None:
    coord = DistributedCoordinator(lease_ttl_s=30.0)
    coord.register_worker("w1", ["gpu"], total_vram_mb=16_000, max_concurrent_tasks=2, now=0.0)

    coord.submit_task(
        "t1",
        compute_payload_digest({"job": "eval"}),
        required_capabilities=["gpu"],
        required_vram_mb=4_000,
        idempotency_key="shared-idem",
    )
    lease1 = coord.claim_next_task("w1", now=1.0)
    assert lease1 is not None

    payload = {"score": 0.91, "rows": 100}
    first = coord.complete_task("t1", "w1", lease1.fencing_token, payload, now=2.0)
    assert first.duplicate_ignored is False

    # Same winning worker replays exact same payload (e.g., lost ACK).
    replay = coord.complete_task("t1", "w1", lease1.fencing_token, payload, now=3.0)
    assert replay.duplicate_ignored is True
    assert replay.result_digest == first.result_digest
    assert replay.committed_at == first.committed_at

    # Same winning worker replays conflicting payload -> ConflictingResultError.
    with pytest.raises(ConflictingResultError):
        coord.complete_task("t1", "w1", lease1.fencing_token, {"score": 0.12}, now=4.0)

    # Cross-task duplicate with SAME idempotency_key and matching payload -> deduplicated.
    coord.submit_task(
        "t2",
        compute_payload_digest({"job": "eval"}),
        required_capabilities=["gpu"],
        required_vram_mb=4_000,
        idempotency_key="shared-idem",
    )
    lease2 = coord.claim_next_task("w1", now=5.0)
    assert lease2 is not None
    dedup = coord.complete_task("t2", "w1", lease2.fencing_token, payload, now=6.0)
    assert dedup.duplicate_ignored is True
    assert dedup.task_id == "t1"
    assert coord.get_task("t2").state == "COMPLETED"
    assert coord.get_worker("w1").used_vram_mb == 0

    # Cross-task duplicate with conflicting payload -> rejected without corrupting committed index.
    coord.submit_task(
        "t3",
        compute_payload_digest({"job": "eval"}),
        required_capabilities=["gpu"],
        required_vram_mb=4_000,
        idempotency_key="shared-idem",
    )
    lease3 = coord.claim_next_task("w1", now=7.0)
    assert lease3 is not None
    with pytest.raises(ConflictingResultError):
        coord.complete_task("t3", "w1", lease3.fencing_token, {"score": 0.55}, now=8.0)

    snap = coord.cluster_snapshot(now=9.0)
    assert snap.committed_results == 1
    assert snap.completed_tasks == 2
    assert snap.leased_tasks == 1
    assert coord.get_result_by_idempotency_key("shared-idem").result_payload == payload


def test_capability_vram_bin_packing_and_concurrency_limits() -> None:
    coord = DistributedCoordinator(lease_ttl_s=20.0)
    coord.register_worker("cpu-node", ["cpu", "prep"], total_vram_mb=0, max_concurrent_tasks=2, now=0.0)
    coord.register_worker("small-gpu", ["gpu", "infer"], total_vram_mb=12_000, max_concurrent_tasks=2, now=0.0)
    coord.register_worker("big-gpu", ["gpu", "train", "infer"], total_vram_mb=48_000, max_concurrent_tasks=2, now=0.0)

    coord.submit_task("prep-1", "sha256:p1", ["cpu", "prep"], required_vram_mb=0)
    coord.submit_task("small-1", "sha256:s1", ["gpu", "infer"], required_vram_mb=6_000)
    coord.submit_task("small-2", "sha256:s2", ["gpu", "infer"], required_vram_mb=6_000)
    coord.submit_task("big-1", "sha256:b1", ["gpu", "train"], required_vram_mb=24_000)
    coord.submit_task("huge-1", "sha256:h1", ["gpu", "train"], required_vram_mb=32_000)
    coord.submit_task("prio-1", "sha256:pr1", ["gpu", "infer"], required_vram_mb=4_000, priority=10)

    # Small GPU takes priority-10 task first, then one 6GB task (10GB/12GB used).
    l1 = coord.claim_next_task("small-gpu", now=1.0)
    l2 = coord.claim_next_task("small-gpu", now=1.0)
    assert l1 is not None and l1.task_id == "prio-1"
    assert l2 is not None and l2.task_id == "small-1"
    # Concurrency limit reached on small-gpu.
    assert coord.claim_next_task("small-gpu", now=1.0) is None

    # Big GPU packs largest eligible task first (32GB huge-1), then 6GB small-2 (big-1=24GB doesn't fit in 16GB left).
    l3 = coord.claim_next_task("big-gpu", now=1.0)
    l4 = coord.claim_next_task("big-gpu", now=1.0)
    assert l3 is not None and l3.task_id == "huge-1"
    assert l4 is not None and l4.task_id == "small-2"
    assert coord.get_worker("big-gpu").used_vram_mb == 38_000
    assert coord.get_worker("big-gpu").available_vram_mb == 10_000

    # CPU node only claims cpu/prep task.
    l5 = coord.claim_next_task("cpu-node", now=1.0)
    assert l5 is not None and l5.task_id == "prep-1"
    assert coord.claim_next_task("cpu-node", now=1.0) is None

    snap = coord.cluster_snapshot(now=2.0)
    assert snap.total_vram_mb == 60_000
    assert snap.used_vram_mb == 48_000
    assert snap.available_vram_mb == 12_000
    assert snap.pending_tasks == 1
    assert snap.leased_tasks == 5


def test_heartbeat_renewal_prevents_expiry_and_dead_letter_after_max_attempts() -> None:
    coord = DistributedCoordinator(
        lease_ttl_s=10.0,
        worker_suspect_after_s=5.0,
        worker_offline_after_s=25.0,
    )
    coord.register_worker("w1", ["gpu"], total_vram_mb=16_000, now=0.0)
    coord.submit_task("flaky", "sha256:flaky", ["gpu"], required_vram_mb=8_000, max_attempts=2)

    lease1 = coord.claim_next_task("w1", now=0.0)
    assert lease1 is not None
    # Renew before expiry -> extends TTL past 10.0 to 16.0.
    renewed = coord.heartbeat("w1", "flaky", lease1.fencing_token, now=6.0)
    assert renewed.expires_at == pytest.approx(16.0)

    reap_mid = coord.reap_expired_leases(now=12.0)
    assert reap_mid.expired_task_ids == ()
    assert coord.get_task("flaky").state == "LEASED"

    # Let attempt 1 expire -> requeued.
    reap1 = coord.reap_expired_leases(now=16.5)
    assert reap1.requeued_task_ids == ("flaky",)
    assert coord.get_worker("w1").status == "SUSPECT"

    # Claim attempt 2 with higher token.
    lease2 = coord.claim_next_task("w1", now=17.0)
    assert lease2 is not None
    assert lease2.fencing_token == 2
    assert lease2.attempt == 2

    # Let attempt 2 expire AND worker pass offline threshold -> DEAD_LETTER + OFFLINE.
    reap2 = coord.reap_expired_leases(now=45.0)
    assert reap2.expired_task_ids == ("flaky",)
    assert reap2.dead_letter_task_ids == ("flaky",)
    assert reap2.offline_worker_ids == ("w1",)
    assert coord.get_task("flaky").state == "DEAD_LETTER"
    assert coord.get_worker("w1").status == "OFFLINE"
    assert coord.get_worker("w1").used_vram_mb == 0

    # Offline worker cannot claim until it checks back in.
    coord.submit_task("after-offline", "sha256:ao", ["gpu"], required_vram_mb=4_000)
    assert coord.claim_next_task("w1", now=46.0) is None
    coord.worker_heartbeat("w1", now=46.0)
    assert coord.claim_next_task("w1", now=46.0) is not None


def test_fail_task_retryable_vs_non_retryable() -> None:
    coord = DistributedCoordinator(lease_ttl_s=10.0)
    coord.register_worker("w1", ["gpu"], total_vram_mb=16_000, now=0.0)
    coord.submit_task("t-retry", "sha256:r", ["gpu"], required_vram_mb=4_000, max_attempts=2)
    coord.submit_task("t-fatal", "sha256:f", ["gpu"], required_vram_mb=4_000, max_attempts=3)

    l1 = coord.claim_next_task("w1", now=1.0)
    assert l1 is not None and l1.task_id == "t-retry"
    requeued = coord.fail_task("t-retry", "w1", l1.fencing_token, "oom transient", now=2.0, retryable=True)
    assert requeued.state == "PENDING"
    assert coord.get_worker("w1").used_vram_mb == 0

    l2 = coord.claim_next_task("w1", now=3.0)
    assert l2 is not None and l2.task_id == "t-retry" and l2.fencing_token == 2
    dead = coord.fail_task("t-retry", "w1", l2.fencing_token, "oom again", now=4.0, retryable=True)
    assert dead.state == "DEAD_LETTER"

    l3 = coord.claim_next_task("w1", now=5.0)
    assert l3 is not None and l3.task_id == "t-fatal"
    failed = coord.fail_task("t-fatal", "w1", l3.fencing_token, "bad input", now=6.0, retryable=False)
    assert failed.state == "FAILED"
    assert coord.get_worker("w1").used_vram_mb == 0


def test_atomic_ledger_persistence_preserves_fencing_and_results(tmp_path: Path) -> None:
    ledger_path = tmp_path / "coordinator_ledger.json"

    coord = DistributedCoordinator(lease_ttl_s=15.0)
    coord.register_worker("w1", ["gpu", "mlx"], total_vram_mb=32_000, max_concurrent_tasks=2, now=0.0)
    coord.register_worker("w2", ["gpu"], total_vram_mb=16_000, max_concurrent_tasks=1, now=0.0)
    coord.submit_task("done-task", "sha256:d", ["gpu"], required_vram_mb=8_000, idempotency_key="idem-done")
    coord.submit_task("inflight-task", "sha256:i", ["gpu"], required_vram_mb=12_000, max_attempts=3)

    ld = coord.claim_next_task("w1", now=1.0)
    assert ld is not None and ld.task_id == "inflight-task"
    ld2 = coord.claim_next_task("w2", now=1.0)
    assert ld2 is not None and ld2.task_id == "done-task"
    coord.complete_task("done-task", "w2", ld2.fencing_token, {"ok": True}, now=2.0)

    digest = coord.save_ledger(ledger_path)
    assert digest.startswith("sha256:")
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert raw["body"]["schema_version"] == LEDGER_SCHEMA_VERSION
    assert raw["body"]["transport_mode"] == TRANSPORT_MODE_SIMULATION
    # Ensure no leftover temp files remain.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["coordinator_ledger.json"]

    # Restart coordinator from persisted ledger.
    restored = DistributedCoordinator.load_ledger(ledger_path)
    assert restored.get_worker("w1").used_vram_mb == 12_000
    assert restored.get_worker("w2").used_vram_mb == 0
    assert restored.get_result_by_idempotency_key("idem-done").result_payload == {"ok": True}

    # Expire inflight task after restart and confirm fencing token strictly advances to 2.
    reap = restored.reap_expired_leases(now=20.0)
    assert reap.requeued_task_ids == ("inflight-task",)
    reclaimed = restored.claim_next_task("w2", now=21.0)
    assert reclaimed is not None
    assert reclaimed.task_id == "inflight-task"
    assert reclaimed.fencing_token == 2

    # Late completion from pre-restart stale token must still be rejected.
    with pytest.raises(StaleLeaseError):
        restored.complete_task("inflight-task", "w1", ld.fencing_token, {"stale": True}, now=22.0)

    # Tampered ledger is rejected fail-closed.
    raw["body"]["next_enqueue_seq"] = 999
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CoordinatorValidationError):
        DistributedCoordinator.load_ledger(tampered)


def test_expired_lease_cannot_complete_even_before_reap() -> None:
    coord = DistributedCoordinator(lease_ttl_s=5.0)
    coord.register_worker("w1", ["gpu"], total_vram_mb=16_000, now=0.0)
    coord.submit_task("t1", "sha256:1", ["gpu"], required_vram_mb=4_000)

    lease = coord.claim_next_task("w1", now=0.0)
    assert lease is not None
    with pytest.raises(StaleLeaseError):
        coord.complete_task("t1", "w1", lease.fencing_token, {"late": True}, now=5.0)
    with pytest.raises(StaleLeaseError):
        coord.heartbeat("w1", "t1", lease.fencing_token, now=5.0)
    assert coord.get_result_by_task("t1") is None


def test_concurrent_multi_worker_dispatch_has_no_double_lease() -> None:
    coord = DistributedCoordinator(lease_ttl_s=30.0)
    num_workers = 8
    num_tasks = 24
    for i in range(num_workers):
        coord.register_worker(f"w-{i}", ["gpu"], total_vram_mb=16_000, max_concurrent_tasks=4, now=0.0)
    for j in range(num_tasks):
        coord.submit_task(f"task-{j:02d}", f"sha256:{j:02d}", ["gpu"], required_vram_mb=4_000)

    claimed: list[tuple[str, str, int]] = []

    def _drain(worker_id: str) -> list[tuple[str, str, int]]:
        local: list[tuple[str, str, int]] = []
        while True:
            lease = coord.claim_next_task(worker_id, now=1.0)
            if lease is None:
                break
            local.append((lease.task_id, lease.worker_id, lease.fencing_token))
        return local

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for batch in pool.map(_drain, [f"w-{i}" for i in range(num_workers)]):
            claimed.extend(batch)

    task_ids = [item[0] for item in claimed]
    assert len(task_ids) == num_tasks
    assert len(set(task_ids)) == num_tasks
    assert all(token == 1 for _, _, token in claimed)


def test_error_boundaries_and_validation() -> None:
    coord = DistributedCoordinator()
    with pytest.raises(WorkerNotFoundError):
        coord.claim_next_task("missing-worker", now=0.0)
    coord.register_worker("w1", ["gpu"], total_vram_mb=8_000, max_concurrent_tasks=1, now=0.0)
    with pytest.raises(TaskNotFoundError):
        coord.heartbeat("w1", "missing-task", 1, now=0.0)
    with pytest.raises(CoordinatorValidationError):
        coord.submit_task("bad", "sha256:bad", ["gpu"], required_vram_mb=-1)
    with pytest.raises(CoordinatorValidationError):
        DistributedCoordinator(worker_suspect_after_s=20.0, worker_offline_after_s=10.0)
    coord.submit_task("t1", "sha256:t1", ["gpu"], required_vram_mb=8_000)
    # Idempotent re-submission succeeds; conflicting re-submission fails.
    assert coord.submit_task("t1", "sha256:t1", ["gpu"], required_vram_mb=8_000).task_id == "t1"
    with pytest.raises(CoordinatorValidationError):
        coord.submit_task("t1", "sha256:different", ["gpu"], required_vram_mb=8_000)
    # Cannot shrink worker capacity below active reservation.
    lease = coord.claim_next_task("w1", now=0.0)
    assert lease is not None
    with pytest.raises(CoordinatorValidationError):
        coord.register_worker("w1", ["gpu"], total_vram_mb=4_000, now=1.0)
    # NaN result payloads rejected fail-closed.
    with pytest.raises(CoordinatorValidationError):
        coord.complete_task("t1", "w1", lease.fencing_token, {"loss": float("nan")}, now=1.0)
