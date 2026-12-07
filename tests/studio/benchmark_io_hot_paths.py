"""Repeatable stdlib microbenchmarks; run with PYTHONPATH=src python <this file>."""

from __future__ import annotations

import json
import statistics
import struct
import tempfile
import time
import tracemalloc
from pathlib import Path

from dataforge_workbench.studio import service as service_module
from dataforge_workbench.studio.models import ContrastivePair, StudioRunRecord
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.telemetry import consume_dataforge_event_lines
from dataforge_workbench.studio.weights_codec import _decode_float_slice


def measure(name, operation, *, repeats=7):
    operation()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        durations.append((time.perf_counter() - start) * 1000)
    tracemalloc.start()
    operation()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"name": name, "median_ms": round(statistics.median(durations), 3), "peak_kib": round(peak / 1024, 1)}


def main():
    raw = struct.pack("<65536H", *range(65536))
    logs = ("ordinary training log " + "x" * 100 + "\n") * 10000
    logs += 'DATAFORGE_EVENT:{"stage":"training_completed"}\npartial'
    results = [
        measure("bf16_decode_65536", lambda: _decode_float_slice(raw, "BF16")),
        measure("telemetry_10000_lines", lambda: consume_dataforge_event_lines("", logs)),
    ]
    with tempfile.TemporaryDirectory(prefix="dataforge-io-bench-") as directory:
        workspace = Path(directory)
        service = StudioService(workspace)
        history = tuple({"stage": "train_step", "step": i, "metrics": "x" * 1000} for i in range(50))
        for i in range(80):
            service._save_run(StudioRunRecord(
                run_id=f"run-{i:03}", kind="finetune", status="completed", execution_mode="local",
                base_model="test/model", runtime_spec="local", created_at="2026-12-04T00:00:00Z",
                updated_at="2026-12-04T00:00:00Z", events=history,
            ))
        def cold_runs():
            getattr(service_module, "_RUN_SUMMARIES", {}).clear()
            return StudioService(workspace).runs_list()

        results.append(measure("runs_list_80_cold_summaries", cold_runs))
        results.append(measure("runs_list_80_fresh_services_warm_files", lambda: StudioService(workspace).runs_list()))
        service.pair_store._save_all([
            ContrastivePair(pair_id=f"pair-{i}", trait="concise", prompt=f"Question {i}",
                            positive_response="x" * 200, negative_response="y" * 200)
            for i in range(5000)
        ])
        results.append(measure("pairs_list_5000", lambda: service.pairs_list(trait="concise")))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
