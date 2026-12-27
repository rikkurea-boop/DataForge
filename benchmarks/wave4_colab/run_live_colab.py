"""Execute Wave 4 on Google Colab GPU via DataForge Studio & stream live telemetry to DataForge.app."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_notebook
import wave4_data

from dataforge_workbench.cli.live_client import (
    LiveClient,
    LiveSyncError,
    discover_live_endpoint,
)
from dataforge_workbench.studio.colab import (
    ColabApiClient,
    build_colab_fallback_candidates,
    redact_colab_sensitive_text,
    to_colab_runtime_key,
)
from dataforge_workbench.studio.models import (
    StudioError,
    StudioRunRecord,
    normalize_colab_fallback_order,
    utc_now_iso,
)
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.telemetry import (
    append_telemetry_event,
    bounded_telemetry_events,
    to_jupyter_contents_path,
)

DEFAULT_WORKSPACE = REPO_ROOT / "runtime" / "studio-workspace"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_SPEC_ID = "gpu_a100"
DEFAULT_FALLBACK_ORDER = ("A100", "L4", "T4")
SECRET_LEAK_RE = re.compile(
    r"(?i)(access_token|refresh_token|client_secret|X-Colab-Runtime-Proxy-Token|ya29\.|1//)"
)

REMOTE_WORK = "/content/wave4"
PACKAGES = [
    "llamafactory==0.9.3",
    "transformers==4.51.3",
    "trl==0.9.6",
    "peft==0.15.2",
    "datasets==3.6.0",
    "accelerate==1.7.0",
    "bitsandbytes==0.51.0",
    "sacrebleu==2.5.1",
    "huggingface-hub>=0.30,<1",
    "pyarrow<21",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _push_live_notify(
    method: str,
    *,
    route: str,
    scopes: list[str],
    phase: str,
    summary: str,
    actor: str = "wave4-colab",
) -> None:
    endpoint = discover_live_endpoint()
    if endpoint is None:
        return
    try:
        LiveClient(endpoint, timeout=0.5).notify(
            method,
            route=route,
            scopes=scopes,
            summary=summary,
            phase=phase,
            actor=actor,
        )
    except (LiveSyncError, OSError):
        pass


def prepare_wave4_payload(workspace: Path, *, base_model: str, seed: int = 42) -> tuple[dict[str, Any], dict[str, Any]]:
    data_dir = workspace / "raw_inputs" / "wave4_20streams"
    train_p = data_dir / "train.jsonl"
    val_p = data_dir / "validation15_20_clean.jsonl"
    test_p = data_dir / "test15_20_clean.jsonl"
    for p in (train_p, val_p, test_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Wave 4 dataset file: {p}")

    raw_train = wave4_data.read_pairs(train_p)
    raw_val = wave4_data.read_pairs(val_p)
    raw_test = wave4_data.read_pairs(test_p)
    train, calib, test = wave4_data.split(raw_train, raw_val, raw_test, seed=seed)

    payload = {
        "base": base_model,
        "seed": seed,
        "rank": 16,
        "alpha": 32,
        "lr": 2e-4,
        "epochs": 1,
        "targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        "names": [
            "M0_Base",
            "M1_LLaMAFactory_SFT",
            "M2_DataForge_SFT",
            "M3_DataForge_IsoC_Surgery",
        ],
        "train": train,
        "calib": calib,
        "test": test,
        "sources": {
            str(p.relative_to(workspace)): {"sha256": _sha256(p), "rows": len(rows)}
            for p, rows in ((train_p, raw_train), (val_p, raw_val), (test_p, raw_test))
        },
    }
    stats = {
        "raw_counts": [len(raw_train), len(raw_val), len(raw_test)],
        "selected_counts": [len(train), len(calib), len(test)],
    }
    return payload, stats


def build_remote_launcher_and_pipeline(*, in_colab: bool) -> tuple[str, str]:
    """Build a detached remote pipeline runner and a short Jupyter launcher cell."""
    src_root = "/content" if in_colab else "."
    pkgs_json = json.dumps(PACKAGES)

    pipeline_script = f"""
import json, os, subprocess, sys, traceback
from importlib import metadata
from pathlib import Path
from packaging.version import Version

os.environ.update(
    TOKENIZERS_PARALLELISM="false",
    WANDB_DISABLED="true",
    PYTHONUNBUFFERED="1",
    USE_TF="0",
    USE_FLAX="0",
    USE_JAX="0",
    USE_TORCH="1",
    TRANSFORMERS_NO_TF="1",
    TRANSFORMERS_NO_FLAX="1",
    TF_CPP_MIN_LOG_LEVEL="3",
)
work = Path({REMOTE_WORK!r})
rc = 0
try:
    pip = [sys.executable, "-m", "pip"]
    try:
        if Version(metadata.version("torchao")) < Version("0.16.0"):
            subprocess.run(pip + ["uninstall", "-y", "torchao"], check=True)
    except metadata.PackageNotFoundError:
        pass
    subprocess.run(pip + ["install", "--progress-bar", "off", *{pkgs_json}], check=True)
    subprocess.run(pip + ["install", "--progress-bar", "off", "tyro==0.9.35"], check=True)
    subprocess.run(
        [sys.executable, "-c", "import llamafactory.train.tuner, peft, trl, bitsandbytes; print('IMPORT_SMOKE_OK')"],
        check=True,
    )
    print("DATAFORGE_EVENT:" + json.dumps({{"stage": "pip_done"}}), flush=True)

    for stage in ("setup", "m0", "m1", "m2", "m3"):
        print("DATAFORGE_EVENT:" + json.dumps({{"stage": "stage_started", "target": stage}}), flush=True)
        res = subprocess.run(
            [sys.executable, "-u", str(work / "worker.py"), stage],
            cwd=work,
            check=False,
        )
        if res.returncode != 0:
            print("DATAFORGE_EVENT:" + json.dumps({{"stage": "worker_error", "target": stage, "exit_code": res.returncode}}), flush=True)
            rc = int(res.returncode)
            break
except BaseException:
    traceback.print_exc()
    rc = 1
finally:
    rc_tmp = work / "pipeline.rc.tmp"
    rc_tmp.write_text(str(rc), encoding="utf-8")
    os.replace(rc_tmp, work / "pipeline.rc")
""".strip()

    launcher_code = f"""
import json, shutil, subprocess, sys
from pathlib import Path

work = Path({REMOTE_WORK!r})
work.mkdir(parents=True, exist_ok=True)
for src_name, dst_name in (
    ("wave4_input.json", "input.json"),
    ("wave4_worker.py", "worker.py"),
    ("wave4_pipeline.py", "run_pipeline.py"),
):
    src = Path({src_root!r}) / src_name
    if not src.is_file():
        raise FileNotFoundError(f"Missing uploaded file: {{src}}")
    shutil.copyfile(src, work / dst_name)

for stale in ("pipeline.log", "pipeline.rc", "pipeline.rc.tmp"):
    (work / stale).unlink(missing_ok=True)

log_f = (work / "pipeline.log").open("wb")
proc = subprocess.Popen(
    [sys.executable, "-u", str(work / "run_pipeline.py")],
    cwd=work,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
log_f.close()
print("DATAFORGE_EVENT:" + json.dumps({{"stage": "pipeline_launched", "pid": proc.pid}}), flush=True)
""".strip()

    return launcher_code, pipeline_script


def validate_all_code() -> None:
    ast.parse(build_notebook.WORKER)
    launcher_code, pipeline_script = build_remote_launcher_and_pipeline(in_colab=True)
    for label, code in (
        ("launcher", launcher_code),
        ("pipeline", pipeline_script),
        ("WORKER", build_notebook.WORKER),
    ):
        ast.parse(code)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code)
            tmp_path = Path(tf.name)
        try:
            res = subprocess.run(
                [sys.executable, "-m", "ruff", "check", "--select=F821,F823,E9", str(tmp_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Ruff validation failed for {label}:\n{res.stdout}\n{res.stderr}")
        finally:
            tmp_path.unlink(missing_ok=True)


def _refresh_client_token(svc: StudioService, client: ColabApiClient, client_id: str) -> str:
    token = svc.token_store.ensure_fresh_access_token(client_id=client_id)
    client._access_token = token
    return token


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Wave 4 live on Colab and sync progress to DataForge.app")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--spec-id", default=DEFAULT_SPEC_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset, scripts, OAuth, and exit before GPU allocation")
    args = parser.parse_args()

    validate_all_code()
    workspace = args.workspace.expanduser().resolve()
    payload, split_stats = prepare_wave4_payload(workspace, base_model=args.base_model, seed=args.seed)
    svc = StudioService(workspace)
    status = svc.colab_status()
    if not status.get("oauth_ready"):
        raise RuntimeError(f"Google Colab OAuth is not ready in {workspace}. Run dforge studio colab-login first.")

    cfg = svc.get_config()
    token = svc.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
    client = ColabApiClient(token)
    stale = client.list_runtimes()
    specs = client.list_runtime_specs()
    fallback_order = normalize_colab_fallback_order(DEFAULT_FALLBACK_ORDER)
    candidates = build_colab_fallback_candidates(args.spec_id, fallback_order=fallback_order, eligible_specs=specs)

    print(json.dumps({
        "dry_run": args.dry_run,
        "workspace": str(workspace),
        "base_model": args.base_model,
        "split_stats": split_stats,
        "candidates": candidates,
        "active_runtimes": len(stale),
    }, indent=2))
    if args.dry_run:
        return 0
    if stale:
        raise RuntimeError(f"Refusing to start while {len(stale)} Colab runtime(s) are already active.")

    run_id = f"ft-wave4-{uuid4().hex[:12]}"
    created_at = utc_now_iso()
    run_dir = svc.studio_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(__file__).resolve().with_name("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    input_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    worker_bytes = build_notebook.WORKER.encode("utf-8")

    live_events: list[dict[str, Any]] = []
    last_notify_t = 0.0
    resolved_spec = args.spec_id
    runtime_name = ""
    artifacts: dict[str, str] = {}
    latest_summary: dict[str, Any] = {
        "epochs": 1,
        "lora_r": 16,
        "learning_rate": 2e-4,
        "record_count": len(payload["train"]),
        "wave4_benchmark": True,
        "candidates": candidates,
    }

    def save_and_notify(
        run_status: str,
        *,
        summary_msg: str,
        phase: str = "started",
        force_notify: bool = False,
        error: str | None = None,
        gpu_auto_shutdown: bool = False,
    ) -> None:
        nonlocal last_notify_t
        merged_summary = dict(latest_summary)
        merged_summary["gpu_auto_shutdown"] = gpu_auto_shutdown
        for ev in reversed(live_events):
            if ev.get("stage") == "train_step" and isinstance(ev.get("loss"), (int, float)):
                merged_summary["train_loss"] = ev["loss"]
                break
        rec = StudioRunRecord(
            run_id=run_id,
            kind="finetune",
            status=run_status,
            execution_mode="colab_api",
            base_model=args.base_model,
            runtime_spec=resolved_spec,
            created_at=created_at,
            updated_at=utc_now_iso(),
            config_summary=merged_summary,
            artifacts=dict(artifacts),
            events=tuple(bounded_telemetry_events(live_events)),
            error=error,
        )
        svc._save_run(rec)
        now = time.monotonic()
        if force_notify or (now - last_notify_t) >= 2.0:
            last_notify_t = now
            _push_live_notify(
                "studio.finetune.launch",
                route="studio",
                scopes=["studio", "eval"],
                phase=phase,
                summary=summary_msg,
                actor="wave4-colab",
            )

    def on_event(ev: dict[str, Any]) -> None:
        append_telemetry_event(live_events, ev)
        stage = str(ev.get("stage") or "event")
        print(f"[EVENT] {json.dumps(ev, ensure_ascii=False)}", flush=True)
        save_and_notify(
            "running_training",
            summary_msg=f"Wave 4 {stage} ({resolved_spec})",
            force_notify=stage in {"setup_completed", "arm_started", "arm_trained", "arm_completed", "training_completed"},
        )

    save_and_notify("allocating_gpu", summary_msg=f"Allocating Colab GPU ({candidates[0]})", force_notify=True)
    runtime: Mapping[str, Any] | None = None
    try:
        runtime = client.create_runtime(
            to_colab_runtime_key(candidates[0]),
            fallback_specs=[to_colab_runtime_key(c) for c in candidates[1:]],
        )
        runtime_name = str(runtime.get("name") or "")
        resolved_spec = str(runtime.get("_resolved_spec_id") or candidates[0])
        latest_summary["resolved_runtime_spec"] = resolved_spec
        connection_info = runtime.get("connectionInfo")
        if not isinstance(connection_info, Mapping):
            raise TypeError("Colab runtime missing connectionInfo")
        base_url = str(connection_info.get("url") or connection_info.get("baseUrl") or "").lower()
        in_colab = "colab.dev" in base_url or "colab" in (urlparse(base_url).hostname or "").lower()

        launcher_code, pipeline_script = build_remote_launcher_and_pipeline(in_colab=in_colab)
        save_and_notify("uploading_dataset", summary_msg=f"Uploading 20-stream dataset to {resolved_spec}", force_notify=True)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("wave4_input.json", in_colab=in_colab), input_bytes)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("wave4_worker.py", in_colab=in_colab), worker_bytes)
        client.upload_file_to_jupyter(
            connection_info,
            to_jupyter_contents_path("wave4_pipeline.py", in_colab=in_colab),
            pipeline_script.encode("utf-8"),
        )

        save_and_notify("running_training", summary_msg=f"Launching detached Wave 4 on {resolved_spec}", force_notify=True)
        client.execute_code_on_jupyter(
            connection_info,
            launcher_code,
            job_tag=f"{run_id}_launch",
            timeout_s=120.0,
            on_event=on_event,
        )

        log_jpath = to_jupyter_contents_path(f"{REMOTE_WORK}/pipeline.log", in_colab=in_colab)
        rc_jpath = to_jupyter_contents_path(f"{REMOTE_WORK}/pipeline.rc", in_colab=in_colab)
        local_log = run_dir / "pipeline.log"
        local_rc = run_dir / "pipeline.rc"
        seen_lines = 0
        dl_failures = 0
        last_refresh_t = time.monotonic()
        last_heartbeat_t = time.monotonic()
        poll_deadline = time.monotonic() + 7200.0
        rc_value: int | None = None

        def refresh_connection_info() -> None:
            nonlocal connection_info
            _refresh_client_token(svc, client, cfg.client_id)
            for rt in client.list_runtimes():
                if rt.get("name") == runtime_name and isinstance(rt.get("connectionInfo"), Mapping):
                    connection_info = rt["connectionInfo"]
                    break

        def drain_log() -> list[str]:
            nonlocal seen_lines
            if not local_log.is_file():
                return []
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            new_lines = lines[seen_lines:]
            seen_lines = len(lines)
            for raw_line in new_lines:
                if raw_line.startswith("DATAFORGE_EVENT:"):
                    try:
                        ev = json.loads(raw_line.split("DATAFORGE_EVENT:", 1)[1])
                        if isinstance(ev, dict):
                            on_event(ev)
                    except json.JSONDecodeError:
                        print(raw_line, flush=True)
                elif raw_line.strip() and "\r" not in raw_line:
                    print(raw_line, flush=True)
            return lines

        while time.monotonic() < poll_deadline:
            time.sleep(10.0)
            now = time.monotonic()
            if (now - last_refresh_t) >= 600.0:
                refresh_connection_info()
                last_refresh_t = now
            if (now - last_heartbeat_t) >= 480.0:
                try:
                    client.execute_code_on_jupyter(
                        connection_info,
                        "print('HEARTBEAT', flush=True)",
                        job_tag=f"{run_id}_hb",
                        timeout_s=60.0,
                    )
                except StudioError:
                    pass
                last_heartbeat_t = now
            try:
                client.download_file_to_path(connection_info, log_jpath, local_log, allow_contents_fallback=True)
                dl_failures = 0
                drain_log()
            except StudioError as exc:
                dl_failures += 1
                print(f"[POLL WARN {dl_failures}/5] {redact_colab_sensitive_text(str(exc))}", flush=True)
                try:
                    refresh_connection_info()
                except Exception as refresh_exc:  # noqa: BLE001
                    print(f"[REFRESH WARN] {redact_colab_sensitive_text(str(refresh_exc))}", flush=True)
                if dl_failures >= 5:
                    raise RuntimeError("Lost contact with Colab pipeline.log 5 consecutive times") from exc
                continue
            try:
                client.download_file_to_path(connection_info, rc_jpath, local_rc, allow_contents_fallback=True)
            except StudioError:
                continue
            rc_value = int(local_rc.read_text(encoding="utf-8").strip())
            break

        if rc_value is None:
            raise TimeoutError("Wave 4 detached pipeline exceeded 7200s timeout")

        try:
            client.download_file_to_path(connection_info, log_jpath, local_log, allow_contents_fallback=True)
        except StudioError:
            pass
        all_lines = drain_log()
        if rc_value != 0:
            tail_60 = "\n".join(all_lines[-60:])
            print(f"\n=== REMOTE PIPELINE TAIL (exit {rc_value}) ===\n{tail_60}", flush=True)
            raise RuntimeError(f"Wave 4 remote pipeline failed with exit {rc_value}:\n{tail_60}")

        save_and_notify("downloading_adapter", summary_msg="Downloading Wave 4 Replay Pack", force_notify=True)
        _refresh_client_token(svc, client, cfg.client_id)
        remote_outputs = [
            "wave4_summary.json",
            "surgery_receipt.json",
            "gguf_tensor_types.txt",
            "predictions.jsonl",
            "wave4_failure_cases.jsonl",
            "lf.json",
            "worker.py",
            "M3_DataForge_IsoC_Surgery.zip",
            "wave4_replay_pack.zip",
        ]
        for fname in remote_outputs:
            remote_p = f"{REMOTE_WORK}/{fname}"
            jpath = to_jupyter_contents_path(remote_p, in_colab=in_colab)
            dest = run_dir / fname
            dl = client.download_file_to_path(connection_info, jpath, dest, allow_contents_fallback=True)
            print(f"Downloaded {fname}: {dl['size_bytes']} bytes ({dl['transfer_mode']})", flush=True)
            if not fname.endswith(".zip"):
                text = dest.read_text(encoding="utf-8", errors="ignore")
                if SECRET_LEAK_RE.search(text):
                    raise RuntimeError(f"Secret pattern detected in downloaded {fname}")
            (results_dir / fname).write_bytes(dest.read_bytes())

        artifacts["training_summary_path"] = str(run_dir / "wave4_summary.json")
        artifacts["adapter_zip_path"] = str(run_dir / "M3_DataForge_IsoC_Surgery.zip")
        artifacts["replay_pack_path"] = str(run_dir / "wave4_replay_pack.zip")
        summary_data = json.loads((run_dir / "wave4_summary.json").read_text(encoding="utf-8"))
        latest_summary["wave4_verdict"] = summary_data.get("verdict")
        latest_summary["wave4_scores"] = summary_data.get("scores")
        save_and_notify(
            "completed",
            phase="completed",
            summary_msg=f"Wave 4 complete: {summary_data.get('verdict')}",
            force_notify=True,
            gpu_auto_shutdown=True,
        )
        print(json.dumps({"run_id": run_id, "run_dir": str(run_dir), "verdict": summary_data.get("verdict"), "scores": summary_data.get("scores")}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        clean_err = redact_colab_sensitive_text(str(exc))
        save_and_notify("failed", phase="failed", summary_msg=f"Wave 4 failed: {clean_err[:100]}", force_notify=True, error=clean_err)
        raise
    finally:
        if runtime_name:
            try:
                _refresh_client_token(svc, client, cfg.client_id)
                client.delete_runtime(runtime_name)
                time.sleep(2.0)
                remaining = client.list_runtimes()
                if any(r.get("name") == runtime_name for r in remaining):
                    client.delete_runtime(runtime_name)
                    time.sleep(2.0)
                    remaining = client.list_runtimes()
                print(f"Runtime cleanup complete. Active runtimes: {len(remaining)}", flush=True)
            except Exception as cleanup_exc:  # noqa: BLE001
                print(f"WARNING during runtime cleanup: {redact_colab_sensitive_text(str(cleanup_exc))}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
