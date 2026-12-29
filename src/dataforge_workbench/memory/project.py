"""Read-only project handoff built from current evidence, never chat transcripts."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from ..security.paths import open_artifact_file, reject_link_ancestors
from ..security.project_gate import verify_project_target
from ..studio.service_eval import _saved_results

_RUN = re.compile(r"(?:ft|stx|cmp|eval|exp)-[0-9a-f]{32}")
_STATUSES = {"completed", "failed", "running", "cancelled", "interrupted", "ready_for_colab_notebook"}


def _reviews(root: Path):
    path = root / "behavior" / "cases.sqlite3"
    if not path.exists():
        return
    reject_link_ancestors(path)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        for key, payload in db.execute("SELECT id, payload FROM cases ORDER BY rowid DESC"):
            case = json.loads(payload)
            if not re.fullmatch("[a-f0-9]{32}", key) or case.get("case_id") != key:
                continue
            if case.get("status") != "approved" or case.get("split") != "train":
                continue
            # Point to the latest authorized correction. Neither answer nor prompt leaves the store.
            decision = "user_correction" if case.get("corrected_output") else "approved"
            yield {"case_id": key, "decision": decision}


def project_memory(workspace: Path, project_id: str, *, query: str = "", limit: int = 20) -> dict:
    """Scope before retrieval. Search only safe metadata, never private source text."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Invalid project memory limit")
    root = Path(workspace)
    identity = verify_project_target(root, expected_project_id=project_id, require_expected=True)
    needle = query.strip().casefold()
    reviews = [item for item in _reviews(root) if any(needle in v for v in item.values())]
    reviews.sort(key=lambda item: item["decision"] != "user_correction")
    directory = root / "studio" / "runs"
    runs = {}
    skipped = 0
    if directory.exists():
        reject_link_ancestors(directory)
        for path in directory.glob("*.json"):
            if not _RUN.fullmatch(path.stem):
                skipped += 1
                continue
            try:
                with open_artifact_file(path) as stream:
                    data = json.load(stream)
                if not isinstance(data, dict) or data.get("run_id") != path.stem:
                    raise ValueError
                if data.get("project_id", identity.project_id) != identity.project_id:
                    raise ValueError
                status = data.get("status")
                runs[path.stem] = {
                    "run_id": path.stem, "status": status if status in _STATUSES else "unknown",
                    "evaluations": [], "mtime": path.stat().st_mtime_ns,
                }
            except (OSError, ValueError, TypeError, RecursionError):
                skipped += 1
    if runs:
        for _, result in _saved_results(root, set(runs)):
            if re.fullmatch("eval-[a-f0-9]{16}", result["eval_id"]):
                runs[result["run_id"]]["evaluations"].append(result["eval_id"])
    hits = []
    for row in sorted(runs.values(), key=lambda r: r["mtime"], reverse=True):
        del row["mtime"]
        if any(needle in value for value in (row["run_id"], row["status"], *row["evaluations"])):
            row["more_evaluations"] = len(row["evaluations"]) > limit
            row["evaluations"] = sorted(row["evaluations"])[:limit]
            hits.append(row)
    verify_project_target(root, expected_project_id=project_id, require_expected=True)
    return {
        "project_id": identity.project_id, "reviews": reviews[:limit], "runs": hits[:limit],
        "skipped_runs": skipped, "truncated": len(reviews) > limit or len(hits) > limit,
    }
