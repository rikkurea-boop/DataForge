"""Tests for DF-152 Paper2Exec multi-source batch ingest (library + CLI)."""

from __future__ import annotations

import json
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from dataforge_workbench.research_map import (
    ResearchMapStore,
    RevisionConflictError,
    attach_batch_resource,
    get_batch,
    ingest_batch_sources,
    list_batches,
    m2n2_example,
    retry_batch_item,
)
from dataforge_workbench.state.project_identity import ensure_project_identity


def _make_pdf(path: Path, text: str) -> Path:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    compressed = zlib.compress(stream)
    objects = [
        b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n",
        b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n",
        b"3 0 obj<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>endobj\n",
        b"4 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n",
        b"5 0 obj<< /Filter /FlateDecode /Length "
        + str(len(compressed)).encode("ascii")
        + b" >>stream\n"
        + compressed
        + b"\nendstream\nendobj\n",
    ]
    body = b"%PDF-1.4\n"
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body += obj
    xref = len(body)
    body += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii")
    for off in offsets[1:]:
        body += f"{off:010d} 00000 n \n".encode("ascii")
    body += (
        f"trailer<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(body)
    return path


def _cli(ws: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "dataforge_workbench.cli", "research-map", *args, "--workspace", str(ws), "--json"],
        text=True,
        capture_output=True,
        check=False,
    )


def test_batch_two_pdfs_with_corrupt_in_middle_keeps_siblings(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    p1 = _make_pdf(tmp_path / "a.pdf", "Freeze all embeddings at step 1. https://example.org/a")
    bad = tmp_path / "corrupt.pdf"
    bad.write_bytes(b"%PDF-1.4 not-a-real-pdf-stream")
    p2 = _make_pdf(tmp_path / "b.pdf", "Update all embeddings at step 1. https://example.org/b")

    res = ingest_batch_sources(ws, "study1", [str(p1), str(bad), str(p2)])
    assert res["summary"]["total"] == 3
    assert res["summary"]["ingested"] == 2
    assert res["summary"]["corrupt"] + res["summary"]["unreadable"] == 1
    statuses = {item["display_name"]: item["status"] for item in res["items"]}
    assert statuses["a.pdf"] == "ingested"
    assert statuses["b.pdf"] == "ingested"
    assert statuses["corrupt.pdf"] in {"corrupt", "unreadable"}


def test_batch_duplicate_idempotent_replay_and_revision_bump(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    orig = _make_pdf(tmp_path / "paper.pdf", "Method Alpha v1. https://example.org/alpha")
    copy = tmp_path / "paper_copy.pdf"
    copy.write_bytes(orig.read_bytes())

    first = ingest_batch_sources(ws, "study2", [str(orig), str(copy)])
    assert first["summary"]["total"] == 2
    assert first["summary"]["ingested"] == 1
    assert first["summary"]["duplicate"] == 1
    rev1 = first["revision"]

    # Reconnect / replay exact same inputs -> unchanged, no duplicate rows, no revision bump
    replay = ingest_batch_sources(ws, "study2", [str(orig), str(copy)])
    assert replay["summary"]["total"] == 2
    assert replay["revision"] == rev1
    assert all(r["outcome"] == "unchanged" for r in replay["results"])

    # Modified file under same name -> version bumps 1 -> 2, history preserved
    _make_pdf(orig, "Method Alpha v2 revised. https://example.org/alpha-v2")
    updated = ingest_batch_sources(ws, "study2", [str(orig)])
    item = next(i for i in updated["items"] if i["display_name"] == "paper.pdf")
    assert item["version"] == 2
    assert len(item["revision_history"]) == 2
    assert updated["revision"] == rev1 + 1


def test_same_title_different_content_is_not_auto_merged(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    res = ingest_batch_sources(
        ws,
        "study3",
        [
            {"kind": "note", "title": "Unified Merging", "text": "Approach A uses task vectors."},
            {"kind": "note", "source": "note-b", "title": "unified merging", "text": "Approach B uses LoRA soup."},
        ],
    )
    assert res["summary"]["total"] == 2
    assert res["summary"]["ingested"] == 2
    assert res["summary"]["needs_review"] == 1
    flagged = [i for i in res["items"] if i["group_status"] == "needs_review"]
    assert len(flagged) == 1
    assert "not auto-merged by title alone" in (flagged[0]["group_note"] or "")


def test_unread_url_stays_pending_fetch_and_retry_single_item(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    missing = tmp_path / "late.pdf"
    res = ingest_batch_sources(
        ws,
        "study4",
        ["https://arxiv.org/abs/2401.00001", str(missing)],
    )
    by_name = {i["display_name"]: i for i in res["items"]}
    url_item = by_name["https://arxiv.org/abs/2401.00001"]
    assert url_item["status"] == "pending_fetch"
    assert url_item["text_extracted"] is False

    late_item = by_name["late.pdf"]
    assert late_item["status"] == "failed"

    # Now create the missing file and retry ONLY that item
    _make_pdf(missing, "Recovered paper text.")
    retried = retry_batch_item(ws, "study4", late_item["item_id"], expected_revision=res["revision"])
    assert retried["summary"]["total"] == 2
    recovered = next(i for i in retried["items"] if i["item_id"] == late_item["item_id"])
    assert recovered["status"] == "ingested"
    assert recovered["text_extracted"] is True
    # Stale expected_revision fails closed
    with pytest.raises(RevisionConflictError):
        retry_batch_item(ws, "study4", late_item["item_id"], expected_revision=res["revision"])


def test_attach_repo_and_project_isolation_and_security(tmp_path: Path):
    ws_a = tmp_path / "ws_a"
    ws_a.mkdir()
    ws_b = tmp_path / "ws_b"
    ws_b.mkdir()
    id_a = ensure_project_identity(ws_a, display_name="Alpha", allow_uninitialized=True).project_id
    id_b = ensure_project_identity(ws_b, display_name="Beta", allow_uninitialized=True).project_id
    assert id_a and id_b and id_a != id_b

    pdf = _make_pdf(tmp_path / "m.pdf", "Method with repo.")
    repo = tmp_path / "code_repo"
    repo.mkdir()
    (repo / "train.py").write_text("raise RuntimeError('must never execute')\n", encoding="utf-8")

    secret_dir = tmp_path / ".secrets"
    secret_dir.mkdir()
    secret_file = secret_dir / "key.txt"
    secret_file.write_text("super-secret", encoding="utf-8")

    alias = tmp_path / "alias.pdf"
    alias.symlink_to(pdf)

    res = ingest_batch_sources(ws_a, "proj-a", [str(pdf), str(secret_file), str(alias)])
    by_name = {i["display_name"]: i for i in res["items"]}
    assert by_name["m.pdf"]["status"] == "ingested"
    assert by_name["key.txt"]["status"] == "unreadable"
    assert by_name["alias.pdf"]["status"] == "unreadable"

    attached = attach_batch_resource(
        ws_a,
        "proj-a",
        by_name["m.pdf"]["item_id"],
        {"kind": "code_repo", "ref": str(repo)},
    )
    item = next(i for i in attached["items"] if i["item_id"] == by_name["m.pdf"]["item_id"])
    assert item["group_status"] == "grouped"
    assert item["attachments"][0]["kind"] == "code_repo"
    assert item["attachments"][0]["status"] == "ok"

    # Cross-project mismatch fails closed
    with pytest.raises(ValueError, match="Cross-project"):
        ingest_batch_sources(ws_a, "proj-a", [str(pdf)], dataforge_project_id=id_b)

    # Single-paper ResearchMapStore never overwritten
    store = ResearchMapStore(ws_a)
    store.create_project(m2n2_example())
    assert list_batches(ws_a)["batches"][0]["project_id"] == "proj-a"
    assert get_batch(ws_a, "proj-a")["dataforge_project_id"] == id_a


def test_cli_batch_roundtrip(tmp_path: Path):
    ws = tmp_path / "cli_ws"
    ws.mkdir()
    pdf = _make_pdf(tmp_path / "c.pdf", "CLI batch paper.")
    payload = json.dumps({"sources": [str(pdf), "https://example.org/pending"]})

    ingest = _cli(ws, "batch-ingest", "cli-b", "--payload", payload)
    assert ingest.returncode == 0, ingest.stderr
    data = json.loads(ingest.stdout)
    assert data["summary"]["total"] == 2
    assert data["summary"]["ingested"] == 1
    assert data["summary"]["pending_fetch"] == 1

    listed = _cli(ws, "batch-list")
    assert listed.returncode == 0, listed.stderr
    assert json.loads(listed.stdout)["batches"][0]["project_id"] == "cli-b"

    fetched = _cli(ws, "batch-get", "cli-b")
    assert fetched.returncode == 0, fetched.stderr
    assert json.loads(fetched.stdout)["project_id"] == "cli-b"


def test_batch_ingest_and_retry_local_repo_directory(tmp_path: Path):
    ws = tmp_path / "repo_ws"
    ws.mkdir()
    repo = tmp_path / "hf_model_repo"
    repo.mkdir()
    (repo / "README.md").write_text(
        "# Demo Model Card\n\nLooped model with 24 shared layers.\n",
        encoding="utf-8",
    )
    (repo / "config.json").write_text('{"model_type": "dory2"}\n', encoding="utf-8")

    # 1. Direct batch_ingest on a local directory (local_repo) must succeed
    ingested = ingest_batch_sources(
        ws,
        "repo-study",
        [{"kind": "path", "source": str(repo), "title": "HF Model Card Dir"}],
    )
    assert ingested["summary"]["total"] == 1
    assert ingested["summary"]["ingested"] == 1, ingested["items"]
    assert ingested["summary"]["failed"] == 0
    item = ingested["items"][0]
    assert item["source_kind"] == "local_repo"
    assert item["status"] == "ingested"
    assert item["text_extracted"] is True
    assert item["content_sha256"]

    # 2. batch_retry upgrading a pending_fetch URL to a local directory must succeed
    pending = ingest_batch_sources(
        ws,
        "repo-retry",
        ["https://huggingface.co/example/demo-repo"],
    )
    pending_id = pending["items"][0]["item_id"]
    retried = retry_batch_item(
        ws,
        "repo-retry",
        pending_id,
        source=str(repo),
        expected_revision=pending["revision"],
    )
    assert retried["summary"]["ingested"] == 1, retried["items"]
    assert retried["summary"]["failed"] == 0
    recovered = next(i for i in retried["items"] if i["item_id"] == pending_id)
    assert recovered["source_kind"] == "local_repo"
    assert recovered["status"] == "ingested"
    assert recovered["text_extracted"] is True
    assert recovered["content_sha256"] == item["content_sha256"]
