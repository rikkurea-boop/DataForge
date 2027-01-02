import json
import os
import tarfile
import zipfile
import zlib
from dataclasses import asdict
from hashlib import sha256

import pytest

from dataforge_workbench import research_map as rm
from dataforge_workbench.cli.main import main


def pdf(content, image=False):
    compressed = zlib.compress(content)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Filter /FlateDecode "
        + (b"/Subtype /Image " if image else b"")
        + b"/Length %d >>\nstream\n" % len(compressed)
        + compressed
        + b"\nendstream",
    ]
    data = b"%PDF-1.4\n%\xff\xfe\xfa\xfc\n"
    offsets = b"0000000000 65535 f \n"
    for i, obj in enumerate(objects, 1):
        offsets += b"%010d 00000 n \n" % len(data)
        data += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    return (
        data
        + b"xref\n0 6\n"
        + offsets
        + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % len(data)
    )


@pytest.fixture
def offline(monkeypatch):
    from dataforge_workbench.documents.docling import DoclingBackend
    from dataforge_workbench.documents.unstructured import UnstructuredBackend

    for backend in (DoclingBackend, UnstructuredBackend):
        monkeypatch.setattr(backend, "is_available", lambda self, document_type: False)


def test_pdf(tmp_path, offline):
    path = tmp_path / "paper.pdf"
    raw = pdf(b"BT /F1 12 Tf (Hello Paper2Exec) Tj ET")
    path.write_bytes(raw)
    result = rm.extract_pdf_offline(path)
    assert result["extracted_text"] == "Hello Paper2Exec"
    assert result["raw_source_sha256"] == sha256(raw).hexdigest()
    assert result["extracted_text_sha256"] == sha256(b"Hello Paper2Exec").hexdigest()
    assert result["math_anchors"][0].unparsed_manual
    assert rm.ingest_paper_source(path).findings["unparsed_manual_count"] == 1
    assert not rm.extract_pdf_offline(path, max_decompressed_bytes=5)["extracted_text"]
    with pytest.raises(ValueError):
        rm.extract_pdf_offline(path, max_bytes=5)
    path.write_bytes(pdf(rb"BT [(a\050b\051) -15 <feff0043>] TJ (D\nE) Tj ET"))
    assert rm.extract_pdf_offline(path)["extracted_text"] == "a(b)C\nD\nE"


@pytest.mark.parametrize(
    "raw",
    [
        b"\x80\xff",
        pdf(b"BT (Ignored) Tj ET", True),
        pdf(b"BT (Private) Tj ET") + b"/Encrypt 7 0 R",
        pdf(b"BT (truncated"),
    ],
)
def test_missing_pdf(tmp_path, raw, offline):
    path = tmp_path / "image.pdf"
    path.write_bytes(raw)
    result = rm.extract_pdf_offline(path)
    assert result["extracted_text"] == ""
    assert result["math_fidelity"] == "source_missing"
    assert result["extraction_status"] == (
        "encrypted_pdf" if b"/Encrypt" in raw else "needs_document_pack_or_agent"
    )
    assert rm.ingest_paper_source(path).findings["extraction_hint"]


def test_pack_priority(tmp_path, monkeypatch):
    from dataforge_workbench.documents.docling import DoclingBackend
    from dataforge_workbench.documents.models import (
        DocumentParseResult,
        DocumentParseSummary,
        ParsedDocumentBlock,
    )
    from dataforge_workbench.documents.unstructured import UnstructuredBackend

    path = tmp_path / "paper.pdf"
    path.write_bytes(pdf(b"BT (fallback) Tj ET"))

    def parse(self, path, *, document_type, config):
        assert config.ocr is False and document_type == "pdf"
        return DocumentParseResult(
            [ParsedDocumentBlock("Table A", "table", 2)], DocumentParseSummary()
        )

    for backend in (UnstructuredBackend, DoclingBackend):
        monkeypatch.setattr(backend, "is_available", lambda self, document_type: True)
        monkeypatch.setattr(backend, "parse", parse)
    result = rm.extract_pdf_offline(path)
    assert result["extractor"] == "docling" and result["tables"] == ["Table A"]
    assert result["page_spans"][0]["page"] == 2
    monkeypatch.setattr(
        DoclingBackend, "is_available", lambda self, document_type: False
    )
    assert rm.extract_pdf_offline(path)["extractor"] == "unstructured"


def test_flat_tex(tmp_path):
    path = tmp_path / "paper.tex"
    path.write_text(
        r"\newcommand{\foo}{42}\renewcommand{\bar}[1]{x^{#1}}\begin{equation*}\foo+\bar{2}\end{equation*}\[A\]$$B$$\begin{align}c\end{align}\begin{table*}d\end{table*}\begin{algorithm}e\end{algorithm}"
    )
    anchors = rm.ingest_tex_or_archive(path)["math_anchors"]
    assert [a.kind for a in anchors] == ["equation"] * 4 + ["table", "algorithm"]
    assert not anchors[0].unparsed_manual and "42+x^{2}" in anchors[0].normalized_text
    assert r"\foo" in anchors[0].raw_tex
    assert rm.ingest_paper_source(tmp_path).findings["math_anchor_count"] == 6
    for dynamic in (
        r"\def\foo{x}",
        r"\expandafter",
        r"\input{paper}",
        r"\newcommand{\foo}{\a}\newcommand{\a}{42}",
    ):
        path.write_text(dynamic + r"$$\foo$$")
        assert rm.ingest_tex_or_archive(path)["math_anchors"][0].unparsed_manual


def test_archives(tmp_path):
    path = tmp_path / "flat.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("doc/paper.tex", "$$x$$")
    assert rm.ingest_paper_source(path).findings["math_anchor_count"] == 1
    for name in ("../evil.tex", "/evil.tex", "X:/evil.tex", ".secrets/key"):
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(name, "text")
        with pytest.raises(ValueError):
            rm.ingest_tex_or_archive(path)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("big.tex", b"A" * 1100000)
    with pytest.raises(ValueError):
        rm.ingest_tex_or_archive(path)
    tar = tmp_path / "paper.tgz"
    for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
        with tarfile.open(tar, "w:gz") as t:
            link = tarfile.TarInfo("link.tex")
            link.type = kind
            link.linkname = "target.tex"
            t.addfile(link)
        with pytest.raises(ValueError):
            rm.ingest_tex_or_archive(tar)
    assert set(tmp_path.iterdir()) == {tar, path}


def test_map_upgrade(tmp_path):
    path = tmp_path / "map.json"
    rm.save_research_map(rm.m2n2_example(), path)
    before = path.read_bytes()
    rm.save_research_map(rm.load_research_map(path), path)
    assert path.read_bytes() == before
    store = rm.ResearchMapStore(tmp_path)
    store.create_project(rm.m2n2_example())
    runs = store.record_run("m2n2", "main", {})["runs"]
    original = (tmp_path / "research_map/m2n2.json").read_bytes()
    project = store.upgrade_project_to_v2("m2n2")
    assert project == store.upgrade_project_to_v2("m2n2")
    assert project["runs"] == runs and project["store_version"] == "2.0"
    rm.save_research_map(project["map"], path, tmp_path)
    assert isinstance(rm.load_research_map(path, tmp_path), rm.ResearchMapV2)
    for level in ("source", "spec", "code"):
        store.invalidate_claims("m2n2", level, "1" * 64)
        updated = store.load_project("m2n2")
        assert updated["runs"] == runs
        assert updated["map"]["fidelity_refs"][0]["reason_code"] == "stale_" + level
    assert (tmp_path / "research_map/m2n2.v1.backup.json").read_bytes() == original
    for key, value in (
        ("path", "../escape"),
        ("sha256", "a"),
        ("ui_state", "OK"),
        ("trace", []),
    ):
        data = json.loads(path.read_bytes())
        data["fidelity_refs"][0][key] = value
        with pytest.raises(ValueError):
            rm.validate_research_map_v2(data, tmp_path)


def test_ast():
    code = 'class A:\n async def f(self):\n  "doc"\n  return 2'
    digest = rm.compute_function_ast_hash(code, "A.f")
    assert digest == rm.compute_function_ast_hash(
        code.replace('"doc"', "# comment"), "A.f"
    )
    assert digest != rm.compute_function_ast_hash(code.replace("2", "3"), "A.f")
    for bad in ("def", "pass"):
        with pytest.raises(ValueError):
            rm.compute_function_ast_hash(bad, "f")


def claim():
    return rm.ClaimFidelityRecord(
        "c",
        math_anchors=[
            rm.MathAnchor("m", "equation", raw_tex="a=b", math_fidelity="tex_verbatim")
        ],
    )


def test_broker_sidecar(tmp_path):
    record = claim()
    digest = rm.save_claim_fidelity(tmp_path, "test", record)
    path = tmp_path / "research_map/test.fidelity/c.json"
    assert digest == sha256(path.read_bytes()).hexdigest()
    assert rm.load_claim_fidelity(tmp_path, "test", "c", digest) == record
    assert rm.list_claim_fidelity_refs(tmp_path, "test")[0].sha256 == digest
    assert not rm.verify_broker_receipt(tmp_path, {})
    assert not (tmp_path / ".secrets").exists()
    signed = rm.sign_broker_receipt(
        tmp_path, {"claim_id": "c", "broker_signed_at": "discard"}
    )
    assert rm.verify_broker_receipt(tmp_path, signed)
    assert not rm.verify_broker_receipt(tmp_path, signed | {"claim_id": "d"})
    if os.name == "posix":
        assert (
            tmp_path / ".secrets/paper2exec_broker.key"
        ).stat().st_mode & 0o777 == 0o600
    for bad in ("..", "x/y", "..x"):
        with pytest.raises(ValueError):
            rm.save_claim_fidelity(tmp_path, bad, record)
    (path.parent / "link.json").symlink_to(path)
    with pytest.raises(ValueError):
        rm.load_claim_fidelity(tmp_path, "test", "link")


def test_matrix():
    rec = claim()

    def verdict():
        return rm.evaluate_claim_ui_state(rec, receipt_verified=True)

    assert rm.evaluate_claim_ui_state(rec)[0] == "SPEC_LOCKED"
    assert (
        rm.evaluate_claim_ui_state(rm.ClaimFidelityRecord("c"), receipt_verified=True)[
            0
        ]
        == "UNVERIFIED"
    )
    rec.math_anchors[0].unparsed_manual = True
    assert verdict()[1] == "unparsed_math_anchor"
    rec.math_anchors[0].unparsed_manual = False
    h = rm.HyperparameterEntry("x", None, "missing_unreported")
    rec.hyperparameters.entries.append(h)
    assert verdict()[1] == "missing_hyperparameter"
    h.provenance = "inferred_default"
    h.value = 1
    assert rec.hyperparameters.inferred_names() == ["x"]
    binding = rm.SymbolBinding("x", "file.py", "f")
    rec.symbol_bindings.append(binding)
    assert verdict()[1] == "unbound_symbol"
    binding.function_ast_hash = "a" * 64
    a = rm.AssumptionEntry("a", "positive")
    rec.assumptions.entries.append(a)
    assert verdict()[1] == "unsupported_assumption"
    a.status = "violated"
    assert verdict() == ("STALE_OR_FAILED", "assumption_violated")
    a.status = "supported"
    d = rm.DiscrepancyEntry("d", "x", "one", "two")
    rec.discrepancies.entries.append(d)
    assert verdict()[1] == "unresolved_discrepancy"
    for d.resolution in ("paper_literal", "repo_canonical"):
        assert verdict()[0] == "VERIFIED"
    rec.profile = "eval.benchmark"
    assert verdict()[1] == "missing_metric_contract"
    rec.metric_contract = rm.MetricContract("accuracy", "micro_sample")
    for field, level in zip(
        vars(rec.invalidation), ("source", "spec", "code"), strict=True
    ):
        rec.expected_hashes = rm.InvalidationHashes(**{field: "b" * 64})
        assert verdict() == ("STALE_OR_FAILED", "stale_" + level)


def test_cli(tmp_path, capsys):
    def cli(*args):
        rc = main(["research-map", *args, "--workspace", str(tmp_path), "--json"])
        data = json.loads(capsys.readouterr().out)
        assert rc == 0, data
        return data

    cli("init", "m2n2")
    cli("upgrade-v2", "m2n2")
    assert len(cli("list-projects")["projects"]) == 1
    rec = claim()
    rec.discrepancies.entries.append(rm.DiscrepancyEntry("d", "size", "one", "two"))
    rec.broker_receipt = {"broker_signature": {"mac": "invalid"}}
    args = ("m2n2", "--claim-id", "c")
    put = cli("fidelity-put", *args, "--payload", json.dumps(rec.to_dict()))
    assert put["record"]["broker_receipt"] is None
    assert cli("fidelity-get", *args)["ref"]["reason_code"] == "unresolved_discrepancy"
    resolved = cli(
        "discrepancy-resolve",
        *args,
        "--discrepancy-id",
        "d",
        "--resolution",
        "repo_canonical",
    )
    assert resolved["ref"]["ui_state"] == "SPEC_LOCKED"
    rec = rm.ClaimFidelityRecord.from_dict(resolved["record"])
    rec.invalidation = rm.InvalidationHashes(
        "a" * 64, rm.compute_spec_hash(rec), "b" * 64
    )
    rec.broker_receipt = rm.sign_broker_receipt(
        tmp_path,
        {
            "project_id": "m2n2",
            "claim_id": "c",
            "profile": rec.profile,
            "invalidation": asdict(rec.invalidation),
        },
    )
    path = tmp_path / "payload.json"
    path.write_text(json.dumps(rec.to_dict()))
    assert (
        cli("fidelity-put", *args, "--payload", str(path))["ref"]["ui_state"]
        == "VERIFIED"
    )
    cli("invalidate", "m2n2", "--level", "code", "--hash", "d" * 64)
    assert cli("fidelity-get", *args)["ref"]["reason_code"] == "stale_code"
    assert (
        cli("fidelity-put", *args, "--payload", str(path))["ref"]["ui_state"]
        == "STALE_OR_FAILED"
    )


def test_cached_label_rechecked_and_bundle_isolated(tmp_path, monkeypatch):
    from dataforge_workbench.research_map import fidelity_store

    store = rm.ResearchMapStore(tmp_path)
    store.create_project(rm.m2n2_example())
    store.upgrade_project_to_v2("m2n2")
    record = claim()
    record.invalidation = rm.InvalidationHashes(
        "3" * 64, rm.compute_spec_hash(record), "4" * 64
    )
    record.broker_receipt = rm.sign_broker_receipt(
        tmp_path,
        {
            "project_id": "m2n2",
            "claim_id": "c",
            "profile": record.profile,
            "invalidation": asdict(record.invalidation),
        },
    )
    put = store.put_fidelity("m2n2", "c", record.to_dict())
    assert put["ref"]["ui_state"] == "VERIFIED"

    def forbidden(*args):
        pytest.fail("Bundle looked up broker")

    with monkeypatch.context() as patch:
        patch.setattr(fidelity_store, "verify_broker_receipt", forbidden)
        with pytest.raises(ValueError):
            rm.pack_experiment_bundle(store, "m2n2", "bundle.zip")
    key = tmp_path / ".secrets/paper2exec_broker.key"
    key.rename(key.with_suffix(".unavailable"))
    assert store.get_fidelity("m2n2", "c")["ref"]["ui_state"] == "SPEC_LOCKED"
    assert not key.exists()
    path = tmp_path / put["ref"]["path"]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        store.load_project("m2n2")


def test_broker_and_ingest_reject_links(tmp_path):
    folder = tmp_path / "other"
    folder.mkdir()
    (tmp_path / ".secrets").symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError):
        rm.sign_broker_receipt(tmp_path, {})
    assert not list(folder.iterdir())
    raw = tmp_path / "raw.pdf"
    raw.write_bytes(pdf(b"BT (document) Tj ET"))
    path = tmp_path / "paper.pdf"
    path.symlink_to(raw)
    with pytest.raises(ValueError):
        rm.extract_pdf_offline(path)
    (tmp_path / "research_map").symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError):
        rm.save_claim_fidelity(tmp_path, "p", claim())


def test_atomic_failure_preserves_original(tmp_path, monkeypatch):
    from dataforge_workbench.research_map import fidelity_store

    record = claim()
    digest = rm.save_claim_fidelity(tmp_path, "p", record)

    def fail(path, payload):
        path.write_text(payload[:5])
        raise OSError("write interrupted")

    monkeypatch.setattr(fidelity_store, "atomic_write_text", fail)
    record.math_anchors.clear()
    with pytest.raises(OSError):
        rm.save_claim_fidelity(tmp_path, "p", record)
    assert rm.load_claim_fidelity(tmp_path, "p", "c", digest) == claim()


def test_targeted_invalidation(tmp_path):
    store = rm.ResearchMapStore(tmp_path)
    store.create_project(rm.m2n2_example())
    store.upgrade_project_to_v2("m2n2")
    store.put_fidelity("m2n2", "c", claim().to_dict())
    prior = store.get_fidelity("m2n2", "mate-selection")
    store.invalidate_claims("m2n2", "source", "e" * 64, ["c"])
    assert store.get_fidelity("m2n2", "mate-selection") == prior
    assert store.get_fidelity("m2n2", "c")["ref"]["reason_code"] == "stale_source"


def test_new_claim_inherits_project_source_hash(tmp_path):
    source_hash = "9" * 64
    store = rm.ResearchMapStore(tmp_path)
    example = rm.m2n2_example()
    example.findings["raw_source_sha256"] = source_hash
    store.create_project(example)
    store.upgrade_project_to_v2("m2n2")

    put = store.put_fidelity("m2n2", "new-claim", claim().to_dict() | {"claim_id": "new-claim"})
    assert put["record"]["invalidation"]["source_hash"] == source_hash
    assert put["ref"]["ui_state"] == "SPEC_LOCKED"
    assert put["ref"]["reason_code"] != "stale_source"

    store.invalidate_claims("m2n2", "source", "8" * 64, ["new-claim"])
    invalidated = store.get_fidelity("m2n2", "new-claim")["ref"]
    assert invalidated["ui_state"] == "STALE_OR_FAILED"
    assert invalidated["reason_code"] == "stale_source"


def test_pdf_skips_font_and_xref_streams_and_handles_tj_spacing_and_sparse_ctrl(tmp_path, offline):
    font_stream = zlib.compress(b"%!PS-AdobeFont-1.0: Demo\n(unclosed font literal")
    xref_stream = zlib.compress(b"\x02\x00(unclosed xref")
    content_stream = zlib.compress(
        b"BT /F1 10 Tf [(Dory2.0)-354(4B:)-354(A)-354(Lo)-29(op)]TJ (alpha\x02beta) Tj ET"
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] /Contents 4 0 R >>",
        b"<< /Filter /FlateDecode /Length %d >>\nstream\n" % len(content_stream)
        + content_stream
        + b"\nendstream",
        b"<< /Filter /FlateDecode /Length1 12 /Length2 34 /Length3 0 /Length %d >>\nstream\n" % len(font_stream)
        + font_stream
        + b"\nendstream",
        b"<< /Type /XRef /Filter /FlateDecode /Length %d >>\nstream\n" % len(xref_stream)
        + xref_stream
        + b"\nendstream",
    ]
    data = b"%PDF-1.7\n%\xbf\xf7\xa2\xfe\n"
    for i, obj in enumerate(objects, 1):
        data += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    pdf_path = tmp_path / "arxiv_like.pdf"
    pdf_path.write_bytes(data)

    result = rm.extract_pdf_offline(pdf_path)
    assert result["extraction_status"] == "extracted"
    assert result["unreadable_reason"] is None
    assert "Dory2.0 4B: A Loop" in result["extracted_text"]
    assert "alpha beta" in result["extracted_text"]
    assert "\x02" not in result["extracted_text"]

    # Binary-heavy content (>5% non-printable) must still be rejected.
    noisy_path = tmp_path / "binary_heavy.pdf"
    noisy_path.write_bytes(pdf(b"BT (\x01\x02\x03\x04\x05\x06abc) Tj ET"))
    noisy_res = rm.extract_pdf_offline(noisy_path)
    assert noisy_res["extracted_text"] == ""
    assert noisy_res["unreadable_reason"] == "empty_or_unreadable_pdf"

    # Truncated BT stream must still report corrupt_pdf_stream.
    trunc_path = tmp_path / "truncated.pdf"
    trunc_path.write_bytes(pdf(b"BT (truncated"))
    trunc_res = rm.extract_pdf_offline(trunc_path)
    assert trunc_res["extracted_text"] == ""
    assert trunc_res["unreadable_reason"] == "corrupt_pdf_stream"

