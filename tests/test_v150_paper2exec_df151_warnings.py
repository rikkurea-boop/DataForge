"""DF-151: Warn when Paper2Exec skips multiple, mixed, or unreadable files."""

import json
import zlib
from pathlib import Path

import pytest

from dataforge_workbench.cli.main import main
from dataforge_workbench.research_map import ingest_paper_source, validate_research_map


def _pdf(content: bytes, *, image: bool = False) -> bytes:
    compressed = zlib.compress(content)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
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


def test_directory_with_two_pdfs_warns_and_does_not_claim_read(tmp_path: Path, offline):
    (tmp_path / "paper_a.pdf").write_bytes(_pdf(b"BT (Paper A https://example.org/a) Tj ET"))
    (tmp_path / "paper_b.pdf").write_bytes(_pdf(b"BT (Paper B https://example.org/b) Tj ET"))

    draft = ingest_paper_source(tmp_path)
    assert validate_research_map(draft.to_dict()) == draft
    f = draft.findings
    assert f["directory_kind"] == "multi_pdf_folder"
    assert f["multi_paper_detected"] is True
    assert f["text_extracted"] is False
    assert f["math_fidelity"] == "source_missing"
    assert f["missing_citations"] is True
    assert f["skipped_files"] == [
        {"path": "paper_a.pdf", "reason": "multiple_pdfs_in_directory"},
        {"path": "paper_b.pdf", "reason": "multiple_pdfs_in_directory"},
    ]
    assert any("2 PDF" in w and "paper_a.pdf" in w and "paper_b.pdf" in w for w in f["ingest_warnings"])


def test_directory_with_pdf_and_readme_reports_skipped_pdf_honestly(tmp_path: Path, offline):
    (tmp_path / "paper.pdf").write_bytes(_pdf(b"BT (Main paper body) Tj ET"))
    (tmp_path / "README.md").write_text("Notes pointing to https://example.org/project\n", encoding="utf-8")

    draft = ingest_paper_source(tmp_path)
    f = draft.findings
    assert f["directory_kind"] == "mixed_pdf_and_docs"
    assert f["multi_paper_detected"] is False
    assert f["skipped_files"] == [{"path": "paper.pdf", "reason": "pdf_in_directory_not_read"}]
    assert any("paper.pdf" in w and "README.md" in w for w in f["ingest_warnings"])
    assert len(draft.sources) == 1
    assert f["text_extracted"] is True


def test_directory_with_two_txt_files_warns_multi_doc_merged(tmp_path: Path):
    (tmp_path / "paper1.txt").write_text("First https://example.org/one\n", encoding="utf-8")
    (tmp_path / "paper2.txt").write_text("Second https://example.org/two\n", encoding="utf-8")

    draft = ingest_paper_source(tmp_path)
    f = draft.findings
    assert f["directory_kind"] == "multi_doc_folder"
    assert f["multi_paper_detected"] is True
    assert len(draft.sources) == 2
    assert any("paper1.txt" in w and "paper2.txt" in w for w in f["ingest_warnings"])


def test_scanned_corrupt_and_url_less_single_pdfs(tmp_path: Path, offline):
    scanned = tmp_path / "scan.pdf"
    scanned.write_bytes(_pdf(b"BT (Ignored image) Tj ET", image=True))
    scanned_draft = ingest_paper_source(scanned)
    assert scanned_draft.findings["text_extracted"] is False
    assert scanned_draft.findings["math_fidelity"] == "source_missing"
    assert scanned_draft.findings["unreadable_files"] == [
        {"path": "scan.pdf", "reason": "scanned_or_image_only_pdf"}
    ]
    assert any("scanned" in w or "image-only" in w for w in scanned_draft.findings["ingest_warnings"])

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"\x80\xffnot-a-pdf")
    corrupt_draft = ingest_paper_source(corrupt)
    assert corrupt_draft.findings["text_extracted"] is False
    assert corrupt_draft.findings["unreadable_files"] == [
        {"path": "corrupt.pdf", "reason": "invalid_or_corrupt_pdf"}
    ]
    assert any("corrupt" in w for w in corrupt_draft.findings["ingest_warnings"])

    no_url = tmp_path / "local_only.pdf"
    no_url.write_bytes(_pdf(b"BT (Local theorem without links) Tj ET"))
    no_url_draft = ingest_paper_source(no_url)
    assert no_url_draft.findings["text_extracted"] is True
    assert no_url_draft.findings["missing_citations"] is True
    assert no_url_draft.findings["unreadable_files"] == []
    assert no_url_draft.findings["skipped_files"] == []
    assert no_url_draft.findings["ingest_warnings"] == []


def test_single_tex_bundle_and_code_repo_stay_clean(tmp_path: Path):
    tex_dir = tmp_path / "tex_bundle"
    tex_dir.mkdir()
    (tex_dir / "main.tex").write_text(r"\begin{equation}x=1\end{equation}", encoding="utf-8")
    (tex_dir / "appendix.tex").write_text(r"\begin{equation}y=2\end{equation}", encoding="utf-8")
    (tex_dir / "refs.bib").write_text("@article{a, title={Demo}}\n", encoding="utf-8")
    tex_draft = ingest_paper_source(tex_dir)
    assert tex_draft.findings["directory_kind"] == "tex_bundle"
    assert tex_draft.findings["multi_paper_detected"] is False
    assert tex_draft.findings["skipped_files"] == []
    assert tex_draft.findings["ingest_warnings"] == []
    assert tex_draft.findings["math_anchor_count"] == 2

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "train.py").write_text("def train():\n    return 1\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("See train.py::train\n", encoding="utf-8")
    repo_draft = ingest_paper_source(repo_dir)
    assert repo_draft.findings["directory_kind"] == "code_repo"
    assert repo_draft.findings["multi_paper_detected"] is False
    assert repo_draft.findings["skipped_files"] == []
    assert repo_draft.findings["ingest_warnings"] == []
    assert repo_draft.has_code is True


def test_url_only_descriptor_is_not_marked_text_extracted():
    draft = ingest_paper_source({"url": "https://arxiv.org/abs/2501.00001"})
    assert len(draft.sources) == 1
    assert draft.findings["text_extracted"] is False


def test_cli_ingest_exposes_skipped_pdf_warnings_json(tmp_path: Path, offline, capsys):
    folder = tmp_path / "papers"
    folder.mkdir()
    (folder / "one.pdf").write_bytes(_pdf(b"BT (One) Tj ET"))
    (folder / "two.pdf").write_bytes(_pdf(b"BT (Two) Tj ET"))
    ws = tmp_path / "ws"
    ws.mkdir()

    rc = main(["research-map", "ingest", str(folder), "--workspace", str(ws), "--project-id", "multi", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    findings = payload["map"]["findings"]
    assert findings["multi_paper_detected"] is True
    assert findings["text_extracted"] is False
    assert len(findings["skipped_files"]) == 2
    assert findings["ingest_warnings"]


def test_latex_href_urls_and_local_source_type_classification(tmp_path: Path, offline):
    tex = tmp_path / "paper.tex"
    tex.write_text(
        r"\href{https://huggingface.co/nvidia/Dory2}{Dory2~\raisebox{-0.15em}{\includegraphics[height=1em]{hf}}}"
        "\n"
        r"Repo: \url{https://github.com/org/repo}}"
        "\n"
        r"Note: \href{https://example.org/doc.}{doc}.",
        encoding="utf-8",
    )
    tex_draft = ingest_paper_source(tex)
    urls = [s.url for s in tex_draft.sources]
    assert "https://huggingface.co/nvidia/Dory2" in urls
    assert "https://github.com/org/repo" in urls
    assert "https://example.org/doc" in urls
    assert all("}" not in u and "{" not in u for u in urls)
    assert tex_draft.findings["broken_links"] == []
    assert tex_draft.findings["source_type"] == "local_file"

    pdf_path = tmp_path / "cited.pdf"
    pdf_path.write_bytes(_pdf(b"BT (See https://github.com/org/repo for code) Tj ET"))
    pdf_draft = ingest_paper_source(pdf_path)
    assert pdf_draft.findings["source_type"] == "pdf"

    repo_dir = tmp_path / "local_repo"
    repo_dir.mkdir()
    (repo_dir / "README.md").write_text("Paper https://arxiv.org/abs/2501.00001\n", encoding="utf-8")
    (repo_dir / "main.py").write_text("def run(): pass\n", encoding="utf-8")
    assert ingest_paper_source(repo_dir).findings["source_type"] == "local_repo"

    assert ingest_paper_source("https://arxiv.org/abs/2501.00001").findings["source_type"] == "arxiv"
    assert ingest_paper_source("https://github.com/org/repo").findings["source_type"] == "github"
    assert ingest_paper_source("https://x.com/user/status/1").findings["source_type"] == "x_post"
    assert ingest_paper_source("https://facebook.com/post/1").findings["source_type"] == "facebook_post"

