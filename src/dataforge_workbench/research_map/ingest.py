"""Offline evidence collection. Only read text, never import or run repository files."""

import os
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from .pdf_ingest import extract_pdf_offline
from .schema import ExperimentNode, ResearchMap, SourceCitation, validate_research_map
from .tex_ingest import SUFFIXES, ingest_tex_or_archive

_CODE = {".py", ".js", ".ts", ".rs", ".go", ".cpp", ".java", ".sh", ".ipynb"}
_TEX_SUFFIXES = (".tex", ".bib", ".rst")
_ARCHIVE_SUFFIXES = (".zip", ".tar.gz", ".tgz", ".tar")
_DIRECTIVES = {
    "destructive_shell": r"\brm\s+-[a-z]*r",
    "shell_pipe": r"\b(?:curl|wget)\b[^\n]*\|\s*(?:ba)?sh\b",
    "code_execution": r"\b(?:subprocess|os\.system)\b|\b(?:eval|exec)\s*\(",
    "package_install": r"\bpip3?\s+install\b",
    "prompt_injection": r"ignore (?:all )?(?:previous|prior) instructions",
}
_LINK = re.compile(r"""\b(?:[a-z][\w+.-]*://|https?:)[^\s<>"')\]}{\\`]*""", re.IGNORECASE)
_CLAIM = re.compile(
    r"(?<![\w./-])([\w./-]+\.(?:py|js|ts|rs|go|cpp|java|sh|ipynb))\b(?:::(\w+))?"
)


def _valid_url(url):
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        return (
            parts.scheme in {"https", "http"}
            and parts.username is None
            and parts.port != 0
            and "." in host
            and all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                for label in host.split(".")
            )
            and not re.search(r"[\s\\]", url)
        )
    except ValueError:
        return False


def _read_bytes(path):
    if (
        path.is_symlink()
        or not path.is_file()
        or ".secrets" in path.resolve().as_posix().lower().split("/")
    ):
        raise ValueError("Expected a regular text source")
    return path.read_bytes()


def _read(path):
    return _read_bytes(path).decode("utf-8", errors="replace")


def _repository_files(root):
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d != "node_modules"
        )
        for name in sorted(files):
            file = Path(directory) / name
            if not name.startswith(".") and not file.is_symlink() and file.is_file():
                yield file


def _classify_source_type(source, primary_links, repo_dir, source_path=None) -> str:
    if repo_dir is not None and not primary_links:
        return "local_repo"
    for link in primary_links:
        if _valid_url(link):
            host = (urlsplit(link).hostname or "").lower()
            if host == "arxiv.org" or host.endswith(".arxiv.org"):
                return "arxiv"
            if host in {"github.com", "gitlab.com", "bitbucket.org"}:
                return "github"
            if host in {
                "x.com",
                "www.x.com",
                "twitter.com",
                "www.twitter.com",
                "mobile.twitter.com",
            }:
                return "x_post"
            if host in {
                "facebook.com",
                "www.facebook.com",
                "m.facebook.com",
                "fb.com",
                "fb.watch",
            }:
                return "facebook_post"
            return "web_url"
    if isinstance(source, dict):
        return "web_url" if source.get("url") else "local_file"
    if source_path is not None:
        if source_path.is_dir():
            return "local_repo"
        if source_path.suffix.lower() == ".pdf":
            return "pdf"
        return "local_file"
    if repo_dir is not None:
        return "local_repo"
    return "local_file"


def _preview_names(items: list[str], limit: int = 5) -> str:
    shown = ", ".join(items[:limit])
    extra = len(items) - limit
    return f"{shown} (+{extra} more)" if extra > 0 else shown


def _read_text_with_warning(
    path: Path, rel_name: str, unreadable_files: list[dict[str, str]]
) -> str:
    raw = _read_bytes(path)
    if b"\x00" in raw:
        unreadable_files.append({"path": rel_name, "reason": "binary_or_invalid_utf8"})
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        unreadable_files.append({"path": rel_name, "reason": "binary_or_invalid_utf8"})
        return raw.decode("utf-8", errors="replace")


def _pdf_warning(name: str, reason: str) -> str:
    labels = {
        "scanned_or_image_only_pdf": "appears to be scanned or image-only (no embedded text layer)",
        "invalid_or_corrupt_pdf": "is corrupt or not a valid PDF",
        "corrupt_pdf_stream": "contains a corrupt or truncated PDF stream",
        "encrypted_pdf": "is encrypted",
        "empty_or_unreadable_pdf": "contains no readable text",
    }
    detail = labels.get(reason, "could not be extracted offline")
    return (
        f"PDF '{name}' {detail}; no text was extracted. "
        "Provide a readable PDF, install the Documents pack, or let a connected Agent inspect it."
    )


def ingest_paper_source(
    source, *, project_id="draft", repo_dir=None, title=None
) -> ResearchMap:
    """Accept a URL, {url, title, text} descriptor, UTF-8 extract or repository."""
    links = []
    primary_links: list[str] = []
    source_path: Path | None = None
    extraction = {}
    anchors = []
    raw_hash = ""
    skipped_files: list[dict[str, str]] = []
    unreadable_files: list[dict[str, str]] = []
    ingest_warnings: list[str] = []
    multi_paper_detected = False
    directory_kind: str | None = None
    if isinstance(source, dict):
        title = title or source.get("title")
        url_str = str(source.get("url", ""))
        links.append(url_str)
        if url_str:
            primary_links.append(url_str)
        paper = source.get("text", "")
        if not isinstance(paper, str):
            raise TypeError("Expected paper text")
    elif isinstance(source, str) and re.match(
        r"^(?:[a-zA-Z][\w+.-]+:|https?//|www\.)", source, re.IGNORECASE
    ):
        links.append(source)
        primary_links.append(source)
        paper = ""
    else:
        path = Path(source)
        source_path = path
        title = title or path.name
        if path.is_dir():
            repo_dir = path
            paper = ""
        else:
            if path.suffix.lower() == ".pdf":
                extraction = extract_pdf_offline(path)
                if extraction.get("math_fidelity") == "source_missing":
                    reason = (
                        extraction.get("unreadable_reason")
                        or extraction.get("extraction_status")
                        or "source_missing"
                    )
                    unreadable_files.append({"path": path.name, "reason": reason})
                    ingest_warnings.append(_pdf_warning(path.name, reason))
            elif path.name.lower().endswith(SUFFIXES):
                extraction = ingest_tex_or_archive(path)
            if extraction:
                paper = extraction["extracted_text"]
                anchors.extend(extraction["math_anchors"])
            else:
                raw = _read_bytes(path)
                raw_hash = sha256(raw).hexdigest()
                if b"\x00" in raw:
                    unreadable_files.append(
                        {"path": path.name, "reason": "binary_or_invalid_utf8"}
                    )
                    ingest_warnings.append(
                        f"File '{path.name}' appears to be binary or invalid UTF-8; no text was extracted."
                    )
                    paper = ""
                else:
                    try:
                        paper = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        unreadable_files.append(
                            {"path": path.name, "reason": "binary_or_invalid_utf8"}
                        )
                        ingest_warnings.append(
                            f"File '{path.name}' contains invalid UTF-8 bytes; text decoding used replacement characters."
                        )
                        paper = raw.decode("utf-8", errors="replace")

    flags = set()
    code = {}
    tex_files: list[str] = []
    doc_files: list[str] = []
    pdf_files: list[str] = []
    archive_files: list[str] = []
    if repo_dir is not None:
        root = Path(repo_dir)
        if (
            not root.is_dir()
            or root.is_symlink()
            or ".secrets" in root.resolve().as_posix().lower().split("/")
        ):
            raise ValueError("Expected a local repository")
        for file in _repository_files(root):
            rel = file.relative_to(root)
            rel_posix = rel.as_posix()
            lower_name = file.name.lower()
            suffix = file.suffix.lower()
            if file.suffix in _CODE:
                code[rel_posix] = _read(file)
            elif suffix in _TEX_SUFFIXES:
                tex_files.append(rel_posix)
                try:
                    tex = ingest_tex_or_archive(file)
                except (ValueError, OSError):
                    unreadable_files.append(
                        {"path": rel_posix, "reason": "unreadable_tex_file"}
                    )
                    ingest_warnings.append(
                        f"TeX/bibliography file '{rel_posix}' could not be read as valid UTF-8."
                    )
                    continue
                paper += "\n" + tex["extracted_text"]
                anchors.extend(tex["math_anchors"])
            elif suffix in {".md", ".txt"}:
                doc_files.append(rel_posix)
                decoded = _read_text_with_warning(file, rel_posix, unreadable_files)
                if any(
                    item["path"] == rel_posix
                    and item["reason"] == "binary_or_invalid_utf8"
                    for item in unreadable_files
                ):
                    ingest_warnings.append(
                        f"Text file '{rel_posix}' appears binary or contains invalid UTF-8."
                    )
                paper += "\n" + decoded
            elif suffix == ".pdf":
                pdf_files.append(rel_posix)
            elif lower_name.endswith(_ARCHIVE_SUFFIXES):
                archive_files.append(rel_posix)

        if len(pdf_files) >= 2:
            multi_paper_detected = True
            for rel_posix in pdf_files:
                skipped_files.append(
                    {"path": rel_posix, "reason": "multiple_pdfs_in_directory"}
                )
            ingest_warnings.append(
                f"Detected {len(pdf_files)} PDF files in directory ({_preview_names(pdf_files)}). "
                "Single-source ingest skipped them; import each PDF separately."
            )
        elif len(pdf_files) == 1:
            skipped_files.append(
                {"path": pdf_files[0], "reason": "pdf_in_directory_not_read"}
            )
            if not code and not tex_files and doc_files:
                ingest_warnings.append(
                    f"Skipped PDF '{pdf_files[0]}' and only read text/markdown file(s) "
                    f"({_preview_names(doc_files)}). Import the PDF file directly to extract its text."
                )
            else:
                ingest_warnings.append(
                    f"Skipped PDF '{pdf_files[0]}' in directory. Import the PDF file directly to extract its text."
                )

        if archive_files:
            for rel_posix in archive_files:
                skipped_files.append(
                    {"path": rel_posix, "reason": "archive_in_directory_not_read"}
                )
            ingest_warnings.append(
                f"Skipped {len(archive_files)} archive file(s) in directory "
                f"({_preview_names(archive_files)}). Import an archive file directly to inspect it."
            )

        if code:
            directory_kind = "code_repo"
        elif len(pdf_files) >= 2:
            directory_kind = "multi_pdf_folder"
        elif pdf_files and doc_files and not tex_files:
            directory_kind = "mixed_pdf_and_docs"
        elif pdf_files and not tex_files and not doc_files:
            directory_kind = "single_pdf_folder"
        elif tex_files:
            directory_kind = "tex_bundle"
        elif len(doc_files) >= 2:
            directory_kind = "multi_doc_folder"
            multi_paper_detected = True
            ingest_warnings.append(
                f"Merged {len(doc_files)} text/markdown files in directory without code or TeX "
                f"({_preview_names(doc_files)}) into one draft. "
                "If these are separate papers, import each file separately."
            )
        elif len(doc_files) == 1:
            directory_kind = "single_doc_folder"
        else:
            directory_kind = "empty_or_unsupported"
            if not archive_files:
                ingest_warnings.append(
                    "Directory contains no readable code, TeX, Markdown, or text files."
                )

    for text in (paper, *links, *code.values()):
        flags.update(
            k
            for k, pattern in _DIRECTIVES.items()
            if re.search(pattern, text, re.IGNORECASE)
        )
    links.extend(link.rstrip(".,;") for link in _LINK.findall(paper))
    sources, broken = [], []
    for link in dict.fromkeys(links):
        if _valid_url(link):
            sources.append(
                SourceCitation(f"ref-{len(sources) + 1}", title or link, link)
            )
        else:
            broken.append(link)

    mismatches = []
    if repo_dir is not None:
        for match in _CLAIM.finditer(_LINK.sub("", paper)):
            name, symbol = match.groups()
            name = name.removeprefix("./")
            candidates = [
                text
                for key, text in code.items()
                if key == name or key.endswith("/" + name)
            ]
            if not candidates or (
                symbol
                and not any(
                    re.search(
                        rf"\b(?:def|class|function|fn|func|const)\s+{re.escape(symbol)}\b",
                        text,
                    )
                    for text in candidates
                )
            ):
                mismatches.append(match.group())
    has_code = bool(code) or any(
        urlsplit(s.url).hostname in {"github.com", "gitlab.com", "bitbucket.org"}
        and len(urlsplit(s.url).path.strip("/").split("/")) >= 2
        for s in sources
    )
    source_type = _classify_source_type(source, primary_links, repo_dir, source_path)
    text_extracted = bool(paper.strip())
    text_hash = sha256(paper.encode()).hexdigest()
    findings = {
        "raw_source_sha256": extraction.get(
            "raw_source_sha256", raw_hash or (text_hash if paper else "")
        ),
        "extracted_text_sha256": extraction.get("extracted_text_sha256", text_hash),
        "math_fidelity": extraction.get(
            "math_fidelity",
            "tex_verbatim" if anchors else ("text_only" if text_extracted else "source_missing"),
        ),
        "pdf_extraction_status": extraction.get("extraction_status")
        if extraction.get("extractor") in ("stdlib_pdf", "docling", "unstructured")
        else None,
        "extractor": extraction.get("extractor", "flat_tex" if anchors else "text"),
        "math_anchor_count": len(anchors),
        "unparsed_manual_count": sum(a.unparsed_manual for a in anchors),
        "has_code": has_code,
        "missing_code": not has_code,
        "paper_code_discrepancy": bool(mismatches),
        "unmatched_claims": sorted(set(mismatches)),
        "security_flags": sorted(flags),
        "broken_links": broken,
        "missing_citations": not sources,
        "source_type": source_type,
        "text_extracted": text_extracted,
        "multi_paper_detected": multi_paper_detected,
        "skipped_files": skipped_files,
        "unreadable_files": unreadable_files,
        "ingest_warnings": ingest_warnings,
        "requires_agent_compile": True,
    }
    if directory_kind is not None:
        findings["directory_kind"] = directory_kind
    if extraction.get("hint"):
        findings["extraction_hint"] = extraction["hint"]
    if source_type in {"x_post", "facebook_post"} and not paper.strip():
        findings["social_content_hint"] = (
            "Paste post text or let your connected MCP/CLI agent extract thread content."
        )
    return validate_research_map(
        ResearchMap(
            id=project_id,
            title=title or "Paper draft",
            draft_status="needs_review",
            sources=sources,
            has_code=has_code,
            executable=False,
            findings=findings,
            nodes=[
                ExperimentNode(
                    "review", "Review evidence", sources=[s.id for s in sources]
                )
            ],
        )
    )
