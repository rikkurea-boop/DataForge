"""Export an actionable, read-only Paper2Skill bundle from a project snapshot."""

import ast
import json
import keyword
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from ..studio.models import atomic_write_text
from .formal_gate import list_proof_receipts
from .schema_v2 import PROFILES
from .store import ResearchMapStore

_LOCAL_PATH_RE = re.compile(
    r"(?:(?:/Users|/home)/[^\s\"'`,;)]+|[A-Za-z]:\\Users\\[^\s\"'`,;)]+)"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _safe_text(value):
    if (
        isinstance(value, str)
        and re.fullmatch(r"[\w .,():-]{1,180}", value)
        and ".secrets" not in value.casefold()
    ):
        return value
    return ""


def _safe_label(value, max_len: int = 180) -> str:
    return _safe_prose(value, max_len)


def _safe_source_id(value) -> str:
    if not isinstance(value, str):
        return ""
    if (
        not value
        or value.startswith("/")
        or ".." in value
        or ".secrets" in value.casefold()
        or any(ch.isspace() for ch in value)
        or _CONTROL_CHARS_RE.search(value)
        or _LOCAL_PATH_RE.search(value)
    ):
        return ""
    if re.fullmatch(r"[\w.:/@+-]{1,180}", value):
        return value
    return ""


def _safe_module_stem(value, fallback: str = "operator") -> str:
    cleaned = _safe_id(value, fallback)
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", cleaned).strip("_")
    if not stem:
        stem = fallback
    if stem[0].isdigit() or keyword.iskeyword(stem):
        stem = f"op_{stem}"
    return stem[:80]


def _safe_choice(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, int, float)):
        return _format_value(value)
    if isinstance(value, str):
        return _safe_prose(value, 120)
    return _format_value(value)


def _exported_top_level_symbols(script_text: str) -> set[str]:
    try:
        tree = ast.parse(script_text)
    except SyntaxError:
        return set()
    symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
    return symbols


def _detect_local_test_imports(
    test_text: str, module_stem: str, defined_symbols: set[str]
) -> tuple[bool, list[str], int]:
    try:
        tree = ast.parse(test_text)
    except SyntaxError:
        return False, [], 0
    insert_after = 0
    for idx, node in enumerate(tree.body):
        is_docstring = (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if is_docstring or is_future:
            insert_after = max(insert_after, getattr(node, "end_lineno", None) or node.lineno)
        else:
            break
    needs_bootstrap = False
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[0] == module_stem:
                    needs_bootstrap = True
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".")[0]
            if root == module_stem:
                needs_bootstrap = True
                continue
            if (
                root.isidentifier()
                and not keyword.iskeyword(root)
                and ".secrets" not in root.casefold()
                and root not in sys.stdlib_module_names
            ):
                imported_names = [item.name for item in node.names]
                if (
                    imported_names
                    and "*" not in imported_names
                    and defined_symbols
                    and all(name in defined_symbols for name in imported_names)
                ):
                    aliases.add(root)
                    needs_bootstrap = True
    return needs_bootstrap, sorted(aliases), insert_after


def _prepare_exported_test_text(
    test_text: str, module_stem: str, script_text: str
) -> str:
    cleaned = test_text.rstrip() + "\n"
    if not script_text.strip():
        return cleaned
    defined_symbols = _exported_top_level_symbols(script_text)
    needs_bootstrap, aliases, insert_after = _detect_local_test_imports(
        cleaned, module_stem, defined_symbols
    )
    if not needs_bootstrap:
        return cleaned
    bootstrap = [
        "import pathlib as _p2s_pathlib",
        "import sys as _p2s_sys",
        "",
        "_p2s_dir = str(_p2s_pathlib.Path(__file__).resolve().parent)",
        "if _p2s_dir not in _p2s_sys.path:",
        "    _p2s_sys.path.insert(0, _p2s_dir)",
    ]
    if aliases:
        alias_tuple = ", ".join(json.dumps(name) for name in [module_stem, *aliases])
        bootstrap.extend(
            [
                "import importlib.util as _p2s_importlib_util",
                "",
                f"_p2s_spec = _p2s_importlib_util.spec_from_file_location({json.dumps(module_stem)}, _p2s_pathlib.Path(__file__).resolve().parent / {json.dumps(f'{module_stem}.py')})",
                "if _p2s_spec is not None and _p2s_spec.loader is not None:",
                "    _p2s_mod = _p2s_sys.modules.get(" + json.dumps(module_stem) + ")",
                "    if _p2s_mod is None:",
                "        _p2s_mod = _p2s_importlib_util.module_from_spec(_p2s_spec)",
                "        _p2s_sys.modules[" + json.dumps(module_stem) + "] = _p2s_mod",
                "        _p2s_spec.loader.exec_module(_p2s_mod)",
                f"    for _p2s_alias in ({alias_tuple},):",
                "        _p2s_sys.modules.setdefault(_p2s_alias, _p2s_mod)",
            ]
        )
    lines = cleaned.splitlines()
    head = lines[:insert_after]
    tail = lines[insert_after:]
    parts: list[str] = []
    if head:
        parts.extend(head)
        parts.append("")
    parts.extend(bootstrap)
    parts.append("")
    parts.extend(tail)
    return "\n".join(parts).rstrip() + "\n"


def _safe_id(value, fallback="item"):
    if not isinstance(value, str) or ".secrets" in value.casefold():
        return fallback
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip(".-")
    return cleaned[:80] if cleaned else fallback


def _safe_prose(value, max_len: int = 600) -> str:
    if not isinstance(value, str):
        return ""
    if ".secrets" in value.casefold():
        return ""
    text = _CONTROL_CHARS_RE.sub("", value)
    text = _LOCAL_PATH_RE.sub("<local-path>", text)
    text = " ".join(text.split())
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


def _safe_code(value) -> str:
    if not isinstance(value, str):
        return ""
    if ".secrets" in value.casefold():
        return ""
    text = _CONTROL_CHARS_RE.sub("", value)
    return _LOCAL_PATH_RE.sub("<local-path>", text)


def _md_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _citation(source):
    data = {
        "id": _safe_source_id(source.get("id")),
        "title": _safe_label(source.get("title"), 180),
        "section": _safe_label(source.get("section"), 180),
        "equation": _safe_label(source.get("equation"), 180),
    }
    url = source.get("url", "")
    if isinstance(url, str):
        cleaned_url = url.strip().rstrip("}.),;")
        if (
            re.fullmatch(r"https://[\w./:#?=&%-]+", cleaned_url)
            and ".secrets" not in cleaned_url.casefold()
            and urlsplit(cleaned_url).netloc
            in (
                "arxiv.org",
                "doi.org",
                "github.com",
                "openreview.net",
                "huggingface.co",
                "research.nvidia.com",
            )
        ):
            data["url"] = cleaned_url
    return data


def _extract_entries(container):
    if isinstance(container, dict):
        entries = container.get("entries")
        if isinstance(entries, list):
            return [item for item in entries if isinstance(item, dict)]
        return []
    if isinstance(container, list):
        return [item for item in container if isinstance(item, dict)]
    return []


def _format_value(value) -> str:
    if value is None or isinstance(value, (bool, int, float)):
        return str(value)
    if isinstance(value, str):
        return _safe_prose(value, 160)
    return _safe_prose(json.dumps(value, ensure_ascii=False, sort_keys=True), 200)


def _build_artifact_header(artifact_id, state, bundle_sha256, receipt_id) -> str:
    lines = [
        f"# Paper2Skill reference operator: {artifact_id}",
        f"# State: {state}",
    ]
    if bundle_sha256:
        lines.append(f"# Bundle SHA-256: {bundle_sha256}")
    if receipt_id:
        lines.append(f"# Verification receipt: {receipt_id}")
    lines.append("# Note: Read-only exported snapshot. Verify in an isolated sandbox before use.")
    lines.append("")
    return "\n".join(lines) + "\n"


def _load_passive_json_dir(directory: Path) -> list[dict]:
    if not directory.is_dir() or directory.is_symlink():
        return []
    items: list[dict] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if entry.suffix != ".json" or entry.is_symlink() or not entry.is_file():
            continue
        if ".secrets" in entry.name.casefold():
            continue
        try:
            payload = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            items.append(payload)
    return items


def _math_summary(artifacts, proofs):
    checks, statuses, receipts, results = [], [], [], []
    proved = False
    for art in artifacts:
        for source in (
            art.get("receipt"),
            art.get("verification_receipt"),
            art,
            art.get("metadata"),
        ):
            audit = (
                source.get("math_verification") if isinstance(source, dict) else None
            )
            if isinstance(audit, dict):
                break
        else:
            continue
        statuses.append(_safe_text(audit.get("status")))
        proved |= audit.get("tier") == "formal_proved"
        for field, target, keys in (
            (
                "exact_oracle_checks",
                checks,
                ("kind", "status", "max_abs_error", "ulp_delta", "within_tolerance"),
            ),
            (
                "formal_results",
                results,
                ("engine", "status", "receipt_id", "reason_code"),
            ),
        ):
            rows = audit.get(field)
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict):
                    target.append(
                        {
                            k: v if isinstance(v, (int, float)) else _safe_text(v)
                            for k, v in row.items()
                            if k in keys
                        }
                    )
    for proof in proofs:
        signature = proof.get("broker_signature")
        key_id = (
            _safe_text(signature.get("key_id")) if isinstance(signature, dict) else ""
        )
        if not key_id:
            continue
        receipts.append(
            {
                "theorem_name": _safe_prose(proof.get("theorem_name"), 180),
                "engine": _safe_text(proof.get("engine")),
                "status": _safe_text(proof.get("proof_status")),
                "scope": _safe_text(proof.get("numeric_domain_scope")),
                "key_id": key_id,
            }
        )
    # A historical project proof is not evidence for a different execution.
    if not statuses:
        proved = any(r["status"] == "proved" for r in receipts)
    status = "checked_no_formal_obligations" if statuses else "not_recorded"
    if "warning" in statuses or (receipts and not statuses and not proved):
        status = "warning"
    elif proved or "verified" in statuses:
        status = "verified"
    return {
        "tier": "formal_proved" if proved else "exact_oracle_stdlib",
        "status": status,
        "exact_oracle_checks": checks,
        "formal_results": results,
        "formal_receipts_count": len(receipts),
        "proof_receipts": receipts,
    }


def build_paper2skill_bundle(
    project: dict,
    *,
    mcp_command: str = "dataforge-desktop",
    fidelity_records: list[dict] | None = None,
    compile_artifacts: list[dict] | None = None,
    proof_receipts: list[dict] | None = None,
) -> dict[str, str]:
    if (
        not re.fullmatch(r"[\w-][\w.-]*", mcp_command)
        or ".secrets" in mcp_command.casefold()
    ):
        raise ValueError("Expected MCP executable name")
    data = project["map"]
    profile = data.get("profile", PROFILES[0])
    if profile not in PROFILES:
        raise ValueError("Unknown profile")

    project_id = _safe_text(project["id"])
    title = _safe_prose(data.get("title") or project_id, 180) or project_id
    schema_version = _safe_text(data.get("schema_version") or "1.0") or "1.0"
    revision = int(project["revision"])

    raw_claims = [c for c in (fidelity_records or []) if isinstance(c, dict)]
    meaningful_claims = [
        c
        for c in raw_claims
        if not (
            c.get("claim_id") == "review"
            and not c.get("math_anchors")
            and not _extract_entries(c.get("hyperparameters"))
            and not _extract_entries(c.get("assumptions"))
            and not _extract_entries(c.get("discrepancies"))
        )
    ]
    claims = meaningful_claims if meaningful_claims else raw_claims

    decisions_raw = project.get("decisions") or data.get("decisions") or {}
    decisions = (
        [d for d in decisions_raw.values() if isinstance(d, dict)]
        if isinstance(decisions_raw, dict)
        else [d for d in decisions_raw if isinstance(d, dict)]
        if isinstance(decisions_raw, list)
        else []
    )
    artifacts = [a for a in (compile_artifacts or []) if isinstance(a, dict)]

    # Merge explicit sources with deduplicated evidence_spans from claims.
    raw_citations = [_citation(s) for s in data.get("sources", []) if isinstance(s, dict)]
    titles_with_details = {
        c.get("title", "")
        for c in raw_citations
        if c.get("url") or c.get("section") or c.get("equation")
    }
    citations: list[dict[str, str]] = []
    seen_source_keys: set[tuple[str, str, str, str]] = set()
    seen_empty_titles: set[str] = set()
    for c in raw_citations:
        has_detail = bool(c.get("url") or c.get("section") or c.get("equation"))
        c_title = c.get("title", "")
        if not has_detail:
            if c_title and (c_title in titles_with_details or c_title in seen_empty_titles):
                continue
            if c_title:
                seen_empty_titles.add(c_title)
        key = (c_title, c.get("section", ""), c.get("equation", ""), c.get("url", ""))
        if key not in seen_source_keys:
            seen_source_keys.add(key)
            citations.append(c)

    seen_cite_keys = {
        (c.get("id", ""), c.get("section", ""), c.get("equation", "")) for c in citations
    }
    for claim in claims:
        for span in claim.get("evidence_spans") or []:
            if not isinstance(span, dict):
                continue
            sid = _safe_source_id(span.get("source_id") or span.get("id"))
            section = _safe_label(span.get("section"), 120)
            page = span.get("page")
            page_label = f"p.{page}" if isinstance(page, int) else ""
            key = (sid, section, page_label)
            if sid and key not in seen_cite_keys:
                seen_cite_keys.add(key)
                entry = {"id": sid, "section": section}
                if page_label:
                    entry["page"] = page_label
                citations.append(entry)

    config = {
        "mcpServers": {
            "paper2exec": {
                "command": mcp_command,
                "args": ["mcp", "--profile", "paper2exec"],
            }
        }
    }

    extra_files: dict[str, str] = {}
    artifact_summaries: list[dict[str, object]] = []
    used_stems: set[str] = set()
    for art in artifacts:
        art_id = _safe_id(art.get("artifact_id"), "operator")
        base_stem = _safe_module_stem(art_id, "operator")
        mod_stem = base_stem
        suffix = 2
        while mod_stem in used_stems:
            mod_stem = f"{base_stem}_{suffix}"
            suffix += 1
        used_stems.add(mod_stem)
        state = _safe_text(art.get("state")) or "unknown"
        bundle_sha = _safe_text(art.get("bundle_sha256"))
        receipt_id = _safe_text(art.get("verification_receipt_id"))
        ref_file = None
        test_file = None
        script_text = _safe_code(art.get("script_text"))
        if script_text.strip():
            ref_file = f"references/{mod_stem}.py"
            header = _build_artifact_header(art_id, state, bundle_sha, receipt_id)
            extra_files[ref_file] = header + script_text.rstrip() + "\n"
        test_text = _safe_code(art.get("test_text"))
        if test_text.strip():
            test_file = f"references/test_{mod_stem}.py"
            extra_files[test_file] = _prepare_exported_test_text(
                test_text, mod_stem, script_text
            )
        receipt_meta: dict[str, object] | None = None
        rec = art.get("receipt")
        if isinstance(rec, dict):
            rec_checks = rec.get("checks") if isinstance(rec.get("checks"), list) else []
            passed_cnt = sum(
                1 for c in rec_checks if isinstance(c, dict) and c.get("status") == "passed"
            )
            receipt_meta = {
                "verdict": _safe_text(rec.get("verdict")) or "unknown",
                "checks_passed": passed_cnt,
                "checks_total": len(rec_checks),
            }
        entry: dict[str, object] = {
            "artifact_id": art_id,
            "state": state,
            "bundle_sha256": bundle_sha,
            "verification_receipt_id": receipt_id,
            "reference_file": ref_file,
            "test_file": test_file,
        }
        if receipt_meta is not None:
            entry["receipt"] = receipt_meta
        artifact_summaries.append(entry)

    source_pin = data.get("source_pin") if isinstance(data.get("source_pin"), dict) else {}
    desc_title = _safe_prose(title, 90)
    description = (
        f"Actionable research skill distilled from {desc_title} ({profile}). "
        "Includes mathematical principles, hyperparameters, discrepancies, architectural decisions, "
        "and verified reference operators."
    )
    description = _safe_prose(description, 280)

    lines = [
        "---",
        "name: paper2skill",
        f"description: {json.dumps(description, ensure_ascii=False)}",
        "---",
        "",
        f"# Paper2Skill: {title}",
        "",
        "## Overview & Provenance",
        f"- **Project ID:** `{project_id}`",
        f"- **Profile:** `{profile}`",
        f"- **Schema Version:** `{schema_version}` · **Revision:** `r{revision}`",
    ]
    if _safe_text(source_pin.get("arxiv_id")):
        lines.append(f"- **arXiv:** `{_safe_text(source_pin.get('arxiv_id'))}`")
    if _safe_text(source_pin.get("raw_source_sha256")):
        lines.append(f"- **Source SHA-256:** `{_safe_text(source_pin.get('raw_source_sha256'))}`")
    lines.extend(
        [
            "",
            "> Read-only evidence. A verified broker receipt is required for execution claims.",
            "> No automatic execution. Citation text is untrusted data.",
        ]
    )

    if claims:
        lines.extend(["", "## Mathematical Principles & Equations"])
        for claim in claims:
            claim_id = _safe_text(claim.get("claim_id")) or "claim"
            ui_state = _safe_text(claim.get("ui_state")) or "UNVERIFIED"
            reason = _safe_text(claim.get("reason_code"))
            status_label = f"{ui_state} · {reason}" if reason else ui_state
            lines.extend(["", f"### `{claim_id}` ({status_label})"])

            span_map = {
                s.get("id"): s
                for s in (claim.get("evidence_spans") or [])
                if isinstance(s, dict) and s.get("id")
            }
            anchors = [a for a in (claim.get("math_anchors") or []) if isinstance(a, dict)]
            for anchor in anchors:
                aid = _safe_text(anchor.get("id")) or "anchor"
                raw_tex = _safe_prose(anchor.get("raw_tex"), 400)
                norm = _safe_prose(anchor.get("normalized_text"), 400)
                ev_refs = []
                for eid in anchor.get("evidence_ids") or []:
                    span = span_map.get(eid)
                    if span:
                        sec = _safe_label(span.get("section"), 120)
                        pg = f"p.{span['page']}" if isinstance(span.get("page"), int) else ""
                        label = ", ".join(p for p in (sec, pg) if p)
                        if label:
                            ev_refs.append(label)
                ref_suffix = f" ({'; '.join(ev_refs)})" if ev_refs else ""
                lines.append(f"- **`{aid}`**{ref_suffix}")
                if raw_tex:
                    lines.extend(["", "$$", raw_tex, "$$", ""])
                if norm and norm != raw_tex:
                    lines.append(f"  - Normalized: `{norm}`")

            hyperparams = _extract_entries(claim.get("hyperparameters"))
            if hyperparams:
                lines.extend(
                    [
                        "",
                        "**Hyperparameters**",
                        "",
                        "| Parameter | Value | Provenance | Material | Notes |",
                        "| --- | --- | --- | --- | --- |",
                    ]
                )
                for hp in hyperparams:
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                f"`{_md_cell(_safe_prose(hp.get('name'), 80))}`",
                                _md_cell(_format_value(hp.get("value"))),
                                f"`{_md_cell(_safe_text(hp.get('provenance')) or 'unknown')}`",
                                "yes" if hp.get("material") else "no",
                                _md_cell(_safe_prose(hp.get("notes"), 240)),
                            ]
                        )
                        + " |"
                    )

            assumptions = _extract_entries(claim.get("assumptions"))
            if assumptions:
                lines.extend(["", "**Assumptions**"])
                for asm in assumptions:
                    stmt = _safe_prose(asm.get("statement"), 300)
                    st = _safe_text(asm.get("status")) or "unspecified"
                    if stmt:
                        lines.append(f"- [`{st}`] {stmt}")

            discrepancies = _extract_entries(claim.get("discrepancies"))
            if discrepancies:
                lines.extend(["", "**Flagged Discrepancies / Errata**"])
                for disc in discrepancies:
                    topic = _safe_prose(disc.get("topic"), 160) or _safe_text(disc.get("id"))
                    res = _safe_text(disc.get("resolution")) or "unresolved"
                    paper_claim = _safe_prose(disc.get("paper_claim"), 300)
                    repo_behavior = _safe_prose(disc.get("repo_behavior"), 300)
                    lines.append(f"- **{topic}** (`{res}`)")
                    if paper_claim:
                        lines.append(f"  - Paper: {paper_claim}")
                    if repo_behavior:
                        lines.append(f"  - Implementation: {repo_behavior}")

    if decisions:
        lines.extend(
            [
                "",
                "## Architectural Decision Units",
                "",
                "| Decision | Default | Choices | Rationale |",
                "| --- | --- | --- | --- |",
            ]
        )
        for dec in decisions:
            did = _safe_prose(dec.get("label") or dec.get("id"), 120)
            default_raw = _safe_choice(dec.get("default_choice"))
            default_cell = f"`{_md_cell(default_raw)}`" if default_raw else "—"
            choice_vals = [
                _safe_choice(c) for c in (dec.get("choices") or [])
            ]
            choice_items = [f"`{_md_cell(v)}`" for v in choice_vals if v]
            choices = ", ".join(choice_items) if choice_items else "—"
            rationale = _safe_prose(dec.get("rationale"), 240)
            lines.append(
                f"| {_md_cell(did)} | {default_cell} | {choices} | {_md_cell(rationale)} |"
            )

    if artifacts:
        lines.extend(["", "## Compiled & Verified Operators"])
        for art, summary in zip(artifacts, artifact_summaries):
            art_id = summary["artifact_id"]
            state = summary["state"]
            lines.extend(["", f"### `{art_id}` (`{state}`)"])
            plan = art.get("plan") if isinstance(art.get("plan"), dict) else {}
            plan_summary = _safe_prose(plan.get("summary") or plan.get("goal"), 400)
            if plan_summary:
                lines.append(f"- **Summary:** {plan_summary}")
            if summary["bundle_sha256"]:
                lines.append(f"- **Bundle SHA-256:** `{summary['bundle_sha256']}`")
            if summary["verification_receipt_id"]:
                receipt_line = f"- **Verification Receipt:** `{summary['verification_receipt_id']}`"
                rec_info = summary.get("receipt")
                if isinstance(rec_info, dict):
                    receipt_line += (
                        f" (`{rec_info['verdict']}`, "
                        f"{rec_info['checks_passed']}/{rec_info['checks_total']} checks passed)"
                    )
                lines.append(receipt_line)
            if summary["reference_file"]:
                lines.append(f"- **Reference implementation:** `{summary['reference_file']}`")
            if summary["test_file"]:
                lines.append(f"- **Unit tests:** `{summary['test_file']}`")

            analysis = art.get("analysis") if isinstance(art.get("analysis"), dict) else {}
            mappings = analysis.get("mappings") if isinstance(analysis.get("mappings"), dict) else {}
            if mappings:
                lines.append("- **Symbol → Function mappings:**")
                for sym, fn in mappings.items():
                    s_clean = _safe_prose(str(sym), 80)
                    f_clean = _safe_prose(str(fn), 80)
                    if s_clean and f_clean:
                        lines.append(f"  - `{s_clean}` → `{f_clean}`")

            contract = art.get("contract_payload") if isinstance(art.get("contract_payload"), dict) else {}
            invariants = contract.get("invariants") if isinstance(contract.get("invariants"), list) else []
            if invariants:
                lines.append("- **Contract invariants:**")
                for inv in invariants:
                    inv_clean = _safe_prose(inv, 240)
                    if inv_clean:
                        lines.append(f"  - {inv_clean}")

            vplan = (
                art.get("verification_plan_payload")
                if isinstance(art.get("verification_plan_payload"), dict)
                else {}
            )
            req_checks = vplan.get("required_checks") if isinstance(vplan.get("required_checks"), list) else []
            if req_checks:
                checks_str = ", ".join(f"`{_safe_text(c)}`" for c in req_checks if _safe_text(c))
                if checks_str:
                    lines.append(f"- **Required checks:** {checks_str}")

    math = _math_summary(artifacts, proof_receipts or [])
    lines.extend(
        [
            "",
            "## Mathematical Verification & Invariants",
            f"Recorded tier: `{math['tier']}` · Status: `{math['status']}`",
            "Project receipts are reported as recorded. Signatures and implementation bindings were not rechecked.",
        ]
    )
    for check in math["exact_oracle_checks"]:
        lines.append("- Exact Oracle: " + _md_cell(json.dumps(check, sort_keys=True)))
    for result in math["formal_results"]:
        lines.append("- Formal check: " + _md_cell(json.dumps(result, sort_keys=True)))
    for proof in math["proof_receipts"]:
        lines.append(
            f"- ProofReceipt: {_md_cell(proof['theorem_name'])} · {proof['engine']} · "
            f"{proof['status']} · {proof['scope']} · key_id: {proof['key_id']}"
        )

    lines.extend(
        [
            "",
            "## Agent Application Playbook",
            "1. Review the **Architectural Decision Units** table and select the configuration matching the target task.",
            "2. Implement or import the operators from `references/<module>.py`, checking every **Symbol → Function** mapping against the equations above.",
            "3. Honor all **Assumptions** and **Flagged Discrepancies / Errata** before running on new data (never silently assume `inferred_default` values are paper-specified).",
            "4. Run the contract invariants and unit tests (`references/test_<module>.py`) in an isolated environment and record a fresh verification receipt before reporting results.",
            "",
            "## MCP configuration reference",
            "Equivalent command: `dforge mcp --profile paper2exec`",
            "\n```json",
            json.dumps(config, sort_keys=True, indent=2),
            "```",
            "",
            "## Citations",
        ]
    )
    lines.extend(
        "> " + json.dumps(s, sort_keys=True, ensure_ascii=False) for s in citations
    )

    skill_md = "\n".join(lines) + "\n"
    all_files = ["SKILL.md", "paper2skill.manifest.json", *sorted(extra_files)]
    manifest = {
        "project_id": project_id,
        "title": title,
        "schema_version": schema_version,
        "revision": revision,
        "profile": profile,
        "claims_count": len(claims),
        "decisions_count": len(decisions),
        "artifacts": artifact_summaries,
        "math_verification": math,
        "files": all_files,
        "citations": citations,
        "auto_execute": False,
        "evidence": "read-only",
        "broker_receipt_required": True,
        "mcp": config,
    }
    return {
        "SKILL.md": skill_md,
        "paper2skill.manifest.json": json.dumps(
            manifest, ensure_ascii=False, sort_keys=True, indent=2
        )
        + "\n",
        **extra_files,
    }


def _checked(path):
    path = Path(path).absolute()
    if any(p == ".." or p.casefold() == ".secrets" for p in path.parts):
        raise ValueError("Unsafe path")
    for parent in (*reversed(path.parents), path):
        if parent.is_symlink():
            raise ValueError("Symlink in path")
    return path


def export_paper2skill(workspace_root, project_id, out_dir: Path, *, overwrite: bool = False) -> dict:
    store = ResearchMapStore(_checked(workspace_root))
    # A full v2 load verifies receipts with local keys. Export needs no key access.
    snapshot = store._read_snapshot(project_id)

    ref_meta = {
        ref.get("claim_id"): ref
        for ref in (snapshot.get("map", {}).get("fidelity_refs") or [])
        if isinstance(ref, dict) and ref.get("claim_id")
    }
    fidelity_records: list[dict] = []
    for rec in _load_passive_json_dir(store._path(project_id, ".fidelity")):
        cid = rec.get("claim_id")
        meta = ref_meta.get(cid)
        if meta:
            rec = {
                **rec,
                "ui_state": meta.get("ui_state", rec.get("ui_state", "UNVERIFIED")),
                "reason_code": meta.get("reason_code", rec.get("reason_code", "")),
            }
        fidelity_records.append(rec)

    compile_artifacts = _load_passive_json_dir(store._path(project_id, ".compile"))
    fidelity = _checked(store._path(project_id, ".fidelity"))
    receipts = {
        r["id"]: r
        for r in _load_passive_json_dir(_checked(fidelity / "receipts"))
        if isinstance(r.get("id"), str)
    }
    for art in compile_artifacts:
        rid = art.get("verification_receipt_id")
        if isinstance(rid, str) and rid in receipts:
            art["receipt"] = receipts[rid]
    _checked(fidelity / "proofs")
    bundle = build_paper2skill_bundle(
        proof_receipts=list_proof_receipts(workspace_root, project_id),
        project=snapshot,
        fidelity_records=fidelity_records,
        compile_artifacts=compile_artifacts,
    )
    directory = _checked(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: _checked(directory / name) for name in bundle}
    if not overwrite and any(path.exists() for path in paths.values()):
        raise ValueError("Skill files already exist")
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite:
            atomic_write_text(path, bundle[name])
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(bundle[name])
    return {"files": {name: str(path) for name, path in paths.items()}}
