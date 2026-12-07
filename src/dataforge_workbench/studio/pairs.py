"""Contrastive pair store and Unsloth SFT JSONL exporter for Studio Workbench."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import stat
import tempfile
import unicodedata
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO

from dataforge_workbench.desktop.data_pages import DatasetReviewService, DesktopDataError
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.security.paths import (
    external_relative_path,
    open_artifact_file,
    pin_artifact_directory,
    regular_artifact_mode,
)
from dataforge_workbench.state.locks import LocalFileLock

from .finetune_export import safe_export_slug
from .models import (
    ContrastivePair,
    SftExportBundle,
    StudioError,
    _workspace_dir,
    atomic_write_text,
    filter_tags,
    require_text,
    stable_digest,
)
from .pair_quality import PairQualityGate

_MAX_JSONL_LINE_BYTES = 1024 * 1024


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _read_jsonl_rows(stream: BinaryIO) -> Iterator[Any]:
    while line := stream.readline(_MAX_JSONL_LINE_BYTES + 1):
        if len(line) > _MAX_JSONL_LINE_BYTES:
            raise ValueError("JSONL row exceeds the byte limit")
        if line.strip():
            yield json.loads(
                line.decode("utf-8"), parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_json_object,
            )


class StudioPairStore:
    """Append/dedupe JSONL store for behavioral contrastive pairs."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.path = self.workspace / "studio" / "contrastive_pairs.jsonl"
        self.lock_path = self.workspace / "state" / "locks" / "studio-pairs.lock"

    def list_pairs(self, *, trait: str | None = None) -> list[ContrastivePair]:
        path = _workspace_dir(self.path)
        try:
            path.lstat()
            source = open_artifact_file(path)
        except FileNotFoundError:
            return []
        target_trait = trait.strip() if isinstance(trait, str) and trait.strip() else None
        pairs: list[ContrastivePair] = []
        with source:
            for row in _read_jsonl_rows(source):
                pair = ContrastivePair.from_dict(row)
                if target_trait is None or pair.trait == target_trait:
                    pairs.append(pair)
        return pairs

    def _save_all(self, pairs: Sequence[ContrastivePair]) -> None:
        payload = "\n".join(
            json.dumps(item.to_dict(), ensure_ascii=False, sort_keys=True) for item in pairs
        )
        atomic_write_text(self.path, f"{payload}\n" if payload else "")

    def add_pair(
        self,
        *,
        trait: str,
        prompt: str,
        positive_response: str,
        negative_response: str,
        source_dataset_id: str | None = None,
        source_record_id: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> tuple[ContrastivePair, bool]:
        clean_trait = require_text(trait, "trait", max_chars=128)
        clean_prompt = require_text(prompt, "prompt", max_chars=16384)
        clean_pos = require_text(positive_response, "positive_response", max_chars=16384)
        clean_neg = require_text(negative_response, "negative_response", max_chars=16384)
        if clean_pos == clean_neg:
            raise StudioError(
                "DF618",
                "positive_response and negative_response must differ for contrastive steering",
            )
        pair_id = stable_digest(
            "pair",
            {
                "trait": clean_trait,
                "prompt": clean_prompt,
                "positive_response": clean_pos,
                "negative_response": clean_neg,
            },
        )
        created = ContrastivePair(
            pair_id=pair_id, trait=clean_trait, prompt=clean_prompt,
            positive_response=clean_pos, negative_response=clean_neg,
            source_dataset_id=source_dataset_id, source_record_id=source_record_id,
            tags=filter_tags(tags),
        )
        return self.add_pairs((created,))[0]

    def add_pairs(self, pairs: Sequence[ContrastivePair]) -> list[tuple[ContrastivePair, bool]]:
        with LocalFileLock(self.lock_path, timeout=30):
            existing = self.list_pairs()
            by_id = {pair.pair_id: pair for pair in existing}
            result = []
            for pair in pairs:
                prior = by_id.get(pair.pair_id)
                result.append((prior or pair, prior is None))
                if prior is None:
                    by_id[pair.pair_id] = pair
                    existing.append(pair)
            if any(created for _, created in result):
                self._save_all(existing)
            return result

    def delete_pair(self, pair_id: str) -> bool:
        clean_id = require_text(pair_id, "pair_id", max_chars=128)
        with LocalFileLock(self.lock_path, timeout=30):
            existing = self.list_pairs()
            remaining = [item for item in existing if item.pair_id != clean_id]
            if len(remaining) == len(existing):
                return False
            self._save_all(remaining)
            return True

    def export_contrastive_jsonl(
        self,
        *,
        trait: str | None = None,
        output_path: str | Path | None = None,
    ) -> Path:
        selected = self.list_pairs(trait=trait)
        if not selected:
            raise StudioError("DF618", "No contrastive pairs available to export")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (trait or "all").strip()).strip("._-") or "all"
        destination = (
            Path(output_path)
            if output_path is not None
            else self.workspace / "studio" / "exports" / f"contrastive_{slug}.jsonl"
        )
        lines = [
            json.dumps(
                {
                    "pair_id": item.pair_id,
                    "trait": item.trait,
                    "prompt": item.prompt,
                    "positive": item.positive_response,
                    "negative": item.negative_response,
                },
                ensure_ascii=False,
            )
            for item in selected
        ]
        atomic_write_text(destination, "\n".join(lines) + "\n")
        return destination


def export_preference_jsonl(
    workspace: str | Path, *, trait: str | None = None, output_name: str | None = None,
) -> dict[str, Any]:
    """Export contrastive pairs as prompt/chosen/rejected JSONL."""
    return _export_preference_rows(workspace, None, trait=trait, output_name=output_name)


def _preference_store_rows(store: StudioPairStore) -> Iterator[dict[str, Any]]:
    try:
        store.path.lstat()
        source = open_artifact_file(store.path)
    except FileNotFoundError:
        return
    # Read raw fields so legacy blank pairs reach QA before strict model validation.
    with source:
        for row in _read_jsonl_rows(source):
            if not isinstance(row, dict):
                raise ValueError("Pair store rows must be objects")
            yield {
                "prompt": row.get("prompt"),
                "chosen": row.get("positive_response"),
                "rejected": row.get("negative_response"),
                "trait": require_text(row.get("trait"), "trait", max_chars=128),
                "pair_id": require_text(row.get("pair_id"), "pair_id", max_chars=128),
            }


def _preference_export_name(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    name = require_text(value, field, max_chars=128)
    try:
        if external_relative_path(name).name == name:
            return name
    except ValueError:
        pass
    raise StudioError("DF618", f"{field} must be a safe single name") from None


def export_preference_from_dataset_rows(
    workspace: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    trait: str | None = None,
    output_name: str | None = None,
) -> dict[str, Any]:
    """Export rows with prompt (or input), chosen, rejected, and optional trait/pair_id.

    An explicit trait filters labeled rows and is the default for unlabeled rows.
    QA counts cover matching candidates, including those dropped from the export.
    """
    return _export_preference_rows(workspace, rows, trait=trait, output_name=output_name)


def _export_preference_rows(
    workspace: str | Path,
    rows: Iterable[Mapping[str, Any]] | None,
    *,
    trait: str | None,
    output_name: str | None,
) -> dict[str, Any]:
    clean_trait = _preference_export_name(trait, "trait")
    name = _preference_export_name(output_name, "output_name") or clean_trait
    slug = safe_export_slug(name or "", fallback="all")
    qa = {
        "empty_fields_count": 0,
        "identical_response_count": 0,
        "duplicate_prompt_count": 0,
        "length_ratio_warnings": 0,
    }
    prompts: set[bytes] = set()
    triplets: set[bytes] = set()
    gate = PairQualityGate()
    pair_count = 0
    digest = hashlib.sha256()
    try:
        root = _workspace_dir(workspace)
        if rows is None:
            rows = _preference_store_rows(StudioPairStore(root))
        studio = root / "studio"
        exports = studio / "exports"
        for directory in (studio, exports):
            with pin_artifact_directory(directory.parent) as parent_fd:
                target = directory.name if parent_fd is not None else directory
                try:
                    if parent_fd is None:
                        os.mkdir(target)
                    else:
                        os.mkdir(target, dir_fd=parent_fd)
                except FileExistsError:
                    pass
        with pin_artifact_directory(exports) as dir_fd:
            dir_kwargs = {"dir_fd": dir_fd} if dir_fd is not None else {}
            replace_kwargs = {"src_dir_fd": dir_fd, "dst_dir_fd": dir_fd} if dir_fd is not None else {}
            temp_name = f".preference-{uuid.uuid4().hex}.tmp"
            temp = temp_name if dir_fd is not None else exports / temp_name
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            fd = os.open(temp, flags, 0o600, **dir_kwargs)
            try:
                with os.fdopen(fd, "wb") as stream:
                    for row in rows:
                        row_trait = row.get("trait")
                        if row_trait is None:
                            row_trait = clean_trait or "preference"
                        row_trait = require_text(row_trait, "trait", max_chars=128)
                        if clean_trait is not None and row_trait != clean_trait:
                            continue
                        pair_count += 1
                        fields = (
                            row.get("prompt", row.get("input")),
                            row.get("chosen", row.get("positive_response")),
                            row.get("rejected", row.get("negative_response")),
                        )
                        prompt, chosen, rejected = (value.strip() if isinstance(value, str) else "" for value in fields)
                        if prompt:
                            normalized = " ".join(unicodedata.normalize("NFC", prompt).casefold().split())
                            prompt_key = hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).digest()
                            qa["duplicate_prompt_count"] += prompt_key in prompts
                            prompts.add(prompt_key)

                        empty = not (prompt and chosen and rejected)
                        identical = bool(chosen) and (
                            chosen == rejected or gate.is_identical_normalized(chosen, rejected)
                        )
                        qa["empty_fields_count"] += empty
                        qa["identical_response_count"] += identical
                        shortest = min(len(chosen), len(rejected))
                        if shortest and max(len(chosen), len(rejected)) > 8 * shortest:
                            qa["length_ratio_warnings"] += 1
                        if empty or identical:
                            continue

                        require_text(prompt, "prompt", max_chars=16384)
                        require_text(chosen, "chosen", max_chars=16384)
                        require_text(rejected, "rejected", max_chars=16384)
                        triplet = hashlib.blake2b(
                            json.dumps((prompt, chosen, rejected), ensure_ascii=False).encode("utf-8"),
                            digest_size=16,
                        ).digest()
                        if triplet in triplets:
                            continue
                        is_reversed, _ = gate.check_and_register(
                            prompt_key=prompt_key,
                            chosen=chosen,
                            rejected=rejected,
                        )
                        if is_reversed:
                            continue
                        gate.check_split(prompt_key, row.get("split"))
                        triplets.add(triplet)
                        pair_id = row.get("pair_id")
                        if pair_id is None:
                            pair_id = stable_digest("pair", {
                                "trait": row_trait, "prompt": prompt,
                                "positive_response": chosen, "negative_response": rejected,
                            })
                        record = {
                            "prompt": prompt,
                            "chosen": chosen,
                            "rejected": rejected,
                            "trait": row_trait,
                            "pair_id": require_text(pair_id, "pair_id", max_chars=128),
                        }
                        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                        stream.write(line)
                        digest.update(line)
                sha256 = digest.hexdigest()
                path = exports / f"preference_{slug}_{sha256}.jsonl"
                dest = path.name if dir_fd is not None else path
                try:
                    metadata = os.stat(dest, follow_symlinks=False, **dir_kwargs)
                except FileNotFoundError:
                    pass
                else:
                    if not stat.S_ISREG(regular_artifact_mode(metadata)):
                        raise ValueError("Preference export destination must be a regular file")
                os.replace(temp, dest, **replace_kwargs)
            finally:
                try:
                    os.unlink(temp, **dir_kwargs)
                except FileNotFoundError:
                    pass
    except (OSError, ValueError):
        raise StudioError("DF618", "Could not safely export preference pairs") from None

    valid_count = len(triplets)
    dropped_count = pair_count - valid_count
    gate_qa: dict[str, int] = {}
    if gate.reversed_pair_count:
        gate_qa["reversed_pair_count"] = gate.reversed_pair_count
    if gate.split_leakage_count:
        gate_qa["split_leakage_count"] = gate.split_leakage_count
    warnings = [
        {"code": code, "severity": "warning", "count": count}
        for code, count in (
            ("EMPTY_FIELDS", qa["empty_fields_count"]),
            ("IDENTICAL_RESPONSES", qa["identical_response_count"]),
            ("DUPLICATE_PROMPT", qa["duplicate_prompt_count"]),
            ("LENGTH_RATIO_OUTLIER", qa["length_ratio_warnings"]),
            ("REVERSED_PAIR_CONFLICT", gate.reversed_pair_count),
            ("SPLIT_LEAKAGE", gate.split_leakage_count),
        )
        if count
    ]
    return {
        "path": str(path),
        "pair_count": pair_count,
        "valid_count": valid_count,
        "dropped_count": dropped_count,
        "trait": clean_trait,
        "sha256": sha256,
        "qa": {**qa, **gate_qa, "valid_count": valid_count, "dropped_count": dropped_count, "warnings": warnings},
    }


def _workspace_review_service(workspace: Path) -> DatasetReviewService:
    return DatasetReviewService(
        workspace / "state" / "dataforge.sqlite",
        workspace / "artifacts",
    )


@contextmanager
def _dataset_export_rows(
    workspace: str | Path,
    manifest_artifact_id: str,
    *,
    splits: tuple[str, ...] = ("train",),
    max_rows: int | None = None,
):
    service = _workspace_review_service(Path(workspace))
    try:
        state, store = service._open()
    except DesktopDataError as exc:
        raise StudioError(exc.code, f"Workspace state is unavailable ({exc.code})") from None
    try:
        _artifact, _ref, manifest = service._read_manifest(state, store, manifest_artifact_id)
        dataset_id = str(manifest.get("dataset_id") or manifest_artifact_id)
        exports = manifest.get("exports")
        if not isinstance(exports, dict):
            raise StudioError("DF475", "Dataset manifest contains no exports section")

        def rows() -> Iterator[dict[str, Any]]:
            count = 0
            preference_keys = (
                "prompt", "chosen", "rejected", "positive_response", "negative_response", "trait", "pair_id",
            )
            for split in splits:
                split_entry = exports.get(split)
                if not isinstance(split_entry, dict) or not split_entry.get("artifact_id"):
                    continue
                ref = ArtifactRef(str(split_entry["artifact_id"]), str(split_entry["content_hash"]))
                if not store.exists(ref):
                    raise StudioError("DF476", f"Missing split export artifact for {split}")
                with store.open(ref) as stream:
                    for row in _read_jsonl_rows(stream):
                        if not isinstance(row, dict):
                            continue
                        yield {
                            "record_id": str(row.get("id") or row.get("training_record_id") or ""),
                            "split": split,
                            "input": row.get("input"),
                            "output": row.get("output"),
                            "source_record_id": row.get("source_record_id"),
                            "source_group_id": row.get("source_group_id"),
                            **{key: row[key] for key in preference_keys if key in row},
                        }
                        count += 1
                        if max_rows is not None and count >= max_rows:
                            return

        yield dataset_id, rows()
    except DesktopDataError as exc:
        raise StudioError(exc.code, f"Failed to read dataset manifest ({exc.code})") from None
    finally:
        state.close()


def read_dataset_export_rows(
    workspace: str | Path,
    manifest_artifact_id: str,
    *,
    splits: tuple[str, ...] = ("train",),
    max_rows: int | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Read all train rows by default; other splits and row limits require opt-in."""
    with _dataset_export_rows(workspace, manifest_artifact_id, splits=splits, max_rows=max_rows) as (dataset_id, rows):
        return dataset_id, list(rows)


def import_pairs_from_dataset(
    workspace: str | Path,
    manifest_artifact_id: str,
    *,
    trait: str,
    negative_prefix: str = "[Generic unsteered draft]",
    limit: int = 50,
) -> dict[str, Any]:
    """Seed contrastive pairs from a curated DataForge dataset manifest."""
    clean_trait = require_text(trait, "trait", max_chars=128)
    clean_manifest = require_text(manifest_artifact_id, "manifest_artifact_id", max_chars=256)
    dataset_id, rows = read_dataset_export_rows(workspace, clean_manifest, max_rows=max(limit * 2, 100))
    store = StudioPairStore(workspace)
    added: list[ContrastivePair] = []
    skipped_missing_target = 0
    duplicates = 0
    pending: list[ContrastivePair] = []
    existing_ids = {pair.pair_id for pair in store.list_pairs()}
    for row in rows:
        if len(pending) >= limit:
            break
        prompt_val = row.get("input")
        target_val = row.get("output")
        if not isinstance(prompt_val, str) or not prompt_val.strip():
            continue
        if not isinstance(target_val, str) or not target_val.strip():
            skipped_missing_target += 1
            continue
        negative = f"{negative_prefix} {prompt_val.strip()[:240]}"
        if negative == target_val.strip():
            negative = f"{negative_prefix} [baseline]"
        clean_prompt = require_text(prompt_val.strip(), "prompt", max_chars=16384)
        clean_pos = require_text(target_val.strip(), "positive_response", max_chars=16384)
        clean_neg = require_text(negative, "negative_response", max_chars=16384)
        if clean_pos == clean_neg:
            raise StudioError("DF618", "positive_response and negative_response must differ for contrastive steering")
        pair_id = stable_digest("pair", {"trait": clean_trait, "prompt": clean_prompt,
            "positive_response": clean_pos, "negative_response": clean_neg})
        if pair_id in existing_ids:
            duplicates += 1
            continue
        existing_ids.add(pair_id)
        pending.append(ContrastivePair(
            pair_id=pair_id, trait=clean_trait, prompt=clean_prompt,
            positive_response=clean_pos, negative_response=clean_neg,
            source_dataset_id=dataset_id, source_record_id=str(row.get("record_id") or ""),
            tags=("imported_dataset", str(row.get("split") or "train")),
        ))
    for pair, created in store.add_pairs(pending):
        if created:
            added.append(pair)
        else:
            duplicates += 1
    if not added and duplicates == 0:
        raise StudioError(
            "DF618",
            "No usable (input, output) rows found in manifest; add pairs manually or export teacher/source pairs",
        )
    return {
        "dataset_id": dataset_id,
        "manifest_artifact_id": clean_manifest,
        "trait": clean_trait,
        "imported_count": len(added),
        "duplicate_count": duplicates,
        "skipped_missing_target": skipped_missing_target,
        "pairs": [item.to_dict() for item in added],
    }


def export_unsloth_sft_jsonl(
    workspace: str | Path,
    *,
    manifest_artifact_id: str | None = None,
    records: Sequence[Mapping[str, Any]] | None = None,
    dataset_name: str | None = None,
    system_prompt: str = "",
    output_dir: str | Path | None = None,
) -> SftExportBundle:
    """Export Unsloth SFTTrainer-compatible JSONL from a DataForge manifest or explicit rows."""
    ws = Path(workspace)
    resolved_name = dataset_name or manifest_artifact_id or "custom_studio_sft"
    if records is not None:
        source = nullcontext((resolved_name, iter(records)))
    elif manifest_artifact_id:
        source = _dataset_export_rows(ws, manifest_artifact_id)
    else:
        raise StudioError("DF618", "Either manifest_artifact_id or records must be provided")

    target_dir = Path(output_dir) if output_dir is not None else ws / "studio" / "exports"
    target_dir.mkdir(parents=True, exist_ok=True)
    temp_path = None
    count = 0
    digest = hashlib.sha256()
    try:
        with source as (resolved_dataset_id, source_rows):
            resolved_name = dataset_name or resolved_dataset_id
            safe_slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in resolved_name)[:64]
            safe_slug = safe_slug.encode("utf-8")[:160].decode("utf-8", errors="ignore")
            with tempfile.NamedTemporaryFile(mode="wb", dir=target_dir, delete=False) as handle:
                temp_path = Path(handle.name)
                for row in source_rows:
                    if row.get("split") not in (None, "", "train"):
                        continue
                    prompt_val = row.get("input") or row.get("prompt") or row.get("instruction")
                    output_val = row.get("output") or row.get("target") or row.get("response")
                    if not isinstance(prompt_val, str) or not prompt_val.strip():
                        continue
                    if not isinstance(output_val, str) or not output_val.strip():
                        continue
                    messages = []
                    if system_prompt.strip():
                        messages.append({"role": "system", "content": system_prompt.strip()})
                    messages.append({"role": "user", "content": prompt_val.strip()})
                    messages.append({"role": "assistant", "content": output_val.strip()})
                    encoded = (json.dumps({
                        "instruction": prompt_val.strip(), "output": output_val.strip(),
                        "messages": messages,
                        "source_record_id": row.get("record_id") or row.get("source_record_id"),
                    }, ensure_ascii=False) + "\n").encode("utf-8")
                    handle.write(encoded)
                    digest.update(encoded)
                    count += 1
            if not count:
                raise StudioError(
                    "DF812",
                    "No records with both non-empty input and output were found for Unsloth SFT export. Import an SFT pairs file (.jsonl/.csv/.tsv) or paired dataset.",
                )
            out_path = target_dir / f"sft_{safe_slug}_{digest.hexdigest()}.jsonl"
            temp_path.replace(out_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    sha256 = digest.hexdigest()
    bundle_id = stable_digest("sft", {"dataset": resolved_name, "sha256": sha256, "count": count})
    return SftExportBundle(
        bundle_id=bundle_id, dataset_name=resolved_name,
        format_version="dataforge.unsloth-sft.v1", record_count=count,
        sft_jsonl_path=str(out_path), source_manifest_id=manifest_artifact_id, sha256=sha256,
    )


_MAX_SFT_IMPORT_BYTES = 64 * 1024 * 1024
_MAX_SFT_IMPORT_ROWS = 200_000
_INPUT_PAIR_KEYS = ("input", "instruction", "prompt", "source", "ja", "jp", "question", "src")
_OUTPUT_PAIR_KEYS = ("output", "response", "target", "completion", "vi", "vn", "answer", "tgt")


def _extract_sft_pair(row: Mapping[str, Any]) -> tuple[str, str] | None:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        system_parts: list[str] = []
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            if role == "system":
                system_parts.append(content.strip())
            elif role == "user":
                user_parts.append(content.strip())
            elif role == "assistant":
                assistant_parts.append(content.strip())
        if user_parts and assistant_parts:
            prompt_text = "\n\n".join([*system_parts, "\n\n".join(user_parts)])
            return prompt_text, assistant_parts[-1]

    lower_map = {
        str(k).strip().lower(): v
        for k, v in row.items()
        if isinstance(k, str)
    }
    inp_val = next((lower_map[k] for k in _INPUT_PAIR_KEYS if isinstance(lower_map.get(k), str) and lower_map[k].strip()), None)
    out_val = next((lower_map[k] for k in _OUTPUT_PAIR_KEYS if isinstance(lower_map.get(k), str) and lower_map[k].strip()), None)
    if inp_val is None or out_val is None:
        return None
    context_val = lower_map.get("context")
    if isinstance(context_val, str) and context_val.strip():
        inp_text = f"{inp_val.strip()}\n\n{context_val.strip()}"
    else:
        inp_text = inp_val.strip()
    return inp_text, out_val.strip()


def _sanitize_dataset_display_name(raw_name: str) -> str:
    cleaned = "".join(
        ch for ch in raw_name
        if unicodedata.category(ch) not in {"Cc", "Cf", "Cs"}
    )
    cleaned = re.sub(r"[\\/:~]+", "_", cleaned).strip(" .")
    if not cleaned:
        return "Imported_SFT_Dataset"
    while len(cleaned.encode("utf-8")) > 400 or len(cleaned) > 120:
        cleaned = cleaned[:-1]
    return cleaned.strip() or "Imported_SFT_Dataset"


_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]",
    re.IGNORECASE,
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z]+")
_UNACCENTED_VI_WORDS: frozenset[str] = frozenset(
    {
        "toi", "khong", "duoc", "nguoi", "ngay", "nhung", "cua", "mot", "se", "ho",
        "ban", "lam", "cho", "voi", "nay", "khi", "da", "dang", "rat", "nhieu",
        "mai", "goi", "biet", "muon", "noi", "den", "di", "ve", "nha", "qua",
        "nua", "gi", "sao", "roi", "chua", "phai", "cung", "the", "nhu", "de",
        "tu", "trong", "ngoai", "tren", "duoi",
    }
)


def _compute_sft_qa_warnings(
    pairs: Sequence[tuple[str, str]],
    *,
    skipped_count: int,
) -> list[dict[str, Any]]:
    """Run deterministic pre-flight QA checks on imported (input, output) pairs."""
    warnings: list[dict[str, Any]] = []
    if skipped_count > 0:
        warnings.append(
            {
                "code": "SKIPPED_ROWS",
                "severity": "warning",
                "count": skipped_count,
                "message": f"Skipped {skipped_count} invalid or duplicate rows during import.",
            }
        )

    length_outliers: list[int] = []
    for idx, (inp, out) in enumerate(pairs, start=1):
        in_len = len(inp.strip())
        out_len = len(out.strip())
        short_len = max(1, min(in_len, out_len))
        long_len = max(in_len, out_len)
        if long_len / short_len >= 5.0 and abs(in_len - out_len) >= 20:
            length_outliers.append(idx)
    if length_outliers:
        warnings.append(
            {
                "code": "LENGTH_RATIO_OUTLIER",
                "severity": "warning",
                "count": len(length_outliers),
                "sample_rows": length_outliers[:3],
                "message": (
                    f"{len(length_outliers)} pair(s) have >=5x input/output length imbalance "
                    f"(e.g. rows {length_outliers[:3]})."
                ),
            }
        )

    total = len(pairs)
    if total > 0:
        vi_diacritic_count = sum(1 for _, out in pairs if _VI_DIACRITIC_RE.search(out))
        if vi_diacritic_count / total >= 0.25:
            unaccented_rows: list[int] = []
            for idx, (_, out) in enumerate(pairs, start=1):
                if not out.isascii():
                    continue
                tokens = _WORD_TOKEN_RE.findall(out.lower())
                if len(tokens) >= 3 and sum(1 for tok in tokens if tok in _UNACCENTED_VI_WORDS) >= 2:
                    unaccented_rows.append(idx)
            if unaccented_rows:
                warnings.append(
                    {
                        "code": "SUSPECTED_MISSING_VI_DIACRITICS",
                        "severity": "warning",
                        "count": len(unaccented_rows),
                        "sample_rows": unaccented_rows[:3],
                        "message": (
                            f"{len(unaccented_rows)} target output(s) look like unaccented Vietnamese "
                            f"without tone diacritics (e.g. rows {unaccented_rows[:3]})."
                        ),
                    }
                )

    if total < 200:
        warnings.append(
            {
                "code": "SMALL_DATASET",
                "severity": "info",
                "count": total,
                "message": (
                    f"Dataset has {total} pairs; 500–2,000+ clean pairs are recommended "
                    "for natural translation generalization."
                ),
            }
        )
    return warnings


def import_sft_pairs_file(
    workspace: str | Path,
    source_path: str | Path,
    *,
    display_name: str | None = None,
) -> dict[str, Any]:
    """Import a .jsonl, .csv, or .tsv SFT pairs file directly into a verified M11 dataset."""
    ws = Path(workspace)
    target = Path(source_path)
    try:
        st = target.lstat()
    except OSError:
        raise StudioError("DF102", f"Source file not found: {source_path}") from None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise StudioError("DF103", "Source must be a regular non-symlink file")
    suffix = target.suffix.lower()
    if suffix not in {".jsonl", ".csv", ".tsv"}:
        raise StudioError("DF103", "Supported SFT pair files are .jsonl, .csv, and .tsv")
    if st.st_size > _MAX_SFT_IMPORT_BYTES:
        raise StudioError("DF616", "SFT source file exceeds 64 MiB limit")

    pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    skipped_count = 0
    try:
        with target.open("r", encoding="utf-8-sig", errors="strict", newline="") as handle:
            if suffix == ".jsonl":
                for raw_line in handle:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if len(pairs) + skipped_count >= _MAX_SFT_IMPORT_ROWS:
                        raise StudioError("DF616", "SFT source file exceeds maximum row limit")
                    row = json.loads(line)
                    if not isinstance(row, Mapping):
                        skipped_count += 1
                        continue
                    pair = _extract_sft_pair(row)
                    if pair is None or "\x00" in pair[0] or "\x00" in pair[1]:
                        skipped_count += 1
                        continue
                    if pair in seen_pairs:
                        skipped_count += 1
                        continue
                    seen_pairs.add(pair)
                    pairs.append(pair)
            else:
                reader = csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ",", strict=True)
                for row in reader:
                    if len(pairs) + skipped_count >= _MAX_SFT_IMPORT_ROWS:
                        raise StudioError("DF616", "SFT source file exceeds maximum row limit")
                    pair = _extract_sft_pair(row)
                    if pair is None or "\x00" in pair[0] or "\x00" in pair[1]:
                        skipped_count += 1
                        continue
                    if pair in seen_pairs:
                        skipped_count += 1
                        continue
                    seen_pairs.add(pair)
                    pairs.append(pair)
    except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as exc:
        raise StudioError("DF617", f"Malformed SFT input file: {exc}") from None

    if not pairs:
        raise StudioError(
            "DF812",
            "No valid (input, output) pairs found in source file",
        )

    from dataforge_workbench.artifacts.local import LocalArtifactStore
    from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter
    from dataforge_workbench.cli.single_node import init_workspace
    from dataforge_workbench.datasets import DatasetSplitConfig
    from dataforge_workbench.datasets.m11 import (
        InstructionDatasetStage,
        M11CandidateInput,
        M11DatasetExportStage,
        M11DatasetSplitStage,
        M11DeterministicQAStage,
        M11ExportInput,
        M11SplitInput,
    )
    from dataforge_workbench.domain.artifact import Artifact
    from dataforge_workbench.domain.record import Record
    from dataforge_workbench.media.models import RecordArtifact
    from dataforge_workbench.state import SQLiteStateRepository

    state_db = ws / "state" / "dataforge.sqlite"
    artifacts_dir = ws / "artifacts"
    if not state_db.is_file() or not artifacts_dir.is_dir():
        init_workspace(ws, state_db=state_db, artifact_root=artifacts_dir)

    store = LocalArtifactStore(artifacts_dir, create=False)
    suffix_hex = uuid.uuid4().hex[:12]
    asset_id = f"studio-sft-asset-{suffix_hex}"
    source_artifact_id = f"studio-sft-source-{suffix_hex}"

    temp = store.put_temp()
    try:
        writer = RecordNDJSONWriter(temp)
        for idx, (inp, out) in enumerate(pairs):
            writer.write(
                Record(
                    f"sft-{idx:06d}",
                    asset_id,
                    json.dumps({"instruction": inp, "output": out}, ensure_ascii=False),
                    (),
                    {"source_group_id": stable_digest("sft-group", {"input": unicodedata.normalize("NFC", inp).strip()})},
                    {},
                    {},
                )
            )
    finally:
        temp.close()

    ref = store.publish_atomic(temp, artifact_id=source_artifact_id)
    source_artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/x-ndjson",
        schema_id="dataforge.record.ndjson",
        schema_version="1",
        source_asset_id=asset_id,
        metadata={"record_count": len(pairs), "source_format": suffix.lstrip("."),
                  "source_group_policy": "studio-sft-example-v1"},
    )
    source = RecordArtifact(asset_id, source_artifact, ref, len(pairs))

    candidates, evidence = list(InstructionDatasetStage(store).process([source], None))
    qa, training = list(
        M11DeterministicQAStage(store).process([M11CandidateInput(candidates, evidence)], None)
    )
    if int(training.artifact.metadata.get("record_count") or 0) == 0:
        raise StudioError("DF812", "No accepted training pairs remained after QA filtering")
    split_cfg = DatasetSplitConfig(
        seed="studio-sft-v1",
        train_basis_points=9000 if len(pairs) >= 20 else 10000,
        validation_basis_points=500 if len(pairs) >= 20 else 0,
        test_basis_points=500 if len(pairs) >= 20 else 0,
    )
    split = next(
        M11DatasetSplitStage(store, split_cfg).process(
            [M11SplitInput(training, qa, candidates, evidence)],
            None,
        )
    )
    exported = list(
        M11DatasetExportStage(store).process(
            [M11ExportInput(training, split, qa, candidates, evidence, source.artifact)],
            None,
        )
    )
    with SQLiteStateRepository(state_db) as state:
        for artifact in (
            source.artifact,
            candidates.artifact,
            evidence.artifact,
            qa.artifact,
            training.artifact,
            split.artifact,
            *(item.artifact for item in exported),
        ):
            state.register_artifact(artifact)

    manifest_artifact_id = exported[-1].artifact.artifact_id
    clean_name = _sanitize_dataset_display_name(display_name or target.stem)
    review_service = DatasetReviewService(state_db, artifacts_dir)
    try:
        detail = review_service.dataset_rename(
            manifest_artifact_id=manifest_artifact_id,
            display_name=clean_name,
        )
    except DesktopDataError:
        detail = review_service.dataset_get(manifest_artifact_id=manifest_artifact_id)

    qa_warnings = _compute_sft_qa_warnings(pairs, skipped_count=skipped_count)

    return {
        "manifest_artifact_id": manifest_artifact_id,
        "dataset_id": detail.get("dataset_id"),
        "display_name": detail.get("display_name") or clean_name,
        "record_count": len(pairs),
        "accepted_count": int((detail.get("counts") or {}).get("accepted") or training.artifact.metadata.get("record_count") or len(pairs)),
        "skipped_count": skipped_count,
        "split_counts": detail.get("split_counts") or {},
        "source_format": suffix.lstrip("."),
        "qa_warnings": qa_warnings,
    }
