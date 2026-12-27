"""Bidirectional workspace <-> state_sync_notebook config/log/result sync (DF-068, DF-104).

Scoped strictly to portable experiment configs, logs, and results. This is a
state synchronization snapshot (``notebook_kind="state_sync_notebook"``), NOT a
Colab training notebook, and never executes imported notebook cells.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dataforge_workbench.security.secrets import redact_secret_text

NOTEBOOK_SYNC_SCHEMA_VERSION = 1
NOTEBOOK_KIND = "state_sync_notebook"

_ALWAYS_SECRET_KEY_RE = re.compile(
    r"(?:secret|password|passwd|passphrase|authorization|private_key|api_key|apikey|"
    r"access_key|signing_key|encryption_key|master_key|kaggle_key|ssh_key|bearer|"
    r"credential|cookie|jwt)"
)
_TOKEN_WORD_RE = re.compile(r"(?:^|_)token(?:_|$)")
_SECRET_TOKENS_PLURAL_RE = re.compile(
    r"(?:^|_)(?:"
    r"auth|oauth|api|access|refresh|id|session|bearer|hf|huggingface|hugging_face|"
    r"github|gh|gitlab|kaggle|colab|proxy|bot|service|slack|discord|wandb|npm|pypi|"
    r"deploy|registry|pat|jwt|csrf|xsrf|secret|private|client|user|admin|root|master|"
    r"webhook|signing|encryption"
    r")_tokens(?:_|$)"
)
_SAFE_MODEL_TOKEN_KEY_RE = re.compile(
    r"^(?:"
    r"(?:pad|bos|eos|unk|cls|sep|mask|eot|sot|fim_prefix|fim_middle|fim_suffix|"
    r"newline|special|additional_special)_token(?:_id|_ids|_str|_index|_text)?|"
    r"token_(?:type_ids|ids|count|limit|budget|length|size|dropout|emb|embedding|"
    r"embeddings|weight|weights|ratio|loss|granularity|mask|pooling|"
    r"merge|merging|pruning|reduction|frequency|freq|entropy|prob|probs|accuracy|shift)|"
    r"(?:max|min|max_new|min_new)_token|"
    r"(?:max|min|num|n|total|prompt|completion|input|output|context|cached|target|"
    r"source|batch|eval|train|generated|prefix|suffix|assistant|masked|seq|sequence|"
    r"chunk|window|overlap|stride|avg|mean|median|p50|p95|p99|new|max_new|min_new)"
    r"_token_(?:count|length|limit|budget|ids|ratio)"
    r")$"
)
_EXTRA_AUTH_VALUE_RE = re.compile(
    r"""(?i)(\bauthorization["']?\s*[:=]\s*(["'])?(?:token|apikey|key)\s+)"""
    r"""(?!\[REDACTED(?:_[A-Z_]+)?\])(?(2)[^\s"']+|\S+)"""
)
_EXTRA_CREDENTIAL_FIELD_RE = re.compile(
    r"""(?i)(?<![\w-])((?:auth_token|api_token|secret_key|webhook_secret|secret|token)["']?\s*[:=]\s*)"""
    r"""(?:(")(?:[^"\\]|\\[\s\S])*(?:"|\Z)|(')(?:[^'\\]|\\[\s\S])*(?:'|\Z)|"""
    r"""(?!\[REDACTED(?:_[A-Z_]+)?\])[^\s"',;}\]]+)"""
)
_EXTRA_SECRET_TEXT_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bghr_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{12,}\b"),
)


def _normalize_key(key: str) -> str:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", spaced)
    return re.sub(r"[^a-z0-9]+", "_", spaced.lower()).strip("_")


def _is_secret_key(key: Any) -> bool:
    norm = _normalize_key(str(key))
    if not norm:
        return False
    if _ALWAYS_SECRET_KEY_RE.search(norm):
        return True
    if _SECRET_TOKENS_PLURAL_RE.search(norm):
        return True
    return bool(_TOKEN_WORD_RE.search(norm) and not _SAFE_MODEL_TOKEN_KEY_RE.fullmatch(norm))


def _redact_text(text: str) -> str:
    cleaned = redact_secret_text(text)
    cleaned = _EXTRA_AUTH_VALUE_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _EXTRA_CREDENTIAL_FIELD_RE.sub(r"\1\2\3[REDACTED]\2\3", cleaned)
    for pattern in _EXTRA_SECRET_TEXT_PATTERNS:
        cleaned = pattern.sub("[REDACTED_TOKEN]", cleaned)
    return cleaned


def _canonical_state_bytes(state: dict[str, Any]) -> bytes:
    return json.dumps(
        state,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scrub_secrets(obj: Any) -> Any:
    """Recursively strip secret-bearing keys and redact secret-like strings.

    Preserves legitimate model configuration fields such as ``max_tokens``,
    ``max_new_tokens``, ``tokenizer``, ``token_type_ids``, and special token
    settings while still redacting secret-like values inside them.
    """
    if isinstance(obj, str):
        return _redact_text(obj)
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for key, value in obj.items():
            if _is_secret_key(key):
                continue
            clean_key = _redact_text(key) if isinstance(key, str) else key
            out[clean_key] = scrub_secrets(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [scrub_secrets(item) for item in obj]
    return obj


def export_workspace_to_notebook(
    workspace_state: dict[str, Any],
    notebook_path: Path | str,
) -> Path:
    """Export sanitized config, logs, and results into a valid ``state_sync_notebook`` .ipynb."""
    cleaned = scrub_secrets(
        {
            "config": workspace_state.get("config", {}),
            "logs": workspace_state.get("logs", []),
            "results": workspace_state.get("results", {}),
        }
    )
    exported_at = datetime.now(UTC).isoformat()
    state_sha256 = _sha256_bytes(_canonical_state_bytes(cleaned))
    payload_json = json.dumps(cleaned, sort_keys=True, ensure_ascii=True)
    payload_literal = repr(payload_json)
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "dataforge_sync": {
                "schema_version": NOTEBOOK_SYNC_SCHEMA_VERSION,
                "notebook_kind": NOTEBOOK_KIND,
                "is_colab_training_notebook": False,
                "replaces_colab_runtime": False,
                "executes_imported_code": False,
                "secrets_stripped": True,
                "exported_at": exported_at,
                "state_sha256": state_sha256,
                "cell_encoding": "json_loads_string_literal",
            },
            "dataforge_state": cleaned,
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "df-sync-header",
                "metadata": {},
                "source": [
                    "# DataForge State Sync Snapshot (Not a Colab Training Notebook)\n",
                    "Stores sanitized config, logs, and results only (`notebook_kind: state_sync_notebook`).\n",
                    "Does not train models or replace the Colab runtime workflow. Credentials are stripped.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "df-sync-payload",
                "execution_count": None,
                "metadata": {"tags": ["dataforge-config", NOTEBOOK_KIND]},
                "outputs": [],
                "source": [
                    "import json\n",
                    f"DATAFORGE_SNAPSHOT = json.loads({payload_literal})\n",
                ],
            },
        ],
    }
    out_path = Path(notebook_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(notebook, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def import_notebook_to_workspace(notebook_path: Path | str) -> dict[str, Any]:
    """Import config, logs, and results statically from a ``state_sync_notebook`` .ipynb.

    Parses JSON metadata only and never executes imported notebook cells.
    """
    nb_path = Path(notebook_path)
    raw_bytes = nb_path.read_bytes()
    file_sha256 = _sha256_bytes(raw_bytes)
    raw = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Notebook does not contain metadata.dataforge_state")
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        raise TypeError("Notebook does not contain metadata.dataforge_state")
    state = metadata.get("dataforge_state")
    if not isinstance(state, dict):
        raise TypeError(
            "Notebook does not contain metadata.dataforge_state "
            "(expected a state_sync_notebook; Colab training notebooks are not executed or imported here)."
        )

    raw_state_sha256 = _sha256_bytes(_canonical_state_bytes(state))
    cleaned = scrub_secrets(state)
    cleaned_state_sha256 = _sha256_bytes(_canonical_state_bytes(cleaned))

    raw_sync = metadata.get("dataforge_sync")
    scrubbed_sync = scrub_secrets(raw_sync) if isinstance(raw_sync, dict) else {}
    declared_sha256 = scrubbed_sync.get("state_sha256")
    export_digest_match: bool | None = (
        declared_sha256 == raw_state_sha256
        if isinstance(declared_sha256, str) and declared_sha256
        else None
    )
    declared_kind = scrubbed_sync.get("notebook_kind")
    if not isinstance(declared_kind, str) or not declared_kind:
        declared_kind = "unspecified"

    return {
        "schema_version": NOTEBOOK_SYNC_SCHEMA_VERSION,
        "notebook_kind": NOTEBOOK_KIND,
        "is_colab_training_notebook": False,
        "replaces_colab_runtime": False,
        "executes_imported_code": False,
        "config": cleaned.get("config", {}),
        "logs": cleaned.get("logs", []),
        "results": cleaned.get("results", {}),
        "secrets_stripped": True,
        "provenance": {
            "source_path": _redact_text(str(nb_path.resolve())),
            "source_sha256": file_sha256,
            "state_sha256": cleaned_state_sha256,
            "recorded_state_sha256": (
                declared_sha256 if isinstance(declared_sha256, str) and declared_sha256 else None
            ),
            "export_digest_match": export_digest_match,
            "source_notebook_kind": declared_kind,
            "source_schema_version": scrubbed_sync.get("schema_version"),
            "exported_at": scrubbed_sync.get("exported_at"),
            "imported_at": datetime.now(UTC).isoformat(),
            "read_mode": "static_json_metadata_only",
            "executes_imported_code": False,
            "is_colab_training_notebook": False,
            "replaces_colab_runtime": False,
        },
    }
