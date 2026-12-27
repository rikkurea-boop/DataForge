"""Regression tests for DF-104 notebook sync correctness, secret scrubbing, and provenance."""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pytest
from dataforge_workbench.labs.notebook_sync import (
    NOTEBOOK_KIND,
    NOTEBOOK_SYNC_SCHEMA_VERSION,
    export_workspace_to_notebook,
    import_notebook_to_workspace,
    scrub_secrets,
)
from dataforge_workbench.sdk import DataForgeSDK


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exported_code_cell_parses_json_literals_unicode_and_quotes(tmp_path: Path) -> None:
    nb_path = tmp_path / "literals.ipynb"
    state = {
        "config": {
            "enabled": True,
            "dry_run": False,
            "resume_from": None,
            "max_tokens": 2048,
            "max_new_tokens": 512,
            "tokenizer": "Qwen/Qwen3-4B-Instruct",
            "note": "Xin chào 日本語 'single' \"double\" \\backslash\nline2 \"\"\"triple\"\"\" '''s'''",
            "flags": [True, False, None, {"nested_null": None, "nested_bool": True}],
        },
        "logs": ["ok", "quotes: \"a\" and 'b'"],
        "results": {
            "passed": True,
            "failed": False,
            "error": None,
            "metrics": {"exact": 0.9, "empty": None},
        },
    }

    export_workspace_to_notebook(state, nb_path)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cell = nb["cells"][1]
    assert code_cell["cell_type"] == "code"
    code_src = "".join(code_cell["source"])

    # Static AST checks: valid Python, uses json.loads(...), no bare true/false/null identifiers.
    tree = ast.parse(code_src)
    bare_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert bare_names.isdisjoint({"true", "false", "null"})
    assert "json.loads(" in code_src

    # Execute ONLY the test-generated code cell in an isolated namespace.
    namespace: dict[str, object] = {}
    exec(compile(tree, "<df104-generated-cell>", "exec"), namespace, namespace)  # noqa: S102
    snapshot = namespace["DATAFORGE_SNAPSHOT"]
    assert snapshot == state
    assert snapshot["config"]["enabled"] is True
    assert snapshot["config"]["dry_run"] is False
    assert snapshot["config"]["resume_from"] is None
    assert snapshot["config"]["flags"] == [
        True,
        False,
        None,
        {"nested_null": None, "nested_bool": True},
    ]


def test_import_never_executes_notebook_cells(tmp_path: Path) -> None:
    nb_path = tmp_path / "hostile.ipynb"
    sentinel = tmp_path / "should_not_exist.txt"
    state = {
        "config": {"enabled": True, "max_tokens": 1024, "tokenizer": "demo-tok"},
        "logs": [],
        "results": {"error": None},
    }
    export_workspace_to_notebook(state, nb_path)

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["cells"].append(
        {
            "cell_type": "code",
            "id": "malicious-cell",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from pathlib import Path\n",
                f"Path({str(sentinel)!r}).write_text('pwned', encoding='utf-8')\n",
                "raise RuntimeError('imported cell must never execute')\n",
            ],
        }
    )
    nb_path.write_text(json.dumps(nb), encoding="utf-8")

    imported = import_notebook_to_workspace(nb_path)
    assert not sentinel.exists()
    assert imported["executes_imported_code"] is False
    assert imported["provenance"]["executes_imported_code"] is False
    assert imported["provenance"]["read_mode"] == "static_json_metadata_only"
    assert imported["config"] == state["config"]


def test_roundtrip_preserves_model_token_fields_and_scrubs_nested_secrets(tmp_path: Path) -> None:
    # Build synthetic secret strings dynamically so static checks don't confuse fixtures with real keys.
    sk_secret = "sk-" + "proj-" + "Synthetic1234567890"
    ghp_secret = "ghp_" + "SyntheticToken123456"
    hf_secret = "hf_" + "SyntheticToken123456"
    pat_secret = "github_pat_" + "Synthetic1234567890"
    bearer_secret = "Bearer " + "SyntheticBearerValue9876"

    ws_state = {
        "config": {
            "enabled": True,
            "dry_run": False,
            "resume_from": None,
            "max_tokens": 4096,
            "max_new_tokens": 512,
            "min_new_tokens": 8,
            "tokenizer": "Qwen/Qwen3-4B",
            "tokenizer_config": {
                "add_special_tokens": True,
                "use_fast_tokenizer": True,
                "pad_token": "<|endoftext|>",
                "eos_token_id": 151645,
                "bos_token_id": 151643,
                "token_type_ids": [0, 1, 1],
                "api_key": sk_secret,
                "access_token": "acc-synthetic-value",
                "hf_token": hf_secret,
                "password": "pw-synthetic-value",
                "secret": "sec-synthetic-value",
                "authorization": bearer_secret,
                "x-api-key": "x-api-synthetic",
                "clientSecret": "camel-secret-synthetic",
                "auth_tokens": ["drop-me-1"],
                "token": "bare-token-synthetic",
                "user_token": "user-token-synthetic",
                "custom_token": "custom-token-synthetic",
                "pad_token_secret": "pad-secret-synthetic",
            },
            "prompt_tokens": 120,
            "completion_tokens": 48,
            "tokens_per_second": 31.4,
            "assistant_token_count": 48,
            "special_tokens": ["<s>", "</s>"],
            "tokenizer_note": f"leaky value {sk_secret} and {hf_secret}",
            "pad_token": f"Authorization: {bearer_secret}",
            "items": [
                {
                    "max_tokens": 256,
                    "tokenizer": "tok-a",
                    "nested_list": [
                        {"api_token": "drop-nested", "github": ghp_secret, "keep": True},
                        f"token=inline-synthetic-secret {pat_secret}",
                    ],
                }
            ],
        },
        "logs": [
            "step=1 max_tokens=4096 tokenizer=Qwen/Qwen3-4B",
            f"Authorization: {bearer_secret}",
            f"saw {sk_secret} {ghp_secret} {hf_secret} {pat_secret}",
            "secret=inline-secret-value",
            "Authorization: ApiKey inline-apikey-value",
        ],
        "results": {
            "ok": True,
            "error": None,
            "nested": ({"refresh_token": "drop-tuple-secret", "max_tokens": 64},),
        },
    }

    nb_path = tmp_path / "roundtrip.ipynb"
    export_workspace_to_notebook(ws_state, nb_path)
    raw_nb_text = nb_path.read_text(encoding="utf-8")

    # Neither metadata nor code cell payload may leak any secret key or secret value.
    for leaked in (
        sk_secret,
        ghp_secret,
        hf_secret,
        pat_secret,
        "SyntheticBearerValue9876",
        "acc-synthetic-value",
        "pw-synthetic-value",
        "sec-synthetic-value",
        "x-api-synthetic",
        "camel-secret-synthetic",
        "drop-me-1",
        "bare-token-synthetic",
        "user-token-synthetic",
        "custom-token-synthetic",
        "pad-secret-synthetic",
        "drop-nested",
        "inline-synthetic-secret",
        "inline-secret-value",
        "inline-apikey-value",
        "drop-tuple-secret",
    ):
        assert leaked not in raw_nb_text

    # Re-inject nested secrets directly into metadata before import to verify import-side scrubbing.
    nb_json = json.loads(raw_nb_text)
    nb_json["metadata"]["dataforge_state"]["config"]["items"][0]["nested_list"][0][
        "hf_token"
    ] = hf_secret
    nb_json["metadata"]["dataforge_state"]["logs"].append(f"late leak {sk_secret}")
    nb_json["metadata"]["dataforge_sync"]["api_key"] = "meta-secret-should-drop"
    nb_path.write_text(json.dumps(nb_json), encoding="utf-8")

    imported = import_notebook_to_workspace(nb_path)
    dumped = json.dumps(imported)
    assert sk_secret not in dumped
    assert hf_secret not in dumped
    assert "meta-secret-should-drop" not in dumped

    cfg = imported["config"]
    assert cfg["enabled"] is True
    assert cfg["dry_run"] is False
    assert cfg["resume_from"] is None
    assert cfg["max_tokens"] == 4096
    assert cfg["max_new_tokens"] == 512
    assert cfg["min_new_tokens"] == 8
    assert cfg["tokenizer"] == "Qwen/Qwen3-4B"
    assert cfg["prompt_tokens"] == 120
    assert cfg["completion_tokens"] == 48
    assert cfg["tokens_per_second"] == 31.4
    assert cfg["assistant_token_count"] == 48
    assert cfg["special_tokens"] == ["<s>", "</s>"]
    assert cfg["tokenizer_config"] == {
        "add_special_tokens": True,
        "use_fast_tokenizer": True,
        "pad_token": "<|endoftext|>",
        "eos_token_id": 151645,
        "bos_token_id": 151643,
        "token_type_ids": [0, 1, 1],
    }
    assert cfg["items"][0]["max_tokens"] == 256
    assert cfg["items"][0]["tokenizer"] == "tok-a"
    assert cfg["items"][0]["nested_list"][0]["keep"] is True
    assert "api_token" not in cfg["items"][0]["nested_list"][0]
    assert "hf_token" not in cfg["items"][0]["nested_list"][0]
    assert imported["results"]["nested"] == [{"max_tokens": 64}]
    assert imported["logs"][0] == "step=1 max_tokens=4096 tokenizer=Qwen/Qwen3-4B"
    assert imported["provenance"]["export_digest_match"] is False


def test_provenance_and_sdk_distinguish_from_colab_training_notebook(tmp_path: Path) -> None:
    sdk = DataForgeSDK(workspace=tmp_path)
    nb_path = tmp_path / "sync.ipynb"
    ws_state = {
        "config": {"max_tokens": 1024, "tokenizer": "demo-tokenizer", "enabled": True},
        "logs": ["ready"],
        "results": {"score": None},
    }

    out = sdk.export_notebook(ws_state, nb_path)
    assert out == nb_path
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    sync_meta = nb["metadata"]["dataforge_sync"]
    assert sync_meta["schema_version"] == NOTEBOOK_SYNC_SCHEMA_VERSION
    assert sync_meta["notebook_kind"] == NOTEBOOK_KIND
    assert sync_meta["is_colab_training_notebook"] is False
    assert sync_meta["replaces_colab_runtime"] is False
    assert sync_meta["executes_imported_code"] is False
    assert sync_meta["secrets_stripped"] is True
    assert sync_meta["cell_encoding"] == "json_loads_string_literal"
    assert len(sync_meta["state_sha256"]) == 64
    datetime.fromisoformat(sync_meta["exported_at"])
    header_text = "".join(nb["cells"][0]["source"])
    assert "Not a Colab Training Notebook" in header_text
    assert NOTEBOOK_KIND in header_text

    imported = sdk.import_notebook(nb_path)
    assert imported["schema_version"] == NOTEBOOK_SYNC_SCHEMA_VERSION
    assert imported["notebook_kind"] == NOTEBOOK_KIND
    assert imported["is_colab_training_notebook"] is False
    assert imported["replaces_colab_runtime"] is False
    assert imported["executes_imported_code"] is False

    prov = imported["provenance"]
    assert prov["source_path"] == str(nb_path.resolve())
    assert prov["source_sha256"] == _sha256_file(nb_path)
    assert prov["state_sha256"] == sync_meta["state_sha256"]
    assert prov["recorded_state_sha256"] == sync_meta["state_sha256"]
    assert prov["export_digest_match"] is True
    assert prov["source_notebook_kind"] == NOTEBOOK_KIND
    assert prov["source_schema_version"] == NOTEBOOK_SYNC_SCHEMA_VERSION
    assert prov["exported_at"] == sync_meta["exported_at"]
    datetime.fromisoformat(prov["imported_at"])
    assert prov["read_mode"] == "static_json_metadata_only"
    assert prov["executes_imported_code"] is False
    assert prov["is_colab_training_notebook"] is False
    assert prov["replaces_colab_runtime"] is False

    assert "state_sync_notebook" in (sdk.export_notebook.__doc__ or "")
    assert "not a Colab training notebook" in (sdk.export_notebook.__doc__ or "")
    assert "never executes notebook" in (sdk.import_notebook.__doc__ or "")


def test_import_rejects_non_state_sync_or_malformed_notebook(tmp_path: Path) -> None:
    for name, payload in (
        ("colab.ipynb", {"nbformat": 4, "metadata": {}, "cells": []}),
        ("list.ipynb", []),
        ("null_meta.ipynb", {"metadata": None}),
        ("bad_state.ipynb", {"metadata": {"dataforge_state": ["not-a-dict"]}}),
    ):
        path = tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(TypeError, match="metadata\\.dataforge_state"):
            import_notebook_to_workspace(path)


def test_scrub_secrets_idempotent_and_preserves_safe_keys() -> None:
    sample = {
        "max_tokens": 512,
        "tokenizer": "Qwen/Qwen3-4B",
        "note": "Authorization: ApiKey abc123456; token=xyz987654; " + "sk-" + "1234567890abcdef",
        "secret": "drop-me",
    }
    once = scrub_secrets(sample)
    twice = scrub_secrets(once)
    assert once == twice
    assert once["max_tokens"] == 512
    assert once["tokenizer"] == "Qwen/Qwen3-4B"
    assert "secret" not in once
    assert "abc123456" not in once["note"]
    assert "xyz987654" not in once["note"]
    assert "1234567890abcdef" not in once["note"]
