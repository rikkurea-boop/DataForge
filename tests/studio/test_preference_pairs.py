"""Preference JSONL validation and publication tests."""

import hashlib
import json
from pathlib import Path

import pytest

from dataforge_workbench.datasets import m11
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.pairs import (
    StudioPairStore,
    export_preference_from_dataset_rows,
    export_preference_jsonl,
    import_sft_pairs_file,
    read_dataset_export_rows,
)
from dataforge_workbench.studio.service import StudioService


def test_export_empty_preference_store(tmp_path: Path) -> None:
    report = export_preference_jsonl(tmp_path)
    expected_digest = hashlib.sha256(b"").hexdigest()
    path = tmp_path.resolve() / "studio" / "exports" / f"preference_all_{expected_digest}.jsonl"
    assert Path(report["path"]) == path
    assert path.read_bytes() == b""
    assert report["sha256"] == expected_digest
    assert report["trait"] is None
    assert report["pair_count"] == report["valid_count"] == report["dropped_count"] == 0
    assert report["qa"] == {
        "empty_fields_count": 0,
        "identical_response_count": 0,
        "duplicate_prompt_count": 0,
        "length_ratio_warnings": 0,
        "valid_count": 0,
        "dropped_count": 0,
        "warnings": [],
    }


def test_preference_export_filters_traits_and_checks_all_candidates(tmp_path: Path) -> None:
    store = StudioPairStore(tmp_path)
    first, _ = store.add_pair(
        trait="tiếng Việt",
        prompt="Dịch\u2028こんにちは",
        positive_response="Chào bạn",
        negative_response="Tạm biệt",
    )
    first_row = first.to_dict()
    legacy_rows = [
        {**first_row, "pair_id": "exact-duplicate"},
        {**first_row, "pair_id": "repeated-prompt", "prompt": "DỊCH\tこんにちは", "positive_response": "Xin chào"},
        {**first_row, "pair_id": "empty", "prompt": "Blank response", "positive_response": " \t"},
        {**first_row, "pair_id": "same", "prompt": "Equivalent responses", "negative_response": " Chào bạn "},
        {**first_row, "pair_id": "skew", "prompt": "Long response", "positive_response": "123456789", "negative_response": "x"},
        {**first_row, "pair_id": "boundary", "prompt": "8x response", "positive_response": "12345678", "negative_response": "x"},
        {**first_row, "pair_id": "other-trait", "trait": "different"},
    ]
    with store.path.open("a", encoding="utf-8") as source:
        source.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in legacy_rows)

    report = export_preference_jsonl(tmp_path, trait=" tiếng Việt ", output_name="Training set")
    assert (report["pair_count"], report["valid_count"], report["dropped_count"]) == (7, 4, 3)
    assert report["trait"] == "tiếng Việt"
    qa = report["qa"]
    assert qa["empty_fields_count"] == qa["identical_response_count"] == qa["length_ratio_warnings"] == 1
    assert qa["duplicate_prompt_count"] == 2
    assert (qa["valid_count"], qa["dropped_count"]) == (4, 3)
    assert {warning["code"]: warning["count"] for warning in qa["warnings"]} == {
        "EMPTY_FIELDS": 1,
        "IDENTICAL_RESPONSES": 1,
        "DUPLICATE_PROMPT": 2,
        "LENGTH_RATIO_OUTLIER": 1,
    }

    path = Path(report["path"])
    content = path.read_bytes()
    rows = [json.loads(line) for line in content.splitlines()]
    assert rows[0] == {
        "prompt": first.prompt,
        "chosen": first.positive_response,
        "rejected": first.negative_response,
        "trait": first.trait,
        "pair_id": first.pair_id,
    }
    assert first.prompt.encode("utf-8") in content
    assert [row["pair_id"] for row in rows] == [first.pair_id, "repeated-prompt", "skew", "boundary"]
    assert report["sha256"] == hashlib.sha256(content).hexdigest()
    assert path.name == f"preference_Training-set_{report['sha256']}.jsonl"
    assert export_preference_jsonl(tmp_path, trait="tiếng Việt", output_name="Training set") == report
    assert path.read_bytes() == content


def test_export_preference_from_dataset_rows(tmp_path: Path) -> None:
    rows = [
        {"input": "おはよう", "chosen": "Chào buổi sáng", "rejected": "Chúc ngủ ngon"},
        {"input": "こんにちは", "output": "Xin chào"},
    ]
    report = export_preference_from_dataset_rows(tmp_path, iter(rows), trait="translation")
    assert report["pair_count"] == 2
    assert report["valid_count"] == report["qa"]["empty_fields_count"] == 1
    [row] = [json.loads(line) for line in Path(report["path"]).read_bytes().splitlines()]
    assert row["prompt"] == rows[0]["input"]
    assert row["chosen"] == rows[0]["chosen"]
    assert row["rejected"] == rows[0]["rejected"]
    assert row["trait"] == "translation"
    assert row["pair_id"].startswith("pair-")
    assert export_preference_from_dataset_rows(tmp_path, iter(rows), trait="translation") == report


def test_preference_columns_survive_verified_manifest_projection(tmp_path, monkeypatch):
    original_export_row = m11._m11_export_row
    preferences = {
        "prompt": "Choose the translation",
        "chosen": "Xin chào",
        "rejected": "Tạm biệt",
        "positive_response": "Alternative chosen column",
        "negative_response": None,
        "trait": "translation",
        "pair_id": "translation-1",
    }
    # Both publishing and verification use the producer's row schema.
    monkeypatch.setattr(m11, "_m11_export_row", lambda row: {**original_export_row(row), **preferences})
    source = tmp_path / "sft.jsonl"
    source.write_text('{"input":"Hello","output":"Xin chào"}\n', encoding="utf-8")
    workspace = tmp_path / "workspace"
    manifest = import_sft_pairs_file(workspace, source)["manifest_artifact_id"]

    _, [row] = read_dataset_export_rows(workspace, manifest)
    assert {key: row[key] for key in preferences} == preferences
    assert (row["split"], row["input"], row["output"]) == ("train", "Instruction:\nHello\n\nResponse:", "Xin chào")
    assert all(row[key] for key in ("record_id", "source_record_id", "source_group_id"))

    report = StudioService(workspace).finetune_launch(
        base_model="test-model", execution_mode="notebook_fallback", training_objective="dpo",
        manifest_artifact_id=manifest, preference_source="dataset", pair_trait_filter=" translation ",
    )["preference_bundle"]
    assert report["valid_count"] == 1
    assert json.loads(Path(report["path"]).read_bytes()) == {
        key: preferences[key] for key in ("prompt", "chosen", "rejected", "trait", "pair_id")
    }


@pytest.mark.parametrize("invalid_line", [b'{"trait":"t","trait":"x"}', b'{"score":NaN}', b" " * (1024 * 1024 + 1)])
def test_pair_export_rejects_invalid_jsonl_and_preserves_existing_export(tmp_path, invalid_line):
    store = StudioPairStore(tmp_path)
    store.add_pair(trait="t", prompt="Question", positive_response="Yes", negative_response="No")
    report = export_preference_jsonl(tmp_path)
    path = Path(report["path"])
    original = path.read_bytes()
    with store.path.open("ab") as source:
        source.write(invalid_line + b"\n")
    with pytest.raises(StudioError, match="safely export"):
        export_preference_jsonl(tmp_path)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("field", ["trait", "output_name"])
@pytest.mark.parametrize("value", ["../escape", r"..\escape", "/absolute", "nested/name", " ", "bad\x00name", 123])
def test_preference_export_rejects_invalid_names(tmp_path: Path, field: str, value: str | int) -> None:
    with pytest.raises(StudioError) as error:
        export_preference_jsonl(tmp_path, **{field: value})
    assert error.value.code == "DF618"
    assert not (tmp_path / "studio").exists()


@pytest.mark.parametrize("target", ["workspace", "studio", "exports", "store", "dangling-store", "output"])
def test_preference_export_rejects_symlinks(tmp_path: Path, target: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    external_file = external / "pairs.jsonl"
    external_file.write_bytes(b"")
    studio = workspace / "studio"
    exports = studio / "exports"
    try:
        if target == "workspace":
            workspace.rmdir()
            workspace.symlink_to(external, target_is_directory=True)
        elif target == "studio":
            studio.symlink_to(external, target_is_directory=True)
        elif target == "exports":
            studio.mkdir()
            exports.symlink_to(external, target_is_directory=True)
        elif target in {"store", "dangling-store"}:
            studio.mkdir()
            source = external_file if target == "store" else external / "missing.jsonl"
            StudioPairStore(workspace).path.symlink_to(source)
        else:
            exports.mkdir(parents=True)
            digest = hashlib.sha256(b"").hexdigest()
            (exports / f"preference_all_{digest}.jsonl").symlink_to(external_file)
    except OSError:
        pytest.skip("Creating symlinks requires privileges on some Windows hosts")

    with pytest.raises(StudioError, match="safely export") as error:
        export_preference_jsonl(workspace)
    assert error.value.code == "DF618"
    assert list(external.iterdir()) == [external_file]
    assert external_file.read_bytes() == b""


def test_windows_none_pin_handle_omits_dir_fd_kwargs(monkeypatch, tmp_path: Path) -> None:
    import contextlib
    import os as std_os

    from dataforge_workbench.studio import finetune_mlx, pairs, service_eval

    class _NoDirFdOs:
        def __getattr__(self, name: str):
            attr = getattr(std_os, name)
            if name not in {"mkdir", "open", "stat", "replace", "unlink"}:
                return attr

            def guarded(*args, _real=attr, **kwargs):
                for kw in ("dir_fd", "src_dir_fd", "dst_dir_fd"):
                    if kw in kwargs:
                        raise NotImplementedError(f"{kw} is unavailable on Windows")
                return _real(*args, **kwargs)

            return guarded

    @contextlib.contextmanager
    def windows_pin(_path: Path):
        yield None

    guarded_os = _NoDirFdOs()
    for mod in (pairs, service_eval, finetune_mlx):
        monkeypatch.setattr(mod, "pin_artifact_directory", windows_pin)
        monkeypatch.setattr(mod, "os", guarded_os)

    report = export_preference_from_dataset_rows(
        tmp_path,
        [{"prompt": "Hello", "chosen": "World", "rejected": "Bye", "trait": "greeting"}],
    )
    assert report["valid_count"] == 1
    assert Path(report["path"]).is_file()

    service = StudioService(tmp_path)
    eval_result = service.eval_run_rubric(
        rubric={"name": "Win", "rules": [{"rule_id": "c", "kind": "contains", "target": "World"}]},
        samples=[{"output": "World"}],
    )
    assert eval_result["overall_score"] == 100
    assert Path(eval_result["artifact_path"]).is_file()
    assert len(service.eval_results_list()["results"]) == 1

    mlx_report = finetune_mlx.prepare_mlx_preference_dataset(
        [{"prompt": "Hi", "chosen": "Yes", "rejected": "No"}],
        tmp_path / "mlx" / "nested",
    )
    assert mlx_report["valid_count"] == 1
    assert Path(mlx_report["path"]).is_file()


def test_import_sft_jsonl_handles_utf8_bom_crlf_whitespace_and_skips_incomplete_rows(tmp_path: Path) -> None:
    source = tmp_path / "bom_crlf.jsonl"
    payload = (
        "\ufeff"
        '{"input": "Hello", "output": "Xin chào"}\r\n'
        "   \r\n"
        '{"input": "Missing output"}\r\n'
        '["not", "a", "mapping"]\r\n'
        '{"input": "Hello", "output": "Xin chào"}\r\n'
        '{"prompt": "Goodbye", "response": "Tạm biệt"}\r\n'
        "\r\n"
    )
    source.write_bytes(payload.encode("utf-8"))

    workspace = tmp_path / "ws_jsonl"
    report = import_sft_pairs_file(workspace, source)
    assert report["source_format"] == "jsonl"
    assert report["record_count"] == 2
    assert report["skipped_count"] == 3


def test_import_sft_csv_handles_utf8_bom_crlf_quoted_fields_and_missing_columns(tmp_path: Path) -> None:
    source = tmp_path / "bom_crlf.csv"
    payload = (
        "\ufeff"
        "input,output\r\n"
        '"Hello, ""world""",Xin chào\r\n'
        "   ,   \r\n"
        "Only input,\r\n"
        "Line1,Line2\r\n"
        "\r\n"
    )
    source.write_bytes(payload.encode("utf-8"))

    workspace = tmp_path / "ws_csv"
    report = import_sft_pairs_file(workspace, source)
    assert report["source_format"] == "csv"
    assert report["record_count"] == 2
    assert report["skipped_count"] == 2


def test_import_sft_tsv_handles_utf8_bom_crlf_and_empty_rows(tmp_path: Path) -> None:
    source = tmp_path / "bom_crlf.tsv"
    payload = (
        "\ufeff"
        "question\tanswer\r\n"
        "What is 2+2?\t4\r\n"
        "\t\r\n"
        "Missing answer\t\r\n"
        "Capital of Japan?\tTokyo\r\n"
    )
    source.write_bytes(payload.encode("utf-8"))

    workspace = tmp_path / "ws_tsv"
    report = import_sft_pairs_file(workspace, source)
    assert report["source_format"] == "tsv"
    assert report["record_count"] == 2
    assert report["skipped_count"] == 2


@pytest.mark.parametrize(
    ("filename", "raw_bytes"),
    [
        ("broken.jsonl", b'{"input": "ok", "output": "yes"}\n{not valid json\n'),
        ("invalid_utf8.jsonl", b'\xff\xfe{"input":"a","output":"b"}\n'),
        ("broken_quote.csv", b'input,output\r\n"unclosed quote,yes\r\n'),
        ("malformed_quote.csv", b'input,output\r\n"bad"quote,yes\r\n'),
    ],
)
def test_import_sft_rejects_malformed_jsonl_and_csv_files(
    tmp_path: Path, filename: str, raw_bytes: bytes
) -> None:
    source = tmp_path / filename
    source.write_bytes(raw_bytes)
    with pytest.raises(StudioError) as exc_info:
        import_sft_pairs_file(tmp_path / "ws_bad", source)
    assert exc_info.value.code == "DF617"


def test_import_sft_csv_skips_null_byte_rows_and_errors_when_no_valid_pairs(tmp_path: Path) -> None:
    source = tmp_path / "null_only.csv"
    source.write_bytes(b"input,output\r\nhello,wor\x00ld\r\n")
    with pytest.raises(StudioError) as exc_info:
        import_sft_pairs_file(tmp_path / "ws_null", source)
    assert exc_info.value.code in {"DF617", "DF812"}
