"""Tests for Data-Forge v2 5-pillar map, contrastive pairs, and SFT export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
from dataforge_workbench.studio import (
    FROZEN_TRACK_B_MODULES,
    STUDIO_PILLARS,
    StudioError,
    StudioPairStore,
    export_unsloth_sft_jsonl,
    import_pairs_from_dataset,
    import_sft_pairs_file,
)


def _create_verified_m11_manifest(workspace: Path, *, rows: list[dict[str, str]]) -> str:
    workspace.mkdir(parents=True, exist_ok=True)
    init_workspace(workspace)
    store = LocalArtifactStore(workspace / "artifacts", create=False)

    temp = store.put_temp()
    writer = RecordNDJSONWriter(temp)
    for idx, row in enumerate(rows):
        writer.write(
            Record(f"rec-{idx:04d}", "studio-asset-1", json.dumps(row), (), {}, {}, {})
        )
    temp.close()
    ref = store.publish_atomic(temp, artifact_id="studio-source-records")
    source_artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/x-ndjson",
        schema_id="dataforge.record.ndjson",
        schema_version="1",
        source_asset_id="studio-asset-1",
        metadata={"record_count": len(rows)},
    )
    source = RecordArtifact("studio-asset-1", source_artifact, ref, len(rows))

    candidates, evidence = list(InstructionDatasetStage(store).process([source], None))
    qa, training = list(
        M11DeterministicQAStage(store).process([M11CandidateInput(candidates, evidence)], None)
    )
    split = next(
        M11DatasetSplitStage(
            store,
            DatasetSplitConfig(
                seed="studio-test-seed",
                train_basis_points=10000,
                validation_basis_points=0,
                test_basis_points=0,
            ),
        ).process([M11SplitInput(training, qa, candidates, evidence)], None)
    )
    exported = list(
        M11DatasetExportStage(store).process(
            [M11ExportInput(training, split, qa, candidates, evidence, source.artifact)],
            None,
        )
    )
    with SQLiteStateRepository(workspace / "state" / "dataforge.sqlite") as state:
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
    return exported[-1].artifact.artifact_id


def test_five_pillar_consolidation_map() -> None:
    assert set(STUDIO_PILLARS) == {"ingest", "workbench", "model_studio", "eval_lab", "app_shell"}
    assert "re" in FROZEN_TRACK_B_MODULES
    assert "plugins" in FROZEN_TRACK_B_MODULES


def test_pair_store_crud_dedupe_and_export(tmp_path: Path) -> None:
    store = StudioPairStore(tmp_path)
    pair, created = store.add_pair(
        trait="concise_technical",
        prompt="Explain LoRA in one paragraph.",
        positive_response="LoRA freezes base weights and trains low-rank adapters A and B.",
        negative_response="Oh what a wonderful question! Let us take a long journey through AI history!",
        tags=("persona", "tone"),
    )
    assert created is True
    assert pair.pair_id.startswith("pair-")

    dup, created_dup = store.add_pair(
        trait="concise_technical",
        prompt="Explain LoRA in one paragraph.",
        positive_response="LoRA freezes base weights and trains low-rank adapters A and B.",
        negative_response="Oh what a wonderful question! Let us take a long journey through AI history!",
    )
    assert created_dup is False
    assert dup.pair_id == pair.pair_id
    assert len(store.list_pairs(trait="concise_technical")) == 1
    assert store.list_pairs(trait="other") == []

    out = store.export_contrastive_jsonl(trait="concise_technical")
    exported_rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(exported_rows) == 1
    assert exported_rows[0]["positive"].startswith("LoRA freezes")

    # Trait strings containing path separators stay inside workspace/studio/exports
    tricky_pair, _ = store.add_pair(
        trait="../style/natural",
        prompt="Explain.",
        positive_response="Clear short answer.",
        negative_response="Rambling answer.",
    )
    tricky_out = store.export_contrastive_jsonl(trait="../style/natural")
    assert tricky_out.parent == (tmp_path / "studio" / "exports")
    assert tricky_out.name == "contrastive_style_natural.jsonl"
    assert store.delete_pair(tricky_pair.pair_id) is True

    assert store.delete_pair(pair.pair_id) is True
    assert store.delete_pair(pair.pair_id) is False
    assert store.list_pairs() == []


def test_pair_store_rejects_identical_positive_and_negative(tmp_path: Path) -> None:
    store = StudioPairStore(tmp_path)
    with pytest.raises(StudioError, match="must differ"):
        store.add_pair(
            trait="honest",
            prompt="Question",
            positive_response="Same text",
            negative_response="Same text",
        )


def test_dataset_manifest_to_sft_and_contrastive_pairs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest_id = _create_verified_m11_manifest(
        ws,
        rows=[
            {"instruction": "Translate: Xin chao", "output": "Hello"},
            {
                "instruction": "Summarize checkpoint rule",
                "output": "Always verify artifact hashes before export.",
            },
        ],
    )

    bundle = export_unsloth_sft_jsonl(ws, manifest_artifact_id=manifest_id)
    assert bundle.record_count == 2
    assert bundle.format_version == "dataforge.unsloth-sft.v1"
    sft_rows = [
        json.loads(line)
        for line in Path(bundle.sft_jsonl_path).read_text(encoding="utf-8").splitlines()
    ]
    assert len(sft_rows) == 2
    assert sft_rows[0]["messages"][0]["role"] == "user"
    assert {row["output"] for row in sft_rows} == {
        "Hello",
        "Always verify artifact hashes before export.",
    }

    imported = import_pairs_from_dataset(ws, manifest_id, trait="translator_precision", limit=10)
    assert imported["imported_count"] == 2
    assert len(StudioPairStore(ws).list_pairs(trait="translator_precision")) == 2


def test_import_sft_pairs_file_jsonl_csv_tsv_and_empty_source_only_error(tmp_path: Path) -> None:
    ws = tmp_path / "ws-sft"
    ws.mkdir()
    init_workspace(ws)

    jsonl_file = tmp_path / "jp_vi_pairs.jsonl"
    jsonl_file.write_text(
        "\n".join(
            [
                json.dumps({"ja": "おはよう", "vi": "Chào buổi sáng"}, ensure_ascii=False),
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "Dịch sang tiếng Việt tự nhiên."},
                            {"role": "user", "content": "おやすみ"},
                            {"role": "assistant", "content": "Chúc ngủ ngon"},
                        ]
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_jsonl = import_sft_pairs_file(ws, jsonl_file)
    assert res_jsonl["accepted_count"] == 2
    assert res_jsonl["source_format"] == "jsonl"
    assert res_jsonl["display_name"] == "jp_vi_pairs"

    bundle = export_unsloth_sft_jsonl(ws, manifest_artifact_id=res_jsonl["manifest_artifact_id"])
    assert bundle.record_count == 2

    csv_file = tmp_path / "pairs.csv"
    csv_file.write_text("prompt,response\n\"Hello\",\"Xin chào\"\n", encoding="utf-8")
    res_csv = import_sft_pairs_file(ws, csv_file)
    assert res_csv["accepted_count"] == 1
    assert res_csv["source_format"] == "csv"

    tsv_file = tmp_path / "pairs.tsv"
    tsv_file.write_text("input\toutput\nThanks\tCảm ơn\n", encoding="utf-8")
    res_tsv = import_sft_pairs_file(ws, tsv_file)
    assert res_tsv["accepted_count"] == 1
    assert res_tsv["source_format"] == "tsv"

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text('{"instruction": "Only source", "output": ""}\n', encoding="utf-8")
    with pytest.raises(StudioError) as err:
        import_sft_pairs_file(ws, empty_file)
    assert err.value.code == "DF812"

    with pytest.raises(StudioError) as sft_err:
        export_unsloth_sft_jsonl(ws, records=[{"input": "No output here", "output": None}])
    assert sft_err.value.code == "DF812"


def test_import_sft_pairs_preflight_qa_warnings(tmp_path: Path) -> None:
    ws = tmp_path / "ws-qa"
    ws.mkdir()
    init_workspace(ws)

    vi_file = tmp_path / "vi_qa.jsonl"
    vi_file.write_text(
        "\n".join(
            [
                json.dumps({"input": "おはようございます。", "output": "Chào buổi sáng tốt lành."}, ensure_ascii=False),
                json.dumps({"input": "ありがとうございます。", "output": "Cảm ơn bạn rất nhiều."}, ensure_ascii=False),
                json.dumps({"input": "おやすみなさい。", "output": "Chúc ngủ ngon nhé."}, ensure_ascii=False),
                json.dumps({"input": "明日帰ったら電話します。", "output": "Toi se goi ho ngay mai."}, ensure_ascii=False),
                json.dumps(
                    {
                        "input": "A very long instructional prompt explaining historical context in great detail " * 3,
                        "output": "Ngắn",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_vi = import_sft_pairs_file(ws, vi_file)
    codes_vi = {w["code"]: w for w in res_vi["qa_warnings"]}
    assert "SUSPECTED_MISSING_VI_DIACRITICS" in codes_vi
    assert codes_vi["SUSPECTED_MISSING_VI_DIACRITICS"]["sample_rows"] == [4]
    assert "LENGTH_RATIO_OUTLIER" in codes_vi
    assert codes_vi["LENGTH_RATIO_OUTLIER"]["sample_rows"] == [5]
    assert "SMALL_DATASET" in codes_vi

    en_file = tmp_path / "en_qa.jsonl"
    en_file.write_text(
        "\n".join(
            [
                json.dumps({"input": "Explain LoRA", "output": "Low-rank adaptation freezes base weights."}),
                json.dumps({"input": "Explain SFT", "output": "Supervised fine-tuning trains on prompt pairs."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_en = import_sft_pairs_file(ws, en_file)
    en_codes = {w["code"] for w in res_en["qa_warnings"]}
    assert "SUSPECTED_MISSING_VI_DIACRITICS" not in en_codes
    assert "SMALL_DATASET" in en_codes


def test_sft_export_streams_entire_train_split_without_heldout_rows(tmp_path, monkeypatch):
    from dataforge_workbench.studio.pairs import read_dataset_export_rows

    source = tmp_path / "large.jsonl"
    source.write_text("".join(json.dumps({"input": f"Question {i}", "output": f"Answer {i}"}) + "\n" for i in range(2400)))
    ws = tmp_path / "ws"
    imported = import_sft_pairs_file(ws, source)
    manifest_id = imported["manifest_artifact_id"]
    _, train_rows = read_dataset_export_rows(ws, manifest_id)
    _, all_rows = read_dataset_export_rows(ws, manifest_id, splits=("train", "validation", "test"))
    assert len(train_rows) > 2000
    assert len(all_rows) == 2400
    assert set(row["split"] for row in all_rows) == {"train", "validation", "test"}
    assert {row["split"] for row in train_rows} == {"train"}
    import dataforge_workbench.studio.pairs as pairs_module

    def materialization_forbidden(*args, **kwargs):
        raise AssertionError("Export must stream rather than materialize all dataset rows")

    monkeypatch.setattr(pairs_module, "read_dataset_export_rows", materialization_forbidden)
    bundle = export_unsloth_sft_jsonl(ws, manifest_artifact_id=manifest_id)
    exported = [json.loads(line) for line in Path(bundle.sft_jsonl_path).read_text().splitlines()]
    assert bundle.record_count == len(train_rows) == imported["split_counts"]["train"]
    assert {row["instruction"] for row in exported} == {row["input"] for row in train_rows}


def test_sft_import_split_membership_is_stable_across_imports_and_row_order(tmp_path):
    from dataforge_workbench.studio.pairs import read_dataset_export_rows

    rows = [{"input": f"Question {i}", "output": f"Answer {i}"} for i in range(120)]
    assignments = []
    for index, ordered in enumerate((rows, list(reversed(rows)))):
        source = tmp_path / f"source-{index}.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in ordered))
        ws = tmp_path / f"ws-{index}"
        imported = import_sft_pairs_file(ws, source)
        _, exported = read_dataset_export_rows(ws, imported["manifest_artifact_id"], splits=("train", "validation", "test"))
        assignments.append({row["input"]: (row["source_group_id"], row["split"]) for row in exported})
    assert assignments[0] == assignments[1]
    assert len({group for group, _ in assignments[0].values()}) == 120
    assert {split for _, split in assignments[0].values()} == {"train", "validation", "test"}


def test_sft_export_filters_explicit_heldout_records(tmp_path):
    bundle = export_unsloth_sft_jsonl(tmp_path, records=[
        {"input": "train", "output": "yes", "split": "train"},
        {"input": "validation", "output": "no", "split": "validation"},
        {"input": "test", "output": "no", "split": "test"},
    ])
    assert bundle.record_count == 1
    assert json.loads(Path(bundle.sft_jsonl_path).read_text())["instruction"] == "train"
