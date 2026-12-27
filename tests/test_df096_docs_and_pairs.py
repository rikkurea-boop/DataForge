"""DF-096 regression tests: README download version parity, DF812 guidance, SFT classification & eval-split QA, and MCP/CLI distinction."""

from __future__ import annotations

import contextlib
import io
import json
import re
import tomllib
from pathlib import Path

import pytest

from dataforge_workbench.cli.main import main as cli_main
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.pairs import (
    export_unsloth_sft_jsonl,
    import_sft_pairs_file,
)
from dataforge_workbench.studio.service import StudioService

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_INSTALLER_SUFFIXES = (
    "aarch64.dmg",
    "x64-setup.exe",
    "x64_en-US.msi",
    "amd64.deb",
    "amd64.AppImage",
)
EXPECTED_CHECKSUM_FILES = (
    "SHA256SUMS.txt",
    "SHA256SUMS.txt.minisig",
)


def _pyproject_version() -> str:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _find_readme_download_mismatches(text: str, expected_version: str) -> list[str]:
    errors: list[str] = []
    if "https://github.com/rikkurea-boop/DataForge/releases/latest" not in text:
        errors.append("missing releases/latest primary download CTA")

    dl_versions = re.findall(
        r"https://github\.com/rikkurea-boop/DataForge/releases/download/v([0-9]+\.[0-9]+\.[0-9]+)/([^\s\)\]`]+)",
        text,
    )
    if not dl_versions:
        errors.append("no direct GitHub release download links found")

    seen_assets: set[str] = set()
    for ver, asset in dl_versions:
        seen_assets.add(asset)
        if ver != expected_version:
            errors.append(f"download URL version mismatch: v{ver}/{asset} != v{expected_version}")

    for name_ver in re.findall(r"DataForge_([0-9]+\.[0-9]+\.[0-9]+)_", text):
        if name_ver != expected_version:
            errors.append(f"installer filename version mismatch: DataForge_{name_ver}_ != {expected_version}")

    for suffix in EXPECTED_INSTALLER_SUFFIXES:
        expected_asset = f"DataForge_{expected_version}_{suffix}"
        if expected_asset not in seen_assets:
            errors.append(f"missing expected installer asset link: {expected_asset}")

    for checksum_file in EXPECTED_CHECKSUM_FILES:
        if checksum_file not in seen_assets:
            errors.append(f"missing expected checksum/signature asset link: {checksum_file}")

    return errors


@pytest.mark.parametrize("readme_name", ("README.md", "README.vi.md"))
def test_readme_download_links_match_pyproject_version(readme_name: str) -> None:
    version = _pyproject_version()
    text = (REPO_ROOT / readme_name).read_text(encoding="utf-8")
    mismatches = _find_readme_download_mismatches(text, version)
    assert mismatches == [], f"{readme_name}: {mismatches}"


def test_readme_download_validator_catches_stale_version() -> None:
    stale = (
        "https://github.com/rikkurea-boop/DataForge/releases/download/v1.3.0/DataForge_1.3.0_aarch64.dmg\n"
        "https://github.com/rikkurea-boop/DataForge/releases/download/v1.3.0/SHA256SUMS.txt\n"
    )
    mismatches = _find_readme_download_mismatches(stale, "1.4.0")
    assert any("missing releases/latest" in msg for msg in mismatches)
    assert any("v1.3.0/DataForge_1.3.0_aarch64.dmg != v1.4.0" in msg for msg in mismatches)
    assert any("v1.3.0/SHA256SUMS.txt != v1.4.0" in msg for msg in mismatches)
    assert any("DataForge_1.3.0_ != 1.4.0" in msg for msg in mismatches)


def test_readme_separates_plain_notes_and_sft_flows_and_mcp_binary() -> None:
    for name in ("README.md", "README.vi.md"):
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert "sample_notes.txt" in text
        assert "sample_sft_vi.jsonl" in text
        assert "DF812" in text
        assert "INSTRUCTION_TARGET_MISSING" in text
        assert "--cli mcp" in text
        assert "NO_EVAL_SPLIT" in text
        assert "Data-Forge" not in text

    mcp_doc = (REPO_ROOT / "docs/mcp.md").read_text(encoding="utf-8")
    assert "invalid choice: 'mcp'" in mcp_doc
    assert "--cli mcp --print-config codex" in mcp_doc
    assert "dataforge-desktop" in mcp_doc
    assert "96" in mcp_doc


def test_sample_notes_run_then_finetune_emits_df812_with_guidance(tmp_path: Path) -> None:
    ws = tmp_path / "ws-notes"
    sample_notes = REPO_ROOT / "examples/sample_notes.txt"

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli_main(["init", "--workspace", str(ws), "--json"]) == 0

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert (
            cli_main(
                ["run", "--workspace", str(ws), "--source", str(sample_notes), "--profile", "text", "--json"]
            )
            == 0
        )
    run_payload = json.loads(buf.getvalue())
    assert run_payload["data"]["counts"]["accepted"] == 1
    # source_group_id incorporates file mtime (source_version), which varies across checkouts,
    # so a single source record lands in exactly one of train/validation/test (90/5/5).
    split_counts = [
        run_payload["data"]["exports"][split]["record_count"]
        for split in ("train", "validation", "test")
    ]
    assert sorted(split_counts) == [0, 0, 1]

    manifest_id = run_payload["data"]["manifest_artifact_id"]

    with pytest.raises(StudioError) as err:
        export_unsloth_sft_jsonl(ws, manifest_artifact_id=manifest_id)
    assert err.value.code == "DF812"
    assert "import_sft_pairs_file" in err.value.message or "SFT" in err.value.message

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(
            [
                "studio",
                "finetune",
                "--workspace",
                str(ws),
                "--base-model",
                "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
                "--manifest",
                manifest_id,
                "--execution-mode",
                "notebook_fallback",
                "--json",
            ]
        )
    assert rc == 1
    ft_payload = json.loads(buf.getvalue())
    assert ft_payload["findings"][0]["code"] == "DF812"
    assert ft_payload["findings"][0]["safe_summary"] == "INSTRUCTION_TARGET_MISSING"
    assert "SFT" in ft_payload["findings"][0]["evidence"]["detail"]


def test_sample_sft_vi_classification_warnings_no_eval_split_and_notebook(tmp_path: Path) -> None:
    ws = tmp_path / "ws-sft-vi"
    sample_vi = REPO_ROOT / "examples/sample_sft_vi.jsonl"

    result = import_sft_pairs_file(ws, sample_vi)
    assert result["accepted_count"] == 6
    assert result["split_counts"] == {"train": 6, "validation": 0, "test": 0}
    assert result["eval_count"] == 0
    assert result["task_type"] == "classification"
    assert result["label_counts"] == {"ky_thuat": 2, "tai_khoan": 2, "thanh_toan": 2}

    by_code = {w["code"]: w for w in result["qa_warnings"]}
    assert "LENGTH_RATIO_OUTLIER" not in by_code
    assert "SUSPECTED_MISSING_VI_DIACRITICS" not in by_code
    assert "CLASSIFICATION_LABEL_DISTRIBUTION" in by_code
    assert by_code["CLASSIFICATION_LABEL_DISTRIBUTION"]["label_counts"] == {
        "ky_thuat": 2,
        "tai_khoan": 2,
        "thanh_toan": 2,
    }
    assert "NO_EVAL_SPLIT" in by_code
    assert by_code["NO_EVAL_SPLIT"]["eval_count"] == 0
    assert "SMALL_DATASET" in by_code
    assert "translation" not in by_code["SMALL_DATASET"]["message"].lower()

    # Valid notebook export path using the 6 Vietnamese SFT samples.
    ft_res = StudioService(ws).finetune_launch(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        manifest_artifact_id=result["manifest_artifact_id"],
        execution_mode="notebook_fallback",
    )
    assert ft_res["run"]["status"] == "ready_for_colab_notebook"
    assert ft_res["run"]["config_summary"]["record_count"] == 6
    assert Path(ft_res["run"]["artifacts"]["notebook_path"]).is_file()


def test_task_type_modes_and_eval_split_threshold(tmp_path: Path) -> None:
    ws = tmp_path / "ws-modes"
    sample_vi = REPO_ROOT / "examples/sample_sft_vi.jsonl"

    # Explicit translation mode keeps length-ratio check and translation guidance.
    res_tr = import_sft_pairs_file(ws, sample_vi, task_type="translation")
    tr_codes = {w["code"]: w for w in res_tr["qa_warnings"]}
    assert res_tr["task_type"] == "translation"
    assert res_tr["label_counts"] == {}
    assert "LENGTH_RATIO_OUTLIER" in tr_codes
    assert "translation" in tr_codes["SMALL_DATASET"]["message"].lower()
    assert "NO_EVAL_SPLIT" in tr_codes

    # Explicit general mode avoids translation-only wording while retaining length check.
    res_gen = import_sft_pairs_file(ws, sample_vi, task_type="general")
    gen_codes = {w["code"]: w for w in res_gen["qa_warnings"]}
    assert res_gen["task_type"] == "general"
    assert "LENGTH_RATIO_OUTLIER" in gen_codes
    assert "200+ for general SFT" in gen_codes["SMALL_DATASET"]["message"]

    # Explicit classification mode works even with multi-word labels and <4 rows.
    cls_file = tmp_path / "multiword_cls.jsonl"
    cls_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "instruction": "Phân loại yêu cầu hỗ trợ khách hàng dài về việc đăng nhập tài khoản bị khóa tạm thời",
                        "output": "Hỗ trợ kỹ thuật",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "instruction": "Phân loại yêu cầu dài về việc xuất hóa đơn giá trị gia tăng cho đơn hàng vừa thanh toán",
                        "output": "Thanh toan",
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_cls = import_sft_pairs_file(ws, cls_file, task_type="classification")
    cls_codes = {w["code"]: w for w in res_cls["qa_warnings"]}
    assert res_cls["task_type"] == "classification"
    assert res_cls["label_counts"] == {"Hỗ trợ kỹ thuật": 1, "Thanh toan": 1}
    assert "LENGTH_RATIO_OUTLIER" not in cls_codes
    assert "SUSPECTED_MISSING_VI_DIACRITICS" not in cls_codes
    assert "NO_EVAL_SPLIT" in cls_codes

    # Invalid task_type fails fast without creating a workspace.
    bad_ws = tmp_path / "ws-invalid-task"
    with pytest.raises(StudioError) as err:
        import_sft_pairs_file(bad_ws, sample_vi, task_type="bogus")
    assert err.value.code == "DF618"
    assert not bad_ws.exists()

    # Empty/invalid SFT source gives DF812 with actionable hint.
    empty_file = tmp_path / "no_targets.jsonl"
    empty_file.write_text('{"instruction": "Missing target only"}\n', encoding="utf-8")
    with pytest.raises(StudioError) as empty_err:
        import_sft_pairs_file(bad_ws, empty_file)
    assert empty_err.value.code == "DF812"
    assert "instruction/input" in empty_err.value.message

    # >= 20 pairs creates eval/holdout split and does NOT emit NO_EVAL_SPLIT.
    large_file = tmp_path / "twenty_five.jsonl"
    large_file.write_text(
        "\n".join(
            json.dumps({"instruction": f"Question number {i}?", "output": f"Answer number {i}."})
            for i in range(25)
        )
        + "\n",
        encoding="utf-8",
    )
    res_large = import_sft_pairs_file(ws, large_file)
    assert res_large["eval_count"] > 0
    assert "NO_EVAL_SPLIT" not in {w["code"] for w in res_large["qa_warnings"]}


def test_python_cli_rejects_mcp_subcommand() -> None:
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit) as exc:
        cli_main(["mcp"])
    assert exc.value.code == 2
    assert "invalid choice: 'mcp'" in stderr.getvalue()


def test_pyproject_packaging_metadata_matches_source_tree() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert set(scripts) == {"dataforge", "dforge", "dataforge-workbench"}
    assert all(val == "dataforge_workbench.cli:main" for val in scripts.values())

    base = REPO_ROOT / "src/dataforge_workbench"
    for pattern in pyproject["tool"]["setuptools"]["package-data"]["dataforge_workbench"]:
        assert list(base.glob(pattern)), f"package-data pattern matched nothing: {pattern}"
