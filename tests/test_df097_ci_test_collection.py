"""DF-097 regression guard: CI must auto-collect tests without silent drift."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CI_SCRIPT = ROOT / ".github/scripts/run_ci_toolchains.sh"
TESTS_DIR = ROOT / "tests"

# Every path ignored by .github/scripts/run_ci_toolchains.sh must be explicitly
# listed here with a concise justification. Adding a new exclusion without
# updating this contract fails CI.
DOCUMENTED_EXCLUDED_PATHS: dict[str, str] = {
    "tests/m0": "legacy private-only M0 suite; obsolete sqlite3-outside-state assertion",
    "tests/m1": "legacy private-only M1 suite; stale zero-byte lock init assertion",
    "tests/m2": "legacy private-only M2 milestone suite (excluded from public release)",
    "tests/m3": "legacy private-only M3 milestone suite; unguarded symlinks on Windows",
    "tests/m4": "legacy private-only M4 suite; requires optional faster-whisper extra",
    "tests/m5": "legacy private-only M5 suite; requires optional docling/unstructured extras",
    "tests/m6": "legacy private-only M6 milestone suite (excluded from public release)",
    "tests/m7": "legacy private-only M7 milestone suite (excluded from public release)",
    "tests/m8": "legacy private-only M8 milestone suite (excluded from public release)",
    "tests/m11": "legacy private-only M11 milestone suite (excluded from public release)",
    "tests/m12_tools": "legacy private-only M12 tools suite (excluded from public release)",
}

# Regression areas that must never be silently dropped from CI auto-collection.
REQUIRED_COLLECTED_PATTERNS = (
    "test_v140_*.py",
    "test_v150_*.py",
    "test_local_serving_v11_*.py",
    "test_cli_surgery.py",
    "test_collateral_probe.py",
)
REQUIRED_COLLECTED_DIRS = (
    "impact",
    "nllb_profile",
    "review_repair",
    "security",
    "single_node",
)


def _parse_bash_array(script: str, name: str) -> list[str]:
    match = re.search(rf"^\s*{re.escape(name)}=\((.*?)\n\s*\)", script, re.MULTILINE | re.DOTALL)
    assert match is not None, f"Missing bash array {name} in {CI_SCRIPT.relative_to(ROOT)}"
    tokens: list[str] = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            tokens.append(line)
    return tokens


def _is_under_excluded(rel_path: str, excluded: set[str]) -> bool:
    return any(rel_path == item or rel_path.startswith(f"{item}/") for item in excluded)


def test_ci_script_uses_auto_collection_and_reports_skips() -> None:
    script = CI_SCRIPT.read_text(encoding="utf-8")
    suite_tokens = _parse_bash_array(script, "SUITE_ARGS")

    assert "tests" in suite_tokens, "SUITE_ARGS must auto-collect tests/"
    assert "-rs" in suite_tokens, "SUITE_ARGS must include -rs so skips are visible"
    assert any(tok == '-m "not integration"' for tok in suite_tokens), (
        'SUITE_ARGS must separate live integration tests via -m "not integration"'
    )

    hardcoded_files = [tok for tok in suite_tokens if tok.startswith("tests/") and tok.endswith(".py")]
    assert not hardcoded_files, f"Hardcoded test file allowlist found in SUITE_ARGS: {hardcoded_files}"

    # No ad-hoc --ignore / --ignore-glob outside EXCLUDED_TEST_PATHS.
    code_lines = "\n".join(line.split("#", 1)[0] for line in script.splitlines())
    inline_ignores = re.findall(r"--ignore(?:-glob)?=[^\s)]+", code_lines)
    assert inline_ignores == ['--ignore="$excluded"'], (
        f"Unexpected inline pytest ignore flags in {CI_SCRIPT.relative_to(ROOT)}: {inline_ignores}"
    )
    bare_ignores = re.findall(r"(?:^|\s)--ignore(?:-glob)?(?:\s+|$)", code_lines)
    assert not bare_ignores, f"Unexpected space-separated pytest ignore flags: {bare_ignores}"


def test_ci_exclusions_are_explicit_and_documented() -> None:
    script = CI_SCRIPT.read_text(encoding="utf-8")
    excluded = _parse_bash_array(script, "EXCLUDED_TEST_PATHS")

    assert len(excluded) == len(set(excluded)), f"Duplicate entries in EXCLUDED_TEST_PATHS: {excluded}"
    assert set(excluded) == set(DOCUMENTED_EXCLUDED_PATHS), (
        "EXCLUDED_TEST_PATHS drifted from DOCUMENTED_EXCLUDED_PATHS: "
        f"added={sorted(set(excluded) - set(DOCUMENTED_EXCLUDED_PATHS))}, "
        f"removed={sorted(set(DOCUMENTED_EXCLUDED_PATHS) - set(excluded))}"
    )
    for path, reason in DOCUMENTED_EXCLUDED_PATHS.items():
        assert reason.strip(), f"Exclusion {path} is missing a justification"
        assert not path.startswith("tests/test_v140"), f"v140 test must not be excluded: {path}"


def test_all_non_excluded_test_files_are_collected_by_pytest() -> None:
    script = CI_SCRIPT.read_text(encoding="utf-8")
    excluded = set(_parse_bash_array(script, "EXCLUDED_TEST_PATHS"))
    ignore_args = [f"--ignore={path}" for path in sorted(excluded)]

    on_disk = {
        path.relative_to(ROOT).as_posix()
        for path in TESTS_DIR.rglob("test_*.py")
        if "__pycache__" not in path.parts
        and not _is_under_excluded(path.relative_to(ROOT).as_posix(), excluded)
    }

    # Verify required v1.4.0 and previously-omitted regression test files exist.
    v140_files = sorted(rel for rel in on_disk if rel.startswith("tests/test_v140_"))
    assert len(v140_files) >= 13, f"Expected at least 13 test_v140_*.py files, found {v140_files}"
    for pattern in REQUIRED_COLLECTED_PATTERNS:
        assert any(Path(rel).match(pattern) for rel in on_disk), f"Missing expected pattern {pattern}"
    for subdir in REQUIRED_COLLECTED_DIRS:
        assert any(rel.startswith(f"tests/{subdir}/") for rel in on_disk), f"Missing expected dir tests/{subdir}"

    # Verify pytest actually collects every non-excluded test_*.py file (including
    # integration-only files) when run with CI's auto-collection arguments.
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests", *ignore_args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"pytest collection failed:\n{proc.stdout}\n{proc.stderr}"
    collected_files = {
        line.split("::", 1)[0].strip()
        for line in proc.stdout.splitlines()
        if "::" in line
    }
    missing = sorted(on_disk - collected_files)
    assert not missing, f"Test files on disk were not collected by CI pytest args: {missing}"

    # Every v140 test file must remain active under `-m "not integration"`.
    proc_non_int = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-m",
            "not integration",
            "tests",
            *ignore_args,
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_non_int.returncode == 0, (
        f"pytest non-integration collection failed:\n{proc_non_int.stdout}\n{proc_non_int.stderr}"
    )
    non_int_files = {
        line.split("::", 1)[0].strip()
        for line in proc_non_int.stdout.splitlines()
        if "::" in line
    }
    missing_v140 = sorted(set(v140_files) - non_int_files)
    assert not missing_v140, f"v140 test files excluded from non-integration CI: {missing_v140}"
