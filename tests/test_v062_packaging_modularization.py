import re
from pathlib import Path

import pytest

from dataforge_workbench.cli import cmd_live, cmd_studio, cmd_workflow, parser
from dataforge_workbench.cli.main import (
    _add_config_options,
    _add_output_options,
    _add_workflow_options,
    _bounded_task_count,
    _build_parser,
    _diagnostic_paths,
    _live_command,
    _m11_profile_command,
    _multiworker_command,
    _path_argument,
    _render,
    _studio_command,
    _workflow_command,
    main,
)

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/pypi-release.yml"
PINS = {
    "actions/checkout": "11d5960a326750d5838078e36cf38b85af677262",
    "astral-sh/setup-uv": "d0cc045d04ccac9d8b7881df0226f9e82c39688e",
    "actions/upload-artifact": "ea165f8d65b6e75b540449e92b4886f43607fa02",
    "actions/download-artifact": "d3f86a106a0bac45b974a628896c90dbdf5c8093",
    "pypa/gh-action-pypi-publish": "7245906fb61fa33a13554f9d5fb856fe61758086",
}


@pytest.mark.parametrize(
    ("path", "limit"),
    [
        ("src/dataforge_workbench/cli/main.py", 200),
        ("apps/desktop/src/StudioPages.tsx", 2700),
        ("apps/desktop/src-tauri/src/lib.rs", 6400),
    ],
)
def test_entrypoint_stays_below_monolithic_size(path, limit):
    assert len((ROOT / path).read_text(encoding="utf-8").splitlines()) < limit


def test_cli_reexports_split_commands_and_parser():
    assert _build_parser is parser._build_parser
    assert _add_config_options is parser._add_config_options
    assert _add_output_options is parser._add_output_options
    assert _add_workflow_options is parser._add_workflow_options
    assert _bounded_task_count is parser._bounded_task_count
    assert _diagnostic_paths is cmd_workflow._diagnostic_paths
    assert _path_argument is cmd_workflow._path_argument
    assert _workflow_command is cmd_workflow._workflow_command
    assert _m11_profile_command is cmd_workflow._m11_profile_command
    assert _multiworker_command is cmd_workflow._multiworker_command
    assert _render is cmd_workflow._render
    assert _studio_command is cmd_studio._studio_command
    assert _live_command is cmd_live._live_command
    assert main(["live", "completions", "bash"]) == 0


def test_studio_pages_keep_their_public_import_path():
    front_end = ROOT / "apps/desktop/src"
    studio = (front_end / "StudioPages.tsx").read_text(encoding="utf-8")
    assert "export interface StudioPageProps" in studio
    assert "export function ModelStudioPage(" in studio
    assert 'export { EvalLabPage } from "./studio/EvalLabPage";' in studio
    assert "export function EvalLabPage(" in (
        front_end / "studio/EvalLabPage.tsx"
    ).read_text(encoding="utf-8")


def test_pypi_workflow_pins_every_action_and_disables_checkout_credentials():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    uses = re.findall(r"^\s*(?:-\s+)?uses:\s*([^\s#]+)", workflow, re.MULTILINE)
    assert sorted(uses) == sorted(f"{action}@{sha}" for action, sha in PINS.items())
    assert all(re.fullmatch(r"[^@]+@[0-9a-f]{40}", action) for action in uses)
    assert re.search(
        r"^      - uses: actions/checkout@[^\n]+\n"
        r"        with:\n"
        r"          persist-credentials: false$",
        workflow,
        re.MULTILINE,
    )


def test_pypi_workflow_grants_oidc_only_to_the_gated_publish_job():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    header, jobs = workflow.split("\njobs:\n", 1)
    build, publish = jobs.split("\n  publish:\n", 1)
    assert header.splitlines().count("permissions: {}") == 1
    assert '    tags: ["v*.*.*"]' in header
    assert "  workflow_dispatch:\n    inputs:\n      publish:\n" in header
    assert "        required: false\n        type: boolean\n        default: false\n" in header
    assert "    permissions: { contents: read }" in build
    assert "    permissions: { id-token: write }" in publish
    assert len(re.findall(r"^\s*permissions:", workflow, re.MULTILINE)) == 3
    assert workflow.count("id-token: write") == 1
    assert "    needs: build\n" in publish
    assert "    if: startsWith(github.ref, 'refs/tags/v') || inputs.publish == true\n" in publish
    assert "    environment:\n      name: pypi\n      url: https://pypi.org/p/dataforge-workbench\n" in publish
    assert "PYPI_API_TOKEN" not in workflow
    assert not re.search(r"\bsecrets\s*[.\[]|^\s*(?:password|skip-existing):", workflow, re.MULTILINE)


def test_pypi_workflow_smoke_tests_and_verifies_the_uploaded_distributions():
    build, publish = WORKFLOW.read_text(encoding="utf-8").split("\n  publish:\n", 1)
    assert "          uv build\n" in build
    assert "          uv venv " in build
    assert "          uv pip install --python " in build
    assert 'bin/dforge" --help' in build
    assert 'bin/python" -c "import dataforge_workbench"' in build
    assert "name: pypi-dist" in build
    assert "sha256sum dataforge_workbench-*.whl dataforge_workbench-*.tar.gz > SHA256SUMS-pypi.txt" in build
    assert "dist/SHA256SUMS-pypi.txt" in build
    assert "name: pypi-dist\n          path: dist/" in publish
    assert publish.index("sha256sum -c SHA256SUMS-pypi.txt") < publish.index(
        "mv SHA256SUMS-pypi.txt .."
    ) < publish.index("uses: pypa/gh-action-pypi-publish@")
    assert "packages-dir: dist/" in publish
