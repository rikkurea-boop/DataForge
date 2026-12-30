import json
from pathlib import Path

import pytest

from dataforge_workbench.cli.main import main


@pytest.fixture
def cli(tmp_path, capsys):
    def invoke(*args, error=False):
        rc = main(["research-map", *args, "--workspace", str(tmp_path), "--json"])
        result = json.loads(capsys.readouterr().out)
        assert rc == (2 if error else 0), result
        return result

    return invoke


def test_agent_round_trip(cli, tmp_path):
    assert [e["id"] for e in cli("list-examples")["examples"]] == ["m2n2", "no-code"]
    assert cli("init", "m2n2", "--project-id", "study")["revision"] == 1
    branch = (
        "branch",
        "study",
        "--parent",
        "main",
        "--branch-id",
        "even",
        "--name",
        "Equal odds",
        "--expected-revision",
        "1",
        "--params",
    )
    cli(*branch, "[]", error=True)
    cli(*branch, '{"rule":"uniform","secret":"hidden-data"}')
    project = cli("inspect", "study")
    assert project["branches"]["even"]["name"] == "Equal odds"
    assert project["map"]["sources"][0]["section"] == "3.3"
    preview = cli("preview", "study", "--branch", "even", "--compare-to", "main")
    assert preview["diff"]["rule"] == {"before": "complementarity", "after": "uniform"}
    assert preview["citations"][0]["code_ref"]
    assert cli("inspect", "study") == project
    run = ("run", "study", "--branch", "even", "--expected-revision", "2")
    keyed = (*run, "--idempotency-key", "private-key")
    first = cli(*keyed)
    assert first == cli(*keyed)
    assert not first["run"]["stale"]
    cli(*run, error=True)
    cli(
        "run",
        "study",
        "--branch",
        "main",
        "--idempotency-key",
        "private-key",
        error=True,
    )
    cli("run", "study", "--branch", "main")
    comparison = cli("compare", "study", "main", "even")
    assert comparison["diff"] == preview["diff"]
    assert len(comparison["per_question"]) == 8
    assert comparison["per_question"][-1]["changed"]
    assert len(cli("inspect", "study")["runs"]) == 2
    path = tmp_path / "research_map/study.json"
    before = path.read_bytes()
    files = cli("export-bundle", "study", "--out-dir", str(tmp_path / "bundle"))
    for name in ("markdown", "json"):
        data = Path(files[name]).read_text()
        assert "Eq. 4" in data and "even" in data and first["run"]["id"] in data
        assert "private-key" not in data and "hidden-data" not in data
    assert len(json.loads(data)["runs"]) == 2
    assert path.read_bytes() == before


def test_paper(cli):
    paper = cli("init", "no-code")
    assert not paper["map"]["executable"]
    assert (
        "executable" in cli("run", paper["id"], "--branch", "main", error=True)["error"]
    )
    assert cli("inspect", paper["id"]) == paper


def test_research_tool_requires_existing_project_and_explicit_review(cli):
    tool = ("research-tool", "study", "--payload")
    catalog = '{"operation":"catalog"}'
    cli(*tool, catalog, error=True)
    cli("init", "m2n2", "--project-id", "study")
    assert "paper-approve" in cli(*tool, catalog)["requires_review"]
    cli(*tool, "input.json", error=True)
    cli(*tool, '{"operation":"paper-approve"}', error=True)
    with pytest.raises(SystemExit, match="2"):
        cli("research-review", "study", "--payload", '{"operation":"paper-approve"}')
