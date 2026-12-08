"""Require an evaluation of the exact GGUF bytes selected for release."""

import json
import runpy
import struct
from pathlib import Path

_HELPERS = Path(__file__).resolve().parents[1] / "01_unsloth_regression_check" / "run_case_study.py"
CaseStudy = runpy.run_path(str(_HELPERS))["CaseStudy"]


def _gguf_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_gguf(path):
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
    header += _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("llama")
    header += _gguf_string("fixture.weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
    path.write_bytes(header + b"\0" * (-len(header) % 32) + struct.pack("<f", 1.0))


def main():
    study = CaseStudy(__doc__)
    baseline, adapter = study.models("peft")
    gguf = study.root / "release.gguf"
    _write_gguf(gguf)
    release = study.cli("import", gguf, "--kind", "gguf_export")["artifact"]["artifact_id"]
    release_option = ("--release-artifact-id", release)
    policy = ("--allow-report-only",)
    prompt = "Complete release example"
    before = study.ingest("base-eval", baseline, range(18), prompt)
    proxy = study.ingest("adapter-eval", adapter, range(22), prompt)
    wrong = study.cli("compare", before, proxy, *release_option)
    blocked = study.cli("gate", wrong["comparison_id"], *policy, expected=1)
    assert blocked["verdict"] == "FAIL" and blocked["reasons"][0].startswith("release_artifact_mismatch:")
    blocked_report = study.report(wrong["comparison_id"], "gguf-adapter-proxy", *policy)

    direct = study.ingest("gguf-eval", release, range(22), prompt)
    matched = study.cli("compare", before, direct, *release_option)
    gate = study.cli("gate", matched["comparison_id"], *policy)
    assert gate["verdict"] == "PASS" and gate["release_artifact_verified"]
    report = study.report(matched["comparison_id"], "gguf-exact-artifact", *policy)
    print(json.dumps({"gate": gate, "blocked_gate": blocked, "blocked_report": blocked_report,
                      "comparison": matched, **report}, ensure_ascii=False))
    return gate["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
