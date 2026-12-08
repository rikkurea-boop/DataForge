"""Catch a paired regression in an illustrative Unsloth adapter release."""

import argparse
import hashlib
import io
import json
import struct
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from dataforge_workbench.cli import main as dataforge_cli


def _write_safetensors(path, tensors):
    header = {}
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        start = len(payload)
        payload.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class CaseStudy:
    def __init__(self, description):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--output-dir", type=Path, help="directory for fixtures, workspace, and reports")
        args = parser.parse_args()
        self.root = (args.output_dir or Path(tempfile.mkdtemp(prefix="dataforge-impact-"))).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.training_digests = self.root / "train-digests.json"
        self.training_digests.write_text(json.dumps([hashlib.sha256(b"training-only example").hexdigest()]), encoding="utf-8")

    def cli(self, *args, expected=0):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = dataforge_cli(["impact", *map(str, args), "--workspace", str(self.root / "workspace"), "--json"])
        data = json.loads(stdout.getvalue())
        if code != expected:
            raise RuntimeError(f"{args[0]} returned {code}, expected {expected}: {data}")
        return data

    def models(self, trainer):
        base = self.root / "base"
        base.mkdir(exist_ok=True)
        (base / "config.json").write_text(json.dumps({"_name_or_path": "fixture/base"}), encoding="utf-8")
        _write_safetensors(base / "model.safetensors", {"model.q_proj.weight": ([2, 2], [1, 2, 3, 4])})
        baseline = self.cli("import", base)["artifact"]["artifact_id"]

        adapter = self.root / "adapter"
        adapter.mkdir(exist_ok=True)
        config = {"peft_type": "LORA", "base_model_name_or_path": "fixture/base", "r": 1,
                  "lora_alpha": 2, "target_modules": ["q_proj"]}
        (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
        _write_safetensors(adapter / "adapter_model.safetensors", {
            "base_model.model.model.q_proj.lora_A.weight": ([1, 2], [0.1, 0.2]),
            "base_model.model.model.q_proj.lora_B.weight": ([2, 1], [0.3, 0.4]),
        })
        candidate = self.cli("import", adapter, "--trainer", trainer, "--base-id", baseline)["artifact"]["artifact_id"]
        return baseline, candidate

    def ingest(self, name, artifact_id, passes, prompt):
        report = self.root / f"{name}.jsonl"
        with report.open("w", encoding="utf-8") as stream:
            for i in range(24):
                text = f"{prompt} {i}"
                sample = {"sample_id": f"held-out-{i:02}", "prompt": text,
                          "sample_digest": hashlib.sha256(text.encode()).hexdigest(), "passed": i in passes}
                stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
        return self.cli("eval-ingest", artifact_id, report, "--split", "held_out",
                        "--train-digests", self.training_digests)["eval_run"]["eval_id"]

    def report(self, comparison_id, stem, *policy):
        result = self.cli("report", comparison_id, "--output-dir", self.root / "reports", "--stem", stem, *policy)
        return {key: result[key] for key in ("json_path", "html_path")}


def main():
    study = CaseStudy(__doc__)
    baseline, adapter = study.models("unsloth")
    before = study.ingest("base-eval", baseline, range(16), "Answer example question")
    after = study.ingest("adapter-eval", adapter, {*range(14), *range(16, 21)}, "Answer example question")
    comparison = study.cli("compare", before, after)
    comparison_id = comparison["comparison_id"]
    policy = ("--allow-report-only",)
    gate = study.cli("gate", comparison_id, *policy, "--xray-baseline", baseline, "--xray-candidate", adapter, expected=1)
    assert gate["verdict"] == "FAIL" and comparison["matrix"]["pass_to_fail"] == 2
    assert comparison["candidate_pass_rate"] > comparison["baseline_pass_rate"]
    report = study.report(comparison_id, "unsloth-regressions", *policy)
    print(json.dumps({"gate": gate, "comparison": comparison, **report}, ensure_ascii=False))
    return gate["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
