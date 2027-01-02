"""DF-106 SYNTHETIC contract tests for the experimental opt-in rsLoRA executor.

IMPORTANT HONESTY NOTE:
The local environment running this suite has NO PyTorch / Transformers / PEFT /
safetensors installation and NO CUDA GPU. These tests inject lightweight
mocked ``torch``, ``transformers``, ``peft``, and ``safetensors`` modules strictly
to verify the execution script's contract (``use_rslora=True``, >=1 weight update
step, artifact save/reload/smoke/holdout pipeline, and fail-closed guards).
They do NOT constitute real GPU/PyTorch hardware training evidence.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.studio.capability_registry import build_default_capability_registry
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import RecipeCapabilities, build_default_recipe_registry
from dataforge_workbench.studio.runner_protocol import decode_jsonl_frame
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.service_training import verify_rslora_training_output


def _sha256_bytes(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _valid_safetensors_bytes(value: float = 0.25) -> bytes:
    header = json.dumps({"base_model.model.q_proj.lora_B.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
    payload = struct.pack("<ff", value, value)
    return struct.pack("<Q", len(header)) + header + payload


def _install_mock_ml_stack(mock_root: Path) -> None:
    """Create minimal fake torch/transformers/peft/safetensors packages for synthetic contract tests."""
    mock_root.mkdir(parents=True, exist_ok=True)

    (mock_root / "torch").mkdir(exist_ok=True)
    (mock_root / "torch" / "__init__.py").write_text(
        '''import math
import os

float32 = "float32"
float16 = "float16"
bfloat16 = "bfloat16"

class _Cuda:
    @staticmethod
    def is_available():
        return False
    @staticmethod
    def is_bf16_supported():
        return False
    @staticmethod
    def empty_cache():
        pass
    @staticmethod
    def ipc_collect():
        pass

class _Mps:
    @staticmethod
    def is_available():
        return False

class _Backends:
    mps = _Mps()

cuda = _Cuda()
backends = _Backends()

def manual_seed(_seed):
    pass

class _NoGrad:
    def __enter__(self):
        return self
    def __exit__(self, *_args):
        return False

def no_grad():
    return _NoGrad()

class Tensor:
    def __init__(self, data, requires_grad=False):
        if isinstance(data, Tensor):
            data = list(data._data)
        self._data = [float(x) for x in data]
        self.requires_grad = requires_grad
        self.grad = None

    def detach(self):
        return Tensor(self._data, requires_grad=False)

    def cpu(self):
        return self

    def float(self):
        return self

    def clone(self):
        return Tensor(self._data, requires_grad=self.requires_grad)

    def to(self, _device):
        return self

    def item(self):
        return float(self._data[0])

    def backward(self):
        owner = getattr(self, "_owner", None)
        if owner is not None:
            for p in owner._params:
                p.grad = Tensor([0.5] * len(p._data))

    def __sub__(self, other):
        return Tensor([a - b for a, b in zip(self._data, other._data)])

    def __mul__(self, other):
        return Tensor([a * b for a, b in zip(self._data, other._data)])

    def sum(self):
        return Tensor([sum(self._data)])

class _AdamW:
    def __init__(self, params, lr=1e-3):
        self.params = list(params)
        self.lr = float(lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        if os.environ.get("MOCK_NOOP_OPTIMIZER") == "1":
            return
        for p in self.params:
            if p.grad is not None:
                p._data = [w - self.lr * g for w, g in zip(p._data, p.grad._data)]

class optim:
    AdamW = _AdamW

class _NnUtils:
    @staticmethod
    def clip_grad_norm_(params, _max_norm):
        return 1.0

class nn:
    utils = _NnUtils()
''',
        encoding="utf-8",
    )

    (mock_root / "safetensors").mkdir(exist_ok=True)
    (mock_root / "safetensors" / "__init__.py").write_text("__version__ = '0.0.0-mock'\n", encoding="utf-8")

    (mock_root / "transformers").mkdir(exist_ok=True)
    (mock_root / "transformers" / "__init__.py").write_text(
        '''import json
from pathlib import Path
import torch

class _Tok:
    def __init__(self):
        self.pad_token = None
        self.eos_token = "<eos>"

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=256):
        return {"input_ids": torch.Tensor([float(len(text))]), "attention_mask": torch.Tensor([1.0])}

    def decode(self, seq, skip_special_tokens=True):
        return str(seq)

    def save_pretrained(self, out_dir):
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "MockTokenizer"}), encoding="utf-8")

class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, _model_id, **kwargs):
        assert kwargs.get("trust_remote_code") is False
        return _Tok()

class _Out:
    def __init__(self, loss):
        self.loss = loss

class _BaseModel:
    def __init__(self):
        self._params = [torch.Tensor([0.5, -0.25], requires_grad=True)]
        self.lora_cfg = None
        self.step_count = 0

    def to(self, _device):
        return self

    def train(self):
        pass

    def eval(self):
        pass

    def parameters(self):
        return list(self._params)

    def __call__(self, **_inputs):
        self.step_count += 1
        loss_val = max(0.05, 1.0 / (self.step_count + 1))
        loss = torch.Tensor([loss_val], requires_grad=True)
        loss._owner = self
        return _Out(loss)

    def generate(self, **kwargs):
        return ["rsLoRA uses alpha / sqrt(r) scaling"]

class AutoModelForCausalLM:
    @classmethod
    def from_pretrained(cls, _model_id, **kwargs):
        assert kwargs.get("trust_remote_code") is False
        assert kwargs.get("use_safetensors") is True
        return _BaseModel()
''',
        encoding="utf-8",
    )

    (mock_root / "peft").mkdir(exist_ok=True)
    (mock_root / "peft" / "__init__.py").write_text(
        '''import json
import os
import struct
from pathlib import Path

def _valid_st(val):
    hdr = json.dumps({"base_model.model.q_proj.lora_B.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + struct.pack("<ff", val, val)

class LoraConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        self._kwargs = dict(kwargs)

class _PeftWrapped:
    def __init__(self, base, cfg):
        self.base = base
        self.cfg = cfg
        self._step_calls = 0

    def train(self):
        self.base.train()

    def eval(self):
        self.base.eval()

    def parameters(self):
        return self.base.parameters()

    def __call__(self, **inputs):
        return self.base(**inputs)

    def generate(self, **inputs):
        return self.base.generate(**inputs)

    def save_pretrained(self, out_dir, safe_serialization=True):
        assert safe_serialization is True
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        cfg_doc = {
            "peft_type": "LORA",
            "r": self.cfg.r,
            "lora_alpha": self.cfg.lora_alpha,
            "lora_dropout": self.cfg.lora_dropout,
            "target_modules": list(self.cfg.target_modules),
            "use_rslora": self.cfg.use_rslora,
            "use_dora": self.cfg.use_dora,
        }
        if os.environ.get("MOCK_BAD_CFG_RSLORA") == "1":
            cfg_doc["use_rslora"] = False
        (p / "adapter_config.json").write_text(json.dumps(cfg_doc), encoding="utf-8")
        if os.environ.get("MOCK_SKIP_WEIGHTS") != "1":
            val = self.base.parameters()[0]._data[0]
            (p / "adapter_model.safetensors").write_bytes(_valid_st(val))

class PeftModel:
    @classmethod
    def from_pretrained(cls, base_model, adapter_dir):
        if os.environ.get("MOCK_FAIL_RELOAD") == "1":
            raise RuntimeError("simulated peft reload failure")
        p = Path(adapter_dir)
        cfg_doc = json.loads((p / "adapter_config.json").read_text(encoding="utf-8"))
        assert (p / "adapter_model.safetensors").is_file()
        return _PeftWrapped(base_model, LoraConfig(**cfg_doc))

def get_peft_model(base_model, lora_cfg):
    return _PeftWrapped(base_model, lora_cfg)
''',
        encoding="utf-8",
    )


def _compile_rslora_plan(options: dict[str, Any] | None = None):
    registry = build_default_recipe_registry()
    caps = RecipeCapabilities(execution_mode="local", has_cuda=True)
    bundle = {"bundle_id": "b-df106", "bundle_digest": "sha256:" + "c" * 64}
    base_opts: dict[str, Any] = {
        "variant": "rslora",
        "allow_experimental": True,
        "compute_capability": (7, 5),
        "vram_mb": 8192,
        "lora_r": 4,
        "lora_alpha": 16,
        "max_steps": 2,
        "learning_rate": 1e-2,
    }
    if options:
        base_opts.update(options)
    return registry.compile(
        task="text_dora_rslora",
        model_family="text_llm",
        bundle=bundle,
        capabilities=caps,
        options=base_opts,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _parse_frames(stdout: str) -> list[dict[str, Any]]:
    return [decode_jsonl_frame(line) for line in stdout.splitlines() if line.strip()]


def test_rslora_compile_separation_and_preflight_guards(tmp_path: Path) -> None:
    registry = build_default_recipe_registry()
    caps = RecipeCapabilities(execution_mode="local", has_cuda=True)
    bundle = {"bundle_id": "b-df106", "bundle_digest": "sha256:" + "c" * 64}

    # Unimplemented variants (default, dora, lora) stay strictly plan_only.
    for variant in ("", "dora", "lora"):
        opts: dict[str, Any] = {"compute_capability": (7, 5), "vram_mb": 8192}
        if variant:
            opts["variant"] = variant
        plan_only = registry.compile(task="text_dora_rslora", model_family="text_llm", bundle=bundle, capabilities=caps, options=opts)
        assert plan_only.options["execution_support"] == "plan_only"
        assert plan_only.options["plan_only"] is True
        with pytest.raises(StudioError, match="plan_only"):
            registry.compile(
                task="text_dora_rslora",
                model_family="text_llm",
                bundle=bundle,
                capabilities=caps,
                options={**opts, "execute_training": True},
            )

    # Unknown variant fails closed.
    with pytest.raises(StudioError, match="Unsupported text_dora_rslora variant"):
        registry.compile(
            task="text_dora_rslora",
            model_family="text_llm",
            bundle=bundle,
            capabilities=caps,
            options={"variant": "bogus", "compute_capability": (7, 5), "vram_mb": 8192},
        )

    # rsLoRA requires experimental opt-in and enforces supply-chain/hardware guards.
    with pytest.raises(StudioError, match="experimental_opt_in"):
        _compile_rslora_plan({"allow_experimental": False})
    with pytest.raises(StudioError, match="trust_remote_code"):
        _compile_rslora_plan({"trust_remote_code": True})
    with pytest.raises(StudioError, match="use_safetensors"):
        _compile_rslora_plan({"use_safetensors": False})
    with pytest.raises(StudioError, match="bf16"):
        _compile_rslora_plan({"dtype": "bf16"})
    with pytest.raises(StudioError, match="FlashAttention-2"):
        _compile_rslora_plan({"attn_implementation": "flash_attention_2"})
    with pytest.raises(StudioError):
        _compile_rslora_plan({"target_modules": ("lm_head.weight",)})
    with pytest.raises(StudioError, match="max_steps"):
        _compile_rslora_plan({"max_steps": 0})
    with pytest.raises(StudioError, match="lora_r"):
        _compile_rslora_plan({"lora_r": True})

    plan = _compile_rslora_plan({"execute_training": True})
    assert plan.recipe_id == "llm.sft_dora_rslora.v1"
    assert plan.options["capability_id"] == "llm.sft_rslora.v1"
    assert plan.options["variant"] == "rslora"
    assert plan.options["use_rslora"] is True
    assert plan.options["use_dora"] is False
    assert plan.options["scaling_mode"] == "rank_stabilized"
    assert math.isclose(plan.options["effective_scaling"], 16.0 / math.sqrt(4))
    assert plan.options["execution_support"] == "executable"
    assert plan.options["plan_only"] is False
    assert plan.options["release_tier"] == "experimental_opt_in"
    assert plan.options["verification_status"] == "synthetic_verified"
    assert plan.options["hardware_verified"] is False
    ast.parse(plan.script_text)

    # CapabilityRegistry and StudioService advertise rsLoRA honestly without promoting DoRA/GA.
    creg = build_default_capability_registry()
    rslora_cap = creg.require("llm.sft_rslora.v1")
    assert rslora_cap.release_tier == "experimental_opt_in"
    assert rslora_cap.verification_status == "synthetic_verified"
    assert rslora_cap.execution_support == "executable"
    parent_cap = creg.require("llm.sft_dora_rslora.v1")
    assert parent_cap.release_tier == "planned"
    assert parent_cap.execution_support == "plan_only"

    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)
    listed = StudioService(ws).recipes_list()
    adv = next(r for r in listed["recipes"] if r["recipe_id"] == "llm.advanced.v1")
    dora_sub = next(s for s in adv["sub_recipes"] if s["recipe_id"] == "llm.sft_dora_rslora.v1")
    assert dora_sub["plan_only"] is True
    variants = {v["variant"]: v for v in dora_sub["variants"]}
    assert variants["dora"]["plan_only"] is True
    assert variants["rslora"]["execution_support"] == "executable"
    assert variants["rslora"]["release_tier"] == "experimental_opt_in"
    assert variants["rslora"]["verification_status"] == "synthetic_verified"


def _write_rslora_script(tmp_path: Path, script_text: str, name: str = "rslora_runner.py") -> Path:
    """Write compiled script to a file so Windows CreateProcess never hits the 32 KiB cmdline limit."""
    script_path = tmp_path / name
    script_path.write_text(script_text, encoding="utf-8")
    return script_path


def test_rslora_plan_only_and_missing_deps_fail_closed(tmp_path: Path) -> None:
    plan = _compile_rslora_plan()
    script_path = _write_rslora_script(tmp_path, plan.script_text)

    # --plan-only writes plan_manifest.json with trained=False and never emits job.done.
    plan_dir = tmp_path / "plan"
    plan_dir.mkdir()
    plan_proc = subprocess.run(
        [sys.executable, str(script_path), "--plan-only", "--output-dir", str(plan_dir)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert plan_proc.returncode == 0, plan_proc.stderr
    plan_frames = _parse_frames(plan_proc.stdout)
    assert "job.done" not in [f["type"] for f in plan_frames]
    manifest_doc = json.loads((plan_dir / "plan_manifest.json").read_text(encoding="utf-8"))
    assert manifest_doc["trained"] is False
    assert manifest_doc["steps_completed"] == 0
    assert manifest_doc["verification_status"] == "plan_only"

    # --execute in this venv (no torch/transformers/peft/safetensors) fails closed with DF618.
    exec_dir = tmp_path / "no_deps"
    exec_dir.mkdir()
    exec_proc = subprocess.run(
        [sys.executable, str(script_path), "--execute", "--output-dir", str(exec_dir)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert exec_proc.returncode == 2
    exec_frames = _parse_frames(exec_proc.stdout)
    assert "job.done" not in [f["type"] for f in exec_frames]
    err = next(f["payload"] for f in exec_frames if f["type"] == "job.error")
    assert err["code"] == "DF618"
    assert err["stage"] == "dependency_check"
    assert err["status"] == "missing_dependencies"
    assert err["trained"] is False
    assert err["steps_completed"] == 0
    assert {"torch", "transformers", "peft", "safetensors"} <= set(err["missing_packages"])
    assert list(exec_dir.iterdir()) == []


@pytest.mark.parametrize("with_dataforge_on_path", [True, False])
def test_rslora_synthetic_e2e_train_save_reload_infer_and_holdout(
    tmp_path: Path,
    with_dataforge_on_path: bool,
) -> None:
    """Synthetic contract E2E test with mocked torch/transformers/peft/safetensors."""
    mock_root = tmp_path / "mock_ml"
    _install_mock_ml_stack(mock_root)

    train_file = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"prompt": "Explain rsLoRA scaling.", "completion": "alpha / sqrt(r)"},
            {"prompt": "Does rsLoRA use DoRA?", "completion": "No"},
        ],
    )
    holdout_file = _write_jsonl(
        tmp_path / "holdout.jsonl",
        [
            {"prompt": "What scaling does rsLoRA use?", "expected": "alpha / sqrt(r)"},
            {"prompt": "Summarize rsLoRA.", "expected": "rsLoRA uses alpha / sqrt(r) scaling"},
        ],
    )

    plan = _compile_rslora_plan()
    script_path = _write_rslora_script(tmp_path, plan.script_text)
    out_dir = tmp_path / f"out_{int(with_dataforge_on_path)}"
    py_paths = [str(mock_root)]
    if with_dataforge_on_path:
        src_root = Path(__file__).resolve().parents[1] / "src"
        py_paths.append(str(src_root))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(py_paths)}

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--execute",
            "--output-dir",
            str(out_dir),
            "--train-file",
            str(train_file),
            "--holdout-file",
            str(holdout_file),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    frames = _parse_frames(proc.stdout)
    step_metrics = [f["payload"] for f in frames if f["type"] == "job.metric" and f["payload"].get("stage") == "train_step"]
    assert len(step_metrics) == 2
    assert all(m["use_rslora"] is True and m["scaling_mode"] == "rank_stabilized" for m in step_metrics)

    done = next(f["payload"] for f in frames if f["type"] == "job.done")
    assert done["status"] == "ok"
    assert done["trained"] is True
    assert done["steps_completed"] == 2
    assert done["use_rslora"] is True
    assert done["verification_status"] == "inference_verified"
    assert done["holdout_status"] == "scored"

    # Saved adapter_config.json + safetensors + output_manifest.json integrity.
    adapter_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["use_rslora"] is True
    assert adapter_cfg["use_dora"] is False
    assert adapter_cfg["r"] == 4
    assert adapter_cfg["lora_alpha"] == 16

    manifest = json.loads((out_dir / "output_manifest.json").read_text(encoding="utf-8"))
    assert manifest["trained"] is True
    assert manifest["steps_completed"] == 2
    assert manifest["param_delta_l2"] > 0.0
    assert math.isclose(manifest["effective_scaling"], 8.0)
    assert manifest["bundle_digest"] == plan.bundle_digest
    assert manifest["plan_digest"] == plan.plan_digest
    assert manifest["holdout_eval"]["status"] == "scored"
    assert manifest["holdout_eval"]["sample_count"] == 2
    assert manifest["holdout_eval"]["matched_count"] == 2
    assert manifest["holdout_eval"]["match_rate"] == 1.0
    assert manifest["acceptance"]["reload_status"] == "verified"
    assert manifest["acceptance"]["inference_status"] == "verified"

    # Host-side verification WITHOUT loaders MUST keep reload_status/inference_status "not_checked".
    unloaded = verify_rslora_training_output(
        out_dir,
        expected_bundle_digest=plan.bundle_digest,
        expected_plan_digest=plan.plan_digest,
    )
    assert unloaded["reload_status"] == "not_checked"
    assert unloaded["inference_status"] == "not_checked"
    assert unloaded["acceptance"]["adapter_reload_ok"] is False
    assert unloaded["acceptance"]["verification_level"] == "structure_only"

    # Host-side verification WITH loaders + smoke runner + holdout evaluator reaches inference_verified.
    verified = verify_rslora_training_output(
        out_dir,
        expected_bundle_digest=plan.bundle_digest,
        expected_plan_digest=plan.plan_digest,
        adapter_loader=lambda p: {"adapter": p.name},
        processor_loader=lambda p: {"tok": p.name},
        smoke_runner=lambda _a, _p: "ok",
        holdout_evaluator=lambda _p: {"status": "scored", "sample_count": 2, "matched_count": 2, "match_rate": 1.0},
    )
    assert verified["reload_status"] == "verified"
    assert verified["inference_status"] == "verified"
    assert verified["holdout_status"] == "scored"
    assert verified["acceptance"]["verification_level"] == "inference_verified"


def test_rslora_no_holdout_stays_not_checked(tmp_path: Path) -> None:
    mock_root = tmp_path / "mock_ml"
    _install_mock_ml_stack(mock_root)
    train_file = _write_jsonl(tmp_path / "train.jsonl", [{"text": "Sample rsLoRA row."}])
    plan = _compile_rslora_plan({"max_steps": 1})
    script_path = _write_rslora_script(tmp_path, plan.script_text)
    out_dir = tmp_path / "out_no_holdout"
    env = {**os.environ, "PYTHONPATH": str(mock_root)}
    proc = subprocess.run(
        [sys.executable, str(script_path), "--execute", "--output-dir", str(out_dir), "--train-file", str(train_file)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    done = next(f["payload"] for f in _parse_frames(proc.stdout) if f["type"] == "job.done")
    assert done["holdout_status"] == "not_checked"
    manifest = json.loads((out_dir / "output_manifest.json").read_text(encoding="utf-8"))
    assert manifest["holdout_eval"]["status"] == "not_checked"
    assert manifest["holdout_eval"]["sample_count"] == 0


@pytest.mark.parametrize(
    ("env_flag", "expected_status"),
    [
        ("MOCK_NOOP_OPTIMIZER", "zero_weight_update"),
        ("MOCK_SKIP_WEIGHTS", "missing_outputs"),
        ("MOCK_BAD_CFG_RSLORA", "invalid_adapter_config"),
        ("MOCK_FAIL_RELOAD", "acceptance_failed"),
    ],
)
def test_rslora_runner_fails_closed_on_missing_step_outputs_config_or_reload(
    tmp_path: Path,
    env_flag: str,
    expected_status: str,
) -> None:
    mock_root = tmp_path / "mock_ml"
    _install_mock_ml_stack(mock_root)
    train_file = _write_jsonl(tmp_path / "train.jsonl", [{"text": "Sample rsLoRA row."}])
    plan = _compile_rslora_plan({"max_steps": 1})
    script_path = _write_rslora_script(tmp_path, plan.script_text)
    out_dir = tmp_path / env_flag.lower()
    env = {**os.environ, "PYTHONPATH": str(mock_root), env_flag: "1"}

    proc = subprocess.run(
        [sys.executable, str(script_path), "--execute", "--output-dir", str(out_dir), "--train-file", str(train_file)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 2, f"expected fail-closed exit 2, got {proc.returncode}: {proc.stdout}"
    frames = _parse_frames(proc.stdout)
    assert "job.done" not in [f["type"] for f in frames]
    err = next(f["payload"] for f in frames if f["type"] == "job.error")
    assert err["code"] == "DF618"
    assert err["status"] == expected_status
    assert err["trained"] is False
    assert not (out_dir / "output_manifest.json").exists()


def test_verify_rslora_training_output_rejects_invalid_manifests(tmp_path: Path) -> None:
    def _seed(root: Path, *, manifest_extra: dict[str, Any], cfg_extra: dict[str, Any] | None = None) -> None:
        root.mkdir(parents=True, exist_ok=True)
        cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 16, "use_rslora": True, "use_dora": False}
        if cfg_extra:
            cfg.update(cfg_extra)
        cfg_bytes = json.dumps(cfg).encode("utf-8")
        wt_bytes = _valid_safetensors_bytes()
        (root / "adapter_config.json").write_bytes(cfg_bytes)
        (root / "adapter_model.safetensors").write_bytes(wt_bytes)
        manifest = {
            "files": [
                {"rel_path": "adapter_config.json", "sha256": _sha256_bytes(cfg_bytes), "byte_size": len(cfg_bytes)},
                {"rel_path": "adapter_model.safetensors", "sha256": _sha256_bytes(wt_bytes), "byte_size": len(wt_bytes)},
            ],
            **manifest_extra,
        }
        (root / "output_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    d_missing_steps = tmp_path / "missing_steps"
    _seed(d_missing_steps, manifest_extra={})
    with pytest.raises(StudioError, match="steps_completed"):
        verify_rslora_training_output(d_missing_steps)

    d_zero_steps = tmp_path / "zero_steps"
    _seed(d_zero_steps, manifest_extra={"steps_completed": 0})
    with pytest.raises(StudioError, match="steps_completed"):
        verify_rslora_training_output(d_zero_steps)

    d_no_rslora = tmp_path / "no_rslora"
    _seed(d_no_rslora, manifest_extra={"steps_completed": 1}, cfg_extra={"use_rslora": False})
    with pytest.raises(StudioError, match="use_rslora"):
        verify_rslora_training_output(d_no_rslora)

    d_dora = tmp_path / "dora_flag"
    _seed(d_dora, manifest_extra={"steps_completed": 1}, cfg_extra={"use_dora": True})
    with pytest.raises(StudioError, match="use_dora"):
        verify_rslora_training_output(d_dora)
