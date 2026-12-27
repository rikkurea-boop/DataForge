"""Run Eval Lab M3 Scale Sweep + 500-step Spectral-Recovery Refinement on Colab GPU."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_live_colab

from dataforge_workbench.studio.colab import (
    ColabApiClient,
    build_colab_fallback_candidates,
    redact_colab_sensitive_text,
    to_colab_runtime_key,
)
from dataforge_workbench.studio.models import (
    StudioError,
    StudioRunRecord,
    normalize_colab_fallback_order,
    utc_now_iso,
)
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.telemetry import (
    append_telemetry_event,
    bounded_telemetry_events,
    to_jupyter_contents_path,
)

REMOTE_WORK = "/content/wave4_m3_refine"
PACKAGES = [
    "transformers==4.51.3",
    "trl==0.9.6",
    "peft==0.15.2",
    "datasets==3.6.0",
    "accelerate==1.7.0",
    "bitsandbytes==0.51.0",
    "sacrebleu==2.5.1",
    "huggingface-hub>=0.30,<1",
    "pyarrow<21",
]

WORKER = r"""
import gc, hashlib, json, math, os, re, resource, shutil, sys, unicodedata, zipfile
os.environ.update(
    TOKENIZERS_PARALLELISM="false",
    WANDB_DISABLED="true",
    USE_TF="0",
    USE_FLAX="0",
    USE_JAX="0",
    USE_TORCH="1",
    TRANSFORMERS_NO_TF="1",
    TRANSFORMERS_NO_FLAX="1",
    TF_CPP_MIN_LOG_LEVEL="3",
)
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from peft import PeftModel, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import Dataset
from sacrebleu.metrics import CHRF, BLEU
from scipy.stats import binomtest

def emit(stage, **fields):
    print("DATAFORGE_EVENT:" + json.dumps({"stage": stage, **fields}, ensure_ascii=False), flush=True)

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime")

cfg = json.loads(Path("input.json").read_text(encoding="utf-8"))
train, calib, test = [cfg.pop(k) for k in ("train", "calib", "test")]
seed = int(cfg["seed"])
rank = int(cfg["rank"])
alpha = int(cfg["alpha"])

init_dir = Path("M3_init")
if init_dir.exists():
    shutil.rmtree(init_dir)
with zipfile.ZipFile("M3_DataForge_IsoC_Surgery.zip", "r") as zf:
    zf.extractall(init_dir)

base_ref_file = Path("base_snapshot_dir.txt")
if base_ref_file.exists():
    base = Path(base_ref_file.read_text().strip())
else:
    base = Path(snapshot_download(cfg["base"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
    base_ref_file.write_text(str(base))

tok = AutoTokenizer.from_pretrained(base)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id

system = "You are a helpful translation assistant."

def prompt(ja):
    return "Dịch câu sau từ tiếng Nhật sang tiếng Việt. Chỉ trả lời bản dịch.\n" + ja

def prefix(ja):
    return tok.apply_chat_template(
        [dict(role="system", content=system), dict(role="user", content=prompt(ja))],
        tokenize=True,
        add_generation_prompt=True,
    )

def encode(pair):
    ja, vi = pair
    x = prefix(ja)
    y = tok.encode(vi, add_special_tokens=False) + [tok.eos_token_id]
    return dict(input_ids=x + y, labels=[-100] * len(x) + y, attention_mask=[1] * (len(x) + len(y)))

train = [p for p in train if len(encode(p)["input_ids"]) <= 512]
if not train:
    raise ValueError("No training examples fit")
emit("setup_completed", base=str(base), train_n=len(train), calib_n=len(calib), test_n=len(test), gpu=torch.cuda.get_device_name())

use_bf16 = torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

def fresh():
    set_seed(seed)
    return AutoModelForCausalLM.from_pretrained(
        base,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
    )

def release():
    gc.collect()
    torch.cuda.empty_cache()

@torch.inference_mode()
def calib_ppl(model):
    model.eval()
    loss = 0.0
    count = 0
    for _, vi in calib:
        x = torch.tensor([tok.encode(vi, add_special_tokens=False) + [tok.eos_token_id]], device="cuda")
        n = x.shape[1] - 1
        if n <= 0:
            raise ValueError("Empty calibration")
        loss += float(model(input_ids=x, labels=x).loss) * n
        count += n
    return math.exp(loss / count) if math.isfinite(loss) and loss / count < 700 else float("inf")

@torch.inference_mode()
def generate_test(model):
    model.eval()
    tok.padding_side = "left"
    batch_size = int(os.getenv("DF_EVAL_BATCH", "16"))
    gen_cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=128,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    outputs = []
    prompts = [prefix(ja) for ja, _ in test]
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        max_len = max(len(x) for x in batch)
        input_ids = torch.full((len(batch), max_len), tok.pad_token_id, dtype=torch.long, device="cuda")
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device="cuda")
        for row_idx, seq in enumerate(batch):
            pad = max_len - len(seq)
            input_ids[row_idx, pad:] = torch.tensor(seq, dtype=torch.long, device="cuda")
            attention_mask[row_idx, pad:] = 1
        ids = model.generate(input_ids=input_ids, attention_mask=attention_mask, generation_config=gen_cfg)
        for seq_out in ids[:, max_len:]:
            outputs.append(tok.decode(seq_out, skip_special_tokens=True).strip())
    return outputs

def sweep_lora_b_scales(model, scales, label):
    orig_b = {
        name: param.data.detach().clone().cpu()
        for name, param in model.named_parameters()
        if "lora_B" in name
    }
    sweep_points = []
    best_scale = 1.0
    best_ppl = float("inf")
    for s in scales:
        for name, param in model.named_parameters():
            if name in orig_b:
                param.data.copy_(orig_b[name].to(device=param.device, dtype=param.dtype) * float(s))
        ppl = calib_ppl(model)
        sweep_points.append({"scale": float(s), "calib_ppl": ppl})
        emit("sweep_point", arm=label, scale=float(s), ppl=ppl)
        if ppl < best_ppl:
            best_ppl = ppl
            best_scale = float(s)
    for name, param in model.named_parameters():
        if name in orig_b:
            param.data.copy_(orig_b[name].to(device=param.device, dtype=param.dtype) * best_scale)
    del orig_b
    return best_scale, best_ppl, sweep_points

# Stage 1: Eval Lab Scale Sweep on M3_init (zero training)
emit("arm_started", arm="M3_ScaleSweep", arm_index=1)
m3_sweep_model = PeftModel.from_pretrained(fresh(), init_dir)
s1_scales = [0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]
s1_best_scale, s1_ppl, s1_points = sweep_lora_b_scales(m3_sweep_model, s1_scales, "M3_ScaleSweep")
s1_outputs = generate_test(m3_sweep_model)
del m3_sweep_model
release()
s1_chrf = CHRF(word_order=2).corpus_score(s1_outputs, [[vi for _, vi in test]]).score
emit("arm_completed", arm="M3_ScaleSweep", arm_index=1, chrf_pp=round(s1_chrf, 3), ppl=s1_ppl, best_scale=s1_best_scale)

# Stage 2: 500-step Low-LR Spectral-Recovery Polish on M3_init (streams 1-14 ONLY)
emit("arm_started", arm="M3_v2_EvalLab_Surgery", arm_index=2)
class _LiveLogCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            emit("train_step", arm="M3_v2_EvalLab_Surgery", optimizer_steps=int(state.global_step), loss=float(logs["loss"]))

tok.padding_side = "right"
base_for_polish = prepare_model_for_kbit_training(fresh())
base_for_polish.config.use_cache = False
polish_model = PeftModel.from_pretrained(base_for_polish, init_dir, is_trainable=True)
data = Dataset.from_list([encode(p) for p in train])

def collate(rows):
    max_len = max(len(r["input_ids"]) for r in rows)
    pad_id = tok.pad_token_id
    batch_ids, batch_labels, batch_mask = [], [], []
    for r in rows:
        pad_len = max_len - len(r["input_ids"])
        batch_ids.append(r["input_ids"] + [pad_id] * pad_len)
        batch_labels.append(r["labels"] + [-100] * pad_len)
        batch_mask.append(r["attention_mask"] + [0] * pad_len)
    return {
        "input_ids": torch.tensor(batch_ids, dtype=torch.long),
        "labels": torch.tensor(batch_labels, dtype=torch.long),
        "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
    }

train_args = TrainingArguments(
    output_dir="M3_v2_EvalLab_Surgery_ckpt",
    seed=seed,
    max_steps=500,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    optim="adamw_torch",
    bf16=use_bf16,
    fp16=not use_bf16,
    report_to="none",
    logging_steps=50,
    save_strategy="no",
    gradient_checkpointing=True,
)
trainer = SFTTrainer(
    model=polish_model,
    tokenizer=tok,
    train_dataset=data,
    data_collator=collate,
    args=train_args,
    callbacks=[_LiveLogCallback()],
    max_seq_length=512,
    dataset_text_field="input_ids",
    dataset_kwargs={"skip_prepare_dataset": True},
)
res = trainer.train()
emit("arm_trained", arm="M3_v2_EvalLab_Surgery", train_loss=float(getattr(res, "training_loss", 0.0)))
v2_dir = Path("M3_v2_EvalLab_Surgery")
polish_model.save_pretrained(v2_dir, save_embedding_layers=False)
del trainer, polish_model, base_for_polish
release()

# Post-polish Eval Lab scale sweep on 64-item calib
v2_eval_model = PeftModel.from_pretrained(fresh(), v2_dir)
s2_scales = [0.85, 0.95, 1.0, 1.05, 1.15]
s2_best_scale, s2_ppl, s2_points = sweep_lora_b_scales(v2_eval_model, s2_scales, "M3_v2_EvalLab_Surgery")
s2_outputs = generate_test(v2_eval_model)
del v2_eval_model
release()

# Persist final_scale into M3_v2_EvalLab_Surgery/adapter_model.safetensors
adapter_path = v2_dir / "adapter_model.safetensors"
tensors = load_file(str(adapter_path), device="cpu")
if abs(s2_best_scale - 1.0) > 1e-9:
    for k in list(tensors.keys()):
        if ".lora_B." in k:
            tensors[k] = (tensors[k].float() * s2_best_scale).to(tensors[k].dtype)
    save_file(tensors, str(adapter_path), metadata={"format": "pt"})

# CPU down_proj Super-Weight Guard & GGUF tensor rules
def guard(name, b, a, index):
    with safe_open(str(base / index[name]), framework="pt", device="cpu") as f:
        t = f.get_slice(name)
        rows = t.get_shape()[0]
        total = squares = n = 0
        peak = 0.0
        row = col = 0
        for start in range(0, rows, 512):
            w = t[start:min(start + 512, rows)].float()
            total += float(w.sum())
            squares += float((w * w).sum())
            n += w.numel()
            i = int(w.abs().argmax())
            value = float(w.view(-1)[i])
            if abs(value) > abs(peak):
                peak, row, col = value, start + i // w.shape[1], i % w.shape[1]
        if not math.isfinite(squares) or not peak:
            raise ValueError(name)
        mean = total / n
        z = abs(peak - mean) / max(math.sqrt(max(0.0, squares / n - mean**2)), 1e-12)
        ratio = abs(peak) / max(math.sqrt(max(0.0, squares - peak**2) / (n - 1)), 1e-12)
        delta = float(b[row].float() @ a[:, col].float()) * alpha / rank
        return dict(name=name, row=row, col=col, peak=peak, delta=delta, z=z, ratio=ratio, warning=z > 8 or ratio > 100)

index = {}
for file in base.glob("*.safetensors"):
    with safe_open(str(file), framework="pt", device="cpu") as f:
        index.update(dict.fromkeys(f.keys(), file.name))

checks = []
for k in sorted(tensors):
    if ".down_proj." in k and ".lora_A." in k:
        bk = k.replace(".lora_A.", ".lora_B.")
        name = k.removeprefix("base_model.model.").replace(".lora_A.", ".")
        checks.append(guard(name, tensors[bk], tensors[k], index))

rules = Path("m3_v2_gguf_tensor_types.txt")
rules.write_text(
    r".*(attn_output|ffn_down|ffn_down_exps|.*_shexp|o_proj|down_proj|shared_experts?)\.weight$=Q8_0"
    + "\n"
    + r".*\.weight$=Q6_K"
    + "\n",
    encoding="utf-8",
)
dump(
    "m3_v2_surgery_receipt.json",
    {
        "method": "Eval Lab Scale Sweep + 500-step Low-LR Spectral-Recovery Polish + Post-Polish Calib Sweep",
        "rank": rank,
        "alpha": alpha,
        "revision": base.name,
        "stage1_scale_sweep": {"best_scale": s1_best_scale, "best_calib_ppl": s1_ppl, "points": s1_points},
        "stage2_polish": {"max_steps": 500, "learning_rate": 5e-5, "best_scale": s2_best_scale, "best_calib_ppl": s2_ppl, "points": s2_points},
        "guard": checks,
        "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "sha256": {
            str(adapter_path): sha(adapter_path),
            str(v2_dir / "adapter_config.json"): sha(v2_dir / "adapter_config.json"),
            str(rules): sha(rules),
        },
    },
)

s2_chrf = CHRF(word_order=2).corpus_score(s2_outputs, [[vi for _, vi in test]]).score
emit("arm_completed", arm="M3_v2_EvalLab_Surgery", arm_index=2, chrf_pp=round(s2_chrf, 3), ppl=s2_ppl, best_scale=s2_best_scale)

# Stage 3: Statistical Comparison & Packaging
prev_preds = [json.loads(line) for line in Path("predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
if len(prev_preds) != len(test):
    raise ValueError(f"predictions.jsonl length mismatch: {len(prev_preds)} vs {len(test)}")

chrf_metric = CHRF(word_order=2)
bleu_metric = BLEU()
refs = [vi for _, vi in test]

def rubric(h, ref):
    accents = any(c in "đĐ" or unicodedata.combining(c) for c in unicodedata.normalize("NFD", h))
    ratio = len(h) / len(ref)
    return dict(accent=accents, length_ratio=ratio, passed=accents and 0.5 <= ratio <= 2)

def score_outputs(outs):
    return [
        dict(hyp=h, chrf=chrf_metric.sentence_score(h, [r]).score, **rubric(h, r))
        for h, r in zip(outs, refs)
    ]

m0_ppl = 518.3524379679806
known_ppls = {
    "M0_Base": m0_ppl,
    "M1_LLaMAFactory_SFT": 194.93890922725072,
    "M2_DataForge_SFT": 196.50002880798567,
    "M3_DataForge_IsoC_Surgery": 301.62583176936494,
    "M3_ScaleSweep": s1_ppl,
    "M3_v2_EvalLab_Surgery": s2_ppl,
}

arm_outputs = {
    "M0_Base": [row["outputs"]["M0_Base"]["hyp"] for row in prev_preds],
    "M1_LLaMAFactory_SFT": [row["outputs"]["M1_LLaMAFactory_SFT"]["hyp"] for row in prev_preds],
    "M2_DataForge_SFT": [row["outputs"]["M2_DataForge_SFT"]["hyp"] for row in prev_preds],
    "M3_DataForge_IsoC_Surgery": [row["outputs"]["M3_DataForge_IsoC_Surgery"]["hyp"] for row in prev_preds],
    "M3_ScaleSweep": s1_outputs,
    "M3_v2_EvalLab_Surgery": s2_outputs,
}
scored = {name: score_outputs(outs) for name, outs in arm_outputs.items()}

scores = {}
for name, outs in arm_outputs.items():
    ppl = known_ppls[name]
    rel = (ppl - m0_ppl) / m0_ppl
    gate = "PASS" if rel <= 0.03 else "BLOCK"
    scores[name] = {
        "chrf_pp": chrf_metric.corpus_score(outs, [refs]).score,
        "bleu": bleu_metric.corpus_score(outs, [refs]).score,
        "rubric_rate": sum(x["passed"] for x in scored[name]) / len(scored[name]),
        "ppl": ppl,
        "relative_delta_ppl": rel,
        "gate": gate,
    }

def compare(a, b):
    wins = sum(x["passed"] and not y["passed"] for x, y in zip(a, b))
    losses = sum(y["passed"] and not x["passed"] for x, y in zip(a, b))
    diff = np.array([x["chrf"] - y["chrf"] for x, y in zip(a, b)])
    samples = np.random.default_rng(seed).choice(diff, (2000, len(diff))).mean(axis=1)
    return dict(
        wins=wins,
        losses=losses,
        mcnemar_exact_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        mean_sentence_chrf_delta=float(diff.mean()),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
    )

comparisons = {}
for candidate in ("M3_ScaleSweep", "M3_v2_EvalLab_Surgery"):
    for baseline in ("M0_Base", "M1_LLaMAFactory_SFT", "M2_DataForge_SFT", "M3_DataForge_IsoC_Surgery"):
        comparisons[f"{candidate} vs {baseline}"] = compare(scored[candidate], scored[baseline])

with Path("m3_v2_predictions.jsonl").open("w", encoding="utf-8") as f:
    for i, (ja, vi) in enumerate(test):
        row = {
            "ja": ja,
            "vi": vi,
            "outputs": {name: scored[name][i] for name in arm_outputs},
        }
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

v2_gate_pass = scores["M3_v2_EvalLab_Surgery"]["gate"] == "PASS"
beats_m2 = (
    scores["M3_v2_EvalLab_Surgery"]["chrf_pp"] > scores["M2_DataForge_SFT"]["chrf_pp"]
    and scores["M3_v2_EvalLab_Surgery"]["chrf_pp"] > scores["M1_LLaMAFactory_SFT"]["chrf_pp"]
)
verdict = "PASS" if (v2_gate_pass and beats_m2) else ("REVIEW" if v2_gate_pass else "BLOCK")

summary = {
    "base": cfg["base"],
    "revision": base.name,
    "train_n": len(train),
    "calib_n": len(calib),
    "test_n": len(test),
    "gpu": torch.cuda.get_device_name(),
    "stage1_best_scale": s1_best_scale,
    "stage2_best_scale": s2_best_scale,
    "scores": scores,
    "comparisons": comparisons,
    "super_weight_warnings": sum(c["warning"] for c in checks),
    "verdict": verdict,
}
dump("m3_v2_summary.json", summary)

adapter_zip = Path("M3_v2_EvalLab_Surgery.zip")
with zipfile.ZipFile(adapter_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        zf.write(v2_dir / name, name)
    for extra in ("m3_v2_surgery_receipt.json", "m3_v2_gguf_tensor_types.txt"):
        zf.write(extra, extra)

emit(
    "training_completed",
    summary_path=str(Path("m3_v2_summary.json").resolve()),
    adapter_zip_path=str(adapter_zip.resolve()),
    adapter_zip_bytes=adapter_zip.stat().st_size,
    adapter_zip_sha256=sha(adapter_zip),
    verdict=verdict,
    train_loss=s2_ppl,
    train_rows=len(train),
)
"""


def build_remote_launcher_and_pipeline(*, in_colab: bool) -> tuple[str, str]:
    src_root = "/content" if in_colab else "."
    pkgs_json = json.dumps(PACKAGES)

    pipeline_script = f"""
import json, os, subprocess, sys, traceback
from pathlib import Path

os.environ.update(
    TOKENIZERS_PARALLELISM="false",
    WANDB_DISABLED="true",
    PYTHONUNBUFFERED="1",
    USE_TF="0",
    USE_FLAX="0",
    USE_JAX="0",
    USE_TORCH="1",
    TRANSFORMERS_NO_TF="1",
    TRANSFORMERS_NO_FLAX="1",
    TF_CPP_MIN_LOG_LEVEL="3",
)
work = Path({REMOTE_WORK!r})
rc = 0
try:
    pip = [sys.executable, "-m", "pip"]
    subprocess.run(pip + ["install", "--progress-bar", "off", *{pkgs_json}], check=True)
    subprocess.run(
        [sys.executable, "-c", "import transformers, peft, trl, bitsandbytes, sacrebleu; print('IMPORT_SMOKE_OK')"],
        check=True,
    )
    print("DATAFORGE_EVENT:" + json.dumps({{"stage": "pip_done"}}), flush=True)

    res = subprocess.run([sys.executable, "-u", str(work / "worker.py")], cwd=work, check=False)
    if res.returncode != 0:
        print("DATAFORGE_EVENT:" + json.dumps({{"stage": "worker_error", "target": "m3_refine", "exit_code": res.returncode}}), flush=True)
        rc = int(res.returncode)
except BaseException:
    traceback.print_exc()
    rc = 1
finally:
    rc_tmp = work / "pipeline.rc.tmp"
    rc_tmp.write_text(str(rc), encoding="utf-8")
    os.replace(rc_tmp, work / "pipeline.rc")
""".strip()

    launcher_code = f"""
import json, shutil, subprocess, sys
from pathlib import Path

work = Path({REMOTE_WORK!r})
work.mkdir(parents=True, exist_ok=True)
for src_name, dst_name in (
    ("wave4_input.json", "input.json"),
    ("M3_DataForge_IsoC_Surgery.zip", "M3_DataForge_IsoC_Surgery.zip"),
    ("predictions.jsonl", "predictions.jsonl"),
    ("m3_refine_worker.py", "worker.py"),
    ("m3_refine_pipeline.py", "run_pipeline.py"),
):
    src = Path({src_root!r}) / src_name
    if not src.is_file():
        raise FileNotFoundError(f"Missing uploaded file: {{src}}")
    shutil.copyfile(src, work / dst_name)

for stale in ("pipeline.log", "pipeline.rc", "pipeline.rc.tmp"):
    (work / stale).unlink(missing_ok=True)

log_f = (work / "pipeline.log").open("wb")
proc = subprocess.Popen(
    [sys.executable, "-u", str(work / "run_pipeline.py")],
    cwd=work,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
log_f.close()
print("DATAFORGE_EVENT:" + json.dumps({{"stage": "pipeline_launched", "pid": proc.pid}}), flush=True)
""".strip()

    return launcher_code, pipeline_script


def validate_all_code() -> None:
    launcher_code, pipeline_script = build_remote_launcher_and_pipeline(in_colab=True)
    for label, code in (("launcher", launcher_code), ("pipeline", pipeline_script), ("WORKER", WORKER)):
        ast.parse(code)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code)
            tmp_path = Path(tf.name)
        try:
            res = subprocess.run(
                [sys.executable, "-m", "ruff", "check", "--select=F821,F823,E9", str(tmp_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Ruff validation failed for {label}:\n{res.stdout}\n{res.stderr}")
        finally:
            tmp_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Eval Lab M3 Refinement live on Colab GPU")
    parser.add_argument("--workspace", type=Path, default=run_live_colab.DEFAULT_WORKSPACE)
    parser.add_argument("--base-model", default=run_live_colab.DEFAULT_BASE_MODEL)
    parser.add_argument("--spec-id", default=run_live_colab.DEFAULT_SPEC_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    validate_all_code()
    workspace = args.workspace.expanduser().resolve()
    results_dir = Path(__file__).resolve().with_name("results")
    m3_zip = results_dir / "M3_DataForge_IsoC_Surgery.zip"
    preds_jsonl = results_dir / "predictions.jsonl"
    if not m3_zip.is_file() or not preds_jsonl.is_file():
        raise FileNotFoundError(f"Missing Wave 4 baseline artifacts in {results_dir}")

    payload, split_stats = run_live_colab.prepare_wave4_payload(workspace, base_model=args.base_model, seed=args.seed)
    svc = StudioService(workspace)
    status = svc.colab_status()
    if not status.get("oauth_ready"):
        raise RuntimeError(f"Google Colab OAuth is not ready in {workspace}.")

    cfg = svc.get_config()
    token = svc.token_store.ensure_fresh_access_token(client_id=cfg.client_id)
    client = ColabApiClient(token)
    stale = client.list_runtimes()
    specs = client.list_runtime_specs()
    candidates = build_colab_fallback_candidates(
        args.spec_id,
        fallback_order=normalize_colab_fallback_order(run_live_colab.DEFAULT_FALLBACK_ORDER),
        eligible_specs=specs,
    )

    print(json.dumps({
        "dry_run": args.dry_run,
        "workspace": str(workspace),
        "base_model": args.base_model,
        "split_stats": split_stats,
        "candidates": candidates,
        "active_runtimes": len(stale),
    }, indent=2))
    if args.dry_run:
        return 0
    if stale:
        raise RuntimeError(f"Refusing to start while {len(stale)} Colab runtime(s) are already active.")

    run_id = f"ft-m3refine-{uuid4().hex[:12]}"
    created_at = utc_now_iso()
    run_dir = svc.studio_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    input_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")

    live_events: list[dict[str, Any]] = []
    last_notify_t = 0.0
    resolved_spec = args.spec_id
    runtime_name = ""
    artifacts: dict[str, str] = {}
    latest_summary: dict[str, Any] = {
        "epochs": 1,
        "max_steps": 500,
        "lora_r": 16,
        "learning_rate": 5e-5,
        "record_count": len(payload["train"]),
        "m3_evallab_refinement": True,
        "candidates": candidates,
    }

    def save_and_notify(
        run_status: str,
        *,
        summary_msg: str,
        phase: str = "started",
        force_notify: bool = False,
        error: str | None = None,
        gpu_auto_shutdown: bool = False,
    ) -> None:
        nonlocal last_notify_t
        merged_summary = dict(latest_summary)
        merged_summary["gpu_auto_shutdown"] = gpu_auto_shutdown
        for ev in reversed(live_events):
            if ev.get("stage") == "train_step" and isinstance(ev.get("loss"), (int, float)):
                merged_summary["train_loss"] = ev["loss"]
                break
        rec = StudioRunRecord(
            run_id=run_id,
            kind="finetune",
            status=run_status,
            execution_mode="colab_api",
            base_model=args.base_model,
            runtime_spec=resolved_spec,
            created_at=created_at,
            updated_at=utc_now_iso(),
            config_summary=merged_summary,
            artifacts=dict(artifacts),
            events=tuple(bounded_telemetry_events(live_events)),
            error=error,
        )
        svc._save_run(rec)
        now = time.monotonic()
        if force_notify or (now - last_notify_t) >= 2.0:
            last_notify_t = now
            run_live_colab._push_live_notify(
                "studio.finetune.launch",
                route="studio",
                scopes=["studio", "eval"],
                phase=phase,
                summary=summary_msg,
                actor="m3-evallab-colab",
            )

    def on_event(ev: dict[str, Any]) -> None:
        append_telemetry_event(live_events, ev)
        stage = str(ev.get("stage") or "event")
        print(f"[EVENT] {json.dumps(ev, ensure_ascii=False)}", flush=True)
        save_and_notify(
            "running_training",
            summary_msg=f"Eval Lab M3 {stage} ({resolved_spec})",
            force_notify=stage in {"setup_completed", "arm_started", "arm_trained", "arm_completed", "training_completed"},
        )

    save_and_notify("allocating_gpu", summary_msg=f"Allocating Colab GPU ({candidates[0]})", force_notify=True)
    try:
        runtime = client.create_runtime(
            to_colab_runtime_key(candidates[0]),
            fallback_specs=[to_colab_runtime_key(c) for c in candidates[1:]],
        )
        runtime_name = str(runtime.get("name") or "")
        resolved_spec = str(runtime.get("_resolved_spec_id") or candidates[0])
        latest_summary["resolved_runtime_spec"] = resolved_spec
        connection_info = runtime.get("connectionInfo")
        if not isinstance(connection_info, Mapping):
            raise TypeError("Colab runtime missing connectionInfo")
        base_url = str(connection_info.get("url") or connection_info.get("baseUrl") or "").lower()
        in_colab = "colab.dev" in base_url or "colab" in (urlparse(base_url).hostname or "").lower()

        launcher_code, pipeline_script = build_remote_launcher_and_pipeline(in_colab=in_colab)
        save_and_notify("uploading_dataset", summary_msg=f"Uploading M3 + dataset to {resolved_spec}", force_notify=True)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("wave4_input.json", in_colab=in_colab), input_bytes)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("M3_DataForge_IsoC_Surgery.zip", in_colab=in_colab), m3_zip)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("predictions.jsonl", in_colab=in_colab), preds_jsonl)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("m3_refine_worker.py", in_colab=in_colab), WORKER.encode("utf-8"))
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("m3_refine_pipeline.py", in_colab=in_colab), pipeline_script.encode("utf-8"))

        save_and_notify("running_training", summary_msg=f"Running Eval Lab M3 Refinement on {resolved_spec}", force_notify=True)
        client.execute_code_on_jupyter(
            connection_info,
            launcher_code,
            job_tag=f"{run_id}_launch",
            timeout_s=120.0,
            on_event=on_event,
        )

        log_jpath = to_jupyter_contents_path(f"{REMOTE_WORK}/pipeline.log", in_colab=in_colab)
        rc_jpath = to_jupyter_contents_path(f"{REMOTE_WORK}/pipeline.rc", in_colab=in_colab)
        local_log = run_dir / "pipeline.log"
        local_rc = run_dir / "pipeline.rc"
        seen_lines = 0
        dl_failures = 0
        last_refresh_t = time.monotonic()
        last_heartbeat_t = time.monotonic()
        poll_deadline = time.monotonic() + 3600.0
        rc_value: int | None = None

        def refresh_connection_info() -> None:
            nonlocal connection_info
            run_live_colab._refresh_client_token(svc, client, cfg.client_id)
            for rt in client.list_runtimes():
                if rt.get("name") == runtime_name and isinstance(rt.get("connectionInfo"), Mapping):
                    connection_info = rt["connectionInfo"]
                    break

        def drain_log() -> list[str]:
            nonlocal seen_lines
            if not local_log.is_file():
                return []
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            new_lines = lines[seen_lines:]
            seen_lines = len(lines)
            for raw_line in new_lines:
                if raw_line.startswith("DATAFORGE_EVENT:"):
                    try:
                        ev = json.loads(raw_line.split("DATAFORGE_EVENT:", 1)[1])
                        if isinstance(ev, dict):
                            on_event(ev)
                    except json.JSONDecodeError:
                        print(raw_line, flush=True)
                elif raw_line.strip() and "\r" not in raw_line:
                    print(raw_line, flush=True)
            return lines

        while time.monotonic() < poll_deadline:
            time.sleep(10.0)
            now = time.monotonic()
            if (now - last_refresh_t) >= 600.0:
                refresh_connection_info()
                last_refresh_t = now
            if (now - last_heartbeat_t) >= 480.0:
                try:
                    client.execute_code_on_jupyter(
                        connection_info,
                        "print('HEARTBEAT', flush=True)",
                        job_tag=f"{run_id}_hb",
                        timeout_s=60.0,
                    )
                except StudioError:
                    pass
                last_heartbeat_t = now
            try:
                client.download_file_to_path(connection_info, log_jpath, local_log, allow_contents_fallback=True)
                dl_failures = 0
                drain_log()
            except StudioError as exc:
                dl_failures += 1
                print(f"[POLL WARN {dl_failures}/5] {redact_colab_sensitive_text(str(exc))}", flush=True)
                try:
                    refresh_connection_info()
                except Exception as refresh_exc:  # noqa: BLE001
                    print(f"[REFRESH WARN] {redact_colab_sensitive_text(str(refresh_exc))}", flush=True)
                if dl_failures >= 5:
                    raise RuntimeError("Lost contact with Colab pipeline.log 5 consecutive times") from exc
                continue
            try:
                client.download_file_to_path(connection_info, rc_jpath, local_rc, allow_contents_fallback=True)
            except StudioError:
                continue
            rc_value = int(local_rc.read_text(encoding="utf-8").strip())
            break

        if rc_value is None:
            raise TimeoutError("Eval Lab M3 refinement exceeded 3600s timeout")

        try:
            client.download_file_to_path(connection_info, log_jpath, local_log, allow_contents_fallback=True)
        except StudioError:
            pass
        all_lines = drain_log()
        if rc_value != 0:
            tail_60 = "\n".join(all_lines[-60:])
            print(f"\n=== REMOTE PIPELINE TAIL (exit {rc_value}) ===\n{tail_60}", flush=True)
            raise RuntimeError(f"Eval Lab M3 refinement failed with exit {rc_value}:\n{tail_60}")

        save_and_notify("downloading_adapter", summary_msg="Downloading M3 v2 Eval Lab Pack", force_notify=True)
        run_live_colab._refresh_client_token(svc, client, cfg.client_id)
        remote_outputs = [
            "m3_v2_summary.json",
            "m3_v2_predictions.jsonl",
            "m3_v2_surgery_receipt.json",
            "m3_v2_gguf_tensor_types.txt",
            "M3_v2_EvalLab_Surgery.zip",
        ]
        for fname in remote_outputs:
            remote_p = f"{REMOTE_WORK}/{fname}"
            jpath = to_jupyter_contents_path(remote_p, in_colab=in_colab)
            dest = run_dir / fname
            dl = client.download_file_to_path(connection_info, jpath, dest, allow_contents_fallback=True)
            print(f"Downloaded {fname}: {dl['size_bytes']} bytes ({dl['transfer_mode']})", flush=True)
            if not fname.endswith(".zip"):
                text = dest.read_text(encoding="utf-8", errors="ignore")
                if run_live_colab.SECRET_LEAK_RE.search(text):
                    raise RuntimeError(f"Secret pattern detected in downloaded {fname}")
            (results_dir / fname).write_bytes(dest.read_bytes())

        artifacts["training_summary_path"] = str(run_dir / "m3_v2_summary.json")
        artifacts["adapter_zip_path"] = str(run_dir / "M3_v2_EvalLab_Surgery.zip")
        summary_data = json.loads((run_dir / "m3_v2_summary.json").read_text(encoding="utf-8"))
        latest_summary["wave4_verdict"] = summary_data.get("verdict")
        latest_summary["wave4_scores"] = summary_data.get("scores")
        save_and_notify(
            "completed",
            phase="completed",
            summary_msg=f"M3 v2 Eval Lab complete: {summary_data.get('verdict')}",
            force_notify=True,
            gpu_auto_shutdown=True,
        )
        print(json.dumps({
            "run_id": run_id,
            "run_dir": str(run_dir),
            "verdict": summary_data.get("verdict"),
            "scores": summary_data.get("scores"),
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        clean_err = redact_colab_sensitive_text(str(exc))
        save_and_notify("failed", phase="failed", summary_msg=f"M3 v2 failed: {clean_err[:100]}", force_notify=True, error=clean_err)
        raise
    finally:
        if runtime_name:
            try:
                run_live_colab._refresh_client_token(svc, client, cfg.client_id)
                client.delete_runtime(runtime_name)
                time.sleep(2.0)
                remaining = client.list_runtimes()
                if any(r.get("name") == runtime_name for r in remaining):
                    client.delete_runtime(runtime_name)
                    time.sleep(2.0)
                    remaining = client.list_runtimes()
                print(f"Runtime cleanup complete. Active runtimes: {len(remaining)}", flush=True)
            except Exception as cleanup_exc:  # noqa: BLE001
                print(f"WARNING during runtime cleanup: {redact_colab_sensitive_text(str(cleanup_exc))}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
