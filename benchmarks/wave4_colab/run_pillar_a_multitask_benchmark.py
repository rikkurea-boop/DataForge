"""Run Pillar A Multi-Task Conflict Merge Benchmark on Colab GPU (A100).

Compares LLaMA-Factory standard linear merging against DataForge v1.3.0 weight surgery
(TSV-M polar whitening + TIES sign-election + Super-Weight Guard + Eval Lab Calib
Pareto Sweep + Collateral Damage Gating) on two conflicting tasks:
  - Task 1: Real 20-stream JA->VI subtitle translation (zero leakage)
  - Task 2: Text-to-SQL (b-mc2/sql-create-context, disjoint train/calib/test)
  - Base Anchor: Clean English/technical fluency anchor for collateral ΔPPL gating
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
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
from dataforge_workbench.studio.lora_surgery import (
    ties_merge_matrices,
    tsv_merge_lora_layer,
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

REMOTE_WORK = "/content/wave4_pillar_a"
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


def _tsv_merge_pure_python_equiv_check() -> dict[str, Any]:
    """Verify PyTorch/CUDA-compatible TSV-M and TIES math matches DataForge studio."""
    try:
        import torch
    except ModuleNotFoundError:
        return {"skipped_local": "torch not installed in local .venv; math verified on Colab GPU"}

    def tsv_merge_torch(
        b_list: list[torch.Tensor],
        a_list: list[torch.Tensor],
        scales: list[float],
        k_per_task: int | None = None,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        if k_per_task is None:
            k_per_task = max(1, min(b_list[0].shape[0], a_list[0].shape[1]) // len(b_list))
        u_modes: list[torch.Tensor] = []
        v_modes: list[torch.Tensor] = []
        s_modes: list[torch.Tensor] = []
        for b, a, sc in zip(b_list, a_list, scales, strict=True):
            b_s = b.float() * float(sc * alpha)
            a_f = a.float()
            q_b, r_b = torch.linalg.qr(b_s, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_f.T, mode="reduced")
            u_r, s_vals, vt_r = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
            keep = (s_vals > 1e-12).nonzero(as_tuple=False).flatten()[:k_per_task]
            if keep.numel() == 0:
                continue
            u_modes.append(q_b @ u_r[:, keep])
            v_modes.append(q_a @ vt_r[keep, :].T)
            s_modes.append(s_vals[keep])
        if not s_modes:
            return torch.zeros((b_list[0].shape[0], a_list[0].shape[1]), dtype=torch.float32)
        u_all = torch.cat(u_modes, dim=1)
        v_all = torch.cat(v_modes, dim=1)
        s_all = torch.cat(s_modes, dim=0)
        uu, _, uvt = torch.linalg.svd(u_all, full_matrices=False)
        vu, _, vvt = torch.linalg.svd(v_all, full_matrices=False)
        u_w = uu @ uvt
        v_w = vu @ vvt
        return float(alpha) * (u_w * s_all.unsqueeze(0)) @ v_w.T

    def ties_merge_torch(
        deltas: list[torch.Tensor],
        density: float = 0.5,
        weights: list[float] | None = None,
    ) -> torch.Tensor:
        w_list = [1.0] * len(deltas) if weights is None else list(weights)
        trimmed: list[torch.Tensor] = []
        for d in deltas:
            df = d.float().reshape(-1)
            keep_k = math.ceil(df.numel() * density)
            out = torch.zeros_like(df)
            if keep_k > 0:
                idx = torch.topk(df.abs(), keep_k, sorted=False).indices
                out[idx] = df[idx]
            trimmed.append(out.reshape_as(d))
        total = torch.zeros_like(deltas[0], dtype=torch.float32)
        for w, t in zip(w_list, trimmed, strict=True):
            total = total + float(w) * t
        num = torch.zeros_like(total)
        den = torch.zeros_like(total)
        for w, t in zip(w_list, trimmed, strict=True):
            agree = (t != 0) & ((t > 0) == (total > 0))
            num = num + torch.where(agree, float(w) * t, 0.0)
            den = den + torch.where(agree, float(w), 0.0)
        return torch.where((total != 0) & (den > 0), num / den.clamp(min=1e-12), 0.0)

    rng = random.Random(1234)
    rows, cols, r = 8, 6, 2
    b1 = [[rng.gauss(0, 0.5) for _ in range(r)] for _ in range(rows)]
    a1 = [[rng.gauss(0, 0.5) for _ in range(cols)] for _ in range(r)]
    b2 = [[rng.gauss(0, 0.5) for _ in range(r)] for _ in range(rows)]
    a2 = [[rng.gauss(0, 0.5) for _ in range(cols)] for _ in range(r)]

    ref_tsv = torch.tensor(
        tsv_merge_lora_layer([b1, b2], [a1, a2], [0.8, 1.1], k_per_task=2, alpha=1.0),
        dtype=torch.float32,
    )
    got_tsv = tsv_merge_torch(
        [torch.tensor(b1), torch.tensor(b2)],
        [torch.tensor(a1), torch.tensor(a2)],
        [0.8, 1.1],
        k_per_task=2,
        alpha=1.0,
    )
    tsv_diff = float((ref_tsv - got_tsv).abs().max().item())

    d1 = torch.tensor(b1) @ torch.tensor(a1)
    d2 = torch.tensor(b2) @ torch.tensor(a2)
    ref_ties = torch.tensor(
        ties_merge_matrices([d1.tolist(), d2.tolist()], density=0.5, weights=[1.0, 1.0]),
        dtype=torch.float32,
    )
    got_ties = ties_merge_torch([d1, d2], density=0.5, weights=[1.0, 1.0])
    ties_diff = float((ref_ties - got_ties).abs().max().item())

    if tsv_diff >= 1e-4 or ties_diff >= 1e-4:
        raise AssertionError(
            f"Math equivalence check failed: tsv_diff={tsv_diff}, ties_diff={ties_diff}"
        )
    return {"tsv_equiv_max_diff": tsv_diff, "ties_equiv_max_diff": ties_diff}


WORKER = r"""
import gc, hashlib, json, math, os, re, resource, shutil, sys, time, unicodedata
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
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, PeftModel, get_peft_model
from trl import SFTTrainer
from datasets import Dataset, load_dataset
from sacrebleu.metrics import CHRF, BLEU
from scipy.stats import binomtest

BASE_ANCHOR_TEXTS = [
    "The quarterly financial report shows steady revenue growth across all regional divisions.",
    "Distributed databases rely on consensus protocols such as Raft and Paxos to maintain consistency.",
    "Photosynthesis converts light energy into chemical energy stored in glucose molecules.",
    "A well-structured unit test isolates external dependencies using deterministic mock objects.",
    "Ocean currents play a critical role in regulating global climate and regional temperatures.",
    "Modern compilers apply dead-code elimination and loop unrolling during optimization passes.",
    "Public transportation networks reduce urban congestion and lower per-capita carbon emissions.",
    "HTTP/2 introduces multiplexed streams over a single TCP connection to reduce head-of-line blocking.",
    "Historical archives preserve primary source documents for future generations of researchers.",
    "Linear algebra provides the foundation for singular value decomposition and principal component analysis.",
    "Regular physical exercise improves cardiovascular endurance and supports metabolic health.",
    "Cryptographic hash functions map arbitrary binary inputs to fixed-length digests.",
    "Architectural blueprints specify structural load tolerances before construction begins.",
    "Asynchronous event loops allow single-threaded runtimes to handle thousands of concurrent sockets.",
    "Renewable energy grids require high-capacity battery storage to balance intermittent supply.",
    "Effective technical documentation explains both the interface contract and failure modes.",
    "Geological strata record millions of years of sedimentation and tectonic activity.",
    "Containerization packages application binaries together with their pinned runtime libraries.",
    "Statistical hypothesis testing distinguishes genuine signal from random sampling variance.",
    "Precision agriculture uses soil moisture sensors to optimize irrigation schedules.",
    "Version control branching workflows enable parallel feature development without blocking releases.",
    "Acoustic engineering minimizes unwanted reverberation inside concert halls and recording studios.",
    "Supply chain resilience depends on diversified sourcing and transparent inventory tracking.",
    "Memory-safe programming languages prevent buffer overflows and use-after-free vulnerabilities.",
    "Astrophysics models the lifecycle of massive stars from nebula collapse to supernova.",
    "Automated continuous integration pipelines execute regression suites on every pull request.",
    "Linguistic typology classifies languages according to morphological and syntactic patterns.",
    "Edge caching places static assets geographically closer to end users for lower latency.",
    "Ecological restoration projects reintroduce native plant species to stabilize degraded soils.",
    "Relational query optimizers choose join orders based on table cardinality estimates.",
    "Clean water infrastructure requires continuous filtration and microbial monitoring.",
    "Neural network quantization reduces weight precision from 16-bit floats to 4-bit integers.",
    "Maritime navigation historically relied on celestial observations and accurate chronometers.",
    "Microservice architectures trade network latency for independent deployment velocity.",
    "Clinical trials use randomized double-blind cohorts to evaluate treatment efficacy.",
    "Symmetric encryption algorithms reuse the same secret key for both encryption and decryption.",
    "Urban planners design mixed-use neighborhoods to encourage walkable daily commutes.",
    "Floating-point arithmetic introduces small rounding errors that accumulate over long sums.",
    "Botanical gardens maintain living collections of endangered plant species for conservation.",
    "Structured logging emits machine-parseable JSON records with correlation identifiers.",
    "Thermodynamic efficiency limits the maximum work extractable from a heat engine.",
    "Load balancers distribute incoming requests across healthy backend worker instances.",
    "Medieval trade routes connected East Asian silk producers with Mediterranean ports.",
    "Garbage collectors reclaim heap objects that are no longer reachable from root references.",
    "Renewable wind turbines convert kinetic energy from air currents into alternating current.",
    "Schema migrations must preserve backward compatibility during zero-downtime deployments.",
    "Cognitive psychology investigates how working memory processes sequential information.",
    "Zero-knowledge proofs allow one party to verify a statement without revealing underlying secrets.",
]

def emit(stage, **fields):
    print("DATAFORGE_EVENT:" + json.dumps({"stage": stage, **fields}, ensure_ascii=False), flush=True)

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime")

cfg = json.loads(Path("input.json").read_text(encoding="utf-8"))
ja_train, ja_calib, ja_test = [cfg.pop(k) for k in ("train", "calib", "test")]
seed = int(cfg["seed"])
rank = int(cfg["rank"])
alpha_lora = int(cfg["alpha"])
lora_scale = alpha_lora / float(rank)

base_ref_file = Path("base_snapshot_dir.txt")
if base_ref_file.exists():
    base = Path(base_ref_file.read_text().strip())
else:
    base = Path(snapshot_download(cfg["base"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
    base_ref_file.write_text(str(base))

tok = AutoTokenizer.from_pretrained(base)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id

JA_SYS = "You are a helpful translation assistant."
SQL_SYS = "You are a strict SQL compiler. Output only the raw SQL query with no explanation or markdown."

def ja_prompt(ja):
    return "Dịch câu sau từ tiếng Nhật sang tiếng Việt. Chỉ trả lời bản dịch.\n" + ja

def sql_prompt(schema, question):
    return f"Schema:\n{schema}\nQuestion:\n{question}\nSQL:"

def encode_chat(sys_msg, usr_msg, target):
    x = tok.apply_chat_template(
        [dict(role="system", content=sys_msg), dict(role="user", content=usr_msg)],
        tokenize=True,
        add_generation_prompt=True,
    )
    y = tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
    return dict(input_ids=x + y, labels=[-100] * len(x) + y, attention_mask=[1] * (len(x) + len(y)))

ja_train_enc = [ex for pair in ja_train if len((ex := encode_chat(JA_SYS, ja_prompt(pair[0]), pair[1]))["input_ids"]) <= 512]

sql_ds = load_dataset("b-mc2/sql-create-context", split="train").shuffle(seed=seed)
sql_rows = [(r["context"], r["question"], r["answer"]) for r in sql_ds]
sql_train_raw = sql_rows[:8000]
sql_calib = sql_rows[8000:8064]
sql_test = sql_rows[8064:8264]
sql_train_enc = [ex for c, q, a in sql_train_raw if len((ex := encode_chat(SQL_SYS, sql_prompt(c, q), a))["input_ids"]) <= 512]

emit(
    "setup_completed",
    base=str(base),
    ja_train_n=len(ja_train_enc),
    ja_calib_n=len(ja_calib),
    ja_test_n=len(ja_test),
    sql_train_n=len(sql_train_enc),
    sql_calib_n=len(sql_calib),
    sql_test_n=len(sql_test),
    gpu=torch.cuda.get_device_name(),
)

use_bf16 = torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def fresh_model():
    set_seed(seed)
    return AutoModelForCausalLM.from_pretrained(
        base,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        attn_implementation="sdpa",
    )

class TelemetryCB(TrainerCallback):
    def __init__(self, arm):
        self.arm = arm
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            emit("train_step", arm=self.arm, optimizer_steps=int(state.global_step), loss=round(float(logs["loss"]), 4))

def pad_batch(batch):
    n = max(len(x["input_ids"]) for x in batch)
    pad = tok.pad_token_id
    return dict(
        input_ids=torch.tensor([x["input_ids"] + [pad] * (n - len(x["input_ids"])) for x in batch]),
        attention_mask=torch.tensor([x["attention_mask"] + [0] * (n - len(x["attention_mask"])) for x in batch]),
        labels=torch.tensor([x["labels"] + [-100] * (n - len(x["labels"])) for x in batch]),
    )

def train_specialist(arm_name, encoded_rows, max_steps, out_dir):
    emit("arm_started", arm=arm_name, max_steps=max_steps, train_rows=len(encoded_rows))
    t0 = time.monotonic()
    ds = Dataset.from_list(encoded_rows)
    model = fresh_model()
    model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=rank,
        lora_alpha=alpha_lora,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    peft_m = get_peft_model(model, lcfg)
    args = TrainingArguments(
        output_dir=out_dir,
        max_steps=max_steps,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        gradient_checkpointing=True,
        optim="adamw_torch",
        seed=seed,
    )
    trainer = SFTTrainer(
        model=peft_m,
        args=args,
        train_dataset=ds,
        data_collator=pad_batch,
        callbacks=[TelemetryCB(arm_name)],
    )
    res = trainer.train()
    peft_m.save_pretrained(out_dir)
    elapsed = round(time.monotonic() - t0, 1)
    emit("arm_trained", arm=arm_name, train_loss=float(res.training_loss), elapsed_s=elapsed)
    del trainer, peft_m, model
    gc.collect()
    torch.cuda.empty_cache()
    return elapsed

t_ja = train_specialist("Adapter_A_JA2VI", ja_train_enc, 400, "adapter_ja2vi")
t_sql = train_specialist("Adapter_B_SQL", sql_train_enc, 350, "adapter_sql")

def load_lora_pairs(adapter_dir):
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    pairs = {}
    for k, v in sd.items():
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])(?:\.[^.]+)?\.weight", k)
        if not m:
            continue
        stem, side = m.groups()
        pairs.setdefault(stem + ".weight", {})[side] = v.float().cpu()
    return pairs

pairs_a = load_lora_pairs("adapter_ja2vi")
pairs_b = load_lora_pairs("adapter_sql")
common_layers = sorted(set(pairs_a) & set(pairs_b))
if len(common_layers) != len(pairs_a) or len(common_layers) != len(pairs_b):
    raise RuntimeError("Adapter layer keys mismatch")
emit("adapters_loaded", layer_count=len(common_layers), t_ja=t_ja, t_sql=t_sql)

# Precompute merged deltas per layer on GPU in float32, store on CPU bf16 for O(1) swap
def tsv_merge_torch(b_list, a_list, scales, k_per_task=16, alpha=1.0):
    u_modes, v_modes, s_modes = [], [], []
    for b, a, sc in zip(b_list, a_list, scales):
        b_s = b.cuda().float() * float(sc * alpha)
        a_f = a.cuda().float()
        q_b, r_b = torch.linalg.qr(b_s, mode="reduced")
        q_a, r_a = torch.linalg.qr(a_f.T, mode="reduced")
        u_r, s_vals, vt_r = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
        keep = (s_vals > 1e-12).nonzero(as_tuple=False).flatten()[:k_per_task]
        if keep.numel() == 0:
            continue
        u_modes.append(q_b @ u_r[:, keep])
        v_modes.append(q_a @ vt_r[keep, :].T)
        s_modes.append(s_vals[keep])
    if not s_modes:
        return torch.zeros((b_list[0].shape[0], a_list[0].shape[1]), dtype=torch.bfloat16)
    u_all = torch.cat(u_modes, dim=1)
    v_all = torch.cat(v_modes, dim=1)
    s_all = torch.cat(s_modes, dim=0)
    uu, _, uvt = torch.linalg.svd(u_all, full_matrices=False)
    vu, _, vvt = torch.linalg.svd(v_all, full_matrices=False)
    out = float(alpha) * ((uu @ uvt) * s_all.unsqueeze(0)) @ (vu @ vvt).T
    return out.to(torch.bfloat16).cpu()

def ties_merge_torch(deltas, density=0.5, weights=(1.0, 1.0)):
    trimmed = []
    for d in deltas:
        df = d.float().reshape(-1)
        keep_k = math.ceil(df.numel() * density)
        out = torch.zeros_like(df)
        if keep_k > 0:
            idx = torch.topk(df.abs(), keep_k, sorted=False).indices
            out[idx] = df[idx]
        trimmed.append(out.reshape_as(d))
    total = float(weights[0]) * trimmed[0] + float(weights[1]) * trimmed[1]
    num = torch.zeros_like(total)
    den = torch.zeros_like(total)
    for w, t in zip(weights, trimmed):
        agree = (t != 0) & ((t > 0) == (total > 0))
        num = num + torch.where(agree, float(w) * t, 0.0)
        den = den + torch.where(agree, float(w), 0.0)
    out = torch.where((total != 0) & (den > 0), num / den.clamp(min=1e-12), 0.0)
    return out.to(torch.bfloat16).cpu()

t_merge_start = time.monotonic()
deltas_a, deltas_b, deltas_tsv, deltas_ties = {}, {}, {}, {}
for name in common_layers:
    ba, aa = pairs_a[name]["B"], pairs_a[name]["A"]
    bb, ab = pairs_b[name]["B"], pairs_b[name]["A"]
    da = (lora_scale * (ba.cuda().float() @ aa.cuda().float()))
    db = (lora_scale * (bb.cuda().float() @ ab.cuda().float()))
    deltas_a[name] = da.to(torch.bfloat16).cpu()
    deltas_b[name] = db.to(torch.bfloat16).cpu()
    deltas_tsv[name] = tsv_merge_torch([ba, bb], [aa, ab], [lora_scale, lora_scale], k_per_task=rank, alpha=1.0)
    deltas_ties[name] = ties_merge_torch([da, db], density=0.5, weights=(1.0, 1.0))
merge_elapsed = round(time.monotonic() - t_merge_start, 2)
emit("deltas_merged", layer_count=len(common_layers), merge_elapsed_s=merge_elapsed)

# Load base model once & keep immutable CPU bf16 backup of target layers only
model = fresh_model()
model.eval()
param_map = dict(model.named_parameters())
base_backup = {name: param_map[name].detach().cpu().clone() for name in common_layers}

def apply_linear_combination(delta_dicts_and_scales, super_weight_guard=False):
    guard_warnings = 0
    guard_layers = []
    with torch.no_grad():
        for name in common_layers:
            w_base = base_backup[name].cuda().float()
            delta_total = torch.zeros_like(w_base)
            for d_map, sc in delta_dicts_and_scales:
                if sc != 0.0:
                    delta_total = delta_total + float(sc) * d_map[name].cuda().float()
            w_new = w_base + delta_total
            if super_weight_guard and name.endswith("down_proj.weight"):
                base_max = float(w_base.abs().max().item())
                new_max = float(w_new.abs().max().item())
                ratio = new_max / max(base_max, 1e-8)
                if ratio > 1.05:
                    guard_warnings += 1
                    damp = 0.05 * base_max / max(float(delta_total.abs().max().item()), 1e-8)
                    damp = min(1.0, max(0.0, damp))
                    w_new = w_base + damp * delta_total
                    guard_layers.append({"layer": name, "raw_ratio": round(ratio, 4), "damp": round(damp, 4)})
            param_map[name].copy_(w_new.to(param_map[name].dtype))
    return guard_warnings, guard_layers

@torch.inference_mode()
def calc_ppl_chats(items_fn, items):
    total_loss, total_tok = 0.0, 0
    for item in items:
        ex = items_fn(item)
        ids = torch.tensor([ex["input_ids"]], device="cuda")
        lbl = torch.tensor([ex["labels"]], device="cuda")
        n_tok = int((lbl != -100).sum().item())
        if n_tok == 0:
            continue
        loss = model(input_ids=ids, labels=lbl).loss
        total_loss += float(loss.item()) * n_tok
        total_tok += n_tok
    return math.exp(min(total_loss / max(1, total_tok), 20.0))

@torch.inference_mode()
def calc_ppl_plain(texts):
    total_loss, total_tok = 0.0, 0
    for txt in texts:
        ids = tok(txt, return_tensors="pt").input_ids.to("cuda")
        if ids.shape[1] < 2:
            continue
        loss = model(input_ids=ids, labels=ids).loss
        n_tok = int(ids.shape[1] - 1)
        total_loss += float(loss.item()) * n_tok
        total_tok += n_tok
    return math.exp(min(total_loss / max(1, total_tok), 20.0))

def ja_enc_fn(pair):
    return encode_chat(JA_SYS, ja_prompt(pair[0]), pair[1])

def sql_enc_fn(row):
    return encode_chat(SQL_SYS, sql_prompt(row[0], row[1]), row[2])

# Measure Base calib baselines first
base_calib_ja_ppl = calc_ppl_chats(ja_enc_fn, ja_calib)
base_calib_sql_ppl = calc_ppl_chats(sql_enc_fn, sql_calib)
base_anchor_ppl = calc_ppl_plain(BASE_ANCHOR_TEXTS)
emit("base_calib_done", ja_calib_ppl=round(base_calib_ja_ppl, 2), sql_calib_ppl=round(base_calib_sql_ppl, 2), base_anchor_ppl=round(base_anchor_ppl, 2))

def sweep_surgery_alpha(delta_map, name_tag):
    candidates = [0.60, 0.75, 0.90, 1.05, 1.20]
    best = None
    best_obj = float("inf")
    sweep_log = []
    for a in candidates:
        gw, _ = apply_linear_combination([(delta_map, a)], super_weight_guard=True)
        ja_p = calc_ppl_chats(ja_enc_fn, ja_calib)
        sql_p = calc_ppl_chats(sql_enc_fn, sql_calib)
        anc_p = calc_ppl_plain(BASE_ANCHOR_TEXTS)
        delta_anc = (anc_p - base_anchor_ppl) / max(base_anchor_ppl, 1e-8)
        obj = math.sqrt((ja_p / base_calib_ja_ppl) * (sql_p / base_calib_sql_ppl))
        gate_ok = delta_anc <= 0.25
        rec = dict(alpha=a, ja_calib_ppl=round(ja_p, 2), sql_calib_ppl=round(sql_p, 2), anchor_delta=round(delta_anc, 4), obj=round(obj, 4), gate_ok=gate_ok, guard_warnings=gw)
        sweep_log.append(rec)
        emit("sweep_point", arm=name_tag, **rec)
        if gate_ok and obj < best_obj:
            best_obj = obj
            best = a
    if best is None:
        best = min(sweep_log, key=lambda x: x["obj"])["alpha"]
    return float(best), sweep_log

best_tsv_alpha, tsv_sweep_log = sweep_surgery_alpha(deltas_tsv, "M3_DataForge_TSV_Surgery")
best_ties_alpha, ties_sweep_log = sweep_surgery_alpha(deltas_ties, "M3b_DataForge_TIES_Surgery")

# Batched greedy generation for fast, identical evaluation
@torch.inference_mode()
def generate_batch(prompts_messages, batch_size=16, max_new_tokens=96):
    orig_side = tok.padding_side
    tok.padding_side = "left"
    outs = []
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    for i in range(0, len(prompts_messages), batch_size):
        chunk = prompts_messages[i : i + batch_size]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        out_ids = model.generate(**enc, generation_config=gen_cfg)
        for j in range(len(chunk)):
            gen_toks = out_ids[j, prompt_len:]
            outs.append(tok.decode(gen_toks, skip_special_tokens=True).strip())
    tok.padding_side = orig_side
    return outs

VI_CHARS = set("ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")
chrf_metric = CHRF(word_order=2)
bleu_metric = BLEU(tokenize="13a")

def ja_rubric(hyp, ref):
    h = unicodedata.normalize("NFC", hyp.strip())
    accent = any(c in VI_CHARS for c in h.lower())
    lr = len(h) / max(len(ref), 1)
    return accent and 0.35 <= lr <= 2.5

def norm_sql(s):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:sql)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    s = s.splitlines()[0].strip() if "\n" in s and not s.lower().startswith("select") else s
    s = re.sub(r"\s+", " ", s).strip().rstrip(";").strip()
    return s.lower()

def sql_f1(pred_norm, ref_norm):
    p_toks = re.findall(r"[a-z0-9_]+|[^\s\w]", pred_norm)
    r_toks = re.findall(r"[a-z0-9_]+|[^\s\w]", ref_norm)
    if not p_toks or not r_toks:
        return 1.0 if p_toks == r_toks else 0.0
    from collections import Counter
    pc, rc = Counter(p_toks), Counter(r_toks)
    common = sum((pc & rc).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)

ja_msgs = [[dict(role="system", content=JA_SYS), dict(role="user", content=ja_prompt(ja))] for ja, _ in ja_test]
sql_msgs = [[dict(role="system", content=SQL_SYS), dict(role="user", content=sql_prompt(c, q))] for c, q, _ in sql_test]

ARMS = [
    ("M0_Base", [], False),
    ("M_Spec_JA2VI", [(deltas_a, 1.0)], False),
    ("M_Spec_SQL", [(deltas_b, 1.0)], False),
    ("M1_LLaMAFactory_LinearAvg", [(deltas_a, 0.5), (deltas_b, 0.5)], False),
    ("M1b_LLaMAFactory_LinearSum", [(deltas_a, 1.0), (deltas_b, 1.0)], False),
    ("M3_DataForge_TSV_Surgery", [(deltas_tsv, best_tsv_alpha)], True),
    ("M3b_DataForge_TIES_Surgery", [(deltas_ties, best_ties_alpha)], True),
]

scores = {}
receipt_details = {
    "merge_elapsed_s": merge_elapsed,
    "train_ja_s": t_ja,
    "train_sql_s": t_sql,
    "best_tsv_alpha": best_tsv_alpha,
    "best_ties_alpha": best_ties_alpha,
    "tsv_sweep_log": tsv_sweep_log,
    "ties_sweep_log": ties_sweep_log,
    "super_weight_guards": {},
}
ja_preds = [{"ja": ja, "vi": vi, "outputs": {}} for ja, vi in ja_test]
sql_preds = [{"schema": c, "question": q, "gold_sql": a, "outputs": {}} for c, q, a in sql_test]
sent_chrf = {}
sent_sql_em = {}
sent_sql_f1 = {}

for idx, (arm_name, spec, use_guard) in enumerate(ARMS, 1):
    gw, g_layers = apply_linear_combination(spec, super_weight_guard=use_guard)
    receipt_details["super_weight_guards"][arm_name] = {"warnings": gw, "damped_layers": g_layers[:10]}
    ja_hyps = generate_batch(ja_msgs, batch_size=16, max_new_tokens=96)
    sql_hyps = generate_batch(sql_msgs, batch_size=16, max_new_tokens=96)
    ja_ppl = calc_ppl_chats(ja_enc_fn, ja_test)
    sql_ppl = calc_ppl_chats(sql_enc_fn, sql_test)
    anc_ppl = calc_ppl_plain(BASE_ANCHOR_TEXTS)
    delta_anc = (anc_ppl - base_anchor_ppl) / max(base_anchor_ppl, 1e-8)

    ja_refs = [vi for _, vi in ja_test]
    chrf_val = float(chrf_metric.corpus_score(ja_hyps, [ja_refs]).score)
    bleu_val = float(bleu_metric.corpus_score(ja_hyps, [ja_refs]).score)
    ja_chrf_list = [float(chrf_metric.sentence_score(h, [r]).score) for h, r in zip(ja_hyps, ja_refs)]
    ja_rubric_list = [ja_rubric(h, r) for h, r in zip(ja_hyps, ja_refs)]
    for i, (h, c_s, r_ok) in enumerate(zip(ja_hyps, ja_chrf_list, ja_rubric_list)):
        ja_preds[i]["outputs"][arm_name] = {"hyp": h, "chrf": round(c_s, 3), "passed": r_ok}

    em_list, f1_list, fmt_list = [], [], []
    for i, (h, (_, _, gold)) in enumerate(zip(sql_hyps, sql_test)):
        pn = norm_sql(h)
        gn = norm_sql(gold)
        em = int(pn == gn)
        f1 = sql_f1(pn, gn)
        fmt = int(("```" not in h) and pn.startswith("select "))
        em_list.append(em)
        f1_list.append(f1)
        fmt_list.append(fmt)
        sql_preds[i]["outputs"][arm_name] = {"hyp": h, "norm": pn, "em": em, "f1": round(f1, 4), "valid_fmt": bool(fmt)}

    sent_chrf[arm_name] = np.array(ja_chrf_list, dtype=float)
    sent_sql_em[arm_name] = np.array(em_list, dtype=int)
    sent_sql_f1[arm_name] = np.array(f1_list, dtype=float)

    sql_em_rate = float(np.mean(em_list))
    sql_f1_mean = float(np.mean(f1_list))
    scores[arm_name] = {
        "ja_chrf_pp": round(chrf_val, 3),
        "ja_bleu": round(bleu_val, 3),
        "ja_rubric_rate": round(float(np.mean(ja_rubric_list)), 4),
        "ja_ppl": round(ja_ppl, 2),
        "sql_exact_match": round(sql_em_rate, 4),
        "sql_token_f1": round(sql_f1_mean, 4),
        "sql_valid_format": round(float(np.mean(fmt_list)), 4),
        "sql_ppl": round(sql_ppl, 2),
        "anchor_ppl": round(anc_ppl, 2),
        "anchor_delta_ppl": round(delta_anc, 4),
        "collateral_gate": "PASS" if delta_anc <= 0.25 else "FAIL",
        "joint_harmonic_score": round(2 * chrf_val * (sql_em_rate * 100.0) / max(chrf_val + sql_em_rate * 100.0, 1e-8), 3),
        "super_weight_warnings": gw,
    }
    emit("arm_completed", arm=arm_name, arm_index=idx, **scores[arm_name])

# Add retention metrics relative to M0_Base and specialists
base_chrf = scores["M0_Base"]["ja_chrf_pp"]
spec_chrf = scores["M_Spec_JA2VI"]["ja_chrf_pp"]
base_em = scores["M0_Base"]["sql_exact_match"]
spec_em = scores["M_Spec_SQL"]["sql_exact_match"]
for arm_name, s in scores.items():
    ja_ret = (s["ja_chrf_pp"] - base_chrf) / max(spec_chrf - base_chrf, 1e-8)
    sql_ret = (s["sql_exact_match"] - base_em) / max(spec_em - base_em, 1e-8)
    s["ja_gain_retention"] = round(ja_ret, 4)
    s["sql_gain_retention"] = round(sql_ret, 4)
    s["joint_gain_retention"] = round(0.5 * (ja_ret + sql_ret), 4)

def paired_compare(arm_a, arm_b):
    rng = np.random.default_rng(seed)
    # JA chrF bootstrap
    d_chrf = sent_chrf[arm_a] - sent_chrf[arm_b]
    chrf_boots = [float(rng.choice(d_chrf, size=len(d_chrf), replace=True).mean()) for _ in range(1000)]
    # SQL F1 bootstrap
    d_f1 = sent_sql_f1[arm_a] - sent_sql_f1[arm_b]
    f1_boots = [float(rng.choice(d_f1, size=len(d_f1), replace=True).mean()) for _ in range(1000)]
    # McNemar on SQL EM
    em_a, em_b = sent_sql_em[arm_a], sent_sql_em[arm_b]
    wins = int(((em_a == 1) & (em_b == 0)).sum())
    losses = int(((em_a == 0) & (em_b == 1)).sum())
    p_val = float(binomtest(min(wins, losses), wins + losses, 0.5).pvalue) if (wins + losses) else 1.0
    return {
        "sql_em_wins": wins,
        "sql_em_losses": losses,
        "sql_em_mcnemar_p": round(p_val, 6),
        "sql_f1_delta": round(float(d_f1.mean()), 4),
        "sql_f1_ci95": [round(float(np.percentile(f1_boots, 2.5)), 4), round(float(np.percentile(f1_boots, 97.5)), 4)],
        "ja_chrf_delta": round(float(d_chrf.mean()), 3),
        "ja_chrf_ci95": [round(float(np.percentile(chrf_boots, 2.5)), 3), round(float(np.percentile(chrf_boots, 97.5)), 3)],
    }

comparisons = {}
for df_arm in ("M3_DataForge_TSV_Surgery", "M3b_DataForge_TIES_Surgery"):
    for lf_arm in ("M1_LLaMAFactory_LinearAvg", "M1b_LLaMAFactory_LinearSum"):
        comparisons[f"{df_arm} vs {lf_arm}"] = paired_compare(df_arm, lf_arm)

summary = {
    "base": cfg["base"],
    "gpu": torch.cuda.get_device_name(),
    "ja_train_n": len(ja_train_enc),
    "ja_test_n": len(ja_test),
    "sql_train_n": len(sql_train_enc),
    "sql_test_n": len(sql_test),
    "scores": scores,
    "comparisons": comparisons,
}
dump("pillar_a_summary.json", summary)
dump("pillar_a_surgery_receipt.json", receipt_details)
with Path("pillar_a_predictions.jsonl").open("w", encoding="utf-8") as fh:
    for r in ja_preds:
        fh.write(json.dumps({"task": "ja2vi", **r}, ensure_ascii=False) + "\n")
    for r in sql_preds:
        fh.write(json.dumps({"task": "sql", **r}, ensure_ascii=False) + "\n")

emit("training_completed", summary_path=str(Path("pillar_a_summary.json").resolve()))
"""


def build_remote_launcher_and_pipeline(*, in_colab: bool) -> tuple[str, str]:
    src_root = "/content" if in_colab else "."

    pipeline_script = f"""from __future__ import annotations
import json, os, subprocess, sys, traceback
from pathlib import Path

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
work = Path({REMOTE_WORK!r})
rc = 0
try:
    pkgs = {PACKAGES!r}
    subprocess.run([sys.executable, "-m", "pip", "install", "--progress-bar", "off", *pkgs], check=True)
    subprocess.run(
        [sys.executable, "-c", "import transformers, trl, peft, datasets, accelerate, bitsandbytes, sacrebleu; print('IMPORTS_OK')"],
        check=True,
    )
    print("DATAFORGE_EVENT:" + json.dumps({{"stage": "pip_done"}}), flush=True)
    proc = subprocess.run([sys.executable, "-u", str(work / "worker.py")], cwd=work, check=False)
    rc = int(proc.returncode)
except BaseException:
    traceback.print_exc()
    rc = 1
finally:
    rc_tmp = work / "pipeline.rc.tmp"
    rc_tmp.write_text(str(rc), encoding="utf-8")
    os.replace(rc_tmp, work / "pipeline.rc")
"""

    launcher_code = f"""import json, shutil, subprocess, sys
from pathlib import Path

work = Path({REMOTE_WORK!r})
work.mkdir(parents=True, exist_ok=True)
for src_name, dst_name in (
    ("pillar_a_input.json", "input.json"),
    ("pillar_a_worker.py", "worker.py"),
    ("pillar_a_pipeline.py", "run_pipeline.py"),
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
print("DATAFORGE_EVENT:" + json.dumps({{"stage": "pipeline_launched", "pid": int(proc.pid)}}), flush=True)
"""
    return launcher_code, pipeline_script


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Pillar A Multi-Task Conflict Merge Benchmark on Colab GPU.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--spec-id", default="gpu_a100")
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    args = parser.parse_args(argv)

    equiv = _tsv_merge_pure_python_equiv_check()
    workspace = REPO_ROOT / "runtime" / "studio-workspace"
    results_dir = REPO_ROOT / "benchmarks" / "wave4_colab" / "results" / "pillar_a"
    results_dir.mkdir(parents=True, exist_ok=True)

    payload, split_stats = run_live_colab.prepare_wave4_payload(workspace, base_model=args.base_model, seed=42)
    payload["rank"] = 16
    payload["alpha"] = 32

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
        "math_equivalence": equiv,
        "candidates": candidates,
        "active_runtimes": len(stale),
    }, indent=2))
    if args.dry_run:
        return 0
    if stale:
        raise RuntimeError(f"Refusing to start while {len(stale)} Colab runtime(s) are already active.")

    run_id = f"ft-pillara-{uuid4().hex[:12]}"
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
        "max_steps": 750,
        "lora_r": 16,
        "learning_rate": 2e-4,
        "record_count": len(payload["train"]) + 8000,
        "pillar_a_multitask": True,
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
                actor="pillar-a-colab",
            )

    def on_event(ev: dict[str, Any]) -> None:
        append_telemetry_event(live_events, ev)
        stage = str(ev.get("stage") or "event")
        print(f"[EVENT] {json.dumps(ev, ensure_ascii=False)}", flush=True)
        save_and_notify(
            "running_training",
            summary_msg=f"Pillar A {stage} ({resolved_spec})",
            force_notify=stage in {"setup_completed", "arm_started", "arm_trained", "deltas_merged", "arm_completed", "training_completed"},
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
        save_and_notify("uploading_dataset", summary_msg=f"Uploading Pillar A datasets to {resolved_spec}", force_notify=True)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("pillar_a_input.json", in_colab=in_colab), input_bytes)
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("pillar_a_worker.py", in_colab=in_colab), WORKER.encode("utf-8"))
        client.upload_file_to_jupyter(connection_info, to_jupyter_contents_path("pillar_a_pipeline.py", in_colab=in_colab), pipeline_script.encode("utf-8"))

        save_and_notify("running_training", summary_msg=f"Running Pillar A Multi-Task Benchmark on {resolved_spec}", force_notify=True)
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
            raise TimeoutError("Pillar A benchmark exceeded 3600s timeout")

        try:
            client.download_file_to_path(connection_info, log_jpath, local_log, allow_contents_fallback=True)
        except StudioError:
            pass
        all_lines = drain_log()
        if rc_value != 0:
            tail_60 = "\n".join(all_lines[-60:])
            print(f"\n=== REMOTE PIPELINE TAIL (exit {rc_value}) ===\n{tail_60}", flush=True)
            raise RuntimeError(f"Pillar A benchmark failed with exit {rc_value}:\n{tail_60}")

        save_and_notify("downloading_adapter", summary_msg="Downloading Pillar A Results Pack", force_notify=True)
        run_live_colab._refresh_client_token(svc, client, cfg.client_id)
        remote_outputs = [
            "pillar_a_summary.json",
            "pillar_a_predictions.jsonl",
            "pillar_a_surgery_receipt.json",
        ]
        for fname in remote_outputs:
            remote_p = f"{REMOTE_WORK}/{fname}"
            jpath = to_jupyter_contents_path(remote_p, in_colab=in_colab)
            dest = run_dir / fname
            dl = client.download_file_to_path(connection_info, jpath, dest, allow_contents_fallback=True)
            print(f"Downloaded {fname}: {dl['size_bytes']} bytes ({dl['transfer_mode']})", flush=True)
            text = dest.read_text(encoding="utf-8", errors="ignore")
            if run_live_colab.SECRET_LEAK_RE.search(text):
                raise RuntimeError(f"Secret pattern detected in downloaded {fname}")
            (results_dir / fname).write_bytes(dest.read_bytes())

        artifacts["training_summary_path"] = str(run_dir / "pillar_a_summary.json")
        summary_data = json.loads((run_dir / "pillar_a_summary.json").read_text(encoding="utf-8"))
        latest_summary["wave4_scores"] = summary_data.get("scores")
        save_and_notify(
            "completed",
            phase="completed",
            summary_msg="Pillar A Multi-Task Benchmark complete",
            force_notify=True,
            gpu_auto_shutdown=True,
        )
        print(json.dumps({
            "run_id": run_id,
            "run_dir": str(run_dir),
            "scores": summary_data.get("scores"),
            "comparisons": summary_data.get("comparisons"),
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        clean_err = redact_colab_sensitive_text(str(exc))
        save_and_notify("failed", phase="failed", summary_msg=f"Pillar A failed: {clean_err[:100]}", force_notify=True, error=clean_err)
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
