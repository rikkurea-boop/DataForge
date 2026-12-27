"""Build the standalone Wave 4 Colab notebook using only the standard library."""

import ast
import json
from pathlib import Path

TITLE = """# DataForge v1.3 · JA → VI | M0 + 3 nhánh
Chọn GPU trong Colab mới, chạy tất cả và cấp quyền Drive. Mặc định Qwen3-4B-Instruct-2507
([Qwen Research](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)). Đặt
`DF_BASE_MODEL` thành `ByteDance-Seed/Seed-X-PPO-7B` trước khi chạy nếu muốn thử model 7B chuyên dịch (L4/A100).
Notebook tải trọng số, huấn luyện hai lần và lưu cả câu phụ đề vào Drive riêng.
Sau khi chạy, chọn **Disconnect and delete runtime** để dừng tính phí.

Tập test ưu tiên hơn validation, rồi đến train. Khóa theo câu nguồn, câu đích
và mã nhóm có sẵn. Khi thiếu mã stream, việc tách video dựa vào nguồn gốc ba tệp.
64 câu validation đo độ khó dự đoán tiếng Việt trong miền phụ đề.
Tỷ lệ tăng PPL so với M0 trên 3% hoặc thiếu số đo sẽ chặn kết luận đạt.
Rubric chỉ kiểm tra hình thức. McNemar dùng đạt cả dấu và độ dài (0.5–2 lần
bản chuẩn). Bootstrap ghép cặp 2.000 lần đo chênh lệch trung bình chrF++ từng câu.
Các kiểm định mang tính thăm dò, chưa hiệu chỉnh đa so sánh hoặc tương quan theo video.
"""

CELLS = [
    r"""
import os, sys, subprocess, json, hashlib, tempfile, re, random, unicodedata
from pathlib import Path
from importlib import metadata
from typing import Any
from packaging.version import Version
from google.colab import drive

BASE_MODEL = os.getenv("DF_BASE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
SEED, R, ALPHA, LR, EPOCHS = 42, 16, 32, 2e-4, 1
TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
NAMES = ["M0_Base", "M1_LLaMAFactory_SFT", "M2_DataForge_SFT", "M3_DataForge_IsoC_Surgery"]
ROOT = Path("/content/drive/MyDrive")
WORK = Path(tempfile.mkdtemp(dir="/content", prefix="wave4-"))
OUT = ROOT / "DataForge_Wave4_Results"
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
drive.mount("/content/drive")
""",
    r"""
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")

def discover(root):
    names = ["train.jsonl", "validation15_20_clean.jsonl", "test15_20_clean.jsonl"]
    env_keys = ["DF_TRAIN_PATH", "DF_VAL_PATH", "DF_TEST_PATH"]
    selected = [None] * len(names)
    hits = [[] for _ in names]
    for i, key in enumerate(env_keys):
        override = os.getenv(key)
        if override:
            p = Path(override).expanduser()
            if not p.is_file():
                raise ValueError((key, "Override file not found", str(p)))
            selected[i] = p
    if not all(selected):
        for folder, _, files in os.walk(root):
            for i, name in enumerate(names):
                if selected[i] is None and name in files and (i or Path(folder).name == "nllb_video01_14"):
                    hits[i].append(Path(folder)/name)
        for i, (name, paths) in enumerate(zip(names, hits)):
            if selected[i] is not None:
                continue
            if not paths:
                raise ValueError((name, "Expected at least one match", paths))
            paths.sort(key=lambda p: (len(p.parts), str(p)))
            if len(paths) > 1:
                print(f"Notice: multiple matches for {name}; using {paths[0]} (found {len(paths)})")
            selected[i] = paths[0]
    return selected
"""
    + "\ndef clean"
    + Path(__file__).with_name("wave4_data.py").read_text(encoding="utf8").split("def clean", 1)[1]
    + r"""
paths = discover(ROOT)
raw = [read_pairs(p) for p in paths]
train, calib, test = split(*raw, seed=SEED)
print("Original:", list(map(len,raw)), "Selected:", len(train),len(calib),len(test))
""",
    r"""
pip = [sys.executable,"-m","pip"]
try:
    if Version(metadata.version("torchao")) < Version("0.16.0"):
        subprocess.run(pip+["uninstall","-y","torchao"],check=True)
except metadata.PackageNotFoundError:
    pass
# Run the benchmark in a fresh interpreter so pip changes take effect.
packages = ["llamafactory==0.9.3","transformers==4.51.3","trl==0.9.6","peft==0.15.2",
            "datasets==3.6.0","accelerate==1.7.0","bitsandbytes==0.51.0",
            "sacrebleu==2.5.1","huggingface-hub>=0.30,<1","pyarrow<21"]
subprocess.run(pip+["install","-q",*packages],check=True)
subprocess.run(pip+["install","-q","tyro==0.9.35"],check=True)
dump(WORK/"input.json", dict(base=BASE_MODEL, seed=SEED, rank=R, alpha=ALPHA, lr=LR,
     epochs=EPOCHS,targets=TARGETS,names=NAMES,train=train,calib=calib,test=test,
     sources={str(p.relative_to(ROOT)):dict(sha256=sha(p),rows=len(rows)) for p,rows in zip(paths,raw)}))
""",
]

WORKER = r"""
import gc, hashlib, json, math, os, re, resource, shutil, subprocess, sys, unicodedata, zipfile
os.environ.update(
    USE_TF="0",
    USE_FLAX="0",
    USE_JAX="0",
    USE_TORCH="1",
    TRANSFORMERS_NO_TF="1",
    TRANSFORMERS_NO_FLAX="1",
    TF_CPP_MIN_LOG_LEVEL="3",
)
from importlib import metadata
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, TrainerCallback, TrainingArguments, set_seed
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training, get_peft_model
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
        return hashlib.file_digest(f,"sha256").hexdigest()

MODE = sys.argv[1] if len(sys.argv) > 1 else "run"
cfg = json.loads(Path("input.json").read_text())
train, calib, test = [cfg.pop(k) for k in ("train","calib","test")]
rank, alpha, seed = cfg["rank"], cfg["alpha"], cfg["seed"]
names = cfg["names"]
dirs = list(map(Path,names))
if MODE != "merge" and not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime")
base_ref_file = Path("base_snapshot_dir.txt")
if base_ref_file.exists():
    base = Path(base_ref_file.read_text().strip())
else:
    base = Path(snapshot_download(cfg["base"],allow_patterns=["*.json","*.safetensors","*.txt","*.model"]))
    base_ref_file.write_text(str(base))
tok = AutoTokenizer.from_pretrained(base)
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id
system = "You are a helpful translation assistant."
def prompt(ja):
    return "Dịch câu sau từ tiếng Nhật sang tiếng Việt. Chỉ trả lời bản dịch.\n"+ja

def prefix(ja):
    return tok.apply_chat_template([dict(role="system",content=system),dict(role="user",content=prompt(ja))],
                                   tokenize=True,add_generation_prompt=True)

def encode(pair):
    ja,vi = pair
    x = prefix(ja)
    y = tok.encode(vi,add_special_tokens=False)+[tok.eos_token_id]
    return dict(input_ids=x+y,labels=[-100]*len(x)+y,attention_mask=[1]*(len(x)+len(y)))

use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
common = dict(seed=seed,learning_rate=cfg["lr"],num_train_epochs=cfg["epochs"],
    per_device_train_batch_size=4,gradient_accumulation_steps=2,lr_scheduler_type="cosine",
    warmup_ratio=0.03,optim="adamw_torch",bf16=use_bf16,fp16=not use_bf16,
    report_to="none",logging_steps=50,save_strategy="no",gradient_checkpointing=True)

filtered_file = Path("train_filtered.json")
if filtered_file.exists():
    train = json.loads(filtered_file.read_text())
else:
    train = [p for p in train if len(encode(p)["input_ids"])<=512]
    if not train:
        raise ValueError("No training examples fit")
    dump(filtered_file, train)
if not Path("pairs.json").exists():
    dump("pairs.json",[dict(instruction=prompt(ja),output=vi,system=system) for ja,vi in train])
if not Path("dataset_info.json").exists():
    dump("dataset_info.json",{"wave4":{"file_name":"pairs.json","columns":{
        "prompt":"instruction","response":"output","system":"system"}}})
if not Path("lf.json").exists():
    lf = dict(**common,model_name_or_path=str(base),dataset_dir=str(Path.cwd()),dataset="wave4",
        template="qwen",stage="sft",do_train=True,finetuning_type="lora",lora_target=cfg["targets"],
        lora_rank=rank,lora_alpha=alpha,lora_dropout=0.0,cutoff_len=512,packing=False,
        quantization_bit=4,quantization_type="nf4",double_quantization=True,output_dir=names[1])
    dump("lf.json",lf)

def fresh():
    set_seed(seed)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    return AutoModelForCausalLM.from_pretrained(base,device_map={"":0},torch_dtype=compute_dtype,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=compute_dtype,
                                             bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True))

class _LiveLogCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            emit("train_step", arm=names[2], optimizer_steps=int(state.global_step), loss=float(logs["loss"]))

def train_m2():
    tok.padding_side = "right"
    model = prepare_model_for_kbit_training(fresh())
    model.config.use_cache = False
    model = get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=rank,lora_alpha=alpha,
                           target_modules=cfg["targets"].split(","),lora_dropout=0.0))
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
    trainer = SFTTrainer(model=model,tokenizer=tok,train_dataset=data,data_collator=collate,
        args=TrainingArguments(output_dir=names[2],**common),callbacks=[_LiveLogCallback()],
        max_seq_length=512,dataset_text_field="input_ids",dataset_kwargs={"skip_prepare_dataset":True})
    res = trainer.train()
    emit("arm_trained", arm=names[2], train_loss=float(getattr(res, "training_loss", 0.0)))
    model.save_pretrained(dirs[2],save_embedding_layers=False)
    del trainer, model

# %%
def iso_c(bs, arrays, r):
    # Both PEFT scales are alpha/r. They cancel when writing back at the same scale.
    qb,rb = torch.linalg.qr(torch.cat(bs,1).double()*0.5,mode="reduced")
    qa,ra = torch.linalg.qr(torch.cat(arrays,0).T.double(),mode="reduced")
    u,s,vh = torch.linalg.svd(rb @ ra.T,full_matrices=False)
    active = s[s > s[0]*max(rb.shape+ra.shape)*torch.finfo(s.dtype).eps]
    if not torch.isfinite(s).all() or len(active)==0:
        raise ValueError("Insufficient numerical rank or nonfinite spectrum")
    k = min(r, len(active))
    scale = active[:k].mean().sqrt()
    b_out = torch.zeros((qb.shape[0], r), dtype=torch.float32)
    a_out = torch.zeros((r, qa.shape[0]), dtype=torch.float32)
    b_out[:, :k] = ((qb @ u[:, :k]) * scale).float()
    a_out[:k, :] = ((vh[:k] @ qa.T) * scale).float()
    return b_out.contiguous(), a_out.contiguous()

def guard(name,b,a,index):
    # Scan actual full precision base weights in CPU chunks, not LoRA factors.
    with safe_open(str(base/index[name]),framework="pt",device="cpu") as f:
        weight = f.get_slice(name)
        total = squares = peak = 0.0
        n = b.shape[0]*a.shape[1]
        for start in range(0,b.shape[0],256):
            w = weight[start:start+256,:].float()
            total += w.sum(dtype=torch.float64).item()
            squares += w.square().sum(dtype=torch.float64).item()
            i = int(w.abs().argmax())
            value = w.flatten()[i].item()
            if abs(value)>abs(peak):
                peak, row, col = value, start+i//w.shape[1], i%w.shape[1]
        if not math.isfinite(squares) or not peak:
            raise ValueError(name)
        mean = total/n
        z = abs(peak-mean)/max(math.sqrt(max(0,squares/n-mean**2)),1e-12)
        ratio = abs(peak)/max(math.sqrt(max(0,squares-peak**2)/(n-1)),1e-12)
        delta = float(b[row] @ a[:,col])*alpha/rank
        return dict(name=name,row=row,col=col,peak=peak,delta=delta,z=z,ratio=ratio,
                    warning=z>8 or ratio>100)

def surgery():
    paths = [d/"adapter_model.safetensors" for d in dirs]
    for d in dirs[1:3]:
        c = json.loads((d/"adapter_config.json").read_text())
        if (c["r"],c["lora_alpha"],set(c["target_modules"])) != (rank,alpha,set(cfg["targets"].split(","))) or any(
            c.get(k) for k in ("use_rslora","use_dora","rank_pattern","alpha_pattern","modules_to_save")):
            raise ValueError("Incompatible adapter")
    x,y = [load_file(str(p),device="cpu") for p in paths[1:3]]
    if x.keys()!=y.keys():
        raise ValueError("Target mismatch")
    index = {}
    for file in base.glob("*.safetensors"):
        with safe_open(str(file),framework="pt",device="cpu") as f:
            index.update(dict.fromkeys(f.keys(),file.name))
    merged,checks = {},[]
    for k in sorted(x):
        if not k.endswith(".lora_A.weight"):
            continue
        bk = k.replace(".lora_A.",".lora_B.")
        b,a = iso_c([x[bk],y[bk]],[x[k],y[k]],rank)
        merged[bk],merged[k] = b,a
        if ".down_proj." in k:
            name = k.removeprefix("base_model.model.").replace(".lora_A.",".")
            checks.append(guard(name,b,a,index))
    if merged.keys()!=x.keys() or not checks or len(checks)!=sum(k.endswith(".down_proj.weight") for k in index):
        raise ValueError("Incomplete surgery or guard")
    dirs[3].mkdir()
    shutil.copyfile(dirs[2]/"adapter_config.json",dirs[3]/"adapter_config.json")
    save_file(merged,str(paths[3]),metadata={"format":"pt"})
    rules = Path("gguf_tensor_types.txt")
    rules.write_text(r".*(attn_output|ffn_down|ffn_down_exps|.*_shexp|o_proj|down_proj|shared_experts?)\.weight$=Q8_0"
                     "\n"+r".*\.weight$=Q6_K"+"\n")
    dump("surgery_receipt.json",dict(method="Iso-C mean of two updates, equalize nonzero spectrum then retain top r",
        rank=rank,revision=base.name,guard=checks,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        sha256={str(p):sha(p) for p in [*paths[1:],rules,*[d/"adapter_config.json" for d in dirs[1:]]]}))

# %%
decode = dict(do_sample=False,num_beams=1,max_new_tokens=128,
              eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)

@torch.inference_mode()
def evaluate(i):
    model = fresh()
    if i:
        model = PeftModel.from_pretrained(model,dirs[i])
    model.eval()
    tok.padding_side = "left"
    batch_size = int(os.getenv("DF_EVAL_BATCH", "16"))
    gen_cfg = GenerationConfig(**decode)
    outputs = []
    prompts = [prefix(ja) for ja,_ in test]
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start+batch_size]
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
    loss = count = 0
    for _,vi in calib:
        x = torch.tensor([tok.encode(vi,add_special_tokens=False)+[tok.eos_token_id]],device="cuda")
        n = x.shape[1]-1
        if n<=0:
            raise ValueError("Empty calibration")
        loss += float(model(input_ids=x,labels=x).loss)*n
        count += n
    del model
    return outputs, math.exp(loss/count) if math.isfinite(loss) and loss/count<700 else None

def rubric(h,ref):
    accents = any(c in "đĐ" or unicodedata.combining(c) for c in unicodedata.normalize("NFD",h))
    ratio = len(h)/len(ref)
    return dict(accent=accents,length_ratio=ratio,passed=accents and 0.5<=ratio<=2)

def compare(a,b):
    wins = sum(x["passed"] and not y["passed"] for x,y in zip(a,b))
    losses = sum(y["passed"] and not x["passed"] for x,y in zip(a,b))
    diff = np.array([x["chrf"]-y["chrf"] for x,y in zip(a,b)])
    samples = np.random.default_rng(seed).choice(diff,(2000,len(diff))).mean(axis=1)
    return dict(wins=wins,losses=losses,mcnemar_exact_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.,
                mean_sentence_chrf_delta=float(diff.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())

def report(results):
    chrf,bleu = CHRF(word_order=2),BLEU()
    refs = [vi for _,vi in test]
    scores, rows = {}, {}
    baseline = results[0][1]
    for name,(pred,ppl) in zip(names,results,strict=True):
        rows[name] = [dict(hyp=h,chrf=chrf.sentence_score(h,[ref]).score,**rubric(h,ref))
                      for h,ref in zip(pred,refs,strict=True)]
        delta = ppl/baseline-1 if ppl and baseline else None
        scores[name] = dict(chrf_pp=chrf.corpus_score(pred,[refs]).score,bleu=bleu.corpus_score(pred,[refs]).score,
            rubric_rate=sum(r["passed"] for r in rows[name])/len(test),ppl=ppl,relative_delta_ppl=delta,
            gate="PASS" if delta is not None and delta<=0.03 else "BLOCK")
    pairs = {names[a]+" vs "+names[b]:compare(rows[names[a]],rows[names[b]])
             for a,b in [(1,0),(2,0),(2,1),(3,1),(3,2)]}
    records = [dict(ja=ja,vi=vi,outputs={n:rows[n][j] for n in names}) for j,(ja,vi) in enumerate(test)]
    worst = sorted(records,key=lambda x:x["outputs"][names[3]]["chrf"])[:5]
    for file,data in [("wave4_failure_cases.jsonl",worst),("predictions.jsonl",records)]:
        Path(file).write_text("".join(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n" for x in data))
    receipt = json.loads(Path("surgery_receipt.json").read_text())
    warnings = sum(x["warning"] for x in receipt["guard"])
    dump("wave4_summary.json",dict(config=cfg,revision=base.name,training=common,generation=decode,
         train_n=len(train),test_n=len(test),calib_n=len(calib),gpu=torch.cuda.get_device_name(),
         versions={k:metadata.version(k) for k in ["torch","transformers","peft","trl","llamafactory",
                   "bitsandbytes","accelerate","sacrebleu","datasets","scipy","numpy"]},
         hashes={p:sha(p) for p in ["input.json","pairs.json","lf.json","worker.py","predictions.jsonl",
                "wave4_failure_cases.jsonl","surgery_receipt.json","gguf_tensor_types.txt"]},
         scores=scores,comparisons=pairs,super_weight_warnings=warnings,
         verdict="BLOCK" if any(s["gate"]!="PASS" for s in scores.values()) else ("REVIEW" if warnings else "PASS")))
    print(scores)

def release():
    gc.collect()
    torch.cuda.empty_cache()

def pack_outputs():
    adapter_zip = Path("M3_DataForge_IsoC_Surgery.zip")
    with zipfile.ZipFile(adapter_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in dirs[3].rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(dirs[3]))
        for extra in ("surgery_receipt.json", "gguf_tensor_types.txt"):
            if Path(extra).is_file():
                zf.write(extra, extra)
    replay_zip = Path("wave4_replay_pack.zip")
    replay_files = [
        "wave4_summary.json",
        "surgery_receipt.json",
        "gguf_tensor_types.txt",
        "predictions.jsonl",
        "wave4_failure_cases.jsonl",
        "lf.json",
        "worker.py",
        "M3_DataForge_IsoC_Surgery.zip",
    ]
    with zipfile.ZipFile(replay_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in replay_files:
            if Path(name).is_file():
                zf.write(name, name)
    summary = json.loads(Path("wave4_summary.json").read_text())
    emit(
        "training_completed",
        summary_path=str(Path("wave4_summary.json").resolve()),
        adapter_zip_path=str(adapter_zip.resolve()),
        adapter_zip_bytes=adapter_zip.stat().st_size,
        adapter_zip_sha256=sha(adapter_zip),
        verdict=summary["verdict"],
        train_loss=summary["scores"][names[3]]["ppl"],
        train_rows=summary["train_n"],
    )

def _run_streamed(cmd, *, parse_lf=False, env=None):
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    lf_step = 0
    loss_re = re.compile(r"['\"]loss['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)")
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if parse_lf:
            m = loss_re.search(line)
            if m:
                lf_step += 50
                emit("train_step", arm=names[1], optimizer_steps=lf_step, loss=float(m.group(1)))
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

def run_arm(i):
    name = names[i]
    print(name, flush=True)
    emit("arm_started", arm=name, arm_index=i)
    try:
        if i == 1:
            _run_streamed(["llamafactory-cli", "train", "lf.json"], parse_lf=True)
        elif i == 2:
            train_m2()
            release()
        elif i == 3:
            _run_streamed([sys.executable, "worker.py", "merge"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        out = evaluate(i)
        dump(name + ".json", out)
        chrf = CHRF(word_order=2).corpus_score(out[0], [[vi for _, vi in test]]).score
        emit("arm_completed", arm=name, arm_index=i, chrf_pp=round(chrf, 3), ppl=out[1])
        return out
    finally:
        release()

if __name__ == "__main__":
    if MODE == "merge":
        surgery()
    elif MODE == "setup":
        emit("setup_completed", base=str(base), train_n=len(train), calib_n=len(calib), test_n=len(test), gpu=torch.cuda.get_device_name())
    elif MODE in ("m0", "m1", "m2"):
        run_arm(int(MODE[1]))
    elif MODE == "m3":
        run_arm(3)
        results = [tuple(json.loads(Path(n + ".json").read_text())) for n in names]
        report(results)
        pack_outputs()
    else:
        results = [run_arm(i) for i in range(len(names))]
        report(results)
        pack_outputs()
"""

EXPORT = r"""
import shutil
worker = WORK / "worker.py"
worker.write_text("".join(parts),encoding="utf8")
proc = subprocess.Popen([sys.executable,str(worker),"run"],cwd=WORK,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
assert proc.stdout is not None
for _line in proc.stdout:
    print(_line, end="", flush=True)
if proc.wait() != 0:
    raise subprocess.CalledProcessError(proc.returncode, "worker.py run")
OUT.mkdir(exist_ok=True)
files = ["surgery_receipt.json","gguf_tensor_types.txt","wave4_failure_cases.jsonl",
         "predictions.jsonl","worker.py","lf.json","wave4_summary.json"]
for file in files:
    src = WORK/file
    if re.search(r"(?i)(access_token|refresh_token|client_secret|X-Colab-Runtime-Proxy-Token)",src.read_text()):
        raise ValueError("Check secrets before export")
for file in files:
    shutil.copyfile(WORK/file,OUT/file)
    if sha(WORK/file)!=sha(OUT/file):
        raise IOError(file)
summary = json.loads((OUT/"wave4_summary.json").read_text())
print(OUT,summary["verdict"],summary["comparisons"])
if summary["verdict"]=="BLOCK":
    raise RuntimeError("Collateral gate failed. Replay Pack saved.")
"""


def main():
    ast.parse(WORKER)
    chunks = WORKER.split("# %%")
    code = [*CELLS, "parts = []"]
    for chunk in chunks:
        code.append("parts.append(r'''" + chunk + "''')")
    code.append(EXPORT)
    ast.parse("\n".join(code))
    cells = []
    for i, source in enumerate([TITLE, *code]):
        cell = {
            "cell_type": "code" if i else "markdown",
            "id": f"wave4-{i}",
            "metadata": {},
            "source": source.strip().splitlines(keepends=True),
        }
        if i:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            },
        },
    }
    path = Path(__file__).with_name("DataForge_v1_3_Wave4_3Arm_Translation_Colab.ipynb")
    path.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )
    print(path.name, len(code), "code cells")


if __name__ == "__main__":
    main()
