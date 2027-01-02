[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/rikkurea-boop/DataForge?color=brightgreen)](https://github.com/rikkurea-boop/DataForge/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-macOS%20%7C%20Windows%20%7C%20Linux-black.svg)](docs/DESKTOP_RELEASE.md)

**Fine-tune, edit weights in O(1) RAM, gate regressions, and turn papers into sandboxed experiments — all from one ~20 MB native desktop app.**

From messy local files to verified **GGUF** or **Hugging Face** exports, running on **Apple Silicon MLX**, **CUDA/MPS/CPU**, **SSH GPU**, or your own **Google Colab**.

[Download](https://github.com/rikkurea-boop/DataForge/releases/latest) · [4 Core Pillars](#four-core-pillars) · [Benchmark vs. LLaMA-Factory](#benchmark-fine-tuning--weight-surgery-vs-llama-factory) · [Why DataForge](#why-dataforge) · [Quick Start](#quick-start) · [MCP Guide](docs/mcp.md) · [Docs](#documentation--license)

| **101.18%** | **80.5% vs. 72.0%** | **~20 MB** | **Zero silent regressions** |
| :---: | :---: | :---: | :---: |
| Joint Gain Retention vs. LLaMA-Factory `LinearAvg` (`88.96%`) | SQL Exact Match (`+8.5 pp`, `McNemar p = 0.0033`) | Native Tauri app (pure stdlib sidecar) | Paired `2×2` release gate (`PASS` / `FAIL` / `INCONCLUSIVE`) |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshot-paper2exec-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshot-eval-light.png">
    <img alt="DataForge Desktop — Terminal-Hybrid UI (Paper2Exec, Model Studio, Local AI &amp; Forge Impact)" src="docs/assets/screenshot-paper2exec-dark.png" width="100%">
  </picture>
</p>

---

## Four Core Pillars

DataForge connects the entire local model lifecycle in one closed loop: **curate → fine-tune & edit weights → verify paired impact → reproduce papers safely.**

| Pillar | What it does | Standout edge |
| :--- | :--- | :--- |
| **1. Model Studio · Fine-Tuning** | Curate data (`.txt`, `.md`, `.srt`, PDF, SFT) and train **SFT / DPO / ORPO** LoRA & QLoRA adapters | 2-tier Quick/Pro UI (`18` hyperparams), read-only VRAM estimator, **MLX / CUDA / SSH / Colab** in one workspace |
| **2. Weight Surgery & Merging** | Inspect, edit, orthogonalize, and merge sharded `.safetensors` weights & LoRA adapters | **O(1)-RAM** (`32 MiB` streaming blocks) + conflict-aware **`TSV-M`**, **`ISO-C`**, **`TIES`**, **`DARE`** & **`LASER`** |
| **3. Forge Impact** | Score the exact same held-out samples before & after any change, then gate release | Catches broken answers hidden by higher averages — **McNemar**, bootstrap CI, **X-Ray**, SHA-256 lock, rollback |
| **4. Paper2Exec** | Turn PDFs, LaTeX, URLs, or repos into structured, reproducible experiments | **Never auto-executes on import** — agent compiles via MCP/CLI, human approves, runs inside OS sandbox |

<details>
<summary><strong>1. Model Studio · Fine-Tuning details</strong> (18 Pro hyperparameters, hybrid compute &amp; scope)</summary>

- **2-Tier Quick / Pro Engine:** Start fast in Quick mode or tune **18 Pro hyperparameters** (`ProTrainingConfig`): `lora_alpha`, `lora_dropout`, schedulers (`linear`, `cosine`, `cosine_with_restarts`, `polynomial`, `constant`, `constant_with_warmup`), optimizers (`adamw_8bit`, `paged_adamw_8bit`, `adamw_torch`, `adamw_torch_fused`, `adafactor`, `sgd`), quantization (`none`, `4bit`, `8bit`), gradient checkpointing (`off`, `standard`, `unsloth`), `neftune_noise_alpha`, `eval_steps`, early stopping, and target presets (`auto`, `all_linear`, `attention_only`, `attention_mlp`).
- **Pre-flight VRAM Estimator & Presets:** Check memory before running (read-only), export/import inert versioned JSON presets (`dataforge.training_preset.v1`), and verify runs with deterministic plan digests.
- **Hybrid Compute & Fallback:** Run locally on **Apple Silicon MLX** (`mlx-lm>=0.32.0`), MPS, CUDA, or CPU; dispatch to **SSH remote GPUs**; or launch on **Google Colab** (OAuth 2.0 or exported `.ipynb` notebooks with checkpoint resume and configurable GPU fallback order).
- **Behavior Lab & Contrastive Steering:** Separate `saved_answer_diff` from `model_rerun`, extract contrastive steering vectors, inspect neurons, and send approved **SFT / DPO / ORPO** sets straight to Model Studio without holdout leakage.
- **Honest Execution Scope:** Text LoRA/QLoRA (`SFT`, `DPO`, `ORPO`) runs across supported backends; `vlm.trl_sft.v1` and `audio.whisper_lora.v1` are **CUDA Preview** (`Windows x64` recorded reload evidence); `llm.sft_rslora.v1` is `experimental_opt_in` (synthetic-verified, pending real GPU run); 9 other advanced/multimodal recipes currently emit validated `plan_only` configs. See [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md).

</details>

<details>
<summary><strong>2. Weight Surgery &amp; Multi-Adapter Merging details</strong> (O(1)-RAM streaming &amp; algorithms)</summary>

- **Out-of-Core `.safetensors` Streaming:** Edit sharded checkpoints in `32 MiB` blocks (`256 KiB` pure-stdlib fallback without NumPy) without loading the full model into RAM.
- **Surgical & Steering Operations:** `weights_inspect`, `weights_edit`, `weights_stream_bake`, `vector_inspect`, `vector_edit`, **subspace & attention-head orthogonalization** with row-norm restoration (`orthogonalize_subspace_matrix`, `orthogonalize_attention_heads`), and **LASER** rank reduction with Pareto sweeps.
- **Conflict-Aware LoRA Merging:** Combine competing adapters using **`TSV-M`** (polar whitening + Super-Weight Guard + calib Pareto sweep), **`ISO-C`**, **`TIES`**, and **`DARE`** rescaling — plus isolated `MergeKit Preview` copies and streaming SHA-256 verification.

</details>

<details>
<summary><strong>3. Forge Impact details</strong> (CLI commands, statistics &amp; closed-loop guardrails)</summary>

- **Full CLI (`dforge impact`):** `list`, `import`, `xray`, `eval-ingest`, `eval-run`, `calibrate-aa`, `compare`, `gate`, `report`, and `sweep`.
- **2×2 Paired Matrix & Real Statistics:** Tracks `pass→pass`, `fail→pass`, `pass→fail`, and `fail→fail`; computes **McNemar p-value**, **paired bootstrap 95% CI**, clustered `source_group_id` checks, and **A/A noise-band calibration**.
- **Model X-Ray & LoRA Sweeps:** Inspects tensor counts and `NaN`/`Inf` integrity across base/adapter/GGUF bytes, marks stale evals automatically after scale changes, and verifies the exact SHA-256 digest of the release artifact.
- **Closed-Loop Guardrails (`v1.4.1`):** Clickable **Fixed / Regressed / Unchecked** counters, `score_source` provenance badges (`live_eval` / `machine_run` / `user_imported`), swap blocks (stale, SHA-256 mismatch, missing holdout, noise band), rollback preserving `previous_artifact_ref`, send-back to Behavior Lab, and deterministic CI exit codes (`0` = `PASS`, `1` = `FAIL`, `2` = `INCONCLUSIVE`).

</details>

<details>
<summary><strong>4. Paper2Exec details</strong> (4-step sandboxed workflow &amp; MCP/CLI)</summary>

Strictly separates the **Compilation Layer (external AI Agent via MCP/CLI)** from the **Execution Layer (fail-closed OS Sandbox)**. Incoming PDFs, LaTeX archives, URLs, and repos are parsed offline as untrusted evidence — destructive shell commands, `pip install`, `eval`/`exec`, and prompt injection patterns are flagged and blocked.

1. **Connect Agent:** Attach Claude Desktop, Cursor, Codex, or the built-in Agent CLI via `dataforge-desktop --cli mcp --profile paper2exec` (or CLI).
2. **Review Claims & Math:** Check extracted claims, evidence spans, math anchors, symbol bindings, assumption & discrepancy ledgers, source fidelity levels, and experiment branches without losing history.
3. **Approve & Sandbox:** Explicit human approval is required before execution runs inside the OS sandbox under time/resource budgets with formal and smoke checks.
4. **Export / Handoff (optional):** Export a portable **Paper2Skill** bundle preserving citations and licenses, or hand off validated specs to **Model Studio** (`local_mps`, `local_ssh`, `colab`, `kaggle`).

Offline parsing, deterministic simulations, branching, and approval gates work natively today; compiling new external papers uses your connected agent and human approval (see [`docs/mcp.md`](docs/mcp.md) for Paper2Exec MCP setup).

</details>

<details open>
<summary><strong>Desktop Showcase</strong> (`Terminal-Hybrid UI` · Paper2Exec, Model Studio, Local AI &amp; Forge Impact)</summary>

| Paper2Exec · Multi-Source Import &amp; MCP/CLI (Dark) | Model Studio · LoRA/QLoRA &amp; Cloud GPU (Dark) |
| :---: | :---: |
| ![DataForge Paper2Exec Dark](docs/assets/screenshot-paper2exec-dark.png) | ![DataForge Model Studio Dark](docs/assets/screenshot-studio-dark.png) |

| Local AI · Chat &amp; Model Rail (Dark) | Forge Impact · X-Ray &amp; Regression Gate (Light) |
| :---: | :---: |
| ![DataForge Local AI Dark](docs/assets/screenshot-local-serve-dark.png) | ![DataForge Forge Impact Light](docs/assets/screenshot-eval-light.png) |

</details>

---

## Benchmark: Fine-Tuning & Weight Surgery vs. LLaMA-Factory

**Bottom line:** On the exact same zero-leakage dual-task benchmark (`Qwen/Qwen3-4B-Instruct-2507`, NVIDIA A100-SXM4-40GB — **Japanese → Vietnamese Translation** + **Text-to-SQL**), DataForge's trained specialists match full single-task performance, and **`M3_DataForge_TSV_Surgery`** **beats both standard LLaMA-Factory merge baselines with statistical significance** — even surpassing both single-task specialists simultaneously:

- **`+8.5 pp` SQL Exact Match** vs. `LLaMA-Factory LinearAvg` (**80.5%** vs. 72.0%, `McNemar p = 0.0033`)
- **`+5.5 pp` SQL Exact Match** vs. `LLaMA-Factory LinearSum` (**80.5%** vs. 75.0%, `McNemar p = 0.0127`)
- **Higher JA→VI translation quality:** `28.404` `chrF++` / `10.606` `BLEU` vs. `27.990 / 9.857` (`LinearAvg`) and `27.377 / 8.922` (`LinearSum`)
- **`101.18%` Joint Gain Retention** (`41.992` Joint Harmonic — highest of all 7 arms) in **`22.12s`** with **`-14.45%` Anchor ΔPPL** (`Gate: PASS`)

> **Legend:** `↑` Higher is better · `↓` Lower is better · Reproduce summary statistics via `examples/reproduce_pillar_a_stats.py`

| Variant | JA chrF++ `↑` | JA BLEU `↑` | JA PPL `↓` | SQL Exact Match `↑` | SQL Token F1 `↑` | SQL PPL `↓` | Joint Harmonic `↑` | Joint Retention `↑` | Anchor ΔPPL `↓` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Base` (Untrained) | 25.243 | 7.834 | 82.19 | 3.5% | 0.7749 | 8.58 | 6.148 | 0.00% | 0.00% | PASS |
| `M_Spec_JA2VI` (JA→VI only) | 28.351 | 11.205 | 6.27 | 3.5% | 0.7802 | 1.63 | 6.231 | 50.00% | -15.14% | PASS |
| `M_Spec_SQL` (SQL only) | 24.787 | 6.843 | 18.99 | 80.0% | 0.9807 | 1.03 | 37.847 | 42.66% | -9.29% | PASS |
| `M1_LLaMAFactory_LinearAvg` (0.5A + 0.5B) | 27.990 | 9.857 | 7.03 | 72.0% | 0.9693 | 1.05 | 40.309 | 88.96% | -12.94% | PASS |
| `M1b_LLaMAFactory_LinearSum` (1.0A + 1.0B) | 27.377 | 8.922 | 6.32 | 75.0% | 0.9750 | 1.04 | 40.112 | 81.06% | -17.05% | PASS |
| **`M3_DataForge_TSV_Surgery`** (TSV-M, α=0.90) | **28.404** | **10.606** | 6.43 | **80.5%** | **0.9817** | **1.03** | **41.992** | **101.18%** | -14.45% | PASS |
| `M3b_DataForge_TIES_Surgery` (TIES, α=1.20) | 27.821 | 10.312 | **6.27** | 75.5% | 0.9763 | 1.04 | 40.660 | 88.53% | -16.80% | PASS |

<details>
<summary><strong>Experimental setup, statistical significance tests &amp; real output examples</strong></summary>

#### 1. Zero-Leakage Setup
- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (`bf16`, LoRA `r=16`, `lora_alpha=32`, 7 target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Task 1 (JA→VI real-world subtitle corpus):** `16,872` train (streams 1–14), `64` calib (streams 15–17), `200` test (streams 18–20). Trained `Adapter_A_JA2VI` (`400` steps, `424.9s`).
- **Task 2 (Text-to-SQL — `b-mc2/sql-create-context`):** `8,000` train, `64` calib, `200` test (strictly disjoint by index). Trained `Adapter_B_SQL` (`350` steps, `371.3s`).
- **Base Anchor:** `48` general-domain prompts checking capability preservation (`ΔPPL_base ≤ +25%`).
- **Full-model weight surgery runtime (`TSV-M` + `TIES` across all layers):** `22.12s`.

#### 2. Paired Statistical Significance (`n = 200` per task)

| Comparison | SQL EM Wins / Losses `↑` | McNemar p-value `↓` | SQL Token F1 Δ `↑` (95% CI) | JA chrF++ Δ `↑` (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`M3_DataForge_TSV_Surgery` vs `M1_LLaMAFactory_LinearAvg`** | **24 / 7** | **`0.003327`** (p < 0.005) | **+0.0124** `[+0.0047, +0.0210]` | +0.248 `[-1.945, +2.422]` |
| **`M3_DataForge_TSV_Surgery` vs `M1b_LLaMAFactory_LinearSum`** | **14 / 3** | **`0.012726`** (p < 0.02) | **+0.0067** `[+0.0021, +0.0119]` | +0.842 `[-1.502, +3.193]` |
| `M3b_DataForge_TIES_Surgery` vs `M1_LLaMAFactory_LinearAvg` | 11 / 4 | `0.118469` | +0.0070 `[+0.0011, +0.0137]` | -0.165 `[-2.440, +1.930]` |
| `M3b_DataForge_TIES_Surgery` vs `M1b_LLaMAFactory_LinearSum` | 7 / 6 | `1.0` | +0.0014 `[-0.0041, +0.0066]` | +0.430 `[-1.681, +2.567]` |

#### 3. Real Output Examples (`LinearAvg` vs. `DataForge TSV-M`)
1. **Text-to-SQL (`LinearAvg` hallucinates `COUNT(...)`, `TSV-M` stays exact):**
   - **Prompt:** *how many match points rotherham lose*
   - **Gold:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT COUNT(match_points) FROM table_27987767_2 WHERE losers = "Rotherham"` *(Wrong)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"` *(Exact Match)*
2. **Text-to-SQL (`LinearAvg` drops string quotes on `"1963"`, `TSV-M` preserves schema types):**
   - **Prompt:** *What's the sum of points for the 1963 season when there are more than 30 games?*
   - **Gold:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT SUM(points) FROM table_name_8 WHERE season = 1963 AND games > 30` *(Wrong)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30` *(Exact Match)*
3. **JA→VI Translation (37 cases where `TSV-M` beats `LinearAvg` by `> 10 chrF++`):**
   - **JP:** 「ママ今危険人物になってるから」 (*Ref:* `Giờ mẹ đang thành đối tượng nguy hiểm đấy.`)
   - **`M1_LLaMAFactory_LinearAvg`:** `Mẹ ơi, giờ mẹ đang trở thành một nhân vật nguy hiểm rồi.`
   - **`M3_DataForge_TSV_Surgery`:** `Mẹ nay đã trở thành đối tượng nguy hiểm rồi.`

**How to read the metrics:** `chrF++`/`BLEU` measure translation match (`chrF++` captures Vietnamese morphology better); `PPL` measures answer perplexity (lower is better); `SQL EM`/`Token F1` measure exact/partial query accuracy; `Joint Harmonic`/`Retention` measure combined two-task gain (`100%` = zero forgetting, `>100%` = positive transfer); `Anchor ΔPPL` checks base knowledge safety (`PASS` if `≤ +25%`). See [`CHANGELOG.md#pillar-a-multi-task-benchmark`](CHANGELOG.md#pillar-a-multi-task-benchmark).

</details>

### Interactive Demo · Why Forge Impact blocks a model that scored higher

In this synthetic example, total correct answers rose from **16 to 19 / 24**. Five improved, **but two previously correct answers broke** (`8.33%` regression > `2%` limit), so Forge Impact returned **`FAIL`** — no GPU or download required.

[Read the report on GitHub](docs/CASE_STUDIES.md#sample) · [Download offline HTML](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/docs/assets/forge-impact.html) · [Run cases 01–04](examples/case_studies/README.md)

---

## Why DataForge?

Need **multi-node clusters, Megatron/FSDP, or large RLHF/GRPO sweeps**? Use **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)**, **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)**, or **[TRL](https://github.com/huggingface/trl)** directly.

Need to go from **raw local files → QA-reviewed dataset → LoRA / steering / O(1)-RAM weight surgery → regression-gated GGUF/HF export** on one workstation or Google Colab? That is exactly what **DataForge** is built for.

| Capability | `LLaMA-Factory` / `Axolotl` | `Unsloth` / Colab Notebooks | `LM Studio` / `Ollama` | **DataForge** |
| :--- | :--- | :--- | :--- | :--- |
| **Messy Files → Clean Dataset** | Expects pre-formatted JSONL/HF | Ad-hoc cells per notebook | Inference only | **Local ingest, QA, human review & SQLite lineage** |
| **Footprint & Setup** | Heavy PyTorch/CUDA/Gradio stack | Browser tabs, brittle cell state | Native GUI, no training | **~20 MB native Tauri app** (external ML venv/Colab) |
| **O(1)-RAM Weight Surgery & Merging** | Basic linear merge / training | Manual hooks; RAM spikes | Quantized inference only | **32 MiB `.safetensors` streaming, `TSV-M`/`TIES`/`DARE`, steering** |
| **Paired Regression Gate** | Aggregate metrics only | Manual eval notebooks | None | **Forge Impact `2×2` matrix, X-Ray, McNemar & CI exit codes** |
| **Local + Cloud Switching** | Mostly server YAML/WebUI | Cloud-only notebooks | Local only | **One workspace: MLX / CUDA / MPS / SSH / Colab** |
| **AI-Agent Operability** | Form-heavy WebUI / huge YAML | Hard to automate notebooks | GUI-first | **Native stdio MCP (`--cli mcp`) + `--json` CLI contracts** |

---

## Installation

### Desktop App (`v1.5.1`)

Download the latest published build from [GitHub Releases (`latest`)](https://github.com/rikkurea-boop/DataForge/releases/latest) or use direct links matching `pyproject.toml` (`1.5.1`):

| Platform | Architecture | Installer / Direct Download (`v1.5.1`) | First-Launch Notes |
| :--- | :--- | :--- | :--- |
| **macOS** | Apple Silicon (`arm64`) | [`DataForge_1.5.1_aarch64.dmg`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_aarch64.dmg) | Ad-hoc signed — right-click `DataForge.app` → **Open** (or `xattr -cr /Applications/DataForge.app`) |
| **Windows** | `x64` | [`DataForge_1.5.1_x64-setup.exe`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_x64-setup.exe) · [`DataForge_1.5.1_x64_en-US.msi`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_x64_en-US.msi) | WebView2 bootstrapper included; if SmartScreen prompts, choose **More info → Run anyway** |
| **Linux** | `x64` (`amd64`) | [`DataForge_1.5.1_amd64.deb`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_amd64.deb) · [`DataForge_1.5.1_amd64.AppImage`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_amd64.AppImage) | `.deb`: `sudo apt install ./DataForge_1.5.1_amd64.deb` · `.AppImage`: `chmod +x` (WebKitGTK 4.1) |

Verify `v1.5.1` downloads with [`SHA256SUMS.txt`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/SHA256SUMS.txt) and [`SHA256SUMS.txt.minisig`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/SHA256SUMS.txt.minisig) (plus SLSA build provenance). Always check [`releases/latest`](https://github.com/rikkurea-boop/DataForge/releases/latest) for the newest published Desktop build.

### CLI & Python Package (`dataforge-workbench` `1.5.1`)

Requires **Python 3.11+** (macOS, Linux, Windows):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install dataforge-workbench
dforge impact --help
```

To install from a local checkout, run `python -m pip install .` from the repo root. For local GPU/MPS execution in `DataForge.app`, point **Local Python Path** to a venv with PyTorch, Transformers, PEFT, TRL, and Safetensors.

<details>
<summary>Optional extras (PDF/DOCX parsing, Whisper ASR, NLLB translation)</summary>

For document extras, run from the repo root. The pinned Pillow source includes the fix for CVE-2026-137940 and requires a C compiler, JPEG and zlib headers; plain PyPI installs do not automatically receive this patch.

```bash
python -m pip install -r requirements-pillow.txt "dataforge-workbench[docling]"        # PDF/DOCX/PPTX parsing
python -m pip install -r requirements-pillow.txt "dataforge-workbench[unstructured]"   # Fallback document parsing
python -m pip install "dataforge-workbench[asr]"            # Local Whisper transcription
python -m pip install "dataforge-workbench[nllb]"           # Local NLLB translation
```

</details>

---

## Quick Start

These two starter flows are **independent** — plain notes cannot be passed directly to SFT fine-tuning. Sample files live in [`examples/`](examples/README.md).

### Flow A: Prepare & Export Plain Notes (`sample_notes.txt`)

```bash
dataforge init --workspace ./my-workspace
dataforge run --workspace ./my-workspace --source ./examples/sample_notes.txt --profile text
dataforge status --workspace ./my-workspace
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
```

**Expected:** `counts.accepted = 1`, `exports.train.record_count = 1`, `validation = 0`, `test = 0`. Passing this plain-text manifest into `dataforge studio finetune` intentionally fails with `DF812 INSTRUCTION_TARGET_MISSING` — use **Flow B** for SFT training.

### Flow B: Import SFT Pairs & Export a Training Notebook (`sample_sft_vi.jsonl`)

- **Desktop App:** **Data → Quick import...** → `examples/sample_sft_vi.jsonl`
- **Desktop CLI binary:** `dforge studio pairs-import ./examples/sample_sft_vi.jsonl --workspace ./my-workspace` *(Desktop Rust binary only; not in the Python package)*
- **Python API (works on PyPI-only installs):**

```bash
python -c "import json; from dataforge_workbench.studio.pairs import import_sft_pairs_file; print(json.dumps(import_sft_pairs_file('./my-workspace', './examples/sample_sft_vi.jsonl', task_type='classification'), ensure_ascii=False, indent=2))"
```

**Expected for `sample_sft_vi.jsonl`:** `accepted_count = 6`, `task_type = "classification"`, `label_counts = {"ky_thuat": 2, "tai_khoan": 2, "thanh_toan": 2}`, `split_counts = {"train": 6, "validation": 0, "test": 0}`, `eval_count = 0`, with `NO_EVAL_SPLIT` in `qa_warnings`.

```bash
# Optional: Google OAuth Desktop credentials for Colab
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Launch fine-tuning with the Flow B manifest (NOT Flow A)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest SFT_MANIFEST_ARTIFACT_ID \
  --execution-mode notebook_fallback

# Extract a contrastive steering vector
dataforge studio pairs-add \
  --workspace ./my-workspace \
  --trait concise \
  --prompt "Explain KV cache." \
  --positive "Concise summary with memory formula." \
  --negative "Long rambling introduction."

dataforge studio steer-extract \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --trait concise
```

Run exported GGUF models with Ollama (`ollama create my-model -f ./studio/exports/my-model.Modelfile && ollama run my-model`), or load `hf_merged` directly with `mlx_lm` / `ct2-transformers-converter`.

---

## What's New in `v1.5.1`

- **Paper2Exec Offline Sandbox Autonomy:** Human-granted broker-signed `sandbox_auto` policy (`allow_network=False`) via Desktop toggle or CLI (`autonomy-get` / `autonomy-set`), real offline OS-sandbox `unittest` runner, fail-closed policy revocation, automatic broker receipt signing & `SPEC_LOCKED → VERIFIED` claim promotion, read-only MCP `autonomy_status`, and Paper2Skill `--overwrite` with verified check counts.
- **Desktop UI v3/v4 Polish & Unified Settings:** 5-tab `UnifiedSettingsPage`, `ModelsHubPage`, 3-tab `ProLabsPage`, aligned 5-column `RunHistory` table and dark `ForkTree` grid, Light/Dark/Warm Forge themes, Simple/Pro mode parity, and 219+ EN/VI copy updates.
- **Paper2Exec, Paper2Skill & MCP Fixes:** 7 live MCP/ingest/decision/compatibility fixes, `local_repo` directory ingestion fix, Paper2Skill reference test import/scalar cell/title/multi-source citation fixes, and CI stability hardening.

### Previously in `v1.5.0`

- **Simple Mode / Pro Mode (`Chế độ Đơn giản / Chuyên sâu`):** Switch seamlessly between a streamlined guided flow (common presets & safe defaults) and full Pro controls (18 training hyperparameters, advanced quantization, Dense → MoE splitting, and custom format specs).
- **Universal Model Format Converter & Recipe Learner:** Convert checkpoints across **GGUF** (incl. dynamic `--tensor-type`), **MLX** (incl. mixed-bit `quant_predicate`), **LoRA merge → SafeTensors**, **INT8 / NF4 / FP8**, **ONNX / CoreML**, **Diffusion FP8**, **AWQ / GPTQ / EXL2**, and **Dense → MoE** (`NEEDS_HEALING` guard). Includes a pure-stdlib **Compression Recipe Learner** (inspects GGUF v2/v3 headers, MLX/HF configs, and READMEs) and **DequantizeBridge** with Auto Up-bit double-quantization guard.
  - *Measured on `Qwen2.5-0.5B-Instruct` (BF16):* GGUF Dynamic Q4 (`unsloth_dynamic_q4`) cut PPL loss by **65%** vs. uniform `Q4_K_M` (`+0.99%` vs. `+2.83%`); MLX Mixed-Bit HQ cut KL divergence by **52%** vs. uniform 4-bit (`0.2009` vs. `0.4203`); `qint8_g64` reduced a sample BF16 projection by **46.86%** (`cosine = 0.999975`, `rmse = 0.000469`).
- **Model Format SDK v1 (Declarative & Isolated Extensibility):**
  - Lossless `indexed_v1` container with aligned blocks, end-of-file SHA-256 index, and verified SafeTensors streaming restore.
  - Pure-Python SDK + conformance suite + sample `DFX2` external adapter (model files can never auto-register code).
  - Subprocess-isolated adapter worker (`python -I`, SHA-256 digest pinning, timeout/quota/`setrlimit`, workspace path confinement).
  - Unified CLI (`dataforge convert format-*`), MCP actions under `dataforge_eval` (18 default tools: 17 core + `dataforge_research`), Desktop **Format Spec Designer** (Light/Dark/Amber theme parity), and budget-aware **Pareto candidate search**.

### Previously in `v1.4.1`

- **Closed-Loop Behavior Lab ↔ Forge Impact:** Single-transaction batch import, persisted revoke approval, direct SFT/DPO/ORPO handoff without holdout leakage, clickable **Fixed / Regressed / Unchecked** counters, `score_source` badges, swap blocks, rollback, and send-back to Behavior Lab.
- **Honest Execution & Evaluation:** 9 `plan_only` recipes separated from real executors, opt-in `llm.sft_rslora.v1` (`experimental_opt_in`, pending GPU run), nDCG duplicate & GRPO `bool` fixes, and 3-dimension acceptance (`structure_status` / `reload_status` / `inference_status`).
- **Safety & Diagnostics:** Atomic SHA-256 `AutoRepair`, isolated `MergeKit Preview` copies, scrubbed `notebook_sync` JSON literals, redacted `llama-server` startup diagnostics, and `examples/reproduce_pillar_a_stats.py`.

See [`CHANGELOG.md`](CHANGELOG.md) for full release notes and [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md) for hardware evidence.

---

## Maturity, Build & Security

| Maturity | Scope |
| --- | --- |
| **Stable** | Workspace init, text ingest, dataset QA/export, offline Eval Lab rubric scoring |
| **Beta** | Desktop, MCP (`--cli mcp`, 18 default tools [17 core + `dataforge_research`] over **108 Live IPC RPCs** / 109 methods incl. `shutdown`), Hub, Local Serving (GGUF/HTTP), VRAM estimates, presets, text LoRA (SFT/DPO/ORPO), MLX, CUDA, SSH, Colab, Forge Impact, GGUF/HF export |
| **Experimental** | VLM, Whisper LoRA (CUDA Preview), steering, weight edits, LoRA scale sweeps, `llm.sft_rslora.v1` |

- **Security & Privacy:** OAuth tokens stay in `<workspace>/.secrets/` (`0600`) and are redacted from logs; direct BYO-account Colab with auto shutdown; generated runners enforce `use_safetensors=True` and `trust_remote_code=False`; Desktop ships pure Python stdlib only.
- **Build from Source** (Node.js, Rust, Python 3.12.14 — see [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)):
  `cd apps/desktop && npm ci && python3 scripts/bootstrap_sidecar_build_env.py && npm run build:release`

---

## Documentation & License

- [Examples (`examples/`)](examples/README.md) · [Forge Impact Case Studies](docs/CASE_STUDIES.md)
- [Native MCP Server Guide (`docs/mcp.md`)](docs/mcp.md) *(Desktop Rust binary `--cli mcp`, not in the Python package)*
- [Stability & Contracts (`docs/STABILITY.md`)](docs/STABILITY.md) · [Hardware Support Matrix (`docs/SUPPORT_MATRIX.md`)](docs/SUPPORT_MATRIX.md) · [Desktop Release Guide](docs/DESKTOP_RELEASE.md)
- [Roadmap](docs/ROADMAP.md) · [Discussions](https://github.com/rikkurea-boop/DataForge/discussions) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md)
- Licensed under [Apache License 2.0](LICENSE)
