[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/rikkurea-boop/DataForge?color=brightgreen)](https://github.com/rikkurea-boop/DataForge/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-macOS%20%7C%20Windows%20%7C%20Linux-black.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** is a local-first workbench built around four connected pillars: **Data Preparation & Behavior Lab**, **Fine-Tuning & O(1)-RAM Weight Surgery (Model Studio)**, **Forge Impact** (paired regression gating), and **Paper2Exec** (turning research papers into sandbox-verified experiments). Go from raw files to verified GGUF or Hugging Face exports on your own machine or Google Colab.

### What's new in `v1.4.1` (Latest)

- **Closed-Loop Model Verification & Guardrails:** Hardened Behavior Lab (`saved_answer_diff` vs. `model_rerun`, single-transaction batch import, persisted revoke approval, direct SFT/DPO/ORPO handoff to Model Studio without holdout leakage) and Forge Impact (clickable **Fixed / Regressed / Unchecked** counters, explicit `live_eval` / `machine_run` / `user_imported` provenance badges, stale/mismatch/noise swap blocks, rollback preservation, and send-back to Behavior Lab).
- **Honest Execution & Evaluation Integrity:** Separated 9 `plan_only` multimodal/advanced recipe scripts from real executors, added opt-in `llm.sft_rslora.v1` executor (`experimental_opt_in`, pending real GPU run), removed false `ga`+`planned` contradictions, fixed nDCG duplicate inflation, strict `bool` GRPO validation, empty Video QA/TTS/Diffusion `INCONCLUSIVE` guards, and 3-dimension acceptance checks (`structure_status` / `reload_status` / `inference_status`).
- **Safety, Diagnostics & Reproducibility:** Locked atomic `AutoRepair` with SHA-256 verification and safe undo, isolated `MergeKit Preview` copies with streaming hashing, fixed `notebook_sync` JSON literals & nested secret scrubbing, surfaced redacted `llama-server` startup diagnostics and separated load/first/subsequent latency from quality metrics, updated `README` download parity, expanded CI auto-collection (`+737` tests), and added `examples/reproduce_pillar_a_stats.py`.

See the [changelog](CHANGELOG.md) for release notes, [Support Matrix](docs/SUPPORT_MATRIX.md) for hardware evidence, and [Latest GitHub Release](https://github.com/rikkurea-boop/DataForge/releases/latest) for native macOS, Windows, and Linux installers.

### Forge Impact · Why block a model that got more answers right?

In this synthetic example the score rose from **16 to 19 out of 24**. Five answers improved, but two previously correct answers failed. That is **8.33%** of all pairs, above the 2% limit, so Forge Impact returned **FAIL**. Explore the results without a GPU or model download.

[Read the report on GitHub](docs/CASE_STUDIES.md#sample) · [Download offline HTML](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/docs/assets/forge-impact.html) · [Run the example](examples/case_studies/README.md)

[Latest Release](https://github.com/rikkurea-boop/DataForge/releases/latest) · [Roadmap](docs/ROADMAP.md) · [MCP Guide](docs/mcp.md) · [Discussions](https://github.com/rikkurea-boop/DataForge/discussions) · [Stability & Contracts](docs/STABILITY.md) · [Support Matrix](docs/SUPPORT_MATRIX.md) · [Desktop Build Guide](docs/DESKTOP_RELEASE.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshot-paper2exec-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshot-eval-light.png">
    <img alt="DataForge Desktop — Terminal-Hybrid UI (Paper2Exec, Model Studio, Local AI &amp; Forge Impact)" src="docs/assets/screenshot-paper2exec-dark.png" width="100%">
  </picture>
</p>

<details open>
<summary>Desktop Showcase (`Terminal-Hybrid UI` · Paper2Exec, Model Studio, Local AI &amp; Forge Impact)</summary>

| Paper2Exec · Multi-Source Import &amp; MCP/CLI (Dark) | Model Studio · LoRA/QLoRA &amp; Cloud GPU (Dark) |
| :---: | :---: |
| ![DataForge Paper2Exec Dark](docs/assets/screenshot-paper2exec-dark.png) | ![DataForge Model Studio Dark](docs/assets/screenshot-studio-dark.png) |

| Local AI · Chat &amp; Model Rail (Dark) | Forge Impact · X-Ray &amp; Regression Gate (Light) |
| :---: | :---: |
| ![DataForge Local AI Dark](docs/assets/screenshot-local-serve-dark.png) | ![DataForge Forge Impact Light](docs/assets/screenshot-eval-light.png) |

</details>

---

## Core Pillars

DataForge is built around a closed engineering loop — **curate → fine-tune & edit weights → verify paired impact → reproduce research ideas safely**.

### 1. Model Studio · Fine-Tuning (`SFT / DPO / ORPO · LoRA / QLoRA`)

Fine-tuning is a primary centerpiece of DataForge, designed so you can run reproducible jobs on a laptop, local GPU, SSH server, or your own Google Colab without maintaining sprawling YAML files or Conda stacks:

- **2-Tier Quick / Pro Training Engine:** Start fast in Quick mode or configure **18 Pro hyperparameters** (`ProTrainingConfig`) — including `lora_alpha`, `lora_dropout`, learning-rate schedulers (`linear`, `cosine`, `cosine_with_restarts`, `polynomial`, `constant`, `constant_with_warmup`), optimizers (`adamw_8bit`, `paged_adamw_8bit`, `adamw_torch`, `adamw_torch_fused`, `adafactor`, `sgd`), quantization (`none`, `4bit`, `8bit`), gradient checkpointing (`off`, `standard`, `unsloth`), `neftune_noise_alpha`, `eval_steps`, early stopping, and target module presets (`auto`, `all_linear`, `attention_only`, `attention_mlp`).
- **Pre-flight VRAM Estimator & Versioned Presets:** Check estimated memory before launching (read-only), export/import inert versioned JSON presets (`dataforge.training_preset.v1`), and verify exact runs via deterministic plan digests.
- **Hybrid Compute Backends:** Train locally on **Apple Silicon MLX** (`mlx-lm>=0.32.0`), MPS, CUDA, or CPU; dispatch to **SSH remote GPUs**; or run on **Google Colab** via OAuth 2.0 or exported `.ipynb` notebooks with checkpoint resume and configurable GPU fallback order.
- **Contrastive Steering & Behavior Lab Handoff:** Collect positive/negative pairs, extract contrastive steering vectors, inspect neurons, compare saved vs. rerun outputs (`saved_answer_diff` vs. `model_rerun`), and send approved **SFT / DPO / ORPO** sets straight into Model Studio with holdout leakage blocked.
- **Honest Execution Scope:** Text LoRA/QLoRA (`SFT`, `DPO`, `ORPO`) is active across supported runtimes; `vlm.trl_sft.v1` and `audio.whisper_lora.v1` are **CUDA Preview** (`Windows x64` recorded reload evidence); `llm.sft_rslora.v1` is `experimental_opt_in` (synthetic-verified, pending real GPU run); 9 other advanced/multimodal recipes currently emit validated `plan_only` configs. See [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md).

### 2. Weight Surgery & Multi-Adapter Merging (`O(1)-RAM`)

Beyond standard fine-tuning, DataForge treats model weights as editable, inspectable artifacts — working directly on sharded `.safetensors` files **without loading the full model into RAM**:

- **Out-of-Core Streaming Weight Surgery (`32 MiB` blocks):** Inspect and edit sharded `.safetensors` checkpoints shard by shard (with a pure-stdlib `256 KiB` fallback when NumPy is absent), keeping RAM flat even on large consumer-unfriendly checkpoints.
- **Targeted Editing & Steering Ops:** Inspect and modify adapter/base tensors (`weights_inspect`, `weights_edit`, `weights_stream_bake`), edit steering vectors (`vector_inspect`, `vector_edit`), apply **subspace & attention-head orthogonalization** with row-norm restoration (`orthogonalize_subspace_matrix`, `orthogonalize_attention_heads`), and run **LASER** rank reduction with Pareto sweeps.
- **Conflict-Aware Multi-Adapter Merging:** Merge competing LoRA adapters via **`TSV-M`** (polar whitening + Super-Weight Guard + Eval Lab calib Pareto sweep), **`ISO-C`**, **`TIES`**, and **`DARE`** rescaling — plus isolated `MergeKit Preview` copies and streaming SHA-256 verification.
- **Proof in Practice:** See the **Pillar A Benchmark** immediately below, where `TSV-M` Weight Surgery reaches **`101.18%` Joint Gain Retention** and beats standard LLaMA-Factory `LinearAvg`/`LinearSum` by **+8.5 / +5.5 pp** on SQL Exact Match (`McNemar p < 0.02`).

### 3. Forge Impact · Paired Verification & Regression Gate

Overall averages hide broken answers. **Forge Impact** compares the *exact same* held-out examples before and after any fine-tune, merge, LoRA scale sweep, or quantization export, then gates release automatically:

- **Full Verification Pipeline (`dforge impact`):** `list`, `import`, `xray`, `eval-ingest`, `eval-run`, `calibrate-aa`, `compare`, `gate`, `report`, and `sweep`.
- **2×2 Paired Matrix & Real Statistics:** Tracks every sample across `pass→pass`, `fail→pass`, `pass→fail`, and `fail→fail`, computing **McNemar's p-value**, **paired bootstrap 95% confidence intervals**, clustered `source_group_id` checks, and **A/A noise-band calibration** so noisy gains cannot pass as wins.
- **Model X-Ray & LoRA Scale Sweeps:** Inspects tensor counts and `NaN`/`Inf` integrity across base/adapter/GGUF bytes, sweeps LoRA scales (automatically marking old evals `STALE`), and verifies the exact SHA-256 of the file you plan to ship.
- **Closed-Loop Guardrails (`v1.4.1`):** Desktop UI adds clickable **Fixed / Regressed / Unchecked** counters, explicit `score_source` provenance badges (`live_eval` / `machine_run` / `user_imported`), strict swap blocks (stale, SHA-256 mismatch, missing holdout, noise band), rollback preserving `previous_artifact_ref`, and one-click send-back of regressed examples to Behavior Lab.
- **Offline Reports & CI Exit Codes:** Exports redacted HTML/JSON reports with deterministic exit codes (`0` = `PASS`, `1` = `FAIL`, `2` = `INCONCLUSIVE`) for automated release pipelines.
- **Try it without a GPU:** In the synthetic `16 → 19 / 24` sample above, 5 answers improved while 2 previously correct answers broke (**8.33% regression > 2% limit** → **`FAIL`**). Explore [cases 01–04](examples/case_studies/README.md) or [read the sample report](docs/CASE_STUDIES.md#sample).

### 4. Paper2Exec · Research Paper to Verified Experiment

**Paper2Exec** turns research papers (PDF, LaTeX/archives, URLs, or code repositories) into structured, reproducible experiments — while **strictly separating the Compilation Layer (external AI Agent via MCP/CLI) from the Execution Layer (fail-closed OS Sandbox)**.

- **Never Auto-Executes on Import:** Incoming PDFs, TeX archives, and repos are parsed offline as untrusted text and evidence spans. Potentially dangerous patterns (destructive shell commands, `pip install`, `eval`/`exec`, prompt injection) are flagged and blocked from running automatically.
- **4-Step Desktop Workflow (`schema v2.0`):**
  1. **Connect Agent:** Attach Claude Desktop, Cursor, Codex, or the built-in Agent CLI via `dataforge-desktop --cli mcp --profile paper2exec` (or CLI).
  2. **Review Claims & Math:** Inspect extracted claims, evidence spans, math anchors, symbol bindings, assumption & discrepancy ledgers, source fidelity levels, and experiment branches without losing history.
  3. **Approve & Sandbox:** Nothing executes until a human explicitly approves the compiled bundle; approved runs execute inside the OS sandbox under resource/time budgets with formal and smoke verification checks.
  4. **Export / Handoff (optional):** Export a portable **Paper2Skill** bundle preserving full citations and license attribution, or hand off validated specs to **Model Studio** (`local_mps`, `local_ssh`, `colab`, `kaggle`).
- **Scope Honesty:** Offline parsing, deterministic simulations, branching, and approval gates work natively today; compiling brand-new external papers relies on your connected agent and explicit human approval (see [`docs/mcp.md`](docs/mcp.md) for Paper2Exec MCP setup).

---

## Benchmark: Weight Surgery vs. LLaMA-Factory (Pillar A)

**Core finding:** When merging two conflicting LoRA adapters (**Japanese → Vietnamese Translation** + **Text-to-SQL**) on `Qwen/Qwen3-4B-Instruct-2507` (NVIDIA A100-SXM4-40GB, zero `train`/`calib`/`test` leakage), **`M3_DataForge_TSV_Surgery`** (`TSV-M` polar whitening + Super-Weight Guard + Eval Lab Calib Pareto Sweep, `best_alpha = 0.90`) achieves **`101.18%` Joint Gain Retention** and **statistically significantly outperforms** both standard LLaMA-Factory merge baselines:

- **SQL Exact Match:** **`80.5%`** vs. `72.0%` (`LinearAvg`, **+8.5 pp**, `McNemar p = 0.0033`) and `75.0%` (`LinearSum`, **+5.5 pp**, `McNemar p = 0.0127`).
- **JA→VI Translation (`chrF++` / `BLEU`):** **`28.404 / 10.606`** vs. `27.990 / 9.857` (`LinearAvg`) and `27.377 / 8.922` (`LinearSum`).
- **Joint Harmonic Score & Safety:** **`41.992`** (highest across all 7 arms, outperforming both single-task specialists) with **`-14.45%` Anchor ΔPPL** (`Gate: PASS`).

### 1. Zero-Leakage Experimental Setup

- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (`bf16`, LoRA `r=16`, `lora_alpha=32`, 7 target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Task 1 (JA→VI real-world subtitle corpus):** `16,872` train (streams 1–14), `64` calib (streams 15–17), `200` test (streams 18–20). Trained `Adapter_A_JA2VI` (`400` steps, `424.9s`).
- **Task 2 (Text-to-SQL — `b-mc2/sql-create-context`):** `8,000` train, `64` calib, `200` test (strictly disjoint by index). Trained `Adapter_B_SQL` (`350` steps, `371.3s`).
- **Base Anchor:** `48` general-domain prompts measuring base capability preservation (`ΔPPL_base ≤ +25%`).
- **Full-model weight surgery runtime (`TSV-M` + `TIES` across all layers):** `22.12s`.

### 2. Comprehensive 7-Arm Comparison Table

> **Quick legend:** `↑` = **Higher is better** · `↓` = **Lower is better**

| Variant | JA chrF++ `↑` | JA BLEU `↑` | JA PPL `↓` | SQL Exact Match `↑` | SQL Token F1 `↑` | SQL PPL `↓` | Joint Harmonic `↑` | Joint Retention `↑` | Anchor ΔPPL `↓` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Base` (Untrained) | 25.243 | 7.834 | 82.19 | 3.5% | 0.7749 | 8.58 | 6.148 | 0.00% | 0.00% | PASS |
| `M_Spec_JA2VI` (JA→VI only) | 28.351 | 11.205 | 6.27 | 3.5% | 0.7802 | 1.63 | 6.231 | 50.00% | -15.14% | PASS |
| `M_Spec_SQL` (SQL only) | 24.787 | 6.843 | 18.99 | 80.0% | 0.9807 | 1.03 | 37.847 | 42.66% | -9.29% | PASS |
| `M1_LLaMAFactory_LinearAvg` (0.5A + 0.5B) | 27.990 | 9.857 | 7.03 | 72.0% | 0.9693 | 1.05 | 40.309 | 88.96% | -12.94% | PASS |
| `M1b_LLaMAFactory_LinearSum` (1.0A + 1.0B) | 27.377 | 8.922 | 6.32 | 75.0% | 0.9750 | 1.04 | 40.112 | 81.06% | -17.05% | PASS |
| **`M3_DataForge_TSV_Surgery`** (TSV-M, α=0.90) | **28.404** | **10.606** | 6.43 | **80.5%** | **0.9817** | **1.03** | **41.992** | **101.18%** | -14.45% | PASS |
| `M3b_DataForge_TIES_Surgery` (TIES, α=1.20) | 27.821 | 10.312 | **6.27** | 75.5% | 0.9763 | 1.04 | 40.660 | 88.53% | -16.80% | PASS |

**How to read the metrics:**
- **`JA chrF++ ↑` / `JA BLEU ↑`:** Translation similarity to human references (`chrF++` is more sensitive to Vietnamese morphology).
- **`JA PPL ↓` / `SQL PPL ↓`:** Perplexity on reference answers (lower = more confident, fluent outputs).
- **`SQL Exact Match ↑` / `SQL Token F1 ↑`:** Exact query match rate and partial SQL token/column overlap (`0`–`1`).
- **`Joint Harmonic ↑` / `Joint Retention ↑`:** Harmonic mean and retained capability gain across both tasks (`100%` = zero forgetting; `>100%` = positive transfer).
- **`Anchor ΔPPL ↓` & `Gate`:** Perplexity shift on 48 general-domain anchor prompts (`PASS` if `≤ +25%`, blocking capability collapse).

### 3. Paired Statistical Significance Tests (`n = 200` per task)

| Comparison | SQL EM Wins / Losses `↑` | McNemar p-value `↓` | SQL Token F1 Δ `↑` (95% CI) | JA chrF++ Δ `↑` (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`M3_DataForge_TSV_Surgery` vs `M1_LLaMAFactory_LinearAvg`** | **24 / 7** | **`0.003327`** (p < 0.005) | **+0.0124** `[+0.0047, +0.0210]` | +0.248 `[-1.945, +2.422]` |
| **`M3_DataForge_TSV_Surgery` vs `M1b_LLaMAFactory_LinearSum`** | **14 / 3** | **`0.012726`** (p < 0.02) | **+0.0067** `[+0.0021, +0.0119]` | +0.842 `[-1.502, +3.193]` |
| `M3b_DataForge_TIES_Surgery` vs `M1_LLaMAFactory_LinearAvg` | 11 / 4 | `0.118469` | +0.0070 `[+0.0011, +0.0137]` | -0.165 `[-2.440, +1.930]` |
| `M3b_DataForge_TIES_Surgery` vs `M1b_LLaMAFactory_LinearSum` | 7 / 6 | `1.0` | +0.0014 `[-0.0041, +0.0066]` | +0.430 `[-1.681, +2.567]` |

> **How to read the tests:** `McNemar p-value < 0.05` confirms DataForge's SQL accuracy gain is **statistically real** rather than random variance; `95% CI` strictly above `0` confirms consistent token-level improvement.

### 4. Real Output Examples (`LinearAvg` vs. `DataForge TSV-M`)

1. **Text-to-SQL (`LinearAvg` hallucinates `COUNT(...)`, `TSV-M` stays exact):**
   - **Prompt:** *how many match points rotherham lose*
   - **Gold:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT COUNT(match_points) FROM table_27987767_2 WHERE losers = "Rotherham"` *(Wrong — injected `COUNT`)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"` *(Exact Match)*
2. **Text-to-SQL (`LinearAvg` drops string quotes on `"1963"`, `TSV-M` preserves schema types):**
   - **Prompt:** *What's the sum of points for the 1963 season when there are more than 30 games?*
   - **Gold:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT SUM(points) FROM table_name_8 WHERE season = 1963 AND games > 30` *(Wrong — unquoted string literal)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30` *(Exact Match)*
3. **JA→VI Translation (37 test cases where `TSV-M` beats `LinearAvg` by `> 10 chrF++`):**
   - **JP:** 「ママ今危険人物になってるから」 (*Ref:* `Giờ mẹ đang thành đối tượng nguy hiểm đấy.`)
   - **`M1_LLaMAFactory_LinearAvg`:** `Mẹ ơi, giờ mẹ đang trở thành một nhân vật nguy hiểm rồi.`
   - **`M3_DataForge_TSV_Surgery`:** `Mẹ nay đã trở thành đối tượng nguy hiểm rồi.`

See [`CHANGELOG.md#pillar-a-multi-task-benchmark`](CHANGELOG.md#pillar-a-multi-task-benchmark) for additional `v1.3.0` release notes.

---

## Features

These readiness labels apply to DataForge `1.4.x` (current repo version: `1.4.1`). Public CLI, Live IPC, MCP, and `.v1` manifest contracts follow [`docs/STABILITY.md`](docs/STABILITY.md).

| Maturity | Scope | What to expect |
| --- | --- | --- |
| Stable | Workspace initialization, text ingest, dataset checks and export, offline rubric scoring | Try these with the sample files without a GPU. |
| Beta | Desktop, advanced CLI, MCP, Hub, Local Serving (GGUF / loopback HTTP gateway), memory estimates (SFT/DPO/ORPO), presets, text LoRA, MLX, CUDA, SSH, Colab, Forge Impact, GGUF/HF export | Check your target environment and reload the exact exported file. |
| Experimental | VLM, Whisper LoRA, steering, weight edits, LoRA scale sweeps | Work on copies and validate results independently. |

- **Dataset preparation:** Ingest text, Markdown, subtitles, documents, or SFT files (`.jsonl`, `.csv`, `.tsv`), run quality checks and human review, and export clean training sets.
- **Hybrid compute:** Run jobs directly on local hardware (**Apple Silicon MLX**, MPS, CUDA, CPU), over **SSH remote GPU**, or on **Google Colab** via OAuth 2.0 or exported `.ipynb` notebooks.
- **Pro Training Engine & steering:** Configure **18 Pro hyperparameters** (`ProTrainingConfig`), estimate memory beforehand with the read-only **Pre-flight VRAM Estimator**, export/import inert versioned JSON presets (`dataforge.training_preset.v1`), and train **SFT, DPO, and ORPO** LoRA/QLoRA adapters through a **2-tier Quick/Pro Desktop UI** with unified deterministic plan digests across CausalLM, Seq2Seq, **Apple Silicon MLX** (`mlx-lm>=0.32.0`), and **Google Colab** (with checkpoint resume and configurable GPU fallback order) — alongside contrastive steering extraction and neuron inspection.
- **Hugging Face Hub & security hardening:** Search, commit-SHA-pin, supply-chain-scan, pull, and push Hub models backed by OS Keychain credential storage and kernel subprocess sandboxing.
- **Low-memory weight surgery:** Edit sharded `.safetensors` checkpoints shard by shard without loading full models into RAM.
- **Evaluation & export:** Run **deterministic Eval Lab rubrics** (including `word_count` ranges and pure-stdlib **WER / CER** speech metrics `max_wer` and `max_cer`), compare multi-run metric & regression diffs, evaluate base/steered/fine-tuned batch prompts, and export standalone **GGUF** (Ollama, `llama.cpp`) or **HuggingFace Merged** (MLX, CTranslate2) models.
- **Zero-bloat core:** Pure Python standard-library core and desktop sidecar; heavy ML dependencies remain in your external Python environment or Colab.
- **Multimodal VLM, Whisper LoRA & Native MCP Server:** Content-addressed multimodal and container-validated `audio_stt` bundle manifests (`studio/bundles.py`), hardened Apache-2.0 `vlm.trl_sft.v1` and **`audio.whisper_lora.v1` (Whisper LoRA CUDA Preview)** recipe compilation with resumable chunked SSH transport, and a built-in pure-Rust Desktop stdio MCP server (`--cli mcp`, 15 compact tools over **96 Live IPC RPCs** / 97 protocol methods incl. `shutdown`; not bundled in the Python package — see [`docs/mcp.md`](docs/mcp.md)).

### Why DataForge? (And When to Use Something Else)

Mature community frameworks already excel at scale: if you need **multi-node GPU cluster runs, Megatron/FSDP, or full RLHF/GRPO sweeps**, use **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)**, **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)**, or **[TRL](https://github.com/huggingface/trl)** directly.

**DataForge** fills a different everyday gap: going from **raw, messy local files → QA-reviewed dataset → LoRA / steering / shard-level weight surgery → GGUF/MLX export** on a single workstation or your own Google Colab, without maintaining brittle Conda/Docker stacks or one-off scripts.

| Workflow Gap | Mature Trainers (`LLaMA-Factory`, `Axolotl`) | Notebook Workflows (`Unsloth` / Colab Scripts) | Inference Apps (`LM Studio`, `Ollama`) | **DataForge** |
| :--- | :--- | :--- | :--- | :--- |
| **Messy Files → Verified Dataset** | Expect pre-formatted JSONL/HF datasets | Ad-hoc parsing cells per notebook | Inference only | **Local ingest** (`.txt`, `.md`, `.srt`, PDF, SFT), deterministic QA, human review & SQLite lineage |
| **Desktop Footprint & Setup** | Heavy Python + CUDA/Gradio dependency tree | Browser tabs, lost cell state, manual downloads | Native GUI, no training/curation | **~20 MB native Tauri app** (pure stdlib sidecar); heavy ML deps stay strictly in your external venv or Colab |
| **Steering & Out-of-Core Weight Surgery** | Focused on LoRA / SFT / alignment training | Manual PyTorch hooks; full-model RAM spikes | Runs quantized models only | **Visual contrastive steering**, multi-layer abliteration & **32 MiB chunked O(1)-RAM `.safetensors` surgery** |
| **Local + Remote Switching** | Primarily local/server YAML or WebUI | Cloud notebook only (copy/paste to switch) | Local inference only | **One workspace** switching cleanly between Apple Silicon MPS / CUDA / CPU and **BYO Google Colab** (OAuth or `.ipynb`) |
| **AI-Agent Operability** | Fragile WebUI forms or sprawling YAML | Interactive notebook UI, hard for agents | GUI-first | **Ships with `dforge -c agent-brief`** + `--json` CLI/RPC contracts so external coding agents can operate it reliably |

---

## Installation

### Desktop App (macOS, Windows & Linux)

Installers are built natively per OS via [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml). Download the latest published build from [GitHub Releases (`latest`)](https://github.com/rikkurea-boop/DataForge/releases/latest), or use the `v1.4.1` direct links below (matching `pyproject.toml`), or build locally from source:

| Platform | Architecture | Installer / Direct Download (`v1.4.1`) | First-Launch Notes |
| :--- | :--- | :--- | :--- |
| **macOS** | Apple Silicon (`arm64`) | [`DataForge_1.4.1_aarch64.dmg`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_aarch64.dmg) | Ad-hoc signed — right-click `DataForge.app` → **Open** (or `xattr -cr /Applications/DataForge.app`) |
| **Windows** | `x64` | [`DataForge_1.4.1_x64-setup.exe`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_x64-setup.exe) · [`DataForge_1.4.1_x64_en-US.msi`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_x64_en-US.msi) | WebView2 bootstrapper included; if SmartScreen prompts on this unsigned build, choose **More info → Run anyway** |
| **Linux** | `x64` (`amd64`) | [`DataForge_1.4.1_amd64.deb`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_amd64.deb) · [`DataForge_1.4.1_amd64.AppImage`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_amd64.AppImage) | `.deb`: `sudo apt install ./DataForge_1.4.1_amd64.deb` · `.AppImage`: `chmod +x` and run (requires WebKitGTK 4.1) |

Verify downloaded installers against [`SHA256SUMS.txt`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/SHA256SUMS.txt) and [`SHA256SUMS.txt.minisig`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/SHA256SUMS.txt.minisig) (plus SLSA build provenance). Note: direct-download links above are synchronized to `pyproject.toml` (`1.4.1`); if tag `v1.4.1` has not yet finished publishing in your release channel, use [`releases/latest`](https://github.com/rikkurea-boop/DataForge/releases/latest) and verify asset filenames and checksums on the published release page. Intel macOS (`x86_64`) and Linux `arm64` can be built natively from source using the instructions below.

### CLI & Python Package (`dataforge-workbench`)

Requires **Python 3.11+** (works natively on **macOS**, **Linux**, and **Windows**):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install dataforge-workbench
dforge impact --help
```

To install your checkout instead, use `python -m pip install .` from the repository root.

Optional CLI extras (install only what you need):

For document extras, run the commands from the repository root. The pinned Pillow source includes the fix for CVE-2026-137940 and requires a C compiler, JPEG and zlib development headers. Plain PyPI installs and existing environments do not automatically receive this patch.

```bash
python -m pip install -r requirements-pillow.txt "dataforge-workbench[docling]"        # PDF/DOCX/PPTX parsing
python -m pip install -r requirements-pillow.txt "dataforge-workbench[unstructured]"   # Fallback document parsing
python -m pip install "dataforge-workbench[asr]"            # Local Whisper transcription
python -m pip install "dataforge-workbench[nllb]"           # Local NLLB translation
```

For local GPU/MPS execution in `DataForge.app`, point **Local Python Path** to a Python environment with PyTorch, Transformers, PEFT, TRL, and Safetensors.

---

## Quick Start

These two starter flows are **independent** — plain notes cannot be passed directly to SFT fine-tuning. Runnable sample inputs (`sample_notes.txt`, `sample_sft.jsonl`, `sample_sft_vi.jsonl`, and `sample_steering_pairs.jsonl`) live in [`examples/`](examples/README.md) (PyPI installs do not bundle `examples/`; save files locally if needed).

### Flow A: Prepare & Export Plain Notes (`sample_notes.txt`)

Run from the repository root (or save [sample_notes.txt](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/examples/sample_notes.txt) to `./examples/sample_notes.txt`):

```bash
dataforge init --workspace ./my-workspace
dataforge run --workspace ./my-workspace --source ./examples/sample_notes.txt --profile text
dataforge status --workspace ./my-workspace
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
```

**Expected result:** `counts.accepted = 1`, `exports.train.record_count = 1`, `validation = 0`, `test = 0`.

> **Note (`DF812 INSTRUCTION_TARGET_MISSING`):** Plain-text notes have no instruction/output pairs. Passing the `manifest_artifact_id` from Flow A into `dataforge studio finetune` fails with `DF812 INSTRUCTION_TARGET_MISSING`. To create an SFT training notebook, import an instruction-target dataset using **Flow B** below.

### Flow B: Import SFT Pairs & Export a Training Notebook (`sample_sft_vi.jsonl`)

Start with an SFT `.jsonl`, `.csv`, or `.tsv` file that has paired input/output columns (for example [sample_sft_vi.jsonl](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/examples/sample_sft_vi.jsonl), 6 Vietnamese support-ticket classification rows):

- **Desktop App:** Go to **Data → Quick import...** and select `examples/sample_sft_vi.jsonl`.
- **Desktop CLI binary:** `dforge studio pairs-import ./examples/sample_sft_vi.jsonl --workspace ./my-workspace` (only available on the Desktop Rust binary, not the Python package).
- **Python API (works with PyPI-only install):**

```bash
python -c "import json; from dataforge_workbench.studio.pairs import import_sft_pairs_file; print(json.dumps(import_sft_pairs_file('./my-workspace', './examples/sample_sft_vi.jsonl', task_type='classification'), ensure_ascii=False, indent=2))"
```

**Expected result for `sample_sft_vi.jsonl`:** `accepted_count = 6`, `task_type = "classification"`, `label_counts = {"ky_thuat": 2, "tai_khoan": 2, "thanh_toan": 2}`, `split_counts = {"train": 6, "validation": 0, "test": 0}`, `eval_count = 0`. Because fewer than 20 rows are present, all 6 go to `train` and `qa_warnings` includes `NO_EVAL_SPLIT` (no holdout split yet) plus `CLASSIFICATION_LABEL_DISTRIBUTION` and classification-aware `SMALL_DATASET` (no misleading translation-length warning).

Use the `manifest_artifact_id` returned by **Flow B** to generate a Colab `.ipynb` notebook (or omit `--execution-mode notebook_fallback` after configuring Colab OAuth):

```bash
# Optional: authenticate with your own Google OAuth Desktop credentials for Colab
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Launch fine-tuning using the SFT manifest from Flow B (NOT Flow A)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest SFT_MANIFEST_ARTIFACT_ID \
  --execution-mode notebook_fallback

# Extract a steering vector and compare outputs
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

> Local MPS/CUDA/CPU execution, streaming weight surgery, weight/vector inspection, batch evaluation, and model export are available through `DataForge.app` and the `StudioService` Python API.

### Run Exported Models

```bash
# Ollama (GGUF export)
ollama create my-model -f ./studio/exports/my-model.Modelfile
ollama run my-model
```

Exported `hf_merged` directories can be loaded directly with `mlx_lm` or converted with `ct2-transformers-converter`.

---

## Build from Source

Requires Node.js, Rust, and Python 3.12.14 on the target OS (**macOS**, **Windows**, or **Linux**, see [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)):

```bash
cd apps/desktop
npm ci
python3 scripts/bootstrap_sidecar_build_env.py   # Windows: python scripts\bootstrap_sidecar_build_env.py
npm run build:release
```

---

## Security & Privacy

- **Local credentials:** OAuth secrets and tokens are stored only in `<workspace>/.secrets/` (`0600`) and redacted from logs and diagnostics.
- **Direct BYO-account Colab:** Connects directly to your own Google account with automatic VM shutdown after jobs finish.
- **Isolated runtime:** The packaged desktop app bundles only pure Python stdlib; uninstalling the app leaves your workspaces and exported models intact.
- **Fail-closed runner & preset hardening:** Generated training runners enforce `use_safetensors=True` and `trust_remote_code=False`, block `.bin`-only VLM checkpoints and already-quantized MLX checkpoints before loading, validate inert JSON presets with depth/boolean/surrogate guards, and pass static + dynamic pure-stdlib contract checks.

---

## Documentation & License

- [Quick-Start Examples (`examples/`)](examples/README.md) — Runnable sample text, SFT JSONL, and contrastive steering pairs
- [Native MCP Server Guide (`docs/mcp.md`)](docs/mcp.md) — Connect Claude Desktop, Cursor, Antigravity, VS Code, or Codex via the Desktop Rust binary (`--cli mcp`, not in the Python package)
- [Stability, Frozen Contracts & SemVer Policy (`docs/STABILITY.md`)](docs/STABILITY.md)
- [Hardware & OS Support Matrix (`docs/SUPPORT_MATRIX.md`)](docs/SUPPORT_MATRIX.md)
- [Cross-Platform Desktop Build & Release Guide](docs/DESKTOP_RELEASE.md)
- [Public Roadmap](docs/ROADMAP.md) · [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md)
- Licensed under [Apache License 2.0](LICENSE)
