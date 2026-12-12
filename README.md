[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/rikkurea-boop/DataForge?color=brightgreen)](https://github.com/rikkurea-boop/DataForge/releases)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-macOS%20%7C%20Windows%20%7C%20Linux-black.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** helps you prepare training data, fine-tune a model on your own machine and check the result before exporting to GGUF or Hugging Face.

### Forge Impact · Why block a model that got more answers right?

In this synthetic example the score rose from **16 to 19 out of 24**. Five answers improved, but two previously correct answers failed. That is **8.33%** of all pairs, above the 2% limit, so Forge Impact returned **FAIL**. Explore the results without a GPU or model download.

[Read the report on GitHub](docs/CASE_STUDIES.md#sample) · [Download offline HTML](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/docs/assets/forge-impact.html) · [Run the example](examples/case_studies/README.md)

[Releases](https://github.com/rikkurea-boop/DataForge/releases) · [Roadmap](docs/ROADMAP.md) · [MCP Guide](docs/mcp.md) · [Discussions](https://github.com/rikkurea-boop/DataForge/discussions) · [Architecture](docs/ARCHITECTURE.md) · [Desktop Build Guide](docs/DESKTOP_RELEASE.md) · [AI Agent Guide](AGENTS.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshot-studio-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshot-eval-light.png">
    <img alt="DataForge Desktop — Model Studio and Eval Lab" src="docs/assets/screenshot-studio-dark.png" width="100%">
  </picture>
</p>

<details>
<summary>View both Desktop themes &amp; workflows (Dark: Model Studio · Light: Eval Lab &amp; Weight Surgery)</summary>

| Model Studio (Dark) | Eval Lab &amp; Weight Surgery (Light) |
| :---: | :---: |
| ![DataForge Model Studio Dark](docs/assets/screenshot-studio-dark.png) | ![DataForge Eval Lab Light](docs/assets/screenshot-eval-light.png) |

</details>

---

## Features

These labels describe workflows in 0.7.x. Public interfaces can still change before 1.0.

| Maturity | Scope | What to expect |
| --- | --- | --- |
| Stable | Workspace initialization, text ingest, dataset checks and export, offline rubric scoring | Try these with the sample files without a GPU. |
| Beta | Desktop, advanced CLI, MCP, Hub, memory estimates, presets, text LoRA (SFT/DPO/ORPO), MLX, CUDA, SSH, Colab, Forge Impact, GGUF/HF export | Check your target environment and reload the exact exported file. |
| Experimental | VLM, Whisper LoRA, steering, weight edits, LoRA scale sweeps | Work on copies and validate results independently. |

- **Dataset preparation:** Ingest text, Markdown, subtitles, documents, or SFT files (`.jsonl`, `.csv`, `.tsv`), run quality checks and human review, and export clean training sets.
- **Hybrid compute:** Run jobs directly on local hardware (**Apple Silicon MLX**, MPS, CUDA, CPU), over **SSH remote GPU**, or on **Google Colab** via OAuth 2.0 or exported `.ipynb` notebooks.
- **Pro Training Engine & steering:** Configure **18 Pro hyperparameters** (`ProTrainingConfig`), estimate memory beforehand with the read-only **Pre-flight VRAM Estimator**, export/import inert versioned JSON presets (`dataforge.training_preset.v1`), and train **SFT, DPO, and ORPO** LoRA/QLoRA adapters through a **2-tier Quick/Pro Desktop UI** with unified deterministic plan digests across CausalLM, Seq2Seq, **Apple Silicon MLX** (`mlx-lm>=0.32.0`), and **Google Colab** (with checkpoint resume and configurable GPU fallback order) — alongside contrastive steering extraction and neuron inspection.
- **Hugging Face Hub & security hardening:** Search, commit-SHA-pin, supply-chain-scan, pull, and push Hub models backed by OS Keychain credential storage and kernel subprocess sandboxing.
- **Low-memory weight surgery:** Edit sharded `.safetensors` checkpoints shard by shard without loading full models into RAM.
- **Evaluation & export:** Run **12-rule deterministic Eval Lab rubrics** (including `word_count` ranges and pure-stdlib **WER / CER** speech metrics `max_wer` and `max_cer`), compare multi-run metric & regression diffs, evaluate base/steered/fine-tuned batch prompts, and export standalone **GGUF** (Ollama, `llama.cpp`) or **HuggingFace Merged** (MLX, CTranslate2) models.
- **Zero-bloat core:** Pure Python standard-library core and desktop sidecar; heavy ML dependencies remain in your external Python environment or Colab.
- **Multimodal VLM, Whisper LoRA & Native MCP Server:** Content-addressed multimodal and container-validated `audio_stt` bundle manifests (`studio/bundles.py`), hardened Apache-2.0 `vlm.trl_sft.v1` and **`audio.whisper_lora.v1` (Whisper LoRA CUDA Preview)** recipe compilation with resumable chunked SSH transport, and a built-in `dforge mcp` stdio server (15 compact tools over **91 RPCs**, see [`docs/mcp.md`](docs/mcp.md)).

### Why DataForge? (And When to Use Something Else)

Mature community frameworks already excel at scale: if you need **multi-node GPU cluster runs, Megatron/FSDP, or full RLHF/GRPO sweeps**, use **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)**, **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)**, or **[TRL](https://github.com/huggingface/trl)** directly.

**DataForge** fills a different everyday gap: going from **raw, messy local files → QA-reviewed dataset → LoRA / steering / shard-level weight surgery → GGUF/MLX export** on a single workstation or your own Google Colab, without maintaining brittle Conda/Docker stacks or one-off scripts.

| Workflow Gap | Mature Trainers (`LLaMA-Factory`, `Axolotl`) | Notebook Workflows (`Unsloth` / Colab Scripts) | Inference Apps (`LM Studio`, `Ollama`) | **DataForge** |
| :--- | :--- | :--- | :--- | :--- |
| **Messy Files → Verified Dataset** | Expect pre-formatted JSONL/HF datasets | Ad-hoc parsing cells per notebook | Inference only | **Local ingest** (`.txt`, `.md`, `.srt`, PDF, SFT), deterministic QA, human review & SQLite lineage |
| **Desktop Footprint & Setup** | Heavy Python + CUDA/Gradio dependency tree | Browser tabs, lost cell state, manual downloads | Native GUI, no training/curation | **~20 MB native Tauri app** (pure stdlib sidecar); heavy ML deps stay strictly in your external venv or Colab |
| **Steering & Out-of-Core Weight Surgery** | Focused on LoRA / SFT / alignment training | Manual PyTorch hooks; full-model RAM spikes | Runs quantized models only | **Visual contrastive steering**, multi-layer abliteration & **32 MiB chunked O(1)-RAM `.safetensors` surgery** |
| **Local + Remote Switching** | Primarily local/server YAML or WebUI | Cloud notebook only (copy/paste to switch) | Local inference only | **One workspace** switching cleanly between Apple Silicon MPS / CUDA / CPU and **BYO Google Colab** (OAuth or `.ipynb`) |
| **AI-Agent Operability** | Fragile WebUI forms or sprawling YAML | Interactive notebook UI, hard for agents | GUI-first | **Ships with [`AGENTS.md`](AGENTS.md)** + `--json` CLI/RPC contracts so external coding agents can operate it reliably |

---

## Installation

### Desktop App (macOS, Windows & Linux)

Installers are built natively per OS via [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) and published on [GitHub Releases (`v0.7.1`)](https://github.com/rikkurea-boop/DataForge/releases/tag/v0.7.1) (or built locally from source):

| Platform | Architecture | Installer / Direct Download | First-Launch Notes |
| :--- | :--- | :--- | :--- |
| **macOS** | Apple Silicon (`arm64`) | [`DataForge_0.7.1_aarch64.dmg`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.7.1/DataForge_0.7.1_aarch64.dmg) | Ad-hoc signed — right-click `DataForge.app` → **Open** (or `xattr -cr /Applications/DataForge.app`) |
| **Windows** | `x64` | [`DataForge_0.7.1_x64-setup.exe`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.7.1/DataForge_0.7.1_x64-setup.exe) · [`DataForge_0.7.1_x64_en-US.msi`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.7.1/DataForge_0.7.1_x64_en-US.msi) | WebView2 bootstrapper included; if SmartScreen prompts on this unsigned build, choose **More info → Run anyway** |
| **Linux** | `x64` (`amd64`) | [`DataForge_0.7.1_amd64.deb`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.7.1/DataForge_0.7.1_amd64.deb) · [`DataForge_0.7.1_amd64.AppImage`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.7.1/DataForge_0.7.1_amd64.AppImage) | `.deb`: `sudo apt install ./DataForge_0.7.1_amd64.deb` · `.AppImage`: `chmod +x` and run (requires WebKitGTK 4.1) |

Verify downloaded installers against [`SHA256SUMS.txt`](https://github.com/rikkurea-boop/DataForge/releases/download/v0.7.1/SHA256SUMS.txt). Intel macOS (`x86_64`) and Linux `arm64` can be built natively from source using the instructions below.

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

```bash
python -m pip install "dataforge-workbench[docling]"        # PDF/DOCX/PPTX parsing
python -m pip install "dataforge-workbench[unstructured]"   # Fallback document parsing
python -m pip install "dataforge-workbench[asr]"            # Local Whisper transcription
python -m pip install "dataforge-workbench[nllb]"           # Local NLLB translation
```

For local GPU/MPS execution in `DataForge.app`, point **Local Python Path** to a Python environment with PyTorch, Transformers, PEFT, TRL, and Safetensors.

---

## Quick Start

### Prepare & Export a Dataset

Run these commands from the repository root. If you only installed the PyPI package, first save [the sample file](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/examples/sample_notes.txt) as `./examples/sample_notes.txt`.

Runnable sample inputs (`sample_notes.txt`, `sample_sft.jsonl`, and `sample_steering_pairs.jsonl`) are included in [`examples/`](examples/README.md):

```bash
dataforge init --workspace ./my-workspace
dataforge run --workspace ./my-workspace --source ./examples/sample_notes.txt --profile text
dataforge status --workspace ./my-workspace
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
```

### Fine-Tune & Steer (CLI)

```bash
# Optional: authenticate with your own Google OAuth Desktop credentials for Colab
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Launch fine-tuning (add --execution-mode notebook_fallback for .ipynb export)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest MANIFEST_ARTIFACT_ID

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
- [AI Agent Operation Guide (`AGENTS.md`)](AGENTS.md) — Step-by-step Desktop tab manual, CLI `--json` flags, `StudioService` API, and error recovery
- [Native MCP Server Guide (`docs/mcp.md`)](docs/mcp.md) — Connect Claude Desktop, Cursor, Antigravity, VS Code, or Codex via `dforge mcp`
- [Architecture & Technical Reference](docs/ARCHITECTURE.md)
- [Cross-Platform Desktop Build & Release Guide](docs/DESKTOP_RELEASE.md)
- [Public Roadmap](docs/ROADMAP.md) · [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security Policy](SECURITY.md)
- Licensed under [Apache License 2.0](LICENSE)
