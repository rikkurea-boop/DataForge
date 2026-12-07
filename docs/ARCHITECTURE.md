# DataForge Architecture

DataForge combines a **local-first training-data workbench** with a **hybrid Model Studio (Local Apple Silicon MLX/MPS, NVIDIA CUDA, CPU, SSH Remote GPU Linux/Windows, & BYO Google Colab)** so you can move from raw files to verified datasets, 18-parameter Pro LoRA/QLoRA fine-tunes (`SFT`/`DPO`/`ORPO`), multimodal VLM & Whisper LoRA training, activation/neuron steering, O(1)-RAM streaming weight surgery, 12-rule offline & speech evaluation, and standalone local models (GGUF / HuggingFace Merged) in one guided pipeline.

---

## 1. Five Core Pillars

| # | Pillar | Core Packages (`src/dataforge/` & `apps/desktop/`) | Responsibility |
|---|---|---|---|
| **1** | **Ingest** | `sources`, `connectors`, `documents`, `subtitles`, `media`, `segmenters` | Ingest TXT, Markdown, SRT/VTT/ASS subtitles, PDF/DOCX/PPTX documents, images, and audio into content-addressed immutable artifacts. |
| **2** | **Workbench** | `domain`, `pipeline`, `executors`, `artifacts`, `cache`, `state`, `datasets`, `reviews`, `studio/pairs.py`, `studio/bundles.py` | Track dataset lineage in SQLite, run deterministic QA/review/repair workflows, manage contrastive pairs (`chosen`/`rejected`), and build versioned multimodal & container-validated `audio_stt` bundles. |
| **3** | **Model Studio** | `studio/{training_config,recipe_io,preflight,recipes,recipes_vlm,recipes_whisper,finetune,finetune_mlx,finetune_templates,colab,local,ssh,transport,huggingface,service_training,service_multimodal,service}.py` | Probe local hardware/Python ML runtimes (`studio.local.probe`), estimate VRAM pre-flight (`studio.estimate_vram`), export/import inert presets (`dataforge.training_preset.v1`), compile unified plans across Text, MLX, VLM, and Whisper LoRA, and execute across Local, SSH (Linux/Windows OpenSSH), or BYO Colab runtimes. |
| **4** | **Eval Lab & Surgery** | `studio/{eval_lab,speech_metrics,service_eval,steering,weights}.py`, `EvalLabV4Panel.tsx`, `WeightVectorInspector.tsx` | Run **12-rule deterministic offline rubrics** (including `word_count` ranges and pure-stdlib **WER / CER** metrics `max_wer`/`max_cer`), diff experiment runs, run up to 16-prompt batch comparisons, tune steering `alpha` across `[-20.0, 20.0]`, and apply O(1)-RAM shard-by-shard Streaming Weight Surgery (`studio.weights.stream_bake`). |
| **5** | **App Shell & Agent IPC** | `cli/`, `desktop/`, `apps/desktop/src/` (`StudioPages.tsx`, `desktopIpc.ts`), `apps/desktop/src-tauri/src/` (`lib.rs`, `live_ipc.rs`, `cli_fast.rs`, `mcp.rs`) | Native cross-platform desktop app (macOS/Windows/Linux Tauri v2 + 2-tier Quick/Pro React UI + pure-stdlib frozen Python sidecar), **91-RPC Live IPC** (`dataforge.desktop.v1` / `dataforge.live.v1`), `dforge` CLI (`--wait`), and built-in **15-tool `dforge mcp`** stdio server. |

---

## 2. Optimization, Multimodal & Evaluation Paths

1. **Pro Training Engine, Preset Codec & Pre-Flight VRAM Estimator:**
   - **Unified `ProTrainingConfig` (18 fields):** Shares one validated configuration schema, inert JSON preset codec (`dataforge.training_preset.v1` — depth-capped, finite numbers, booleans rejected in numeric hyperparameters, UTF-8 surrogate checks), read-only **Pre-flight VRAM Estimator** (`studio.estimate_vram`), and deterministic `compute_plan_digest` across CausalLM (`SFT`/`DPO`/`ORPO`), Seq2Seq, Google Colab `.ipynb` notebooks, and Apple Silicon **MLX** (`mlx-lm>=0.32.0` + pre-quantized checkpoint pre-load checks).
   - **2-Tier Desktop UI:** Keeps the Quick workflow clean while exposing Pro LoRA/QLoRA, optimizer, scheduler, NEFTune, gradient checkpointing, validation split, and early-stopping controls plus live preset import/export and read-only VRAM estimates.
   - **Seq2Seq Translation:** (`facebook/nllb-200-distilled-600M` and compatible mBART/NLLB checkpoints) auto-routes to `AutoModelForSeq2SeqLM` + `peft` `LoraConfig(TaskType.SEQ_2_SEQ_LM)` + `Seq2SeqTrainer`, supporting Encoder and Decoder target modules (`L0`/`0`/`E0`/`D0`).

2. **Multimodal VLM & Whisper LoRA CUDA Preview (`studio/bundles.py`, `recipes_vlm.py`, `recipes_whisper.py`):**
   - **Content-Addressed Multimodal & `audio_stt` Bundles:** Validates image dimensions, decode budgets, and audio container frames/boxes (`WAV`/`FLAC`/`MP3`/`MP4`/`OGG` + `digest_version`) with strict split-leakage checks across `split_group`, `asset_digest`, and derivative `parent_digest` chains, materialized through zero-copy read-only local views (`DATAFORGE_BUNDLE_ROOT`) or resumable O(1)-RAM chunked SSH transport (`stage_bundle_over_ssh`).
   - **Hardened VLM (`vlm.trl_sft.v1`) & Whisper LoRA (`audio.whisper_lora.v1`, CUDA Preview):** Both compile standalone scripts and Colab `.ipynb` notebooks enforcing `use_safetensors=True`, `trust_remote_code=False`, and fail-closed `verify_output_manifest` (`expected_bundle_digest` + `expected_plan_digest`). VLM defaults to Apache-2.0 `transformers`/`trl`/`peft` (gating optional Unsloth behind exact-boolean `allow_unsloth_lgpl=True`) and rejects `.bin`-only checkpoints (`DF618`) prior to loading.

3. **Contrastive Activation, Multi-Layer Abliteration & O(1)-RAM Streaming Weight Surgery:**
   - Extract layer activations from positive vs. negative behavior pairs to isolate trait directions and top contributing MLP neurons without full weight retraining.
   - Evaluate via non-destructive forward hooks (`bake_mode="none"`), remote multi-layer projection (`o_proj`, `down_proj`, `c_proj`), or local **Streaming Weight Surgery (`studio.weights.stream_bake`)**, parsing Safetensors headers byte-by-byte and rewriting sharded multi-GB/30B–70B+ checkpoints shard-by-shard (`orthogonalize`, `scale`, or `bias_shift`).
   - **Accelerated & Pure-Stdlib Surgery:** Delegates shard processing to an external `local_python` NumPy worker (32 MiB row blocks) when available, with an O(1)-row 2-pass pure-stdlib fallback (`256 KiB` scale chunks). Flags architectures without native bias weights when `bias_shift` is requested (`bias_reload_supported: false`).
   - **Eval Lab (12-Rule Deterministic Rubrics + Pure-Stdlib WER/CER):** Evaluates `exact_match`, `contains`, `not_contains`, `regex`, `json_valid`, `json_schema`, `min_length`, `max_length`, `token_overlap`, inclusive `word_count`, and corpus/sample speech error rates `max_wer` / `max_cer` completely offline.

---

## 3. Standalone Local Model Export (`studio.model.export`)

Exported runs can merge a downloaded LoRA adapter and/or bake a steering vector into a single self-contained model ready for local Apple Silicon or CPU/GPU inference:

| Format Key | Output Artifact | Target Local Runtimes |
|---|---|---|
| `gguf_q4_k_m` | 4-bit quantized `.gguf` + `.Modelfile` | Ollama (`ollama create <slug> -f <slug>.Modelfile`), `llama.cpp` |
| `gguf_q8_0` | 8-bit quantized `.gguf` + `.Modelfile` | Ollama, `llama.cpp` |
| `gguf_f16` | 16-bit full-precision `.gguf` + `.Modelfile` | Ollama, `llama.cpp`, downstream quantization |
| `hf_merged` | Merged HuggingFace Safetensors directory (Local mode, O(1) directory move without zipping) or stored `.zip` (Colab mode) | MLX (`mlx_lm`), CTranslate2 (`ct2-transformers-converter`), vLLM |

*Note:* Seq2Seq models (NLLB/mBART) export to `hf_merged`; GGUF conversion and MLP steering baking apply to CausalLM checkpoints. Direct browser/sidecar artifact download from Colab is capped at **512 MiB** (`536,870,912` bytes); larger remote exports remain on the Colab workspace, whereas local `hf_merged` exports write directly to disk under `studio/exports/`.

---

## 4. Runtime Isolation, Security Boundaries & Agent Interop

- **Sidecar Stdlib Guarantee & External Local Worker:** The frozen desktop Python sidecar (`src/dataforge/**`) remains pure Python standard library at import time (verified by static AST + dynamic import contract tests) — heavy ML/document libraries never enter `DataForge.app`. Local training, steering, and optional NumPy streaming weight surgery execute inside the user's configured `local_python` subprocess under macOS Seatbelt / Linux Landlock sandboxing.
- **91-RPC Live IPC & Native `dforge mcp` Server:** Desktop exposes 91 Live IPC RPCs (`92` Python protocol methods including `shutdown`) and 15 curated `snake_case` MCP tools over stdio (`dforge mcp`). Safety gates enforce `dry_run: true`, explicit `confirm: true` on destructive actions, duplicate-key `DF618` rejection in CLI/MCP JSON args, bounded UTF-8 responses, and ACL-protected `~/.dataforge/live.json` discovery.
- **Fail-Closed Model Loading & Preset Security:** Generated runners enforce `use_safetensors=True` and `trust_remote_code=False` across model and processor loaders, reject `.bin`-only VLM checkpoints and pre-quantized MLX checkpoints prior to download/load, guard output paths against reserved names and unpaired UTF-8 surrogates, and require approved dependency sets across generated scripts and Colab notebooks.
- **BYO-Account Only (Colab), Secret Isolation & Auto-Shutdown:** Connects strictly with the user's own Google OAuth 2.0 Desktop credentials (PKCE loopback login) or exported `.ipynb` notebooks with `keep_alive=False` by default. Credentials live in OS Keychain (`com.dataforge.desktop`) or `0600` workspace secret files and are scrubbed from diagnostics, RPC payloads, and logs.
- **Apache-2.0 License Hygiene:** Core dependencies, VLM/Whisper runners, and default text runners use permissive dependencies (`transformers`, `peft`, `trl`, `datasets`, `safetensors`, `torch`); optional VLM Unsloth acceleration requires explicit boolean opt-in and AGPL components remain excluded.
