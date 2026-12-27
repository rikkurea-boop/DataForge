# DataForge Public Roadmap

DataForge is an open-source desktop app and CLI for taking raw, messy local files all the way to QA-verified datasets, LoRA/DPO/ORPO fine-tunes, activation steering, O(1)-RAM `.safetensors` weight surgery, and standalone GGUF / HuggingFace Merged exports.

**Product direction (post-`v1.0.0`)** — [Find, run and improve a local model](#local-models-local-serving-and-clients) in one workspace once `v1.0.0` GA ships. Users can chat in DataForge or keep using an OpenAI-compatible client such as Hermes. Fine-tuning is optional.

For full details on what has already shipped, see [`CHANGELOG.md`](../CHANGELOG.md). To pick up a task or propose a change, see [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions).

---

## Shipped Baseline — `v0.7.1` (UI & Sidecar Polish)

- **Five-Pillar Studio Workbench:** `Ingest -> Workbench -> Model Studio -> Eval Lab -> App Shell` backed by SQLite dataset lineage, content-addressed artifacts, and dual-language Desktop UI (`EN` / `VI`) with a **2-tier Quick/Pro training interface**.
- **Pro Training Engine, Preset Codec & Pre-Flight VRAM Estimator:** 18-field `ProTrainingConfig`, inert versioned JSON presets (`dataforge.training_preset.v1`), read-only `studio.estimate_vram`, and unified deterministic plan digests across CausalLM (`SFT` / `DPO` / `ORPO`), Seq2Seq, **Apple Silicon MLX** (`mlx-lm>=0.32.0` + pre-quantized checkpoint guards), **SSH remote GPUs** (Linux & Windows OpenSSH), and **BYO Google Colab**.
- **Multimodal VLM & Whisper LoRA Foundation:** Versioned **Multimodal Bundle Manifests** ([`studio/migrations/0001_multimodal_bundles.sql`](../src/dataforge_workbench/studio/migrations/0001_multimodal_bundles.sql)) including strictly validated `audio_stt` containers (`WAV`/`FLAC`/`MP3`/`MP4`/`OGG` + `digest_version`), zero-copy read-only local bundle views, resumable O(1)-RAM chunked SSH staging, hardened `vlm.trl_sft.v1`, and **`audio.whisper_lora.v1` (CUDA Preview)** recipe compilation with fail-closed output manifest verification.
- **Eval Lab & Streaming Weight Surgery:** Deterministic **12-rule offline rubric engine** (adding `word_count` range grading plus pure-stdlib **WER / CER** metrics `max_wer` and `max_cer`), multi-run metric & regression diffs, batch prompt comparisons, and 32 MiB chunked O(1)-RAM `.safetensors` weight editing (`orthogonalize`, `scale`, `bias_shift`).
- **Standalone Exports & Hub Safety:** Export to **GGUF** (`q4_k_m`, `q8_0`, `f16` + Ollama `Modelfile`) or **`hf_merged`**, with Hugging Face 40-char commit-SHA pinning, `use_safetensors=True` / `trust_remote_code=False` runner enforcement, and pre-download supply-chain checks.
- **Zero-Bloat Stdlib Sidecar, 91-RPC Live IPC & Native MCP Server:** Pure Python stdlib core & modular desktop sidecar ([`service_training.py`](../src/dataforge_workbench/studio/service_training.py), [`service_multimodal.py`](../src/dataforge_workbench/studio/service_multimodal.py)), OS Keychain secret storage (`com.dataforge.desktop`), macOS Seatbelt / Linux Landlock subprocess sandboxing, **91-RPC Live IPC** (`dataforge.desktop.v1`, 92 Python methods incl. `shutdown`), `dforge --wait` polling across text/VLM/Whisper runs, native **`dforge mcp` stdio MCP server** (`15` compact `snake_case` tools, [`docs/mcp.md`](mcp.md)), security & contract regression tests, and native 3-OS installers (macOS `arm64`, Windows `x64`, Linux `x64`).
- **`v0.6.1` Hardening & Packaging (`dataforge-workbench`):** Canonical `contracts/` registry with stdlib drift verification, commit-state idempotency ledger & bounded control-lane scheduler, 2PC multimodal bundle commit journal & crash-recovery reconciler, fail-closed SHA-256 checkpoint resume & training acceptance gate, Windows Win32 sharing-retry & owner-SID/`TokenOwner` ephemeral SSH ACL hardening, `strict_unicode_v1`/`vi_asr_v1` speech normalization with rubric provenance, and `dataforge-workbench` / `dataforge_workbench` PyPI packaging.
- **`v0.7.0` *Forge Impact* MVP, Model CI & HF Model Browser:** External HF/PEFT LoRA artifact import with SHA-256 verification, pure-stdlib O(1)-RAM `.safetensors` X-Ray & diff, `lm-evaluation-harness` integration with artifact-digest binding and report-only ingestion, exact McNemar + paired bootstrap statistics with fail-closed gates (`STALE`, `NOT_COMPARABLE`, `INCONCLUSIVE`, `CONTAMINATION_UNKNOWN`), LoRA scale sweep, redacted offline HTML/JSON impact reports, `dforge impact` CI CLI + Desktop panel, 3 offline case studies, LM Studio–style HF GGUF quantization discovery & Range-resumable download manager, plus Overview-only launch and code-split Desktop UI.
- **`v0.7.1` UI & Sidecar Polish.** Five-route sidebar with Settings, unified Data Hub, redesigned Fine-Tune cards and compute selector, live Hugging Face Hub search with safe README rendering, and the `dataforge-sidecar --cli` dispatch fix for `DF624`.

---

## Pre-1.0 Scope Guardrails

Following architecture, security, and product strategy review, the path from `v0.6.0` to `v1.0.0` is locked around four scope guardrails:

- **Complement, Don't Compete with External Trainers:** Do not race Unsloth, Axolotl, or LLaMA-Factory on training speed or algorithm count. Accept checkpoints and standard PEFT LoRA adapters from any trainer, and focus on understanding what changed, measuring regressions, and verifying release artifacts.
- **Keep the Core Lean:** Preserve a 100% pure-stdlib Python sidecar core with zero AGPL/GPL dependencies, and reuse the existing SQLite lineage store, `dforge` CLI, 91-RPC Live IPC, and `dforge mcp` server.
- **Artifact-First Integration Before Execution Control:** Support importing artifacts, logs, and outputs before building orchestration around external trainer execution.
- **Lock Pre-1.0 Model Families:** Focus exclusively on **Text LLM**, **VLM**, and **Whisper/ASR**; no new model families enter the `v1.0.0` GA gate.

---

## Path to `v1.0.0`

### Stage 1 — `v0.6.x`: Foundation Hardening, Hardware E2E & Modularization (Shipped in `v0.7.0`)
- **Live CUDA VLM & Whisper Hardware Verification:** Exercise `vlm.trl_sft.v1` and `audio.whisper_lora.v1` against real Linux/Windows CUDA GPU nodes and real Hugging Face checkpoints (`trust_remote_code=False`, `use_safetensors=True`, 40-char commit-SHA pinning, bounded budgets, PEFT adapter + processor reload). (`vlm.trl_sft.v1` Unsloth acceleration remains gated on exact-boolean opt-in.)
- **Desktop VQA & Audio UI Completion:** Deliver Desktop VQA Thumbnail & Held-Out Eval UI flows backed by bundle/asset IDs (respecting 1 MiB IPC frame limits), and wire existing `src/dataforge_workbench/media/` (`ffmpeg` normalization + `faster-whisper` ASR) and pure-stdlib WER/CER metrics (`v0.6.0`) into basic interactive waveform inspection workflows.
- **P0 Reliability & Modularization (`Help Wanted`):** Close remaining P0 blockers around canonical contracts, idempotency, checkpoint/artifact integrity, security, and packaging; build on the `service_training.py` / `service_multimodal.py` split to modularize oversized files (`lib.rs`, `cli/main.py`, `StudioPages.tsx`).
- **PyPI Distribution:** Publish clean `pip install dataforge-workbench` releases.

### Stage 2 — `v0.7.0`: Flagship *Forge Impact* (MVP) & Basic Model CI (Shipped in `v0.7.0`)
- **External Artifact Import:** Import Hugging Face checkpoints and standard PEFT LoRA adapters from external trainers (Unsloth, Axolotl, LLaMA-Factory) with compatibility, identity, and content-digest verification.
- **Minimal Eval Contract, Standard Harness & Report-Only Mode:** Integrate one standard LLM evaluation harness (`lm-evaluation-harness`) alongside a **report-only mode** to ingest external logs/results (Colab, Kaggle, remote GPUs) with explicit source provenance and verification tier.
- **Scientific Paired Regression Analysis:** Store per-sample outcomes (`pass→pass`, `fail→pass`, `pass→fail`, `fail→fail`), report paired statistics (McNemar / paired bootstrap), enforce strict dev vs. held-out split separation, and apply fail-closed statuses (`STALE`, `NOT_COMPARABLE`, `INCONCLUSIVE`, `CONTAMINATION_UNKNOWN`).
- **Structural Model X-Ray (CPU, O(1)-RAM):** Extend existing streaming `.safetensors` inspection ([`service_weights.py`](../src/dataforge_workbench/studio/service_weights.py)) for tensor, norm, rank, adapter, tokenizer, and config diffs without mutating base weights.
- **Offline Impact Report & CLI Acceptance Gate (Model CI):** Export shareable offline HTML/JSON reports (with provenance and redaction, zero default telemetry) and enforce `PASS / FAIL / INCONCLUSIVE` policies via CLI exit codes on the exact release artifact (never infer GGUF/merged quality from an unverified adapter).
- **Community Validation:** Publish 2–3 reproducible case studies (e.g., Unsloth fine-tune regression check, Vietnamese adapter capability retention) to validate real-world demand.
- *(Optional, capacity-permitting)* **Simple LoRA Scale Sweep:** Toggle and scale standard LoRA adapters with real inference, automatically marking prior evaluations `STALE` when parameters change.

### Stage 2.5 — Pre-1.0 Hardening, Modularization & Docs Foundation (Folded into `v1.0.0`)

- Sync community PRs #24–#26 for Vietnamese word counts, Windows PowerShell case studies and the 2% regression gate boundary.
- Continue Stage 1 modularization by splitting responsibilities in `lib.rs`, `cli_fast.rs`, `App.tsx` and `StudioPages.tsx` while preserving public interfaces.
- Add the offline Eval Lab rule `json_keys_present` for exact, top-level JSON key checks.
- Exercise the external PEFT LoRA workflow from import through the CLI verdict, check canonical contracts and cover SRT, VTT and ASS subtitle edge cases.
- Publish the [support matrix](SUPPORT_MATRIX.md) and [static documentation site foundation](site/) ahead of the `v1.0.0` SemVer freeze and commercial signing for three-OS distribution.

### Stage 3 — `v1.0.0` (Production GA): Freeze, Verify & Ship
- **Frozen SemVer Contracts:** Lock JSON-RPC (`dataforge.desktop.v1` / `dataforge.live.v1`), `dforge` CLI, `dforge mcp`, multimodal bundle manifests, and eval/impact report schemas under strict Semantic Versioning guarantees in [`docs/STABILITY.md`](STABILITY.md).
- **3-OS Release Integrity & Provenance:** Publish native macOS `arm64`, Windows `x64`, and Linux `x64` installers alongside `SHA256SUMS.txt`, `RELEASE.json`, **Minisign signatures**, and **SLSA build provenance**, with a public documentation site (`homepageUrl`) and explicit first-launch guidance for ad-hoc macOS / unsigned Windows binaries (commercial Apple Developer ID notarization & Windows Authenticode deferred post-`1.0`).
- **Transparent Support Matrix:** Publish an official OS/hardware verification matrix (`Train / Inspect / Evaluate`) across Text LLM, VLM, and Whisper/ASR.

### Contributor-Friendly Studio Extensions (`Help Wanted`)
- **Additional Eval Lab Rubric Rules:** Extend deterministic offline grading rules (for example `json_keys_present`) in [`eval_lab.py`](../src/dataforge_workbench/studio/eval_lab.py).
- **Ingest & Subtitle Edge-Case Coverage:** Harden SRT/VTT/ASS subtitle parsing and SFT/preference `.jsonl`/`.csv`/`.tsv` ingestion with broader fixture coverage.
- **Desktop Localization & Examples:** Add community UI translations in [`i18n.tsx`](../apps/desktop/src/i18n.tsx) and [`evalV4Strings.ts`](../apps/desktop/src/evalV4Strings.ts), plus sample bundles under [`examples/`](../examples/README.md).
- **Hardware & OS Verification Matrix:** Expand real-device smoke testing on Windows `x64`, Linux `x64`, and Apple Silicon Macs.

---

## Explicit Non-Goals Before `v1.0.0` (Deferred to `v1.x` / `v2.x`)

- **Intelligence Lab & Autonomy:** Semi-autonomous `Observe → Diagnose → Hypothesize → Plan → Experiment → Verify → Recommend` loops, Automatic Repair, and budgeted autonomous optimization.
- **Full Experimental Editor:** Photoshop-style branching adjustment stacks with complex undo/redo, multi-adapter composition, MergeKit GUI, and node graphs.
- **Full 9-Entity Model Git / Experiment Graph:** Pre-1.0 uses minimal SQLite comparison contracts rather than a full 9-entity graph schema.
- **New Model Families:** Embedding (`MTEB`), Image/Video Diffusion (`diffusers` Apache-2.0), TTS (`Orpheus`/`CSM`), and Video understanding/generation.
- **Functional Observatory & Causal Intervention:** NNsight integration, activation patching, and causal tracing.
- **Early Ecosystem Expansion & Deferred Methods:** Forge Hub, standalone Python SDK, notebook integration, [integrated local inference](#local-models-local-serving-and-clients) (`llama-server` MIT / `mlx-lm` MIT), and deferred fine-tuning variants (`DoRA`, `rsLoRA`, `train_on_responses_only`, `embedding.contrastive.v1`, `GRPO`, `KTO`, `SimPO`, `CPT`, multi-node/Omni orchestration). Copyleft runners & UIs (`Unsloth Studio` AGPL-3.0, `SimpleTuner` AGPL-3.0, `diffusion-pipe` GPL-3.0) remain permanently excluded.

---

## `v1.0.0` GA Acceptance Gate

- [x] Real-hardware E2E verification completed for Text LLM, VLM, and Whisper/ASR.
- [x] At least one external PEFT LoRA adapter completes the full *Forge Impact* workflow (import → X-Ray → paired eval → offline report → CLI verdict).
- [x] CLI, Live IPC, MCP, and Manifest contracts frozen with full 3-OS CI regression coverage.
- [x] 3-OS desktop installers (verified via Minisign + `SHA256SUMS.txt` + SLSA provenance) and `pip install dataforge-workbench` shipped (`v1.0.0`–`v1.2.0`).

## `v1.1.5` Hardening & `v1.2.0` Release Summary

- **Hardening folded from `v1.1`:** `DF-078` anti-gaming impact flags, `DF-077` runtime attestation across local serving/chat/Eval Lab, generic OpenAI multi-client profile cards, EN/VI Quick-Start starter banner, `dforge diagnose --hardware-gate`, consolidated `local_chat_v11` / `local_serving_v11` modules, and parallelized 3-OS CI toolchains.
- **Track A1 (`DF-033..037` Behavior Lab):** Explicit failure capture and redacted Hermes/JSONL import, deterministic pre-train prompt/config replay via Eval Lab rubrics, holdout-disjoint SFT/preference export, `dforge behavior` CLI, and EN/VI `BehaviorLabPanel.tsx`.
- **Track B1 (`DF-082` + `DF-043`):** Pure-stdlib `dataforge.trust_root.v1` offline bundle verifier (`dforge verify-bundle`) and non-cherry-picking cold/warm benchmark runner (`dforge bench`) exporting `ImpactService.ingest_eval` rows without fabricating GPU/VRAM metrics.
- **Opt-in Track B2 (`DF-032` Agent Sandbox):** Default-deny per-tool capability policy, `chat_only` vs `tool_enabled` token boundary, cross-OS sandboxed child execution (`dforge sandbox check|run`), redacted receipts, and DF-076 trajectory grading.
- *(UI status: `BehaviorLabPanel.tsx` is wired into `App.tsx` via `BehaviorLabWorkspace.tsx`.)*

---

## Local models, local serving and clients

**Planned after `v1.0.0` · Text LLM first.** The milestones below describe delivery order. The existing GA checklist stays unchanged. Each milestone should work independently for users who stop there.

### 1. Find a model and run it locally

- Extend the existing Hugging Face Model Browser with **Run** on a completed download. Accept a Hub link or an existing local GGUF file. Show the exact revision, file size, license when known, disk space and estimated RAM/VRAM before downloading. Reuse verified files, and persist source provenance metadata when available (source Hub repo, upstream base-model lineage, and pinned revision) alongside local artifacts.
- Start with an optional, versioned `llama-server` (MIT) process managed by DataForge. Keep native dependencies outside the stdlib sidecar and uphold zero AGPL/GPL dependencies. Check architecture, tokenizer and chat template support. Explain unsupported formats and offer a compatible variant where available.
- Offer one-click chat with streaming, cancel, retry and unload. Show the active model, context limit and memory use. Check training requirements separately from inference requirements.

**Acceptance** — On a clean machine with a supported runtime, download a compatible GGUF once, disconnect from the network, restart, chat, cancel a reply and unload the model. Confirm memory is released. A failed load must leave the model library usable.

### 2. Serve locally to OpenAI-compatible clients (Hermes first)

- Let users choose **Chat here** or **Serve locally** for the same model. Serving must work without an open chat window. Show the running model, port and stop control, and explain what happens when Desktop exits.
- Offer a copyable OpenAI-compatible connection profile with base URL (for example `http://127.0.0.1:8080/v1`), stable model ID and a revocable local key. Bind to loopback by default. Keep credentials out of logs. Expose `GET /v1/models` and streaming and non-streaming `POST /v1/chat/completions`. Keep workspace, training and MCP controls separate.
- DataForge runs inference while external clients own the conversation, tool execution and user-facing reply. Support any standard OpenAI-compatible local client against the same loopback endpoint, and document setup for a tested Hermes Agent version as the first reference client. Report text chat and tool calling separately for each model, template and runtime combination.

**Acceptance** — With DataForge chat closed, point Hermes (or another verified OpenAI-compatible client) at the local endpoint, disable remote fallback, and receive a reply while offline. Verify the served artifact ID. Test a harmless tool round trip before claiming tool support. A revoked key must fail and stopping the server must leave no listener.

### 3. Turn real failures into reviewed examples

- Offer **Flag response** in DataForge and allow manual import of a selected, redacted external client exchange (such as from Hermes). Keep API request bodies out of persistent logs by default. Preview exactly what will be saved, allow edits and deletion, and require explicit approval before dataset inclusion.
- Record the task, prompt, answer, desired behavior, model digest and available runtime settings. Replay the failure in Eval Lab. Check the prompt, chat template, missing context and client tool configuration before recommending training.
- For repeated behavior errors, let the user write a corrected answer or select a preferred response. Send approved examples to the existing dataset review flow. Reserve independent test cases before training and check for duplicates across splits.

**Acceptance** — Reproduce a formatting failure, fix one case through configuration alone and prepare reviewed training pairs for a recurring error. Confirm an unselected conversation and held-out examples never enter the training set.

### 4. Fine-tune, verify and switch back safely

- Resolve the inference artifact to a compatible, pinned trainable checkpoint and tokenizer—using persisted Milestone 1 source provenance first, then embedded GGUF metadata or explicit user selection of a pinned trainable checkpoint. Show download size, license and training memory requirements. Because community re-quantized or locally imported GGUFs often lack a 40-char upstream commit SHA, clearly explain what is missing and retain chat and export options whenever a verifiable source cannot be resolved; a runnable GGUF alone does not establish training compatibility.
- Open Model Studio with the reviewed dataset and a supported LoRA recipe. Release inference memory before training on the same GPU, warning users about connected clients. Preserve the original model.
- Export and reload the candidate. Use Eval Lab and Forge Impact to compare the exact original and candidate artifacts on unseen target cases and regression checks under matched settings. Show improvements, regressions and inconclusive results. Require explicit selection before switching the serving alias.

**Acceptance** — For a model that adds prose around requested JSON, compare valid JSON and required fields on unseen prompts, plus unrelated Vietnamese chat quality. Confirm Hermes uses the selected candidate, then restore the original digest without changing the client configuration.

### Performance and research

- Benchmark time to first token, generated tokens per second, peak RAM/VRAM and failures. Record hardware, runtime build, GPU offload, context, cache settings, prompt and output length. Compare repeated warm runs separately from cold starts. Use the same GGUF and settings for comparisons with LM Studio.
- Add **Find best settings** after collecting real measurements. Offer speed, memory and context trade-offs with a safe fallback. Validate first on an 8 GB NVIDIA GPU and a 16 GB Apple Silicon machine. Publish measured support per device and engine.
- Evaluate native `mlx-lm` (MIT) and optional permissive-license (`MIT` / `Apache-2.0`) specialist runtimes separately. For mixture-of-experts models, compare fixed placement with adaptive expert caching across GPU, RAM and SSD. Measure transfer volume, cache hits, response quality and latency before recommending a policy. Keep experimental formats outside the GGUF support claim.

#### Experimental: MoE active-expert calibration (post-1.0)

- **Status:** Research only; opt-in inference experiment, not training, a GGUF compatibility promise, or a `v1.0.0` release gate. Start by importing results from a version-pinned SGLang experiment into Forge Impact; keep the original model and settings unchanged by default.
- **Comparison:** On the same checkpoint, runtime build, hardware, and held-out prompts, compare the checkpoint's trained top-k, a changed top-k without rescaling, and the same changed top-k with per-token Eq. 4 calibration. Measure Vietnamese quality and strict JSON/tool-call validity alongside total output tokens, TTFT, end-to-end latency, and peak memory. Separate batch sizes and cold/warm runs.
- **Gate for GGUF:** A metadata override alone is not Eq. 4. Consider an experimental `llama.cpp` path only after confirming checkpoint compatibility, verifying per-token calibration numerically against a reference, and measuring target-device results. Keep the stock path as fallback. [Original expert-reduction paper](https://aclanthology.org/2026.emnlp-main.2389/) · [SGLang proposal and reported expansion experiment](https://github.com/sgl-project/sglang/issues/57122).

---

## How to Get Involved

- **Browse newcomer-friendly tasks:** Check open [`good first issue`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22help+wanted%22) tickets.
- **Propose a feature or RFC:** Start a thread in [GitHub Discussions → Ideas](https://github.com/rikkurea-boop/DataForge/discussions/categories/ideas).
- **Share your hardware results:** Log your OS/GPU setup in the [Hardware Compatibility Discussion](https://github.com/rikkurea-boop/DataForge/discussions).
- **Start coding in 5 minutes:** Follow the independent dev tracks in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
