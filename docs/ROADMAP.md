# DataForge Public Roadmap

DataForge is an open-source desktop app and CLI for taking raw, messy local files all the way to QA-verified datasets, LoRA/DPO/ORPO fine-tunes, activation steering, O(1)-RAM `.safetensors` weight surgery, and standalone GGUF / HuggingFace Merged exports.

For full details on what has already shipped, see [`CHANGELOG.md`](../CHANGELOG.md). To pick up a task or propose a change, see [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions).

---

## Shipped Baseline — `v0.6.0` (Current Latest)

- **Five-Pillar Studio Workbench:** `Ingest -> Workbench -> Model Studio -> Eval Lab -> App Shell` backed by SQLite dataset lineage, content-addressed artifacts, and dual-language Desktop UI (`EN` / `VI`) with a **2-tier Quick/Pro training interface**.
- **Pro Training Engine, Preset Codec & Pre-Flight VRAM Estimator:** 18-field `ProTrainingConfig`, inert versioned JSON presets (`dataforge.training_preset.v1`), read-only `studio.estimate_vram`, and unified deterministic plan digests across CausalLM (`SFT` / `DPO` / `ORPO`), Seq2Seq, **Apple Silicon MLX** (`mlx-lm>=0.32.0` + pre-quantized checkpoint guards), **SSH remote GPUs** (Linux & Windows OpenSSH), and **BYO Google Colab**.
- **Multimodal VLM & Whisper LoRA Foundation:** Versioned **Multimodal Bundle Manifests** ([`studio/migrations/0001_multimodal_bundles.sql`](../src/dataforge/studio/migrations/0001_multimodal_bundles.sql)) including strictly validated `audio_stt` containers (`WAV`/`FLAC`/`MP3`/`MP4`/`OGG` + `digest_version`), zero-copy read-only local bundle views, resumable O(1)-RAM chunked SSH staging, hardened `vlm.trl_sft.v1`, and **`audio.whisper_lora.v1` (CUDA Preview)** recipe compilation with fail-closed output manifest verification.
- **Eval Lab & Streaming Weight Surgery:** Deterministic **12-rule offline rubric engine** (adding `word_count` range grading plus pure-stdlib **WER / CER** metrics `max_wer` and `max_cer`), multi-run metric & regression diffs, batch prompt comparisons, and 32 MiB chunked O(1)-RAM `.safetensors` weight editing (`orthogonalize`, `scale`, `bias_shift`).
- **Standalone Exports & Hub Safety:** Export to **GGUF** (`q4_k_m`, `q8_0`, `f16` + Ollama `Modelfile`) or **`hf_merged`**, with Hugging Face 40-char commit-SHA pinning, `use_safetensors=True` / `trust_remote_code=False` runner enforcement, and pre-download supply-chain checks.
- **Zero-Bloat Stdlib Sidecar, 91-RPC Live IPC & Native MCP Server:** Pure Python stdlib core & modular desktop sidecar ([`service_training.py`](../src/dataforge/studio/service_training.py), [`service_multimodal.py`](../src/dataforge/studio/service_multimodal.py)), OS Keychain secret storage (`com.dataforge.desktop`), macOS Seatbelt / Linux Landlock subprocess sandboxing, **91-RPC Live IPC** (`dataforge.desktop.v1`, 92 Python methods incl. `shutdown`), `dforge --wait` polling across text/VLM/Whisper runs, native **`dforge mcp` stdio MCP server** (`15` compact `snake_case` tools, [`docs/mcp.md`](mcp.md)), 280 security & contract regression tests, and native 3-OS installers (macOS `arm64`, Windows `x64`, Linux `x64`).

---

## Pre-1.0 Focus — `v0.6.x` -> `v0.7.x` (Hardware E2E, VQA UI & Audio Workbench)

Following architecture and security review, DataForge expands beyond text-only fine-tuning incrementally — keeping the core Python sidecar 100% stdlib, preserving zero AGPL/GPL dependencies, and proving each transport and recipe end-to-end before freezing contracts.

### Phase 1 — `v0.6.x`: Live Hardware E2E, Desktop VQA UI & Packaging (`RFC Open` / `Help Wanted`)
- **Live CUDA VLM & Whisper Hardware Verification:** Exercise `vlm.trl_sft.v1` and `audio.whisper_lora.v1` against real Linux/Windows CUDA GPU nodes and real Hugging Face checkpoints (`trust_remote_code=False`, `use_safetensors=True`, commit-SHA pinning, bounded budgets, PEFT adapter + processor reload). (`vlm.trl_sft.v1` Unsloth acceleration remains gated on exact-boolean opt-in.)
- **Desktop VQA Thumbnail & Held-Out Eval UI:** Thumbnail and VQA Workbench flows backed by bundle/asset IDs (respecting 1 MiB IPC frame limits) plus offline held-out evaluation UI.
- **PyPI Distribution & Continued Modularization (`Help Wanted`):** Publish clean `pip install dataforge` releases; build on the `service_training.py` / `service_multimodal.py` split to modularize remaining oversized files (`lib.rs`, `cli/main.py`, `StudioPages.tsx`).

### Phase 2 — `v0.6.x+`: Audio Workbench & Deferred Training Methods
- **Waveform Review & Audio Inspection UI:** Wire existing `src/dataforge/media/` (`ffmpeg` normalization + `faster-whisper` ASR) and the pure-stdlib WER/CER engine (`v0.6.0`) into interactive waveform inspection UI workflows; defer TTS (`Orpheus`/`CSM`) and generic audio wrappers.
- **Deferred Fine-Tuning Extensions (Out of `v0.6.0` Scope):** Evaluate `DoRA`, `rsLoRA`, `train_on_responses_only`, contrastive embedding recipes (`embedding.contrastive.v1`), and alignment variants (`GRPO`, `KTO`, `SimPO`, `CPT`) only once base hardware verification and licensing audits complete.

### Contributor-Friendly Studio Extensions (`Help Wanted`)
- **Additional Eval Lab Rubric Rules:** Extend deterministic offline grading rules (for example `json_keys_present`) in [`eval_lab.py`](../src/dataforge/studio/eval_lab.py).
- **Ingest & Subtitle Edge-Case Coverage:** Harden SRT/VTT/ASS subtitle parsing and SFT/preference `.jsonl`/`.csv`/`.tsv` ingestion with broader fixture coverage.
- **Desktop Localization & Examples:** Add community UI translations in [`i18n.tsx`](../apps/desktop/src/i18n.tsx) and [`evalV4Strings.ts`](../apps/desktop/src/evalV4Strings.ts), plus sample bundles under [`examples/`](../examples/README.md).
- **Hardware & OS Verification Matrix:** Expand real-device smoke testing on Windows `x64`, Linux `x64`, and Apple Silicon Macs.

---

## Target Milestone — `v1.0.0` (Production GA) & Post-1.0

`v1.0.0` marks the stability guarantee for everyday local workstations, teams, and external agent integrations:

- **Frozen Proven Contracts:** Lock JSON-RPC (`dataforge.desktop.v1` / `dataforge.live.v1`), `dforge` CLI, multimodal bundle manifests, and verified output manifests for text + VLM workflows under strict Semantic Versioning guarantees.
- **Signed Desktop Distribution & OS Parity:** Add macOS Developer ID notarization and Windows Authenticode signing alongside `SHA256SUMS.txt`, Minisign signatures, and SLSA build provenance, with a public documentation site (`homepageUrl`).
- **Post-1.0 Extensions (Outside `v1.0.0` GA Gate):** Auto-captioning, image/video diffusion (`diffusers` Apache-2.0 recipe when demand warrants it), and multi-node/Omni orchestration (`ms-swift` once scheduler isolation and license audits pass). Copyleft runners (`SimpleTuner` AGPL-3.0, `diffusion-pipe` GPL-3.0) remain permanently excluded.

---

## How to Get Involved

- **Browse newcomer-friendly tasks:** Check open [`good first issue`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22help+wanted%22) tickets.
- **Propose a feature or RFC:** Start a thread in [GitHub Discussions → Ideas](https://github.com/rikkurea-boop/DataForge/discussions/categories/ideas).
- **Share your hardware results:** Log your OS/GPU setup in the [Hardware Compatibility Discussion](https://github.com/rikkurea-boop/DataForge/discussions).
- **Start coding in 5 minutes:** Follow the independent dev tracks in [`CONTRIBUTING.md`](../CONTRIBUTING.md).
