# Changelog

All notable changes to **DataForge** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.1] - 2026-12-11

### Changed

- **Desktop sidebar** now lists Home, Data (Data Hub), Model Studio, Eval Lab, and Settings as its five routes.
- **Data Hub** brings imports, jobs, and datasets into one view with a workspace folder picker and a drag-and-drop area for local files.
- **Model Studio Fine-Tune** uses redesigned cards and a three-tab compute selector for Fine-Tune Local, SSH GPU, and Colab.
- **Hugging Face Hub** searches the Hub in real time and removes the offline search catalog. The model README card renders a safe subset of Markdown, strips raw HTML, and displays link labels as plain text to prevent cross-site scripting (XSS).

### Fixed

- **Bundled sidecar** dispatches `dataforge-sidecar --cli` to the DataForge CLI entry point, fixing `DF624`.

## [0.7.0] - 2026-12-08

### Added
- **Forge Impact MVP & Basic Model CI (`src/dataforge_workbench/impact/`, `cli/cmd_impact.py`, `impact_commands.rs`, `ForgeImpactPanel.tsx`, `examples/case_studies/`, `docs/CASE_STUDIES.md`):**
  - Added external Hugging Face / PEFT LoRA artifact import with SHA-256 verification and SQLite schema migration (`migrations/0001_forge_impact.sql`), pure-stdlib O(1)-RAM `.safetensors` structural X-Ray & diff (`impact/xray.py`), and `lm-evaluation-harness` adapter (`impact/lm_eval_adapter.py`) with strict artifact-digest binding plus report-only external log ingestion (`impact/report_ingest.py`).
  - Added paired sample-level statistics (`impact/paired_stats.py` — exact McNemar & deterministic paired bootstrap CIs) with fail-closed statuses (`STALE`, `NOT_COMPARABLE`, `INCONCLUSIVE`, `CONTAMINATION_UNKNOWN`), LoRA scale sweep (`impact/lora_sweep.py`) that auto-marks prior evaluations stale, offline redacted HTML/JSON report export (`impact/report_export.py`), CLI acceptance gate (`dforge impact`), 8 bounded-JSON Tauri commands (`impact_commands.rs`), and 3 reproducible offline case studies.
- **Hugging Face Model Discovery & Quantization Browser (`studio/hf_catalog.py`, `cli/cmd_hf.py`, `hf_browser_commands.rs`, `HfModelBrowser.tsx`, `HuggingFaceHubPanel.tsx`):**
  - Added LM Studio–style GGUF quantization parser and hardware VRAM/RAM fit estimator (`studio/hf_catalog.py`), `.gguf` allowlist & magic header verification (`studio/huggingface.py`), opt-in HTTP Range resume, redacted download ledger, `dforge hf tree|downloads|cancel` commands, and 3 Tauri IPC commands (`hf_browser_commands.rs`).
- **Stage 1 Multimodal VQA/Audio Desktop Workflows, Windows Sandbox & Modularization (`studio/migrations/0003_multimodal_lineage.sql`, `studio/bundle_dedup.py`, `media_preview.py`, `VqaAudioWorkbench.tsx`):**
  - Added multi-parent multimodal lineage, pure-stdlib perceptual/spectral dedup & split-leakage audit, VQA thumbnail & audio waveform inspection previews, pure-stdlib Windows AppContainer sandbox containment, PyPI OIDC release workflow (`pypi-release.yml`), and structural modularization of `cli/main.py`, `StudioPages.tsx`, and `apps/desktop/src-tauri/src/lib.rs`.

### Changed
- **Desktop Startup & Visual Hierarchy Polish (`App.tsx`, `StudioPages.tsx`, `ModelStudioRoute.ts`, `EvalLabPage.tsx`, `ForgeImpactPanel.tsx`, `HuggingFaceHubPanel.tsx`, `styles.css`, `i18n.tsx`):**
  - Simplified desktop launch to open Overview (`home`) only by default, removed redundant `<FineTuneStepper />` chrome, replaced hardcoded header version with dynamic `healthPing()` version, normalized HF Hub / Model Browser CSS tokens, defaulted Model Studio to the `"finetune"` cell, added progressive disclosure `<details>` steps in Forge Impact, kept Eval Lab sub-tabs single-row with localized `eval.runtimeBadge`, and split the 238 KB `StudioPages` chunk via `React.lazy` dynamic imports.

### Fixed
- **Cross-Platform Safety & Boundary Hardening (`impact/service.py`, `impact/lm_eval_adapter.py`, `studio/huggingface.py`, `impact/store.py`):**
  - Enforced `ImpactService.run_lm_eval` artifact-path binding, permitted safe Windows backslashes in `output_path`/`model_args` without relaxing shell-metacharacter blocking, fixed HF concurrent pull staging isolation and opt-in Range resume, and preserved `dataforge_workbench` pure-stdlib and `state/repository.py` database boundary contracts (including 91 Live RPCs / 15 MCP tools unchanged).

## [0.6.1] - 2026-12-07

### Added
- **Canonical Contracts Registry & Drift Verification (`contracts/`, `scripts/generate_contracts.py`, `dforge`):** Added canonical JSON registries for Live IPC, MCP tools, and error catalogs with a pure-stdlib CI drift verifier (`generate_contracts.py --check`) and the `dforge` CLI alias (`pyproject.toml`).
- **Commit-State Idempotency Ledger & Bounded Control-Lane Scheduler (`desktop/commit_state.py`, `desktop/scheduler.py`):** Added durable sidecar idempotency tracking and bounded concurrency scheduling across desktop RPC dispatch.
- **2PC Multimodal Bundle Journal & Crash-Recovery Reconciler (`studio/migrations/0002_bundle_2pc_state.sql`, `studio/bundles.py`):** Added two-phase commit journaling and crash-recovery reconciliation for multimodal bundle materialization, plus isolated readonly bundle views and NTFS-safe cleanup.
- **Fail-Closed Checkpoint Resume & Training Acceptance Gate (`studio/checkpoint_manifest.py`, `studio/checkpoint_store.py`, `studio/resume_contract.py`, `studio/split_guard.py`, `studio/training_acceptance.py`):** Added SHA-256 checkpoint manifest verification, runtime digest / split guards, durable Whisper checkpoints, MLX/VLM resume reconciliation, and extended preflight checks.
- **Speech Normalization Profiles, Rubric Provenance & Pre-1.0 Roadmap (`studio/speech_normalization.py`, `studio/eval_provenance.py`, `studio/pair_quality.py`, `docs/ROADMAP.md`):** Added `strict_unicode_v1` / `vi_asr_v1` speech normalization, deterministic rubric provenance digests, and the pre-1.0 roadmap (`v0.6.x` → `v0.7.0` *Forge Impact* MVP → `v1.0.0` GA).

### Changed
- **PyPI Package & Import Namespace Rename (Issue #7):** Renamed the Python distribution to `dataforge-workbench` and the import namespace from `dataforge` to `src/dataforge_workbench/` (`pyproject.toml`, `apps/desktop/scripts/build_sidecar.py`), preserving wire protocol identifiers (`dataforge.desktop.v1`, `dataforge.live.v1`, `dataforge.plugin.v1`) and desktop product naming.

### Fixed
- **Windows SSH & Filesystem Hardening (`studio/ssh.py`, `live_ipc.rs`):** Enforced Windows owner-SID/`TokenOwner` ACL verification and safe cleanup for ephemeral SSH keys, added Win32 sharing-violation retries for artifact pinning, and fixed `live_ipc` auth timeout handling.

## [0.6.0] - 2026-12-07

### Added
- **Pro Training Engine, Preset Codec & Pre-Flight VRAM Estimator (`studio/training_config.py`, `studio/recipe_io.py`, `studio/preflight.py`, `StudioPages.tsx`, `desktopIpc.ts`, `i18n.tsx`):**
  - Added 18-field `ProTrainingConfig`, inert versioned JSON preset export/import (`dataforge.training_preset.v1`), and read-only `studio.estimate_vram`.
  - Built the **2-tier Quick/Pro Desktop UI** with 1,423 balanced EN/VI `i18n` keys and unified deterministic plan digests across CausalLM (`SFT` / `DPO` / `ORPO`), Seq2Seq, Google Colab `.ipynb` notebooks, and Apple Silicon MLX (`finetune.py`, `finetune_mlx.py`, `finetune_templates.py`).
- **Pure-Stdlib Speech Metrics & Strict `audio_stt` Bundles (`studio/speech_metrics.py`, `studio/eval_lab.py`, `studio/bundles.py`, `cli_fast.rs`):**
  - Expanded Eval Lab to **12 offline rubric rules**, combining the community `word_count` range rule (`PR #16`) with pure-stdlib **WER / CER** metrics (`max_wer` and `max_cer`).
  - Added strict `audio_stt` audio container validation (WAV/FLAC/MP3/MP4/OGG header/box bounds and `digest_version`) plus `dforge --wait` polling across text, VLM, and Whisper launches.
- **Whisper LoRA CUDA Preview (`audio.whisper_lora.v1`, `studio/recipes_whisper.py`, `service_multimodal.py`):**
  - Added standalone CUDA Preview script and Colab `.ipynb` compilation enforcing `use_safetensors=True`, `trust_remote_code=False`, and fail-closed output manifest verification.
- **91-RPC Live IPC (`dataforge.desktop.v1`, 92 Python methods with `shutdown`):** Added `studio.estimate_vram`, `studio.export_training_preset`, `studio.import_training_preset`, and `studio.whisper.finetune.launch` across Python sidecar (`protocol.py`, `adapter.py`), Rust (`live_ipc.rs`, `lib.rs`, `cli_fast.rs`), and typed frontend IPC while preserving all 87 `v0.5.0` RPCs and 15 curated `dforge mcp` tools.
- **v0.6.0 Security & Contract Regression Suite (`tests/test_v06_security_contracts.py`):** Added 280 automated checks verifying static + dynamic pure-stdlib compliance, RPC/MCP catalogs, `use_safetensors=True` / `trust_remote_code=False` across model & processor loaders, inert JSON preset bounds, and approved runner dependencies.

### Changed
- **Modular Studio Architecture & Hardened VLM/MLX Runners (`studio/service.py`, `studio/service_training.py`, `studio/service_multimodal.py`, `studio/recipes.py`, `studio/recipes_vlm.py`, `studio/finetune_mlx.py`):**
  - Delegated training and multimodal service orchestration into focused modules (`service_training.py`, `service_multimodal.py`) and thin `service.py` / `recipes.py` facades.
  - Tightened VLM Unsloth opt-in to exact-boolean `allow_unsloth_lgpl`, added pre-load `.bin`-only `DF618` guards for VLM, and added `mlx-lm>=0.32.0` + pre-quantized checkpoint pre-load guards for MLX.

### Fixed
- **Deterministic Desktop Tests, Input Hardening & Lint Cleanliness (`Team2BRegressions.test.tsx`, `protocol.py`, `cli_fast.rs`, `mcp.rs`, `recipes_vlm.py`, `service_training.py`, `service_multimodal.py`, `recipe_io.py`):** Eliminated `Team2BRegressions.test.tsx` timing flake, rejected duplicate JSON keys (`DF618`) in CLI/MCP inputs, rejected booleans in numeric preset hyperparameters, guarded UTF-8 unpaired surrogates and Windows reserved output names against `DF629` crashes, and resolved all 39 Ruff linter warnings across v0.6.0 Python changes.

## [0.5.0] - 2026-12-07

### Added
- **Multimodal Bundle Manifest & Read-Only Local Views (`studio/bundles.py`, `studio/migrations/0001_multimodal_bundles.sql`, `local.py`):**
  - Content-addressed `MultimodalBundleStore` with SQLite asset lineage, sharded JSONL bundles (`mmb-<16-hex>`), image/WAV header sniffing & decode budgets, and strict split-leakage checks across `split_group`, `asset_digest`, and derivative `parent_digest` chains.
  - Zero-copy read-only local bundle materialization (`DATAFORGE_BUNDLE_ROOT`, `0o444`/`0o555` on POSIX, NTFS-safe cleanup via `cleanup_readonly_view`).
- **Declarative Recipe Compiler & Fail-Closed VLM Baseline (`studio/recipes.py`, `studio/service.py`):**
  - Added `RecipeRegistry` (`compile(bundle, capabilities) -> JobPlan`) with deterministic `compute_plan_digest`, Apache-2.0 `vlm.trl_sft.v1` baseline (`trust_remote_code=False`), and fail-closed `verify_output_manifest` (`expected_bundle_digest` + `expected_plan_digest`) on completed local/SSH VLM runs.
- **Resumable O(1)-RAM Chunked Transport & Windows OpenSSH Targets (`studio/transport.py`, `studio/ssh.py`, `studio/service.py`):**
  - Added chunked asset/shard staging over SSH (`stage_bundle_over_ssh`) with SHA-256 verification and resumable manifests.
  - Added native Windows OpenSSH target probing, runner launching, termination, artifact pulling, and chunked transport alongside Linux GPU hosts.
- **Native `dforge mcp` Stdio MCP Server (`apps/desktop/src-tauri/src/mcp.rs`, `docs/mcp.md`):**
  - Embedded MCP server exposing 15 compact `snake_case` tools covering all 87 RPCs (including Eval Lab v0.4 `eval_*`, `pairs_export_preference`, and Multimodal v0.5 `recipes_list`/`bundles_*`/`vlm_finetune_launch`), `--print-config` generators (`claude`, `cursor`, `vscode`, `antigravity`, `codex`), and `--dry-run` / `--yes` safety gates.
- **87-RPC Live IPC (`dataforge.desktop.v1`, 88 protocol methods with `shutdown`):** Added `studio.recipes.list`, `studio.bundles.list`, `studio.bundles.get`, `studio.bundles.register_asset`, `studio.bundles.build`, and `studio.vlm.finetune.launch` across Python sidecar (`protocol.py`, `adapter.py`), Rust `live_ipc.rs`, and `cli_fast.rs`.

### Fixed
- **Packaged Sidecar, Windows CI & Security Hygiene (`build_sidecar.py`, `mcp.rs`, `Team2BRegressions.test.tsx`, `.gitleaks.toml`):** Bundled `src/dataforge/studio/migrations` in PyInstaller sidecar builds, made MCP & IPC path tests OS-portable across Windows/POSIX, waited for dataset option load before clicking `More datasets` in `Team2BRegressions.test.tsx`, and allowlisted synthetic PEM/token test fixtures in `.gitleaks.toml`.

## [0.4.0] - 2026-12-06

### Added
- **DPO & ORPO Preference Fine-Tuning (`pairs.py`, `finetune.py`, `finetune_mlx.py`, `finetune_templates.py`):**
  - Export and QA-validate preference datasets (`studio.pairs.export_preference`) from contrastive pairs or verified split manifests with preference column preservation (`chosen`/`rejected`).
  - Generate and execute **DPO** and **ORPO** alignment workflows with tunable `beta`, trait filtering, and checkpoint resume across local GPU/CPU, Apple Silicon **MLX**, **SSH remote GPU**, and **Google Colab** notebooks.
- **Colab GPU Fallback Resilience & Checkpoint Resume (`colab.py`, `compute.py`, `service.py`):**
  - Configurable GPU fallback order (for example G4 → T4) and automatic/confirmed checkpoint resumption (`checkpoint_resumed`, `fallback_resume_checkpoint`) across interrupted runs, with inline fallback notebooks bounded at `<= 256 KiB` (base64).
- **Eval Lab v0.4 (`eval_lab.py`, `service_eval.py`, `EvalLabV4Panel.tsx`):**
  - Deterministic **9-rule offline rubric engine** (`exact_match`, `contains`, `not_contains`, `regex`, `json_valid`, `json_schema`, `min_length`, `max_length`, `token_overlap`) via `studio.eval.run_rubric`.
  - Multi-run comparison and comparability checks via `studio.eval.diff_runs` and history listing via `studio.eval.results.list`, with `<= 768 KiB` IPC payload projections while full evaluation JSON remains persisted in workspace artifacts.
  - Memoized `EvalLabV4Panel.tsx` Desktop UI with full **EN/VI** localization, debounced Studio/Eval draft persistence (`studioDrafts.ts`), confirmation guardrails (`ConfirmActionButton.tsx`), and accessibility polish.
- **81-RPC Live IPC (`dataforge.desktop.v1`, 82 protocol methods with `shutdown`):** Added `studio.pairs.export_preference`, `studio.eval.diff_runs`, `studio.eval.run_rubric`, and `studio.eval.results.list` across Python sidecar, Rust `live_ipc.rs`, and typed frontend IPC.

### Fixed
- **Cross-Platform Atomic Writes & Windows Directory Pinning (`security/paths.py`, `pairs.py`, `service_eval.py`, `finetune_mlx.py`):** Allow write sharing (`FILE_SHARE_READ | FILE_SHARE_WRITE`, without `FILE_SHARE_DELETE`) on pinned Windows artifact directories and omit `dir_fd`/`src_dir_fd`/`dst_dir_fd` kwargs when no directory handle is supported while keeping strict POSIX `dir_fd` containment.
- **Eval Lab, Security & IPC Hardening:** ReDoS-bounded regex/JSON-schema checks, strict ZIP import limits, secret redaction parity, 1 MiB IPC frame-cap handling without sidecar crashes, and verified manifest preference column projection fixes.

## [0.3.0] - 2026-12-03

### Added
- **4-Layer Security Hardening:**
  - **OS Keychain & RAM Secret Vault (`security/secrets.py`, Rust `secrets.rs`):** Cross-language `dfsec1:` Keychain interoperability across native macOS Keychain, Windows Credential Manager, and Linux Secret Service, paired with `secrecy`/`zeroize` memory protection, token redaction, RPC management (`secrets.{status,set,delete}`), and legacy plaintext migration.
  - **OS Kernel Subprocess Sandboxing (`security/sandbox.py`):** macOS Seatbelt SBPL profiles, Linux Landlock syscalls (`PR_SET_NO_NEW_PRIVS` + ruleset enforcement), and credential-stripped subprocess environments.
  - **Model Supply-Chain Guards (`security/supply_chain.py`):** `.safetensors` header-first safety checks, pickle opcode inspection, GGUF bounds checks, Jinja2 SSTI scanning, and 40-char Hugging Face commit-SHA pinning.
  - **CI Supply-Chain & Release Provenance:** Automated `cargo-deny`, `osv-scanner`, `gitleaks`, `zizmor`, zero-AGPL/GPL license gate, Minisign verification, and SLSA build provenance attestation.
- **Modular Studio Compute Architecture:** Unified stdlib `ComputeBackend` protocol & registry (`compute.py`, `telemetry.py`) and clean module splits (`finetune_templates.py`, `finetune_export.py`, `weights_codec.py`, `weights_streaming.py`, `service_weights.py`) preserving full API and RPC parity.
- **Colab Chunked Streaming Downloads (>512 MiB) & SHA-256 Verification:** Streaming 8 MiB range/chunk downloads over `/files/...` with live progress telemetry, transient error retries, atomic file rename, SHA-256 verification, and large-checkpoint fallback guidance.
- **Apple Silicon Native MLX Backend (`execution_mode="local_mlx"`, `finetune_mlx.py`):** Native `mlx-lm` LoRA/QLoRA fine-tuning, adapter evaluation/comparison, and fused/GGUF export on Apple Silicon Macs with capability probing and automatic fallback diagnostics.
- **SSH Remote GPU Backend (`execution_mode="ssh_remote"`, `ssh.py`):** Configure and probe remote Linux GPU hosts (`studio.ssh.{configure,probe}`), upload datasets, execute isolated remote training/steering/eval jobs, stream telemetry, and zero-wipe ephemeral SSH key files.
- **Hugging Face Hub Integration (`huggingface.py`, `HuggingFaceHubPanel.tsx`):** Search Hub models, manage tokens securely via OS Keychain (`studio.hf.{status,auth}`), pin exact 40-character commit SHAs, scan artifacts before download (`studio.hf.pull`), and upload adapters/models (`studio.hf.push`).
- **Complete 77-RPC Live IPC & Pure-CLI v2 Parity:** Updated `dforge` CLI (`cli_fast.rs`), Rust `live_ipc.rs`, Python `protocol.py`, and Tauri Desktop UI with strict fail-closed `--yes` / secret redaction guardrails (`--value` argv blocking).

### Fixed
- **Cross-Language Keyring & Secret Vault Hardening:** Aligned Rust (`secrets.rs`) and Python (`security/secrets.py`) OS keyring slot/service naming across macOS/Windows/Linux, eliminated symlink traversal across all secret/workspace paths, prevented `--dry-run` workspace shortcut mutations, and redacted CLI argv/log previews.
- **Release & Updater Integrity Enforcement:** Enforced embedded Minisign public key verification at build and runtime (`build.rs`, `lib.rs`), strict release SHA verification in `.github/workflows/desktop-release.yml`, and updated sidecar build requirements (`pip 26.3`, `setuptools 84.2.1`) to clear CVE audits.
- **Training Split, M7/M11 Verification & Studio Stability:** Fixed LoRA fine-tuning data export to stream complete train/val splits without truncation or held-out leakage, fixed SSH hardware probing syntax, tightened M7/M11 verification & atomic artifact writes, and fixed transactional M8 SQLite migration `0007_m8_task_counts`.
- **Desktop UI & Sidecar Lifecycle:** Eliminated stale React/IPC race conditions across Dataset Review, Hub uploads, Eval hooks, GPU shutdown error reporting, headless job ownership, and bounded bridge shutdown.

## [0.2.0] - 2026-12-02

### Added
- **VS Code × Google Colab Hybrid Desktop Workbench:** Editor tab strip with close/reopen (`+`), sticky breadcrumbs, collapsible sidebar, bottom status bar (workspace switcher, local engine status, quick `EN`/`VI` toggle, `Auto`/`Light`/`Dark` theme cycler), Split View, invalid workspace recovery card, and in-app CLI overlay.
- **Pure-CLI Agent v2 (`dforge` · `dataforge.live.v1`) & Embedded Terminal:** Complete **67/67 RPC** parity via Desktop Live IPC or `--headless` bundled sidecar, on-demand `agent-brief` / `schema`, token-saving output filters (`--fields`, `--limit`, `--max-bytes`, `--summary`, `-c`), `--dry-run` / `--yes` confirmation guardrails on 9 destructive RPCs, `--wait` NDJSON polling, `$steps[i]` batch chaining, semantic exit codes (`0/1/2/3/4/5/10`), and one-click CLI installation from Settings.
- **Live Studio Telemetry, Cancellation & Batch Evaluation:** Real-time WebSocket/IPC run progress updates, cooperative run cancellation, persistent UI/Studio drafts, SFT `.jsonl`/`.csv`/`.tsv` import with QA diagnostics, and batch `--prompts` comparison across `eval steer`, `eval adapter`, and `studio compare-adapter`.
- **In-App Update Checker & Installer (`Settings`):** Check GitHub Releases (`v*`), verify release host and SHA-256 metadata, and install updates in-app.

### Fixed
- **Batch `--prompts` Comparison & CLI Forwarding:** Allowed empty `prompt` when `prompts` batch inputs are supplied on `studio.steering.compare` / `studio.adapter.compare` and wired `--prompts` across `eval steer`, `eval adapter`, and `studio compare-adapter`.
- **Fail-Closed `--yes` Guardrail on Plugin Admin RPCs:** Marked `plugin.developer_mode.set`, `plugin.repository.install`, `plugin.capability.install`, and `plugin.trust_revision` as destructive so CLI invocations require explicit `-y` / `--yes` confirmation.
- **Plugin Compatibility Range:** Updated built-in plugin manifests (`dataforge_compatibility = ">=0.1.0,<1.0.0"`) and passed `DATAFORGE_VERSION` explicitly to `PluginRegistry`.

## [0.1.0] - 2026-11-30

### Added
- **Cross-Platform Desktop Installers (macOS Apple Silicon `arm64`, Windows `x64`, Linux `x64` / `amd64`):** Automated 3-OS release pipeline in [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) producing `.dmg`, `.exe` (NSIS), `.msi`, `.deb`, `.AppImage`, and `SHA256SUMS.txt`.
- **Stage 3A Local Compute Execution (`mps` / `cuda` / `cpu`):** Run LoRA/QLoRA fine-tuning, contrastive steering vector extraction, and evaluation locally via `StudioService`, the Desktop JSON-RPC bridge, and the desktop app (`execution_mode="local"`), alongside Google Colab OAuth 2.0 and `.ipynb` notebook export.
- **LISA (Layer-wise Importance Sampled Activation):** Selective layer fine-tuning support via `lisa_layers` to reduce VRAM pressure.
- **Multi-Layer Abliteration & Contrastive Steering:** Refusal suppression across configured transformer layer ranges and prompt-level before/after output comparison.
- **O(1)-RAM Streaming Weight Surgery (`studio.weights.stream_bake`):** Out-of-core `.safetensors` layer editing via a 32 MiB chunked streaming worker and pure-stdlib fallback for single- and multi-shard checkpoints.
- **Standalone Export Targets:** Export fine-tuned/steered models directly to **GGUF** (with `Modelfile` for Ollama / `llama.cpp`) or **HuggingFace Merged** directories (`hf_merged` for MLX / CTranslate2).
- **VS Code-Style Rounded Tab Strip:** Refined desktop window tab styling for clearer navigation across tabs.
- **AI Agent Operation Guide (`AGENTS.md`) & Quick-Start Examples (`examples/`):** Dedicated operational manual and runnable sample files for coding/desktop AI agents and new users.

### Fixed
- **Cross-Platform Path & Pipe Handling:** Replaced POSIX-only `/` path checks in desktop protocol/capability validation with `Path.is_absolute()`, added Windows pipe line-reading timeout support, and added non-POSIX symlink/junction safety checks in local file ingestion.
- **Checkpoint Directory Picker & Inspection (`BUG-UI-01`):** Allowed selecting both checkpoint directories and individual files in Desktop UI validation and file browsing.
- **`bias_shift` Reload Diagnostics (`BUG-ARCH-01`):** Surfaced explicit runtime diagnostics instead of silent no-ops on `bias_shift` reload constraints.
- **Direct Directory `hf_merged` Export (`BUG-API-01`):** Streamlined local `hf_merged` export directly to the selected destination directory.
- **Chunked Streaming Math & Small-Dataset Warmup (`PERF-01`, `PERF-02`):** Eliminated full-tensor memory spikes in safetensors streaming and fixed zero-LR warmup edge cases on small datasets.

### Security
- **Local-Only Credentials & Stdlib Sidecar:** OAuth credentials remain isolated in `<workspace>/.secrets/` (`0600`) with automatic log redaction; packaged sidecar contains only Python 3.12 stdlib modules verified at build time.
