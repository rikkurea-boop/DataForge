# Changelog

All notable changes to **DataForge** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.5.1] - 2027-01-02

### Added
- **Paper2Exec Offline Sandbox Autonomy & Verification:**
  - Added human-granted, broker HMAC-SHA256 signed `sandbox_auto` workspace policy (`allow_network=False`, bounded timeout/output) controlled via Desktop UI toggle or CLI (`autonomy-get`, `autonomy-set`), keeping `manual` fail-closed by default.
  - Added real offline OS-sandbox `unittest` execution inside `SandboxedResearchRunner` with AST alias import bootstrap, fail-closed policy revocation, automatic broker receipt signing, and eligible `SPEC_LOCKED → VERIFIED` claim promotion.
  - Added read-only MCP `autonomy_status` (forbidding agent `autonomy_set` / `approve_bundle` / `sign_receipt`) and Paper2Skill `--overwrite` / `overwrite: true` with verified check counts in `SKILL.md` and manifest.
- **Desktop UI v3/v4 Polish & Unified Settings:**
  - Merged Settings & Diagnostics into 5-tab `UnifiedSettingsPage`, added `ModelsHubPage`, upgraded `ProLabsPage` to 3 tabs, aligned 5-column `RunHistory` table and dark `ForkTree` grid, added Light/Dark/Warm Forge theme system, refined Simple/Pro mode parity, and applied 219+ EN/VI copy updates with narrow-viewport fixes.

### Fixed
- **Paper2Exec, Paper2Skill & MCP:** Resolved 7 live QA bugs across MCP/ingest/decision/compatibility, fixed `local_repo` directory `Path` ingestion, fixed Paper2Skill reference test imports, scalar decision cells, title escaping, and multi-source citations.
- **CI Stability & Contract Parity:** Improved workspace selection and Labs wiring, isolated `self_improvement` clock jitter from CI load, isolated missing Lean runtime tests on Windows PATH, and regenerated canonical CLI contracts.

## [1.5.0] - 2027-01-01

### Added
- **100% MCP Coverage (`18` Default-Profile Tools):**
  - Added `dataforge_labs` exposing all 12 `labs/` modules (`auto_repair`, `budget_optimizer`, `experiment_editor`, `forge_hub`, `intelligence_lab`, `mergekit_preview`, `model_git`, `multi_adapter`, `node_graph`, `notebook_sync`, `self_improvement`, `studio_bridge`) to both Desktop App UI and MCP clients.
  - Added `dataforge_pro` exposing Multi-Worker status (`pro.multiworker.status`), Agent Sandbox policy/audit/exec (`pro.sandbox.policy_get`, `pro.sandbox.audit_list`, `pro.sandbox.exec`), and Local AI serving status (`live.local_serve.status`).
  - Expanded `dataforge_eval` with 6 Benchmark & Optimization actions (`settings_finder`, `quant_plan`, `mlx_eval`, `moe_cache_eval`, `pareto_eval`, `lora_merge`).
  - Expanded `dataforge_hub` (+`hf_auth`, `plugin_invoke`, `plugin_remove`, `plugin_repo_inspect`, `plugin_repo_install`, `plugin_capability_install`, `plugin_trust_revision`, `plugin_developer_mode_set`), `dataforge_studio` (+`whisper_finetune_launch`, `estimate_vram`, `export_training_preset`, `import_training_preset`, `colab_login`, `colab_exec_cell`, `colab_download_file`, `kaggle_*`), and `dataforge_ui` (+`theme`, `ui_mode`).
  - Exposed `dataforge_research` (Paper2Exec) in the default MCP profile alongside `--profile paper2exec` strict isolation.
- **Merged Desktop UI (Simple + Pro Modes):**
  - Upgraded `ProLabsPage` into a live 3-tab Pro workspace: *Labs Hub · 12 Modules (App + MCP)*, *Multi-Worker & Lease*, and *Agent Sandbox & Policy*.
  - Added inline `auto_repair` diagnostic action and Kaggle reattach action to `RunHistoryCell` while preserving the 5-column aligned `rh-table` layout.
  - Added one-click `settings_finder` optimal config recommendation strip in `AutoForgeWizard` and Benchmark & Optimization runner in `EvalLabPage`.
- **Version Parity:** Synced `src/dataforge_workbench/__init__.py` (`__version__ = "1.5.0"`), `contracts/mcp/tools.json`, and desktop runtime contracts.

## [1.4.2] - 2026-12-29

### Added
- **Project Library, Isolation & Full Run History (`DF-121`–`DF-124`, `DF-129`, `DF-150`):**
  - Added project-scoped workspace identities with multi-entry gating (`A → B → A` isolation), project library drawer with diacritic-insensitive search and safe unlink, and read-only project memory.
  - Added searchable full run history and fork drawer separating trial branches from serving promotion decisions.
- **AutoForge 6-Stage One-Click Fine-Tune Wizard (`DF-111`, `DF-115`):**
  - Added fail-closed AutoForge planning core and simplified 6-stage desktop UI (Dataset Audit → Hardware Preflight → GPU Release → Fine-Tune → Export & SHA-256 → Forge Impact Gate) with 18 Pro overrides tucked behind Advanced Settings.
  - Intentionally kept model swapping outside the AutoForge training pipeline; explicit manual swaps stay available via `model_swap` / Forge Impact.
- **Weight Surgery & Merge Stack UI (`DF-116`), Local Long-Memory v1 (`DF-113`), & Wave 4–8 Modules:**
  - Added `MergeStackPanel` lazy-mounted inside Eval Lab (`Weight Surgery` view) with fail-closed `MISSING` default, plus 10 additive CLI subcommands across `surgery`, `studio`, `impact`, and `research-map`.
  - Added open prior-art local memory (`SQLite FTS5` + hierarchical summary helpers), Paper2Skill retrieval, opt-in skill learning, idle research scheduler (OFF by default), sanitized local research sharing, cross-project transfer default-deny governance, retrieval/MoE eval gates, agent handoff with monotonic fencing tokens, and independent verification core.
- **Paper2Exec Batch & Hardware Presets (`DF-112`, `DF-151`–`DF-156`):**
  - Added multi-source batch planning with conflict resolution, updated model presets (`Qwen3`, `Llama 3.2`, `Gemma 3/4`, `DeepSeek`), and unified Local Serve settings inside Local AI.

### Fixed
- **Windows CI & Release Reliability (`DF-108`, `DF-109`):**
  - Increased wait deadlines in `mcp_tests.rs` to eliminate Windows `Get-Acl` timeout flakes.
  - Added docs-only change detection in `ci-3os.yml` so docs commits avoid unnecessary `macos-15` queue cancellations while keeping full 3-OS checks for code and releases.
  - Emitted ASCII-safe JSON (`ensure_ascii=True`) in `examples/vqa_audio/run_demo.py` for Windows `cp1252` pipes.
- **AutoForge UI Polish & Contrast (`DF-115`):**
  - Decluttered redundant helper annotations, widened stage card grid minimum to prevent narrow vertical wrapping, replaced awkward Vietnamese wording, and fixed light-theme contrast on `Unverified` badges using `theme.css` tokens.
- **Checkpoint Verification (`DF-159`):** Fixed missing import during downloaded checkpoint ZIP verification.

## [1.4.1] - 2026-12-27

### Added
- **Closed-loop Forge Impact & Behavior Lab workflow (`DF-102`, `DF-103`):**
  - Added single-transaction batch transcript import (64 MiB limit, atomic rollback, exact line errors), persisted revoke approval, renamed secondary action to `"Open Weight Surgery"`, and added primary `"Send approved set to Studio"` SFT/DPO/ORPO handoff with holdout leak checks.
  - Added `evaluate_and_compare_models(...)`, strict swap guardrails (stale score, artifact SHA-256 mismatch, missing holdout, repeat-run A/A noise band, `user_imported` provenance block under `require_live_eval=True`), confirmed swap/rollback with preserved `previous_artifact_ref`, 3 clickable EN/VI counters (**Fixed / Sửa được**, **Regressed / Hỏng thêm**, **Unchecked / Chưa kiểm tra**), provenance badges (`live_eval` / `machine_run` / `user_imported`), and send-back from Forge Impact to Behavior Lab.
- **Opt-in `llm.sft_rslora.v1` executor (`DF-106`):** Added `use_rslora=True` executor (`experimental_opt_in` / `synthetic_verified`, pending real PyTorch/CUDA GPU validation before GA) and `verify_rslora_training_output`.
- **Reproducibility & CI coverage (`DF-097`, `DF-107`):** Replaced the hardcoded CI pytest allowlist with auto-collection (`+737` tests), added `examples/reproduce_pillar_a_stats.py`, and added fixture smoke tests across docs/subtitles/audio/Range-resume/backup-restore/surgery.

### Fixed
- **Release links, onboarding & CLI clarity (`DF-096`):** Synced `README.md` and `README.vi.md` download links to `1.4.1` with version-parity test, separated Flow A (`sample_notes.txt`) and Flow B (`sample_sft_vi.jsonl`), added classification & `NO_EVAL_SPLIT` QA handling, and clarified Python vs. Desktop CLI MCP usage in `docs/mcp.md`.
- **Honest training plans & acceptance checks (`DF-098`):** Marked 9 unimplemented recipe scripts `plan_only` (never emitting fake `job.done`/`ok`), removed `ga`+`planned` contradictions in `capability_registry.py`, split `training_acceptance.py` into 3 explicit dimensions (`structure_status`, `reload_status`, `inference_status`), and marked `runner_sandbox.py` `descriptor_only=True`.
- **Behavior replay & multimodal eval integrity (`DF-099`, `DF-100`):** Separated `saved_answer_diff` from `model_rerun`, blocked false `config_fix_sufficient` verdicts on user-edited answers with empty `config_diff`, removed `min_length=1` group fallback override, rejected duplicate `A,A` nDCG inflation, enforced strict `bool` GRPO validation, and returned `INCONCLUSIVE` / `CONTAMINATION_UNKNOWN` when evidence is missing.
- **Labs safety & notebook sync (`DF-101`, `DF-104`):** Added locking, SHA-256 verification, atomic replace, and safe undo checks in `AutoRepair`; isolated `MergeKit Preview` copies with streaming hashes; marked `compose_adapters` honestly as `manifest_and_copy`; and fixed `notebook_sync.py` to emit `json.loads(...)`, preserve `max_tokens`/`tokenizer`, and scrub nested secrets during static metadata-only import.
- **Local AI diagnostics & latency separation (`DF-105`):** Piped bounded redacted stderr tails in `local_serve_owner.rs` with `target_lang`/OOM/incompatible-model diagnostics, separated `load_time_ms` / `first_request_ms` / `subsequent_request_ms`, and separated `operational_completion` from quality scores.
- **Desktop & contract hygiene:** Synced `contracts/cli/commands.json` for `DF-102`, kept the GPU power toggle enabled during background Colab telemetry probes, aligned `App.test.tsx` to `"Open Weight Surgery"`, and synced `apps/desktop/protocol/dataforge.desktop.v1.json` to `1.4.1`.

## [1.4.0] - 2026-12-20

### Added
- **Multimodal Training & Evaluation Foundation (`DF-060`–`DF-065`, consumer `≤70B` scope):**
  - Expanded support across 8 model families with explicit honesty labels: **Text LLM** (`GA`: DoRA, rsLoRA, SimPO, KTO, CPT), **Reasoning / GRPO** (`Preview`: `fp32` ratio guard & anti-gaming checks), **Embedding** (`Preview`, `DF-060`: 2-pass GradCache + retrieval contamination check), **Audio STT** (`GA`: Whisper LoRA), **VLM & Video QA** (`Preview`, `DF-063`: image + multi-frame video LoRA with temporal-shuffle gate), **Audio TTS** (`Experimental`, `DF-062`: Kokoro voicepack style delta with `espeak-ng` warning & stale-SHA tracking), **Image Diffusion** (`Experimental`, `DF-061`: SD UNet LoRA with human-review disclaimer & strict `use_safetensors=True`), and **Video Motion LoRA** (`Experimental`: `MotionAdapter` temporal `to_q`/`to_v` adapter; full AnimateDiff+SD1.5 E2E remains `planned`).
  - Added isolated subprocess runner protocol and OS-level sandboxing (`macOS Seatbelt` and `Windows Job Object` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), plus `DF-064` base shard zero-mutation SHA-256 verification.
  - Added `DF-044` / `DF-080` real 4-column hardware capability snapshots for Apple Silicon 16 GB and Windows `x64` RTX 2060 SUPER 8 GB.
  - Added Desktop Studio multimodal UI & telemetry updates, keeping the packaged sidecar pure Python stdlib.
- **Labs, SDK & Platform (`DF-052`–`DF-059`, `DF-066`–`DF-073`):** Added `labs/` pure-stdlib modules (7-stage Intelligence Lab, auto-repair, budget optimizer, branching experiment editor, multi-adapter composer, MergeKit preview with license audit, cycle-checked DAG node graph, 9-entity SQLite Model Git), `Forge Hub`, offline `DataForgeSDK`, and bidirectional secret-scrubbing notebook sync.

### Fixed
- **Live dual-OS QA fixes (macOS Apple Silicon 16 GB MPS `float16` & Windows `x64` RTX 2060 SUPER 8 GB CUDA `12.6`):**
  - Added `USE_HUB_KERNELS=NO` to isolated runner environment (`studio/runner_protocol.py`) to prevent `transformers 5.x` from downloading hub kernels or crashing Windows `sm_75` with `ModuleNotFoundError: No module named 'triton'`.
  - Defaulted `video.vlm_sft_lora.v1` (`studio/recipes_multimodal.py`) to `do_image_splitting=False` + `gradient_checkpointing=True`, reducing 4-frame `SmolVLM-256M` peak memory from ~20–22 GiB OOM down to `528.4 MB` (MPS) / `760.0 MB` (CUDA).
  - Enforced `model_id` alias across all 6 multimodal compilers (preventing silent bypass of unsupported-family blocklists), honored `duration_seconds` alias in `VideoVlmLoraRecipe`, and validated `1 <= num_frames <= 8` & `resolution > 0` in `VideoMotionLoraRecipe`.
  - Fixed macOS Seatbelt profile (`studio/runner_sandbox.py`) by adding `(import "system.sb")`, `(allow file-read-metadata)`, and `/bin`, `/sbin`, `/opt/homebrew`, `/dev` read rules (resolving `SIGABRT -6` under `sandbox-exec`).

## [1.3.2] - 2026-12-20

### Fixed
- Restored concurrent dataset staging (`nullcontext` transfer lock for dataset pulls; final rename remains locked) and path-based `os.stat` hard-link counting on Windows so `test_hub_pull_concurrency.py` and cleanup accounting pass on all 3 OSes.
- Re-triggered 3-OS Desktop and PyPI release builds after the `v1.3.1` tag missed this fix.

## [1.3.1] - 2026-12-19

### Added
- Top-level **Local AI** route (`local-ai`) with a Hermes-style minimal chat canvas, bottom pill composer, truncated model selector, live context window indicator pill + popover, settings modal (model management, `LocalServeGateway`, telemetry), and automatic light/dark theme token adaptation.
- **Global Model Store** (`~/.dataforge/models`) with zero-copy external GGUF discovery shared across Model Studio and Local AI.
- Automatic local `llama-server` runtime discovery (including canonical Homebrew/system paths) with an install guidance banner and re-check action when missing.

### Fixed
- Hardened Hugging Face GGUF downloads with 18s chunk timeouts, automatic HTTP `Range` resume, live speed/ETA/`verifying` progress telemetry, automatic `.staging` cleanup on cancel, and a 4-hour Rust pull timeout.
- Fixed false-positive `CHAT_TEMPLATE_SSTI` flagging of legitimate Jinja2 `namespace(...)` calls in Qwen3/Qwen3.5 GGUF chat templates.

## [1.3.0] - 2026-12-18

### Added

- Weight Surgery phases 1–2 add norm-preserving biprojection, spectral merging of LoRA adapters, quantization preservation controls and a collateral gate to flag regressions on unrelated text.
- ViewTuning guides users through choosing a goal, tuning parameters and applying the edit with safeguards. Desktop forwards the full surgery configuration to the worker over IPC.
- Forge Impact now opens as a top-level view. Drag tabs to reorder them. The bottom-right version pill opens a centered update dialog.

### Fixed

- Improved live synchronization between CLI actions and desktop views. P0–P2 fixes cover Colab runtime cleanup and reconnection, stale training status, launcher errors, version reporting and double application of the LoRA scaling factor.

### Pillar A multi-task benchmark

One Qwen3-4B-Instruct-2507 run used 200 Japanese-to-Vietnamese examples and 200 text-to-SQL examples. Higher (↑) is better for translation similarity (chrF++) and normalized SQL exact match. Lower (↓) is better for perplexity on unrelated anchor text. The gate allows up to a 25% increase in anchor perplexity over the base model.

| Model or merge | chrF++ ↑ | SQL exact match ↑ | Anchor perplexity ↓ |
| --- | ---: | ---: | ---: |
| Base | 25.243 | 3.5% | 28.67 |
| Translation specialist | 28.351 | 3.5% | 24.33 |
| SQL specialist | 24.787 | 80.0% | 26.01 |
| Linear average | 27.990 | 72.0% | 24.96 |
| Linear sum | 27.377 | 75.0% | 23.78 |
| DataForge TSV | 28.404 | 80.5% | 24.53 |
| DataForge TIES | 27.821 | 75.5% | 23.85 |

All seven passed the anchor gate. TSV led on both task scores, but its SQL margin over the SQL specialist was one example. Linear sum had the lowest anchor perplexity. These results describe this run only.

## [1.2.0] - 2026-12-17

### Added

- **DF-033..037 Behavior Lab (PR #206):** Added workspace-scoped SQLite failure capture and redacted explicit import (`src/dataforge_workbench/behavior/`), deterministic pre-train prompt/config replay via `eval_lab.grade_rubric_suite`, zero-leakage SFT/preference dataset export guarded by normalized prompt digests and `split_guard.assert_disjoint_splits`, `dforge behavior` CLI subcommands (`capture`, `import`, `list`, `approve`, `replay`, `build-dataset`), and the bilingual EN/VI `apps/desktop/src/BehaviorLabPanel.tsx` UI component.
- **DF-082 Offline Trust Root & DF-043 Deterministic Benchmark (PR #205):** Added pure-stdlib `dataforge.trust_root.v1` offline bundle verification (`src/dataforge_workbench/security/trust_root.py`), non-cherry-picking cold/warm benchmark execution (`src/dataforge_workbench/benchmark/`) with nearest-rank p95 latency, `DF-077` runtime attestation (reporting `"unknown"`/`"unavailable"` when unmeasured), `ImpactService.ingest_eval` row export, and `dforge verify-bundle` / `dforge bench` CLI commands.
- **DF-032 Opt-in Agent Tool Sandbox (PR #207):** Added default-deny capability policy, `chat_only` vs `tool_enabled` token scoping, symlink/traversal fail-closed checks, bounded child-tree termination on timeout/cancel, redacted audit receipts (`dataforge.agent_sandbox.audit.v1`) with DF-076 trajectory grading (`src/dataforge_workbench/agent_sandbox/`), and `dforge sandbox check|run` CLI commands.
- **v1.1.5 Hardening Folded In (PR #202, PR #203):** Wired `DF-078` anti-gaming impact flags (`within_aa_noise_band`, `aa_calibrated`, `prefill_vs_decode_split`, `best_of_n_flagged`), generic OpenAI-compatible multi-client quick-copy cards (Hermes, Open WebUI, Continue), Vietnamese Quick-Start starter banner, `dforge diagnose --hardware-gate`, and `DF-077` runtime attestation telemetry across `local_serve_owner`, `LocalChatShell`, and `EvalLab`.

### Changed

- **CI Parallelization & v1.1 Scaffolding Consolidation (PR #204):** Parallelized Python wheel/pytest, frontend build/Vitest, and Rust Cargo suites via `.github/scripts/run_ci_toolchains.sh`; allowed single interior ASCII spaces in `_internal/` bundle labels during Desktop inventory checks; and consolidated Rust `local_chat_v11` (`17 -> 5` files) and Python `local_serving_v11` (`31 -> 6` modules) while preserving frozen v1.0.0 manifest contracts.

## [1.1.2] - 2026-12-17

### Fixed

- **Desktop sidecar handshake version parity (`src/dataforge_workbench/desktop/adapter.py`, `apps/desktop/protocol/dataforge.desktop.v1.json`):** Synced `DATAFORGE_VERSION` and the desktop protocol fixture with release version `1.1.2` so 3-OS frozen sidecar handshake smoke tests pass and publish native installers cleanly.

## [1.1.1] - 2026-12-17

### Fixed

- **Desktop Release reusable-workflow permissions (`.github/workflows/desktop-release.yml`):** Granted `pull-requests: read` to `jobs.security-gate` to match `.github/workflows/security-audit.yml` (`jobs.gitleaks`), resolving GitHub Actions parse-time `startup_failure` on tagged Desktop Release runs and publishing 3-OS installers alongside `dataforge-workbench==1.1.1`.

## [1.1.0] - 2026-12-17

### Added

- **Cross-platform Local Serving Owner & Loopback HTTP Gateway (PR #192, PR #193).** Added `LocalServeController` (`apps/desktop/src-tauri/src/local_serve_owner.rs`) and `localServingAdapter` (`apps/desktop/src/localServingAdapter.ts`) wired into `LocalServePanel`, `LocalChatShell`, and `HfModelBrowser`. Features include:
  - Fail-closed single-file GGUF verification (`check_id`, GGUF header magic/version/tensors/KV, and full SHA-256 digest) and `llama-server` worker lifecycle (`local_serve_load`, `local_serve_unload`, `local_serve_quit`) with `env_clear()`, idle/loaded/unloaded PSS & RSS telemetry, and streaming Tauri `Channel` chat events (`local_serve_chat_send`, `local_serve_chat_cancel`).
  - Shared loopback (`127.0.0.1:0`) OpenAI-compatible HTTP gateway (`local_serve_http_start`, `local_serve_http_stop`) with constant-time Bearer authentication, `256 KiB` request caps, incremental SSE relay, and harmless tool-call probe (`local_serve_probe_tools`).
  - Fail-closed OS clipboard profile export (`local_serve_copy_profile`) and key revocation (`local_serve_revoke_profile`), never sending raw bearer credentials over Desktop IPC.
- **Eval Lab tool-call grading (DF-076, PR #142).** Four new rules bring `EVAL_RUBRIC_RULE_KINDS` to 17 in [the schema manifest](contracts/schemas/manifests.json). Use `tool_call_json_valid`, `tool_call_abstain_correct`, `tool_call_name_match` and `tool_call_args_match` to check syntax, whether a call was appropriate, the selected tool and its arguments. Strict JSON parsing never uses `eval()`, and argument matching distinguishes booleans from integers. Desktop controls and CLI RPCs support the rules. Results include per-sample failure reasons and a `tool_call_breakdown` summary accepted by Forge Impact.
- **Model Studio memory estimates (DF-002, PR #19).** The interactive VRAM estimator now covers DPO and ORPO for causal text models on hosts that advertise support for the training objective.

### Changed

- **Forge Impact comparison gates (DF-078, PR #138).** A/A calibration measures variation between runs of the same model. Gains inside that range can return `INCONCLUSIVE` with `WITHIN_AA_NOISE_BAND`. Comparisons check coverage, average all valid trials, flag `best_of_n` selection and separate prompt processing (prefill) from token generation (decode). McNemar tests and bootstrap intervals weight clusters by `source_group_id` so repeated examples from one source do not dominate. Reports identify improved and regressed samples by ID.
- **MLX training and LoRA scaling (DF-079, PR #139).** Preflight raises `DF618` when `val_group_count < batch_size`. Model Studio explains how to adjust validation. Training tracks `micro_steps` separately from confirmed `optimizer_steps` and blocks empty adapter exports when no update occurred. Scaling distinguishes `mlx_lora_ab` from `peft_lora_ab` and changes only the B matrices.

### Fixed

- **Eval Lab output accounting (DF-075, PR #44).** Grading distinguishes `completed`, `empty_output`, `missing` and `incomplete` so failed or truncated answers stay in the denominator. JSONL readers in `telemetry.py` and `steering.py` preserve `U+2028` and `U+2029` inside records.
- **Windows run records (PR #121).** Serialized run-record JSON reads and publication to avoid conflicts between readers and writers.
- **Three-OS CI (PR #123).** Bounded jobs to 15 minutes and Python test steps to 10 minutes.

## [1.0.0] - 2026-12-13

### Added

- **Frozen `v1.x` SemVer Contracts & Stability Policy (`contracts/`, `scripts/generate_contracts.py`, `docs/STABILITY.md`):** Froze five canonical manifests covering Live IPC RPCs, MCP tools, error codes, CLI command surfaces (`contracts/cli/commands.json`), and `.v1` schemas/enums (`contracts/schemas/manifests.json`), verified by pure-stdlib drift checks across 3-OS CI.
- **Eval Lab `json_keys_present` Rule & Parity (`src/dataforge_workbench/studio/eval_lab.py`, `apps/desktop/src/EvalLabV4Panel.tsx`):** Added offline top-level JSON key presence grading alongside full frontend validation parity (128-key cap, 256-char key limit, duplicate and control-character rejection).
- **Real-Hardware CUDA & 3-OS Verification (`tests/test_v100_live_text_and_impact_e2e.py`, `docs/SUPPORT_MATRIX.md`):** Verified real CUDA LoRA workflows across Text LLM (`Qwen/Qwen2.5-0.5B-Instruct`) + full `dforge impact` CLI gate (`PASS`), VLM (`HuggingFaceTB/SmolVLM-256M-Instruct`), and Whisper/ASR (`openai/whisper-tiny`) on NVIDIA RTX 2060 SUPER, plus native Linux Landlock, Windows AppContainer, macOS Seatbelt, and clean PyPI wheel smoke tests.
- **Static Documentation Site & Community Guidance (`docs/site/`, `.github/workflows/docs-pages.yml`, `docs/CASE_STUDIES.md`, `examples/case_studies/`):** Added a zero-JS static documentation site deployed via GitHub Actions and expanded offline Forge Impact case studies.

### Changed

- **Desktop Shell & CLI Modularization (`apps/desktop/src/`, `apps/desktop/src-tauri/src/`):** Decomposed monolithic `App.tsx`, `StudioPages.tsx`, `lib.rs`, and `cli_fast.rs` into focused submodules while keeping protocol and IPC contracts intact.
- **Built-in Plugin Compatibility (`src/dataforge_workbench/plugins/builtin/*/dataforge-plugin.toml`):** Updated all five built-in plugins to support DataForge `1.x` (`>=0.1.0,<2.0.0`).
- **Release Pipeline Hardening (`.github/workflows/{ci-3os,desktop-build,pypi-release}.yml`):** Enforced version-matched sidecar smoke tests (`health.ping` / `ready`), PyPI tag-to-package version equality, and Minisign + `SHA256SUMS.txt` + SLSA provenance publication.

### Fixed

- **Block Remote Hub Kernel Downloads (`studio/finetune_templates.py`, `studio/recipes_whisper.py`):** Forced `os.environ["USE_HUB_KERNELS"] = "0"` in generated runners so `transformers>=5.x` never auto-fetches remote Hub kernels when `trust_remote_code=False`.
- **Recursive Forge Impact Report Path Sanitization (`impact/report_export.py`, `impact/eval_contract.py`):** Preserved validated `artifact_kind` values (`hf_checkpoint`, `hf_merged_export`) during token redaction and recursively stripped local Unix/Windows paths across `source_path`, `model_id`, `base_model_name_or_path`, `xray`, and nested `evaluation_provenance` in JSON and HTML reports.
- **Linux Sandbox Parent Status & Rust CLI Timeouts (`security/sandbox.py`, `studio/local.py`, `impact_commands.rs`):** Fixed Linux Landlock parent `network_isolated` state reporting and added bounded execution timeouts (`DF626`) with child kill/reap in Tauri `run_workbench_cli`.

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

[1.5.1]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.5.1
[1.5.0]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.5.0
[1.4.2]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.4.2
[1.4.1]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.4.1
[1.2.0]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.2.0
[1.1.2]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.1.2
[1.1.1]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.1.1
[1.1.0]: https://github.com/rikkurea-boop/DataForge/compare/v1.0.0...v1.1.0
