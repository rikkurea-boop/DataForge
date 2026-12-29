# DataForge support matrix

**Evidence review: 13 December 2026 · DataForge 1.0.0.** This is an evidence ledger, not a compatibility promise. **Train** means a real training run. **Inspect** means a DataForge X-Ray of the weights, not just a valid manifest. **Evaluate** distinguishes new model outputs from scoring saved answers. **Not tested** means no matching run is documented here, not that the operation is unsupported.

## Choose a route

These are execution options, **not proof of a successful run**. Hardware evidence is scoped to the individual cells below.

| Platform / route | Train | Inspect | Evaluate |
| --- | --- | --- | --- |
| macOS Apple Silicon (`arm64`) | Text LoRA on CPU or a compatible MLX model | Local CPU | Offline rubrics, paired reports or compatible local text inference |
| Linux `x64` | CPU text jobs with an ML runtime; optional NVIDIA GPU | Local CPU | Offline rubrics, paired reports or runtime-dependent inference |
| Windows `x64` | Isolated local worker where the session supports AppContainer; otherwise use remote compute | Local CPU | Offline rubrics, paired reports or live CUDA runs with a configured environment |
| Remote SSH GPU | Compatible Python environment and GPU on the remote host | Download, then inspect locally | Run supported remote jobs or import external scores |
| BYO Colab | OAuth-connected Google runtime or manual execution of an exported notebook | Download, then inspect locally | Import report-only results; notebook export alone is not a live run |

## Checks in 1.4.0-dev (≤70B Consumer Scope)

Real 4-column hardware capability snapshots (`DF-044` / `DF-080`, receipts: `DF044_DF080_APPLE_SILICON_16GB.md` and `DF044_DF080_RTX2060_SUPER_8GB.md`). Models **>70B** are out of scope for `v1.4.0`.

| Machine profile | Runtime / model | Context / slots / KV (req → eff) | Disk (GiB) | Peak RSS / VRAM Delta | TTFT cold / warm (ms) | Decode approx (tok/s) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Apple Silicon 16 GB (`arm64`) | `llama-server` `1.2.0 (build 13368)` · `SmolLM2-135M-Instruct-Q4_K_M.gguf` | `2048` / `1` / `f16` → `f16` | `0.0982` | `0.2729 GiB` (`279.48 MiB`) RSS | `91.94` / `6.30, 6.44` | `208.73` / `208.88, 210.21` | `measured_on_target` |
| Apple Silicon 16 GB (`arm64`) | LM Studio (`lms ps`) | — | — | — | — | — | `not_measured` (no active server) |
| Linux `x64` GPU | `llama-server` CUDA | — | — | — | — | — | `not_measured` (no GPU diagnostic receipt on this host) |
| Apple Silicon 16 GB / RTX 2060 SUPER 8 GB | `llama-server` `7B`–`70B` models / live Hermes tool loop | — | — | — | — | — | `not_measured` (do not extrapolate `SmolLM2-135M` receipts) |
| Windows `x64` RTX 2060 SUPER 8 GB | `llama-server` CUDA `0.3.0-dev (b10679)` · `SmolLM2-135M-Instruct-Q4_K_M.gguf` | `2048` / `1` / `f16` → `f16` | `0.0982` | `721.29` cold / `510.34` warm MiB RSS · `+263.0 MiB` VRAM | `15594.19` (CUDA init) / `27.76, 22.50` | `96.58` / `151.95, 152.07` (`371.36 / 365.61` engine) | `measured_on_target` |
| Windows `x64` RTX 2060 SUPER 8 GB | `llama-server` CUDA `0.3.0-dev (b10679)` · `SmolLM2-135M-Instruct-Q4_K_M.gguf` | `4096` / `1` / `f16` → `f16` | `0.0982` | `504.93` cold / `505.00` warm MiB RSS · `+307.0 MiB` VRAM | `92.49` / `27.48, 31.11` | `190.41` / `148.14, 147.35` (`343.47 / 355.69` engine) | `measured_on_target` |
| Windows `x64` RTX 2060 SUPER 8 GB | LM Studio (`lms` `f2451dc`) · `SmolLM2-135M-Instruct-Q4_K_M.gguf` | `2048` / `1` / default (`lms`) | `0.0982` | `884.57` cold / `888.15` warm MiB RSS (combined) · `+266.0 MiB` VRAM | `168.84` / `33.15, 29.12` | `225.82` / `168.30, 159.21` | `measured_on_target` |

## Checks in 1.1.0

These checks verify `v1.1.0` software gates and 3-OS reference Local Serving runs on `SmolLM2-135M-Instruct-Q4_K_M.gguf` (`llama-server b13171`). Historical `1.0.0` training evidence below remains unchanged.

| Workflow | What to check |
| --- | --- |
| Local Serving (3-OS Hardware QA) | **Linux x64 (`.deb` / container):** PSS unload receipt `CONSISTENT` (`idle` `19,659 KiB`, `loaded` `230,026 KiB`, `unloaded` `20,467 KiB`, `residual` `808 KiB` ≤ `32,768 KiB`), SSE first frame `63.1 ms`, isolated `hermes-agent v0.21.2` (`fallback_count=0`) loopback `POST /v1/chat/completions` HTTP `200` (`112.9 ms`), tool probe HTTP `200` (`403.8 ms`, `tool_calls_count=0`). **macOS arm64:** `llama-server b13171` ready `9,239.7 ms`, RSS `264.5 MiB`, SSE first frame `277.5 ms` (`330.1 ms` total), tool probe HTTP `200`. **Windows x64:** native `cargo test --locked local_serve_owner` `4/4`, `llama-server.exe b13171` ready `881.9 ms`, working set `192.4 MiB`, chat `POST` `91.3 ms` (`finish_reason=stop`), tool probe HTTP `200`. |
| MLX LoRA | If preflight reports `DF618` for too few validation groups, reduce the batch size or reserve more distinct groups. Repeated rows in one group still count once. Export requires at least one confirmed optimizer update. |
| Offline Eval Lab | Four of the 17 rubric rules check tool-call JSON, abstention, tool name and arguments. Missing or truncated answers still count toward the total. |
| Forge Impact | Check coverage and the A/A noise band before accepting a gain. Supply `source_group_id` for related samples and inspect the IDs of regressions even when the average improves. |

## Evidence by platform and model family

| Platform / family | Train | Inspect | Evaluate | Adapter reload | Processor or tokenizer reload |
| --- | --- | --- | --- | --- | --- |
| [Windows x64](#release-candidate-record) · Text | Recorded CUDA LoRA | Recorded X-Ray | Recorded generation and scoring, 24 prompts | Recorded PEFT | Base tokenizer loaded; adapter tokenizer not tested |
| Windows x64 · VLM | Recorded CUDA LoRA | Not tested | Image inference not tested | Recorded PEFT | Recorded image processor and tokenizer load |
| Windows x64 · Whisper | Recorded CUDA LoRA | Not tested | ASR inference not tested | Recorded PEFT | Recorded audio feature extractor and tokenizer load |
| [Linux x64](#linux-cpu-fixtures) · Text | Not tested | CPU, tiny base and LoRA | Saved text scoring only | CPU, 28 LoRA tensors matched | Base tokenizer IDs matched |
| Linux x64 · VLM | Not tested | CPU, synthetic base and LoRA | Image inference not tested | CPU, 4 LoRA tensors matched | Separate synthetic image processor and tokenizer passed |
| Linux x64 · Whisper | Not tested | CPU, synthetic base and LoRA | Saved transcript WER/CER only | CPU, 6 LoRA tensors matched | Separate synthetic audio processor and tokenizer passed |
| [Apple Silicon](#release-candidate-record) · Text | CPU / MLX route listed; specific run not documented | Not tested | Not tested | Not tested | Not tested |
| Apple Silicon · VLM | Not tested via `vlm.trl_sft.v1` (`local_mlx` rejected as Preview-only; CUDA required for Unsloth & 4-bit/8-bit) | Not tested | Not tested | Not tested | Not tested |
| Apple Silicon · Whisper | **Unsupported** via `audio.whisper_lora.v1` (`recipes_whisper.py` requires CUDA and rejects `local_mlx`) | Not tested | Not tested | Not tested | Not tested |

### Device/OS cross-check for Whisper and VLM (`DF-106`)

- **Whisper (`audio.whisper_lora.v1`, `src/dataforge_workbench/studio/recipes_whisper.py`):** Explicitly rejects `execution_mode="local_mlx"` (`DF618`) and raises at runtime when `torch.cuda.is_available()` is false (`"Whisper LoRA is CUDA Preview only and requires a CUDA-enabled PyTorch runtime"`). Recorded training evidence exists only on **Windows `x64` CUDA** (`openai/whisper-tiny`, manifest + PEFT/processor reload only; **no generated-transcript WER/CER inference run**). Linux `x64` has synthetic CPU reload/scorer fixtures only. Historical `V140_PHASE3_PRE_RELEASE_QA.md` notes an isolated MPS smoke (`openai/whisper-small`) outside `recipes_whisper.py`'s CUDA-only compiler path with no committed adapter/WER receipt in this repo, so Apple Silicon remains **unsupported/unverified**.
- **VLM (`vlm.trl_sft.v1`, `src/dataforge_workbench/studio/recipes_vlm.py`):** Rejects `local_mlx` as Preview-only; requires CUDA for `4bit`/`8bit` quantization and the Unsloth fast path. Unquantized TRL+PEFT has no hard CUDA check, but recorded `vlm.trl_sft.v1` evidence exists only on **Windows `x64` CUDA** (`HuggingFaceTB/SmolVLM-256M-Instruct`, PEFT + processor reload only; **no image-QA inference run**). Linux `x64` has synthetic CPU reload fixtures only. Apple Silicon has no committed `vlm.trl_sft.v1` receipt (`V140_PHASE3_PRE_RELEASE_QA.md` references an isolated MPS smoke on `video.vlm_sft_lora.v1` only).

## Experimental opt-in rsLoRA executor (`DF-106`)

| Recipe / Variant | Capability ID | Release tier | Execution support | Verification status | Hardware run status |
| --- | --- | --- | --- | --- | --- |
| `llm.sft_dora_rslora.v1` (`variant="rslora"`) | `llm.sft_rslora.v1` | `experimental_opt_in` | `executable` | `synthetic_verified` | **Pending real PyTorch/GPU run** (`not_measured` on Apple Silicon, Linux GPU, RTX 2060 SUPER 8 GB, and remote/Colab GPUs) |

### Hardware status ledger for `llm.sft_rslora.v1`, live `llama-server` diagnostics, and DF-112 presets

| Surface / Capability | Apple Silicon 16 GB (`arm64`) | Linux `x64` | Windows `x64` RTX 2060 SUPER 8 GB | Remote / Colab GPU |
| --- | --- | --- | --- | --- |
| `llm.sft_rslora.v1` (real PyTorch training + reload + holdout) | `not_measured` | `not_measured` (CPU mock tests only) | `not_measured` | `not_measured` |
| Live `llama-server` diagnostic (`SmolLM2-135M-Instruct-Q4_K_M`) | `measured_on_target` (`DF044_DF080_APPLE_SILICON_16GB.md`) | CPU loopback/PSS QA only (see `Checks in 1.1.0`); CUDA `not_measured` | `measured_on_target` (`DF044_DF080_RTX2060_SUPER_8GB.md`) | `not_measured` |
| DF-112 presets (`Qwen3`, `Llama 3.2`, `Gemma 3`, `Gemma 4 E2B`, `DeepSeek-R1-Distill`) | `not_measured` (template metadata only) | `not_measured` (template metadata only) | `not_measured` (template metadata only) | `not_measured` (template metadata only) |

> **Honesty note (`DF-112`):** The `MODEL_FAMILY_PRESETS` entries in `src/dataforge_workbench/studio/finetune_templates.py` provide validated LoRA module/quantization defaults and tokenizer-bundled chat-template guidance only. They are **not** certified hardware training runs. Do not extrapolate `Qwen2.5-0.5B` or `SmolLM2-135M` receipts to `Qwen3`, `Llama 3.2`, `Gemma 3`, `Gemma 4 E2B`, or `DeepSeek-R1-Distill`.

The `rslora` variant compiles a real PEFT/Transformers runner (`LoraConfig(use_rslora=True, use_dora=False)`, scaling `alpha / sqrt(r)`) that fails closed on missing ML dependencies, 0 training steps, zero weight update, missing `adapter_config.json` / `adapter_model.safetensors`, invalid `use_rslora` metadata, or failed reload/smoke checks, and passes artifacts through `training_acceptance.py` (keeping `reload_status` / `inference_status` / `holdout_status` strictly `"not_checked"` when omitted). Contract-tested end-to-end with mocked lightweight PyTorch/PEFT modules in `tests/test_df106_rslora_e2e.py` (**synthetic test only — not real GPU/torch evidence**). Prior repo note: `V140_PHASE3_PRE_RELEASE_QA.md` references an isolated dual-OS QA row (`DoRA+rsLoRA`), but no standalone rsLoRA executor script, saved adapter artifact, SHA-256 receipt, or holdout evaluation file exists in the repository; `benchmarks/wave4_colab/results/worker.py` explicitly rejects `use_rslora` in `surgery()`.

## Plan-only recipes (no verified training executor yet)

These 9 recipe tasks (including `llm.sft_dora_rslora.v1` default / `variant="dora"`) compile validated configuration plans only (`execution_support: "plan_only"`). Running their generated script writes `plan_manifest.json` with `trained: false`, `steps_completed: 0`, and `verification_status: "plan_only"` (no `job.done` completion event); passing `--execute` fails closed with exit code `2` and `job.error` (`DF618`).

| Recipe ID | Task | Release tier | Execution support | Verification status |
| --- | --- | --- | --- | --- |
| `llm.sft_dora_rslora.v1` (default / `dora`) | `text_dora_rslora` | `planned` | `plan_only` | `planned` |
| `llm.pref_kto_simpo.v1` | `text_kto_simpo` | `planned` | `plan_only` | `planned` |
| `llm.cpt.v1` | `text_cpt` | `planned` | `plan_only` | `planned` |
| `llm.rl_grpo.v1` | `text_grpo` | `preview` | `plan_only` | `planned` |
| `embedding.contrastive.v1` | `embedding_contrastive` | `planned` | `plan_only` | `planned` |
| `audio.tts_style_adapt.v1` | `audio_tts_style_adapt` | `preview` | `plan_only` | `planned` |
| `image.diffusers_lora.v1` | `image_diffusion_lora` | `experimental_opt_in` | `plan_only` | `planned` |
| `video.vlm_sft_lora.v1` | `video_qa_lora` | `experimental_opt_in` | `plan_only` | `planned` |
| `video.diffusers_motion_lora.v1` | `video_motion_lora` | `experimental_opt_in` | `plan_only` | `planned` |

**Verification dimensions (`training_acceptance.py`):** structural checks (`structure_status`), actual adapter/processor reload (`reload_status`), and smoke inference (`inference_status`) are recorded separately. Omitting a loader reports `reload_status: "not_checked"` and `*_reload_ok: false`; legacy acceptance dicts without explicit dimension keys normalize to `verification_level: "unverified"` / `reload_status: "not_checked"`.

**Sandbox descriptors (`runner_sandbox.py`):** `build_sandbox_launch_spec()` returns a declarative descriptor (`enforced: false`, `descriptor_only: true`). Active local subprocess isolation uses `dataforge_workbench.security.sandbox` via `studio/local.py`.

The Windows results are historical release-candidate reports, not new measurements. The Linux results below are a new **CPU-only** check. No Linux CUDA, Apple MLX/MPS, Windows CPU, remote SSH or Colab training was run for this review. A structural pass does not show that a base and adapter are compatible or that an end-to-end model will work.

## Linux CPU fixtures

**2026-12-13 11:07:07–11:07:49 UTC · 42.082 s including imports.** Debian 13, Linux 6.18.64 x86-64, AMD EPYC 9V74, one Torch thread; Python 3.12.16, Torch 2.9.1+cpu, Transformers 4.56.2, PEFT 0.17.1, Safetensors 0.6.2. Repository snapshot `f046a321`. Offline, seed 11011. No optimization step, model forward pass, generation or quality benchmark.

- **Text:** eight local JSON / Safetensors files checked by SHA-256 from [tiny-random-Llama-3](https://huggingface.co/llamafactory/tiny-random-Llama-3/tree/bf2a2e3bf199ad2ee96f02a3c00246c608db22a8) and its [external LoRA](https://huggingface.co/llamafactory/tiny-random-Llama-3-lora/tree/513b1e6c2e19c73f92644a352b62dd28eb63c980). Two independent local PEFT loads agreed. No Forge Impact pairing claim.
- **VLM / Whisper:** tiny, untrained Idefics3 and Whisper configurations based on the [small checkpoint test](../tests/test_v062_cuda_e2e.py#L203), not the Windows models. Base and LoRA tensors matched after save/reload. Independently generated toy processors preserved token IDs and pixel values (16 × 16 input) or audio features (1 s of silence at 16 kHz). No joint model/processor inference was tested.
- **[X-Ray](../src/dataforge_workbench/impact/xray.py):** base / adapter tensor counts were 21 / 28 (text), 34 / 4 (VLM), 50 / 6 (Whisper); no NaN or infinite tensors. **[Eval Lab](../src/dataforge_workbench/studio/eval_lab.py)** scored 1 of 2 fixed strings as exact matches. [Speech metrics](../src/dataforge_workbench/studio/speech_metrics.py) returned WER 1/2 and CER 1/3 on deliberately mismatched strings. These check the scorers, not model accuracy.

## Interpreting support tiers

- **CI-Tested on 3 OS** means software checks, not live model certification. [Public CI run 49091686262](https://github.com/rikkurea-boop/DataForge/actions/runs/49091686262) passed on all three platforms. It is not evidence for another branch or commit.
- **Local CPU / MLX Verified** is the historical Apple Silicon text-workflow label. The release record does not identify a per-model train, reload or evaluation result. Keep these cells unverified until a dated hardware run is available.
- **CUDA Opt-In Preview** applies to compatible NVIDIA hosts. The live tests require `DATAFORGE_LIVE_CUDA_E2E=1`, suitable hardware and dependencies; default contract tests do not train. Windows isolated workers fail closed when the required AppContainer session is unavailable. See [desktop release limits](DESKTOP_RELEASE.md).
- **Report-only evaluation** uses externally supplied scores. Release gates require explicit opt-in to accept them. These tiers do not guarantee speed, memory use or model quality.

## Release-candidate record

The [published v1.0.0 record](https://github.com/rikkurea-boop/DataForge/blob/9181aaeffcb5c945ed388014955a9ed108ebfc7b/docs/SUPPORT_MATRIX.md) was checked on 2026-12-13. Exact historical run timestamps, VLM/Whisper model revisions and most package versions were not recorded. Durations below are suite times, not training speed. The [multimodal live test](../tests/test_v062_cuda_e2e.py#L142) checks the output manifest and reloads PEFT and the processor, but does not score generated image answers or transcripts.

- **Windows `x64` (`NVIDIA GeForce RTX 2060 SUPER 8 GB`, CUDA 12.4, Python 3.12.13):**
  - **Text LLM + Forge Impact:** `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`) live CUDA LoRA training + 24-prompt held-out Eval Lab + full `dforge impact` CLI (`import -> xray -> eval-ingest -> compare -> gate -> report`) — `2 passed` (`459.25s`), gate `PASS`, `release_artifact_verified: true`, `24/24` paired samples, zero local-path/token leaks ([`tests/test_v100_live_text_and_impact_e2e.py`](../tests/test_v100_live_text_and_impact_e2e.py), `DATAFORGE_LIVE_CUDA_E2E=1`).
  - **VLM:** `HuggingFaceTB/SmolVLM-256M-Instruct` (`vlm.trl_sft.v1`) live CUDA LoRA training + PEFT/processor reload — `3 passed` (`30.08s`, `tests/test_v062_cuda_e2e.py -k vlm`).
  - **Whisper/ASR:** `openai/whisper-tiny` (`audio.whisper_lora.v1`) live CUDA LoRA training + `verify_output_manifest` + PEFT/processor reload — `3 passed` (`44.82s`, `tests/test_v062_cuda_e2e.py -k whisper`).
  - **Security & Contracts:** All 5 canonical contracts match codebase; live Windows AppContainer file/network isolation and job/profile cleanup passed (`2 passed` in `94.46s`, `tests/test_v062_win_appcontainer.py -k test_live_appcontainer`). Windows Credential Manager live roundtrip requires an interactive/CI logon session rather than key-based OpenSSH S4U logon (`winerror=1312`) and has a dedicated check in `ci-3os.yml` on `windows-latest`.
  - **Safety guardrail:** Generated runners enforce `USE_HUB_KERNELS=0` so `transformers>=5.x` never auto-downloads remote Hub kernels under `trust_remote_code=False`.
- **Linux `x64` (`AlmaLinux 10.2`, kernel `6.12.0`, Python `3.12.13`):**
  - All 5 canonical contracts match codebase; live Linux Landlock workspace write-isolation probe passed (`0.46s`); full CI Python suite (`2,852 passed, 44 skipped, 8 deselected` in `340.77s`); clean wheel build + isolated venv install smoke test (`import dataforge_workbench`, `dforge impact --help`, `dataforge init`) passed.
- **macOS Apple Silicon (`arm64`, Apple M1 Pro 16 GB):**
  - All 5 canonical contracts match codebase; live macOS Seatbelt sandbox probe passed (`0.24s`); full CI Python suite (`2,853 passed, 43 skipped, 8 deselected` in `61.29s`), Desktop TypeScript/Vitest suite (`23/23 files, 428/428 passed`), and Tauri Rust test suite (`158/158 passed`) verified locally.
