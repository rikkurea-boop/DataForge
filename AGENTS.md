# AGENTS.md — AI Agent Operation Manual for DataForge

This document enables external AI agents (coding agents, desktop/GUI automation agents, and orchestration workflows) to operate **DataForge** deterministically without prior source-code context.

---

## 1. Execution Model & Interface Selection

DataForge exposes four interfaces over the same workspace SQLite state and content-addressed artifact store:

| Interface | Best Used For | Structured Output / Control |
| :--- | :--- | :--- |
| **Fast Synchronized CLI (`dforge` · `dataforge.live.v1`)** | **Primary AI agent interface** covering all **77 RPC methods** via Desktop Live IPC (or `--headless` bundled sidecar): workspace, ingest, jobs, datasets, review, search, export, Model Studio, Eval Lab, diagnostics, and plugins | Single-line compact JSON (`-c`), on-demand `schema`, filters (`--fields`, `--limit`, `--max-bytes`, `--summary`), guardrails (`--dry-run`, `--yes`), async `--wait`, `$steps[i]` batch chaining, semantic exit codes |
| **Python CLI (`dataforge`)** | Offline single-node pipeline execution, `tool` dispatcher, and `dataforge live` LiveClient wrapper | Append `--json` (or `--compact` under `dataforge live`) for machine-readable output |
| **Python API (`dataforge_workbench.studio.service.StudioService`)** | Direct in-process Python automation (`execution_mode="local"`, SFT `.jsonl/.csv/.tsv` import, `weights_*`, `vector_*`, `adapter_compare`, `model_export`) | Returns structured Python `dict[str, Any]` |
| **Desktop App (`DataForge.app`)** | Interactive workspace onboarding, human review queue (`Review`), visual weight/neuron heatmaps, browser-based Google OAuth login, built-in CLI terminal overlay | Tauri v2 UI + Live IPC TCP bridge (`dataforge.live.v1`) backed by pure-stdlib `dataforge-sidecar` |

**Agent Rule of Thumb:**
- If you have shell access and do **not** need GUI visual inspection, prefer **Pure-CLI Agent v2 (`dforge -c ...`)** first: run `dforge -c agent-brief` once, inspect exact RPC parameters on demand with `dforge -c schema <method|ns>`, and pass `--fields` / `--limit` / `--max-bytes` / `--summary` to keep context compact.
- Use Python **`StudioService`** (or `dataforge_workbench.cli.live_client.LiveClient`) when orchestrating directly from Python without invoking `dforge`.
- If you are automating **DataForge Desktop UI** directly, follow **Section 3 (Critical Gates)** and **Section 4–5 (Desktop Shell & Tab Manual)**—all UI labels are listed in **English / Tiếng Việt** so you can operate regardless of the active language setting.

---

## 2. Platform Support & Environment Reality

| Surface | Supported Platforms | Notes / Binary Acquisition |
| :--- | :--- | :--- |
| **Desktop App (`DataForge`)** | **macOS Apple Silicon (`arm64`)**, **Windows (`x64`)**, **Linux (`x64` / `arm64`)** | macOS uses `.dmg`/`.app`; Windows uses `dataforge-sidecar.exe` + NSIS `.exe` / `.msi`; Linux uses `.deb` / `.AppImage`. Prebuilt installers are produced natively per OS via [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml) on GitHub Releases or built locally from source. |
| **Python Core & CLI (`dataforge`)** | **macOS**, **Linux**, **Windows** | `src/dataforge_workbench/state/locks.py` uses POSIX `fcntl.flock` on macOS/Linux and `msvcrt.locking` on Windows, keeping SQLite workspace state authoritative across all 3 platforms. |

**Optional ML & Document Runtimes (Never Assumed Installed):**
- The packaged Desktop sidecar ships **pure Python stdlib only**.
- Optional parsing/media packages live in your Python environment (`docling`, `unstructured`, `asr` / `faster-whisper`, `nllb`). Verify availability before choosing those profiles.
- Local model training/inference (`execution_mode="local"`) executes inside an external Python interpreter (`local_python`) that you configure in **Model Studio → [1] Runtime** (or `StudioService.colab_configure(..., local_python=..., execution_mode="local")`) with `torch`, `transformers`, `peft`, `trl`, and `safetensors` installed.

---

## 3. Critical Gates & Invariants (Read Before Acting)

1. **Workspace Gate (Desktop UI Blocker):**
   - **Rule:** Nearly every action form—including `Import`, `Datasets`, `Model Studio`, and `Eval Lab`—remains hidden or shows an empty/setup prompt until a valid, existing local workspace directory is selected and initialized.
   - **Recovery:** Open **`Overview` (`Tổng quan`)** (or click the bottom **Status Bar** workspace pill) and click **`Open workspace` (`Mở không gian`)** or **`Create a new workspace` (`Tạo không gian mới`)**. On macOS, if `~/Library/Application Support/com.dataforge.desktop/desktop-preferences.json` points to a deleted directory, re-select a valid folder immediately.
2. **Dataset Dependency for Fine-Tuning:**
   - **Rule:** Fine-tuning requires either a verified dataset manifest ID (`MANIFEST_ARTIFACT_ID` from Step 1/2) or an imported SFT dataset file (`.jsonl`, `.csv`, `.tsv`) inside Model Studio.
3. **Steering Dependency for Eval Lab `[3] Steering A/B`:**
   - **Rule:** Comparing Base vs Steered outputs requires extracting at least one steering vector first in **Model Studio → `[3] Steering`**.
4. **Secret Handling:**
   - **Never** read aloud, log, print, commit, or exfiltrate files under `<workspace>/.secrets/` (where Google OAuth credentials/tokens are stored with `0600` permissions).
5. **CLI Flag Boundary & Pure-CLI v2 Guardrails:**
   - **Never dump full schemas or guess payloads:** Use `dforge -c schema <method|ns>` (on-demand) before calling unfamiliar RPCs, and pass `--fields` / `--limit` / `--max-bytes` / `--summary` to minimize token usage.
   - **Preview & explicit confirmation:** Pass `--dry-run` to validate and preview mutating RPCs without writing state. The 9 destructive / owner-confirmed RPCs (`plugin.remove`, `plugin.developer_mode.set`, `plugin.repository.install`, `plugin.capability.install`, `plugin.trust_revision`, `studio.weights.stream_bake`, `studio.colab.disconnect`, `studio.pairs.delete`, `diagnostics.fix_safe`) fail closed with exit code `10` (`DF_CONFIRM_REQUIRED`) unless `-y` / `--yes` is passed.
   - **Local & full-RPC parity:** `dforge studio` / `dforge eval` (via Desktop Live IPC or `--headless`), `StudioService`, and Desktop UI expose all **77 RPC methods** including `execution_mode="local"`, `"local_mlx"`, `"ssh_remote"`, SSH/HF Hub operations, SFT/pairs import, weight surgery, vector inspection/editing, adapter comparison, and GGUF/HF export. Only the legacy offline Python CLI subcommands (`dataforge studio finetune|steer-extract|steer-compare`) are restricted to `colab_api` or `notebook_fallback`; always pass `--json` on standalone `dataforge` calls.

---

## 4. Desktop Shell Anatomy

DataForge Desktop uses a **VS Code × Google Colab Hybrid** layout:

1. **Left Collapsible Sidebar** (toggle via top-left button or `Cmd/Ctrl+B`), organized by workflow phase:
   - `START` / `BẮT ĐẦU`: `Overview` (`Tổng quan`)
   - `STEP 1 · IMPORT DATA` / `BƯỚC 1 · NHẬP DỮ LIỆU`: `Import` (`Nhập dữ liệu`), `Jobs` (`Công việc`)
   - `STEP 2 · CHECK DATASET` / `BƯỚC 2 · KIỂM TRA DỮ LIỆU`: `Datasets` (`Bộ dữ liệu`), `Review` (`Duyệt`), `Search` (`Tìm kiếm`), `Export` (`Xuất dữ liệu`)
   - `STEP 3 · FINE-TUNE & TEST` / `BƯỚC 3 · FINE-TUNE & KIỂM THỬ`: `Model Studio`, `Eval Lab`
   - `SYSTEM` / `HỆ THỐNG`: `Diagnostics` (`Chẩn đoán`), `Settings` (`Cài đặt`)
2. **Top Editor Tab Bar (`role="tablist"`):**
   - Defaults to 5 tabs: `Overview`, `Import`, `Datasets`, `Model Studio`, `Eval Lab`.
   - Click any tab to switch panes; click `×` to close (always keeps at least 1 tab); click `+` (`Open a view tab` / `Mở tab mới`) to open closed or secondary routes (`Jobs`, `Review`, `Search`, `Export`, `Diagnostics`, `Settings`).
3. **Sticky Breadcrumb Bar:** Displays current workflow step, route title, and active workspace pill.
4. **Bottom Status Bar (24px):** Interactive quick-controls from left to right:
   - Workspace switcher (opens folder picker)
   - Local engine readiness (`Local engine` / `Động cơ cục bộ`)
   - Quick language toggle (`EN` / `VI`)
   - Quick theme cycler (`Auto` / `Light` / `Dark`)
5. **Context Help (`?` button):** Opens the in-app step guide (`ContextHelpDialog`) for the active tab.

---

## 5. Complete Tab-by-Tab Manual (All 11 Routes)

### 1. `Overview` / `Tổng quan` (`START`)
- **Purpose:** Workspace entry point, status summary, and quick jump to Step 1 / Step 3.
- **Prerequisites:** None.
- **What to do:**
  1. Verify workspace state in the top card. If missing/unconfigured, click **`Open workspace`** (`Mở không gian`) or **`Create a new workspace`** (`Tạo không gian mới`).
  2. Review recent processing jobs and prepared dataset counts.
  3. Click workflow cards `01 Import` → `02 Datasets` → `03 Model Studio` → `04 Eval Lab` as needed.
- **Next Tab:** `Import` (`Nhập dữ liệu`) to ingest raw files, or `Model Studio` if a verified dataset or SFT file is already ready.

### 2. `Import` / `Nhập dữ liệu` (`STEP 1`)
- **Purpose:** Bring local files or URL inspections into a DataForge workspace and launch an ingestion run.
- **Prerequisites:** Valid open workspace.
- **Supported Input Profiles:**
  - `text`: `.txt`, `.md`
  - `subtitle`: `.srt`, `.vtt`, `.ass`, `.ssa`
  - `document`: `.pdf`, `.docx`, `.pptx`, `.txt`, `.md` (uses `docling` or `unstructured` according to document policy if installed)
  - `media`: audio/video requiring optional FFmpeg + FasterWhisper (`asr`)
  - *(Note: Ready-made supervised fine-tuning files `.jsonl`, `.csv`, `.tsv` can also be imported directly inside `Model Studio`.)*
- **What to do:** Select a local source file → pick an available profile (`text`, `subtitle`, `document`, or `media`) → optionally select `nllb` teacher translation if available → start import. DataForge navigates to `Jobs`.
- **Next Tab:** `Jobs` (`Công việc`).

### 3. `Jobs` / `Công việc` (`STEP 1` · secondary via `+` or sidebar)
- **Purpose:** Monitor background pipeline execution cleanly without guessing progress.
- **What to do:**
  1. Inspect job status (`RUNNING`, `FAILED`, `COMPLETED`) and task details.
  2. Click **`Resume`** (`Tiếp tục`) only for interrupted `RUNNING` jobs, or **`Retry`** (`Thử lại`) for `FAILED` jobs after fixing the root cause shown in `Diagnostics`.
- **Next Tab:** `Datasets` (`Bộ dữ liệu`) once completed.

### 4. `Datasets` / `Bộ dữ liệu` (`STEP 2`)
- **Purpose:** Browse verified dataset manifests, inspect split contents (`train`, `validation`, `test`), lineage, and QA badges (e.g., `SILVER`).
- **Prerequisites:** At least one completed dataset run in the workspace.
- **What to do:**
  1. Select a dataset from the list and rename/organize its display label if helpful.
  2. Switch between `train`, `validation`, and `test` splits and paginate through records.
  3. Note/copy the verified **`manifest` artifact ID**—this ID is selected in `Model Studio` for fine-tuning or used in `Review` / `Search` / `Export`.
- **Next Tab:** `Review` (`Duyệt`), `Export` (`Xuất dữ liệu`), or `Model Studio`.

### 5. `Review` / `Duyệt` (`STEP 2` · secondary)
- **Purpose:** Resolve items queued by QA checks before final dataset export.
- **What to do:** Filter by status → pick an item → inspect source text, candidate output, and QA checks → explicitly choose **Accept**, **Reject** (`Từ chối`, never deletes source data), or edit + re-run QA → confirm.
- **Important:** Do **not** fabricate review items or approvals; an empty queue means no items need review.
- **Next Tab:** `Datasets` (`Bộ dữ liệu`) or `Export` (`Xuất dữ liệu`).

### 6. `Search` / `Tìm kiếm` (`STEP 2` · secondary)
- **Purpose:** Offline local search across verified dataset records (strictly local FTS/token ranking; sends nothing externally).
- **What to do:** Select a dataset → enter query words → paginate with Next results.
- **Next Tab:** `Export` (`Xuất dữ liệu`).

### 7. `Export` / `Xuất dữ liệu` (`STEP 2` · secondary)
- **Purpose:** Write a verified dataset package to a local destination directory.
- **What to do:**
  1. Step 1: Select a verified dataset and confirm its summary.
  2. Step 2: Click **`Choose destination folder`** (`Chọn thư mục lưu`) and pick an **empty/new** folder (DataForge preserves existing files rather than overwriting).
  3. Step 3: Click **`Export dataset`** (`Xuất bộ dữ liệu`) and record the exact output path printed on completion.
- **Next Tab:** `Model Studio`.

### 8. `Model Studio` (`STEP 3`)
- **Structure (Colab × VS Code Hybrid):** Contains a Notebook Toolbar with filter tabs (`All cells` | `[1] Runtime` | `[2] Fine-Tune` | `[3] Steering` | `[4] Runs` when runs exist) and sequential `[1]`–`[4]` execution cells. Defaults to `All cells`.
- **Prerequisites:** Valid open workspace.
- **Cell Controls:**
  - **`[1] Runtime` (Compute Configuration):**
    - Choose `execution_mode`:
      - `local` (runs directly on macOS Apple Silicon `mps`, NVIDIA `cuda`, or `cpu`): enter your **Local Python Path** (`local_python`), select `Local device` (`auto`, `cuda`, `mps`, `cpu`), click **`Probe Local Hardware`** (`Quét phần cứng cục bộ`) to verify installed packages (`torch`, `transformers`, `peft`, `trl`, `safetensors`, `bitsandbytes`, `unsloth`) and hardware tier, then save config.
      - `colab_api` (Google Colab GPU API): provide your Google OAuth Desktop Client ID / `client_secret.json`, select GPU runtime spec (e.g., `gpu_t4`), and sign in with Google (`colab-login`).
      - `notebook_fallback`: 1-click self-contained `.ipynb` notebook generation inside `<workspace>/studio/notebooks/` (requires zero OAuth setup).
  - **`[2] Fine-Tune` (Unsloth LoRA Fine-Tune):**
    - Optional shortcut: Import an existing SFT file (`.jsonl`, `.csv`, `.tsv`) directly in Studio.
    - Select a verified **`manifest`** (or imported SFT dataset), select a **`base_model`** preset (CausalLM such as `unsloth/Qwen3-0.6B-unsloth-bnb-4bit`, `Qwen/Qwen2.5-0.5B-Instruct`, etc., or Seq2Seq `facebook/nllb-200-distilled-600M`), adjust `epochs`, `lora_r`, `learning_rate`, optional `lisa_layers`, and optional `vaccine_vector_id`, then launch fine-tuning.
  - **`[3] Steering` (Anthropic-Style Contrastive Pairs & Steering Vectors):**
    - Add contrastive pairs manually (`trait`, `prompt`, `positive_response`, `negative_response`) or click **`Import pairs from dataset`** (`Nhập cặp từ bộ dữ liệu`).
    - Set `layer_fraction` (default `0.6`) and extract a steering vector.
  - **`[4] Runs` (visible once Studio runs exist):** Track live status (`allocating_gpu`, `uploading_dataset`, `running_training`, `downloading_adapter`, `completed`, `failed`) and elapsed duration.
- **Next Tab:** `Eval Lab`.

### 9. `Eval Lab` (`STEP 4`)
- **Structure:** Notebook Toolbar (`All cells` | `[1] Adapters` | `[2] Weight Surgery` | `[3] Steering A/B` | `[4] Export`) + sequential cells:
  - **`[1] Adapters`:** Select a completed LoRA run, enter single or batch evaluation prompts (up to 16 lines), choose `execution_mode`, and run Base vs Fine-Tuned comparison. Also embeds **`WeightInspectorSection`** to inspect checkpoint layers/tensors and heatmaps.
  - **`[2] Weight Surgery` (Streaming 30B+ Checkpoint Weight Surgery, O(1) RAM):** Point `source_path` to a local HuggingFace `.safetensors` directory, pick surgery mode (`orthogonalize`, `bias_shift`, or `layer_scale`), optional steering vector + `alpha` + layer indices / target submodules (`o_proj`, `down_proj`), set `output_name`, and click **`Run Streaming Surgery`**. Edits sharded checkpoints shard-by-shard without loading the full model into RAM.
  - **`[3] Steering A/B`:** Embeds **`VectorInspectorSection`** (inspect/scale/clamp/prune/rename steering vector neurons), slider `alpha` + `bake_mode` (`none` | `orthogonalize` | `bias_shift`), and runs Base vs Steered comparison.
  - **`[4] Export` (Standalone Local Model Export):** Choose an adapter run and/or steering vector, pick `export_format` (`gguf_q4_k_m`, `gguf_q8_0`, `gguf_f16`, or `hf_merged`; note Seq2Seq models like NLLB force `hf_merged` since GGUF & steering bake are CausalLM-only), set `output_name` slug, and click **`Export Standalone Model`**. DataForge prints exact `Modelfile` / `ollama create` or `mlx_lm` run commands for the generated export.

### 10. `Diagnostics` / `Chẩn đoán` (`SYSTEM`)
- **Purpose:** Verify desktop sidecar health, optional runtimes (`docling`, `unstructured`, `asr`, `nllb`), and inspect saved run/artifact/dataset diagnostics or perform safe stale-cache cleanup.
- **What to do:** Open whenever any step fails (`DF***` error code) before retrying.

### 11. `Settings` / `Cài đặt` (`SYSTEM`)
- **Purpose:** Configure UI appearance (`System`, `Light`, `Dark`), interface language (`English`, `Tiếng Việt`), and inspect registered plugin capabilities.
- **What to do:** Changes apply immediately and persist locally across restarts (`~/Library/Application Support/com.dataforge.desktop/desktop-preferences.json`).

---

## 6. Pure-CLI Agent v2 (`dforge` · `dataforge.live.v1`)

`dforge` (`dataforge-desktop` invoked via `~/.local/bin/dforge` or `~/.local/bin/dataforge`, plus the Desktop app's embedded CLI terminal) implements **Pure-CLI Agent v2** over `dataforge.live.v1` with advertised capabilities:
`schema.v2`, `errors.v2`, `batch.refs.v2`, `guardrails.v2`, `output.filter.v2`.

> **Design Note:** Pure-CLI Agent v2 focuses exclusively on low-token structured CLI/RPC control, schema lookup, guardrails, batch chaining, and non-blocking async waits (keeping only v1 one-way UI route Auto-Follow unless `--no-follow` is passed).

### 6.1 Zero-Guess Discovery
- `dforge -c agent-brief` — Compact (~350 tokens) quick-reference for AI agents.
- `dforge -c schema` — Compact index of all **77 RPC methods**, routes, and shortcut availability (does **not** dump parameter lists).
- `dforge -c schema <namespace>` — Detailed specs for one namespace (e.g., `dforge -c schema review`).
- `dforge -c schema <method>` — Single-method contract (`params`, `mutates`, `destructive`, `example`, e.g., `dforge -c schema studio.finetune.launch`).
- Pass `--full` only when the full 77-method parameter catalog is strictly needed.

### 6.2 Global Flags (Output Compression, Routing, Safety, Async Wait)
- **Output:** `-j`/`--json`, `-c`/`--compact` (single-line compact JSON), `--fields <a,b.c>` (dot-path projection), `--limit <N>` (`N >= 1`), `--max-bytes <N>` (`N >= 64`), `--summary` (collapse arrays to counts + 3-item previews).
- **Routing:** `-w <DIR>`/`--ws <DIR>` (workspace override), `--no-follow` (keep Desktop route unchanged), `--actor <NAME>`, `--launch` (start `DataForge.app` if offline), `--headless` (run bundled `dataforge-sidecar` directly without Desktop Live IPC).
- **Guardrails:** `--dry-run` (validate params & return normalized preview without mutating state), `-y`/`--yes` (required confirmation for the destructive / owner-confirmed RPCs: `plugin.remove`, `plugin.developer_mode.set`, `plugin.repository.install`, `plugin.capability.install`, `plugin.trust_revision`, `studio.weights.stream_bake`, `studio.colab.disconnect`, `studio.pairs.delete`, `diagnostics.fix_safe`).
- **Async Wait:** `--wait`, `--interval-ms <N>` (default `1500`, `>= 10`), `--timeout <S>` (`>= 1`; also sets `timeout_s` on `studio cell`). While polling, NDJSON events (`wait.started`, `wait.tick`) stream to `stderr` so `stdout` stays a single valid JSON object.

### 6.3 Complete 77/77 Shortcut Families
- **Live Sync & Shell:** `status|st`, `ws open|init|check` (`ws init --headless`), `go <ROUTE>`, `ui state|split|follow|toast`, `gpu on|off|toggle`, `watch|w`, `install-cli`, `completions <zsh|bash|fish>`
- **Data Pipeline:** `src ingest|url-inspect|url-ingest|profiles`, `job ls|submit|status|cancel|resume|retry|wait`, `ds ls|search|get|rename|page`, `rev ls|get|accept|reject|edit`, `find`, `exp prepare|run`
- **Model Studio & Eval Lab:** `studio|s overview|local|colab|colab-config|colab-login|specs|cell|disconnect|nb|pairs|pairs-add|pairs-del|pairs-from-ds|pairs-import|ft|extract|steer|compare-adapter|export|weights|weights-edit|bake|vector|vector-edit|runs|wait|cancel` and `eval runs|wait|steer|adapter|export|weights|vector`
- **Diagnostics & Plugins:** `diag status|doctor|verify|fix`, `plugin ls|dev|invoke|repo-inspect|repo-install|cap-install|install-status|install-wait|cap-path|trust|enable|disable|rm`
- **Direct RPC & Batch Chaining:** `rpc <METHOD> [JSON|-]`, `batch|b [--stop-on-error] [--file F]` supporting `$steps[i].result.<path>` (or `$steps[i].<field>`) across steps in 1 IPC round-trip.
- **Embedded Terminal Parity:** DataForge Desktop's in-app CLI supports `agent-brief`, `schema [filter] [--full]`, `--fields`/`--limit`/`--max-bytes`/`--summary`, `--dry-run`/`--yes`, `--wait`, inline `batch`, and semantic exit codes.

### 6.4 Pure-CLI v2 Agent Playbooks
```bash
# 1. Inspect one RPC contract -> dry-run preview -> explicit destructive confirm
dforge -c schema plugin.remove
dforge -c --dry-run plugin rm my-plugin
dforge -c --yes plugin rm my-plugin

# 2. Filtered queries + non-blocking async wait (stdout=final JSON, stderr=NDJSON ticks)
dforge -c studio ft --model Qwen/Qwen2.5-0.5B-Instruct --manifest MANIFEST_ID --mode local --wait --timeout 1800
dforge -c eval runs --fields runs --limit 5
dforge -c job wait JOB_ID --interval-ms 1000 --timeout 600
dforge -c plugin install-wait INSTALL_ID

# 3. Multi-step single round-trip pipeline with $steps[i] chaining
dforge -c batch --stop-on-error <<'JSON'
[
  {"method":"source.ingest_file","payload":{"source":"/abs/path/to/notes.txt"}},
  {"method":"job.submit","payload":{"materialization_id":"$steps[0].result.materialization_id","profile":"text"}}
]
JSON
```

### 6.5 Python `LiveClient` & `dataforge live` Sync
- `dataforge_workbench.cli.live_client.LiveClient` exposes:
  - `schema(filter=..., include_params=...)`
  - `rpc(..., dry_run=..., confirm=..., enforce_confirm=...)` and `batch(..., dry_run=..., confirm=..., enforce_confirm=...)`
  - `wait_job(...)`, `wait_run(...)`, `wait_plugin_install(...)` (matching terminal statuses + `DF_NOT_FOUND` exit `3` / `DF_WAIT_TIMEOUT` exit `5`)
  - Structured `LiveSyncError` (`code`, `category`, `hint`, `retryable`, `exit_code`, `.to_detail()`).
- CLI parity flags on `dataforge live`: `dataforge live schema [filter] [--full] [--compact]`, `dataforge live rpc ... [--dry-run] [-y/--yes] [--compact]`, `dataforge live batch ... [--dry-run] [-y/--yes] [--compact]`.

### 6.6 Semantic Exit Codes (`errors.v2`)
On errors, Pure-CLI v2 emits `{ "ok": false, "error": "...", "errorDetail": { code, category, message, hint, retryable, exitCode } }`:

| Exit Code | Category / Meaning | Typical Error Codes / Terminal States |
| :---: | :--- | :--- |
| `0` | Success or `--dry-run` preview | `COMPLETE` / `PARTIAL` / `completed` / `READY` / `ready_for_colab_notebook` / `pending_colab_execution` |
| `1` | Backend / execution / runtime error | `FAILED`, `ERROR`, unhandled RPC exception |
| `2` | Validation, usage, missing param, schema or batch ref error | `DF_MISSING_PARAM`, `DF_SCHEMA_NOT_FOUND`, `DF_BATCH_REF`, `DF619` |
| `3` | Missing/invalid workspace or resource not found | `DF002`, `DF003`, `DF_NOT_FOUND` |
| `4` | Auth failure or Desktop Live IPC unreachable | `DF_IPC_OFFLINE`, Google OAuth auth error |
| `5` | Wait timeout or cancelled operation | `DF_WAIT_TIMEOUT`, `CANCELLED` / `cancelled` |
| `10` | Explicit confirmation required for destructive RPC | `DF_CONFIRM_REQUIRED` (re-run with `-y` / `--yes`) |

---

## 7. End-to-End Agent Playbooks (CLI & Python)

Always initialize a dedicated workspace first and add `--json` to every CLI call.

### Workflow A: Raw Text / Subtitles → Verified Training Dataset
```bash
# 1. Initialize workspace
dataforge init --workspace ./ws --json

# 2. Check optional runtime availability if parsing PDF/DOCX/Audio
dataforge doctor --workspace ./ws --documents --json

# 3. Run single-file pipeline (--profile: text | subtitle | document | media)
dataforge run --workspace ./ws --source ./notes.txt --profile text --json

# 4. Poll status & inspect artifacts to obtain RUN_ID and manifest_artifact_id
dataforge status --workspace ./ws --json
dataforge artifacts --workspace ./ws --run RUN_ID --json

# 5. Verify dataset manifest integrity & export clean dataset directory
dataforge dataset verify MANIFEST_ARTIFACT_ID --workspace ./ws --json
dataforge export --workspace ./ws --run RUN_ID --output ./verified-dataset --json
```

### Workflow B: Fine-Tune a Model & Export to GGUF (via `StudioService`)
Use CLI for Colab OAuth / Notebook runs, or `StudioService` when running locally (`execution_mode="local"`) or importing SFT files directly and exporting GGUF:
```python
from dataforge_workbench.studio.service import StudioService

svc = StudioService("./ws")

# 1. Verify external local ML venv (or configure Colab OAuth first)
probe = svc.local_probe(python_executable="/path/to/ml-venv/bin/python")
print("Accelerator:", probe["accelerator"])

svc.colab_configure(
    client_id="",
    default_spec="gpu_t4",
    execution_mode="local",
    local_python="/path/to/ml-venv/bin/python",
    local_device="auto",
)

# 2. Import an SFT file (.jsonl/.csv/.tsv) OR use a MANIFEST_ARTIFACT_ID from Workflow A
sft = svc.import_sft_file(source_path="./train.jsonl", display_name="vi-concise")

# 3. Launch fine-tune (uses manifest_artifact_id or records/imported manifest)
run = svc.finetune_launch(
    base_model="Qwen/Qwen2.5-0.5B-Instruct",
    manifest_artifact_id=sft["manifest_artifact_id"],
    epochs=1,
    lora_r=16,
    learning_rate=2e-4,
    execution_mode="local",
)

# 4. Export standalone GGUF Q4_K_M + Modelfile
exported = svc.model_export(
    run_id=run["run"]["run_id"],
    export_format="gguf_q4_k_m",
    output_name="my-qwen-q4",
    execution_mode="local",
)
print("Export path & Ollama hint:", exported)
```
Then run locally with Ollama:
```bash
ollama create my-model -f ./ws/studio/exports/my-qwen-q4.Modelfile
ollama run my-model
```

### Workflow C: Contrastive Steering Extraction & O(1)-RAM Streaming Weight Surgery
```bash
# 1. Add contrastive behavior pairs (repeat for 5+ diverse prompts)
dataforge studio pairs-add \
  --workspace ./ws \
  --trait concise \
  --prompt "Explain KV cache." \
  --positive "KV cache stores past key/value projections to avoid recomputing attention." \
  --negative "Before explaining KV cache, let us trace the complete history of computing..." \
  --json

# 2. Extract steering vector (notebook_fallback or colab_api; use StudioService for local)
dataforge studio steer-extract \
  --workspace ./ws \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --trait concise \
  --layer-fraction 0.6 \
  --execution-mode notebook_fallback \
  --json

# 3. A/B compare Base vs Steered prompt response
dataforge studio steer-compare \
  --workspace ./ws \
  --vector-id VECTOR_ID \
  --prompt "Summarize HTTP/3 in two sentences." \
  --alpha 1.2 \
  --bake-mode none \
  --execution-mode notebook_fallback \
  --json
```
To permanently bake a vector shard-by-shard into a multi-shard `.safetensors` model directory with O(1) RAM:
```python
from dataforge_workbench.studio.service import StudioService

svc = StudioService("./ws")
info = svc.weights_inspect(artifact_path="/path/to/hf-checkpoint")
result = svc.weights_stream_bake(
    source_path="/path/to/hf-checkpoint",
    mode="orthogonalize",          # or "bias_shift" | "layer_scale"
    vector_id="VECTOR_ID",
    alpha=1.0,
    output_name="hf-checkpoint-steered",
)
```

---

## 8. Complete CLI & Bounded Tool Reference (Standalone Python CLI)

All commands accept `--state-db <path>` and `--artifact-root <path>` overrides cleanly, and `--json` for structured machine parsing.

- **Core Dataset Pipeline:**
  - `dataforge init --workspace <dir> [--json]`
  - `dataforge run --workspace <dir> --source <file> --profile {text,subtitle,document,media} [--teacher {none,nllb}] [--json]`
  - `dataforge resume --workspace <dir> --run <run_id> [--json]`
  - `dataforge retry --workspace <dir> --run <run_id> [--json]`
  - `dataforge export --workspace <dir> --run <run_id> --output <dir> [--json]`
  - `dataforge dataset verify <manifest_artifact_id> --workspace <dir> [--json]`
  - `dataforge dataset run --workspace <dir> --profile {monolingual_cleanup,instruction_dataset,parallel_book_dataset} [--record-artifact <id>] [--pair-manifest <id>] [--json]`
  - `dataforge dataset {resume,retry} --workspace <dir> --run <run_id> [--json]`
- **Inspection & Diagnostics:**
  - `dataforge status --workspace <dir> [--run <run_id>] [--json]`
  - `dataforge doctor --workspace <dir> [--fix] [--documents] [--media] [--teachers] [--json]`
  - `dataforge inspect {run,stage,artifact} <identifier> --workspace <dir> [--json]`
  - `dataforge verify (--all | --run <run_id> | --artifact <artifact_id>) --workspace <dir> [--json]`
  - `dataforge diagnose --workspace <dir> [--run <run_id>] [--json]`
  - `dataforge artifacts --workspace <dir> [--run <run_id>] [--json]`
  - `dataforge qa inspect <artifact_id> --workspace <dir> [--json]`
  - `dataforge state explain <run_id> --workspace <dir> [--stage-index <n>] [--json]`
- **Bounded JSON Tool Dispatcher (`tool`):**
  - `dataforge tool <name> --workspace <dir> --request-json '<json>'`
  - Supported `<name>` values: `search_corpus`, `ingest_source`, `start_job`, `status`, `diagnose`, `list_review_items`, `export_dataset`
- **Model Studio & Steering (`studio`):**
  - `dataforge studio overview --workspace <dir> [--json]`
  - `dataforge studio colab-status --workspace <dir> [--json]`
  - `dataforge studio colab-login --workspace <dir> [--client-id-file <json> | --client-id <id>] [--client-secret <sec>] [--no-browser] [--timeout 180] [--json]`
  - `dataforge studio pairs-list --workspace <dir> [--trait <name>] [--json]`
  - `dataforge studio pairs-add --workspace <dir> --trait <name> --prompt <text> --positive <text> --negative <text> [--json]`
  - `dataforge studio finetune --workspace <dir> --base-model <id> --manifest <artifact_id> [--epochs 1] [--lora-r 16] [--learning-rate 2e-4] [--runtime-spec <spec>] [--execution-mode {colab_api,notebook_fallback}] [--vaccine-vector-id <id>] [--json]`
  - `dataforge studio steer-extract --workspace <dir> --base-model <id> --trait <name> [--layer-fraction 0.6] [--runtime-spec <spec>] [--execution-mode {colab_api,notebook_fallback}] [--json]`
  - `dataforge studio steer-compare --workspace <dir> --vector-id <id> --prompt <text> [--alpha 1.0] [--bake-mode {none,orthogonalize,bias_shift}] [--execution-mode {colab_api,notebook_fallback}] [--json]`

---

## 9. Workspace Layout & Error Code Recovery

### Workspace Directory Layout
```text
<workspace>/
├── state/dataforge.sqlite   # Authoritative SQLite state & run history
├── artifacts/objects/       # Immutable content-addressed artifacts & dataset manifests
├── studio/
│   ├── config.json          # Execution mode, default GPU spec, local_python, local_device
│   ├── runs/                # Fine-tune & steering execution metadata/logs
│   ├── vectors/             # Extracted steering vectors
│   ├── notebooks/           # Generated .ipynb Colab notebooks
│   ├── scripts/             # Generated standalone Python scripts
│   └── exports/             # Exported GGUF / Modelfile / HF Merged bundles
└── .secrets/                # 0600 OAuth credentials & tokens (NEVER read/log/commit)
```

### Common Error Codes & Exact Agent Fixes

Under Pure-CLI Agent v2 (`dforge`), errors return structured `errorDetail` JSON and semantic exit codes (`0/1/2/3/4/5/10`); see **Section 6.6** for code mapping.

| Code / Error | Meaning | Agent Action |
| :--- | :--- | :--- |
| `DF002` / `STATE_DB_OPEN_FAILED` | Workspace SQLite DB missing or uninitialized | Run `dataforge init --workspace <dir>` or choose/create workspace in Desktop `Overview` |
| `DF102` / `LOCAL_SOURCE_NOT_FOUND` | Source path does not exist or is unreadable | Verify exact path before calling `run` |
| `DF103` / `LOCAL_SOURCE_UNSUPPORTED` | File extension / profile mismatch | Check `.txt/.md`→`text`, `.srt/.vtt/.ass/.ssa`→`subtitle`, `.pdf/.docx/.pptx`→`document`, audio/video→`media` |
| `DF108` / `SOURCE_LOCK_BUSY` | Concurrent run holds the run/source lock | Wait for the active job to finish instead of launching duplicate runs |
| `unsupported-lock-backend` | Python host lacks both POSIX `fcntl` and Windows `msvcrt` | Run on standard **macOS**, **Linux**, or **Windows** Python (`CPython 3.11+`) |
| `DF434`–`DF436` | Review item missing, invalid state transition, or stale version | Re-fetch current review items before deciding |
| `DF475`–`DF481` | Dataset manifest invalid, hash/count mismatch, or leakage | Re-run `dataforge dataset verify <manifest_id>` and inspect `Diagnostics` before exporting |
| `DF600`–`DF609` | Invalid tool JSON/cursor/index or unsupported search/job request | Fix request JSON schema or verify dataset index exists |
| `DF620` / `DF621` / `DF624` | Desktop Python sidecar unavailable / failed / crashed | Open `Diagnostics` tab (do not overwrite workspace files; restart app or inspect stderr in `Diagnostics`) |
| `DF099` / Colab runtime failure | Colab runtime allocation or remote execution error | Switch to `notebook_fallback` or verified `local` Python runtime, or re-run `colab-login` |
