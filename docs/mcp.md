# DataForge MCP Server (`--cli mcp` / `dforge mcp`)

DataForge ships a zero-dependency, pure-Rust Model Context Protocol (MCP) server built directly into the **DataForge Desktop binary** (`dataforge-desktop`) over `stdio` (JSON-RPC 2.0, newline-delimited JSON).

> **Important: Python CLI vs. Desktop Rust binary**
>
> Both the PyPI package (`dataforge-workbench`) and the Desktop app launcher install commands named `dataforge` and `dforge`, but only the **Desktop Rust binary** includes `mcp` and `studio pairs-import`.

| Installation | Includes `mcp`? | How to invoke MCP config generation |
| :--- | :---: | :--- |
| **Python package only** (`pip install dataforge-workbench` — installs `dataforge`, `dforge`, `dataforge-workbench`) | **No** | Not available. Running `dforge mcp` exits with `invalid choice: 'mcp'`. Install DataForge Desktop to use MCP. (PyPI wheels contain only pure-Python modules, SQL migrations, and built-in plugin TOMLs — no Rust binary and no `examples/`.) |
| **Desktop app only** (`DataForge.app` / Windows installer / Linux `.deb` or `.AppImage`) | **Yes** | Run the Desktop executable with `--cli mcp --print-config codex` (or the Desktop-installed `dforge` / `dataforge` symlink / `.cmd` wrapper). |
| **Both installed together** | **Depends on `PATH`** | If a Python `.venv` or pip scripts folder appears earlier on `PATH`, `dforge mcp` hits the Python CLI and fails. Check `which -a dforge` (macOS/Linux) or `where dforge` (Windows), or call the Desktop executable directly with `--cli mcp`. |

Direct Desktop executable examples (safe even when a Python `.venv` is active):

```bash
# macOS
"/Applications/DataForge.app/Contents/MacOS/dataforge-desktop" --cli mcp --print-config codex

# Windows PowerShell
& "C:\Program Files\DataForge\dataforge-desktop.exe" --cli mcp --print-config codex

# Linux (.deb install or extracted AppImage)
dataforge-desktop --cli mcp --print-config codex
```

## Quick Start

When `dforge` resolves to the Desktop launcher (not the Python package), print a ready-to-paste configuration snippet for your AI client (`claude`, `cursor`, `vscode`, `antigravity`, or `codex`):

```bash
dforge mcp --print-config claude
dforge mcp --print-config cursor
dforge mcp --print-config vscode
dforge mcp --print-config antigravity
dforge mcp --print-config codex
```

You can also pre-configure a default workspace or headless mode:

```bash
dforge mcp --workspace /abs/path/to/workspace --print-config claude
dforge mcp --headless --workspace /abs/path/to/workspace --print-config codex
```

Client configurations contain only the binary path and CLI flags — **no port or authentication token is stored in config files**.

## Connection Modes & Discovery

1. **Live Desktop Mode (Default):**
   When DataForge Desktop is open, `dforge mcp` discovers the running instance via `~/.dataforge/live.json` (protected by private directory/file ACL validation in `discovery.rs`) and routes RPCs over loopback `dataforge.live.v1` TCP with live UI timeline sync.
2. **Auto-Launch Mode (`--launch`):**
   If Desktop Live IPC is offline, `dforge mcp --launch` attempts to launch `DataForge.app` and wait briefly for Live IPC to come online before falling back.
3. **Headless Sidecar Mode (`--headless`):**
   Skips Desktop Live IPC and talks directly to the bundled `dataforge-sidecar` per request. Note that `dataforge_ui` and durable background job/install/fine-tune submissions require a running Desktop app and return `DF_IPC_OFFLINE` or `DF_HEADLESS_ASYNC_UNSUPPORTED` in `--headless` mode.

### CLI Options

| Flag | Description |
| :--- | :--- |
| `--profile <NAME>` | MCP tool profile: `default` (15 tools) or `paper2exec` (1 isolated tool, `dataforge_research`) |
| `--headless` | Force bundled sidecar execution (skip Live IPC) |
| `--launch` | Auto-launch DataForge Desktop when Live IPC is offline |
| `-w, --workspace <DIR>` | Default workspace directory path for the session |
| `--actor <NAME>` | Actor tag for Live IPC events (default: `$DATAFORGE_ACTOR` or `mcp`) |
| `--no-follow` | Keep Desktop UI on current route during RPC calls |
| `--max-bytes <N>` | Max serialized bytes per tool response (default `32768`, range `4096..262144`) |
| `--timeout <SECS>` | Override RPC / wait timeout in seconds |
| `--print-config [CLIENT]` | Print client config (`claude`, `cursor`, `vscode`, `antigravity`, `codex`) |

## MCP Profiles

`dforge mcp` exposes two isolated profiles via `--profile`:

- **`default` (15 tools, `contracts/mcp/tools.json`):** General DataForge operations over the 96 public Live IPC RPCs (`97` `dataforge.desktop.v1` protocol methods including internal sidecar-only `shutdown`).
- **`paper2exec` (1 tool, `apps/desktop/src-tauri/src/mcp_research.rs`):** Exposes only `dataforge_research` (`34` actions in `RESEARCH_ACTIONS`), isolated from the default 15-tool catalog. Invoke with `dforge mcp --profile paper2exec` (or `dataforge-desktop --cli mcp --profile paper2exec`).

Use the Paper2Exec project ID returned by `project_list`. Discover available fields before calling an operation. For example, call `dataforge_research` twice with these arguments, replacing `demo` with that ID.

```json
{"action":"research_tool","project_id":"demo","payload":{"operation":"catalog"}}
{"action":"research_tool","project_id":"demo","payload":{"operation":"paper-list","inputs":{}}}
```

Use `operations` for project actions and `models` for offline comparison of supplied metadata. Operations in `requires_review` are unavailable to MCP. Show the exact proposed inputs to the user in Paper2Exec → Advanced research tools, or have the user review them locally with `dataforge research-map research-review PROJECT --workspace PATH --json --payload JSON --confirm-review`. This flag records intent, not authentication. Never treat a proposed score as proof of a training improvement.

### Studio Fork via the Paper2Exec profile

Use the **workspace project ID** with `dataforge_research`. These actions do not use the research study ID.

- `fork_history` lists saved checkpoints and the current `fencing_token`.
- `fork_inspect` takes `payload.checkpoint_id`.
- `fork_branch` takes `payload.checkpoint_id`, `payload.new_branch_name`, and the integer `payload.fencing_token` from the last read. It creates a draft. Refresh on a stale revision.

Model promotion requires desktop confirmation. The local owner must already be running the evaluated baseline with HTTP and chat idle. A non-draft checkpoint must bind a complete GGUF artifact to a workspace HF snapshot. Its `eval_evidence_ref` needs the snapshot's `snapshot_id` and a `verification_scope` for `paired_eval` with baseline and candidate inputs, plus a single `paired_eval_report` reference to the exact live comparison JSON inside the workspace. The candidate file, comparison digest and scope are rechecked before publication. Keep enough memory available to start a second worker while preserving the baseline. A metric alone cannot authorize a swap.

## MCP Tools (15 Curated `snake_case` Tools)

Instead of exposing all 96 Live IPC RPCs (97 `dataforge.desktop.v1` protocol methods including `shutdown`) as separate tools, DataForge groups operations into 15 compact tools:

| Tool | Actions / Purpose |
| :--- | :--- |
| `dataforge_status` | Live IPC status (`live.status`) or headless `health.ping` + session info |
| `dataforge_workspace` | `check`, `init`, `open` |
| `dataforge_ui` | `state`, `navigate`, `gpu`, `toast`, `follow` (Desktop Live IPC only) |
| `dataforge_source` | `ingest_file`, `url_inspect`, `url_ingest`, `profiles` |
| `dataforge_job` | `submit`, `list`, `status`, `cancel`, `resume`, `retry`, `wait` |
| `dataforge_dataset` | `list`, `search_names`, `get`, `rename`, `page` |
| `dataforge_review` | `list`, `get`, `accept`, `reject`, `edit` |
| `dataforge_search` | Full-text `search.query` over a verified dataset |
| `dataforge_export` | `prepare`, `run` |
| `dataforge_diagnostics` | `status`, `doctor`, `verify`, `fix_safe` |
| `dataforge_studio` | `overview`, `local_probe`, `runs_list`, `runs_cancel`, `runs_wait`, `pairs_*` (incl. `pairs_export_preference`), `import_pairs`, `recipes_list`, `bundles_*`, `finetune_launch`, `vlm_finetune_launch`, `notebook_export`, `colab_*`, `ssh_*` |
| `dataforge_eval` | `eval_run_rubric`, `eval_results_list`, `eval_diff_runs`, `steering_extract`, `steering_compare`, `adapter_compare`, `model_export`, `weights_inspect`, `weights_edit`, `weights_stream_bake`, `vector_inspect`, `vector_edit` |
| `dataforge_hub` | `hf_status`, `hf_search`, `hf_pull`, `hf_push`, `plugin_list`, `plugin_enable`, `plugin_disable`, `plugin_install_status` |
| `dataforge_schema` | Query `dataforge.live.v1` RPC schema index or detailed parameter specs |
| `dataforge_rpc` | Escape hatch for all 96 canonical `dataforge.live.v1` RPCs (97 `dataforge.desktop.v1` methods including `shutdown`) (`method`, `payload` — including `studio.estimate_vram`, `studio.export_training_preset`, `studio.import_training_preset`, and `studio.whisper.finetune.launch` with duplicate-key `DF618` rejection) or `live.batch` (`steps` / `ops`) |

## MCP Resources

- `dataforge://status` (`application/json`) — Current Live IPC / headless status and active workspace.
- `dataforge://schema` (`application/json`) — Compact index of all `dataforge.live.v1` operations and RPC methods.
- `resources/templates/list` — Returns `{"resourceTemplates": []}`.

## Safety Model

- **Preview First (`dry_run: true`):** Validates parameters and returns normalized previews without mutating state; secret fields are redacted.
- **Explicit Confirmation (`confirm: true`):** Destructive RPCs (`diagnostics.fix_safe`, `studio.pairs.delete`, `studio.colab.disconnect`, `studio.weights.stream_bake`, `studio.hf.push`, `plugin.remove`, etc.) fail with `DF_CONFIRM_REQUIRED` unless `confirm: true` is passed.
- **ACL-Protected Discovery:** Live IPC credentials in `~/.dataforge/live.json` are never exposed in MCP config files and are opened with strict owner/permission/ACL checks.
- **Bounded Responses:** Oversized tool responses are wrapped in `{ "truncated": true, "maxBytes": ..., "totalBytes": ..., "preview": ... }` on valid UTF-8 boundaries.
