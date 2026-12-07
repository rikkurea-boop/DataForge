# Contributing to DataForge

Thank you for helping improve **DataForge**! Contributions of all kinds are welcome: bug reports (especially real-device testing on Windows & Linux desktop builds), documentation/translation improvements, example datasets, unit tests, and code pull requests.

Please note that this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you agree to uphold a welcoming and respectful community.

---

## Ways to Contribute

- **Pick up a starter task:** Browse open [`good first issue`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/rikkurea-boop/DataForge/issues?q=is%3Aopen+label%3A%22help+wanted%22) issues. Comment on an issue before starting so maintainers can assign it and help scope the change.
- **Report bugs or test installers:** Use the [Bug Report form](https://github.com/rikkurea-boop/DataForge/issues/new?template=bug_report.yml) and specify your OS, compute mode (`local_mlx`, `mps`, `cuda`, `cpu`, `ssh_remote`, or Colab), and DataForge version.
- **Share setups, questions & RFCs:** Open a thread in [GitHub Discussions](https://github.com/rikkurea-boop/DataForge/discussions) or submit a [Feature Request](https://github.com/rikkurea-boop/DataForge/issues/new?template=feature_request.yml).
- **Improve docs & examples:** Updates to [`README.md`](README.md), [`README.vi.md`](README.vi.md), [`AGENTS.md`](AGENTS.md), [`docs/ROADMAP.md`](docs/ROADMAP.md), and [`examples/`](examples/README.md) are always appreciated.

---

## Pick Your 5-Minute Dev Track

You do **not** need a GPU, Rust, or Python 3.12.14 for most contributions. Choose only the track you are working on:

### Track 1 — Python Core, Studio Logic & CLI *(Zero GPU, Zero Rust)*

Requires **Python 3.11+**:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --no-deps -e .
python -m pip install pytest
python -m pytest -q -m "not integration" tests/desktop tests/plugins tests/studio
```

### Track 2 — Desktop Frontend *(React 19, TypeScript & Vitest — Zero Rust)*

Requires **Node.js 22+**:

```bash
cd apps/desktop
npm ci
npm run check
npm test
npm run build
```

### Track 3 — Rust Tauri Shell & Full Native Desktop Bundle

Requires Rust (`stable`), Node.js `22+`, and (for full sidecar bundles) Python **3.12.14** (see [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md) for OS prerequisites):

```bash
# Run Rust unit tests only
cd apps/desktop/src-tauri
cargo test --lib -- --test-threads=1

# Or build a full native release installer on your target OS
cd apps/desktop
npm ci
python3 scripts/bootstrap_sidecar_build_env.py   # Windows: python scripts\bootstrap_sidecar_build_env.py
npm run build:release
```

---

## Best Extension Surfaces for First PRs

If you are new to the codebase, these modules are self-contained and easy to extend and test locally:

| Area | Where to Look | Local Verification Command |
| :--- | :--- | :--- |
| **Eval Lab Rubric Rules** | [`src/dataforge_workbench/studio/eval_lab.py`](src/dataforge_workbench/studio/eval_lab.py) · [`tests/studio/test_eval_lab.py`](tests/studio/test_eval_lab.py) | `python -m pytest -q tests/studio/test_eval_lab.py` |
| **Fine-Tune / Colab Templates** | [`src/dataforge_workbench/studio/finetune_templates.py`](src/dataforge_workbench/studio/finetune_templates.py) · [`tests/studio/test_finetune_runner.py`](tests/studio/test_finetune_runner.py) | `python -m pytest -q tests/studio/test_finetune_runner.py` |
| **Pairs, SFT/Preference QA & Ingest** | [`src/dataforge_workbench/studio/pairs.py`](src/dataforge_workbench/studio/pairs.py) · [`src/dataforge_workbench/subtitles/parser.py`](src/dataforge_workbench/subtitles/parser.py) · [`src/dataforge_workbench/documents/`](src/dataforge_workbench/documents/) | `python -m pytest -q tests/studio/test_preference_pairs.py tests/studio/test_pairs_and_pillars.py` |
| **Desktop Localization & UI Strings** | [`apps/desktop/src/i18n.tsx`](apps/desktop/src/i18n.tsx) · [`apps/desktop/src/evalV4Strings.ts`](apps/desktop/src/evalV4Strings.ts) · [`apps/desktop/src/i18n.test.ts`](apps/desktop/src/i18n.test.ts) | `cd apps/desktop && npm run check && npm test` |
| **Quick-Start Examples & Docs** | [`examples/README.md`](examples/README.md) · [`docs/ROADMAP.md`](docs/ROADMAP.md) · [`README.md`](README.md) | Run the CLI/UI walkthrough and note tested OS/version |

---

## First-Time PR Workflow

1. **Claim an issue (or open a short Discussion first for larger ideas):** Comment *"I'd like to work on this"* on the issue so efforts don't overlap.
2. **Fork & branch from `main`:** Create a focused branch such as `feat/eval-word-count-rule` or `docs/dpo-example`.
3. **Keep changes scoped & tested:** Follow the engineering guardrails below and run the relevant local checks for your track.
4. **Open a Pull Request:** Fill out [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) with the exact verification commands you ran.
5. **Fast feedback:** Maintainers aim to provide an initial response on new issues and first-time PRs within **24–48 hours**.

---

## Engineering & PR Guidelines

1. **Keep the core & sidecar zero-bloat:** Modules under `src/dataforge_workbench/` must remain pure Python standard library on the default path. Heavy ML/document libraries belong only behind optional extras in [`pyproject.toml`](pyproject.toml) or inside external user Python / Colab runtimes.
2. **Maintain cross-platform safety:** Use `pathlib.Path` rather than POSIX-only `/` prefix checks, keep POSIX/Windows locking compatible (`fcntl` / `msvcrt`), and avoid Unix-only assumptions in subprocess or pipe handling.
3. **Protect user privacy:** Never log credentials, OAuth tokens, or unredacted user paths inside bundled binaries (`build_release.py` checks for leaked host paths).
4. **Stay consistent with architecture docs:** Review [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before modifying state schema, JSON-RPC sidecar protocol, or artifact contracts.
5. **Keep PRs focused:** Use [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) and list exact verification commands you ran.
