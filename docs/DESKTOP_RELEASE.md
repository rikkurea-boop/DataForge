# DataForge Desktop Release Notes

## Product & Support Scope

- **Application:** `DataForge` (`com.dataforge.desktop`)
- **Current version:** `1.4.1` (defined in `apps/desktop/src-tauri/tauri.conf.json`)
- **Published release installers (`.github/workflows/desktop-release.yml`):**
  - **macOS (`arm64`, minimum macOS `11.0`):** `.app` & `.dmg`
  - **Windows (`x64`):** NSIS `.exe` setup & `.msi` installer (WebView2 bootstrapper configured)
  - **Linux (`x64` / `amd64`):** `.deb` package & `.AppImage` bundle (requires WebKitGTK 4.1 on target distro)
- **Additional source-build targets:** Intel macOS (`x86_64`), Windows `arm64`, and Linux `arm64` can be compiled natively from source.
- **Cross-platform file locking:** `src/dataforge_workbench/state/locks.py` uses POSIX `fcntl.flock` on macOS/Linux and Windows `msvcrt.locking` on Windows while keeping SQLite state authoritative.
- **Local-first execution & compute isolation:** TXT, Markdown, and SRT/VTT/ASS subtitle curation, O(1)-RAM Streaming Weight Surgery (`studio.weights.stream_bake`), and checkpoint directory inspection run locally inside the chosen workspace. Optional Local GPU/MPS LoRA & steering runs (`execution_mode="local"`) execute in the user's configured external Python ML environment (`local_python`), keeping the packaged desktop sidecar pure Python stdlib. Google Colab GPU integration activates only when configured by the user with their own Google OAuth 2.0 credentials (or via exported `.ipynb` notebooks).
- **Windows isolation:** Community Python plugins and default local Studio workers require an OS filesystem/network sandbox backend. On hosts where Windows AppContainer profile creation succeeds, DataForge enforces AppContainer file and network isolation; on restricted or non-interactive sessions where AppContainer or DPAPI logon sessions are unavailable, sandboxed workers and Credential Manager roundtrips fail closed (use SSH/Colab remote compute or local dev override where appropriate).
- **Optional runtimes:** Missing optional dependencies (Docling, Unstructured, FFmpeg/FasterWhisper, local NLLB weights) are reported explicitly through diagnostics and never silently downloaded on startup.
- **Quality & verification labels:** Deterministic schema/QA checks (such as `SILVER`) confirm structural and validation rules on your dataset, not human translation accuracy or legal rights clearance.

---

## Reproducible Native Desktop Builds

Each desktop platform must be built natively on the target OS (or through GitHub Actions [`.github/workflows/desktop-release.yml`](../.github/workflows/desktop-release.yml)).

### Prerequisites (All Platforms)

- Rust & Cargo (matching `apps/desktop/src-tauri/Cargo.lock`)
- Node.js & npm (matching `apps/desktop/package-lock.json`)
- Python **3.12.14** for building the standalone PyInstaller sidecar (build-time only inside ignored `apps/desktop/.venv`, never required by end users)
- Platform toolchains:
  - **macOS:** Xcode Command Line Tools
  - **Windows:** Visual Studio Build Tools (MSVC) & WebView2
  - **Linux (Debian/Ubuntu):** `libwebkit2gtk-4.1-dev`, `build-essential`, `libssl-dev`, `libxdo-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev`, `patchelf`, `squashfs-tools`, `libfuse2`

### Build Commands

From `apps/desktop` on the target operating system:

```bash
npm ci
cargo fetch --locked --manifest-path src-tauri/Cargo.toml
python3 scripts/bootstrap_sidecar_build_env.py   # Windows: python scripts\bootstrap_sidecar_build_env.py
npm run build:release
```

What `npm run build:release` executes:
1. Validates Python `3.12.14` and the exact OS-pinned sidecar build dependencies (`sidecar-build-requirements.txt` on macOS, `.linux.txt` on Linux, `.windows.txt` on Windows).
2. Builds a clean PyInstaller stdlib sidecar (`dataforge-sidecar` / `dataforge-sidecar.exe`) and rejects accidental heavy ML/document dependencies (`torch`, `transformers`, `docling`, etc.) from the sidecar bundle.
3. Type-checks and builds the React/TypeScript UI (`tsc --noEmit && vite build`).
4. Compiles the Tauri v2 shell with source-path remapping (`HOME`, `CARGO_HOME`, `TMPDIR`, repo root) so local developer filesystem paths are not embedded in the release binaries.
5. Verifies signing/structure (`codesign --verify --deep --strict` + `.dmg` SHA-256 parity on macOS) and scans packaged binaries for leaked local build paths.

Generated outputs appear under `apps/desktop/src-tauri/target/release/bundle/`:
- **macOS:** `macos/DataForge.app` & `dmg/DataForge_1.4.1_aarch64.dmg`
- **Windows:** `nsis/*.exe` & `msi/*.msi`
- **Linux:** `deb/*.deb` & `appimage/*.AppImage`

---

## Automated 3-OS GitHub Actions Pipeline

[`.github/workflows/desktop-release.yml`](../.github/workflows/desktop-release.yml) builds natively on `macos-15`, `windows-latest`, and `ubuntu-22.04` and smoke-tests the frozen sidecar IPC (`hello`, `workspace.init`, `source.ingest_file`, `shutdown`). Publication requires the build, test, and security gates for the release commit. It verifies the installer artifact IDs and digests, signs `SHA256SUMS.txt` and `RELEASE.json` with the configured minisign keys, and generates SLSA build provenance. [`.github/workflows/security-audit.yml`](../.github/workflows/security-audit.yml) runs `cargo-deny`, `osv-scanner`, `gitleaks`, `zizmor`, and the Python and npm license gate.

---

## Signing, Removal & Data Separation

- `v1.0.0` Desktop releases verify integrity and publisher authenticity through **Minisign signatures (`SHA256SUMS.txt.minisig`, `RELEASE.json.minisig`) and SLSA build provenance**. macOS binaries default to ad-hoc signing (`signingIdentity: "-"`; right-click `DataForge.app` → **Open** if Gatekeeper prompts) and Windows installers are unsigned pending post-`1.0` commercial Developer ID and Authenticode certificates (choose **More info → Run anyway** if SmartScreen prompts).
- Uninstalling DataForge on macOS, Windows, or Linux never deletes or alters your selected workspace (`state/` SQLite database, `artifacts/`, `studio/`, exports, or `.secrets/`).
- App preferences (`desktop-preferences.json`, storing the active workspace path) live in each OS's Tauri `app_config_dir` under `com.dataforge.desktop`.
