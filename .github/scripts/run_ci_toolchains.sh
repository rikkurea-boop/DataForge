#!/usr/bin/env bash
set -euo pipefail

logs=$(mktemp -d "${RUNNER_TEMP:?}/toolchains.XXXXXXXX")
status=0

wheel_smoke() (
  tmp="$logs/wheel"
  uv build --wheel --out-dir "$tmp/dist"
  cd "$tmp"
  uv venv .venv
  uv pip install --python .venv dist/dataforge_workbench-*.whl
  bin=.venv/bin
  if [ -d .venv/Scripts ]; then bin=.venv/Scripts; fi
  "$bin/python" -I -c "import dataforge_workbench"
  "$bin/dforge" impact --help
  "$bin/dataforge" init --workspace smoke-workspace
)

python_tests() {
  wheel_smoke
  uv venv .venv
  uv pip install --python .venv --no-deps -e .
  if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
  else
    PY=".venv/Scripts/python.exe"
  fi
  "$PY" scripts/generate_contracts.py --check
  # Auto-collect all non-integration tests under tests/ (DF-097).
  # Never revert to a hardcoded file allowlist.
  #
  # Explicit exclusions (private-only legacy milestone directories, also
  # excluded from public releases by release hygiene):
  # - tests/m0..tests/m12_tools: legacy M0-M12 suites; m0/m1 carry stale
  #   pre-v1.0 assertions (sqlite3 isolation, zero-byte lock init), m4/m5
  #   require optional asr/docling/unstructured extras, and m3 uses unguarded
  #   symlinks on Windows.
  #
  # Hardware, network, external-service, and OS-specific separation:
  # - `-m "not integration"` deselects live ffmpeg/ffprobe and faster-whisper
  #   model-weight tests.
  # - `-rs` prints every skipped test reason so skips are never silent passes.
  # - `test_local_serving_v11_*.py` runs cross-platform unit tests here and
  #   guards Linux-only / loopback (`DATAFORGE_V11_LOOPBACK_TESTS=1`) /
  #   real-client (`DATAFORGE_V11_CLIENT_FIXTURES=1`) cases via skipUnless;
  #   private Linux CI runs the loopback subset below.
  # - OS-specific live sandbox/credential checks run in dedicated commands below.
  EXCLUDED_TEST_PATHS=(
    tests/m0
    tests/m1
    tests/m2
    tests/m3
    tests/m4
    tests/m5
    tests/m6
    tests/m7
    tests/m8
    tests/m11
    tests/m12_tools
  )
  SUITE_ARGS=(
    -rs
    -m "not integration"
    tests
  )
  for excluded in "${EXCLUDED_TEST_PATHS[@]}"; do
    SUITE_ARGS+=(--ignore="$excluded")
  done
  if [[ ${RUNNER_OS:-} == Windows ]]; then
    uv pip install --python .venv pytest pytest-xdist==3.8.0
    "$PY" -m pytest -q -n 4 --dist=loadfile "${SUITE_ARGS[@]}"
  else
    uv pip install --python .venv pytest
    "$PY" -m pytest -q "${SUITE_ARGS[@]}"
  fi
  if [ "$(uname -s)" = "Linux" ]; then
    "$PY" -m pytest -rs -v tests/studio/test_security_week1.py -k "test_live_linux_landlock_enforces_workspace_write_isolation"
  elif [ "$(uname -s)" = "Darwin" ]; then
    "$PY" -m pytest -rs -v tests/studio/test_security_week1.py -k "test_live_macos_seatbelt_enforces_workspace_write_secrets_and_network_isolation"
  else
    "$PY" -m pytest -rs -v tests/studio/test_security_week1.py -k "test_live_windows_credential_manager_roundtrip"
    "$PY" -m pytest -rs -v tests/test_v062_win_appcontainer.py -k "test_live_appcontainer"
  fi
}

# Wait for every started process, even if an earlier toolchain failed.
report() {
  local result=0
  wait "$1" || result=$?
  echo "::group::$2 (exit $result)"
  cat "$logs/$2.log"
  echo "::endgroup::"
  if (( result != 0 )); then
    echo "::error::$2 failed with exit code $result"
    status=1
  fi
}

python_tests >"$logs/python.log" 2>&1 &
python_pid=$!

# Tauri can embed ../dist at compile time. Finish writing it before Cargo
# starts, then overlap the remaining frontend checks with the Rust suite.
(
  cd apps/desktop
  npm ci
  npm run build
) >"$logs/build.log" 2>&1 &
report "$!" build
if (( status == 0 )); then
  (
    cd apps/desktop
    npm run check
    npm test
  ) >"$logs/frontend.log" 2>&1 &
  frontend_pid=$!
  (
    cd apps/desktop/src-tauri
    cargo test --lib -- --test-threads=1
  ) >"$logs/rust.log" 2>&1 &
  rust_pid=$!
  report "$frontend_pid" frontend
  report "$rust_pid" rust
fi
report "$python_pid" python
exit "$status"
