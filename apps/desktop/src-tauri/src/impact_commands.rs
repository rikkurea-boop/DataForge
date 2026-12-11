use super::{spawn_ipc, workspace_prefs, DesktopDiagnostic, WorkspacePreference};
use serde_json::Value;
use std::env;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::State;

const MAX_STDOUT: usize = 1_048_576;
const MAX_ARGUMENT_BYTES: usize = 4096;
const RUNTIME_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "WINDIR",
    "APPDATA",
    "LOCALAPPDATA",
    "TMPDIR",
    "TEMP",
    "TMP",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "DATAFORGE_SECRET_BACKEND",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
];

pub(super) fn validate_cli_value(value: &str) -> Result<(), DesktopDiagnostic> {
    if value.trim().is_empty()
        || value.len() > MAX_ARGUMENT_BYTES
        || value.starts_with('-')
        || value.contains(['\0', '\r', '\n'])
    {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    Ok(())
}

fn impact_args<const N: usize, const M: usize>(
    subcommand: &str,
    workspace: &Path,
    positional: [String; N],
    options: [(&str, Option<String>); M],
    switches: &[(&str, Option<bool>)],
) -> Result<Vec<String>, DesktopDiagnostic> {
    if !matches!(
        subcommand,
        "list" | "import" | "xray" | "eval-ingest" | "compare" | "gate" | "report" | "sweep"
    ) {
        return Err(DesktopDiagnostic::new("DF619"));
    }
    workbench_cli_args(
        "impact", subcommand, workspace, positional, options, switches,
    )
}

pub(super) fn workbench_cli_args<const N: usize, const M: usize>(
    command: &str,
    subcommand: &str,
    workspace: &Path,
    positional: [String; N],
    options: [(&str, Option<String>); M],
    switches: &[(&str, Option<bool>)],
) -> Result<Vec<String>, DesktopDiagnostic> {
    let workspace = workspace
        .to_str()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    validate_cli_value(workspace)?;
    let mut args = vec![command.into(), subcommand.into()];
    for value in positional {
        validate_cli_value(&value)?;
        args.push(value);
    }
    args.extend(["--workspace".into(), workspace.into(), "--json".into()]);
    for (flag, value) in options {
        if let Some(value) = value {
            validate_cli_value(&value)?;
            args.extend([flag.into(), value]);
        }
    }
    for &(flag, enabled) in switches {
        if enabled == Some(true) {
            args.push(flag.into());
        }
    }
    Ok(args)
}

fn workbench_cli_runner(sidecar_exe: Option<&Path>) -> Result<Command, DesktopDiagnostic> {
    #[cfg(test)]
    if let Some(binary) = env::var_os("DATAFORGE_IMPACT_BIN") {
        return Ok(runner_command(Path::new(&binary)));
    }

    if cfg!(debug_assertions) {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let python = repo.join(if cfg!(windows) {
            ".venv/Scripts/python.exe"
        } else {
            ".venv/bin/python"
        });
        if python.is_file() {
            let mut command = python_runner(&python);
            command.env("PYTHONPATH", repo.join("src"));
            return Ok(command);
        }
    }

    if let Some(sidecar) = sidecar_exe.filter(|path| path.is_file()) {
        return Ok(sidecar_cli_runner(sidecar));
    }

    let current = env::current_exe().ok();
    let path = env::var_os("PATH").unwrap_or_default();
    let path_dirs: Vec<_> = env::split_paths(&path)
        .filter(|directory| directory.is_absolute())
        .collect();
    let dforge = if cfg!(windows) {
        "dforge.exe"
    } else {
        "dforge"
    };
    for directory in current
        .as_deref()
        .and_then(Path::parent)
        .into_iter()
        .chain(path_dirs.iter().map(PathBuf::as_path))
    {
        let candidate = directory.join(dforge);
        // The Desktop CLI symlink resolves to the GUI binary, which lacks the standalone Python CLI commands.
        if candidate.canonicalize().is_ok_and(|resolved| {
            resolved.is_file()
                && resolved.file_stem().and_then(|name| name.to_str()) != Some("dataforge-desktop")
                && Some(&resolved) != current.as_ref()
        }) {
            return Ok(runner_command(&candidate));
        }
    }

    let python_names = if cfg!(windows) {
        ["python3.exe", "python.exe"]
    } else {
        ["python3", "python"]
    };
    for name in python_names {
        if let Some(python) = path_dirs
            .iter()
            .map(|dir| dir.join(name))
            .find(|path| path.is_file())
        {
            return Ok(python_runner(&python));
        }
    }
    Err(DesktopDiagnostic::new("DF620"))
}

fn runner_command(path: &Path) -> Command {
    let mut command = Command::new(path);
    command.env_clear();
    command
}

fn sidecar_cli_runner(sidecar: &Path) -> Command {
    let mut command = runner_command(sidecar);
    command.arg("--cli");
    command
}

fn python_runner(path: &Path) -> Command {
    let mut command = runner_command(path);
    command.args(["-P", "-m", "dataforge_workbench.cli"]);
    command
}

pub(super) fn read_bounded_stdout(stdout: impl Read) -> Result<Vec<u8>, DesktopDiagnostic> {
    let mut bytes = Vec::new();
    stdout
        .take((MAX_STDOUT + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| DesktopDiagnostic::new("DF627"))?;
    if bytes.len() > MAX_STDOUT {
        return Err(DesktopDiagnostic::new("DF627"));
    }
    Ok(bytes)
}

fn parse_output(
    subcommand: &str,
    exit_code: Option<i32>,
    stdout: &[u8],
) -> Result<Value, DesktopDiagnostic> {
    if exit_code != Some(0) && !(subcommand == "gate" && matches!(exit_code, Some(1 | 2))) {
        return Err(DesktopDiagnostic::new("DF624"));
    }
    serde_json::from_slice(stdout).map_err(|_| DesktopDiagnostic::new("DF627"))
}

pub(super) fn run_workbench_cli(
    args: Vec<String>,
    sidecar_exe: Option<&Path>,
) -> Result<Value, DesktopDiagnostic> {
    let output_mode = if args.starts_with(&["impact".into(), "gate".into()]) {
        "gate"
    } else {
        ""
    };
    let mut command = workbench_cli_runner(sidecar_exe)?;
    command
        .args(args)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    for key in RUNTIME_ENV {
        if let Some(value) = env::var_os(key) {
            command.env(key, value);
        }
    }
    let mut child = command
        .spawn()
        .map_err(|_| DesktopDiagnostic::new("DF621"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| DesktopDiagnostic::new("DF627"))
        .and_then(read_bounded_stdout);
    if stdout.is_err() {
        let _ = child.kill();
    }
    let status = child.wait();
    let stdout = stdout?;
    let status = status.map_err(|_| DesktopDiagnostic::new("DF624"))?;
    parse_output(output_mode, status.code(), &stdout)
}

async fn impact_request<const N: usize, const M: usize>(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    subcommand: &'static str,
    positional: [String; N],
    options: [(&'static str, Option<String>); M],
    switches: &[(&'static str, Option<bool>)],
) -> Result<Value, DesktopDiagnostic> {
    let switches = switches.to_vec();
    workbench_cli_request(app, preferences, move |workspace| {
        impact_args(subcommand, workspace, positional, options, &switches)
    })
    .await
}

pub(super) async fn workbench_cli_request(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    build_args: impl FnOnce(&Path) -> Result<Vec<String>, DesktopDiagnostic> + Send + 'static,
) -> Result<Value, DesktopDiagnostic> {
    let snapshot = preferences
        .inner()
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .clone();
    let sidecar_exe = super::resource_sidecar_path(&app).ok();
    spawn_ipc(move || {
        let workspace = workspace_prefs::workspace_identity(&snapshot)?.path;
        run_workbench_cli(build_args(&workspace)?, sidecar_exe.as_deref())
    })
    .await
}

#[tauri::command]
pub(super) async fn impact_list_artifacts(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(app, preferences, "list", [], [], &[]).await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn impact_import_artifact(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    path: String,
    kind: Option<String>,
    family: Option<String>,
    trainer: Option<String>,
    base_id: Option<String>,
    strict_pin: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(
        app,
        preferences,
        "import",
        [path],
        [
            ("--kind", kind),
            ("--family", family),
            ("--trainer", trainer),
            ("--base-id", base_id),
        ],
        &[("--strict-pin", strict_pin)],
    )
    .await
}

#[tauri::command]
pub(super) async fn impact_xray(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    target: String,
    baseline: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(
        app,
        preferences,
        "xray",
        [target],
        [("--baseline", baseline)],
        &[],
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn impact_ingest_eval(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    artifact_id: String,
    report_path: String,
    platform: Option<String>,
    split: Option<String>,
    metric: Option<String>,
    threshold: Option<f64>,
    train_digests: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(
        app,
        preferences,
        "eval-ingest",
        [artifact_id, report_path],
        [
            ("--platform", platform),
            ("--split", split),
            ("--metric", metric),
            ("--threshold", threshold.map(|value| value.to_string())),
            ("--train-digests", train_digests),
        ],
        &[],
    )
    .await
}

#[tauri::command]
pub(super) async fn impact_compare(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    baseline_eval_id: String,
    candidate_eval_id: String,
    release_artifact_id: Option<String>,
    min_samples: Option<u64>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(
        app,
        preferences,
        "compare",
        [baseline_eval_id, candidate_eval_id],
        [
            ("--release-artifact-id", release_artifact_id),
            ("--min-samples", min_samples.map(|value| value.to_string())),
        ],
        &[],
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn impact_gate(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    comparison_id: String,
    release_artifact_id: Option<String>,
    max_regression_rate: Option<f64>,
    max_pass_to_fail: Option<u64>,
    min_pass_rate: Option<f64>,
    min_samples: Option<u64>,
    allow_contamination_unknown: Option<bool>,
    allow_report_only: Option<bool>,
    xray_baseline: Option<String>,
    xray_candidate: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(
        app,
        preferences,
        "gate",
        [comparison_id],
        [
            ("--release-artifact-id", release_artifact_id),
            (
                "--max-regression-rate",
                max_regression_rate.map(|value| value.to_string()),
            ),
            (
                "--max-pass-to-fail",
                max_pass_to_fail.map(|value| value.to_string()),
            ),
            (
                "--min-pass-rate",
                min_pass_rate.map(|value| value.to_string()),
            ),
            ("--min-samples", min_samples.map(|value| value.to_string())),
            ("--xray-baseline", xray_baseline),
            ("--xray-candidate", xray_candidate),
        ],
        &[
            ("--allow-contamination-unknown", allow_contamination_unknown),
            ("--allow-report-only", allow_report_only),
        ],
    )
    .await
}

#[tauri::command]
pub(super) async fn impact_export_report(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    comparison_id: String,
    output_dir: Option<String>,
    stem: Option<String>,
    release_artifact_id: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(
        app,
        preferences,
        "report",
        [comparison_id],
        [
            ("--output-dir", output_dir),
            ("--stem", stem),
            ("--release-artifact-id", release_artifact_id),
        ],
        &[],
    )
    .await
}

#[tauri::command]
pub(super) async fn impact_lora_sweep(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    artifact_id: String,
    scales: String,
    disabled: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    impact_request(
        app,
        preferences,
        "sweep",
        [artifact_id],
        [("--scales", Some(scales))],
        &[("--disabled", disabled)],
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bundled_sidecar_runs_in_cli_mode() {
        let sidecar = Path::new("dataforge-sidecar");
        let command = sidecar_cli_runner(sidecar);

        assert_eq!(command.get_program(), sidecar.as_os_str());
        assert!(command.get_args().eq(["--cli"]));
    }

    #[test]
    fn only_impact_subcommands_are_allowed_and_use_workspace_json() {
        let workspace = env::temp_dir();
        for subcommand in [
            "list",
            "import",
            "xray",
            "eval-ingest",
            "compare",
            "gate",
            "report",
            "sweep",
        ] {
            let args = impact_args(subcommand, &workspace, [], [], &[]).unwrap();
            assert_eq!(
                args,
                [
                    "impact",
                    subcommand,
                    "--workspace",
                    workspace.to_str().unwrap(),
                    "--json"
                ]
            );
        }
        for subcommand in ["plugin", "eval-run"] {
            assert_eq!(
                impact_args(subcommand, &workspace, [], [], &[])
                    .unwrap_err()
                    .code,
                "DF619"
            );
        }
    }

    #[test]
    fn rejects_unsafe_positional_and_option_values() {
        let workspace = env::temp_dir();
        let too_long = "a".repeat(MAX_ARGUMENT_BYTES + 1);
        for invalid in ["--json", "a\0b", "a\rb", "a\nb", "", &too_long] {
            assert_eq!(
                impact_args("xray", &workspace, [invalid.into()], [], &[])
                    .unwrap_err()
                    .code,
                "DF618"
            );
            assert_eq!(
                impact_args(
                    "xray",
                    &workspace,
                    ["candidate".into()],
                    [("--baseline", Some(invalid.into()))],
                    &[]
                )
                .unwrap_err()
                .code,
                "DF618"
            );
        }
        let args = impact_args("xray", &workspace, ["with spaces/model".into()], [], &[]).unwrap();
        assert_eq!(args[2], "with spaces/model");
    }

    #[test]
    fn gate_decodes_all_verdict_exit_codes() {
        for (code, verdict) in [(0, "PASS"), (1, "FAIL"), (2, "INCONCLUSIVE")] {
            let expected = json!({ "verdict": verdict, "exit_code": code });
            assert_eq!(
                parse_output("gate", Some(code), &serde_json::to_vec(&expected).unwrap()).unwrap(),
                expected
            );
        }
        assert_eq!(
            parse_output("gate", Some(2), b"bad JSON").unwrap_err().code,
            "DF627"
        );
        assert_eq!(
            parse_output("gate", Some(3), b"{}").unwrap_err().code,
            "DF624"
        );
    }

    #[test]
    fn rejects_nonzero_exits_for_other_subcommands() {
        assert_eq!(parse_output("xray", Some(0), b"{}").unwrap(), json!({}));
        for code in [Some(1), Some(2), None] {
            assert_eq!(parse_output("xray", code, b"{}").unwrap_err().code, "DF624");
        }
    }

    #[test]
    fn stdout_limit_allows_one_mib_and_rejects_more() {
        let bytes = vec![b' '; MAX_STDOUT + 1];
        assert_eq!(
            read_bounded_stdout(&bytes[..MAX_STDOUT]).unwrap().len(),
            MAX_STDOUT
        );
        assert_eq!(
            read_bounded_stdout(bytes.as_slice()).unwrap_err().code,
            "DF627"
        );
    }
}
