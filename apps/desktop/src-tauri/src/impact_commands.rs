use super::{spawn_ipc, workspace_prefs, DesktopDiagnostic, WorkspacePreference};
use serde_json::Value;
use std::env;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::State;

const MAX_STDOUT: usize = 1_048_576;
const MAX_STDERR_BYTES: usize = 16_384;
const MAX_CLI_ERROR_BYTES: usize = 512;
const MAX_ARGUMENT_BYTES: usize = 4096;
const WORKBENCH_CLI_TIMEOUT: Duration = Duration::from_secs(120);
const RUNTIME_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "WINDIR",
    "APPDATA",
    "LOCALAPPDATA",
    "DATAFORGE_MODEL_STORE_DIR",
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

    #[cfg(debug_assertions)]
    {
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

    #[cfg(debug_assertions)]
    {
        let candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("sidecar")
            .join("dist")
            .join(super::SIDE_CAR_DIR)
            .join(super::SIDE_CAR_EXECUTABLE);
        if candidate.is_file() {
            return Ok(sidecar_cli_runner(&candidate));
        }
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
    command.args(["-m", "dataforge_workbench.cli"]);
    command.env("PYTHONSAFEPATH", "1");
    command
}

fn sanitize_cli_error(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.to_ascii_lowercase().contains(".secrets") {
        return "Restricted path in CLI error".to_owned();
    }
    if trimmed.len() <= MAX_CLI_ERROR_BYTES {
        return trimmed.to_owned();
    }
    let mut end = MAX_CLI_ERROR_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    trimmed[..end].to_owned()
}

fn read_bounded_stderr(stderr: impl Read) -> Vec<u8> {
    let mut bytes = Vec::new();
    let _ = stderr
        .take(MAX_STDERR_BYTES as u64)
        .read_to_end(&mut bytes);
    bytes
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
    if exit_code == Some(1) && subcommand == "behavior" {
        let value: Value =
            serde_json::from_slice(stdout).map_err(|_| DesktopDiagnostic::new("DF627"))?;
        if value.get("ok") == Some(&Value::Bool(false))
            && value.get("error").and_then(Value::as_str).is_some()
        {
            return Ok(value);
        }
        return Err(DesktopDiagnostic::new("DF624"));
    }
    if exit_code != Some(0) && subcommand == "research-map" {
        if let Ok(value) = serde_json::from_slice::<Value>(stdout) {
            if let Some(err_msg) = value
                .get("error")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Err(DesktopDiagnostic::with_summary(
                    "DF600",
                    sanitize_cli_error(err_msg),
                ));
            }
        }
        return Err(DesktopDiagnostic::new("DF624"));
    }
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
    } else if args.starts_with(&["behavior".into(), "import".into()])
        || args.starts_with(&["behavior".into(), "edit".into()])
        || args.starts_with(&["behavior".into(), "handoff".into()])
    {
        "behavior"
    } else if args.first().map(String::as_str) == Some("research-map") {
        "research-map"
    } else {
        ""
    };
    // A synchronous local trainer can outlive the short metadata command timeout.
    let timeout = if args.starts_with(&["studio".into(), "fork-train".into()]) {
        Duration::from_secs(24 * 60 * 60)
    } else {
        WORKBENCH_CLI_TIMEOUT
    };
    let mut command = workbench_cli_runner(sidecar_exe)?;
    command
        .args(args)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUTF8", "1");
    for key in RUNTIME_ENV {
        if let Some(value) = env::var_os(key) {
            command.env(key, value);
        }
    }
    run_workbench_cli_with_timeout(command, output_mode, timeout)
}

pub(super) fn run_workbench_cli_with_timeout(
    mut command: Command,
    output_mode: &str,
    timeout: Duration,
) -> Result<Value, DesktopDiagnostic> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|_| DesktopDiagnostic::new("DF621"))?;
    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| DesktopDiagnostic::new("DF627"))?;
    let stderr_pipe = child.stderr.take();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(read_bounded_stdout(stdout_pipe));
    });
    let stderr_rx = stderr_pipe.map(|pipe| {
        let (err_tx, err_rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = err_tx.send(read_bounded_stderr(pipe));
        });
        err_rx
    });

    let deadline = Instant::now() + timeout;
    let mut stdout_res: Option<Result<Vec<u8>, DesktopDiagnostic>> = None;
    let status = loop {
        if stdout_res.is_none() {
            if let Ok(res) = rx.try_recv() {
                if let Err(err) = res {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(err);
                }
                stdout_res = Some(res);
            }
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(DesktopDiagnostic::new("DF626"));
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DesktopDiagnostic::new("DF624"));
            }
        }
    };

    let stdout = match stdout_res {
        Some(res) => res?,
        None => rx
            .recv_timeout(Duration::from_secs(2))
            .map_err(|_| DesktopDiagnostic::new("DF626"))??,
    };
    let result = parse_output(output_mode, status.code(), &stdout);
    match result {
        Err(err) if err.code == "DF624" && output_mode == "research-map" => {
            if let Some(err_rx) = stderr_rx {
                if let Ok(stderr_bytes) = err_rx.recv_timeout(Duration::from_secs(1)) {
                    let stderr_text = String::from_utf8_lossy(&stderr_bytes);
                    if let Some(line) = stderr_text
                        .lines()
                        .map(str::trim)
                        .rfind(|l| !l.is_empty())
                    {
                        return Err(DesktopDiagnostic::with_summary(
                            "DF624",
                            sanitize_cli_error(line),
                        ));
                    }
                }
            }
            Err(err)
        }
        other => other,
    }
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

fn evidence_options(
    band: Option<f64>,
    coverage: Option<f64>,
) -> [(&'static str, Option<String>); 2] {
    [
        ("--aa-noise-band", band.map(|v| v.to_string())),
        ("--min-coverage-ratio", coverage.map(|v| v.to_string())),
    ]
}

fn significance_switch(required: Option<bool>) -> (&'static str, Option<bool>) {
    ("--require-stat-sig-improvement", required)
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn impact_compare(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    baseline_eval_id: String,
    candidate_eval_id: String,
    release_artifact_id: Option<String>,
    min_samples: Option<u64>,
    aa_noise_band: Option<f64>,
    min_coverage_ratio: Option<f64>,
) -> Result<Value, DesktopDiagnostic> {
    let [band, coverage] = evidence_options(aa_noise_band, min_coverage_ratio);
    impact_request(
        app,
        preferences,
        "compare",
        [baseline_eval_id, candidate_eval_id],
        [
            ("--release-artifact-id", release_artifact_id),
            ("--min-samples", min_samples.map(|value| value.to_string())),
            band,
            coverage,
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
    aa_noise_band: Option<f64>,
    min_coverage_ratio: Option<f64>,
    require_stat_sig_improvement: Option<bool>,
    allow_contamination_unknown: Option<bool>,
    allow_report_only: Option<bool>,
    xray_baseline: Option<String>,
    xray_candidate: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let [band, coverage] = evidence_options(aa_noise_band, min_coverage_ratio);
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
            band,
            coverage,
            ("--xray-baseline", xray_baseline),
            ("--xray-candidate", xray_candidate),
        ],
        &[
            ("--allow-contamination-unknown", allow_contamination_unknown),
            significance_switch(require_stat_sig_improvement),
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
mod behavior_parse_tests {
    use super::*;

    #[test]
    fn parse_output_preserves_structured_behavior_error_on_exit_1() {
        let body = br#"{"ok":false,"error":"Malformed JSONL at line 3: Expecting value"}"#;
        let value = parse_output("behavior", Some(1), body).unwrap();
        assert_eq!(value["ok"], Value::Bool(false));
        assert!(value["error"].as_str().unwrap().contains("line 3"));
        assert_eq!(parse_output("behavior", Some(1), br#"{"ok":true}"#).unwrap_err().code, "DF624");
        assert_eq!(parse_output("", Some(1), body).unwrap_err().code, "DF624");
    }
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
    fn evidence_flags_and_inconclusive_gate() {
        let args = impact_args(
            "gate",
            &env::temp_dir(),
            ["comparison".into()],
            evidence_options(Some(0.0), Some(0.9)),
            &[significance_switch(Some(true))],
        )
        .unwrap();
        assert_eq!(
            &args[6..],
            [
                "--aa-noise-band",
                "0",
                "--min-coverage-ratio",
                "0.9",
                "--require-stat-sig-improvement"
            ]
        );
        let output =
            br#"{"verdict":"INCONCLUSIVE","exit_code":2,"reasons":["INSUFFICIENT_COVERAGE"]}"#;
        assert_eq!(
            parse_output("gate", Some(2), output).unwrap()["reasons"][0],
            "INSUFFICIENT_COVERAGE"
        );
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

    #[test]
    fn python_runner_uses_safe_path_env_instead_of_py311_flag() {
        let cmd = python_runner(Path::new("python3"));
        let argv: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(!argv.iter().any(|a| a == "-P"));
        assert_eq!(argv, vec!["-m", "dataforge_workbench.cli"]);
        let safe_path = cmd
            .get_envs()
            .find(|(k, _)| *k == "PYTHONSAFEPATH")
            .and_then(|(_, v)| v)
            .and_then(|v| v.to_str());
        assert_eq!(safe_path, Some("1"));
    }

    #[test]
    fn parse_output_surfaces_research_map_cli_error_and_redacts_secrets() {
        let err = parse_output(
            "research-map",
            Some(2),
            br#"{"error":"Upgrade project to v2 first"}"#,
        )
        .unwrap_err();
        assert_eq!(err.code, "DF600");
        assert_eq!(err.summary, "Upgrade project to v2 first");

        let redacted = parse_output(
            "research-map",
            Some(2),
            br#"{"error":"bad path .secrets/key"}"#,
        )
        .unwrap_err();
        assert_eq!(redacted.code, "DF600");
        assert_eq!(redacted.summary, "Restricted path in CLI error");

        let fallback = parse_output("research-map", Some(1), b"not json").unwrap_err();
        assert_eq!(fallback.code, "DF624");
    }

    #[test]
    fn research_map_non_json_failure_attaches_stderr_line() {
        #[cfg(unix)]
        let command = {
            let mut cmd = Command::new("sh");
            cmd.args(["-c", "echo 'usage: error detail' >&2; exit 2"]);
            cmd
        };
        #[cfg(windows)]
        let command = {
            let mut cmd = Command::new("cmd");
            cmd.args(["/C", "echo usage: error detail 1>&2 & exit /b 2"]);
            cmd
        };
        let err = run_workbench_cli_with_timeout(command, "research-map", Duration::from_secs(2))
            .unwrap_err();
        assert_eq!(err.code, "DF624");
        assert!(err.summary.contains("usage: error detail"), "{}", err.summary);
    }

    #[test]
    fn timed_out_workbench_cli_kills_child_and_returns_df626() {
        #[cfg(unix)]
        let command = {
            let mut cmd = Command::new("sh");
            cmd.args(["-c", "sleep 5"]);
            cmd
        };
        #[cfg(windows)]
        let command = {
            let mut cmd = Command::new("cmd");
            cmd.args(["/C", "ping -n 6 127.0.0.1 >nul"]);
            cmd
        };
        let started = Instant::now();
        let err = run_workbench_cli_with_timeout(command, "", Duration::from_millis(120)).unwrap_err();
        assert_eq!(err.code, "DF626");
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
