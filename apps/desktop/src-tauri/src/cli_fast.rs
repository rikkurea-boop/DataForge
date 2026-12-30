use serde::Serialize;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use uuid::Uuid;

use crate::live_ipc::{
    classify_error, default_home_dir, dispatch_live_op_inprocess, find_method_spec, is_valid_route,
    live_discovery_path, normalize_rpc_payload, parse_request_json, redact_rpc_payload_for_preview,
    schema_document_filtered, validate_required_params, ErrorDetail, LiveDiscoveryFile, LiveState,
    RpcTarget, DUPLICATE_JSON_KEY, LIVE_CAPABILITIES, LIVE_PROTOCOL,
};

use crate::{
    SIDE_CAR_DIR, SIDE_CAR_EXECUTABLE, Sidecar, SidecarResponse,
};

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CliInstallStatus {
    pub install_dir: String,
    pub target_executable: String,
    pub dataforge_installed: bool,
    pub dforge_installed: bool,
    pub in_path: bool,
    pub conflict: Option<String>,
}

#[derive(Clone)]
pub(crate) struct CliGlobalOpts {
    pub(crate) json_output: bool,
    pub(crate) compact: bool,
    pub(crate) no_follow: bool,
    pub(crate) headless: bool,
    pub(crate) launch: bool,
    pub(crate) workspace: Option<String>,
    pub(crate) actor: String,
    pub(crate) actor_explicit: bool,
    pub(crate) fields: Vec<String>,
    pub(crate) limit: Option<usize>,
    pub(crate) max_bytes: Option<usize>,
    pub(crate) summary: bool,
    pub(crate) dry_run: bool,
    pub(crate) yes: bool,
    pub(crate) wait: bool,
    pub(crate) interval_ms: u64,
    pub(crate) timeout_s: Option<u64>,
}

impl Default for CliGlobalOpts {
    fn default() -> Self {
        let actor = std::env::var("DATAFORGE_ACTOR")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "agent".to_owned());
        Self {
            json_output: false,
            compact: false,
            no_follow: false,
            headless: false,
            launch: false,
            workspace: None,
            actor,
            actor_explicit: false,
            fields: Vec::new(),
            limit: None,
            max_bytes: None,
            summary: false,
            dry_run: false,
            yes: false,
            wait: false,
            interval_ms: 1500,
            timeout_s: None,
        }
    }
}

pub fn maybe_run_cli() -> Option<i32> {
    let args: Vec<String> = std::env::args().collect();
    if args.is_empty() {
        return None;
    }
    let invoked_name = Path::new(&args[0])
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let sub_args: &[String] = if matches!(
        invoked_name.as_str(),
        "dataforge" | "dforge" | "dataforge-cli" | "df-cli" | "df"
    ) {
        &args[1..]
    } else if matches!(args.get(1).map(String::as_str), Some("--cli" | "cli")) {
        &args[2..]
    } else {
        return None;
    };

    Some(run_cli_args(sub_args))
}

fn run_cli_args(raw_args: &[String]) -> i32 {
    let (opts, rest) = match parse_global_opts(raw_args) {
        Ok(v) => v,
        Err(msg) => {
            let wants_json = raw_args
                .iter()
                .any(|a| matches!(a.as_str(), "-j" | "--json" | "-c" | "--compact"));
            let wants_compact = raw_args
                .iter()
                .any(|a| matches!(a.as_str(), "-c" | "--compact"));
            let detail = classify_error(&msg);
            emit_error_detail(wants_json, wants_compact, &detail);
            return detail.exit_code;
        }
    };

    if rest.is_empty() {
        print_help();
        return 0;
    }

    let cmd = rest[0].as_str();
    let args = &rest[1..];

    match cmd {
        "help" | "-h" | "--help" => {
            print_help();
            0
        }
        "version" | "-V" | "--version" => {
            if opts.json_output || opts.compact {
                emit_value(
                    &opts,
                    &serde_json::json!({
                        "ok": true,
                        "version": env!("CARGO_PKG_VERSION"),
                        "protocol": LIVE_PROTOCOL,
                        "capabilities": LIVE_CAPABILITIES,
                    }),
                );
            } else {
                println!("dataforge {} ({})", env!("CARGO_PKG_VERSION"), LIVE_PROTOCOL);
            }
            0
        }
        "agent-brief" => {
            if opts.json_output || opts.compact {
                emit_value(
                    &opts,
                    &serde_json::json!({
                        "ok": true,
                        "protocol": LIVE_PROTOCOL,
                        "capabilities": LIVE_CAPABILITIES,
                        "brief": agent_brief_text(),
                        "exitCodes": {
                            "0": "ok",
                            "1": "backend_error",
                            "2": "validation_or_usage",
                            "3": "workspace_or_state",
                            "4": "auth_or_ipc_offline",
                            "5": "timeout_or_cancelled",
                            "10": "confirmation_required",
                        },
                    }),
                );
            } else {
                println!("{}", agent_brief_text());
            }
            0
        }
        "schema" => {
            let full = args.iter().any(|a| a == "--full");
            let filter = args
                .iter()
                .find(|a| !a.starts_with('-'))
                .cloned();
            if !opts.headless {
                if let Ok(mut client) = LiveConn::connect(&opts, false) {
                    let mut p = Map::new();
                    if let Some(ref f) = filter {
                        p.insert("filter".to_owned(), Value::String(f.clone()));
                    }
                    if full {
                        p.insert("includeParams".to_owned(), Value::Bool(true));
                    }
                    return match client.request("live.schema", Value::Object(p)) {
                        Ok(res) => {
                            emit_value(&opts, &res);
                            0
                        }
                        Err(detail) => {
                            emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
                            detail.exit_code
                        }
                    };
                }
            }
            match schema_document_filtered(filter.as_deref(), full) {
                Ok(doc) => {
                    emit_value(&opts, &doc);
                    0
                }
                Err(detail) => {
                    emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
                    detail.exit_code
                }
            }
        }
        "completions" => handle_completions(args),
        "install-cli" => handle_install_cli(args, &opts),
        "watch" | "w" => handle_watch(&opts),
        "batch" | "b" => handle_batch(args, &opts),
        "rpc" => handle_rpc(args, &opts),
        "mcp" => crate::mcp::run_mcp_cli(args, &opts),
        _ => match build_command_dispatch(cmd, args, &opts) {
            Ok(DispatchPlan::LiveOp { op, payload }) => execute_live_op(&opts, &op, payload),
            Ok(DispatchPlan::Rpc { method, payload }) => execute_rpc(&opts, &method, payload),
            Ok(DispatchPlan::Wait { kind, id }) => execute_wait(&opts, kind, &id),
            Ok(DispatchPlan::SidecarCli { args }) => crate::cli_sidecar_passthrough::execute_sidecar_cli(&args),
            Ok(DispatchPlan::LocalServeStatus) => crate::local_serve_bridge::execute_local_serve_status(&opts),
            Err(msg) => {
                let detail = classify_error(&msg);
                emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
                detail.exit_code
            }
        },
    }
}

fn parse_fields_arg(raw: &str, out: &mut Vec<String>) -> Result<(), String> {
    let mut added = false;
    for part in raw.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            out.push(t.to_owned());
            added = true;
        }
    }
    if !added {
        return Err("invalid --fields value: expected comma-separated field paths".to_owned());
    }
    Ok(())
}

pub(crate) fn parse_positive_usize(raw: &str, flag: &str, min_val: usize) -> Result<usize, String> {
    let val: usize = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid {flag} value '{raw}': expected integer >= {min_val}"))?;
    if val < min_val {
        return Err(format!("invalid {flag} value '{raw}': must be >= {min_val}"));
    }
    Ok(val)
}

fn parse_global_opts(raw_args: &[String]) -> Result<(CliGlobalOpts, Vec<String>), String> {
    let mut opts = CliGlobalOpts::default();
    let mut rest = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    let mut after_passthrough = false;

    while i < raw_args.len() {
        let arg = &raw_args[i];
        if after_passthrough {
            rest.push(arg.clone());
            i += 1;
            continue;
        }
        if arg == "--" {
            after_passthrough = true;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--fields=") {
            parse_fields_arg(val, &mut opts.fields)?;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--limit=") {
            opts.limit = Some(parse_positive_usize(val, "--limit", 1)?);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-bytes=") {
            opts.max_bytes = Some(parse_positive_usize(val, "--max-bytes", 64)?);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--interval-ms=") {
            opts.interval_ms = parse_positive_usize(val, "--interval-ms", 10)? as u64;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--timeout=") {
            opts.timeout_s = Some(parse_positive_usize(val, "--timeout", 1)? as u64);
            i += 1;
            continue;
        }
        match arg.as_str() {
            "--json" | "-j" => opts.json_output = true,
            "--compact" | "-c" => {
                opts.json_output = true;
                opts.compact = true;
            }
            "--no-follow" => opts.no_follow = true,
            "--headless" => opts.headless = true,
            "--launch" => opts.launch = true,
            "--summary" => opts.summary = true,
            "--dry-run" => opts.dry_run = true,
            "--yes" | "-y" => opts.yes = true,
            "--wait" => opts.wait = true,
            "--ws" | "--workspace" | "-w" => {
                i += 1;
                let Some(val) = raw_args.get(i) else {
                    return Err(format!("{arg} requires a workspace directory path"));
                };
                opts.workspace = Some(resolve_abs_path_str(val));
            }
            "--actor" => {
                i += 1;
                let Some(val) = raw_args.get(i) else {
                    return Err("--actor requires a name".to_owned());
                };
                opts.actor = val.clone();
                opts.actor_explicit = true;
            }
            "--fields" => {
                i += 1;
                let Some(val) = raw_args.get(i) else {
                    return Err("--fields requires a comma-separated list of fields".to_owned());
                };
                parse_fields_arg(val, &mut opts.fields)?;
            }
            "--limit" => {
                i += 1;
                let Some(val) = raw_args.get(i) else {
                    return Err("--limit requires a positive integer".to_owned());
                };
                opts.limit = Some(parse_positive_usize(val, "--limit", 1)?);
            }
            "--max-bytes" => {
                i += 1;
                let Some(val) = raw_args.get(i) else {
                    return Err("--max-bytes requires an integer >= 64".to_owned());
                };
                opts.max_bytes = Some(parse_positive_usize(val, "--max-bytes", 64)?);
            }
            "--interval-ms" => {
                i += 1;
                let Some(val) = raw_args.get(i) else {
                    return Err("--interval-ms requires an integer >= 10".to_owned());
                };
                opts.interval_ms = parse_positive_usize(val, "--interval-ms", 10)? as u64;
            }
            "--timeout" => {
                i += 1;
                let Some(val) = raw_args.get(i) else {
                    return Err("--timeout requires an integer >= 1".to_owned());
                };
                opts.timeout_s = Some(parse_positive_usize(val, "--timeout", 1)? as u64);
            }
            _ => rest.push(arg.clone()),
        }
        i += 1;
    }
    Ok((opts, rest))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitKind {
    Job,
    StudioRun,
    PluginInstall,
}

impl WaitKind {
    fn as_str(self) -> &'static str {
        match self {
            WaitKind::Job => "job",
            WaitKind::StudioRun => "studio_run",
            WaitKind::PluginInstall => "plugin_install",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    Pending(String),
    Done { exit_code: i32, status: String },
}

#[derive(Debug)]
enum DispatchPlan {
    LiveOp { op: String, payload: Value },
    Rpc { method: String, payload: Value },
    Wait { kind: WaitKind, id: String },
    SidecarCli { args: Vec<String> },
    LocalServeStatus,
}

fn is_json_or_stdin(arg: Option<&String>) -> bool {
    matches!(
        arg.map(String::as_str),
        Some(s) if s == "-" || s.trim_start().starts_with('{')
    )
}

fn parse_bool_str(raw: &str, usage: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        _ => Err(usage.to_owned()),
    }
}

fn classify_job_state(state: &str) -> WaitOutcome {
    let norm = state.trim().to_ascii_uppercase();
    match norm.as_str() {
        "COMPLETE" | "SUCCEEDED" | "COMPLETED" | "PARTIAL" => {
            WaitOutcome::Done { exit_code: 0, status: norm }
        }
        "FAILED" | "ERROR" => WaitOutcome::Done { exit_code: 1, status: norm },
        "CANCELLED" | "CANCELED" | "ABORTED" => WaitOutcome::Done { exit_code: 5, status: norm },
        _ => WaitOutcome::Pending(norm),
    }
}

pub(crate) fn classify_studio_run_status(status: &str) -> WaitOutcome {
    let norm = status.trim().to_ascii_lowercase();
    match norm.as_str() {
        "completed" | "succeeded" | "ready_for_colab_notebook" | "pending_colab_execution" => {
            WaitOutcome::Done { exit_code: 0, status: norm }
        }
        "failed" | "error" => WaitOutcome::Done { exit_code: 1, status: norm },
        "cancelled" | "canceled" => WaitOutcome::Done { exit_code: 5, status: norm },
        _ => WaitOutcome::Pending(norm),
    }
}

fn classify_plugin_install_state(state: &str) -> WaitOutcome {
    let norm = state.trim().to_ascii_uppercase();
    match norm.as_str() {
        "READY" | "INSTALLED" | "COMPLETED" | "SUCCEEDED" => {
            WaitOutcome::Done { exit_code: 0, status: norm }
        }
        "FAILED" | "ERROR" => WaitOutcome::Done { exit_code: 1, status: norm },
        "CANCELLED" | "CANCELED" => WaitOutcome::Done { exit_code: 5, status: norm },
        _ => WaitOutcome::Pending(norm),
    }
}

pub(crate) fn wait_poll_request(kind: WaitKind, id: &str, workspace: Option<&str>) -> (&'static str, Value) {
    let mut obj = Map::new();
    if let Some(ws) = workspace.filter(|s| !s.trim().is_empty()) {
        if !matches!(kind, WaitKind::PluginInstall) {
            obj.insert("workspace".to_owned(), Value::String(ws.to_owned()));
        }
    }
    match kind {
        WaitKind::Job => {
            obj.insert("job_id".to_owned(), Value::String(id.to_owned()));
            ("job.status", Value::Object(obj))
        }
        WaitKind::StudioRun => ("studio.runs.list", Value::Object(obj)),
        WaitKind::PluginInstall => {
            obj.insert("install_id".to_owned(), Value::String(id.to_owned()));
            ("plugin.install.status", Value::Object(obj))
        }
    }
}

pub(crate) fn evaluate_wait_poll(
    kind: WaitKind,
    id: &str,
    response: &Value,
) -> Result<(WaitOutcome, Value), ErrorDetail> {
    match kind {
        WaitKind::Job => {
            let state = response
                .get("state")
                .or_else(|| response.get("status"))
                .and_then(Value::as_str)
                .unwrap_or("UNKNOWN");
            Ok((classify_job_state(state), response.clone()))
        }
        WaitKind::StudioRun => {
            let runs = response
                .get("runs")
                .and_then(Value::as_array)
                .ok_or_else(|| ErrorDetail {
                    code: "DF_NOT_FOUND".to_owned(),
                    category: "state".to_owned(),
                    message: format!("DF_NOT_FOUND: studio run '{id}' not found (missing runs list)"),
                    hint: Some("Run `dforge studio runs` to list run IDs.".to_owned()),
                    retryable: false,
                    exit_code: 3,
                })?;
            let found = runs
                .iter()
                .find(|item| studio_run_ids(item).any(|candidate| candidate == id))
                .cloned()
                .ok_or_else(|| ErrorDetail {
                    code: "DF_NOT_FOUND".to_owned(),
                    category: "state".to_owned(),
                    message: format!("DF_NOT_FOUND: studio run '{id}' not found"),
                    hint: Some("Run `dforge studio runs` to list run IDs.".to_owned()),
                    retryable: false,
                    exit_code: 3,
                })?;
            let status = run_records(&found)
                .find_map(|record| record.get("status").and_then(Value::as_str))
                .unwrap_or("unknown");
            Ok((classify_studio_run_status(status), found))
        }
        WaitKind::PluginInstall => {
            let state = response
                .get("state")
                .or_else(|| response.get("status"))
                .and_then(Value::as_str)
                .unwrap_or("UNKNOWN");
            Ok((classify_plugin_install_state(state), response.clone()))
        }
    }
}

fn is_studio_launch(method: &str) -> bool {
    method.starts_with("studio.") && method.ends_with(".launch")
}

fn run_records(value: &Value) -> impl Iterator<Item = &Value> {
    value.get("run").into_iter().chain(std::iter::once(value))
}

fn studio_run_ids(value: &Value) -> impl Iterator<Item = &str> {
    run_records(value)
        .flat_map(|record| {
            ["run_id", "id"]
                .into_iter()
                .filter_map(move |key| record.get(key).and_then(Value::as_str))
        })
        .map(str::trim)
        .filter(|id| !id.is_empty())
}

fn launch_wait_kind(method: &str) -> Option<WaitKind> {
    match method {
        "job.submit" => Some(WaitKind::Job),
        method
            if is_studio_launch(method)
                || matches!(method, "studio.steering.extract" | "studio.weights.stream_bake") =>
        {
            Some(WaitKind::StudioRun)
        }
        "plugin.repository.install" | "plugin.capability.install" => Some(WaitKind::PluginInstall),
        _ => None,
    }
}

fn extract_wait_target(method: &str, result: &Value) -> Option<(WaitKind, String)> {
    let kind = launch_wait_kind(method)?;
    let id = match kind {
        WaitKind::Job => [Some(result), result.get("job")]
            .into_iter()
            .flatten()
            .filter_map(|value| value.get("job_id").and_then(Value::as_str))
            .map(str::trim)
            .find(|id| !id.is_empty()),
        WaitKind::StudioRun => studio_run_ids(result).next(),
        WaitKind::PluginInstall => result.get("install_id").and_then(Value::as_str).map(str::trim),
    };
    id.filter(|id| !id.is_empty()).map(|id| (kind, id.to_owned()))
}

#[derive(Debug, PartialEq, Eq)]
enum LaunchWait {
    Poll(WaitKind, String),
    Complete(i32),
}

fn launch_wait_action(
    opts: &CliGlobalOpts,
    method: &str,
    result: &Value,
) -> Result<Option<LaunchWait>, ErrorDetail> {
    if !opts.wait || opts.dry_run {
        return Ok(None);
    }
    let Some(kind) = launch_wait_kind(method) else {
        return Ok(None);
    };
    let statuses = run_records(result)
        .filter_map(|value| value.get("status").and_then(Value::as_str));
    let mut initial_state = None;
    for status in statuses {
        let outcome = match kind {
            WaitKind::Job => classify_job_state(status),
            WaitKind::StudioRun => classify_studio_run_status(status),
            WaitKind::PluginInstall => classify_plugin_install_state(status),
        };
        if let WaitOutcome::Done { exit_code, .. } = outcome {
            if exit_code != 0 {
                return Ok(Some(LaunchWait::Complete(exit_code)));
            }
        }
        initial_state.get_or_insert(outcome);
    }
    let (kind, id) = extract_wait_target(method, result).ok_or_else(|| ErrorDetail {
        code: "DF_WAIT_MISSING_ID".to_owned(),
        category: "backend".to_owned(),
        message: format!("DF_WAIT_MISSING_ID: '{method}' returned no usable {} ID", kind.as_str()),
        hint: None,
        retryable: false,
        exit_code: 1,
    })?;
    Ok(Some(match initial_state {
        Some(WaitOutcome::Done { exit_code, .. }) => LaunchWait::Complete(exit_code),
        _ => LaunchWait::Poll(kind, id),
    }))
}

fn unsupported_wait(operation: &str) -> ErrorDetail {
    ErrorDetail {
        code: "DF_WAIT_UNSUPPORTED".to_owned(),
        category: "validation".to_owned(),
        message: format!("DF_WAIT_UNSUPPORTED: --wait is not supported with '{operation}'"),
        hint: Some("Run the async launch as an individual RPC to use --wait.".to_owned()),
        retryable: false,
        exit_code: 2,
    }
}

pub(crate) fn maybe_inject_workspace(method: &str, payload: &mut Value, workspace: Option<&str>) {
    let Some(ws) = workspace.filter(|s| !s.trim().is_empty()) else {
        return;
    };
    if !find_method_spec(method).map_or(true, |s| s.needs_workspace) {
        return;
    }
    if let Some(obj) = payload.as_object_mut() {
        obj.entry("workspace").or_insert_with(|| Value::String(ws.to_owned()));
    }
}

#[path = "cli_fast_dispatch.rs"]
mod dispatch;
use dispatch::build_command_dispatch;

fn handle_rpc(args: &[String], opts: &CliGlobalOpts) -> i32 {
    let Some(method) = args.first().map(String::as_str) else {
        let detail = classify_error("usage: dataforge rpc <method> [json_payload | -]");
        emit_error_detail(true, opts.compact, &detail);
        return detail.exit_code;
    };
    let payload = match parse_json_arg(args.get(1).map(String::as_str)) {
        Ok(mut val) => {
            maybe_inject_workspace(method, &mut val, opts.workspace.as_deref());
            val
        }
        Err(msg) => {
            let detail = classify_error(&msg);
            emit_error_detail(true, opts.compact, &detail);
            return detail.exit_code;
        }
    };
    let mut rpc_opts = opts.clone();
    rpc_opts.json_output = true;
    if rpc_opts.workspace.is_none() {
        rpc_opts.workspace = payload
            .get("workspace")
            .and_then(Value::as_str)
            .map(str::to_owned);
    }
    execute_rpc(&rpc_opts, method, payload)
}

fn first_batch_failure_exit_code(val: &Value) -> i32 {
    if let Some(results) = val.get("results").and_then(Value::as_array) {
        for step in results {
            if step.get("ok").and_then(Value::as_bool) == Some(false) {
                return step
                    .get("errorDetail")
                    .and_then(|d| d.get("exitCode"))
                    .and_then(Value::as_i64)
                    .map(|c| c as i32)
                    .unwrap_or(1);
            }
        }
    }
    1
}

fn handle_batch(args: &[String], opts: &CliGlobalOpts) -> i32 {
    if opts.wait {
        let detail = unsupported_wait("batch");
        emit_error_detail(true, opts.compact, &detail);
        return detail.exit_code;
    }
    let stop_on_error = args.iter().any(|a| a == "--stop-on-error");
    let raw_input = if let Some(file_path) = flag_value(args, "--file") {
        match fs::read_to_string(&file_path) {
            Ok(s) => s,
            Err(e) => {
                let detail = classify_error(&format!("could not read {file_path}: {e}"));
                emit_error_detail(true, opts.compact, &detail);
                return detail.exit_code;
            }
        }
    } else if let Some(inline) = args
        .iter()
        .find(|a| *a != "--stop-on-error" && *a != "-" && !a.starts_with('-'))
    {
        inline.clone()
    } else {
        let mut buf = String::new();
        if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
            let detail = classify_error(&format!("failed reading stdin: {e}"));
            emit_error_detail(true, opts.compact, &detail);
            return detail.exit_code;
        }
        buf
    };

    let ops: Vec<Value> = match parse_batch_ops(&raw_input) {
        Ok(v) => v,
        Err(e) => {
            let detail = classify_error(&e);
            emit_error_detail(true, opts.compact, &detail);
            return detail.exit_code;
        }
    };

    let mut batch_opts = opts.clone();
    batch_opts.json_output = true;
    if batch_opts.headless {
        let detail = ErrorDetail {
            code: "DF_IPC_OFFLINE".to_owned(),
            category: "ipc".to_owned(),
            message: "live.batch requires the running DataForge Desktop app (omit --headless or pass --launch)".to_owned(),
            hint: Some("Start DataForge.app or pass --launch.".to_owned()),
            retryable: true,
            exit_code: 4,
        };
        emit_error_detail(true, batch_opts.compact, &detail);
        return detail.exit_code;
    }
    let mut client = match LiveConn::connect(&batch_opts, batch_opts.launch) {
        Ok(c) => c,
        Err(detail) => {
            emit_error_detail(true, batch_opts.compact, &detail);
            return detail.exit_code;
        }
    };
    let mut payload = serde_json::json!({
        "ops": ops,
        "stopOnError": stop_on_error,
        "dryRun": batch_opts.dry_run,
        "confirm": batch_opts.yes,
        "actor": batch_opts.actor,
    });
    if let Some(ws) = batch_opts.workspace.as_deref() {
        payload["workspace"] = Value::String(ws.to_owned());
    }
    match client.request("live.batch", payload) {
        Ok(val) => {
            emit_value(&batch_opts, &val);
            if val.get("allOk").and_then(Value::as_bool) == Some(false) {
                first_batch_failure_exit_code(&val)
            } else {
                0
            }
        }
        Err(detail) => {
            emit_error_detail(true, batch_opts.compact, &detail);
            detail.exit_code
        }
    }
}

pub fn parse_batch_ops(raw: &str) -> Result<Vec<Value>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("batch input is empty (expected JSON array or NDJSON lines)".to_owned());
    }
    if trimmed.starts_with('[') {
        match parse_request_json(trimmed) {
            Ok(Value::Array(ops)) => Ok(ops),
            Ok(_) => Err("batch input must be a JSON array".to_owned()),
            Err(err) if err.is_data() => Err(DUPLICATE_JSON_KEY.to_owned()),
            Err(err) => Err(format!("invalid JSON array for batch: {err}")),
        }
    } else {
        let mut ops = Vec::new();
        for (idx, line) in trimmed.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let v = parse_request_json(l).map_err(|err| {
                if err.is_data() {
                    DUPLICATE_JSON_KEY.to_owned()
                } else {
                    format!("invalid NDJSON at line {}: {err}", idx + 1)
                }
            })?;
            ops.push(v);
        }
        if ops.is_empty() {
            return Err("batch contained zero operations".to_owned());
        }
        Ok(ops)
    }
}

fn handle_watch(opts: &CliGlobalOpts) -> i32 {
    let mut client = match LiveConn::connect(opts, opts.launch) {
        Ok(c) => c,
        Err(detail) => {
            emit_error_detail(true, opts.compact, &detail);
            return detail.exit_code;
        }
    };
    if let Err(msg) = client.subscribe_loop(opts.compact) {
        let detail = classify_error(&msg);
        emit_error_detail(true, opts.compact, &detail);
        return detail.exit_code;
    }
    0
}

fn execute_live_op(opts: &CliGlobalOpts, op: &str, mut payload: Value) -> i32 {
    if opts.wait && !opts.dry_run {
        let detail = unsupported_wait(op);
        emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
        return detail.exit_code;
    }
    payload["dryRun"] = Value::Bool(opts.dry_run);
    if opts.headless {
        let detail = ErrorDetail {
            code: "DF_IPC_OFFLINE".to_owned(),
            category: "ipc".to_owned(),
            message: format!("{op} requires the running DataForge Desktop app (omit --headless or pass --launch)"),
            hint: Some("Open DataForge.app or pass --launch.".to_owned()),
            retryable: true,
            exit_code: 4,
        };
        emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
        return detail.exit_code;
    }
    let mut client = match LiveConn::connect(opts, opts.launch) {
        Ok(c) => c,
        Err(detail) => {
            emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
            return detail.exit_code;
        }
    };
    match client.request(op, payload) {
        Ok(val) => {
            emit_value(opts, &val);
            0
        }
        Err(detail) => {
            emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
            detail.exit_code
        }
    }
}

pub(crate) fn call_rpc_value(
    opts: &CliGlobalOpts,
    method: &str,
    payload: Value,
    follow_override: Option<bool>,
    allow_launch: bool,
) -> Result<Value, ErrorDetail> {
    let default_timeout = if find_method_spec(method).is_some_and(|spec| spec.long_timeout) { 900 } else { 60 };
    let deadline = Instant::now() + Duration::from_secs(opts.timeout_s.unwrap_or(default_timeout));
    call_rpc_value_until(opts, method, payload, follow_override, allow_launch, deadline)
}

fn deadline_remaining(deadline: Instant) -> Result<Duration, ErrorDetail> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| classify_error("DF_WAIT_TIMEOUT: request deadline expired"))
}

fn live_socket_error(operation: &str, error: std::io::Error) -> ErrorDetail {
    if matches!(
        error.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    ) {
        classify_error(&format!(
            "DF_WAIT_TIMEOUT: live socket {operation} timed out"
        ))
    } else {
        classify_error(&format!("live socket {operation} failed: {error}"))
    }
}

pub(crate) fn call_rpc_value_until(
    opts: &CliGlobalOpts, method: &str, payload: Value,
    follow_override: Option<bool>, allow_launch: bool, deadline: Instant,
) -> Result<Value, ErrorDetail> {
    deadline_remaining(deadline)?;
    if !opts.headless {
        if let Ok(mut client) = LiveConn::connect_until(opts, allow_launch, deadline) {
            let rpc_payload = serde_json::json!({
                "method": method,
                "payload": payload,
                "follow": follow_override.unwrap_or(!opts.no_follow),
                "dryRun": opts.dry_run,
                "confirm": opts.yes,
                "actor": opts.actor,
            });
            return client.request("live.rpc", rpc_payload);
        }
    }
    deadline_remaining(deadline)?;

    // Headless fallback: talk directly to bundled dataforge-sidecar.
    let spec = find_method_spec(method)
        .ok_or_else(|| classify_error(&format!("DF619: unsupported method {method}")))?;
    let active_ws = opts.workspace.as_deref().map(PathBuf::from);
    let normalized = normalize_rpc_payload(spec, &payload, active_ws.as_deref())
        .map_err(|msg| classify_error(&msg))?;
    validate_required_params(spec, &normalized)?;
    if opts.dry_run {
        return Ok(serde_json::json!({
            "dryRun": true,
            "headless": true,
            "method": spec.canonical,
            "mutates": spec.mutates,
            "destructive": spec.destructive,
            "needsConfirmation": spec.destructive,
            "route": spec.route,
            "refreshScopes": spec.refresh_scopes,
            "normalizedPayload": normalize_rpc_payload(
                spec, &redact_rpc_payload_for_preview(spec.canonical, &payload), active_ws.as_deref()
            ).expect("validated payload remains valid after redaction"),
        }));
    }
    if spec.destructive && !opts.yes {
        return Err(ErrorDetail {
            code: "DF_CONFIRM_REQUIRED".to_owned(),
            category: "policy".to_owned(),
            message: format!(
                "DF_CONFIRM_REQUIRED: destructive method '{}' requires explicit confirmation",
                spec.canonical
            ),
            hint: Some("Re-run with --yes (or confirm: true), or preview first with --dry-run.".to_owned()),
            retryable: false,
            exit_code: 10,
        });
    }
    validate_headless_submission(spec.canonical)?;
    let timeout = deadline_remaining(deadline)?;
    let result = run_headless_sidecar(spec.canonical, &normalized, timeout).map_err(|msg| classify_error(&msg));
    deadline_remaining(deadline)?;
    result
}

fn execute_wait(opts: &CliGlobalOpts, kind: WaitKind, id: &str) -> i32 {
    let start = Instant::now();
    let deadline = start + Duration::from_secs(opts.timeout_s.unwrap_or(600));
    execute_wait_until(opts, kind, id, deadline, start)
}

fn execute_wait_until(opts: &CliGlobalOpts, kind: WaitKind, id: &str, deadline: Instant, start: Instant) -> i32 {
    let timeout_secs = opts.timeout_s.unwrap_or(600);
    let mut poll_opts = opts.clone();
    poll_opts.dry_run = false;
    poll_opts.wait = false;
    let mut poll_num: u64 = 0;

    loop {
        poll_num += 1;
        let (poll_method, poll_payload) = wait_poll_request(kind, id, opts.workspace.as_deref());
        let resp = match call_rpc_value_until(&poll_opts, poll_method, poll_payload, Some(false), poll_num == 1 && opts.launch, deadline) {
            Ok(v) => v,
            Err(detail) => {
                emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
                return detail.exit_code;
            }
        };
        let (outcome, item_val) = match evaluate_wait_poll(kind, id, &resp) {
            Ok(v) => v,
            Err(detail) => {
                emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
                return detail.exit_code;
            }
        };
        match outcome {
            WaitOutcome::Done { exit_code, .. } => {
                emit_value(opts, &item_val);
                return exit_code;
            }
            WaitOutcome::Pending(status) => {
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "event": "wait.tick",
                        "kind": kind.as_str(),
                        "id": id,
                        "status": status,
                        "poll": poll_num,
                        "elapsedMs": start.elapsed().as_millis() as u64,
                    })
                );
                let now = Instant::now();
                if now >= deadline {
                    let detail = ErrorDetail {
                        code: "DF_WAIT_TIMEOUT".to_owned(),
                        category: "timeout".to_owned(),
                        message: format!(
                            "DF_WAIT_TIMEOUT: timed out after {}s waiting for {} '{}' (last status: {})",
                            timeout_secs,
                            kind.as_str(),
                            id,
                            status
                        ),
                        hint: Some("Increase --timeout or inspect current status before retrying.".to_owned()),
                        retryable: true,
                        exit_code: 5,
                    };
                    emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
                    return detail.exit_code;
                }
                let remaining = deadline.saturating_duration_since(now);
                thread::sleep(Duration::from_millis(opts.interval_ms).min(remaining));
            }
        }
    }
}

fn execute_rpc(opts: &CliGlobalOpts, method: &str, payload: Value) -> i32 {
    let start = Instant::now();
    let deadline = opts.timeout_s.map(|seconds| start + Duration::from_secs(seconds));
    let payload_ws = payload
        .get("workspace")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let response = match deadline {
        Some(deadline) => call_rpc_value_until(opts, method, payload, None, opts.launch, deadline),
        None => call_rpc_value(opts, method, payload, None, opts.launch),
    };
    match response {
        Ok(val) => match launch_wait_action(opts, method, &val) {
            Ok(Some(LaunchWait::Poll(kind, id))) => {
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "event": "wait.started",
                        "kind": kind.as_str(),
                        "id": id,
                        "method": method,
                    })
                );
                let mut wait_opts = opts.clone();
                wait_opts.workspace = payload_ws.or(wait_opts.workspace);
                match deadline {
                    Some(deadline) => execute_wait_until(&wait_opts, kind, &id, deadline, start),
                    None => execute_wait(&wait_opts, kind, &id),
                }
            }
            Ok(Some(LaunchWait::Complete(exit_code))) => {
                emit_value(opts, &val);
                exit_code
            }
            Ok(None) => {
                emit_value(opts, &val);
                0
            }
            Err(detail) => {
                emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
                detail.exit_code
            }
        },
        Err(detail) => {
            emit_error_detail(opts.json_output || opts.compact, opts.compact, &detail);
            detail.exit_code
        }
    }
}

pub(crate) struct LiveConn {
    stream: TcpStream,
    token: String,
    deadline: Instant,
}

fn live_endpoint(host: &str, port: u16) -> Result<std::net::SocketAddr, ErrorDetail> {
    let ip: std::net::IpAddr = host
        .parse()
        .map_err(|_| classify_error("invalid live host"))?;
    if !ip.is_loopback() {
        return Err(classify_error("live endpoint must be loopback"));
    }
    Ok(std::net::SocketAddr::new(ip, port))
}

struct DeadlineReader<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
}
impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self
            .deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::TimedOut, "deadline expired"))?;
        self.stream.set_read_timeout(Some(remaining))?;
        let count = self.stream.read(buf)?;
        if Instant::now() >= self.deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "deadline expired",
            ));
        }
        Ok(count)
    }
}

#[derive(Serialize)]
struct LiveRequest<'a> {
    id: String,
    op: &'a str,
    payload: &'a Value,
    protocol: &'static str,
    token: &'a str,
}

impl LiveConn {
    pub(crate) fn connect(opts: &CliGlobalOpts, allow_launch: bool) -> Result<Self, ErrorDetail> {
        Self::connect_until(opts, allow_launch, Instant::now() + Duration::from_secs(opts.timeout_s.unwrap_or(910)))
    }

    pub(crate) fn connect_until(opts: &CliGlobalOpts, allow_launch: bool, deadline: Instant) -> Result<Self, ErrorDetail> {
        deadline_remaining(deadline)?;
        if let Ok(conn) = Self::try_connect_until(deadline) {
            return Ok(conn);
        }
        if allow_launch && try_launch_desktop_app() {
            let launch_deadline = deadline.min(Instant::now() + Duration::from_secs(6));
            while Instant::now() < launch_deadline {
                thread::sleep(Duration::from_millis(80).min(deadline_remaining(launch_deadline)?));
                if let Ok(conn) = Self::try_connect_until(deadline) {
                    return Ok(conn);
                }
            }
        }
        let _ = opts;
        deadline_remaining(deadline)?;
        Err(ErrorDetail {
            code: "DF_IPC_OFFLINE".to_owned(),
            category: "ipc".to_owned(),
            message: "DataForge Desktop Live IPC is not reachable. Open DataForge.app (or pass --headless / --launch).".to_owned(),
            hint: Some("Open DataForge.app, pass --launch, or pass --headless.".to_owned()),
            retryable: true,
            exit_code: 4,
        })
    }

    fn try_connect_until(deadline: Instant) -> Result<Self, ErrorDetail> {
        deadline_remaining(deadline)?;
        let Some(path) = live_discovery_path() else {
            return Err(classify_error("live discovery path unavailable"));
        };
        let mut file = crate::discovery::open_private(&path, false)
            .map_err(|_| classify_error("unsafe or missing live.json"))?;
        let mut bytes = Vec::new();
        Read::by_ref(&mut file).take(65537).read_to_end(&mut bytes)
            .map_err(|_| classify_error("cannot read live.json"))?;
        if bytes.len() > 65536 { return Err(classify_error("oversized live.json")); }
        let info: LiveDiscoveryFile =
            serde_json::from_slice(&bytes).map_err(|_| classify_error("invalid live.json"))?;
        if info.protocol != LIVE_PROTOCOL {
            return Err(classify_error("unsupported live.json protocol"));
        }
        let addr = live_endpoint(&info.host, info.port)?;
        let stream = TcpStream::connect_timeout(
            &addr,
            Duration::from_millis(400).min(deadline_remaining(deadline)?),
        )
        .map_err(|e| classify_error(&format!("live IPC connect failed: {e}")))?;
        deadline_remaining(deadline)?;
        Ok(Self {
            stream,
            token: info.token,
            deadline,
        })
    }

    pub(crate) fn request(&mut self, op: &str, payload: Value) -> Result<Value, ErrorDetail> {
        let req = LiveRequest {
            id: Uuid::new_v4().to_string(),
            op,
            payload: &payload,
            protocol: LIVE_PROTOCOL,
            token: &self.token,
        };
        let encoded = serde_json::to_vec(&req).map_err(|e| classify_error(&format!("encode error: {e}")))?;
        let mut framed = encoded;
        framed.push(b'\n');
        let mut remaining = framed.as_slice();
        while !remaining.is_empty() {
            self.stream.set_write_timeout(Some(deadline_remaining(self.deadline)?))
                .map_err(|e| classify_error(&format!("socket timeout failed: {e}")))?;
            let result = self.stream.write(remaining);
            deadline_remaining(self.deadline)?;
            let count = result.map_err(|e| live_socket_error("write", e))?;
            if count == 0 { return Err(classify_error("socket closed during write")); }
            remaining = &remaining[count..];
        }
        let mut reader = BufReader::new(DeadlineReader { stream: &self.stream, deadline: self.deadline });
        let mut line = String::new();
        let result = reader.by_ref().take(1024 * 1024 + 1).read_line(&mut line);
        deadline_remaining(self.deadline)?;
        result.map_err(|e| live_socket_error("read", e))?;
        if line.len() > 1024 * 1024 { return Err(classify_error("oversized live response")); }
        if line.trim().is_empty() {
            return Err(classify_error("empty response from DataForge Live IPC"));
        }
        let mut resp: Value =
            serde_json::from_str(line.trim()).map_err(|e| classify_error(&format!("invalid JSON response: {e}")))?;
        deadline_remaining(self.deadline)?;
        if resp.get("ok").and_then(Value::as_bool) == Some(true) {
            let result = resp.get_mut("result").map(Value::take).unwrap_or(Value::Null);
            deadline_remaining(self.deadline)?;
            Ok(result)
        } else {
            if let Some(detail_val) = resp.get_mut("errorDetail") {
                if let Ok(detail) = serde_json::from_value::<ErrorDetail>(detail_val.take()) {
                    return Err(detail);
                }
            }
            let msg = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("request failed");
            Err(classify_error(msg))
        }
    }

    fn subscribe_loop(&mut self, _compact: bool) -> Result<(), String> {
        let req = serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": Uuid::new_v4().to_string(),
            "token": self.token,
            "op": "live.subscribe",
        });
        let encoded = serde_json::to_vec(&req).map_err(|e| format!("encode error: {e}"))?;
        self.stream
            .write_all(&encoded)
            .and_then(|_| self.stream.write_all(b"\n"))
            .and_then(|_| self.stream.flush())
            .map_err(|e| format!("socket write failed: {e}"))?;
        let _ = self.stream.set_read_timeout(None);

        let reader = BufReader::new(&self.stream);
        let mut stdout = std::io::stdout().lock();
        for line in reader.lines() {
            let Ok(text) = line else {
                break;
            };
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if writeln!(stdout, "{trimmed}").is_err() || stdout.flush().is_err() {
                break;
            }
        }
        Ok(())
    }
}

fn find_bundled_sidecar() -> Option<PathBuf> {
    if let Some(override_bin) = std::env::var_os("DATAFORGE_SIDECAR_BIN") {
        let p = PathBuf::from(override_bin);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let exe_dir = exe.parent()?;
    let candidates = [
        exe_dir
            .parent()
            .map(|p| {
                p.join("Resources")
                    .join(SIDE_CAR_DIR)
                    .join("dist")
                    .join(SIDE_CAR_DIR)
                    .join(SIDE_CAR_EXECUTABLE)
            }),
        Some(
            exe_dir
                .join(SIDE_CAR_DIR)
                .join("dist")
                .join(SIDE_CAR_DIR)
                .join(SIDE_CAR_EXECUTABLE),
        ),
        Some(exe_dir.join("sidecar").join("dist").join(SIDE_CAR_DIR).join(SIDE_CAR_EXECUTABLE)),
    ];
    for candidate in candidates.into_iter().flatten() {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    // Check cargo target ancestor directories during local development (`cargo run`).
    for ancestor in exe_dir.ancestors().take(5) {
        let dev = ancestor
            .join("sidecar")
            .join("dist")
            .join(SIDE_CAR_DIR)
            .join(SIDE_CAR_EXECUTABLE);
        if dev.is_file() {
            return Some(dev);
        }
    }
    None
}

fn validate_headless_submission(method: &str) -> Result<(), ErrorDetail> {
    if is_studio_launch(method)
        || matches!(
            method,
            "job.submit"
                | "job.resume"
                | "job.retry"
                | "plugin.repository.install"
                | "plugin.capability.install"
        )
    {
        return Err(ErrorDetail {
            code: "DF_HEADLESS_ASYNC_UNSUPPORTED".to_owned(),
            category: "policy".to_owned(),
            message: format!("DF_HEADLESS_ASYNC_UNSUPPORTED: '{method}' requires a durable worker owner; one-shot headless execution cannot safely start this job"),
            hint: Some("Run this command through DataForge Desktop Live IPC (omit --headless and start DataForge.app).".to_owned()),
            retryable: false,
            exit_code: 2,
        });
    }
    Ok(())
}

fn run_headless_sidecar(
    method: &'static str,
    payload: &Value,
    timeout: Duration,
) -> Result<Value, String> {
    let executable = find_bundled_sidecar().ok_or_else(|| {
        "headless sidecar executable not found (set DATAFORGE_SIDECAR_BIN or run from installed DataForge.app)".to_owned()
    })?;
    run_headless_sidecar_at(&executable, method, payload, timeout)
        .map_err(|fault| format!("{}: {}", fault.0, fault.diagnostic().summary))
}

pub(super) fn run_headless_sidecar_at(
    executable: &Path,
    method: &'static str,
    payload: &Value,
    timeout: Duration,
) -> Result<Value, crate::BridgeFault> {
    validate_headless_submission(method).map_err(|_| crate::BridgeFault("DF619"))?;
    run_headless_session(
        timeout,
        Instant::now,
        |deadline| Sidecar::spawn_until(executable, deadline),
        |sidecar, deadline| sidecar.request_payload_until(method, payload, deadline),
        Sidecar::graceful_shutdown_until,
    )
}

fn run_headless_session<S>(
    timeout: Duration,
    mut now: impl FnMut() -> Instant,
    spawn: impl FnOnce(Instant) -> Result<S, crate::BridgeFault>,
    request: impl FnOnce(&mut S, Instant) -> Result<SidecarResponse, crate::BridgeFault>,
    shutdown: impl FnOnce(&mut S, Instant) -> Result<(), crate::BridgeFault>,
) -> Result<Value, crate::BridgeFault> {
    let deadline = now() + timeout;
    // The session owns the child and kills/reaps it on every early return.
    let mut sidecar = spawn(deadline)?;
    let response = request(&mut sidecar, deadline)?;
    shutdown(&mut sidecar, deadline.min(now() + crate::SHUTDOWN_TIMEOUT))?;
    match response {
        SidecarResponse::Success(value) => Ok(value),
        SidecarResponse::Diagnostic(fault, _) => Err(fault),
    }
}

fn try_launch_desktop_app() -> bool {
    let Ok(exe) = std::env::current_exe().and_then(|p| p.canonicalize()) else {
        return false;
    };
    #[cfg(target_os = "macos")]
    {
        if let Some(app_bundle) = exe
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .filter(|p| p.extension().is_some_and(|e| e == "app"))
        {
            return Command::new("open")
                .arg("-a")
                .arg(app_bundle)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .is_ok();
        }
    }
    Command::new(exe)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok()
}

pub fn default_cli_install_dir() -> Option<PathBuf> {
    default_home_dir().map(|h| h.join(".local").join("bin"))
}

pub fn cli_install_status_sync(custom_dir: Option<&Path>) -> Result<CliInstallStatus, String> {
    let target = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .map_err(|e| format!("cannot locate current executable: {e}"))?;
    let install_dir = custom_dir
        .map(PathBuf::from)
        .or_else(default_cli_install_dir)
        .ok_or_else(|| "cannot resolve ~/.local/bin directory".to_owned())?;

    let df_bin = install_dir.join(cli_launcher_name("dataforge"));
    let df_alias = install_dir.join(cli_launcher_name("dforge"));
    let dataforge_installed = link_points_to(&df_bin, &target);
    let dforge_installed = link_points_to(&df_alias, &target);

    let conflict = check_conflict(&df_bin, &target).or_else(|| check_conflict(&df_alias, &target));
    let in_path = is_dir_in_path(&install_dir);

    Ok(CliInstallStatus {
        install_dir: install_dir.display().to_string(),
        target_executable: target.display().to_string(),
        dataforge_installed,
        dforge_installed,
        in_path,
        conflict,
    })
}

pub fn cli_install_link_sync(custom_dir: Option<&Path>) -> Result<CliInstallStatus, String> {
    let target = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .map_err(|e| format!("cannot locate current executable: {e}"))?;
    let install_dir = custom_dir
        .map(PathBuf::from)
        .or_else(default_cli_install_dir)
        .ok_or_else(|| "cannot resolve ~/.local/bin directory".to_owned())?;

    fs::create_dir_all(&install_dir)
        .map_err(|e| format!("failed creating {}: {e}", install_dir.display()))?;

    for name in ["dataforge", "dforge"] {
        let link_path = install_dir.join(cli_launcher_name(name));
        if let Some(c) = check_conflict(&link_path, &target) {
            return Err(c);
        }
        create_or_replace_link(&target, &link_path)?;
    }

    cli_install_status_sync(Some(&install_dir))
}

fn cli_launcher_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.cmd")
    } else {
        name.to_owned()
    }
}

#[cfg(any(windows, test))]
fn windows_launcher(target: &Path) -> Result<String, String> {
    let path = target.to_str().ok_or("executable path is not Unicode")?;
    if path.contains(['"', '\r', '\n']) {
        return Err("invalid launcher target".to_owned());
    }
    Ok(format!(
        "@echo off\r\nsetlocal DisableDelayedExpansion\r\n\"{}\" --cli %*\r\n",
        path.replace('%', "%%")
    ))
}

fn link_points_to(link_path: &Path, target: &Path) -> bool {
    #[cfg(windows)]
    {
        if !fs::symlink_metadata(link_path).is_ok_and(|m| m.is_file() && !m.file_type().is_symlink()) {
            return false;
        }
        return windows_launcher(target).ok().is_some_and(|expected| fs::read(link_path).is_ok_and(|bytes| bytes == expected.as_bytes()));
    }
    #[cfg(not(windows))]
    {
        fs::canonicalize(link_path).is_ok_and(|resolved| resolved == target)
    }
}

fn check_conflict(link_path: &Path, target: &Path) -> Option<String> {
    let Ok(meta) = fs::symlink_metadata(link_path) else {
        return None;
    };
    if meta.file_type().is_symlink() {
        return None;
    }
    if link_points_to(link_path, target) {
        return None;
    }
    Some(format!("existing non-symlink file at {}", link_path.display()))
}

fn create_or_replace_link(target: &Path, link_path: &Path) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(link_path) {
        if meta.file_type().is_symlink() {
            fs::remove_file(link_path)
                .map_err(|e| format!("failed replacing symlink {}: {e}", link_path.display()))?;
        }
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link_path)
            .map_err(|e| format!("failed linking {}: {e}", link_path.display()))
    }
    #[cfg(windows)]
    {
        let contents = windows_launcher(target)?;
        if link_points_to(link_path, target) { return Ok(()); }
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(link_path)
            .map_err(|e| format!("failed creating launcher {}: {e}", link_path.display()))?;
        file.write_all(contents.as_bytes()).and_then(|_| file.sync_all())
            .map_err(|e| format!("failed writing launcher {}: {e}", link_path.display()))
    }
}

fn is_dir_in_path(dir: &Path) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    let target = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    std::env::split_paths(&path_var).any(|entry| {
        fs::canonicalize(&entry).unwrap_or(entry) == target
    })
}

fn handle_install_cli(args: &[String], opts: &CliGlobalOpts) -> i32 {
    let dir = flag_value(args, "--dir").map(PathBuf::from);
    match cli_install_link_sync(dir.as_deref()) {
        Ok(status) => {
            if opts.json_output || opts.compact {
                emit_json(&serde_json::to_value(&status).unwrap_or(Value::Null), opts.compact);
            } else {
                println!(
                    "Installed CLI launchers in {} -> {}\n  dataforge: {}\n  dforge: {}\n  in PATH: {}",
                    status.install_dir,
                    status.target_executable,
                    status.dataforge_installed,
                    status.dforge_installed,
                    status.in_path
                );
                if !status.in_path {
                    println!("Add to your shell profile: export PATH=\"{}:$PATH\"", status.install_dir);
                }
            }
            0
        }
        Err(msg) => {
            emit_error(opts.json_output || opts.compact, opts.compact, &msg);
            1
        }
    }
}

fn handle_completions(args: &[String]) -> i32 {
    let shell = args.first().map(String::as_str).unwrap_or("zsh");
    match shell {
        "zsh" => {
            print!("{}", zsh_completions());
            0
        }
        "bash" => {
            print!("{}", bash_completions());
            0
        }
        "fish" => {
            print!("{}", fish_completions());
            0
        }
        _ => {
            eprintln!("usage: dataforge completions <zsh|bash|fish>");
            2
        }
    }
}

pub fn zsh_completions() -> &'static str {
    r#"#compdef dataforge dforge dataforge-cli
_dataforge() {
  local -a cmds
  cmds=(
    'status:Show running DataForge Desktop live status & workspace'
    'st:Alias for status'
    'ws:Manage workspace (open, init, check)'
    'go:Focus a view in the running Desktop App'
    'ui:Inspect or control Desktop UI (state, go, split, follow, toast)'
    'gpu:Toggle GPU power live (on, off, toggle)'
    'src:Ingest local source files or URLs'
    'job:Inspect, control, and wait on background pipeline jobs'
    'ds:List, search, inspect, rename, and page datasets'
    'rev:List, inspect, accept, reject, and edit review items'
    'find:Search records in a verified dataset'
    'exp:Prepare and export verified datasets'
    'studio:Control Model Studio workflows & runs'
    'secrets:Manage workspace OS Keychain secrets (status, set, delete)'
    'eval:Run and inspect Eval Lab comparisons, exports, weights, and vectors'
    'diag:Run workspace status, doctor, verify, and safe fixes'
    'plugin:Inspect, install, trust, configure, and remove plugins'
    'rpc:Call any raw DataForge sidecar RPC method'
    'batch:Run multiple ops/RPCs in a single round-trip'
    'mcp:Run DataForge MCP stdio server or print client config'
    'watch:Stream real-time agent sync events as NDJSON'
    'schema:Print machine-readable commands and RPC schema JSON'
    'agent-brief:Print compact AI agent quick-reference'
    'install-cli:Install dataforge and dforge launchers into ~/.local/bin'
    'completions:Print shell completion script (zsh|bash|fish)'
  )
  _arguments -C \
    '--json[Structured JSON output]' \
    '-j[Structured JSON output]' \
    '--compact[Compact single-line JSON]' \
    '-c[Compact single-line JSON]' \
    '--no-follow[Do not switch Desktop UI route]' \
    '--headless[Bypass Desktop IPC and use sidecar directly]' \
    '--launch[Launch DataForge.app if not running]' \
    '--fields[Project comma-separated field paths]:fields:' \
    '--limit[Cap list/array lengths]:limit:' \
    '--max-bytes[Bound serialized JSON byte length]:bytes:' \
    '--summary[Collapse arrays into counts and 3-item previews]' \
    '--dry-run[Validate params and preview RPC without mutating]' \
    '--yes[Confirm destructive operations]' \
    '-y[Confirm destructive operations]' \
    '--wait[Poll async job/run/install to terminal state]' \
    '--interval-ms[Polling interval in milliseconds]:ms:' \
    '--timeout[Wait or execution timeout in seconds]:sec:' \
    '--ws[Workspace path]:directory:_files -/' \
    '--actor[Actor label recorded in live timeline]:name:' \
    '1: :->cmds' \
    '*::arg:->args'
  case "$state" in
    cmds)
      _describe 'command' cmds
      ;;
    args)
      case "$line[1]" in
        go)
          _values 'route' home sources jobs datasets review search export studio eval diagnostics settings
          ;;
        gpu)
          _values 'power' on off toggle
          ;;
        job|jobs)
          _values 'subcommand' ls submit status cancel resume retry wait
          ;;
        studio|s)
          _values 'subcommand' overview local colab colab-config colab-login specs cell disconnect nb pairs pairs-add pairs-del pairs-from-ds pairs-import ft extract steer compare-adapter export weights weights-edit bake vector vector-edit runs wait cancel hf-status hf-auth hf-search hf-pull hf-push ssh-config ssh-probe
          ;;
        secrets|sec)
          _values 'subcommand' status set delete
          ;;
        eval)
          _values 'subcommand' runs wait steer adapter export weights vector
          ;;
        diag|doctor)
          _values 'subcommand' status doctor verify fix
          ;;
        plugin|plugins)
          _values 'subcommand' ls dev invoke repo-inspect repo-install cap-install install-status install-wait cap-path trust enable disable rm
          ;;
        mcp)
          _values 'option' --headless --launch --workspace --actor --no-follow --max-bytes --timeout --print-config --install --help
          ;;
        completions)
          _values 'shell' zsh bash fish
          ;;
      esac
      ;;
  esac
}
compdef _dataforge dataforge dforge dataforge-cli
"#
}

pub fn bash_completions() -> &'static str {
    r#"_dataforge_complete() {
  local cur="${COMP_WORDS[COMP_CWORD]}"
  local prev="${COMP_WORDS[COMP_CWORD-1]}"
  if [[ $COMP_CWORD -eq 1 ]]; then
    COMPREPLY=( $(compgen -W "status st ws go ui gpu src job ds rev find exp studio secrets eval diag plugin rpc batch mcp watch schema agent-brief install-cli completions --json --compact --fields --limit --max-bytes --summary --dry-run --yes --wait --interval-ms --timeout --ws --actor --no-follow --headless --launch" -- "$cur") )
    return 0
  fi
  case "$prev" in
    go|split)
      COMPREPLY=( $(compgen -W "home sources jobs datasets review search export studio eval diagnostics settings" -- "$cur") )
      ;;
    gpu)
      COMPREPLY=( $(compgen -W "on off toggle" -- "$cur") )
      ;;
    job|jobs)
      COMPREPLY=( $(compgen -W "ls submit status cancel resume retry wait" -- "$cur") )
      ;;
    studio|s)
      COMPREPLY=( $(compgen -W "overview local colab colab-config colab-login specs cell disconnect nb pairs pairs-add pairs-del pairs-from-ds pairs-import ft extract steer compare-adapter export weights weights-edit bake vector vector-edit runs wait cancel hf-status hf-auth hf-search hf-pull hf-push ssh-config ssh-probe" -- "$cur") )
      ;;
    secrets|sec)
      COMPREPLY=( $(compgen -W "status set delete" -- "$cur") )
      ;;
    eval)
      COMPREPLY=( $(compgen -W "runs wait steer adapter export weights vector" -- "$cur") )
      ;;
    diag|doctor)
      COMPREPLY=( $(compgen -W "status doctor verify fix" -- "$cur") )
      ;;
    plugin|plugins)
      COMPREPLY=( $(compgen -W "ls dev invoke repo-inspect repo-install cap-install install-status install-wait cap-path trust enable disable rm" -- "$cur") )
      ;;
    mcp)
      COMPREPLY=( $(compgen -W "--headless --launch --workspace --actor --no-follow --max-bytes --timeout --print-config --install --help" -- "$cur") )
      ;;
    --print-config)
      COMPREPLY=( $(compgen -W "claude cursor vscode antigravity codex" -- "$cur") )
      ;;
    --install)
      COMPREPLY=( $(compgen -W "all antigravity claude_code claude_desktop cursor codex vscode" -- "$cur") )
      ;;
    completions)
      COMPREPLY=( $(compgen -W "zsh bash fish" -- "$cur") )
      ;;
  esac
}
complete -F _dataforge_complete dataforge dforge dataforge-cli
"#
}

pub fn fish_completions() -> &'static str {
    r#"set -l df_cmds status st ws go ui gpu src job ds rev find exp studio secrets eval diag plugin rpc batch mcp watch schema agent-brief install-cli completions
for bin in dataforge dforge dataforge-cli
  complete -c $bin -f -n "not __fish_seen_subcommand_from $df_cmds" -a "$df_cmds"
  complete -c $bin -f -n "__fish_seen_subcommand_from go" -a "home sources jobs datasets review search export studio eval diagnostics settings"
  complete -c $bin -f -n "__fish_seen_subcommand_from gpu" -a "on off toggle"
  complete -c $bin -f -n "__fish_seen_subcommand_from job jobs" -a "ls submit status cancel resume retry wait"
  complete -c $bin -f -n "__fish_seen_subcommand_from studio s" -a "overview local colab colab-config colab-login specs cell disconnect nb pairs pairs-add pairs-del pairs-from-ds pairs-import ft extract steer compare-adapter export weights weights-edit bake vector vector-edit runs wait cancel hf-status hf-auth hf-search hf-pull hf-push ssh-config ssh-probe"
  complete -c $bin -f -n "__fish_seen_subcommand_from secrets sec" -a "status set delete"
  complete -c $bin -f -n "__fish_seen_subcommand_from eval" -a "runs wait steer adapter export weights vector"
  complete -c $bin -f -n "__fish_seen_subcommand_from diag doctor" -a "status doctor verify fix"
  complete -c $bin -f -n "__fish_seen_subcommand_from plugin plugins" -a "ls dev invoke repo-inspect repo-install cap-install install-status install-wait cap-path trust enable disable rm"
  complete -c $bin -f -n "__fish_seen_subcommand_from mcp" -a "--headless --launch --workspace --actor --no-follow --max-bytes --timeout --print-config --install --help"
  complete -c $bin -f -n "__fish_seen_subcommand_from completions" -a "zsh bash fish"
end
"#
}

fn parse_json_arg(raw: Option<&str>) -> Result<Value, String> {
    let Some(s) = raw else {
        return Ok(Value::Object(Map::new()));
    };
    let text = if s == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed reading stdin JSON: {e}"))?;
        buf
    } else {
        s.to_owned()
    };
    let val = parse_request_json(text.trim()).map_err(|err| {
        if err.is_data() {
            DUPLICATE_JSON_KEY.to_owned()
        } else {
            format!("invalid JSON payload: {err}")
        }
    })?;
    if !val.is_object() {
        return Err("JSON payload must be an object".to_owned());
    }
    Ok(val)
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{flag}=")) {
            return Some(rest.to_owned());
        }
        i += 1;
    }
    None
}

pub(crate) fn resolve_abs_path_str(raw: &str) -> String {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.display().to_string();
    }
    let Ok(cwd) = std::env::current_dir() else {
        return raw.to_owned();
    };
    let mut clean = PathBuf::new();
    for comp in cwd.join(p).components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if matches!(
                    clean.components().next_back(),
                    Some(std::path::Component::Normal(_))
                ) {
                    clean.pop();
                }
            }
            other => clean.push(other),
        }
    }
    clean.display().to_string()
}

fn summarize_preview_item(item: &Value) -> Value {
    match item {
        Value::Object(map) => {
            let mut out = Map::new();
            for key in [
                "id",
                "manifest_artifact_id",
                "review_id",
                "job_id",
                "run_id",
                "vector_id",
                "pair_id",
                "plugin_id",
                "method",
                "display_name",
                "name",
                "trait",
                "state",
                "title",
            ] {
                if let Some(v) = map.get(key) {
                    if !v.is_null() && v != "" {
                        out.insert(key.to_owned(), v.clone());
                    }
                }
            }
            if out.is_empty() {
                for (k, v) in map.iter().take(3) {
                    if !v.is_object() && !v.is_array() {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
            Value::Object(out)
        }
        _ => item.clone(),
    }
}

fn summarize_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                match v {
                    Value::Array(arr) => {
                        out.insert(format!("{k}Count"), Value::Number((arr.len() as u64).into()));
                        let preview: Vec<Value> = arr.iter().take(3).map(summarize_preview_item).collect();
                        out.insert(format!("{k}Preview"), Value::Array(preview));
                    }
                    Value::Object(sub) => {
                        let mut sub_out = Map::new();
                        for (sk, sv) in sub {
                            match sv {
                                Value::Array(arr) => {
                                    sub_out.insert(
                                        format!("{sk}Count"),
                                        Value::Number((arr.len() as u64).into()),
                                    );
                                }
                                Value::Object(_) => {
                                    sub_out.insert(sk.clone(), Value::String("{...}".to_owned()));
                                }
                                _ => {
                                    sub_out.insert(sk.clone(), sv.clone());
                                }
                            }
                        }
                        out.insert(k.clone(), Value::Object(sub_out));
                    }
                    _ => {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            let preview: Vec<Value> = arr.iter().take(3).map(summarize_preview_item).collect();
            serde_json::json!({
                "count": arr.len(),
                "preview": preview,
            })
        }
        _ => val.clone(),
    }
}

fn apply_limit_to_value(val: &Value, lim: usize) -> Value {
    match val {
        Value::Array(arr) => Value::Array(arr.iter().take(lim).cloned().collect()),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len() + 1);
            let mut truncated = Map::new();
            for (k, v) in map {
                if let Value::Array(arr) = v {
                    if arr.len() > lim {
                        truncated.insert(
                            k.clone(),
                            serde_json::json!({ "shown": lim, "total": arr.len() }),
                        );
                        out.insert(k.clone(), Value::Array(arr.iter().take(lim).cloned().collect()));
                        continue;
                    }
                }
                out.insert(k.clone(), v.clone());
            }
            if !truncated.is_empty() {
                out.insert("_truncated".to_owned(), Value::Object(truncated));
            }
            Value::Object(out)
        }
        _ => val.clone(),
    }
}

fn merge_projected_value(target: &mut Value, addition: Value) {
    match (target, addition) {
        (Value::Object(dst), Value::Object(src)) => {
            for (k, v) in src {
                if let Some(existing) = dst.get_mut(&k) {
                    merge_projected_value(existing, v);
                } else {
                    dst.insert(k, v);
                }
            }
        }
        (Value::Array(dst), Value::Array(src)) => {
            for (i, item) in src.into_iter().enumerate() {
                if let Some(existing) = dst.get_mut(i) {
                    merge_projected_value(existing, item);
                } else {
                    dst.push(item);
                }
            }
        }
        (dst, src) => *dst = src,
    }
}

fn project_path(val: &Value, segs: &[&str]) -> Option<Value> {
    if segs.is_empty() {
        return Some(val.clone());
    }
    match val {
        Value::Array(arr) => {
            let projected: Vec<Value> = arr
                .iter()
                .map(|item| project_path(item, segs).unwrap_or(Value::Null))
                .collect();
            Some(Value::Array(projected))
        }
        Value::Object(map) => {
            let key = segs[0];
            let child = map.get(key)?;
            let projected_child = project_path(child, &segs[1..])?;
            let mut out = Map::new();
            out.insert(key.to_owned(), projected_child);
            Some(Value::Object(out))
        }
        _ => None,
    }
}

fn apply_fields_projection(val: &Value, fields: &[String]) -> Value {
    let mut acc = match val {
        Value::Array(_) => Value::Array(Vec::new()),
        Value::Object(_) => Value::Object(Map::new()),
        _ => return val.clone(),
    };
    for spec in fields {
        let segs: Vec<&str> = spec.split('.').map(str::trim).filter(|s| !s.is_empty()).collect();
        if let Some(fragment) = project_path(val, &segs) {
            merge_projected_value(&mut acc, fragment);
        }
    }
    acc
}

fn utf8_prefix_str(s: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn bound_value_to_max_bytes(val: Cow<'_, Value>, max_b: usize) -> Cow<'_, Value> {
    let rendered = serde_json::to_string(val.as_ref()).unwrap_or_else(|_| "null".to_owned());
    let orig_len = rendered.len();
    if orig_len <= max_b {
        return val;
    }

    let make_envelope = |prefix_cap: usize| -> Value {
        let preview = utf8_prefix_str(&rendered, prefix_cap);
        serde_json::json!({
            "_truncated": true,
            "_originalBytes": orig_len,
            "_maxBytes": max_b,
            "_hint": "Narrow output with --fields, --limit, or --summary.",
            "preview": preview,
        })
    };

    let empty_env = make_envelope(0);
    if serde_json::to_string(&empty_env).map(|s| s.len()).unwrap_or(usize::MAX) > max_b {
        return Cow::Owned(serde_json::json!({
            "_truncated": true,
            "_originalBytes": orig_len,
            "_maxBytes": max_b,
        }));
    }

    let mut lo = 0_usize;
    let mut hi = orig_len.min(max_b);
    let mut best = empty_env;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let candidate = make_envelope(mid);
        let size = serde_json::to_string(&candidate).map(|s| s.len()).unwrap_or(usize::MAX);
        if size <= max_b {
            best = candidate;
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    Cow::Owned(best)
}

fn apply_output_filters<'a>(val: &'a Value, opts: &CliGlobalOpts) -> Cow<'a, Value> {
    let mut cur = if opts.summary {
        Cow::Owned(summarize_value(val))
    } else {
        Cow::Borrowed(val)
    };

    if let Some(lim) = opts.limit {
        cur = Cow::Owned(apply_limit_to_value(&cur, lim));
    }

    if !opts.fields.is_empty() {
        cur = Cow::Owned(apply_fields_projection(&cur, &opts.fields));
    }

    if let Some(max_b) = opts.max_bytes {
        cur = bound_value_to_max_bytes(cur, max_b);
    }

    cur
}

pub(crate) fn emit_value(opts: &CliGlobalOpts, val: &Value) {
    let filtered = apply_output_filters(val, opts);
    if opts.compact {
        emit_json(&filtered, true);
    } else if let Some(max_b) = opts.max_bytes {
        let pretty = serde_json::to_string_pretty(&filtered).unwrap_or_else(|_| "null".to_owned());
        if pretty.len() <= max_b {
            println!("{pretty}");
        } else {
            emit_json(&filtered, true);
        }
    } else if opts.json_output {
        emit_json(&filtered, false);
    } else {
        // Clean human-readable formatting with compact JSON fallback
        emit_json(&filtered, false);
    }
}

fn emit_json(val: &Value, compact: bool) {
    let text = if compact {
        serde_json::to_string(val)
    } else {
        serde_json::to_string_pretty(val)
    }
    .unwrap_or_else(|_| "null".to_owned());
    println!("{text}");
}

pub(crate) fn emit_error_detail(json_mode: bool, compact: bool, detail: &ErrorDetail) {
    if json_mode {
        emit_json(
            &serde_json::json!({
                "ok": false,
                "error": detail.message,
                "errorDetail": detail,
            }),
            compact,
        );
    } else {
        eprintln!("error [{}]: {}", detail.code, detail.message);
        if let Some(ref hint) = detail.hint {
            eprintln!("hint: {hint}");
        }
    }
}

fn emit_error(json_mode: bool, compact: bool, message: &str) {
    let detail = classify_error(message);
    emit_error_detail(json_mode, compact, &detail);
}

pub fn agent_brief_text() -> &'static str {
    "DataForge Pure-CLI Agent v2 (dataforge.live.v1)
- Prefer: `dforge -c <cmd>` for single-line compact JSON across RPC methods (`studio`, `secrets`, `eval`, `plugin`, `diag`, `job`, `ds`, `rev`).
- Inspect 1 method schema before guessing payload: `dforge -c schema <method|ns>` (use `schema` for index).
- Shrink LLM context: `--fields a,b.c`, `--limit N`, `--max-bytes N`, `--summary`.
- Async wait: `job wait <id>`, `studio wait <run_id>`, `plugin install-wait <id>`, or `--wait [--interval-ms N] [--timeout S]`.
- Safety guardrails: preview mutations with `--dry-run`; destructive/owner-confirmed ops (`plugin.remove`, `plugin.developer_mode.set`, `plugin.repository.install`, `plugin.capability.install`, `plugin.trust_revision`, `studio.weights.stream_bake`, `studio.colab.disconnect`, `studio.pairs.delete`, `studio.hf.push`, `diagnostics.fix_safe`) require `--yes` (`-y`).
- Pipeline chaining: `dforge -c batch --stop-on-error` supports `$steps[i].result.<path>` (or `$steps[i].<field>`).
- Exit codes: 0=ok, 1=backend, 2=validation/usage, 3=workspace/missing, 4=auth/ipc-offline, 5=timeout/cancel, 10=confirm-required."
}

pub fn help_text() -> String {
    format!(
        "DataForge Fast Synchronized CLI ({LIVE_PROTOCOL})

USAGE:
  dataforge [GLOBAL FLAGS] <COMMAND> ...
  dforge    [GLOBAL FLAGS] <COMMAND> ...   (collision-free short binary)

GLOBAL FLAGS:
  -j, --json            Emit JSON output
  -c, --compact         Emit single-line compact JSON (optimal for AI agents)
  -w, --ws <DIR>        Workspace override path
      --no-follow       Keep Desktop UI on current route during RPC
      --actor <NAME>    Tag live timeline events (default: $DATAFORGE_ACTOR or agent)
      --launch          Launch DataForge.app if not already running
      --headless        Bypass Desktop Live IPC and run bundled sidecar directly
      --fields <A,B>    Project comma-separated dot paths in JSON output
      --limit <N>       Cap list/array lengths in queries & output (N >= 1)
      --max-bytes <N>   Bound serialized JSON output size (N >= 64)
      --summary         Collapse arrays into counts and 3-item previews
      --dry-run         Validate params and preview RPC without mutating state
  -y, --yes             Confirm destructive operations explicitly
      --wait            Poll async job/run/install until terminal state (NDJSON ticks on stderr)
                        Use individual RPCs when waiting for launches.
      --interval-ms <N> Wait polling interval in milliseconds (default: 1500, >= 10)
      --timeout <S>     Wait timeout seconds (or `studio cell` timeout_s)

LIVE SYNC & UI CONTROL:
  status | st           Show active workspace, route, split view, backend, and recent events
  ws open|init|check    Switch, create, or verify workspace across CLI & Desktop App
  go <ROUTE> [--query k=v] [--split <ROUTE|off>]
  ui state | split <ROUTE|off> | follow <on|off> | toast <TITLE>
  gpu <on|off|toggle> [--target <KEY>]
  watch | w             Stream real-time Desktop + Agent events as NDJSON
  schema [M|NS] [--full] Print the RPC method index or detailed params and examples
  agent-brief           Print compact AI agent quick-reference (~350 tokens)

DATA, STUDIO, EVAL & PLUGIN SHORTCUTS:
  src ingest <FILE> | url-inspect <URL> | url-ingest <URL> | profiles [EXT]
  job ls | submit <MAT_ID> <PROFILE> | status|cancel|resume|retry|wait <JOB_ID>
  ds ls | search <Q> | get <ID> | rename <ID> <NAME> | page <ID> [--split train]
  rev ls [--state OPEN] | get <ID> | accept <ID> <VER> | reject <ID> <VER> | edit <ID> <VER> <TEXT>
  find <MANIFEST_ID> <HASH> <QUERY>
  exp prepare <ID> <HASH> | run <ID> <HASH> <DEST_DIR>
  studio|s overview|local|colab|colab-config|colab-login|specs|cell|disconnect|nb|pairs|pairs-add|pairs-del|pairs-from-ds|pairs-import|ft|extract|steer|compare-adapter|export|weights|weights-edit|bake|vector|vector-edit|runs|wait|cancel|hf-status|hf-auth|hf-search|hf-pull|hf-push|ssh-config|ssh-probe
  secrets|sec status [--slot S] | set <SLOT> (--stdin|--value-file F) | delete <SLOT>
  eval runs|wait|steer|adapter|export|weights|vector
  diag status | doctor | verify <run|artifact> <ID> | fix --confirm PHRASE --expected N
  plugin ls|dev|invoke|repo-inspect|repo-install|cap-install|install-status|install-wait|cap-path|trust|enable|disable|rm
  rpc <METHOD> [JSON|-] Execute a sidecar method directly
  batch | b [--file F]  Execute multiple ops/RPCs in 1 round-trip (JSON array or NDJSON)
  mcp [--headless] [--launch] [--workspace PATH] [--print-config] [--install [CLIENT|all]]
                        Run DataForge MCP server over stdio, print config, or auto-register clients
  install-cli           Create dataforge & dforge launchers in ~/.local/bin
  completions <SHELL>   Print zsh | bash | fish completions"
    )
}

fn print_help() {
    println!("{}", help_text());
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CliCommandRunResult {
    pub ok: bool,
    pub command: String,
    pub exit_code: i32,
    pub mode: String,
    pub method: String,
    pub duration_ms: u64,
    pub output: String,
    pub data: Value,
}

pub fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut has_token = false;

    for ch in input.chars() {
        if escaped {
            match ch {
                'n' if in_double => current.push('\n'),
                't' if in_double => current.push('\t'),
                _ => current.push(ch),
            }
            escaped = false;
            has_token = true;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            has_token = true;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            } else {
                current.push(ch);
            }
            has_token = true;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                has_token = true;
            }
            '\'' => {
                in_single = true;
                has_token = true;
            }
            '"' => {
                in_double = true;
                has_token = true;
            }
            c if c.is_whitespace() => {
                if has_token {
                    words.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            c => {
                current.push(c);
                has_token = true;
            }
        }
    }

    if escaped || in_single || in_double {
        return Err("unterminated quote or escape sequence in command".to_owned());
    }
    if has_token {
        words.push(current);
    }
    Ok(words)
}

fn format_embedded_json(val: &Value, compact: bool) -> String {
    if compact {
        serde_json::to_string(val)
    } else {
        serde_json::to_string_pretty(val)
    }
    .unwrap_or_else(|_| "null".to_owned())
}

fn extract_reply_exit_code(reply: &Value) -> i32 {
    reply
        .get("errorDetail")
        .and_then(|d| d.get("exitCode"))
        .and_then(Value::as_i64)
        .map(|c| c as i32)
        .unwrap_or(1)
}

fn execute_wait_embedded(
    kind: WaitKind,
    id: &str,
    opts: &CliGlobalOpts,
    actor: &str,
    live: &LiveState,
    target: &RpcTarget<'_>,
    start: Instant,
    trimmed_cmd: &str,
) -> CliCommandRunResult {
    let timeout_secs = opts.timeout_s.unwrap_or(120);
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);

    loop {
        let (poll_method, poll_payload) = wait_poll_request(kind, id, opts.workspace.as_deref());
        let wrapped = serde_json::json!({
            "method": poll_method,
            "payload": poll_payload,
            "follow": false,
            "actor": actor,
        });
        let reply = dispatch_live_op_inprocess("live.rpc", &wrapped, live, target);
        if reply.get("ok").and_then(Value::as_bool) != Some(true) {
            let code = extract_reply_exit_code(&reply);
            let output = reply
                .get("error")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| format_embedded_json(&reply, true));
            return CliCommandRunResult {
                ok: false,
                command: trimmed_cmd.to_owned(),
                exit_code: code,
                mode: "single".to_owned(),
                method: poll_method.to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output,
                data: reply,
            };
        }
        let resp_val = reply.get("result").cloned().unwrap_or(Value::Null);
        match evaluate_wait_poll(kind, id, &resp_val) {
            Ok((WaitOutcome::Done { exit_code, .. }, item_val)) => {
                let filtered = apply_output_filters(&item_val, opts);
                let output = format_embedded_json(&filtered, opts.compact);
                return CliCommandRunResult {
                    ok: exit_code == 0,
                    command: trimmed_cmd.to_owned(),
                    exit_code,
                    mode: "single".to_owned(),
                    method: poll_method.to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output,
                    data: filtered.into_owned(),
                };
            }
            Ok((WaitOutcome::Pending(status), _)) => {
                let now = Instant::now();
                if now >= deadline {
                    let detail = ErrorDetail {
                        code: "DF_WAIT_TIMEOUT".to_owned(),
                        category: "timeout".to_owned(),
                        message: format!(
                            "DF_WAIT_TIMEOUT: timed out after {}s waiting for {} '{}' (last status: {})",
                            timeout_secs,
                            kind.as_str(),
                            id,
                            status
                        ),
                        hint: Some("Increase --timeout or inspect current status before retrying.".to_owned()),
                        retryable: true,
                        exit_code: 5,
                    };
                    let err_json = serde_json::json!({
                        "ok": false,
                        "error": detail.message,
                        "errorDetail": detail,
                    });
                    return CliCommandRunResult {
                        ok: false,
                        command: trimmed_cmd.to_owned(),
                        exit_code: 5,
                        mode: "single".to_owned(),
                        method: poll_method.to_owned(),
                        duration_ms: start.elapsed().as_millis() as u64,
                        output: err_json
                            .get("error")
                            .and_then(Value::as_str)
                            .unwrap_or("wait timed out")
                            .to_owned(),
                        data: err_json,
                    };
                }
                let remaining = deadline.saturating_duration_since(now);
                thread::sleep(Duration::from_millis(opts.interval_ms).min(remaining));
            }
            Err(detail) => {
                let exit_code = detail.exit_code;
                let msg = detail.message.clone();
                let err_json = serde_json::json!({
                    "ok": false,
                    "error": detail.message,
                    "errorDetail": detail,
                });
                return CliCommandRunResult {
                    ok: false,
                    command: trimmed_cmd.to_owned(),
                    exit_code,
                    mode: "single".to_owned(),
                    method: poll_method.to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: msg,
                    data: err_json,
                };
            }
        }
    }
}

fn embedded_wait_error(
    method: &str,
    detail: ErrorDetail,
    start: Instant,
    command: &str,
) -> CliCommandRunResult {
    let data = serde_json::json!({ "ok": false, "error": detail.message, "errorDetail": detail });
    CliCommandRunResult {
        ok: false,
        command: command.to_owned(),
        exit_code: detail.exit_code,
        mode: "single".to_owned(),
        method: method.to_owned(),
        duration_ms: start.elapsed().as_millis() as u64,
        output: detail.message,
        data,
    }
}

fn maybe_complete_embedded_rpc_wait(
    method: &str,
    rpc_payload: &Value,
    reply: &Value,
    opts: &CliGlobalOpts,
    actor: &str,
    live: &LiveState,
    target: &RpcTarget<'_>,
    start: Instant,
    trimmed_cmd: &str,
) -> Option<CliCommandRunResult> {
    if reply.get("ok").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    let result = reply.get("result").unwrap_or(&Value::Null);
    let (kind, id) = match launch_wait_action(opts, method, result) {
        Ok(Some(LaunchWait::Poll(kind, id))) => (kind, id),
        Ok(Some(LaunchWait::Complete(exit_code))) => {
            let filtered = apply_output_filters(result, opts);
            return Some(CliCommandRunResult {
                ok: exit_code == 0,
                command: trimmed_cmd.to_owned(),
                exit_code,
                mode: "single".to_owned(),
                method: method.to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: format_embedded_json(&filtered, opts.compact),
                data: filtered.into_owned(),
            });
        }
        Ok(None) => return None,
        Err(detail) => return Some(embedded_wait_error(method, detail, start, trimmed_cmd)),
    };
    let mut wait_opts = opts.clone();
    wait_opts.workspace = rpc_payload
        .get("workspace")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or(wait_opts.workspace);
    Some(execute_wait_embedded(
        kind,
        &id,
        &wait_opts,
        actor,
        live,
        target,
        start,
        trimmed_cmd,
    ))
}

fn run_embedded_single(
    raw_cmd: &str,
    default_actor: &str,
    default_follow: bool,
    live: &LiveState,
    target: &RpcTarget<'_>,
) -> CliCommandRunResult {
    let start = Instant::now();
    let trimmed = raw_cmd.trim();
    if trimmed.is_empty() {
        return CliCommandRunResult {
            ok: false,
            command: String::new(),
            exit_code: 2,
            mode: "single".to_owned(),
            method: String::new(),
            duration_ms: 0,
            output: "Enter a DataForge CLI command (type `help` for commands).".to_owned(),
            data: Value::Null,
        };
    }

    let tokens = match split_shell_words(trimmed) {
        Ok(v) => v,
        Err(err) => {
            return CliCommandRunResult {
                ok: false,
                command: trimmed.to_owned(),
                exit_code: 2,
                mode: "single".to_owned(),
                method: "parse".to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: err,
                data: Value::Null,
            };
        }
    };

    let sliced: &[String] = if matches!(
        tokens.first().map(String::as_str),
        Some("dforge" | "dataforge" | "df")
    ) {
        &tokens[1..]
    } else {
        &tokens
    };

    let (opts, rest) = match parse_global_opts(sliced) {
        Ok(v) => v,
        Err(err) => {
            let detail = classify_error(&err);
            return CliCommandRunResult {
                ok: false,
                command: trimmed.to_owned(),
                exit_code: detail.exit_code,
                mode: "single".to_owned(),
                method: "parse".to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: err,
                data: Value::Null,
            };
        }
    };

    if rest.is_empty() {
        return CliCommandRunResult {
            ok: true,
            command: trimmed.to_owned(),
            exit_code: 0,
            mode: "single".to_owned(),
            method: "help".to_owned(),
            duration_ms: start.elapsed().as_millis() as u64,
            output: help_text(),
            data: Value::Null,
        };
    }

    let cmd = rest[0].as_str();
    let args = &rest[1..];
    let actor = if sliced.iter().any(|t| t == "--actor") {
        opts.actor.clone()
    } else {
        default_actor.to_owned()
    };
    let effective_follow = default_follow && !opts.no_follow;

    let (method_label, reply) = match cmd {
        "help" | "-h" | "--help" => {
            return CliCommandRunResult {
                ok: true,
                command: trimmed.to_owned(),
                exit_code: 0,
                mode: "single".to_owned(),
                method: "help".to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: help_text(),
                data: Value::Null,
            };
        }
        "version" | "-V" | "--version" => {
            let ver = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "protocol": LIVE_PROTOCOL,
                "capabilities": LIVE_CAPABILITIES,
            });
            let filtered = apply_output_filters(&ver, &opts);
            return CliCommandRunResult {
                ok: true,
                command: trimmed.to_owned(),
                exit_code: 0,
                mode: "single".to_owned(),
                method: "version".to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: if opts.json_output || opts.compact {
                    format_embedded_json(&filtered, opts.compact)
                } else {
                    format!("dataforge {} ({})", env!("CARGO_PKG_VERSION"), LIVE_PROTOCOL)
                },
                data: filtered.into_owned(),
            };
        }
        "agent-brief" => {
            if opts.json_output || opts.compact {
                let val = serde_json::json!({
                    "ok": true,
                    "protocol": LIVE_PROTOCOL,
                    "capabilities": LIVE_CAPABILITIES,
                    "brief": agent_brief_text(),
                    "exitCodes": {
                        "0": "ok",
                        "1": "backend_error",
                        "2": "validation_or_usage",
                        "3": "workspace_or_state",
                        "4": "auth_or_ipc_offline",
                        "5": "timeout_or_cancelled",
                        "10": "confirmation_required",
                    },
                });
                let filtered = apply_output_filters(&val, &opts);
                return CliCommandRunResult {
                    ok: true,
                    command: trimmed.to_owned(),
                    exit_code: 0,
                    mode: "single".to_owned(),
                    method: "agent-brief".to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: format_embedded_json(&filtered, opts.compact),
                    data: filtered.into_owned(),
                };
            }
            return CliCommandRunResult {
                ok: true,
                command: trimmed.to_owned(),
                exit_code: 0,
                mode: "single".to_owned(),
                method: "agent-brief".to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: agent_brief_text().to_owned(),
                data: Value::Null,
            };
        }
        "schema" => {
            let full = args.iter().any(|a| a == "--full");
            let filter = args.iter().find(|a| !a.starts_with('-')).cloned();
            let mut p = Map::new();
            if let Some(f) = filter {
                p.insert("filter".to_owned(), Value::String(f));
            }
            if full {
                p.insert("includeParams".to_owned(), Value::Bool(true));
            }
            (
                "live.schema".to_owned(),
                dispatch_live_op_inprocess("live.schema", &Value::Object(p), live, target),
            )
        }
        "completions" => {
            let shell = args.first().map(String::as_str).unwrap_or("zsh");
            let script = match shell {
                "zsh" => zsh_completions(),
                "bash" => bash_completions(),
                "fish" => fish_completions(),
                other => {
                    return CliCommandRunResult {
                        ok: false,
                        command: trimmed.to_owned(),
                        exit_code: 2,
                        mode: "single".to_owned(),
                        method: "completions".to_owned(),
                        duration_ms: start.elapsed().as_millis() as u64,
                        output: format!("unknown shell '{other}' (expected zsh, bash, or fish)"),
                        data: Value::Null,
                    };
                }
            };
            return CliCommandRunResult {
                ok: true,
                command: trimmed.to_owned(),
                exit_code: 0,
                mode: "single".to_owned(),
                method: "completions".to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: script.to_owned(),
                data: Value::Null,
            };
        }
        "watch" | "w" | "install-cli" => {
            return CliCommandRunResult {
                ok: false,
                command: trimmed.to_owned(),
                exit_code: 2,
                mode: "single".to_owned(),
                method: cmd.to_owned(),
                duration_ms: start.elapsed().as_millis() as u64,
                output: format!(
                    "`{cmd}` is not supported in Single terminal line mode (use Settings or an external shell)."
                ),
                data: Value::Null,
            };
        }
        "batch" | "b" => {
            if opts.wait {
                return embedded_wait_error("live.batch", unsupported_wait("batch"), start, trimmed);
            }
            if args.iter().any(|a| a == "--file" || a == "-") {
                return CliCommandRunResult {
                    ok: false,
                    command: trimmed.to_owned(),
                    exit_code: 2,
                    mode: "single".to_owned(),
                    method: "live.batch".to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: "`--file` and stdin (`-`) are not available in Single terminal line mode; pass inline JSON ops or switch to Batch mode.".to_owned(),
                    data: Value::Null,
                };
            }
            let stop_on_error = args.iter().any(|a| a == "--stop-on-error");
            let Some(raw_batch) = args.iter().find(|a| *a != "--stop-on-error" && !a.starts_with('-')) else {
                return CliCommandRunResult {
                    ok: false,
                    command: trimmed.to_owned(),
                    exit_code: 2,
                    mode: "single".to_owned(),
                    method: "live.batch".to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: "usage: batch [--stop-on-error] '<JSON_ARRAY_OR_NDJSON>'".to_owned(),
                    data: Value::Null,
                };
            };
            let ops = match parse_batch_ops(raw_batch) {
                Ok(v) => v,
                Err(err) => {
                    return CliCommandRunResult {
                        ok: false,
                        command: trimmed.to_owned(),
                        exit_code: 2,
                        mode: "single".to_owned(),
                        method: "live.batch".to_owned(),
                        duration_ms: start.elapsed().as_millis() as u64,
                        output: err,
                        data: Value::Null,
                    };
                }
            };
            let mut batch_payload = serde_json::json!({
                "ops": ops,
                "stopOnError": stop_on_error,
                "dryRun": opts.dry_run,
                "confirm": opts.yes,
                "actor": actor,
            });
            if let Some(ws) = opts.workspace.as_deref() {
                batch_payload["workspace"] = Value::String(ws.to_owned());
            }
            (
                "live.batch".to_owned(),
                dispatch_live_op_inprocess("live.batch", &batch_payload, live, target),
            )
        }
        "rpc" => {
            let Some(method) = args.first().map(String::as_str) else {
                return CliCommandRunResult {
                    ok: false,
                    command: trimmed.to_owned(),
                    exit_code: 2,
                    mode: "single".to_owned(),
                    method: "rpc".to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: "usage: rpc <METHOD> [JSON_OBJECT]".to_owned(),
                    data: Value::Null,
                };
            };
            if args.get(1).map(String::as_str) == Some("-") {
                return CliCommandRunResult {
                    ok: false,
                    command: trimmed.to_owned(),
                    exit_code: 2,
                    mode: "single".to_owned(),
                    method: method.to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: "stdin ('-') is not available in the embedded terminal; pass inline JSON instead.".to_owned(),
                    data: Value::Null,
                };
            }
            let mut rpc_payload = match parse_json_arg(args.get(1).map(String::as_str)) {
                Ok(v) => v,
                Err(err) => {
                    return CliCommandRunResult {
                        ok: false,
                        command: trimmed.to_owned(),
                        exit_code: 2,
                        mode: "single".to_owned(),
                        method: method.to_owned(),
                        duration_ms: start.elapsed().as_millis() as u64,
                        output: err,
                        data: Value::Null,
                    };
                }
            };
            maybe_inject_workspace(method, &mut rpc_payload, opts.workspace.as_deref());
            let wrapped = serde_json::json!({
                "method": method,
                "payload": rpc_payload,
                "follow": effective_follow,
                "dryRun": opts.dry_run,
                "confirm": opts.yes,
                "actor": actor,
            });
            let reply = dispatch_live_op_inprocess("live.rpc", &wrapped, live, target);
            if let Some(done) = maybe_complete_embedded_rpc_wait(
                method,
                &rpc_payload,
                &reply,
                &opts,
                &actor,
                live,
                target,
                start,
                trimmed,
            ) {
                return done;
            }
            (method.to_owned(), reply)
        }
        _ => match build_command_dispatch(cmd, args, &opts) {
            Ok(DispatchPlan::LiveOp { op, mut payload }) => {
                if opts.wait && !opts.dry_run {
                    return embedded_wait_error(&op, unsupported_wait(&op), start, trimmed);
                }
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("actor".to_owned(), Value::String(actor.clone()));
                    if op == "live.ui.navigate" {
                        obj.insert("follow".to_owned(), Value::Bool(effective_follow));
                    }
                }
                (op.clone(), dispatch_live_op_inprocess(&op, &payload, live, target))
            }
            Ok(DispatchPlan::Rpc { method, payload }) => {
                let wrapped = serde_json::json!({
                    "method": method,
                    "payload": payload,
                    "follow": effective_follow,
                    "dryRun": opts.dry_run,
                    "confirm": opts.yes,
                    "actor": actor,
                });
                let reply = dispatch_live_op_inprocess("live.rpc", &wrapped, live, target);
                if let Some(done) = maybe_complete_embedded_rpc_wait(
                    &method,
                    &payload,
                    &reply,
                    &opts,
                    &actor,
                    live,
                    target,
                    start,
                    trimmed,
                ) {
                    return done;
                }
                (method, reply)
            }
            Ok(DispatchPlan::Wait { kind, id }) => {
                return execute_wait_embedded(
                    kind,
                    &id,
                    &opts,
                    &actor,
                    live,
                    target,
                    start,
                    trimmed,
                );
            }
            Ok(DispatchPlan::SidecarCli { args }) => {
                return crate::cli_sidecar_passthrough::execute_sidecar_cli_captured(
                    &args, start, trimmed,
                );
            }
            Ok(DispatchPlan::LocalServeStatus) => (
                "live.local_serve.status".to_owned(),
                dispatch_live_op_inprocess(
                    "live.local_serve.status",
                    &serde_json::json!({}),
                    live,
                    target,
                ),
            ),
            Err(err) => {
                return CliCommandRunResult {
                    ok: false,
                    command: trimmed.to_owned(),
                    exit_code: 2,
                    mode: "single".to_owned(),
                    method: cmd.to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: err,
                    data: Value::Null,
                };
            }
        },
    };

    let raw_ok = reply.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let raw_data = if raw_ok {
        reply.get("result").cloned().unwrap_or(Value::Null)
    } else {
        reply.clone()
    };
    let batch_failed = raw_ok
        && method_label == "live.batch"
        && raw_data.get("allOk").and_then(Value::as_bool) == Some(false);
    let ok = raw_ok && !batch_failed;
    let (data, output, exit_code) = if ok {
        let filtered = apply_output_filters(&raw_data, &opts);
        let out = format_embedded_json(&filtered, opts.compact);
        (filtered.into_owned(), out, 0)
    } else if batch_failed {
        let code = first_batch_failure_exit_code(&raw_data);
        let out = format_embedded_json(&raw_data, opts.compact);
        (raw_data, out, code)
    } else {
        let code = extract_reply_exit_code(&reply);
        let out = reply
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| format_embedded_json(&reply, true));
        (raw_data, out, code)
    };

    CliCommandRunResult {
        ok,
        command: trimmed.to_owned(),
        exit_code,
        mode: "single".to_owned(),
        method: method_label,
        duration_ms: start.elapsed().as_millis() as u64,
        output,
        data,
    }
}

fn sensitive_command(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "secret",
        "token",
        "password",
        "passphrase",
        "credential",
        "private_key",
        "hf-auth",
        "hf.auth",
        "colab-login",
    ]
    .iter()
    .any(|key| lower.contains(key))
}

fn sensitive_decoded_value(value: &Value) -> bool {
    match value {
        Value::Object(map) => map
            .iter()
            .any(|(key, value)| sensitive_command(key) || sensitive_decoded_value(value)),
        Value::Array(items) => items.iter().any(sensitive_decoded_value),
        Value::String(text) => {
            sensitive_command(text)
                || serde_json::from_str::<Value>(text)
                    .ok()
                    .filter(|v| v.is_object() || v.is_array())
                    .is_some_and(|v| sensitive_decoded_value(&v))
        }
        _ => false,
    }
}

fn sensitive_embedded_command(command: &str, mode: &str) -> bool {
    let trimmed = command.trim();
    if mode.trim().eq_ignore_ascii_case("batch") {
        if trimmed.starts_with(['[', '{']) {
            return parse_batch_ops(trimmed)
                .map(|ops| ops.iter().any(sensitive_decoded_value))
                .unwrap_or(true);
        }
        return trimmed
            .lines()
            .filter(|line| !line.trim().starts_with('#'))
            .any(|line| sensitive_embedded_command(line, "single"));
    }
    // Use the same shell/JSON decoding as execution; malformed input fails closed.
    split_shell_words(trimmed)
        .map(|args| {
            args.iter()
                .any(|arg| sensitive_decoded_value(&Value::String(arg.clone())))
        })
        .unwrap_or(true)
}

fn redact_embedded_value(value: &mut Value, sensitive: bool) {
    match value {
        Value::Object(obj) => {
            for (key, value) in obj {
                if sensitive_command(key)
                    || (sensitive
                        && [
                            "value", "command", "method", "error", "message", "hint", "summary",
                            "output",
                        ]
                        .contains(&key.as_str()))
                {
                    *value = Value::String("[REDACTED]".to_owned());
                } else {
                    redact_embedded_value(value, sensitive);
                }
            }
        }
        Value::Array(items) => items
            .iter_mut()
            .for_each(|v| redact_embedded_value(v, sensitive)),
        Value::String(text) if sensitive => *text = "[REDACTED]".to_owned(),
        Value::String(text) => {
            if let Ok(mut nested @ (Value::Object(_) | Value::Array(_))) =
                serde_json::from_str(text)
            {
                redact_embedded_value(&mut nested, false);
                *text = nested.to_string();
            }
        }
        _ => {}
    }
}

pub(crate) fn run_embedded_cli_command(
    command_line: &str,
    mode: &str,
    actor: &str,
    follow: bool,
    live: &LiveState,
    target: &RpcTarget<'_>,
) -> CliCommandRunResult {
    let mut result =
        run_embedded_cli_command_inner(command_line, mode, actor, follow, live, target);
    let sensitive = sensitive_embedded_command(command_line, mode) || sensitive_command(&result.method);
    if sensitive {
        result.command = "[REDACTED sensitive command]".to_owned();
        if find_method_spec(&result.method).is_none() && result.method != "live.batch" {
            result.method = "[REDACTED]".to_owned();
        }
    }
    let original_data = result.data.clone();
    redact_embedded_value(&mut result.data, sensitive);
    if sensitive || result.data != original_data {
        result.output = if result.data.is_null() {
            format!(
                "Sensitive command finished with exit code {} (command details redacted).",
                result.exit_code
            )
        } else {
            format_embedded_json(&result.data, false)
        };
    }
    result
}

fn run_embedded_cli_command_inner(
    command_line: &str,
    mode: &str,
    actor: &str,
    follow: bool,
    live: &LiveState,
    target: &RpcTarget<'_>,
) -> CliCommandRunResult {
    let resolved_mode = if mode.trim().eq_ignore_ascii_case("batch") {
        "batch"
    } else {
        "single"
    };
    if resolved_mode == "single" {
        return run_embedded_single(command_line, actor, follow, live, target);
    }

    let start = Instant::now();
    let trimmed = command_line.trim();
    if trimmed.is_empty() {
        return CliCommandRunResult {
            ok: false,
            command: String::new(),
            exit_code: 2,
            mode: "batch".to_owned(),
            method: "live.batch".to_owned(),
            duration_ms: 0,
            output: "Enter JSON ops (`[{...}]` / NDJSON) or one CLI command per line.".to_owned(),
            data: Value::Null,
        };
    }

    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        match parse_batch_ops(trimmed) {
            Ok(ops) => {
                let batch_payload = serde_json::json!({
                    "ops": ops,
                    "actor": actor,
                });
                let reply = dispatch_live_op_inprocess("live.batch", &batch_payload, live, target);
                let rpc_ok = reply.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let ok = rpc_ok
                    && reply
                        .get("result")
                        .and_then(|r| r.get("allOk"))
                        .and_then(Value::as_bool)
                        .unwrap_or(true);
                let data = reply.get("result").cloned().unwrap_or_else(|| reply.clone());
                let output = format_embedded_json(&data, false);
                let exit_code = if ok {
                    0
                } else if rpc_ok {
                    first_batch_failure_exit_code(&data)
                } else {
                    extract_reply_exit_code(&reply)
                };
                return CliCommandRunResult {
                    ok,
                    command: trimmed.to_owned(),
                    exit_code,
                    mode: "batch".to_owned(),
                    method: "live.batch".to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output,
                    data,
                };
            }
            Err(err) => {
                return CliCommandRunResult {
                    ok: false,
                    command: trimmed.to_owned(),
                    exit_code: 2,
                    mode: "batch".to_owned(),
                    method: "live.batch".to_owned(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    output: err,
                    data: Value::Null,
                };
            }
        }
    }

    let lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if lines.is_empty() {
        return CliCommandRunResult {
            ok: false,
            command: trimmed.to_owned(),
            exit_code: 2,
            mode: "batch".to_owned(),
            method: "live.batch".to_owned(),
            duration_ms: start.elapsed().as_millis() as u64,
            output: "Batch contained no executable lines.".to_owned(),
            data: Value::Null,
        };
    }
    if lines.len() > 64 {
        return CliCommandRunResult {
            ok: false,
            command: trimmed.to_owned(),
            exit_code: 2,
            mode: "batch".to_owned(),
            method: "live.batch".to_owned(),
            duration_ms: start.elapsed().as_millis() as u64,
            output: "Batch mode supports at most 64 CLI lines per run.".to_owned(),
            data: Value::Null,
        };
    }

    let mut line_results = Vec::with_capacity(lines.len());
    let mut rendered_chunks = Vec::with_capacity(lines.len());
    let mut all_ok = true;
    let mut first_err_code: Option<i32> = None;

    for (idx, line) in lines.iter().enumerate() {
        let step = run_embedded_cli_command(line, "single", actor, follow, live, target);
        if !step.ok {
            all_ok = false;
            if first_err_code.is_none() {
                first_err_code = Some(step.exit_code);
            }
        }
        let status_mark = if step.ok { "OK" } else { "ERR" };
        rendered_chunks.push(format!(
            "[#{} {status_mark} · {} ({}ms)] $ {}\n{}",
            idx + 1,
            step.method,
            step.duration_ms,
            step.command,
            step.output
        ));
        line_results.push(serde_json::to_value(step).unwrap_or(Value::Null));
    }

    CliCommandRunResult {
        ok: all_ok,
        command: trimmed.to_owned(),
        exit_code: first_err_code.unwrap_or(0),
        mode: "batch".to_owned(),
        method: "live.batch".to_owned(),
        duration_ms: start.elapsed().as_millis() as u64,
        output: rendered_chunks.join("\n\n"),
        data: serde_json::json!({
            "allOk": all_ok,
            "count": line_results.len(),
            "results": line_results,
        }),
    }
}

#[cfg(test)]
#[path = "cli_fast_tests.rs"]
mod tests;
