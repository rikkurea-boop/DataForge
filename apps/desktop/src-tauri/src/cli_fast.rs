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

fn build_steering_compare_payload(rest_args: &[String]) -> Result<Value, String> {
    if is_json_or_stdin(rest_args.first()) || rest_args.is_empty() {
        return parse_json_arg(rest_args.first().map(String::as_str));
    }
    let mut obj = Map::new();
    if let Some(v) = flag_value(rest_args, "--vector") {
        obj.insert("vector_id".to_owned(), Value::String(v));
    }
    if let Some(p) = flag_value(rest_args, "--prompt") {
        obj.insert("prompt".to_owned(), Value::String(p));
    }
    if let Some(ps) = flag_value(rest_args, "--prompts") {
        obj.insert("prompts".to_owned(), Value::String(ps));
    }
    if let Some(a) = flag_value(rest_args, "--alpha") {
        obj.insert("alpha".to_owned(), Value::String(a));
    }
    if let Some(b) = flag_value(rest_args, "--bake-mode") {
        obj.insert("bake_mode".to_owned(), Value::String(b));
    }
    if let Some(m) = flag_value(rest_args, "--mode") {
        obj.insert("execution_mode".to_owned(), Value::String(m));
    }
    Ok(Value::Object(obj))
}

fn build_command_dispatch(
    cmd: &str,
    args: &[String],
    opts: &CliGlobalOpts,
) -> Result<DispatchPlan, String> {
    let mut plan = match cmd {
        "ping" | "status" | "st" => {
            if opts.headless {
                DispatchPlan::Rpc {
                    method: "health.ping".to_owned(),
                    payload: serde_json::json!({}),
                }
            } else {
                DispatchPlan::LiveOp {
                    op: "live.status".to_owned(),
                    payload: serde_json::json!({}),
                }
            }
        }
        "ws" | "workspace" => {
            let sub = args.first().map(String::as_str).unwrap_or("check");
            match sub {
                "open" | "init" => {
                    let raw_dir = args
                        .get(1)
                        .map(String::as_str)
                        .or(opts.workspace.as_deref())
                        .ok_or_else(|| "usage: dataforge ws open <dir> [--init]".to_owned())?;
                    if sub == "init" && opts.headless {
                        DispatchPlan::Rpc {
                            method: "workspace.init".to_owned(),
                            payload: serde_json::json!({
                                "workspace": resolve_abs_path_str(raw_dir),
                            }),
                        }
                    } else {
                        let init = sub == "init" || args.iter().any(|a| a == "--init");
                        DispatchPlan::LiveOp {
                            op: "live.workspace.open".to_owned(),
                            payload: serde_json::json!({
                                "workspace": resolve_abs_path_str(raw_dir),
                                "init": init,
                                "actor": opts.actor,
                            }),
                        }
                    }
                }
                "check" => {
                    let ws = args
                        .get(1)
                        .map(|p| resolve_abs_path_str(p))
                        .or_else(|| opts.workspace.clone());
                    DispatchPlan::Rpc {
                        method: "workspace.check".to_owned(),
                        payload: match ws {
                            Some(p) => serde_json::json!({ "workspace": p }),
                            None => serde_json::json!({}),
                        },
                    }
                }
                _ => return Err(format!("unknown ws subcommand: {sub}")),
            }
        }
        "go" => {
            let route = args
                .first()
                .ok_or_else(|| "usage: dataforge go <route> [--query k=v] [--split <route|off>]".to_owned())?;
            if !is_valid_route(route) {
                return Err(format!("unknown route '{route}'. Run `dataforge schema` to see routes."));
            }
            let query = flag_value(&args[1..], "--query");
            let split = flag_value(&args[1..], "--split");
            let mut payload = serde_json::json!({
                "route": route,
                "actor": opts.actor,
            });
            if let Some(q) = query {
                payload["query"] = Value::String(q);
            }
            if let Some(s) = split {
                payload["split"] = Value::String(s);
            }
            DispatchPlan::LiveOp {
                op: "live.ui.navigate".to_owned(),
                payload,
            }
        }
        "ui" => {
            let sub = args.first().map(String::as_str).unwrap_or("state");
            match sub {
                "state" => DispatchPlan::LiveOp {
                    op: "live.ui.state".to_owned(),
                    payload: serde_json::json!({}),
                },
                "go" => return build_command_dispatch("go", &args[1..], opts),
                "split" => {
                    let target = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge ui split <route|off>".to_owned())?;
                    DispatchPlan::LiveOp {
                        op: "live.ui.navigate".to_owned(),
                        payload: serde_json::json!({
                            "split": target,
                            "actor": opts.actor,
                        }),
                    }
                }
                "follow" => {
                    let state = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge ui follow <on|off>".to_owned())?;
                    let enabled = match state.as_str() {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("usage: dataforge ui follow <on|off>".to_owned()),
                    };
                    DispatchPlan::LiveOp {
                        op: "live.ui.follow".to_owned(),
                        payload: serde_json::json!({
                            "enabled": enabled,
                            "actor": opts.actor,
                        }),
                    }
                }
                "toast" => {
                    let title = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge ui toast <title> [--kind info|success|warning|error] [--detail ...]".to_owned())?;
                    let kind = flag_value(&args[2..], "--kind").unwrap_or_else(|| "info".to_owned());
                    let detail = flag_value(&args[2..], "--detail");
                    let mut p = serde_json::json!({
                        "title": title,
                        "kind": kind,
                        "actor": opts.actor,
                    });
                    if let Some(d) = detail {
                        p["detail"] = Value::String(d);
                    }
                    DispatchPlan::LiveOp {
                        op: "live.ui.toast".to_owned(),
                        payload: p,
                    }
                }
                _ => return Err(format!("unknown ui subcommand: {sub}")),
            }
        }
        "gpu" => {
            let power = args.first().map(String::as_str).unwrap_or("toggle");
            if !matches!(power, "on" | "off" | "toggle") {
                return Err("usage: dataforge gpu <on|off|toggle> [--target <key>]".to_owned());
            }
            let target = flag_value(&args[1..], "--target");
            let mut payload = serde_json::json!({
                "power": power,
                "follow": !opts.no_follow,
                "actor": opts.actor,
            });
            if let Some(t) = target {
                payload["target"] = Value::String(t);
            }
            DispatchPlan::LiveOp {
                op: "live.ui.gpu".to_owned(),
                payload,
            }
        }
        "src" | "source" => {
            let sub = args.first().map(String::as_str).unwrap_or("");
            match sub {
                "ingest" => {
                    let file = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge src ingest <file_path>".to_owned())?;
                    DispatchPlan::Rpc {
                        method: "source.ingest_file".to_owned(),
                        payload: serde_json::json!({ "source": resolve_abs_path_str(file) }),
                    }
                }
                "url-inspect" => {
                    let url = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge src url-inspect <url>".to_owned())?;
                    DispatchPlan::Rpc {
                        method: "source.url.inspect".to_owned(),
                        payload: serde_json::json!({ "url": url }),
                    }
                }
                "url-ingest" => {
                    let url = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge src url-ingest <url>".to_owned())?;
                    DispatchPlan::Rpc {
                        method: "source.url.ingest".to_owned(),
                        payload: serde_json::json!({ "url": url }),
                    }
                }
                "profiles" => {
                    let suffix = args.get(1).cloned().unwrap_or_else(|| ".txt".to_owned());
                    DispatchPlan::Rpc {
                        method: "profile.list".to_owned(),
                        payload: serde_json::json!({ "suffix": suffix }),
                    }
                }
                _ => return Err("usage: dataforge src <ingest|url-inspect|url-ingest|profiles> ...".to_owned()),
            }
        }
        "job" | "jobs" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => DispatchPlan::Rpc {
                    method: "job.list_recent".to_owned(),
                    payload: serde_json::json!({}),
                },
                "submit" => {
                    let mat = args.get(1).ok_or("usage: dataforge job submit <materialization_id> <profile>")?;
                    let profile = args.get(2).ok_or("usage: dataforge job submit <materialization_id> <profile>")?;
                    DispatchPlan::Rpc {
                        method: "job.submit".to_owned(),
                        payload: serde_json::json!({ "materialization_id": mat, "profile": profile }),
                    }
                }
                "status" | "cancel" | "resume" | "retry" => {
                    let job_id = args.get(1).ok_or_else(|| format!("usage: dataforge job {sub} <job_id>"))?;
                    DispatchPlan::Rpc {
                        method: format!("job.{sub}"),
                        payload: serde_json::json!({ "job_id": job_id }),
                    }
                }
                "wait" => {
                    let job_id = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge job wait <job_id> [--interval-ms N] [--timeout S]".to_owned())?;
                    DispatchPlan::Wait {
                        kind: WaitKind::Job,
                        id: job_id.clone(),
                    }
                }
                _ => return Err(format!("unknown job subcommand: {sub}")),
            }
        }
        "ds" | "dataset" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => {
                    let mut p = serde_json::json!({});
                    if let Some(limit) = flag_value(&args[1..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    if let Some(cursor) = flag_value(&args[1..], "--cursor") {
                        p["cursor"] = Value::String(cursor);
                    }
                    DispatchPlan::Rpc {
                        method: "dataset.list".to_owned(),
                        payload: p,
                    }
                }
                "search" => {
                    let q = args.get(1).ok_or("usage: dataforge ds search <query>")?;
                    let mut p = serde_json::json!({ "query": q });
                    if let Some(limit) = flag_value(&args[2..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    DispatchPlan::Rpc {
                        method: "dataset.search_names".to_owned(),
                        payload: p,
                    }
                }
                "get" => {
                    let id = args.get(1).ok_or("usage: dataforge ds get <manifest_artifact_id>")?;
                    DispatchPlan::Rpc {
                        method: "dataset.get".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": id }),
                    }
                }
                "rename" => {
                    let id = args.get(1).ok_or("usage: dataforge ds rename <manifest_artifact_id> <display_name>")?;
                    let name = args.get(2).ok_or("usage: dataforge ds rename <manifest_artifact_id> <display_name>")?;
                    DispatchPlan::Rpc {
                        method: "dataset.rename".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": id, "display_name": name }),
                    }
                }
                "page" => {
                    let id = args.get(1).ok_or("usage: dataforge ds page <manifest_artifact_id> [--split train] [--limit 20]")?;
                    let mut p = serde_json::json!({ "manifest_artifact_id": id });
                    if let Some(split) = flag_value(&args[2..], "--split") {
                        p["split"] = Value::String(split);
                    }
                    if let Some(limit) = flag_value(&args[2..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    if let Some(cursor) = flag_value(&args[2..], "--cursor") {
                        p["cursor"] = Value::String(cursor);
                    }
                    DispatchPlan::Rpc {
                        method: "dataset.page".to_owned(),
                        payload: p,
                    }
                }
                _ => return Err(format!("unknown dataset subcommand: {sub}")),
            }
        }
        "rev" | "review" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => {
                    let mut p = serde_json::json!({});
                    if let Some(state) = flag_value(&args[1..], "--state") {
                        p["state"] = Value::String(state);
                    }
                    if let Some(limit) = flag_value(&args[1..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    if let Some(cursor) = flag_value(&args[1..], "--cursor") {
                        p["cursor"] = Value::String(cursor);
                    }
                    DispatchPlan::Rpc {
                        method: "review.list".to_owned(),
                        payload: p,
                    }
                }
                "get" => {
                    let id = args.get(1).ok_or("usage: dataforge rev get <review_id>")?;
                    DispatchPlan::Rpc {
                        method: "review.get".to_owned(),
                        payload: serde_json::json!({ "review_id": id }),
                    }
                }
                "accept" => {
                    let id = args.get(1).ok_or("usage: dataforge rev accept <review_id> <expected_version>")?;
                    let ver = args.get(2).ok_or("usage: dataforge rev accept <review_id> <expected_version>")?;
                    DispatchPlan::Rpc {
                        method: "review.accept".to_owned(),
                        payload: serde_json::json!({ "review_id": id, "expected_version": ver }),
                    }
                }
                "reject" => {
                    let id = args.get(1).ok_or("usage: dataforge rev reject <review_id> <expected_version> [--reason CODE]")?;
                    let ver = args.get(2).ok_or("usage: dataforge rev reject <review_id> <expected_version> [--reason CODE]")?;
                    let reason = flag_value(&args[3..], "--reason").unwrap_or_else(|| "NOT_USABLE".to_owned());
                    DispatchPlan::Rpc {
                        method: "review.reject".to_owned(),
                        payload: serde_json::json!({
                            "review_id": id,
                            "expected_version": ver,
                            "reason_code": reason,
                        }),
                    }
                }
                "edit" => {
                    let id = args.get(1).ok_or("usage: dataforge rev edit <review_id> <expected_version> <new_input>")?;
                    let ver = args.get(2).ok_or("usage: dataforge rev edit <review_id> <expected_version> <new_input>")?;
                    let input = args.get(3).ok_or("usage: dataforge rev edit <review_id> <expected_version> <new_input>")?;
                    DispatchPlan::Rpc {
                        method: "review.edit".to_owned(),
                        payload: serde_json::json!({
                            "review_id": id,
                            "expected_version": ver,
                            "input": input,
                        }),
                    }
                }
                _ => return Err(format!("unknown review subcommand: {sub}")),
            }
        }
        "find" | "search" => {
            let manifest = args.first().ok_or("usage: dataforge find <manifest_id> <content_hash> <query>")?;
            let hash = args.get(1).ok_or("usage: dataforge find <manifest_id> <content_hash> <query>")?;
            let q = args.get(2).ok_or("usage: dataforge find <manifest_id> <content_hash> <query>")?;
            let mut p = serde_json::json!({
                "manifest_artifact_id": manifest,
                "manifest_content_hash": hash,
                "query": q,
            });
            if let Some(limit) = flag_value(&args[3..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                p["limit"] = Value::String(limit);
            }
            DispatchPlan::Rpc {
                method: "search.query".to_owned(),
                payload: p,
            }
        }
        "exp" | "export" => {
            let sub = args.first().map(String::as_str).unwrap_or("");
            match sub {
                "prepare" => {
                    let manifest = args.get(1).ok_or("usage: dataforge exp prepare <manifest_id> <content_hash>")?;
                    let hash = args.get(2).ok_or("usage: dataforge exp prepare <manifest_id> <content_hash>")?;
                    DispatchPlan::Rpc {
                        method: "export.prepare".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": manifest, "manifest_content_hash": hash }),
                    }
                }
                "run" => {
                    let manifest = args.get(1).ok_or("usage: dataforge exp run <manifest_id> <content_hash> <dest_dir>")?;
                    let hash = args.get(2).ok_or("usage: dataforge exp run <manifest_id> <content_hash> <dest_dir>")?;
                    let dest = args.get(3).ok_or("usage: dataforge exp run <manifest_id> <content_hash> <dest_dir>")?;
                    DispatchPlan::Rpc {
                        method: "export.run".to_owned(),
                        payload: serde_json::json!({
                            "manifest_artifact_id": manifest,
                            "manifest_content_hash": hash,
                            "destination_root": resolve_abs_path_str(dest),
                        }),
                    }
                }
                _ => return Err("usage: dataforge exp <prepare|run> <manifest_id> <content_hash> [dest_dir]".to_owned()),
            }
        }
        "studio" | "s" => {
            let sub = args.first().map(String::as_str).unwrap_or("overview");
            match sub {
                "overview" => DispatchPlan::Rpc { method: "studio.overview".to_owned(), payload: serde_json::json!({}) },
                "local" => DispatchPlan::Rpc { method: "studio.local.probe".to_owned(), payload: serde_json::json!({}) },
                "colab" => DispatchPlan::Rpc { method: "studio.colab.status".to_owned(), payload: serde_json::json!({}) },
                "specs" => DispatchPlan::Rpc { method: "studio.colab.specs".to_owned(), payload: serde_json::json!({}) },
                "runs" => DispatchPlan::Rpc { method: "studio.runs.list".to_owned(), payload: serde_json::json!({}) },
                "cancel" => {
                    let run_id = args.get(1).ok_or("usage: dataforge studio cancel <run_id>")?;
                    DispatchPlan::Rpc { method: "studio.runs.cancel".to_owned(), payload: serde_json::json!({ "run_id": run_id }) }
                }
                "pairs" => {
                    let trait_name = args.get(1).cloned().unwrap_or_default();
                    DispatchPlan::Rpc { method: "studio.pairs.list".to_owned(), payload: serde_json::json!({ "trait": trait_name }) }
                }
                "pairs-add" => {
                    let trait_name = flag_value(&args[1..], "--trait").ok_or("--trait required")?;
                    let prompt = flag_value(&args[1..], "--prompt").ok_or("--prompt required")?;
                    let pos = flag_value(&args[1..], "--pos").ok_or("--pos required")?;
                    let neg = flag_value(&args[1..], "--neg").ok_or("--neg required")?;
                    DispatchPlan::Rpc {
                        method: "studio.pairs.add".to_owned(),
                        payload: serde_json::json!({
                            "trait": trait_name,
                            "prompt": prompt,
                            "positive_response": pos,
                            "negative_response": neg,
                        }),
                    }
                }
                "pairs-del" => {
                    let pair_id = args.get(1).ok_or("usage: dataforge studio pairs-del <pair_id>")?;
                    DispatchPlan::Rpc { method: "studio.pairs.delete".to_owned(), payload: serde_json::json!({ "pair_id": pair_id }) }
                }
                "pairs-from-ds" => {
                    let manifest_id = args.get(1).ok_or("usage: dataforge studio pairs-from-ds <manifest_id> [--trait T]")?;
                    let trait_name = flag_value(&args[2..], "--trait").unwrap_or_else(|| "preferred_style".to_owned());
                    DispatchPlan::Rpc {
                        method: "studio.pairs.from_dataset".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": manifest_id, "trait": trait_name }),
                    }
                }
                "ft" | "finetune" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--model") {
                            obj.insert("base_model".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--manifest") {
                            obj.insert("manifest_artifact_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--epochs") {
                            obj.insert("epochs".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--lora-r") {
                            obj.insert("lora_r".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--lr")
                            .or_else(|| flag_value(rest, "--learning-rate"))
                        {
                            obj.insert("learning_rate".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec")
                            .or_else(|| flag_value(rest, "--runtime-spec"))
                        {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode")
                            .or_else(|| flag_value(rest, "--execution-mode"))
                        {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--vaccine")
                            .or_else(|| flag_value(rest, "--vaccine-vector-id"))
                        {
                            obj.insert("vaccine_vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--lisa-layers") {
                            obj.insert("lisa_layers".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.finetune.launch".to_owned(),
                        payload,
                    }
                }
                "extract" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--model") {
                            obj.insert("base_model".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--trait") {
                            obj.insert("trait".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--layer-fraction") {
                            obj.insert("layer_fraction".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec")
                            .or_else(|| flag_value(rest, "--runtime-spec"))
                        {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode")
                            .or_else(|| flag_value(rest, "--execution-mode"))
                        {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.steering.extract".to_owned(),
                        payload,
                    }
                }
                "steer" | "compare" => DispatchPlan::Rpc {
                    method: "studio.steering.compare".to_owned(),
                    payload: build_steering_compare_payload(&args[1..])?,
                },
                "wait" => {
                    let run_id = args
                        .get(1)
                        .ok_or("usage: dataforge studio wait <run_id> [--interval-ms N] [--timeout S]")?;
                    DispatchPlan::Wait {
                        kind: WaitKind::StudioRun,
                        id: run_id.clone(),
                    }
                }
                "colab-config" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--client-id") {
                            obj.insert("client_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec") {
                            obj.insert("default_spec".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--local-device") {
                            obj.insert("local_device".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--local-python") {
                            obj.insert("local_python".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        if let Some(v) = flag_value(rest, "--idle-timeout") {
                            obj.insert("idle_timeout_minutes".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--gpu-fallback") {
                            let b = parse_bool_str(&v, "usage: --gpu-fallback <on|off|true|false>")?;
                            obj.insert("allow_gpu_fallback".to_owned(), Value::Bool(b));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.colab.configure".to_owned(),
                        payload,
                    }
                }
                "colab-login" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--client-id") {
                            obj.insert("client_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--client-id-file") {
                            obj.insert("client_id_file".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.colab.login".to_owned(),
                        payload,
                    }
                }
                "pairs-import" => {
                    let src = args
                        .get(1)
                        .ok_or("usage: dataforge studio pairs-import <jsonl_path> [--name LABEL]")?;
                    let mut obj = Map::new();
                    obj.insert("source".to_owned(), Value::String(resolve_abs_path_str(src)));
                    if let Some(name) = flag_value(&args[2..], "--name") {
                        obj.insert("display_name".to_owned(), Value::String(name));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.dataset.import_pairs".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "compare-adapter" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--run") {
                            obj.insert("run_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--prompt") {
                            obj.insert("prompt".to_owned(), Value::String(v));
                        }
                        if let Some(ps) = flag_value(rest, "--prompts") {
                            obj.insert("prompts".to_owned(), Value::String(ps));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec") {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.adapter.compare".to_owned(),
                        payload,
                    }
                }
                "export" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--run") {
                            obj.insert("run_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--vector") {
                            obj.insert("vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--format") {
                            obj.insert("export_format".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--bake-mode") {
                            obj.insert("bake_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--alpha") {
                            obj.insert("alpha".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("output_name".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec") {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.model.export".to_owned(),
                        payload,
                    }
                }
                "weights-edit" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("output_name".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--run") {
                            obj.insert("run_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--path") {
                            obj.insert("path".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        if let Some(v) = flag_value(rest, "--scale") {
                            obj.insert("global_scale".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.weights.edit".to_owned(),
                        payload,
                    }
                }
                "bake" | "stream-bake" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--source") {
                            obj.insert("source_path".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        if let Some(v) = flag_value(rest, "--vector") {
                            obj.insert("vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--alpha") {
                            obj.insert("alpha".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("output_name".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--layer-scale") {
                            obj.insert("layer_scale".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.weights.stream_bake".to_owned(),
                        payload,
                    }
                }
                "vector-edit" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--vector")
                            .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
                        {
                            obj.insert("vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--scale") {
                            obj.insert("scale".to_owned(), Value::String(v));
                        }
                        if rest.iter().any(|a| a == "--normalize") {
                            obj.insert("normalize".to_owned(), Value::Bool(true));
                        }
                        if let Some(v) = flag_value(rest, "--clamp") {
                            obj.insert("clamp_abs".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--top-k") {
                            obj.insert("keep_top_k".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("new_trait_name".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.vector.edit".to_owned(),
                        payload,
                    }
                }
                "weights" => {
                    let target = args.get(1).cloned().unwrap_or_default();
                    let payload = if target.ends_with(".safetensors") || target.ends_with(".zip") || target.contains('/') {
                        serde_json::json!({ "path": resolve_abs_path_str(&target) })
                    } else if !target.is_empty() {
                        serde_json::json!({ "run_id": target })
                    } else {
                        serde_json::json!({})
                    };
                    DispatchPlan::Rpc { method: "studio.weights.inspect".to_owned(), payload }
                }
                "vector" => {
                    let vector_id = args.get(1).ok_or("usage: dataforge studio vector <vector_id>")?;
                    DispatchPlan::Rpc { method: "studio.vector.inspect".to_owned(), payload: serde_json::json!({ "vector_id": vector_id }) }
                }
                "cell" | "exec" => {
                    let rest_args = &args[1..];
                    let code = flag_value(rest_args, "--code")
                        .or_else(|| {
                            args.get(1)
                                .filter(|a| !a.starts_with("--"))
                                .cloned()
                        })
                        .ok_or("usage: dataforge studio cell <code> [--mode local|local_mlx|colab_api|ssh_remote] [--spec gpu_t4] [--timeout 120] [--reset]")?;
                    let mut obj = Map::new();
                    obj.insert("code".to_owned(), Value::String(code));
                    if let Some(m) = flag_value(rest_args, "--mode") {
                        obj.insert("execution_mode".to_owned(), Value::String(m));
                    }
                    if let Some(s) = flag_value(rest_args, "--spec") {
                        obj.insert("runtime_spec".to_owned(), Value::String(s));
                    }
                    if let Some(t) = flag_value(rest_args, "--timeout").or_else(|| opts.timeout_s.map(|n| n.to_string())) {
                        obj.insert("timeout_s".to_owned(), Value::String(t));
                    }
                    if rest_args.iter().any(|a| a == "--reset") {
                        obj.insert("reset_runtime".to_owned(), Value::String("true".to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.colab.exec_cell".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "disconnect" | "stop-runtime" => DispatchPlan::Rpc {
                    method: "studio.colab.disconnect".to_owned(),
                    payload: serde_json::json!({}),
                },
                "nb" | "notebook" => {
                    let rest_args = &args[1..];
                    let base_model = flag_value(rest_args, "--model")
                        .or_else(|| {
                            args.get(1)
                                .filter(|a| !a.starts_with("--"))
                                .cloned()
                        })
                        .ok_or("usage: dataforge studio nb --model <BASE_MODEL> [--manifest ID] [--epochs 1] [--lora-r 16] [--lr 0.0002] [--spec gpu_t4]")?;
                    let mut obj = Map::new();
                    obj.insert("base_model".to_owned(), Value::String(base_model));
                    if let Some(m) = flag_value(rest_args, "--manifest") {
                        obj.insert("manifest_artifact_id".to_owned(), Value::String(m));
                    }
                    if let Some(e) = flag_value(rest_args, "--epochs") {
                        obj.insert("epochs".to_owned(), Value::String(e));
                    }
                    if let Some(r) = flag_value(rest_args, "--lora-r") {
                        obj.insert("lora_r".to_owned(), Value::String(r));
                    }
                    if let Some(lr) = flag_value(rest_args, "--lr") {
                        obj.insert("learning_rate".to_owned(), Value::String(lr));
                    }
                    if let Some(s) = flag_value(rest_args, "--spec") {
                        obj.insert("runtime_spec".to_owned(), Value::String(s));
                    }
                    if let Some(c) = flag_value(rest_args, "--code") {
                        obj.insert("scratchpad_code".to_owned(), Value::String(c));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.notebook.export".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-status" => {
                    let rest = &args[1..];
                    let verify = rest.iter().any(|a| a == "--verify");
                    DispatchPlan::Rpc {
                        method: "studio.hf.status".to_owned(),
                        payload: serde_json::json!({
                            "verify": if verify { "true" } else { "false" },
                        }),
                    }
                }
                "hf-auth" => {
                    let action = args
                        .get(1)
                        .ok_or("usage: dataforge studio hf-auth <set|clear|verify> [--token-stdin | --token-env <VAR>]")?
                        .as_str();
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let mut obj = Map::new();
                    obj.insert("action".to_owned(), Value::String(action.to_owned()));
                    if action == "set" {
                        if rest.iter().any(|a| a == "--token" || a.starts_with("--token=")) {
                            return Err(
                                "Refusing --token on CLI argv (exposes secret in process list/shell history); pass --token-stdin or --token-env <VAR> instead."
                                    .to_owned(),
                            );
                        }
                        let token = if rest.iter().any(|a| a == "--token-stdin") {
                            let mut buf = String::new();
                            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
                                .map_err(|e| format!("failed reading --token-stdin: {e}"))?;
                            buf.trim().to_owned()
                        } else if let Some(var_name) = flag_value(rest, "--token-env") {
                            std::env::var(&var_name).map_err(|_| {
                                format!("environment variable '{var_name}' is not set")
                            })?
                        } else {
                            return Err("usage: dataforge studio hf-auth set (--token-stdin | --token-env <VAR>)".to_owned());
                        };
                        if token.trim().is_empty() {
                            return Err("Hugging Face token cannot be empty".to_owned());
                        }
                        obj.insert("token".to_owned(), Value::String(token.trim().to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.auth".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-search" => {
                    let query = args
                        .get(1)
                        .ok_or("usage: dataforge studio hf-search <query> [--kind model|dataset] [--limit N] [--all-formats]")?;
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let mut obj = Map::new();
                    obj.insert("query".to_owned(), Value::String(query.clone()));
                    if let Some(kind) = flag_value(rest, "--kind") {
                        obj.insert("kind".to_owned(), Value::String(kind));
                    }
                    if let Some(limit) = opts.limit {
                        obj.insert("limit".to_owned(), serde_json::json!(limit));
                    } else if let Some(limit) = flag_value(rest, "--limit") {
                        obj.insert("limit".to_owned(), Value::String(limit));
                    }
                    if rest.iter().any(|a| a == "--all-formats") {
                        obj.insert("safetensors_only".to_owned(), Value::String("false".to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.search".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-pull" => {
                    let repo_id = args
                        .get(1)
                        .ok_or("usage: dataforge studio hf-pull <repo_id> --revision <40-char-sha> [--kind model|dataset] [--files f1,f2]")?;
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let revision = flag_value(rest, "--revision")
                        .ok_or("--revision <40-char-sha> is required for hf-pull")?;
                    let mut obj = Map::new();
                    obj.insert("repo_id".to_owned(), Value::String(repo_id.clone()));
                    obj.insert("revision".to_owned(), Value::String(revision));
                    if let Some(kind) = flag_value(rest, "--kind") {
                        obj.insert("kind".to_owned(), Value::String(kind));
                    }
                    if let Some(files) = flag_value(rest, "--files") {
                        obj.insert("files".to_owned(), Value::String(files));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.pull".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-push" => {
                    let repo_id = args
                        .get(1)
                        .ok_or("usage: dataforge --yes studio hf-push <repo_id> --kind <lora_adapter|steering_vector|gguf|hf_merged> [--run ID] [--vector ID] [--source /abs/path]")?;
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let kind = flag_value(rest, "--kind")
                        .ok_or("--kind <lora_adapter|steering_vector|gguf|hf_merged> is required")?;
                    let mut obj = Map::new();
                    obj.insert("repo_id".to_owned(), Value::String(repo_id.clone()));
                    obj.insert("artifact_kind".to_owned(), Value::String(kind));
                    obj.insert(
                        "confirmation".to_owned(),
                        Value::String("PUSH_HUGGINGFACE_HUB".to_owned()),
                    );
                    if let Some(run_id) = flag_value(rest, "--run") {
                        obj.insert("run_id".to_owned(), Value::String(run_id));
                    }
                    if let Some(vec_id) = flag_value(rest, "--vector") {
                        obj.insert("vector_id".to_owned(), Value::String(vec_id));
                    }
                    if let Some(src) = flag_value(rest, "--source") {
                        obj.insert("source_path".to_owned(), Value::String(resolve_abs_path_str(&src)));
                    }
                    if rest.iter().any(|a| a == "--public") {
                        obj.insert("private".to_owned(), Value::String("false".to_owned()));
                    } else if rest.iter().any(|a| a == "--private") {
                        obj.insert("private".to_owned(), Value::String("true".to_owned()));
                    }
                    if let Some(lic) = flag_value(rest, "--license") {
                        obj.insert("license".to_owned(), Value::String(lic));
                    }
                    if let Some(msg) = flag_value(rest, "--message") {
                        obj.insert("commit_message".to_owned(), Value::String(msg));
                    }
                    if let Some(branch) = flag_value(rest, "--branch") {
                        obj.insert("branch".to_owned(), Value::String(branch));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.push".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "ssh-config" => {
                    let rest = &args[1..];
                    let mut obj = Map::new();
                    if let Some(v) = flag_value(rest, "--host") {
                        obj.insert("host_id".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--hostname") {
                        obj.insert("hostname".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--port") {
                        obj.insert("port".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--user") {
                        obj.insert("username".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--work-dir") {
                        obj.insert("remote_work_dir".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--python") {
                        obj.insert("remote_python".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--host-key-policy") {
                        obj.insert("host_key_policy".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--known-hosts") {
                        obj.insert("known_hosts_path".to_owned(), Value::String(resolve_abs_path_str(&v)));
                    }
                    if let Some(v) = flag_value(rest, "--connect-timeout").or_else(|| opts.timeout_s.map(|n| n.to_string())) {
                        obj.insert("connect_timeout_s".to_owned(), Value::String(v));
                    }
                    if rest.iter().any(|a| a == "--default") {
                        obj.insert("set_as_default_mode".to_owned(), Value::String("true".to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.ssh.configure".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "ssh-probe" => {
                    let rest = &args[1..];
                    let mut obj = Map::new();
                    if let Some(v) = flag_value(rest, "--host") {
                        obj.insert("host_id".to_owned(), Value::String(v));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.ssh.probe".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                _ => return Err(format!("unknown studio subcommand: {sub}")),
            }
        }
        "secrets" | "sec" => {
            let sub = args.first().map(String::as_str).unwrap_or("status");
            match sub {
                "status" | "st" | "ls" => {
                    let rest = if args.len() > 1 { &args[1..] } else { &[] };
                    let mut obj = Map::new();
                    if let Some(slot) = flag_value(rest, "--slot").or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned()) {
                        obj.insert("slot".to_owned(), Value::String(slot));
                    }
                    DispatchPlan::Rpc {
                        method: "secrets.status".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "set" => {
                    let slot = args
                        .get(1)
                        .filter(|a| !a.starts_with("--"))
                        .cloned()
                        .ok_or("usage: dataforge secrets set <slot> (--stdin | --value-file <path>)")?;
                    let rest = &args[2..];
                    if rest.iter().any(|a| a == "--value" || a.starts_with("--value=")) {
                        return Err("Refusing --value on CLI argv (exposes secret in process list/shell history); pass --stdin or --value-file <path> instead.".to_owned());
                    }
                    let secret_val = if rest.iter().any(|a| a == "--stdin") {
                        let mut buf = String::new();
                        std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
                            .map_err(|e| format!("failed reading --stdin: {e}"))?;
                        buf.trim().to_owned()
                    } else if let Some(path_str) = flag_value(rest, "--value-file") {
                        let raw = std::fs::read_to_string(&path_str)
                            .map_err(|e| format!("failed reading --value-file '{path_str}': {e}"))?;
                        raw.trim().to_owned()
                    } else {
                        return Err("usage: dataforge secrets set <slot> (--stdin | --value-file <path>)".to_owned());
                    };
                    if secret_val.is_empty() {
                        return Err("Secret value cannot be empty".to_owned());
                    }
                    DispatchPlan::Rpc {
                        method: "secrets.set".to_owned(),
                        payload: serde_json::json!({
                            "slot": slot,
                            "value": secret_val,
                        }),
                    }
                }
                "delete" | "del" | "rm" => {
                    let slot = args
                        .get(1)
                        .filter(|a| !a.starts_with("--"))
                        .cloned()
                        .ok_or("usage: dataforge secrets delete <slot>")?;
                    DispatchPlan::Rpc {
                        method: "secrets.delete".to_owned(),
                        payload: serde_json::json!({ "slot": slot }),
                    }
                }
                _ => return Err(format!("unknown secrets subcommand: {sub}")),
            }
        }
        "diag" | "doctor" => {
            let sub = if cmd == "doctor" && args.is_empty() {
                "doctor"
            } else {
                args.first().map(String::as_str).unwrap_or("status")
            };
            match sub {
                "status" => DispatchPlan::Rpc { method: "diagnostics.status".to_owned(), payload: serde_json::json!({}) },
                "doctor" => DispatchPlan::Rpc { method: "diagnostics.doctor".to_owned(), payload: serde_json::json!({}) },
                "verify" => {
                    let kind = args.get(1).ok_or("usage: dataforge diag verify <run|artifact> <id>")?;
                    let id = args.get(2).ok_or("usage: dataforge diag verify <run|artifact> <id>")?;
                    DispatchPlan::Rpc {
                        method: "diagnostics.verify".to_owned(),
                        payload: serde_json::json!({ "kind": kind, "identifier": id }),
                    }
                }
                "fix" => {
                    let rest = &args[1..];
                    let phrase = flag_value(rest, "--confirm")
                        .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
                        .ok_or("usage: dataforge --yes diag fix --confirm REVALIDATE_STALE_CACHE_MAPPINGS --expected <N>")?;
                    let expected_raw = flag_value(rest, "--expected")
                        .or_else(|| args.get(2).filter(|a| !a.starts_with("--")).cloned())
                        .ok_or("usage: dataforge --yes diag fix --confirm REVALIDATE_STALE_CACHE_MAPPINGS --expected <N>")?;
                    let expected_count: usize = expected_raw
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid --expected count '{expected_raw}': expected non-negative integer"))?;
                    DispatchPlan::Rpc {
                        method: "diagnostics.fix_safe".to_owned(),
                        payload: serde_json::json!({
                            "confirmation": phrase,
                            "expected_count": expected_count,
                        }),
                    }
                }
                _ => return Err(format!("unknown diag subcommand: {sub}")),
            }
        }
        "eval" => {
            let sub = args.first().map(String::as_str).unwrap_or("runs");
            match sub {
                "runs" | "wait" | "export" | "weights" | "vector" | "adapter" => {
                    let mapped = if sub == "adapter" { "compare-adapter" } else { sub };
                    let mut delegated = Vec::with_capacity(args.len().max(1));
                    delegated.push(mapped.to_owned());
                    if args.len() > 1 {
                        delegated.extend_from_slice(&args[1..]);
                    }
                    return build_command_dispatch("studio", &delegated, opts);
                }
                "steer" => DispatchPlan::Rpc {
                    method: "studio.steering.compare".to_owned(),
                    payload: build_steering_compare_payload(args.get(1..).unwrap_or(&[]))?,
                },
                _ => return Err(format!("unknown eval subcommand: {sub}")),
            }
        }
        "plugin" | "plugins" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => DispatchPlan::Rpc { method: "plugin.list".to_owned(), payload: serde_json::json!({}) },
                "dev" => {
                    let raw = args.get(1).ok_or("usage: dataforge --yes plugin dev <on|off>")?;
                    let enabled = parse_bool_str(raw, "usage: dataforge --yes plugin dev <on|off>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.developer_mode.set".to_owned(),
                        payload: serde_json::json!({ "enabled": enabled }),
                    }
                }
                "invoke" => {
                    let plugin_id = args.get(1).ok_or("usage: dataforge plugin invoke <plugin_id> [json_payload]")?;
                    let payload = parse_json_arg(args.get(2).map(String::as_str))?;
                    DispatchPlan::Rpc {
                        method: "plugin.invoke".to_owned(),
                        payload: serde_json::json!({ "plugin_id": plugin_id, "payload": payload }),
                    }
                }
                "repo-inspect" => {
                    let url = args.get(1).ok_or("usage: dataforge plugin repo-inspect <repository_url>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.repository.inspect".to_owned(),
                        payload: serde_json::json!({ "repository_url": url }),
                    }
                }
                "repo-install" => {
                    let payload = if is_json_or_stdin(args.get(1)) {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let rest = &args[1..];
                        let url = flag_value(rest, "--url")
                            .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
                            .ok_or("usage: dataforge --yes plugin repo-install <url> --rev <sha> --manifest-sha <sha256> --tree-sha <sha256>")?;
                        let rev = flag_value(rest, "--rev")
                            .or_else(|| flag_value(rest, "--revision"))
                            .ok_or("--rev <sha> required for plugin repo-install")?;
                        let manifest_sha = flag_value(rest, "--manifest-sha")
                            .or_else(|| flag_value(rest, "--manifest-sha256"))
                            .ok_or("--manifest-sha <sha256> required for plugin repo-install")?;
                        let tree_sha = flag_value(rest, "--tree-sha")
                            .or_else(|| flag_value(rest, "--tree-sha256"))
                            .ok_or("--tree-sha <sha256> required for plugin repo-install")?;
                        serde_json::json!({
                            "repository_url": url,
                            "revision": rev,
                            "manifest_sha256": manifest_sha,
                            "tree_sha256": tree_sha,
                        })
                    };
                    DispatchPlan::Rpc {
                        method: "plugin.repository.install".to_owned(),
                        payload,
                    }
                }
                "cap-install" => {
                    let cap = args.get(1).ok_or("usage: dataforge --yes plugin cap-install <documents|asr> [--consent]")?;
                    let consent = args[2..]
                        .iter()
                        .any(|a| matches!(a.as_str(), "--consent" | "--network-consent"));
                    DispatchPlan::Rpc {
                        method: "plugin.capability.install".to_owned(),
                        payload: serde_json::json!({
                            "capability": cap,
                            "network_consent": consent,
                        }),
                    }
                }
                "install-status" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin install-status <install_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.install.status".to_owned(),
                        payload: serde_json::json!({ "install_id": id }),
                    }
                }
                "install-wait" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin install-wait <install_id>")?;
                    DispatchPlan::Wait {
                        kind: WaitKind::PluginInstall,
                        id: id.clone(),
                    }
                }
                "cap-path" => {
                    let key = args.get(1).ok_or("usage: dataforge plugin cap-path <docling_artifacts|asr_model> <path>")?;
                    let path = args.get(2).ok_or("usage: dataforge plugin cap-path <docling_artifacts|asr_model> <path>")?;
                    DispatchPlan::Rpc {
                        method: "capability.path.set".to_owned(),
                        payload: serde_json::json!({
                            "key": key,
                            "path": resolve_abs_path_str(path),
                        }),
                    }
                }
                "trust" => {
                    let id = args.get(1).ok_or("usage: dataforge --yes plugin trust <plugin_id> <repository_url> <revision>")?;
                    let url = args.get(2).ok_or("usage: dataforge --yes plugin trust <plugin_id> <repository_url> <revision>")?;
                    let rev = args.get(3).ok_or("usage: dataforge --yes plugin trust <plugin_id> <repository_url> <revision>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.trust_revision".to_owned(),
                        payload: serde_json::json!({
                            "plugin_id": id,
                            "repository_url": url,
                            "revision": rev,
                        }),
                    }
                }
                "enable" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin enable <plugin_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.set_enabled".to_owned(),
                        payload: serde_json::json!({ "plugin_id": id, "enabled": true }),
                    }
                }
                "disable" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin disable <plugin_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.set_enabled".to_owned(),
                        payload: serde_json::json!({ "plugin_id": id, "enabled": false }),
                    }
                }
                "rm" | "remove" => {
                    let id = args.get(1).ok_or("usage: dataforge --yes plugin rm <plugin_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.remove".to_owned(),
                        payload: serde_json::json!({ "plugin_id": id }),
                    }
                }
                _ => return Err(format!("unknown plugin subcommand: {sub}")),
            }
        }
        other => return Err(format!("unknown command '{other}'. Run `dataforge --help` or `dataforge schema`.")),
    };

    if let DispatchPlan::Rpc {
        ref method,
        ref mut payload,
    } = plan
    {
        maybe_inject_workspace(method, payload, opts.workspace.as_deref());
    }
    if let DispatchPlan::LiveOp {
        ref mut payload, ..
    } = plan
    {
        payload["dryRun"] = Value::Bool(opts.dry_run);
    }
    Ok(plan)
}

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
    fn connect(opts: &CliGlobalOpts, allow_launch: bool) -> Result<Self, ErrorDetail> {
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
    let deadline = Instant::now() + timeout;
    // Sidecar owns the child and kills/reaps it on every early return.
    let mut sidecar = Sidecar::spawn_until(executable, deadline)?;
    let response = sidecar.request_payload_until(method, payload, deadline)?;
    sidecar.graceful_shutdown_until(deadline.min(Instant::now() + crate::SHUTDOWN_TIMEOUT))?;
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
          _values 'option' --headless --launch --workspace --actor --no-follow --max-bytes --timeout --print-config --help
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
      COMPREPLY=( $(compgen -W "--headless --launch --workspace --actor --no-follow --max-bytes --timeout --print-config --help" -- "$cur") )
      ;;
    --print-config)
      COMPREPLY=( $(compgen -W "claude cursor vscode antigravity codex" -- "$cur") )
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
  complete -c $bin -f -n "__fish_seen_subcommand_from mcp" -a "--headless --launch --workspace --actor --no-follow --max-bytes --timeout --print-config --help"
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

fn emit_value(opts: &CliGlobalOpts, val: &Value) {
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

fn emit_error_detail(json_mode: bool, compact: bool, detail: &ErrorDetail) {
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
  mcp [--headless] [--launch] [--workspace PATH] [--print-config]
                        Run DataForge MCP server over stdio (or print client config)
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
mod tests {
    use super::*;

    #[test]
    fn windows_launchers_quote_the_installed_executable_and_force_cli_mode() {
        assert_eq!(windows_launcher(Path::new(r"C:\Program Files\DataForge\dataforge.exe")).unwrap(),
            "@echo off\r\nsetlocal DisableDelayedExpansion\r\n\"C:\\Program Files\\DataForge\\dataforge.exe\" --cli %*\r\n");
        assert!(windows_launcher(Path::new("bad\npath")).is_err());
        assert!(windows_launcher(Path::new(r"C:\100%\app.exe"))
            .unwrap()
            .contains("100%%"));
    }

    #[test]
    fn cli_installation_is_idempotent_and_rejects_tampered_launchers() {
        let root = std::env::temp_dir().join(format!("df-cli-install-{}", Uuid::new_v4()));
        let first = cli_install_link_sync(Some(&root)).unwrap();
        assert!(first.dataforge_installed && first.dforge_installed && first.conflict.is_none());
        let second = cli_install_link_sync(Some(&root)).unwrap();
        assert!(second.dataforge_installed && second.dforge_installed);
        let launcher = root.join(cli_launcher_name("dforge"));
        #[cfg(unix)]
        assert!(fs::symlink_metadata(&launcher)
            .unwrap()
            .file_type()
            .is_symlink());
        fs::remove_file(&launcher).unwrap();
        fs::write(&launcher, "unrelated executable").unwrap();
        let tampered = cli_install_status_sync(Some(&root)).unwrap();
        assert!(!tampered.dforge_installed && tampered.conflict.is_some());
        assert!(cli_install_link_sync(Some(&root)).is_err());
        assert_eq!(
            fs::read_to_string(&launcher).unwrap(),
            "unrelated executable"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn live_requests_serialize_borrowed_payloads_without_wire_changes() {
        let payload = serde_json::json!({"nested": [true, null, "Tiếng Việt\n\""], "blob": "x".repeat(100_000)});
        let request = LiveRequest {
            id: "id-1".to_owned(), op: "live.rpc", payload: &payload,
            protocol: LIVE_PROTOCOL, token: "test-token",
        };
        let expected = serde_json::json!({
            "id": "id-1", "op": "live.rpc", "payload": payload,
            "protocol": LIVE_PROTOCOL, "token": "test-token",
        });
        assert_eq!(serde_json::to_vec(&request).unwrap(), serde_json::to_vec(&expected).unwrap());
    }

    #[test]
    fn endpoints_are_loopback_only_and_expired_requests_never_poll_or_connect() {
        for host in ["127.0.0.1", "127.1.2.3", "::1"] {
            assert!(live_endpoint(host, 1234).is_ok());
        }
        for host in [
            "0.0.0.0",
            "192.168.1.1",
            "8.8.8.8",
            "example.com",
            "::",
            "::ffff:192.168.1.1",
        ] {
            assert!(live_endpoint(host, 1234).is_err());
        }
        let deadline = Instant::now() - Duration::from_millis(1);
        let opts = CliGlobalOpts::default();
        assert_eq!(
            LiveConn::connect_until(&opts, true, deadline)
                .err()
                .unwrap()
                .exit_code,
            5
        );
        assert_eq!(
            call_rpc_value_until(
                &opts,
                "job.status",
                serde_json::json!({}),
                None,
                true,
                deadline
            )
            .unwrap_err()
            .code,
            "DF_WAIT_TIMEOUT"
        );
    }

    #[test]
    fn live_deadline_covers_blocked_writes_trickled_bytes_and_late_success() {
        for trickle in [false, true] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (mut server, _) = listener.accept().unwrap();
            let peer = thread::spawn(move || {
                let mut request = String::new();
                BufReader::new(server.try_clone().unwrap())
                    .read_line(&mut request)
                    .unwrap();
                if !trickle {
                    thread::sleep(Duration::from_millis(120));
                }
                for byte in b"{\"ok\":true,\"result\":{\"state\":\"COMPLETE\"}}\n" {
                    if server.write_all(&[*byte]).is_err() {
                        break;
                    }
                    if trickle {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            });
            let start = Instant::now();
            let mut conn = LiveConn {
                stream,
                token: "test".to_owned(),
                deadline: start + Duration::from_millis(60),
            };
            assert_eq!(
                conn.request("live.rpc", serde_json::json!({}))
                    .unwrap_err()
                    .exit_code,
                5
            );
            assert!(start.elapsed() < Duration::from_secs(1));
            drop(conn);
            peer.join().unwrap();
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let peer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(800));
            drop(server);
        });
        let start = Instant::now();
        let mut conn = LiveConn {
            stream,
            token: "test".to_owned(),
            deadline: start + Duration::from_millis(500),
        };
        assert_eq!(
            conn.request(
                "live.rpc",
                serde_json::json!({"large":"x".repeat(4 * 1024 * 1024)})
            )
            .unwrap_err()
            .exit_code,
            5
        );
        assert!(start.elapsed() < Duration::from_secs(2));
        peer.join().unwrap();
    }

    #[test]
    fn embedded_secret_commands_are_redacted_in_single_batch_dry_run_and_errors() {
        let live = LiveState::default();
        let prefs = std::sync::Mutex::new(crate::WorkspacePreference::default());
        let handler = |_: &str, payload: &Value| -> Result<Value, String> {
            Err(format!("backend echoed {payload}"))
        };
        let target = RpcTarget::Mock {
            preferences: &prefs,
            handler: &handler,
        };
        for (mode, command) in [
            ("batch", r#"[{"method":"\u0073ecrets.set","payload":{"slot":"hf","value":"UNIQUE_CREDENTIAL"}}]"#),
            ("single", r#"--dry-run batch '[{"method":"\u0073ecrets.set","payload":{"slot":"hf","value":"UNIQUE_CREDENTIAL"}}]'"#),
            ("batch", r#"{"method":"\u0073ecrets.set","payload":{"slot":"hf","value":"UNIQUE_CREDENTIAL"}}"#),
            ("single", r#"--dry-run rpc health.ping '{"extra":[{"\u0074oken":"UNIQUE_CREDENTIAL"}]}'"#),
            (
                "single",
                r#"--dry-run rpc secrets.set '{"slot":"hf","value":"UNIQUE_CREDENTIAL"}'"#,
            ),
            (
                "single",
                r#"rpc studio.hf.auth '{"token":"UNIQUE_CREDENTIAL"}'"#,
            ),
            ("single", r#"--invalid-token UNIQUE_CREDENTIAL"#),
            ("single", r#"rpc secrets.set 'UNIQUE_CREDENTIAL"#),
            (
                "single",
                r#"--dry-run batch '[{"method":"secrets.set","payload":{"slot":"hf","value":"UNIQUE_CREDENTIAL"}}]'"#,
            ),
            (
                "batch",
                r#"[{"method":"studio.hf.auth","payload":{"token":"UNIQUE_CREDENTIAL"}}]"#,
            ),
            (
                "batch",
                "rpc studio.hf.auth '{\"token\":\"UNIQUE_CREDENTIAL\"}'\nhelp",
            ),
        ] {
            let result = run_embedded_cli_command(command, mode, "test", false, &live, &target);
            assert!(
                !serde_json::to_string(&result)
                    .unwrap()
                    .contains("UNIQUE_CREDENTIAL"),
                "leaked via {mode}: {command}"
            );
            assert!(result.command.contains("REDACTED"));
        }
    }

    #[test]
    fn hf_search_uses_global_limit_after_cli_parsing() {
        for args in [
            vec!["--limit", "7", "studio", "hf-search", "Qwen"],
            vec!["studio", "hf-search", "Qwen", "--limit", "7"],
        ] {
            let args: Vec<String> = args.into_iter().map(str::to_owned).collect();
            let (opts, rest) = parse_global_opts(&args).unwrap();
            match build_command_dispatch(&rest[0], &rest[1..], &opts).unwrap() {
                DispatchPlan::Rpc { method, payload } => {
                    assert_eq!(method, "studio.hf.search");
                    assert_eq!(payload["limit"], 7);
                }
                _ => panic!("expected HF search RPC"),
            }
        }
    }

    #[test]
    fn dry_run_flag_reaches_live_workspace_and_ui_operations() {
        let opts = CliGlobalOpts {
            dry_run: true,
            ..CliGlobalOpts::default()
        };
        for (cmd, args) in [
            ("ws", vec!["init", "/not-created"]),
            ("go", vec!["studio"]),
            ("gpu", vec!["on"]),
        ] {
            let args: Vec<String> = args.into_iter().map(str::to_owned).collect();
            match build_command_dispatch(cmd, &args, &opts).unwrap() {
                DispatchPlan::LiveOp { payload, .. } => assert_eq!(payload["dryRun"], true),
                _ => panic!("expected live operation"),
            }
        }
    }

    #[test]
    fn headless_background_operations_fail_even_with_confirmation() {
        let mut opts = CliGlobalOpts {
            headless: true,
            yes: true,
            workspace: Some("/tmp/headless-policy".to_owned()),
            ..CliGlobalOpts::default()
        };
        for (method, payload) in [
            (
                "studio.finetune.launch",
                serde_json::json!({"base_model":"Qwen/test", "manifest_artifact_id":"manifest"}),
            ),
            (
                "plugin.repository.install",
                serde_json::json!({"repository_url":"https://example.com/plugin", "revision":"a".repeat(40), "manifest_sha256":"b".repeat(64), "tree_sha256":"c".repeat(64)}),
            ),
            (
                "plugin.capability.install",
                serde_json::json!({"capability":"asr"}),
            ),
        ] {
            assert_eq!(
                call_rpc_value(&opts, method, payload.clone(), None, false)
                    .unwrap_err()
                    .code,
                "DF_HEADLESS_ASYNC_UNSUPPORTED"
            );
            opts.dry_run = true;
            assert_eq!(
                call_rpc_value(&opts, method, payload, None, false).unwrap()["dryRun"],
                true
            );
            opts.dry_run = false;
            // The lower-level entry point must reject before trying to spawn even a missing executable.
            assert_eq!(
                run_headless_sidecar_at(
                    Path::new("/missing-sidecar"),
                    method,
                    &serde_json::json!({}),
                    Duration::from_secs(1)
                )
                .unwrap_err()
                .0,
                "DF619"
            );
        }
    }

    #[test]
    fn headless_job_submission_resume_and_retry_fail_before_spawning_a_worker() {
        let mut opts = CliGlobalOpts {
            headless: true,
            workspace: Some("/tmp/headless-policy".to_owned()),
            ..CliGlobalOpts::default()
        };
        for (method, payload) in [
            (
                "job.submit",
                serde_json::json!({"materialization_id": "m1", "profile": "media"}),
            ),
            (
                "job.submit",
                serde_json::json!({"materialization_id": "m1", "profile": "document"}),
            ),
            (
                "job.submit",
                serde_json::json!({"materialization_id": "m1", "profile": "text"}),
            ),
            ("job.resume", serde_json::json!({"job_id": "job-1"})),
            ("job.retry", serde_json::json!({"job_id": "job-1"})),
        ] {
            let error = call_rpc_value(&opts, method, payload.clone(), None, false).unwrap_err();
            assert_eq!(error.code, "DF_HEADLESS_ASYNC_UNSUPPORTED");
            assert_eq!(error.exit_code, 2);
            opts.dry_run = true;
            assert_eq!(
                call_rpc_value(&opts, method, payload, None, false).unwrap()["dryRun"],
                true
            );
            opts.dry_run = false;
        }
    }

    #[test]
    fn headless_dry_run_redacts_secrets_without_starting_sidecar() {
        let opts = CliGlobalOpts {
            headless: true,
            dry_run: true,
            workspace: Some("/tmp/ws-preview".to_owned()),
            ..CliGlobalOpts::default()
        };
        for (method, payload, field) in [
            (
                "secrets.set",
                serde_json::json!({"slot": "ssh_key:default", "value": "preview-secret"}),
                "value",
            ),
            (
                "studio.hf.auth",
                serde_json::json!({"action": "set", "token": "preview-secret"}),
                "token",
            ),
        ] {
            let preview = call_rpc_value(&opts, method, payload, None, false).unwrap();
            assert_eq!(preview["headless"], true);
            assert_eq!(preview["dryRun"], true);
            assert_eq!(preview["normalizedPayload"][field], "[REDACTED]");
            assert_eq!(preview["normalizedPayload"]["workspace"], "/tmp/ws-preview");
            assert!(!preview.to_string().contains("preview-secret"));
        }
        for extra in [
            serde_json::json!({"token": "preview-secret"}),
            serde_json::json!([{"nested": [{"password": "preview-secret"}]}]),
        ] {
            let preview = call_rpc_value(&opts, "health.ping", serde_json::json!({"extra": extra}), None, false).unwrap();
            assert!(!preview.to_string().contains("preview-secret"));
            assert!(preview.to_string().contains("REDACTED"));
        }
    }

    #[test]
    fn parses_global_flags_before_and_after_subcommand() {
        let raw: Vec<String> = ["-c", "--no-follow", "rev", "ls", "--state", "OPEN", "--actor", "codex"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let (opts, rest) = parse_global_opts(&raw).unwrap();
        assert!(opts.compact);
        assert!(opts.json_output);
        assert!(opts.no_follow);
        assert_eq!(opts.actor, "codex");
        assert_eq!(rest, vec!["rev", "ls", "--state", "OPEN"]);
    }

    #[test]
    fn parses_v2_global_flags_and_forwards_limit_to_subcommands() {
        let raw: Vec<String> = [
            "-c",
            "--fields",
            "datasets.id,datasets.name",
            "--max-bytes=512",
            "--summary",
            "--dry-run",
            "-y",
            "ds",
            "ls",
            "--limit",
            "5",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let (opts, rest) = parse_global_opts(&raw).unwrap();
        assert_eq!(opts.fields, vec!["datasets.id", "datasets.name"]);
        assert_eq!(opts.limit, Some(5));
        assert_eq!(opts.max_bytes, Some(512));
        assert!(opts.summary);
        assert!(opts.dry_run);
        assert!(opts.yes);
        assert_eq!(rest, vec!["ds", "ls"]);

        match build_command_dispatch(&rest[0], &rest[1..], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "dataset.list");
                assert_eq!(payload["limit"], "5");
            }
            _ => panic!("expected Rpc"),
        }
    }

    #[test]
    fn output_filters_borrow_unmodified_results_and_preserve_filter_order() {
        let sample = serde_json::json!({
            "rows": [{"id": 1, "blob": "x".repeat(100_000)}, {"id": 2}],
            "_truncated": "existing metadata",
        });
        let mut opts = CliGlobalOpts::default();
        assert!(matches!(apply_output_filters(&sample, &opts), Cow::Borrowed(v) if std::ptr::eq(v, &sample)));
        opts.max_bytes = Some(200_000);
        assert!(matches!(apply_output_filters(&sample, &opts), Cow::Borrowed(_)));

        opts.max_bytes = None;
        opts.limit = Some(1);
        opts.fields = vec!["rows.id".to_owned(), "_truncated.rows.total".to_owned()];
        let projected = apply_output_filters(&sample, &opts);
        assert_eq!(projected.as_ref(), &serde_json::json!({
            "rows": [{"id": 1}], "_truncated": {"rows": {"total": 2}},
        }));
        assert_eq!(sample["rows"].as_array().unwrap().len(), 2);
        assert_eq!(sample["_truncated"], "existing metadata");

        opts.summary = true;
        opts.fields = vec!["rowsCount".to_owned(), "rowsPreview.id".to_owned()];
        assert_eq!(apply_output_filters(&sample, &opts).as_ref(), &serde_json::json!({
            "rowsCount": 2, "rowsPreview": [{"id": 1}],
        }));
    }

    #[test]
    fn output_filters_project_fields_limit_arrays_summarize_and_bound_bytes_utf8_safely() {
        let sample = serde_json::json!({
            "workspace": "/tmp/ws",
            "datasets": [
                { "id": "d1", "name": "Một", "extra": "ignored-1" },
                { "id": "d2", "name": "Hai", "extra": "ignored-2" },
                { "id": "d3", "name": "Ba", "extra": "ignored-3" },
                { "id": "d4", "name": "Bốn", "extra": "ignored-4" }
            ]
        });

        let mut f_opts = CliGlobalOpts::default();
        f_opts.fields = vec!["datasets.id".to_owned(), "datasets.name".to_owned()];
        let projected = apply_output_filters(&sample, &f_opts);
        assert!(projected.get("workspace").is_none());
        assert_eq!(projected["datasets"].as_array().unwrap().len(), 4);
        assert_eq!(projected["datasets"][0]["id"], "d1");
        assert_eq!(projected["datasets"][0]["name"], "Một");
        assert!(projected["datasets"][0].get("extra").is_none());

        let mut l_opts = CliGlobalOpts::default();
        l_opts.limit = Some(2);
        let limited = apply_output_filters(&sample, &l_opts);
        assert_eq!(limited["datasets"].as_array().unwrap().len(), 2);
        assert_eq!(limited["_truncated"]["datasets"]["shown"], 2);
        assert_eq!(limited["_truncated"]["datasets"]["total"], 4);

        let mut s_opts = CliGlobalOpts::default();
        s_opts.summary = true;
        let summarized = apply_output_filters(&sample, &s_opts);
        assert_eq!(summarized["datasetsCount"], 4);
        assert_eq!(summarized["datasetsPreview"].as_array().unwrap().len(), 3);

        let big = serde_json::json!({
            "note": "Tiếng Việt có dấu: đỗ đại học và tối ưu hóa ngữ cảnh cho AI agent ".repeat(12)
        });
        let mut b_opts = CliGlobalOpts::default();
        b_opts.max_bytes = Some(190);
        let bounded = apply_output_filters(&big, &b_opts);
        let encoded = serde_json::to_string(&bounded).unwrap();
        assert!(encoded.len() <= 190, "encoded bytes {} exceeded 190", encoded.len());
        assert_eq!(bounded["_truncated"], true);
        assert!(serde_json::from_str::<Value>(&encoded).is_ok());
    }

    #[test]
    fn agent_brief_stays_compact_and_covers_core_v2_primitives() {
        let brief = agent_brief_text();
        assert!(brief.len() < 2200, "brief too long: {} bytes", brief.len());
        for needle in ["schema", "--dry-run", "--yes", "--fields", "$steps", "Exit codes"] {
            assert!(brief.contains(needle), "agent_brief missing '{needle}'");
        }
    }

    #[test]
    fn builds_short_alias_dispatch_plans() {
        let opts = CliGlobalOpts::default();
        let go_plan = build_command_dispatch(
            "go",
            &["review".into(), "--query".into(), "item=rev-1".into(), "--split".into(), "datasets".into()],
            &opts,
        )
        .unwrap();
        match go_plan {
            DispatchPlan::LiveOp { op, payload } => {
                assert_eq!(op, "live.ui.navigate");
                assert_eq!(payload["route"], "review");
                assert_eq!(payload["query"], "item=rev-1");
                assert_eq!(payload["split"], "datasets");
            }
            _ => panic!("expected LiveOp"),
        }

        let gpu_plan = build_command_dispatch(
            "gpu",
            &["off".into(), "--target".into(), "local:mps".into()],
            &opts,
        )
        .unwrap();
        match gpu_plan {
            DispatchPlan::LiveOp { op, payload } => {
                assert_eq!(op, "live.ui.gpu");
                assert_eq!(payload["power"], "off");
                assert_eq!(payload["target"], "local:mps");
            }
            _ => panic!("expected LiveOp"),
        }
    }

    #[test]
    fn parses_batch_json_array_and_ndjson() {
        let arr = r#"[{"op":"live.ui.navigate","route":"studio"},{"op":"live.rpc","method":"studio.overview"}]"#;
        assert_eq!(parse_batch_ops(arr).unwrap().len(), 2);

        let ndjson = "{\"op\":\"live.ping\"}\n{\"op\":\"live.ui.gpu\",\"power\":\"on\"}\n";
        assert_eq!(parse_batch_ops(ndjson).unwrap().len(), 2);
    }

    #[test]
    fn cli_rejects_duplicate_object_keys_in_rpc_and_batch_input() {
        let raw = r#"{"pro_config":{"seed":1,"s\u0065ed":2}}"#;
        let error = parse_json_arg(Some(raw)).unwrap_err();
        assert_eq!(classify_error(&error).code, "DF618");

        let step = format!(r#"{{"method":"studio.estimate_vram","payload":{raw}}}"#);
        for batch in [step.clone(), format!("[{step}]")] {
            let error = parse_batch_ops(&batch).unwrap_err();
            assert_eq!(classify_error(&error).code, "DF618");
        }
    }

    #[test]
    fn completions_cover_major_shells() {
        assert!(zsh_completions().contains("_dataforge"));
        assert!(bash_completions().contains("complete -F _dataforge_complete"));
        assert!(fish_completions().contains("dforge"));
    }

    #[test]
    fn splits_shell_words_and_dispatches_new_studio_colab_commands() {
        let words = split_shell_words(r#"studio cell --code "print('hi \"df\"')" --mode local"#).unwrap();
        assert_eq!(words, vec!["studio", "cell", "--code", "print('hi \"df\"')", "--mode", "local"]);
        assert!(split_shell_words("studio cell 'unclosed").is_err());

        let opts = CliGlobalOpts::default();
        match build_command_dispatch("studio", &words[1..], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.colab.exec_cell");
                assert_eq!(payload["execution_mode"], "local");
                assert!(payload["code"].as_str().unwrap().contains("print"));
            }
            _ => panic!("expected Rpc"),
        }
        match build_command_dispatch("studio", &["disconnect".into()], &opts).unwrap() {
            DispatchPlan::Rpc { method, .. } => assert_eq!(method, "studio.colab.disconnect"),
            _ => panic!("expected Rpc"),
        }
        match build_command_dispatch("studio", &["nb".into(), "--model".into(), "unsloth/Qwen3-0.6B".into()], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.notebook.export");
                assert_eq!(payload["base_model"], "unsloth/Qwen3-0.6B");
            }
            _ => panic!("expected Rpc"),
        }
        assert!(help_text().contains("RPC method index"));
        assert!(help_text().contains("cell|disconnect|nb"));
        assert!(help_text().contains("hf-status|hf-auth|hf-search|hf-pull|hf-push|ssh-config|ssh-probe"));
        assert!(help_text().contains("secrets|sec status"));

        match build_command_dispatch("studio", &["hf-status".into(), "--verify".into()], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.hf.status");
                assert_eq!(payload["verify"], "true");
            }
            _ => panic!("expected studio.hf.status Rpc"),
        }
        std::env::set_var("DF_TEST_HF_TOK", "hf_env_test_123456");
        match build_command_dispatch(
            "studio",
            &["hf-auth".into(), "set".into(), "--token-env".into(), "DF_TEST_HF_TOK".into()],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.hf.auth");
                assert_eq!(payload["action"], "set");
                assert_eq!(payload["token"], "hf_env_test_123456");
            }
            _ => panic!("expected studio.hf.auth Rpc"),
        }
        std::env::remove_var("DF_TEST_HF_TOK");

        match build_command_dispatch(
            "studio",
            &["hf-search".into(), "Qwen2.5".into(), "--kind".into(), "model".into(), "--limit".into(), "5".into()],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.hf.search");
                assert_eq!(payload["query"], "Qwen2.5");
                assert_eq!(payload["limit"], "5");
            }
            _ => panic!("expected studio.hf.search Rpc"),
        }
        let sha40 = "0123456789abcdef0123456789abcdef01234567";
        match build_command_dispatch(
            "studio",
            &["hf-pull".into(), "Qwen/Qwen2.5-0.5B".into(), "--revision".into(), sha40.into()],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.hf.pull");
                assert_eq!(payload["revision"], sha40);
            }
            _ => panic!("expected studio.hf.pull Rpc"),
        }
        match build_command_dispatch(
            "studio",
            &[
                "hf-push".into(),
                "user/my-lora".into(),
                "--kind".into(),
                "lora_adapter".into(),
                "--run".into(),
                "ft-1".into(),
                "--public".into(),
            ],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.hf.push");
                assert_eq!(payload["confirmation"], "PUSH_HUGGINGFACE_HUB");
                assert_eq!(payload["private"], "false");
                assert_eq!(payload["run_id"], "ft-1");
            }
            _ => panic!("expected studio.hf.push Rpc"),
        }
    }

    #[test]
    fn dispatches_all_v2_shortcuts_and_eval_aliases() {
        let mut h_opts = CliGlobalOpts::default();
        h_opts.headless = true;
        match build_command_dispatch("ws", &["init".into(), "/tmp/ws-new".into()], &h_opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "workspace.init");
                assert_eq!(payload["workspace"], resolve_abs_path_str("/tmp/ws-new"));
            }
            _ => panic!("expected workspace.init Rpc in headless mode"),
        }

        let opts = CliGlobalOpts::default();
        match build_command_dispatch("ws", &["init".into(), "/tmp/ws-new".into()], &opts).unwrap() {
            DispatchPlan::LiveOp { op, payload } => {
                assert_eq!(op, "live.workspace.open");
                assert_eq!(payload["init"], true);
            }
            _ => panic!("expected live.workspace.open LiveOp"),
        }

        match build_command_dispatch(
            "diag",
            &[
                "fix".into(),
                "--confirm".into(),
                "REVALIDATE_STALE_CACHE_MAPPINGS".into(),
                "--expected".into(),
                "3".into(),
            ],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "diagnostics.fix_safe");
                assert_eq!(payload["confirmation"], "REVALIDATE_STALE_CACHE_MAPPINGS");
                assert_eq!(payload["expected_count"], 3);
            }
            _ => panic!("expected diagnostics.fix_safe"),
        }

        let plugin_cases: &[(&[&str], &str)] = &[
            (&["dev", "on"], "plugin.developer_mode.set"),
            (&["invoke", "demo", r#"{"x":1}"#], "plugin.invoke"),
            (&["repo-inspect", "https://example.com/p.git"], "plugin.repository.inspect"),
            (
                &[
                    "repo-install",
                    "https://example.com/p.git",
                    "--rev",
                    "abc",
                    "--manifest-sha",
                    "m1",
                    "--tree-sha",
                    "t1",
                ],
                "plugin.repository.install",
            ),
            (&["cap-install", "documents", "--consent"], "plugin.capability.install"),
            (&["install-status", "inst-1"], "plugin.install.status"),
            (&["cap-path", "asr_model", "/tmp/asr"], "capability.path.set"),
            (&["trust", "demo", "https://example.com/p.git", "abc"], "plugin.trust_revision"),
            (&["enable", "demo"], "plugin.set_enabled"),
            (&["disable", "demo"], "plugin.set_enabled"),
            (&["rm", "demo"], "plugin.remove"),
        ];
        for (argv, expected_method) in plugin_cases {
            let owned: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
            match build_command_dispatch("plugin", &owned, &opts).unwrap() {
                DispatchPlan::Rpc { method, .. } => assert_eq!(method, *expected_method),
                _ => panic!("expected Rpc for plugin {:?}", argv),
            }
        }
        match build_command_dispatch("plugin", &["install-wait".into(), "inst-9".into()], &opts).unwrap() {
            DispatchPlan::Wait { kind, id } => {
                assert_eq!(kind, WaitKind::PluginInstall);
                assert_eq!(id, "inst-9");
            }
            _ => panic!("expected PluginInstall Wait"),
        }

        let studio_cases: &[(&[&str], &str)] = &[
            (&["colab-config", "--mode", "local", "--local-device", "mps", "--gpu-fallback", "off"], "studio.colab.configure"),
            (&["colab-login", "--client-id", "cid-1"], "studio.colab.login"),
            (&["pairs-import", "/tmp/pairs.jsonl", "--name", "concise"], "studio.dataset.import_pairs"),
            (&["compare-adapter", "--run", "run-1", "--prompt", "hi"], "studio.adapter.compare"),
            (&["export", "--run", "run-1", "--format", "gguf_q4_k_m"], "studio.model.export"),
            (&["weights-edit", "--name", "scaled", "--run", "run-1", "--scale", "0.9"], "studio.weights.edit"),
            (&["bake", "--source", "/tmp/model.safetensors", "--vector", "v1", "--mode", "orthogonalize"], "studio.weights.stream_bake"),
            (&["vector-edit", "v1", "--scale", "1.2", "--normalize"], "studio.vector.edit"),
        ];
        for (argv, expected_method) in studio_cases {
            let owned: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
            match build_command_dispatch("studio", &owned, &opts).unwrap() {
                DispatchPlan::Rpc { method, .. } => assert_eq!(method, *expected_method),
                _ => panic!("expected Rpc for studio {:?}", argv),
            }
        }

        let (cell_opts, cell_rest) = parse_global_opts(
            &["studio", "cell", "print(1)", "--timeout", "90"]
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(cell_opts.timeout_s, Some(90));
        match build_command_dispatch(&cell_rest[0], &cell_rest[1..], &cell_opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.colab.exec_cell");
                assert_eq!(payload["timeout_s"], "90");
            }
            _ => panic!("expected studio cell Rpc"),
        }

        match build_command_dispatch("job", &["wait".into(), "job-7".into()], &opts).unwrap() {
            DispatchPlan::Wait { kind, id } => {
                assert_eq!(kind, WaitKind::Job);
                assert_eq!(id, "job-7");
            }
            _ => panic!("expected Job Wait"),
        }

        let eval_rpc_cases: &[(&[&str], &str)] = &[
            (&[], "studio.runs.list"),
            (&["runs"], "studio.runs.list"),
            (&["steer", "--vector", "v1", "--prompt", "Explain"], "studio.steering.compare"),
            (&["adapter", "--run", "r1", "--prompt", "Explain"], "studio.adapter.compare"),
            (&["export", "--run", "r1", "--format", "safetensors"], "studio.model.export"),
            (&["weights", "r1"], "studio.weights.inspect"),
            (&["vector", "v1"], "studio.vector.inspect"),
        ];
        for (argv, expected_method) in eval_rpc_cases {
            let owned: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
            match build_command_dispatch("eval", &owned, &opts).unwrap() {
                DispatchPlan::Rpc { method, .. } => assert_eq!(method, *expected_method),
                _ => panic!("expected Rpc for eval {:?}", argv),
            }
        }
        match build_command_dispatch(
            "eval",
            &["steer".into(), "--vector".into(), "v1".into(), "--prompts".into(), r#"["A","B"]"#.into()],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.steering.compare");
                assert_eq!(payload["prompts"], r#"["A","B"]"#);
            }
            _ => panic!("expected Rpc for eval steer --prompts"),
        }
        match build_command_dispatch(
            "eval",
            &["adapter".into(), "--run".into(), "r1".into(), "--prompts".into(), r#"["A","B"]"#.into()],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.adapter.compare");
                assert_eq!(payload["prompts"], r#"["A","B"]"#);
            }
            _ => panic!("expected Rpc for eval adapter --prompts"),
        }
        match build_command_dispatch("eval", &["wait".into(), "run-22".into()], &opts).unwrap() {
            DispatchPlan::Wait { kind, id } => {
                assert_eq!(kind, WaitKind::StudioRun);
                assert_eq!(id, "run-22");
            }
            _ => panic!("expected StudioRun Wait"),
        }
    }

    #[test]
    fn wait_classifiers_and_extractors_handle_all_terminal_states() {
        assert_eq!(classify_job_state("QUEUED"), WaitOutcome::Pending("QUEUED".to_owned()));
        assert_eq!(classify_job_state("RUNNING"), WaitOutcome::Pending("RUNNING".to_owned()));
        assert_eq!(
            classify_job_state("COMPLETE"),
            WaitOutcome::Done { exit_code: 0, status: "COMPLETE".to_owned() }
        );
        assert_eq!(
            classify_job_state("PARTIAL"),
            WaitOutcome::Done { exit_code: 0, status: "PARTIAL".to_owned() }
        );
        assert_eq!(
            classify_job_state("FAILED"),
            WaitOutcome::Done { exit_code: 1, status: "FAILED".to_owned() }
        );
        assert_eq!(
            classify_job_state("CANCELLED"),
            WaitOutcome::Done { exit_code: 5, status: "CANCELLED".to_owned() }
        );

        assert_eq!(
            classify_studio_run_status("running"),
            WaitOutcome::Pending("running".to_owned())
        );
        assert_eq!(
            classify_studio_run_status("completed"),
            WaitOutcome::Done { exit_code: 0, status: "completed".to_owned() }
        );
        assert_eq!(
            classify_studio_run_status("ready_for_colab_notebook"),
            WaitOutcome::Done { exit_code: 0, status: "ready_for_colab_notebook".to_owned() }
        );
        assert_eq!(
            classify_studio_run_status("failed"),
            WaitOutcome::Done { exit_code: 1, status: "failed".to_owned() }
        );
        assert_eq!(
            classify_studio_run_status("cancelled"),
            WaitOutcome::Done { exit_code: 5, status: "cancelled".to_owned() }
        );

        assert_eq!(
            classify_plugin_install_state("PREPARING"),
            WaitOutcome::Pending("PREPARING".to_owned())
        );
        assert_eq!(
            classify_plugin_install_state("READY"),
            WaitOutcome::Done { exit_code: 0, status: "READY".to_owned() }
        );
        assert_eq!(
            classify_plugin_install_state("FAILED"),
            WaitOutcome::Done { exit_code: 1, status: "FAILED".to_owned() }
        );

        assert_eq!(
            extract_wait_target("job.submit", &serde_json::json!({ "job_id": "j-1" })),
            Some((WaitKind::Job, "j-1".to_owned()))
        );
        assert_eq!(
            extract_wait_target("studio.finetune.launch", &serde_json::json!({ "run": { "run_id": "r-1" } })),
            Some((WaitKind::StudioRun, "r-1".to_owned()))
        );
        assert_eq!(
            extract_wait_target("studio.steering.extract", &serde_json::json!({ "run": { "run_id": "r-sx" } })),
            Some((WaitKind::StudioRun, "r-sx".to_owned()))
        );
        assert_eq!(
            extract_wait_target("studio.weights.stream_bake", &serde_json::json!({ "run": { "run_id": "r-2" } })),
            Some((WaitKind::StudioRun, "r-2".to_owned()))
        );
        assert_eq!(
            extract_wait_target("plugin.repository.install", &serde_json::json!({ "install_id": "i-1" })),
            Some((WaitKind::PluginInstall, "i-1".to_owned()))
        );
        assert_eq!(
            extract_wait_target("plugin.capability.install", &serde_json::json!({ "install_id": "i-2" })),
            Some((WaitKind::PluginInstall, "i-2".to_owned()))
        );
    }

    #[test]
    fn launch_wait_dispatches_text_vlm_and_whisper_and_polls_recipe_run_ids() {
        let live = LiveState::default();
        let prefs = std::sync::Mutex::new(crate::WorkspacePreference::default());
        let polls = std::cell::Cell::new(0);
        let workspace_path = |name| {
            resolve_abs_path_str(&std::env::temp_dir().join(name).to_string_lossy())
        };
        let text_workspace = workspace_path("df-text");
        let vlm_workspace = workspace_path("df-vlm");
        let whisper_workspace = workspace_path("df-whisper");
        let default_workspace = workspace_path("df-default");
        let vlm_payload = serde_json::json!({
            "workspace": vlm_workspace, "base_model": "test/model", "bundle_id": "bundle-1",
        });
        let quote_arg = |arg: &str| format!("'{}'", arg.replace('\'', "'\\''"));
        let cases = [
            (
                format!(
                    "studio ft --model test/model --manifest manifest-1 -w {} --wait",
                    quote_arg(&text_workspace),
                ),
                "studio.finetune.launch",
                text_workspace,
                serde_json::json!({ "run": { "run_id": "r-text", "status": "queued" } }),
                serde_json::json!({ "run_id": "r-text", "status": "completed" }),
                0,
            ),
            (
                format!(
                    "-w {} rpc studio.vlm.finetune.launch {} --wait",
                    quote_arg(&default_workspace),
                    quote_arg(&vlm_payload.to_string()),
                ),
                "studio.vlm.finetune.launch",
                vlm_workspace,
                serde_json::json!({ "run": { "id": "r-vlm", "status": "queued" } }),
                serde_json::json!({ "id": "r-vlm", "status": "failed" }),
                1,
            ),
            (
                format!(
                    "-w {} rpc studio.whisper.finetune.launch {} --wait",
                    quote_arg(&whisper_workspace),
                    quote_arg(&serde_json::json!({
                        "base_model": "openai/whisper-small",
                        "bundle_id": "audio-1",
                        "max_duration_ms": 15000,
                        "load_in_4bit": false,
                        "pro_config": {"seed": 42},
                    }).to_string()),
                ),
                "studio.whisper.finetune.launch",
                whisper_workspace,
                serde_json::json!({ "run_id": "r-whisper" }),
                serde_json::json!({ "run_id": "r-whisper", "status": "completed" }),
                0,
            ),
        ];
        for (command, launch_method, workspace, launch, terminal_run, exit_code) in cases {
            polls.set(0);
            let handler = |method: &str, payload: &Value| {
                assert_eq!(payload["workspace"], workspace);
                match method {
                    "studio.runs.list" => {
                        polls.set(polls.get() + 1);
                        Ok(serde_json::json!({ "runs": [
                            { "run_id": "unrelated", "status": "completed" },
                            terminal_run
                        ] }))
                    }
                    method => {
                        assert_eq!(method, launch_method);
                        if method == "studio.whisper.finetune.launch" {
                            assert_eq!(payload["base_model"], "openai/whisper-small");
                            assert_eq!(payload["bundle_id"], "audio-1");
                            assert_eq!(payload["max_duration_ms"], "15000");
                            assert_eq!(payload["load_in_4bit"], "false");
                            assert_eq!(payload["pro_config"], r#"{"seed":42}"#);
                        }
                        Ok(launch.clone())
                    }
                }
            };
            let target = RpcTarget::Mock { preferences: &prefs, handler: &handler };
            let done = run_embedded_cli_command(&command, "single", "agent", true, &live, &target);
            assert_eq!(done.method, "studio.runs.list", "{}", done.output);
            assert_eq!(done.exit_code, exit_code);
            assert_eq!(done.ok, exit_code == 0);
            assert_eq!(done.data, terminal_run);
            assert_eq!(polls.get(), 1);
        }
    }

    #[test]
    fn whisper_launch_wait_uses_studio_run_ids() {
        let method = "studio.whisper.finetune.launch";
        let kind = WaitKind::StudioRun;
        let id = "r-whisper";
        for result in [
            serde_json::json!({ "run": { "run_id": id } }),
            serde_json::json!({ "run": { "run_id": " ", "id": id } }),
            serde_json::json!({ "run_id": id }),
            serde_json::json!({ "id": id }),
        ] {
            assert_eq!(extract_wait_target(method, &result), Some((kind, id.to_owned())));
        }
        for (status, expected) in [
            ("running_training", WaitOutcome::Pending("running_training".to_owned())),
            ("cancelled", WaitOutcome::Done { exit_code: 5, status: "cancelled".to_owned() }),
        ] {
            let run = serde_json::json!({ "run_id": id, "status": status });
            let response = serde_json::json!({ "runs": [
                { "run_id": "unrelated", "job_id": id, "status": "failed" }, run
            ] });
            assert_eq!(evaluate_wait_poll(kind, id, &response).unwrap(), (expected, run));
        }
        let nested_run = serde_json::json!({ "run": { "id": id, "status": "completed" } });
        let response = serde_json::json!({ "runs": [nested_run] });
        assert_eq!(
            evaluate_wait_poll(kind, id, &response).unwrap(),
            (WaitOutcome::Done { exit_code: 0, status: "completed".to_owned() }, nested_run)
        );
        assert_eq!(extract_wait_target(method, &serde_json::json!({ "job_id": id })), None);
        assert_eq!(extract_wait_target("studio.runs.cancel", &serde_json::json!({ "run_id": id })), None);
    }

    #[test]
    fn launch_wait_rejects_unusable_ids_and_failed_launches_without_polling() {
        let live = LiveState::default();
        let prefs = std::sync::Mutex::new(crate::WorkspacePreference::default());
        let method = "studio.finetune.launch";
        let command = "studio ft --model test/model --manifest manifest-1";
        let workspace = std::env::temp_dir().join("df-launch-wait");
        let command = format!("{command} -w '{}'", workspace.display().to_string().replace('\'', "'\\''"));
        let opts = CliGlobalOpts { wait: true, ..CliGlobalOpts::default() };
        for (launch, missing_id) in [
            (serde_json::json!({ "status": "queued" }), true),
            (serde_json::json!({ "run": { "run_id": " \t" }, "job_id": "unrelated" }), true),
            (serde_json::json!({ "status": "completed" }), true),
            (serde_json::json!({ "status": "failed" }), false),
            (serde_json::json!({ "run": { "status": "ERROR" } }), false),
            (serde_json::json!({ "run": { "id": "r-1", "status": "queued" }, "status": "failed" }), false),
        ] {
            if missing_id {
                let err = launch_wait_action(&opts, method, &launch).unwrap_err();
                assert_eq!(err.code, "DF_WAIT_MISSING_ID");
                assert_eq!(err.exit_code, 1);
            } else {
                assert_eq!(launch_wait_action(&opts, method, &launch).unwrap(), Some(LaunchWait::Complete(1)));
            }
            let handler = |called: &str, _: &Value| {
                assert_eq!(called, method, "failed or untrackable launches must never poll");
                Ok(launch.clone())
            };
            let target = RpcTarget::Mock { preferences: &prefs, handler: &handler };
            let reply = run_embedded_cli_command(
                &format!("{command} --wait"), "single", "agent", true, &live, &target,
            );
            assert!(!reply.ok, "{}", reply.output);
            assert_eq!(reply.exit_code, 1);
            assert_eq!(reply.method, method);
            if missing_id {
                assert_eq!(reply.data["errorDetail"]["code"], "DF_WAIT_MISSING_ID");
            }
            let preview = run_embedded_cli_command(
                &format!("{command} --wait --dry-run"), "single", "agent", true, &live, &target,
            );
            assert!(preview.ok, "{}", preview.output);
            assert_eq!(preview.data["dryRun"], true);
        }
    }

    #[test]
    fn batch_and_live_only_ops_reject_wait_in_both_terminals() {
        let live = LiveState::default();
        let prefs = std::sync::Mutex::new(crate::WorkspacePreference::default());
        let handler = |_: &str, _: &Value| panic!("unsupported wait must fail before dispatch");
        let target = RpcTarget::Mock { preferences: &prefs, handler: &handler };
        let opts = CliGlobalOpts { wait: true, ..CliGlobalOpts::default() };
        assert_eq!(handle_batch(&[], &opts), 2);
        assert_eq!(execute_live_op(&opts, "live.status", serde_json::json!({})), 2);
        for command in ["batch --wait", "--wait status"] {
            let reply = run_embedded_cli_command(command, "single", "agent", true, &live, &target);
            assert!(!reply.ok);
            assert_eq!(reply.exit_code, 2);
            assert_eq!(reply.data["errorDetail"]["code"], "DF_WAIT_UNSUPPORTED");
        }
    }

    #[test]
    fn embedded_terminal_supports_v2_schema_brief_filters_guardrails_batch_and_wait() {
        let live = LiveState::default();
        let prefs = std::sync::Mutex::new(crate::WorkspacePreference {
            workspace: Some(PathBuf::from("/tmp/df-embedded-ws")),
            recent_workspaces: vec![PathBuf::from("/tmp/df-embedded-ws")],
            ..crate::WorkspacePreference::default()
        });
        let job_polls = std::sync::atomic::AtomicUsize::new(0);
        let run_polls = std::sync::atomic::AtomicUsize::new(0);

        let handler = |method: &str, payload: &Value| match method {
            "dataset.list" => Ok(serde_json::json!({
                "datasets": [
                    { "id": "d1", "name": "Alpha", "extra": "drop" },
                    { "id": "d2", "name": "Beta", "extra": "drop" }
                ]
            })),
            "plugin.remove" => Ok(serde_json::json!({ "removed": payload["plugin_id"] })),
            "job.submit" => Ok(serde_json::json!({ "job_id": "j-9" })),
            "job.status" => {
                let n = job_polls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let st = if n == 0 { "QUEUED" } else { "COMPLETE" };
                Ok(serde_json::json!({ "job_id": payload["job_id"], "state": st }))
            }
            "studio.runs.list" => {
                let n = run_polls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let st = if n == 0 { "running" } else { "completed" };
                Ok(serde_json::json!({
                    "runs": [{ "run_id": "r-1", "status": st }]
                }))
            }
            _ => Ok(serde_json::json!({})),
        };
        let target = RpcTarget::Mock {
            preferences: &prefs,
            handler: &handler,
        };

        let s_ok = run_embedded_cli_command("schema studio.finetune.launch", "single", "agent", true, &live, &target);
        assert!(s_ok.ok);
        assert_eq!(s_ok.data["method"], "studio.finetune.launch");
        assert!(s_ok.data["params"].as_array().is_some());
        assert!(s_ok.data["example"].as_str().is_some());

        let s_ns = run_embedded_cli_command("schema review", "single", "agent", true, &live, &target);
        assert!(s_ns.ok);
        assert_eq!(s_ns.data["count"], 5);

        let s_err = run_embedded_cli_command("schema nope", "single", "agent", true, &live, &target);
        assert!(!s_err.ok);
        assert_eq!(s_err.exit_code, 2);

        let brief = run_embedded_cli_command("agent-brief", "single", "agent", true, &live, &target);
        assert!(brief.ok);
        assert!(brief.output.contains("Exit codes"));

        let filtered = run_embedded_cli_command("-c --fields datasets.id ds ls", "single", "agent", true, &live, &target);
        assert!(filtered.ok);
        assert_eq!(filtered.data["datasets"][0]["id"], "d1");
        assert!(filtered.data["datasets"][0].get("name").is_none());

        let dry = run_embedded_cli_command("--dry-run plugin rm demo", "single", "agent", true, &live, &target);
        assert!(dry.ok);
        assert_eq!(dry.data["dryRun"], true);

        let blocked = run_embedded_cli_command("plugin rm demo", "single", "agent", true, &live, &target);
        assert!(!blocked.ok);
        assert_eq!(blocked.exit_code, 10);

        let confirmed = run_embedded_cli_command("--yes plugin rm demo", "single", "agent", true, &live, &target);
        assert!(confirmed.ok);
        assert_eq!(confirmed.exit_code, 0);
        assert_eq!(confirmed.data["removed"], "demo");

        let batch = run_embedded_cli_command(
            r#"batch --stop-on-error '[{"op":"live.rpc","method":"job.submit","payload":{"materialization_id":"m1","profile":"plain_text"}},{"op":"live.rpc","method":"job.status","payload":{"job_id":"$steps[0].job_id"}}]'"#,
            "single",
            "agent",
            true,
            &live,
            &target,
        );
        assert!(batch.ok);
        assert_eq!(batch.data["allOk"], true);

        let jw = run_embedded_cli_command("job wait j-9 --interval-ms 10 --timeout 2", "single", "agent", true, &live, &target);
        assert!(jw.ok);
        assert_eq!(jw.exit_code, 0);
        assert_eq!(jw.data["state"], "COMPLETE");

        let rw = run_embedded_cli_command("studio wait r-1 --interval-ms 10 --timeout 2", "single", "agent", true, &live, &target);
        assert!(rw.ok);
        assert_eq!(rw.exit_code, 0);
        assert_eq!(rw.data["status"], "completed");

        let r_miss = run_embedded_cli_command("studio wait r-missing --interval-ms 10 --timeout 2", "single", "agent", true, &live, &target);
        assert!(!r_miss.ok);
        assert_eq!(r_miss.exit_code, 3);

        let batch_ws = run_embedded_cli_command(
            r#"-w /tmp/df-ws-override batch '[{"method":"health.ping","payload":{}},{"method":"job.status","payload":{"job_id":"j-9"}}]' "#,
            "single",
            "agent",
            true,
            &live,
            &target,
        );
        assert!(batch_ws.ok);
        assert_eq!(batch_ws.data["allOk"], true);
    }

    #[test]
    fn studio_ft_and_extract_accept_both_flags_and_json() {
        let base_opts = CliGlobalOpts::default();

        match build_command_dispatch(
            "studio",
            &[
                "ft".to_owned(),
                "--model".to_owned(),
                "Qwen/Qwen2.5-0.5B-Instruct".to_owned(),
                "--manifest".to_owned(),
                "m1".to_owned(),
                "--mode".to_owned(),
                "local".to_owned(),
                "--epochs".to_owned(),
                "2".to_owned(),
                "--lora-r".to_owned(),
                "16".to_owned(),
            ],
            &base_opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.finetune.launch");
                assert_eq!(payload["base_model"], "Qwen/Qwen2.5-0.5B-Instruct");
                assert_eq!(payload["manifest_artifact_id"], "m1");
                assert_eq!(payload["execution_mode"], "local");
                assert_eq!(payload["epochs"], "2");
                assert_eq!(payload["lora_r"], "16");
            }
            _ => panic!("expected studio.finetune.launch Rpc"),
        }

        match build_command_dispatch(
            "studio",
            &[
                "ft".to_owned(),
                r#"{"base_model":"x","manifest_artifact_id":"m1"}"#.to_owned(),
            ],
            &base_opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.finetune.launch");
                assert_eq!(payload["base_model"], "x");
                assert_eq!(payload["manifest_artifact_id"], "m1");
            }
            _ => panic!("expected JSON studio.finetune.launch Rpc"),
        }

        match build_command_dispatch(
            "studio",
            &[
                "extract".to_owned(),
                "--model".to_owned(),
                "Qwen/Qwen2.5-0.5B-Instruct".to_owned(),
                "--trait".to_owned(),
                "concise".to_owned(),
                "--layer-fraction".to_owned(),
                "0.6".to_owned(),
            ],
            &base_opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.steering.extract");
                assert_eq!(payload["base_model"], "Qwen/Qwen2.5-0.5B-Instruct");
                assert_eq!(payload["trait"], "concise");
                assert_eq!(payload["layer_fraction"], "0.6");
            }
            _ => panic!("expected studio.steering.extract Rpc"),
        }
    }

    #[test]
    fn workspace_flag_skips_non_workspace_rpcs() {
        let mut opts = CliGlobalOpts::default();
        opts.workspace = Some("/tmp/ws".to_owned());

        match build_command_dispatch("plugin", &["ls".to_owned()], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "plugin.list");
                assert!(payload.get("workspace").is_none());
            }
            _ => panic!("expected plugin.list Rpc"),
        }
        match build_command_dispatch("src", &["profiles".to_owned()], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "profile.list");
                assert!(payload.get("workspace").is_none());
            }
            _ => panic!("expected profile.list Rpc"),
        }
        match build_command_dispatch("ds", &["ls".to_owned()], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "dataset.list");
                assert_eq!(payload["workspace"], "/tmp/ws");
            }
            _ => panic!("expected dataset.list Rpc"),
        }

        let mut h_opts = opts.clone();
        h_opts.headless = true;
        match build_command_dispatch("ping", &[], &h_opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "health.ping");
                assert!(payload.get("workspace").is_none());
            }
            _ => panic!("expected health.ping Rpc"),
        }

        let live = LiveState::default();
        let prefs = std::sync::Mutex::new(crate::WorkspacePreference::default());
        let seen = std::sync::Mutex::new(Vec::<(String, Value)>::new());
        let handler = |method: &str, payload: &Value| {
            seen.lock().unwrap().push((method.to_owned(), payload.clone()));
            Ok(serde_json::json!({ "ok": true }))
        };
        let target = RpcTarget::Mock {
            preferences: &prefs,
            handler: &handler,
        };

        let r1 = run_embedded_cli_command("-w /tmp/ws rpc health.ping", "single", "agent", true, &live, &target);
        assert!(r1.ok);
        let r2 = run_embedded_cli_command("-w /tmp/ws rpc dataset.list", "single", "agent", true, &live, &target);
        assert!(r2.ok);
        let r3 = run_embedded_cli_command("-w /tmp/ws plugin ls", "single", "agent", true, &live, &target);
        assert!(r3.ok);

        let calls = seen.lock().unwrap();
        assert_eq!(calls[0].0, "health.ping");
        assert!(calls[0].1.get("workspace").is_none());
        assert_eq!(calls[1].0, "dataset.list");
        assert_eq!(calls[1].1["workspace"], resolve_abs_path_str("/tmp/ws"));
        assert_eq!(calls[2].0, "plugin.list");
        assert!(calls[2].1.get("workspace").is_none());
    }

    #[test]
    fn secrets_and_ssh_cli_shortcuts_enforce_no_argv_secrets() {
        let opts = CliGlobalOpts::default();

        match build_command_dispatch("secrets", &["status".into()], &opts).unwrap() {
            DispatchPlan::Rpc { method, .. } => assert_eq!(method, "secrets.status"),
            _ => panic!("expected secrets.status Rpc"),
        }

        // Raw --value / --token flags on argv MUST be rejected
        let hf_tok_err = build_command_dispatch(
            "studio",
            &["hf-auth".into(), "set".into(), "--token".into(), "hf_secret".into()],
            &opts,
        )
        .unwrap_err();
        assert!(hf_tok_err.contains("argv") && hf_tok_err.contains("--token-stdin"));

        let err = build_command_dispatch(
            "secrets",
            &["set".into(), "ssh_key:default".into(), "--value".into(), "secret-pem".into()],
            &opts,
        )
        .unwrap_err();
        assert!(err.contains("--stdin") || err.contains("--value-file"));

        let err_eq = build_command_dispatch(
            "secrets",
            &["set".into(), "ssh_key:default".into(), "--value=secret-pem".into()],
            &opts,
        )
        .unwrap_err();
        assert!(err_eq.contains("--stdin"));

        // --value-file loads multi-line PEM safely
        let key_file = std::env::temp_dir().join(format!(
            "df-cli-secret-{}.pem",
            std::process::id()
        ));
        std::fs::write(&key_file, "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----\n").unwrap();
        let set_plan = build_command_dispatch(
            "secrets",
            &[
                "set".into(),
                "ssh_key:default".into(),
                "--value-file".into(),
                key_file.to_string_lossy().into_owned(),
            ],
            &opts,
        );
        let _ = std::fs::remove_file(&key_file);
        match set_plan.unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "secrets.set");
                assert_eq!(payload["slot"], "ssh_key:default");
                assert!(payload["value"].as_str().unwrap().contains("OPENSSH PRIVATE KEY"));
            }
            _ => panic!("expected secrets.set Rpc"),
        }

        match build_command_dispatch("secrets", &["delete".into(), "ssh_key:default".into()], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "secrets.delete");
                assert_eq!(payload["slot"], "ssh_key:default");
            }
            _ => panic!("expected secrets.delete Rpc"),
        }

        match build_command_dispatch(
            "studio",
            &[
                "ssh-config".into(),
                "--hostname".into(),
                "gpu.example.net".into(),
                "--port".into(),
                "2222".into(),
                "--user".into(),
                "ubuntu".into(),
                "--host-key-policy".into(),
                "accept_new".into(),
                "--default".into(),
            ],
            &opts,
        )
        .unwrap()
        {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.ssh.configure");
                assert_eq!(payload["hostname"], "gpu.example.net");
                assert_eq!(payload["port"], "2222");
                assert_eq!(payload["username"], "ubuntu");
                assert_eq!(payload["host_key_policy"], "accept_new");
                assert_eq!(payload["set_as_default_mode"], "true");
            }
            _ => panic!("expected studio.ssh.configure Rpc"),
        }

        match build_command_dispatch("studio", &["ssh-probe".into(), "--host".into(), "pod1".into()], &opts).unwrap() {
            DispatchPlan::Rpc { method, payload } => {
                assert_eq!(method, "studio.ssh.probe");
                assert_eq!(payload["host_id"], "pod1");
            }
            _ => panic!("expected studio.ssh.probe Rpc"),
        }
    }
}
