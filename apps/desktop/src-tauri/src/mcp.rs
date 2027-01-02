use serde::Serialize;
use serde_json::{json, Map, Value};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use crate::bounded_json::BoundedWriter;
use crate::cli_fast::{
    call_rpc_value, call_rpc_value_until, evaluate_wait_poll, maybe_inject_workspace,
    parse_positive_usize, resolve_abs_path_str, wait_poll_request, CliGlobalOpts, LiveConn,
    WaitKind, WaitOutcome,
};
use crate::live_ipc::{
    classify_error, find_method_spec, invalid_request_id, parse_request_json,
    schema_document_filtered, ErrorDetail, MethodSpec, DUPLICATE_JSON_KEY, LIVE_PROTOCOL,
};

const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const LATEST_PROTOCOL_VERSION: &str = "2025-03-26";
const MAX_REQUEST_BYTES: usize = 1_048_576;
const DEFAULT_MAX_BYTES: usize = 32_768;
const MIN_MAX_BYTES: usize = 4_096;
const MAX_MAX_BYTES: usize = 262_144;
const DEFAULT_WAIT_TIMEOUT_SECS: u64 = 600;

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;
const MCP_RESOURCE_NOT_FOUND: i64 = -32002;

#[derive(Clone)]
struct McpConfig {
    profile: String,
    opts: CliGlobalOpts,
    max_bytes: usize,
    print_config: Option<String>,
    install_target: Option<String>,
    show_help: bool,
}

#[derive(Clone, Copy)]
struct ToolAnnotations {
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    open_world: bool,
}

impl ToolAnnotations {
    const fn read_only(open_world: bool) -> Self {
        Self {
            read_only: true,
            destructive: false,
            idempotent: true,
            open_world,
        }
    }

    const fn mutating(destructive: bool, idempotent: bool, open_world: bool) -> Self {
        Self {
            read_only: false,
            destructive,
            idempotent,
            open_world,
        }
    }

    fn to_json(self) -> Value {
        json!({
            "readOnlyHint": self.read_only,
            "destructiveHint": self.destructive,
            "idempotentHint": self.idempotent,
            "openWorldHint": self.open_world,
        })
    }
}

struct ToolSpec {
    name: &'static str,
    description: &'static str,
    annotations: ToolAnnotations,
    schema: fn() -> Value,
}

/// Entry point for `dforge mcp` / `dataforge --cli mcp`.
pub(crate) fn run_mcp_cli(args: &[String], base_opts: &CliGlobalOpts) -> i32 {
    let cfg = match parse_mcp_args(args, base_opts) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("dataforge mcp: {msg}");
            return 2;
        }
    };

    if cfg.show_help {
        println!("{}", mcp_help_text());
        return 0;
    }

    if let Some(ref client) = cfg.print_config {
        match render_client_config(client, &cfg) {
            Ok(out) => {
                println!("{out}");
                return 0;
            }
            Err(msg) => {
                eprintln!("dataforge mcp: {msg}");
                return 2;
            }
        }
    }

    if let Some(ref target) = cfg.install_target {
        match crate::mcp_setup::install_mcp_clients(Some(target.as_str()), None) {
            Ok(report) => {
                match serde_json::to_string_pretty(&report) {
                    Ok(out) => {
                        println!("{out}");
                        return if report.results.iter().any(|r| r.status == "error") {
                            1
                        } else {
                            0
                        };
                    }
                    Err(err) => {
                        eprintln!("dataforge mcp: failed to serialize install report: {err}");
                        return 1;
                    }
                }
            }
            Err(msg) => {
                eprintln!("dataforge mcp: {msg}");
                return 2;
            }
        }
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut server = McpServer::new(cfg);
    match server.serve(stdin.lock(), stdout.lock()) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("dataforge mcp: I/O error: {err}");
            1
        }
    }
}

fn default_mcp_actor(base_opts: &CliGlobalOpts) -> String {
    if base_opts.actor_explicit && !base_opts.actor.trim().is_empty() {
        return base_opts.actor.trim().to_owned();
    }
    if let Some(a) = std::env::var("DATAFORGE_ACTOR")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
    {
        return a;
    }
    if base_opts.actor != "agent" && !base_opts.actor.trim().is_empty() {
        return base_opts.actor.trim().to_owned();
    }
    "mcp".to_owned()
}

fn parse_mcp_args(args: &[String], base_opts: &CliGlobalOpts) -> Result<McpConfig, String> {
    let mut opts = base_opts.clone();
    opts.actor = default_mcp_actor(base_opts);
    // Confirmation and dry-run gates are always per-tool-call in MCP sessions.
    opts.dry_run = false;
    opts.yes = false;
    if let Some(ws) = opts.workspace.take() {
        opts.workspace = Some(resolve_abs_path_str(ws.trim()));
    }
    let mut max_bytes = base_opts
        .max_bytes
        .unwrap_or(DEFAULT_MAX_BYTES)
        .clamp(MIN_MAX_BYTES, MAX_MAX_BYTES);
    let mut print_config: Option<String> = None;
    let mut install_target: Option<String> = None;
    let mut profile = String::from("default");
    let mut show_help = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--profile" || arg.starts_with("--profile=") {
            let value = if let Some(value) = arg.strip_prefix("--profile=") {
                value
            } else {
                i += 1;
                args.get(i).ok_or("Missing MCP profile")?.as_str()
            };
            if !matches!(value, "default" | crate::mcp_research::RESEARCH_PROFILE) {
                return Err("Unknown MCP profile (expected default or paper2exec)".into());
            }
            profile = value.to_owned();
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--workspace=").or_else(|| arg.strip_prefix("--ws=")) {
            if val.trim().is_empty() {
                return Err("missing path for --workspace".to_owned());
            }
            opts.workspace = Some(resolve_abs_path_str(val.trim()));
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--actor=") {
            if val.trim().is_empty() {
                return Err("missing name for --actor".to_owned());
            }
            opts.actor = val.trim().to_owned();
            opts.actor_explicit = true;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-bytes=") {
            let parsed = parse_positive_usize(val, "--max-bytes", 1)?;
            max_bytes = parsed.clamp(MIN_MAX_BYTES, MAX_MAX_BYTES);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--timeout=") {
            let parsed = parse_positive_usize(val, "--timeout", 1)?;
            opts.timeout_s = Some(parsed as u64);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--print-config=") {
            print_config = Some(normalize_config_client(val)?);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--install=") {
            install_target = Some(val.trim().to_owned());
            i += 1;
            continue;
        }

        match arg.as_str() {
            "-h" | "--help" => {
                show_help = true;
                i += 1;
            }
            "--headless" => {
                opts.headless = true;
                i += 1;
            }
            "--launch" => {
                opts.launch = true;
                i += 1;
            }
            "--no-follow" => {
                opts.no_follow = true;
                i += 1;
            }
            "-w" | "--ws" | "--workspace" => {
                let val = args
                    .get(i + 1)
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("missing path after {arg}"))?;
                opts.workspace = Some(resolve_abs_path_str(val));
                i += 2;
            }
            "--actor" => {
                let val = args
                    .get(i + 1)
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "missing value after --actor".to_owned())?;
                opts.actor = val.to_owned();
                opts.actor_explicit = true;
                i += 2;
            }
            "--max-bytes" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing integer after --max-bytes".to_owned())?;
                let parsed = parse_positive_usize(raw, "--max-bytes", 1)?;
                max_bytes = parsed.clamp(MIN_MAX_BYTES, MAX_MAX_BYTES);
                i += 2;
            }
            "--timeout" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing integer after --timeout".to_owned())?;
                let parsed = parse_positive_usize(raw, "--timeout", 1)?;
                opts.timeout_s = Some(parsed as u64);
                i += 2;
            }
            "--print-config" => {
                if let Some(next) = args.get(i + 1).filter(|s| !s.starts_with('-')) {
                    print_config = Some(normalize_config_client(next)?);
                    i += 2;
                } else {
                    print_config = Some("claude".to_owned());
                    i += 1;
                }
            }
            "--install" => {
                if let Some(next) = args.get(i + 1).filter(|s| !s.starts_with('-')) {
                    install_target = Some(next.trim().to_owned());
                    i += 2;
                } else {
                    install_target = Some("all".to_owned());
                    i += 1;
                }
            }
            other => {
                return Err(format!("unknown mcp option '{other}' (run `dforge mcp --help`)"));
            }
        }
    }

    Ok(McpConfig {
        profile,
        opts,
        max_bytes,
        print_config,
        install_target,
        show_help,
    })
}

fn normalize_config_client(raw: &str) -> Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "claude" | "claude-desktop" | "claude_desktop" | "claude-code" | "claude_code" => {
            Ok("claude".to_owned())
        }
        "cursor" => Ok("cursor".to_owned()),
        "vscode" | "vs-code" | "vs_code" => Ok("vscode".to_owned()),
        "antigravity" | "agy" => Ok("antigravity".to_owned()),
        "codex" => Ok("codex".to_owned()),
        other => Err(format!(
            "unsupported --print-config client '{other}' (expected claude|cursor|vscode|antigravity|codex)"
        )),
    }
}

pub(crate) fn resolve_mcp_command() -> String {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(stem) = exe.file_stem().and_then(|s| s.to_str()) {
            if matches!(
                stem.to_ascii_lowercase().as_str(),
                "dforge" | "dataforge" | "dataforge-cli"
            ) {
                return exe.to_string_lossy().into_owned();
            }
        }
        if let Some(parent) = exe.parent() {
            let sibling_name = if cfg!(windows) {
                "dforge.exe"
            } else {
                "dforge"
            };
            let sibling = parent.join(sibling_name);
            if sibling.is_file() {
                return sibling.to_string_lossy().into_owned();
            }
        }
        return exe.to_string_lossy().into_owned();
    }
    "dforge".to_owned()
}

pub(crate) fn mcp_launch_entries() -> (String, Vec<String>, Vec<String>) {
    let cmd = resolve_mcp_command();
    let is_gui_binary = PathBuf::from(&cmd)
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| {
            !matches!(
                stem.to_ascii_lowercase().as_str(),
                "dforge" | "dataforge" | "dataforge-cli" | "df-cli" | "df"
            )
        });
    let mut default_args = Vec::new();
    let mut paper2exec_args = Vec::new();
    if is_gui_binary {
        default_args.push("--cli".to_owned());
        paper2exec_args.push("--cli".to_owned());
    }
    default_args.extend(["mcp".to_owned(), "--launch".to_owned()]);
    paper2exec_args.extend([
        "mcp".to_owned(),
        "--profile".to_owned(),
        crate::mcp_research::RESEARCH_PROFILE.to_owned(),
        "--launch".to_owned(),
    ]);
    (cmd, default_args, paper2exec_args)
}

fn mcp_command_and_args(cfg: &McpConfig) -> (String, Vec<String>) {
    let cmd = resolve_mcp_command();
    let mut cmd_args = Vec::new();
    let is_gui_binary = PathBuf::from(&cmd)
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| {
            !matches!(
                stem.to_ascii_lowercase().as_str(),
                "dforge" | "dataforge" | "dataforge-cli" | "df-cli" | "df"
            )
        });
    if is_gui_binary {
        cmd_args.push("--cli".to_owned());
    }
    cmd_args.push("mcp".to_owned());
    if cfg.profile == crate::mcp_research::RESEARCH_PROFILE {
        cmd_args.extend(["--profile".into(), cfg.profile.clone()]);
    }
    if cfg.opts.headless {
        cmd_args.push("--headless".to_owned());
    }
    if cfg.opts.launch {
        cmd_args.push("--launch".to_owned());
    }
    if cfg.opts.no_follow {
        cmd_args.push("--no-follow".to_owned());
    }
    if cfg.opts.actor_explicit || cfg.opts.actor != "mcp" {
        cmd_args.push("--actor".to_owned());
        cmd_args.push(cfg.opts.actor.clone());
    }
    if cfg.max_bytes != DEFAULT_MAX_BYTES {
        cmd_args.push("--max-bytes".to_owned());
        cmd_args.push(cfg.max_bytes.to_string());
    }
    if let Some(timeout) = cfg.opts.timeout_s {
        cmd_args.push("--timeout".to_owned());
        cmd_args.push(timeout.to_string());
    }
    if let Some(ref ws) = cfg.opts.workspace {
        cmd_args.push("--workspace".to_owned());
        cmd_args.push(ws.clone());
    }
    (cmd, cmd_args)
}

fn render_client_config(client: &str, cfg: &McpConfig) -> Result<String, String> {
    let (command, args) = mcp_command_and_args(cfg);
    match client {
        "claude" | "cursor" | "antigravity" => {
            let val = json!({
                "mcpServers": {
                    "dataforge": {
                        "command": command,
                        "args": args,
                    }
                }
            });
            serde_json::to_string_pretty(&val).map_err(|e| e.to_string())
        }
        "vscode" => {
            let val = json!({
                "servers": {
                    "dataforge": {
                        "type": "stdio",
                        "command": command,
                        "args": args,
                    }
                }
            });
            serde_json::to_string_pretty(&val).map_err(|e| e.to_string())
        }
        "codex" => {
            let quoted_cmd = serde_json::to_string(&command).map_err(|e| e.to_string())?;
            let quoted_args = serde_json::to_string(&args).map_err(|e| e.to_string())?;
            Ok(format!(
                "[mcp_servers.dataforge]\ncommand = {quoted_cmd}\nargs = {quoted_args}"
            ))
        }
        _ => Err(format!("unsupported config client '{client}'")),
    }
}

fn mcp_help_text() -> String {
    format!(
        "DataForge MCP Server ({LIVE_PROTOCOL})

USAGE:
  dforge mcp [OPTIONS]
  dataforge --cli mcp [OPTIONS]

OPTIONS:
  --headless              Force bundled sidecar mode (skip Desktop Live IPC)
  --launch                Launch DataForge.app automatically if Live IPC is offline
  -w, --workspace <DIR>   Default workspace path for the MCP session
  --actor <NAME>          Live timeline actor label (default: $DATAFORGE_ACTOR or mcp)
  --no-follow             Keep Desktop UI on current route during RPC calls
  --profile <name>        default or paper2exec
  --max-bytes <N>         Max bytes per tool response (default: {DEFAULT_MAX_BYTES}, range: {MIN_MAX_BYTES}..{MAX_MAX_BYTES})
  --timeout <SECS>        Override RPC / wait timeout in seconds
  --print-config [CLIENT] Print MCP client config (claude|cursor|vscode|antigravity|codex)
  --install [CLIENT|all]  Auto-register DataForge MCP (default: all detected clients)
  -h, --help              Show this help message"
    )
}

struct McpServer {
    cfg: McpConfig,
}

enum BoundedLine {
    Eof,
    Line(String),
    TooLong,
}

fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize) -> io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let mut total = 0usize;
    let mut oversized = false;

    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            if oversized {
                return Ok(BoundedLine::TooLong);
            }
            if total == 0 {
                return Ok(BoundedLine::Eof);
            }
            break;
        }

        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if !oversized {
                if total + pos > limit {
                    oversized = true;
                } else {
                    buf.extend_from_slice(&chunk[..take]);
                }
            }
            reader.consume(take);
            if oversized {
                return Ok(BoundedLine::TooLong);
            }
            break;
        }

        let len = chunk.len();
        if !oversized {
            if total + len > limit {
                oversized = true;
                buf.clear();
            } else {
                buf.extend_from_slice(chunk);
                total += len;
            }
        }
        reader.consume(len);
    }

    let line = String::from_utf8(buf)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "stdin line is not valid UTF-8"))?;
    Ok(BoundedLine::Line(line))
}

impl McpServer {
    fn new(cfg: McpConfig) -> Self {
        Self { cfg }
    }

    fn serve<R: BufRead, W: Write>(&mut self, mut reader: R, writer: W) -> io::Result<()> {
        let mut out = BufWriter::new(writer);
        loop {
            match read_bounded_line(&mut reader, MAX_REQUEST_BYTES) {
                Ok(BoundedLine::Eof) => break,
                Ok(BoundedLine::TooLong) => {
                    let reply = jsonrpc_error(
                        Value::Null,
                        JSONRPC_INVALID_REQUEST,
                        &format!("request exceeds {MAX_REQUEST_BYTES} byte limit"),
                    );
                    write_jsonrpc_frame(&mut out, &reply)?;
                }
                Ok(BoundedLine::Line(line)) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(reply) = self.handle_raw_line(trimmed) {
                        write_jsonrpc_frame(&mut out, &reply)?;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::InvalidData => {
                    let reply = jsonrpc_error(
                        Value::Null,
                        JSONRPC_PARSE_ERROR,
                        "invalid UTF-8 in JSON-RPC request",
                    );
                    write_jsonrpc_frame(&mut out, &reply)?;
                }
                Err(err) => return Err(err),
            }
        }
        out.flush()
    }

    fn handle_raw_line(&mut self, line: &str) -> Option<Value> {
        let parsed = match parse_request_json(line) {
            Ok(v) => v,
            Err(err) if err.is_data() => {
                let id = invalid_request_id(line);
                let mut reply = jsonrpc_error(id, JSONRPC_INVALID_PARAMS, DUPLICATE_JSON_KEY);
                reply["error"]["data"] = json!(classify_error(DUPLICATE_JSON_KEY));
                return Some(reply);
            }
            Err(err) => {
                return Some(jsonrpc_error(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    &format!("parse error: {err}"),
                ));
            }
        };
        self.handle_message(parsed)
    }

    fn handle_message(&mut self, msg: Value) -> Option<Value> {
        let Some(obj) = msg.as_object() else {
            return Some(jsonrpc_error(
                Value::Null,
                JSONRPC_INVALID_REQUEST,
                "request must be a JSON object",
            ));
        };

        let id = obj.get("id").cloned();
        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(jsonrpc_error(
                id.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "missing or unsupported jsonrpc version (expected \"2.0\")",
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(jsonrpc_error(
                id.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "missing string method",
            ));
        };

        // JSON-RPC notifications omit "id"; accept silently without emitting a response.
        let req_id = id?;

        let params = obj.get("params");
        let resp = match method {
            "initialize" => self.handle_initialize(req_id, params),
            "ping" => jsonrpc_ok(req_id, json!({})),
            "tools/list" if self.cfg.profile == crate::mcp_research::RESEARCH_PROFILE =>
                jsonrpc_ok(req_id, json!({"tools": crate::mcp_research::research_tool_definitions()})),
            "tools/list" => jsonrpc_ok(req_id, json!({ "tools": default_profile_tool_definitions() })),
            "tools/call" => self.handle_tools_call(req_id, params),
            "resources/list" => jsonrpc_ok(req_id, json!({ "resources": resource_definitions() })),
            "resources/templates/list" => jsonrpc_ok(req_id, json!({ "resourceTemplates": [] })),
            "resources/read" => self.handle_resources_read(req_id, params),
            other => jsonrpc_error(
                req_id,
                JSONRPC_METHOD_NOT_FOUND,
                &format!("Method not found: {other}"),
            ),
        };
        Some(resp)
    }

    fn handle_initialize(&self, id: Value, params: Option<&Value>) -> Value {
        let requested = params
            .and_then(|p| p.get("protocolVersion"))
            .and_then(Value::as_str);
        let negotiated = requested
            .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
            .unwrap_or(LATEST_PROTOCOL_VERSION);

        jsonrpc_ok(
            id,
            json!({
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false },
                },
                "serverInfo": {
                    "name": "dataforge",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "instructions": "Use dataforge_status first to check Desktop Live IPC vs headless mode and active workspace. Use dry_run=true to preview mutations; destructive operations require confirm=true. Use dataforge_schema before dataforge_rpc for advanced RPCs.",
            }),
        )
    }

    fn handle_tools_call(&mut self, id: Value, params: Option<&Value>) -> Value {
        let Some(params_obj) = params.and_then(Value::as_object) else {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, "params must be an object");
        };
        let Some(name) = params_obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, "params.name must be a non-empty string");
        };

        let args = match params_obj.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => {
                return jsonrpc_error(
                    id,
                    JSONRPC_INVALID_PARAMS,
                    "params.arguments must be a JSON object",
                );
            }
        };

        if self.cfg.profile == crate::mcp_research::RESEARCH_PROFILE
            && name != crate::mcp_research::RESEARCH_TOOL_NAME
        {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, "Tool unavailable in paper2exec");
        }
        if name == crate::mcp_research::RESEARCH_TOOL_NAME {
            let workspace = match self.resolve_research_workspace() {
                Ok(ws) => ws,
                Err(msg) => return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, &msg),
            };
            let result = crate::mcp_research::handle_research_tool_call(
                &workspace, &Value::Object(args), |argv| {
                    use crate::cli_sidecar_passthrough::{resolve_sidecar_target, SidecarCliTarget};
                    let binary = match resolve_sidecar_target() {
                        Some(SidecarCliTarget::Binary(path)) => Some(path),
                        _ => None,
                    };
                    crate::impact_commands::run_workbench_cli(argv.to_vec(), binary.as_deref())
                        .map_err(|e| {
                            let sub = argv.get(1).map(String::as_str).unwrap_or("cli");
                            if !e.summary.is_empty()
                                && e.summary != crate::types::diagnostic_summary(&e.code)
                            {
                                format!("research-map {sub} failed ({}): {}", e.code, e.summary)
                            } else {
                                format!("research-map {sub} failed ({})", e.code)
                            }
                        })
                },
            );
            return match result {
                Ok(value) => jsonrpc_ok(id, json!({
                    "content": [{"type":"text","text":serialize_bounded_json(&value, self.cfg.max_bytes)}],
                    "isError":false
                })),
                Err(message) => jsonrpc_error(id, JSONRPC_INVALID_PARAMS, &message),
            };
        }

        if !TOOLS.iter().any(|t| t.name == name) {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, &format!("Unknown tool: {name}"));
        }

        let outcome = self.dispatch_tool(name, &args);
        let (is_error, value) = match outcome {
            Ok(val) => (val.get("ok").and_then(Value::as_bool) == Some(false), val),
            Err(detail) => (
                true,
                json!({
                    "ok": false,
                    "error": detail,
                }),
            ),
        };

        let text = serialize_bounded_json(&value, self.cfg.max_bytes);
        jsonrpc_ok(
            id,
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": is_error,
            }),
        )
    }

    fn handle_resources_read(&mut self, id: Value, params: Option<&Value>) -> Value {
        let Some(uri) = params
            .and_then(|p| p.get("uri"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, "params.uri must be a non-empty string");
        };

        let value = match uri {
            "dataforge://status" => self.build_status_value(&Map::new()),
            "dataforge://schema" => match schema_document_filtered(None, false) {
                Ok(doc) => doc,
                Err(detail) => json!({ "ok": false, "error": detail }),
            },
            _ => {
                return jsonrpc_error(
                    id,
                    MCP_RESOURCE_NOT_FOUND,
                    &format!("Resource not found: {uri}"),
                );
            }
        };

        let text = serialize_bounded_json(&value, self.cfg.max_bytes);
        jsonrpc_ok(
            id,
            json!({
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": text,
                }]
            }),
        )
    }

    fn resolve_research_workspace(&self) -> Result<PathBuf, String> {
        if let Some(ref ws) = self.cfg.opts.workspace {
            return Ok(PathBuf::from(ws));
        }
        if self.cfg.opts.headless {
            return Ok(PathBuf::from("."));
        }
        let default_connect_secs = if self.cfg.opts.launch {
            8
        } else if cfg!(target_os = "windows") {
            10
        } else {
            3
        };
        let connect_secs = self.cfg.opts.timeout_s.unwrap_or(default_connect_secs);
        let deadline = Instant::now() + Duration::from_secs(connect_secs);
        let mut conn = LiveConn::connect_until(&self.cfg.opts, self.cfg.opts.launch, deadline)
            .map_err(|_| {
                "DataForge Desktop Live IPC is offline. Open DataForge.app, pass --launch, or specify --workspace."
                    .to_owned()
            })?;
        let live_status = conn
            .request("live.status", json!({}))
            .map_err(|e| format!("Failed to query DataForge Desktop workspace: {}", e.message))?;
        if let Some(ws) = live_status
            .get("activeWorkspace")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Ok(PathBuf::from(ws))
        } else {
            Err(
                "No active workspace open in DataForge Desktop. Open a project in DataForge or pass --workspace."
                    .to_owned(),
            )
        }
    }

    fn effective_opts(&self, args: &Map<String, Value>) -> Result<CliGlobalOpts, ErrorDetail> {
        let mut opts = self.cfg.opts.clone();
        if let Some(ws) = opt_nonempty_str(args, "workspace")? {
            opts.workspace = Some(resolve_abs_path_str(ws));
        }
        if let Some(dry) = opt_bool(args, "dry_run")? {
            opts.dry_run = dry;
        }
        if let Some(confirm) = opt_bool(args, "confirm")? {
            opts.yes = confirm;
        }
        if let Some(follow) = opt_bool(args, "follow")? {
            opts.no_follow = !follow;
        }
        if let Some(timeout) = opt_u64(args, "timeout_s")? {
            if timeout == 0 {
                return Err(invalid_param_err("timeout_s must be >= 1"));
            }
            opts.timeout_s = Some(timeout);
        }
        Ok(opts)
    }

    fn build_status_value(&self, args: &Map<String, Value>) -> Value {
        let Ok(opts) = self.effective_opts(args) else {
            return json!({
                "mode": if self.cfg.opts.headless { "headless" } else { "live" },
                "protocol": LIVE_PROTOCOL,
                "workspace": self.cfg.opts.workspace,
            });
        };

        if !opts.headless {
            let default_connect_secs = if opts.launch {
                8
            } else if cfg!(target_os = "windows") {
                10
            } else {
                3
            };
            let connect_secs = opts.timeout_s.unwrap_or(default_connect_secs);
            let deadline = Instant::now() + Duration::from_secs(connect_secs);
            if let Ok(mut conn) = LiveConn::connect_until(&opts, opts.launch, deadline) {
                if let Ok(live_status) = conn.request("live.status", json!({})) {
                    return json!({
                        "mode": "live",
                        "connected": true,
                        "protocol": LIVE_PROTOCOL,
                        "sessionWorkspace": opts.workspace,
                        "actor": opts.actor,
                        "live": live_status,
                    });
                }
            }
        }

        let mut ping_opts = opts.clone();
        ping_opts.headless = true;
        ping_opts.timeout_s = Some(opts.timeout_s.unwrap_or(10));
        let health = call_rpc_value(&ping_opts, "health.ping", json!({}), None, false);
        match health {
            Ok(h) => json!({
                "mode": "headless",
                "connected": false,
                "liveIpc": if opts.headless { "disabled" } else { "offline" },
                "protocol": LIVE_PROTOCOL,
                "sessionWorkspace": opts.workspace,
                "actor": opts.actor,
                "health": h,
            }),
            Err(err) => json!({
                "mode": "headless",
                "connected": false,
                "liveIpc": if opts.headless { "disabled" } else { "offline" },
                "protocol": LIVE_PROTOCOL,
                "sessionWorkspace": opts.workspace,
                "actor": opts.actor,
                "sidecarError": err,
            }),
        }
    }

    fn execute_rpc_call(
        &self,
        args: &Map<String, Value>,
        method: &str,
        mut payload: Value,
    ) -> Result<Value, ErrorDetail> {
        let opts = self.effective_opts(args)?;
        let spec = find_method_spec(method)
            .ok_or_else(|| classify_error(&format!("DF619: unsupported method {method}")))?;

        normalize_rpc_path_fields(Some(spec), &mut payload);
        maybe_inject_workspace(spec.canonical, &mut payload, opts.workspace.as_deref());

        if spec.destructive && !opts.yes && !opts.dry_run {
            return Err(ErrorDetail {
                code: "DF_CONFIRM_REQUIRED".to_owned(),
                category: "policy".to_owned(),
                message: format!(
                    "DF_CONFIRM_REQUIRED: destructive method '{}' requires explicit confirm=true",
                    spec.canonical
                ),
                hint: Some(
                    "Preview with dry_run=true or re-run with confirm=true.".to_owned(),
                ),
                retryable: false,
                exit_code: 10,
            });
        }

        let follow_override = opt_bool(args, "follow")?;
        call_rpc_value(&opts, spec.canonical, payload, follow_override, opts.launch)
    }

    fn execute_live_op(
        &self,
        args: &Map<String, Value>,
        op: &str,
        mut payload: Value,
    ) -> Result<Value, ErrorDetail> {
        let opts = self.effective_opts(args)?;
        if opts.headless {
            return Err(ErrorDetail {
                code: "DF_IPC_OFFLINE".to_owned(),
                category: "ipc".to_owned(),
                message: format!(
                    "{op} requires the running DataForge Desktop app (started with --headless)"
                ),
                hint: Some("Open DataForge.app or omit --headless / pass --launch.".to_owned()),
                retryable: true,
                exit_code: 4,
            });
        }
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("dryRun".to_owned(), Value::Bool(opts.dry_run));
            obj.entry("actor".to_owned())
                .or_insert_with(|| Value::String(opts.actor.clone()));
        }
        let deadline = Instant::now() + Duration::from_secs(opts.timeout_s.unwrap_or(60));
        let mut conn = LiveConn::connect_until(&opts, opts.launch, deadline)?;
        conn.request(op, payload)
    }

    fn execute_wait(
        &self,
        args: &Map<String, Value>,
        kind: WaitKind,
        id: &str,
    ) -> Result<Value, ErrorDetail> {
        let opts = self.effective_opts(args)?;
        let timeout_secs = opts.timeout_s.unwrap_or(DEFAULT_WAIT_TIMEOUT_SECS);
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let interval = Duration::from_millis(opts.interval_ms.max(10));
        let mut poll_opts = opts.clone();
        poll_opts.no_follow = true;
        poll_opts.dry_run = false;
        let mut poll_num: u64 = 0;

        loop {
            poll_num += 1;
            let (method, payload) = wait_poll_request(kind, id, opts.workspace.as_deref());
            let resp = call_rpc_value_until(
                &poll_opts,
                method,
                payload,
                Some(false),
                poll_num == 1 && opts.launch,
                deadline,
            )?;
            let (outcome, payload_val) = evaluate_wait_poll(kind, id, &resp)?;
            if let WaitOutcome::Done { exit_code, status } = outcome {
                return Ok(json!({
                    "done": true,
                    "status": status,
                    "exitCode": exit_code,
                    "result": payload_val,
                }));
            }
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
                .ok_or_else(|| classify_error("DF_WAIT_TIMEOUT: wait deadline expired"))?;
            thread::sleep(interval.min(remaining));
        }
    }

    fn dispatch_tool(&mut self, name: &str, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        match name {
            "dataforge_status" => Ok(self.build_status_value(args)),
            "dataforge_workspace" => self.tool_workspace(args),
            "dataforge_ui" => self.tool_ui(args),
            "dataforge_source" => self.dispatch_action_table(
                args,
                &[
                    ("ingest_file", "source.ingest_file"),
                    ("url_inspect", "source.url.inspect"),
                    ("url_ingest", "source.url.ingest"),
                    ("profiles", "profile.list"),
                ],
            ),
            "dataforge_job" => self.tool_job(args),
            "dataforge_dataset" => self.dispatch_action_table(
                args,
                &[
                    ("list", "dataset.list"),
                    ("search_names", "dataset.search_names"),
                    ("get", "dataset.get"),
                    ("rename", "dataset.rename"),
                    ("page", "dataset.page"),
                ],
            ),
            "dataforge_review" => self.dispatch_action_table(
                args,
                &[
                    ("list", "review.list"),
                    ("get", "review.get"),
                    ("accept", "review.accept"),
                    ("reject", "review.reject"),
                    ("edit", "review.edit"),
                ],
            ),
            "dataforge_search" => {
                let payload = extract_rpc_payload(args, &[])?;
                self.execute_rpc_call(args, "search.query", payload)
            }
            "dataforge_export" => self.dispatch_action_table(
                args,
                &[("prepare", "export.prepare"), ("run", "export.run")],
            ),
            "dataforge_diagnostics" => self.dispatch_action_table(
                args,
                &[
                    ("status", "diagnostics.status"),
                    ("doctor", "diagnostics.doctor"),
                    ("verify", "diagnostics.verify"),
                    ("fix_safe", "diagnostics.fix_safe"),
                ],
            ),
            "dataforge_studio" => self.tool_studio(args),
            "dataforge_eval" => self.tool_eval(args),
            "dataforge_hub" => self.tool_hub(args),
            "dataforge_labs" => self.tool_labs(args),
            "dataforge_pro" => self.tool_pro(args),
            "dataforge_schema" => self.tool_schema(args),
            "dataforge_rpc" => self.tool_rpc(args),
            _ => Err(invalid_param_err(&format!("unknown tool: {name}"))),
        }
    }

    fn dispatch_action_table(
        &self,
        args: &Map<String, Value>,
        table: &[(&str, &str)],
    ) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        let method = table
            .iter()
            .find(|(a, _)| *a == action)
            .map(|(_, m)| *m)
            .ok_or_else(|| {
                let allowed: Vec<&str> = table.iter().map(|(a, _)| *a).collect();
                invalid_param_err(&format!(
                    "unsupported action '{action}' (expected: {})",
                    allowed.join(" | ")
                ))
            })?;
        let payload = extract_rpc_payload(args, &["action"])?;
        self.execute_rpc_call(args, method, payload)
    }

    fn tool_workspace(&mut self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        match action {
            "check" => {
                let payload = extract_rpc_payload(args, &["action", "init"])?;
                self.execute_rpc_call(args, "workspace.check", payload)
            }
            "init" => {
                let mut payload = extract_rpc_payload(args, &["action", "init"])?;
                let ws_opt = payload
                    .as_object()
                    .and_then(|o| o.get("workspace"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(resolve_abs_path_str)
                    .or_else(|| self.cfg.opts.workspace.as_deref().map(resolve_abs_path_str));
                if let Some(ref ws) = ws_opt {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("workspace".to_owned(), Value::String(ws.clone()));
                    }
                }
                let dry_run = opt_bool(args, "dry_run")?.unwrap_or(false);
                if !dry_run {
                    if let Some(ref ws) = ws_opt {
                        ensure_workspace_dir(ws)?;
                    }
                }
                let res = self.execute_rpc_call(args, "workspace.init", payload)?;
                if !dry_run {
                    if let Some(ws) = ws_opt {
                        self.cfg.opts.workspace = Some(ws);
                    }
                }
                Ok(res)
            }
            "open" => {
                let raw_ws = opt_nonempty_str(args, "workspace")?
                    .map(str::to_owned)
                    .or_else(|| self.cfg.opts.workspace.clone())
                    .ok_or_else(|| invalid_param_err("workspace path is required for action='open'"))?;
                let ws = resolve_abs_path_str(&raw_ws);
                let init = opt_bool(args, "init")?.unwrap_or(false);
                let dry_run = opt_bool(args, "dry_run")?.unwrap_or(false);
                if !self.cfg.opts.headless {
                    match self.execute_live_op(
                        args,
                        "live.workspace.open",
                        json!({
                            "workspace": ws.clone(),
                            "init": init,
                        }),
                    ) {
                        Ok(res) => {
                            if !dry_run {
                                self.cfg.opts.workspace = Some(ws);
                            }
                            return Ok(res);
                        }
                        Err(err) if err.code == "DF_IPC_OFFLINE" => {}
                        Err(err) => return Err(err),
                    }
                }

                if init && !dry_run {
                    ensure_workspace_dir(&ws)?;
                }
                let mut headless_opts = self.effective_opts(args)?;
                headless_opts.headless = true;
                headless_opts.workspace = Some(ws.clone());
                let method = if init { "workspace.init" } else { "workspace.check" };
                let res = call_rpc_value(&headless_opts, method, json!({ "workspace": ws }), Some(false), false)?;
                if !dry_run {
                    self.cfg.opts.workspace = Some(ws);
                }
                Ok(res)
            }
            other => Err(invalid_param_err(&format!(
                "unsupported workspace action '{other}' (expected: check | init | open)"
            ))),
        }
    }

    fn tool_ui(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        match action {
            "state" => self.execute_live_op(args, "live.ui.state", json!({})),
            "navigate" => {
                let mut payload = extract_rpc_payload(args, &["action", "workspace"])?;
                if let Some(obj) = payload.as_object_mut() {
                    normalize_nonempty_route_field(obj, "route")?;
                    normalize_nonempty_route_field(obj, "split")?;
                    if !obj.contains_key("route") && !obj.contains_key("split") {
                        return Err(invalid_param_err(
                            "navigate requires non-empty route or split",
                        ));
                    }
                }
                self.execute_live_op(args, "live.ui.navigate", payload)
            }
            "gpu" => {
                let mut obj = Map::new();
                obj.insert(
                    "power".to_owned(),
                    Value::String(
                        opt_nonempty_str(args, "power")?
                            .unwrap_or("toggle")
                            .to_owned(),
                    ),
                );
                if let Some(target) = opt_nonempty_str(args, "target")? {
                    obj.insert("target".to_owned(), Value::String(target.to_owned()));
                }
                if let Some(follow) = opt_bool(args, "follow")? {
                    obj.insert("follow".to_owned(), Value::Bool(follow));
                } else if self.cfg.opts.no_follow {
                    obj.insert("follow".to_owned(), Value::Bool(false));
                }
                self.execute_live_op(args, "live.ui.gpu", Value::Object(obj))
            }
            "toast" => {
                let title = req_str(args, "title")?;
                let mut obj = Map::new();
                obj.insert("title".to_owned(), Value::String(title.to_owned()));
                if let Some(kind) = opt_nonempty_str(args, "kind")? {
                    obj.insert("kind".to_owned(), Value::String(kind.to_owned()));
                }
                if let Some(detail) = opt_nonempty_str(args, "detail")? {
                    obj.insert("detail".to_owned(), Value::String(detail.to_owned()));
                }
                self.execute_live_op(args, "live.ui.toast", Value::Object(obj))
            }
            "follow" => {
                let enabled = args
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| invalid_param_err("enabled boolean is required for action='follow'"))?;
                self.execute_live_op(args, "live.ui.follow", json!({ "enabled": enabled }))
            }
            "theme" => {
                let theme = req_str(args, "theme")?;
                self.execute_live_op(args, "live.ui.theme", json!({ "theme": theme }))
            }
            "ui_mode" => {
                let mode = opt_nonempty_str(args, "ui_mode")?
                    .or(opt_nonempty_str(args, "mode")?)
                    .ok_or_else(|| invalid_param_err("ui_mode (simple|pro) is required for action='ui_mode'"))?;
                self.execute_live_op(args, "live.ui.mode", json!({ "mode": mode }))
            }
            other => Err(invalid_param_err(&format!(
                "unsupported ui action '{other}' (expected: state | navigate | gpu | toast | follow | theme | ui_mode)"
            ))),
        }
    }

    fn tool_job(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        if action == "wait" {
            let job_id = req_str(args, "job_id")?;
            return self.execute_wait(args, WaitKind::Job, job_id);
        }
        self.dispatch_action_table(
            args,
            &[
                ("submit", "job.submit"),
                ("list", "job.list_recent"),
                ("status", "job.status"),
                ("cancel", "job.cancel"),
                ("resume", "job.resume"),
                ("retry", "job.retry"),
            ],
        )
    }

    fn tool_studio(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        if action == "runs_wait" {
            let run_id = req_str(args, "run_id")?;
            return self.execute_wait(args, WaitKind::StudioRun, run_id);
        }
        self.dispatch_action_table(
            args,
            &[
                ("overview", "studio.overview"),
                ("local_probe", "studio.local.probe"),
                ("runs_list", "studio.runs.list"),
                ("runs_cancel", "studio.runs.cancel"),
                ("pairs_list", "studio.pairs.list"),
                ("pairs_add", "studio.pairs.add"),
                ("pairs_delete", "studio.pairs.delete"),
                ("pairs_from_dataset", "studio.pairs.from_dataset"),
                ("pairs_export_preference", "studio.pairs.export_preference"),
                ("import_pairs", "studio.dataset.import_pairs"),
                ("recipes_list", "studio.recipes.list"),
                ("bundles_list", "studio.bundles.list"),
                ("bundles_get", "studio.bundles.get"),
                ("bundles_register_asset", "studio.bundles.register_asset"),
                ("bundles_build", "studio.bundles.build"),
                ("finetune_launch", "studio.finetune.launch"),
                ("vlm_finetune_launch", "studio.vlm.finetune.launch"),
                ("whisper_finetune_launch", "studio.whisper.finetune.launch"),
                ("estimate_vram", "studio.estimate_vram"),
                ("export_training_preset", "studio.export_training_preset"),
                ("import_training_preset", "studio.import_training_preset"),
                ("notebook_export", "studio.notebook.export"),
                ("colab_status", "studio.colab.status"),
                ("colab_specs", "studio.colab.specs"),
                ("colab_configure", "studio.colab.configure"),
                ("colab_login", "studio.colab.login"),
                ("colab_exec_cell", "studio.colab.exec_cell"),
                ("colab_download_file", "studio.colab.download_file"),
                ("colab_disconnect", "studio.colab.disconnect"),
                ("ssh_probe", "studio.ssh.probe"),
                ("ssh_configure", "studio.ssh.configure"),
                ("kaggle_probe", "studio.kaggle.probe"),
                ("kaggle_configure", "studio.kaggle.configure"),
                ("kaggle_poll_run", "studio.kaggle.poll_run"),
                ("kaggle_reattach_run", "studio.kaggle.reattach_run"),
            ],
        )
    }

    fn tool_eval(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        if let Some(convert_action) = action.strip_prefix("convert_") {
            return self.tool_convert_action(convert_action, args);
        }
        self.dispatch_action_table(
            args,
            &[
                ("steering_extract", "studio.steering.extract"),
                ("steering_compare", "studio.steering.compare"),
                ("adapter_compare", "studio.adapter.compare"),
                ("model_export", "studio.model.export"),
                ("weights_inspect", "studio.weights.inspect"),
                ("weights_edit", "studio.weights.edit"),
                ("weights_stream_bake", "studio.weights.stream_bake"),
                ("vector_inspect", "studio.vector.inspect"),
                ("vector_edit", "studio.vector.edit"),
                ("eval_run_rubric", "studio.eval.run_rubric"),
                ("eval_results_list", "studio.eval.results.list"),
                ("eval_diff_runs", "studio.eval.diff_runs"),
                ("settings_finder", "benchmark.settings_finder"),
                ("quant_plan", "benchmark.quant_plan"),
                ("mlx_eval", "benchmark.mlx_eval"),
                ("moe_cache_eval", "benchmark.moe_cache_eval"),
                ("pareto_eval", "benchmark.pareto_eval"),
                ("lora_merge", "benchmark.lora_merge"),
            ],
        )
    }

    fn tool_convert_action(
        &self,
        action: &str,
        args: &Map<String, Value>,
    ) -> Result<Value, ErrorDetail> {
        use crate::cli_sidecar_passthrough::execute_sidecar_cli_captured;
        let check_pos = |label: &str, value: &str| -> Result<String, ErrorDetail> {
            let trimmed = value.trim();
            if trimmed.is_empty() || trimmed.starts_with('-') {
                return Err(invalid_param_err(&format!(
                    "parameter '{label}' must be a non-empty value not starting with '-'"
                )));
            }
            Ok(trimmed.to_owned())
        };
        let cli_sub = match action {
            "presets" => "presets",
            "toolchains" => "toolchains",
            "inspect" => "inspect",
            "recipes" => "recipes",
            "learn_recipe" => "learn-recipe",
            "preflight" => "plan",
            "run" => "run",
            "verify" => "verify",
            "format_schema" => "format-schema",
            "format_validate" => "format-validate",
            "format_plan" => "format-plan",
            "format_run" => "format-run",
            "format_verify" => "format-verify",
            "format_inspect" => "format-inspect",
            _ => {
                return Err(invalid_param_err(&format!(
                    "unsupported convert action 'convert_{action}'"
                )))
            }
        };
        let opts = self.effective_opts(args)?;
        let mut cli_args = vec!["convert".to_owned(), cli_sub.to_owned()];
        match action {
            "presets" => {
                if opt_bool(args, "all")?.unwrap_or(false) {
                    cli_args.push("--all".to_owned());
                }
            }
            "toolchains" | "recipes" => {}
            "inspect" => {
                cli_args.push(check_pos("source_path", req_str(args, "source_path")?)?);
            }
            "learn_recipe" => {
                cli_args.extend([
                    "--source".to_owned(),
                    check_pos("source_path", req_str(args, "source_path")?)?,
                ]);
                if let Some(id) = opt_nonempty_str(args, "recipe_id")? {
                    cli_args.extend(["--id".to_owned(), check_pos("recipe_id", id)?]);
                }
                if let Some(name) = opt_nonempty_str(args, "name")? {
                    cli_args.extend(["--name".to_owned(), check_pos("name", name)?]);
                }
            }
            "preflight" => {
                cli_args.push(check_pos("source_path", req_str(args, "source_path")?)?);
                cli_args.extend([
                    "--preset".to_owned(),
                    check_pos("preset", req_str(args, "preset")?)?,
                ]);
                if let Some(out) = opt_nonempty_str(args, "output")? {
                    cli_args.extend(["--output".to_owned(), check_pos("output", out)?]);
                }
                if let Some(bm) = opt_nonempty_str(args, "base_model")? {
                    cli_args.extend(["--base-model".to_owned(), check_pos("base_model", bm)?]);
                }
                if let Some(gs) = opt_u64(args, "group_size")? {
                    cli_args.extend(["--group-size".to_owned(), gs.to_string()]);
                }
                if opt_bool(args, "allow_lossy")?.unwrap_or(false) {
                    cli_args.push("--allow-lossy".to_owned());
                }
                if let Some(recipe) = opt_nonempty_str(args, "recipe_id")? {
                    cli_args.extend(["--recipe".to_owned(), check_pos("recipe_id", recipe)?]);
                }
            }
            "run" => {
                cli_args.push(check_pos("source_path", req_str(args, "source_path")?)?);
                cli_args.extend([
                    "--preset".to_owned(),
                    check_pos("preset", req_str(args, "preset")?)?,
                    "--output".to_owned(),
                    check_pos("output", req_str(args, "output")?)?,
                ]);
                if let Some(bm) = opt_nonempty_str(args, "base_model")? {
                    cli_args.extend(["--base-model".to_owned(), check_pos("base_model", bm)?]);
                }
                if opts.dry_run {
                    cli_args.push("--dry-run".to_owned());
                }
                if let Some(im) = opt_nonempty_str(args, "imatrix")? {
                    cli_args.extend(["--imatrix".to_owned(), check_pos("imatrix", im)?]);
                }
                if let Some(exp) = opt_u64(args, "experts")? {
                    cli_args.extend(["--experts".to_owned(), exp.to_string()]);
                }
                if let Some(k) = opt_u64(args, "top_k")? {
                    cli_args.extend(["--top-k".to_owned(), k.to_string()]);
                }
                if let Some(gs) = opt_u64(args, "group_size")? {
                    cli_args.extend(["--group-size".to_owned(), gs.to_string()]);
                }
                if opt_bool(args, "allow_lossy")?.unwrap_or(false) {
                    cli_args.push("--allow-lossy".to_owned());
                }
                if let Some(recipe) = opt_nonempty_str(args, "recipe_id")? {
                    cli_args.extend(["--recipe".to_owned(), check_pos("recipe_id", recipe)?]);
                }
            }
            "verify" => {
                cli_args.push(check_pos("output_path", req_str(args, "output_path")?)?);
            }
            "format_schema" => {}
            "format_validate" => {
                cli_args.extend(["--spec".to_owned(), req_str(args, "spec")?.to_owned()]);
            }
            "format_plan" => {
                cli_args.push(check_pos("source_path", req_str(args, "source_path")?)?);
                if let Some(fr) = opt_nonempty_str(args, "format_ref")? {
                    cli_args.extend(["--format-ref".to_owned(), check_pos("format_ref", fr)?]);
                }
                if let Some(sp) = opt_nonempty_str(args, "spec")? {
                    cli_args.extend(["--spec".to_owned(), sp.to_owned()]);
                }
                if let Some(ws) = opt_nonempty_str(args, "workspace_root")? {
                    cli_args.extend(["--workspace-root".to_owned(), check_pos("workspace_root", ws)?]);
                }
                if opt_bool(args, "allow_lossy")?.unwrap_or(false) {
                    cli_args.push("--allow-lossy".to_owned());
                }
            }
            "format_run" => {
                cli_args.push(check_pos("source_path", req_str(args, "source_path")?)?);
                cli_args.extend([
                    "--output".to_owned(),
                    check_pos("output", req_str(args, "output")?)?,
                ]);
                if let Some(fr) = opt_nonempty_str(args, "format_ref")? {
                    cli_args.extend(["--format-ref".to_owned(), check_pos("format_ref", fr)?]);
                }
                if let Some(sp) = opt_nonempty_str(args, "spec")? {
                    cli_args.extend(["--spec".to_owned(), sp.to_owned()]);
                }
                if let Some(dg) = opt_nonempty_str(args, "expected_digest")? {
                    cli_args.extend(["--expected-digest".to_owned(), check_pos("expected_digest", dg)?]);
                }
                if let Some(ws) = opt_nonempty_str(args, "workspace_root")? {
                    cli_args.extend(["--workspace-root".to_owned(), check_pos("workspace_root", ws)?]);
                }
                if opt_bool(args, "overwrite")?.unwrap_or(false) {
                    cli_args.push("--overwrite".to_owned());
                }
                if opt_bool(args, "allow_lossy")?.unwrap_or(false) {
                    cli_args.push("--allow-lossy".to_owned());
                }
            }
            "format_verify" => {
                cli_args.push(check_pos("output_path", req_str(args, "output_path")?)?);
                if let Some(src) = opt_nonempty_str(args, "source_path")? {
                    cli_args.extend(["--source".to_owned(), check_pos("source_path", src)?]);
                }
            }
            "format_inspect" => {
                cli_args.push(check_pos("path", req_str(args, "path")?)?);
            }
            _ => unreachable!(),
        }
        cli_args.push("--json".to_owned());

        let raw_cmd = format!("dataforge convert {cli_sub}");
        let res = execute_sidecar_cli_captured(&cli_args, std::time::Instant::now(), &raw_cmd);
        if !res.data.is_null() {
            return Ok(res.data);
        }
        Err(ErrorDetail {
            code: "DF624".to_owned(),
            category: "runtime".to_owned(),
            message: if res.output.is_empty() {
                format!("convert CLI failed with exit code {}", res.exit_code)
            } else {
                res.output
            },
            hint: None,
            retryable: false,
            exit_code: res.exit_code,
        })
    }

    fn tool_hub(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        match action {
            "plugin_enable" => {
                let mut payload = extract_rpc_payload(args, &["action"])?;
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("enabled".to_owned(), Value::Bool(true));
                }
                self.execute_rpc_call(args, "plugin.set_enabled", payload)
            }
            "plugin_disable" => {
                let mut payload = extract_rpc_payload(args, &["action"])?;
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("enabled".to_owned(), Value::Bool(false));
                }
                self.execute_rpc_call(args, "plugin.set_enabled", payload)
            }
            _ => self.dispatch_action_table(
                args,
                &[
                    ("hf_status", "studio.hf.status"),
                    ("hf_auth", "studio.hf.auth"),
                    ("hf_search", "studio.hf.search"),
                    ("hf_pull", "studio.hf.pull"),
                    ("hf_push", "studio.hf.push"),
                    ("plugin_list", "plugin.list"),
                    ("plugin_invoke", "plugin.invoke"),
                    ("plugin_remove", "plugin.remove"),
                    ("plugin_repo_inspect", "plugin.repository.inspect"),
                    ("plugin_repo_install", "plugin.repository.install"),
                    ("plugin_capability_install", "plugin.capability.install"),
                    ("plugin_trust_revision", "plugin.trust_revision"),
                    ("plugin_developer_mode_set", "plugin.developer_mode.set"),
                    ("plugin_install_status", "plugin.install.status"),
                ],
            ),
        }
    }

    fn tool_labs(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        if action == "list" {
            let payload = extract_rpc_payload(args, &["action"])?;
            return self.execute_rpc_call(args, "labs.list", payload);
        }
        if action == "invoke" {
            let payload = extract_rpc_payload(args, &["action"])?;
            return self.execute_rpc_call(args, "labs.invoke", payload);
        }
        const LAB_MODULES: &[&str] = &[
            "auto_repair",
            "budget_optimizer",
            "experiment_editor",
            "forge_hub",
            "intelligence_lab",
            "mergekit_preview",
            "model_git",
            "multi_adapter",
            "node_graph",
            "notebook_sync",
            "self_improvement",
            "studio_bridge",
        ];
        if LAB_MODULES.contains(&action) {
            let mut payload = extract_rpc_payload(args, &["action"])?;
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("module".to_owned(), Value::String(action.to_owned()));
            }
            return self.execute_rpc_call(args, "labs.invoke", payload);
        }
        Err(invalid_param_err(&format!(
            "unsupported labs action '{action}' (expected: list | invoke | {})",
            LAB_MODULES.join(" | ")
        )))
    }

    fn tool_pro(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let action = req_str(args, "action")?;
        if action == "local_serve_status" {
            return self.execute_live_op(args, "live.local_serve.status", json!({}));
        }
        self.dispatch_action_table(
            args,
            &[
                ("multiworker_status", "pro.multiworker.status"),
                ("sandbox_policy_get", "pro.sandbox.policy_get"),
                ("sandbox_audit_list", "pro.sandbox.audit_list"),
                ("sandbox_exec", "pro.sandbox.exec"),
            ],
        )
    }

    fn tool_schema(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        let filter = opt_nonempty_str(args, "filter")?;
        let full = opt_bool(args, "full")?.unwrap_or(false);
        schema_document_filtered(filter, full)
    }

    fn tool_rpc(&self, args: &Map<String, Value>) -> Result<Value, ErrorDetail> {
        if let Some(steps_val) = args.get("steps").or_else(|| args.get("ops")) {
            let steps = steps_val
                .as_array()
                .ok_or_else(|| invalid_param_err("steps must be an array"))?;
            if steps.is_empty() {
                return Err(invalid_param_err("steps array must not be empty"));
            }
            let opts = self.effective_opts(args)?;
            if !opts.dry_run {
                for step in steps {
                    let step_op = step
                        .get("op")
                        .and_then(Value::as_str)
                        .unwrap_or("live.rpc");
                    if step_op == "live.rpc" {
                        let step_payload = step.get("payload");
                        if let Some(method) = step
                            .get("method")
                            .or_else(|| step_payload.and_then(|p| p.get("method")))
                            .and_then(Value::as_str)
                        {
                            let step_confirm = step
                                .get("confirm")
                                .or_else(|| step.get("yes"))
                                .or_else(|| {
                                    step_payload.and_then(|p| p.get("confirm").or_else(|| p.get("yes")))
                                })
                                .and_then(Value::as_bool)
                                .unwrap_or(opts.yes);
                            let step_dry = step
                                .get("dryRun")
                                .or_else(|| step.get("dry_run"))
                                .or_else(|| {
                                    step_payload
                                        .and_then(|p| p.get("dryRun").or_else(|| p.get("dry_run")))
                                })
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            if !step_dry
                                && !step_confirm
                                && find_method_spec(method).is_some_and(|s| s.destructive)
                            {
                                return Err(ErrorDetail {
                                    code: "DF_CONFIRM_REQUIRED".to_owned(),
                                    category: "policy".to_owned(),
                                    message: format!(
                                        "DF_CONFIRM_REQUIRED: destructive batch step '{method}' requires confirm=true"
                                    ),
                                    hint: Some("Pass confirm=true on the step or batch, or set dry_run=true.".to_owned()),
                                    retryable: false,
                                    exit_code: 10,
                                });
                            }
                        }
                    }
                }
            }
            let mut normalized_steps = steps.clone();
            for step in &mut normalized_steps {
                normalize_batch_step_paths(step);
            }
            let mut batch_payload = Map::new();
            batch_payload.insert("ops".to_owned(), Value::Array(normalized_steps));
            batch_payload.insert(
                "stopOnError".to_owned(),
                Value::Bool(opt_bool(args, "stop_on_error")?.unwrap_or(true)),
            );
            batch_payload.insert("dryRun".to_owned(), Value::Bool(opts.dry_run));
            batch_payload.insert("confirm".to_owned(), Value::Bool(opts.yes));
            batch_payload.insert("actor".to_owned(), Value::String(opts.actor.clone()));
            if let Some(ws) = opts.workspace {
                batch_payload.insert("workspace".to_owned(), Value::String(ws));
            }
            return self.execute_live_op(args, "live.batch", Value::Object(batch_payload));
        }

        let method = req_str(args, "method")?;
        let payload = match args.get("payload") {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(Value::Object(_)) => args["payload"].clone(),
            Some(_) => return Err(invalid_param_err("payload must be a JSON object")),
        };
        self.execute_rpc_call(args, method, payload)
    }
}

fn resolve_abs_if_literal_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains("${") {
        return None;
    }
    Some(resolve_abs_path_str(trimmed))
}

fn normalize_rpc_path_fields(spec: Option<&MethodSpec>, payload: &mut Value) {
    let Some(obj) = payload.as_object_mut() else {
        return;
    };
    if let Some(resolved) = obj
        .get("workspace")
        .and_then(Value::as_str)
        .and_then(resolve_abs_if_literal_path)
    {
        obj.insert("workspace".to_owned(), Value::String(resolved));
    }
    if let Some(spec) = spec {
        for param in spec.params {
            if param.param_type != "path" {
                continue;
            }
            if let Some(resolved) = obj
                .get(param.name)
                .and_then(Value::as_str)
                .and_then(resolve_abs_if_literal_path)
            {
                obj.insert(param.name.to_owned(), Value::String(resolved));
            }
        }
    }
}

fn normalize_batch_step_paths(step: &mut Value) {
    let Some(obj) = step.as_object_mut() else {
        return;
    };
    let step_op = obj
        .get("op")
        .and_then(Value::as_str)
        .unwrap_or("live.rpc")
        .to_owned();
    let method_name = obj
        .get("method")
        .or_else(|| obj.get("payload").and_then(|p| p.get("method")))
        .and_then(Value::as_str)
        .map(str::to_owned);
    if step_op == "live.workspace.open" || step_op == "live.rpc" {
        if let Some(resolved) = obj
            .get("workspace")
            .and_then(Value::as_str)
            .and_then(resolve_abs_if_literal_path)
        {
            obj.insert("workspace".to_owned(), Value::String(resolved));
        }
        let spec = method_name.as_deref().and_then(find_method_spec);
        if let Some(pl) = obj.get_mut("payload") {
            normalize_rpc_path_fields(spec, pl);
        }
    }
}

fn normalize_nonempty_route_field(
    obj: &mut Map<String, Value>,
    key: &str,
) -> Result<(), ErrorDetail> {
    match opt_nonempty_str(obj, key)? {
        Some(val) => {
            obj.insert(key.to_owned(), Value::String(val.to_owned()));
            Ok(())
        }
        None => {
            if obj.get(key).is_some_and(|v| !v.is_null()) {
                return Err(invalid_param_err(&format!(
                    "parameter '{key}' must not be empty"
                )));
            }
            obj.remove(key);
            Ok(())
        }
    }
}

fn ensure_workspace_dir(ws: &str) -> Result<(), ErrorDetail> {
    let path = PathBuf::from(ws);
    if !path.exists() {
        std::fs::create_dir_all(&path)
            .map_err(|err| classify_error(&format!("DF003: could not create workspace ({err})")))?;
    }
    Ok(())
}

fn extract_rpc_payload(args: &Map<String, Value>, omit_keys: &[&str]) -> Result<Value, ErrorDetail> {
    let mut out = match args.get("payload") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(inner)) => inner.clone(),
        Some(_) => return Err(invalid_param_err("parameter 'payload' must be a JSON object")),
    };
    for (k, v) in args {
        if matches!(
            k.as_str(),
            "dry_run" | "confirm" | "follow" | "timeout_s" | "payload"
        ) || omit_keys.contains(&k.as_str())
        {
            continue;
        }
        out.insert(k.clone(), v.clone());
    }
    Ok(Value::Object(out))
}

fn req_str<'a>(args: &'a Map<String, Value>, key: &str) -> Result<&'a str, ErrorDetail> {
    opt_nonempty_str(args, key)?
        .ok_or_else(|| invalid_param_err(&format!("missing required parameter '{key}'")))
}

fn opt_nonempty_str<'a>(
    args: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, ErrorDetail> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed))
            }
        }
        Some(_) => Err(invalid_param_err(&format!("parameter '{key}' must be a string"))),
    }
}

fn opt_bool(args: &Map<String, Value>, key: &str) -> Result<Option<bool>, ErrorDetail> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(invalid_param_err(&format!("parameter '{key}' must be a boolean"))),
    }
}

fn opt_u64(args: &Map<String, Value>, key: &str) -> Result<Option<u64>, ErrorDetail> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(Some)
            .ok_or_else(|| invalid_param_err(&format!("parameter '{key}' must be a non-negative integer"))),
        Some(_) => Err(invalid_param_err(&format!(
            "parameter '{key}' must be an integer"
        ))),
    }
}

fn invalid_param_err(msg: &str) -> ErrorDetail {
    ErrorDetail {
        code: "DF_INVALID_PARAMS".to_owned(),
        category: "validation".to_owned(),
        message: msg.to_owned(),
        hint: None,
        retryable: false,
        exit_code: 2,
    }
}

fn serialize_bounded_json(val: &Value, max_bytes: usize) -> String {
    let mut buf = Vec::with_capacity(max_bytes.min(4096));
    let mut writer = BoundedWriter::new(&mut buf, max_bytes);
    if serde_json::to_writer(&mut writer, val).is_ok() && !writer.exceeded {
        if let Ok(s) = String::from_utf8(buf) {
            return s;
        }
    }

    let full = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_owned());
    if full.len() <= max_bytes {
        return full;
    }

    let total_bytes = full.len();
    let overhead = format!(
        "{{\"truncated\":true,\"maxBytes\":{max_bytes},\"totalBytes\":{total_bytes},\"preview\":\"\"}}"
    )
    .len();
    // Reserve extra room for JSON escaping inside preview.
    let raw_budget = max_bytes.saturating_sub(overhead + 64);
    let mut cut = raw_budget.min(full.len());
    while cut > 0 && !full.is_char_boundary(cut) {
        cut -= 1;
    }
    loop {
        let wrapped = json!({
            "truncated": true,
            "maxBytes": max_bytes,
            "totalBytes": total_bytes,
            "preview": &full[..cut],
        });
        let encoded = serde_json::to_string(&wrapped).unwrap_or_else(|_| "{}".to_owned());
        if encoded.len() <= max_bytes || cut == 0 {
            return encoded;
        }
        cut = cut.saturating_sub(32.max(cut / 8));
        while cut > 0 && !full.is_char_boundary(cut) {
            cut -= 1;
        }
    }
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        },
    })
}

fn write_jsonrpc_frame<W: Write>(out: &mut BufWriter<W>, frame: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *out, frame).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

fn resource_definitions() -> Vec<Value> {
    vec![
        json!({
            "uri": "dataforge://status",
            "name": "DataForge Status",
            "description": "Current DataForge Desktop Live IPC / headless status and active workspace.",
            "mimeType": "application/json",
        }),
        json!({
            "uri": "dataforge://schema",
            "name": "DataForge RPC Schema",
            "description": "Compact index of all dataforge.live.v1 operations and RPC methods.",
            "mimeType": "application/json",
        }),
    ]
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct McpToolDef {
    name: &'static str,
    description: &'static str,
    input_schema: Value,
    annotations: Value,
}

fn tool_definitions() -> Vec<McpToolDef> {
    TOOLS
        .iter()
        .map(|t| McpToolDef {
            name: t.name,
            description: t.description,
            input_schema: (t.schema)(),
            annotations: t.annotations.to_json(),
        })
        .collect()
}

fn default_profile_tool_definitions() -> Vec<Value> {
    let mut defs: Vec<Value> = tool_definitions()
        .into_iter()
        .filter_map(|t| serde_json::to_value(t).ok())
        .collect();
    if let Value::Array(research) = crate::mcp_research::research_tool_definitions() {
        defs.extend(research);
    }
    defs
}

fn schema_common_props(extra: Map<String, Value>) -> Value {
    let mut props = extra;
    props
        .entry("workspace".to_owned())
        .or_insert_with(|| json!({ "type": "string", "description": "Workspace directory path override" }));
    props
        .entry("dry_run".to_owned())
        .or_insert_with(|| json!({ "type": "boolean", "description": "Validate and preview without mutating" }));
    props
        .entry("confirm".to_owned())
        .or_insert_with(|| json!({ "type": "boolean", "description": "Confirm destructive operations" }));
    props
        .entry("follow".to_owned())
        .or_insert_with(|| json!({ "type": "boolean", "description": "Follow operation in Desktop UI" }));
    json!({
        "type": "object",
        "properties": Value::Object(props),
    })
}

fn action_schema(actions: &[&str], extra: Value) -> Value {
    let mut props = extra.as_object().cloned().unwrap_or_default();
    props.insert(
        "action".to_owned(),
        json!({ "type": "string", "enum": actions }),
    );
    let mut schema = schema_common_props(props);
    if let Some(obj) = schema.as_object_mut() {
        obj.insert("required".to_owned(), json!(["action"]));
    }
    schema
}

const TOOLS: &[ToolSpec] = &[
    ToolSpec {
        name: "dataforge_status",
        description: "Check DataForge Desktop Live IPC or headless sidecar health and active workspace.",
        annotations: ToolAnnotations::read_only(false),
        schema: || json!({
            "type": "object",
            "properties": {
                "workspace": { "type": "string", "description": "Optional workspace override" }
            }
        }),
    },
    ToolSpec {
        name: "dataforge_workspace",
        description: "Check, initialize, or open a DataForge workspace.",
        annotations: ToolAnnotations::mutating(false, true, false),
        schema: || action_schema(&["check", "init", "open"], json!({
            "init": { "type": "boolean", "description": "Create workspace directory if missing (action=open)" }
        })),
    },
    ToolSpec {
        name: "dataforge_ui",
        description: "Inspect or control the live DataForge Desktop UI (requires Desktop app).",
        annotations: ToolAnnotations::mutating(false, true, false),
        schema: || action_schema(&["state", "navigate", "gpu", "toast", "follow", "theme", "ui_mode"], json!({
            "route": { "type": "string", "description": "Route (home|sources|jobs|datasets|review|search|export|studio|eval|impact|local-ai|research|pro-labs|diagnostics|settings)" },
            "split": { "type": "string", "description": "Split route or 'off'" },
            "query": { "type": "string" },
            "power": { "type": "string", "enum": ["on", "off", "toggle"] },
            "target": { "type": "string" },
            "title": { "type": "string" },
            "kind": { "type": "string", "enum": ["info", "success", "warning", "error"] },
            "detail": { "type": "string" },
            "enabled": { "type": "boolean" },
            "theme": { "type": "string", "enum": ["dark", "light", "amber", "system"] },
            "ui_mode": { "type": "string", "enum": ["simple", "pro"] }
        })),
    },
    ToolSpec {
        name: "dataforge_source",
        description: "Ingest files or URLs and list extraction profiles.",
        annotations: ToolAnnotations::mutating(false, false, true),
        schema: || action_schema(&["ingest_file", "url_inspect", "url_ingest", "profiles"], json!({
            "source": { "type": "string", "description": "Absolute local file path" },
            "url": { "type": "string", "description": "HTTP/HTTPS URL" },
            "suffix": { "type": "string", "description": "File extension filter (e.g. .pdf)" }
        })),
    },
    ToolSpec {
        name: "dataforge_job",
        description: "Submit, list, inspect, cancel, resume, retry, or wait for extraction jobs.",
        annotations: ToolAnnotations::mutating(false, false, false),
        schema: || action_schema(&["submit", "list", "status", "cancel", "resume", "retry", "wait"], json!({
            "materialization_id": { "type": "string" },
            "profile": { "type": "string", "enum": ["text", "subtitle", "document", "media"] },
            "job_id": { "type": "string" },
            "timeout_s": { "type": "integer" }
        })),
    },
    ToolSpec {
        name: "dataforge_dataset",
        description: "List, search, inspect, rename, or paginate verified datasets.",
        annotations: ToolAnnotations::mutating(false, true, false),
        schema: || action_schema(&["list", "search_names", "get", "rename", "page"], json!({
            "manifest_artifact_id": { "type": "string" },
            "query": { "type": "string" },
            "display_name": { "type": "string" },
            "split": { "type": "string", "enum": ["train", "validation", "test"] },
            "limit": { "type": "integer" },
            "cursor": { "type": "string" }
        })),
    },
    ToolSpec {
        name: "dataforge_review",
        description: "List, inspect, accept, reject, or edit human review queue items.",
        annotations: ToolAnnotations::mutating(false, false, false),
        schema: || action_schema(&["list", "get", "accept", "reject", "edit"], json!({
            "review_id": { "type": "string" },
            "expected_version": { "type": "integer" },
            "reason_code": { "type": "string" },
            "input": { "type": "string" },
            "state": { "type": "string" },
            "limit": { "type": "integer" },
            "cursor": { "type": "string" }
        })),
    },
    ToolSpec {
        name: "dataforge_search",
        description: "Full-text search across records in a verified dataset.",
        annotations: ToolAnnotations::read_only(false),
        schema: || {
            let mut s = schema_common_props(
                json!({
                    "manifest_artifact_id": { "type": "string" },
                    "manifest_content_hash": { "type": "string" },
                    "query": { "type": "string" },
                    "limit": { "type": "integer" },
                    "cursor": { "type": "string" }
                })
                .as_object()
                .cloned()
                .unwrap_or_default(),
            );
            if let Some(obj) = s.as_object_mut() {
                obj.insert(
                    "required".to_owned(),
                    json!(["manifest_artifact_id", "manifest_content_hash", "query"]),
                );
            }
            s
        },
    },
    ToolSpec {
        name: "dataforge_export",
        description: "Prepare or run verified dataset export to a destination directory.",
        annotations: ToolAnnotations::mutating(false, true, false),
        schema: || action_schema(&["prepare", "run"], json!({
            "manifest_artifact_id": { "type": "string" },
            "manifest_content_hash": { "type": "string" },
            "destination_root": { "type": "string", "description": "Existing non-symlink output directory path" }
        })),
    },
    ToolSpec {
        name: "dataforge_diagnostics",
        description: "Run workspace diagnostics, doctor checks, artifact verification, or safe cache fix.",
        annotations: ToolAnnotations::mutating(true, true, false),
        schema: || action_schema(&["status", "doctor", "verify", "fix_safe"], json!({
            "kind": { "type": "string", "enum": ["run", "artifact"] },
            "identifier": { "type": "string" },
            "confirmation": { "type": "string" },
            "expected_count": { "type": "integer" }
        })),
    },
    ToolSpec {
        name: "dataforge_studio",
        description: "Manage Studio hardware probes, training runs, VRAM/presets, bundles, steering pairs, Colab, Kaggle, and SSH GPU hosts.",
        annotations: ToolAnnotations::mutating(true, false, true),
        schema: || action_schema(&[
            "overview", "local_probe", "runs_list", "runs_cancel", "runs_wait",
            "pairs_list", "pairs_add", "pairs_delete", "pairs_from_dataset", "pairs_export_preference",
            "import_pairs", "recipes_list", "bundles_list", "bundles_get", "bundles_register_asset",
            "bundles_build", "finetune_launch", "vlm_finetune_launch", "whisper_finetune_launch",
            "estimate_vram", "export_training_preset", "import_training_preset", "notebook_export",
            "colab_status", "colab_specs", "colab_configure", "colab_login", "colab_exec_cell",
            "colab_download_file", "colab_disconnect", "ssh_probe", "ssh_configure",
            "kaggle_probe", "kaggle_configure", "kaggle_poll_run", "kaggle_reattach_run"
        ], json!({
            "run_id": { "type": "string" },
            "pair_id": { "type": "string" },
            "manifest_artifact_id": { "type": "string" },
            "bundle_id": { "type": "string" },
            "modality": { "type": "string", "enum": ["text", "vlm", "audio_stt"] },
            "base_model": { "type": "string" },
            "trait": { "type": "string" },
            "prompt": { "type": "string" },
            "positive_response": { "type": "string" },
            "negative_response": { "type": "string" },
            "source": { "type": "string" },
            "source_path": { "type": "string" },
            "media_type": { "type": "string" },
            "samples": { "type": "array" },
            "payload": { "type": "object", "description": "Optional extra action parameters" },
            "timeout_s": { "type": "integer" }
        })),
    },
    ToolSpec {
        name: "dataforge_eval",
        description: "Evaluate rubrics/diffs, benchmarks (MLX/MoE/Pareto/LoRA merge/settings/quant), steering, weights, and format conversion.",
        annotations: ToolAnnotations::mutating(true, false, false),
        schema: || action_schema(&[
            "steering_extract", "steering_compare", "adapter_compare", "model_export",
            "weights_inspect", "weights_edit", "weights_stream_bake", "vector_inspect", "vector_edit",
            "eval_run_rubric", "eval_results_list", "eval_diff_runs",
            "settings_finder", "quant_plan", "mlx_eval", "moe_cache_eval", "pareto_eval", "lora_merge",
            "convert_presets", "convert_toolchains", "convert_inspect", "convert_recipes",
            "convert_learn_recipe", "convert_preflight", "convert_run", "convert_verify",
            "convert_format_schema", "convert_format_validate", "convert_format_plan",
            "convert_format_run", "convert_format_verify", "convert_format_inspect"
        ], {
            let mut fields = json!({
                "model_params_b": { "type": "number" },
                "available_vram_gb": { "type": "number" },
                "objective": { "type": "string" },
                "model": { "type": "string" },
                "target_format": { "type": "string" },
                "method": { "type": "string" },
                "trace_expert_ids": { "type": "array" },
                "adapters": { "type": "array" },
                "weights": { "type": "array" },
                "candidates": { "type": "array" },
                "steps": { "type": "array" },
                "expert_size_bytes": { "type": "integer" },
                "fast_tier_slots": { "type": "integer" },
                "ram_tier_slots": { "type": "integer" },
                "matrices": { "type": "object" },
                "task_deltas": { "type": "object" },
            });
            let extra = json!({
                "run_id": { "type": "string" },
                "run_ids": { "type": "array" },
                "vector_id": { "type": "string" },
                "base_model": { "type": "string" },
                "trait": { "type": "string" },
                "prompt": { "type": "string" },
                "rubric": { "type": "object" },
                "samples": { "type": "array" },
                "adapter_path": { "type": "string" },
                "output_name": { "type": "string" },
                "export_format": { "type": "string" },
                "source_path": { "type": "string" },
                "preset": { "type": "string" },
                "recipe_id": { "type": "string" },
                "name": { "type": "string" },
                "output": { "type": "string" },
                "output_path": { "type": "string" },
                "imatrix": { "type": "string" },
                "experts": { "type": "integer" },
                "top_k": { "type": "integer" },
                "group_size": { "type": "integer" },
                "allow_lossy": { "type": "boolean" },
                "all": { "type": "boolean" },
                "payload": { "type": "object", "description": "Optional extra action parameters" }
            });
            fields.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            fields
        }),
    },
    ToolSpec {
        name: "dataforge_hub",
        description: "Search, pull, push, or auth Hugging Face Hub artifacts and manage plugins and capability packs.",
        annotations: ToolAnnotations::mutating(true, false, true),
        schema: || action_schema(&[
            "hf_status", "hf_auth", "hf_search", "hf_pull", "hf_push",
            "plugin_list", "plugin_enable", "plugin_disable", "plugin_invoke", "plugin_remove",
            "plugin_repo_inspect", "plugin_repo_install", "plugin_capability_install",
            "plugin_trust_revision", "plugin_developer_mode_set", "plugin_install_status"
        ], json!({
            "query": { "type": "string" },
            "kind": { "type": "string", "enum": ["model", "dataset"] },
            "repo_id": { "type": "string" },
            "revision": { "type": "string", "description": "Pinned 40-char commit SHA" },
            "artifact_kind": { "type": "string" },
            "run_id": { "type": "string" },
            "vector_id": { "type": "string" },
            "plugin_id": { "type": "string" },
            "install_id": { "type": "string" },
            "repository_url": { "type": "string" },
            "capability": { "type": "string" },
            "payload": { "type": "object", "description": "Optional extra action parameters" }
        })),
    },
    ToolSpec {
        name: "dataforge_labs",
        description: "List or invoke any of the 12 DataForge Labs intelligence modules (App + MCP parity).",
        annotations: ToolAnnotations::mutating(false, false, false),
        schema: || action_schema(&[
            "list", "invoke",
            "auto_repair", "budget_optimizer", "experiment_editor", "forge_hub",
            "intelligence_lab", "mergekit_preview", "model_git", "multi_adapter",
            "node_graph", "notebook_sync", "self_improvement", "studio_bridge"
        ], json!({
            "module": { "type": "string", "description": "Lab module ID when action='invoke'" },
            "op": { "type": "string", "description": "Operation inside the module (default: inspect)" },
            "params": { "type": "object", "description": "Module-specific JSON parameters" }
        })),
    },
    ToolSpec {
        name: "dataforge_pro",
        description: "Inspect Multi-Worker leases, Agent Sandbox policy/audit/exec, and Local AI serve status.",
        annotations: ToolAnnotations::mutating(true, false, false),
        schema: || action_schema(&[
            "multiworker_status", "sandbox_policy_get", "sandbox_audit_list", "sandbox_exec", "local_serve_status"
        ], json!({
            "command": { "type": "string", "description": "Sandbox command (for sandbox_exec)" },
            "limit": { "type": "integer", "description": "Audit entry limit" },
            "timeout_s": { "type": "integer" }
        })),
    },
    ToolSpec {
        name: "dataforge_schema",
        description: "Inspect the dataforge.live.v1 RPC schema index or detailed parameter specs.",
        annotations: ToolAnnotations::read_only(false),
        schema: || json!({
            "type": "object",
            "properties": {
                "filter": { "type": "string", "description": "Method name or namespace prefix (e.g. 'studio')" },
                "full": { "type": "boolean", "description": "Include parameter specs and examples" }
            }
        }),
    },
    ToolSpec {
        name: "dataforge_rpc",
        description: "Execute any canonical dataforge.live.v1 RPC method or multi-step batch.",
        annotations: ToolAnnotations::mutating(true, false, true),
        schema: || schema_common_props(json!({
            "method": { "type": "string", "description": "Canonical RPC method (e.g. 'health.ping')" },
            "payload": { "type": "object", "description": "Method parameter object" },
            "steps": { "type": "array", "description": "Batch steps array sent as live.batch ops" },
            "stop_on_error": { "type": "boolean" },
            "timeout_s": { "type": "integer" }
        }).as_object().cloned().unwrap_or_default()),
    },
];

#[cfg(test)]
#[path = "mcp_tests.rs"]
mod tests;
