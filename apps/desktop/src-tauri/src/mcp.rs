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
    opts: CliGlobalOpts,
    max_bytes: usize,
    print_config: Option<String>,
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
    let mut show_help = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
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
            other => {
                return Err(format!("unknown mcp option '{other}' (run `dforge mcp --help`)"));
            }
        }
    }

    Ok(McpConfig {
        opts,
        max_bytes,
        print_config,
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

fn resolve_mcp_command() -> String {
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
  --max-bytes <N>         Max bytes per tool response (default: {DEFAULT_MAX_BYTES}, range: {MIN_MAX_BYTES}..{MAX_MAX_BYTES})
  --timeout <SECS>        Override RPC / wait timeout in seconds
  --print-config [CLIENT] Print MCP client config (claude|cursor|vscode|antigravity|codex)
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
            "tools/list" => jsonrpc_ok(req_id, json!({ "tools": tool_definitions() })),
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

        if !TOOLS.iter().any(|t| t.name == name) {
            return jsonrpc_error(id, JSONRPC_INVALID_PARAMS, &format!("Unknown tool: {name}"));
        }

        let outcome = self.dispatch_tool(name, &args);
        let (is_error, value) = match outcome {
            Ok(val) => (false, val),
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
            let connect_secs = if opts.launch { 8 } else { 3 };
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
            "dataforge_eval" => self.dispatch_action_table(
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
                ],
            ),
            "dataforge_hub" => self.tool_hub(args),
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
            other => Err(invalid_param_err(&format!(
                "unsupported ui action '{other}' (expected: state | navigate | gpu | toast | follow)"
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
                ("notebook_export", "studio.notebook.export"),
                ("colab_status", "studio.colab.status"),
                ("colab_specs", "studio.colab.specs"),
                ("colab_configure", "studio.colab.configure"),
                ("colab_disconnect", "studio.colab.disconnect"),
                ("ssh_probe", "studio.ssh.probe"),
                ("ssh_configure", "studio.ssh.configure"),
            ],
        )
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
                    ("hf_search", "studio.hf.search"),
                    ("hf_pull", "studio.hf.pull"),
                    ("hf_push", "studio.hf.push"),
                    ("plugin_list", "plugin.list"),
                    ("plugin_install_status", "plugin.install.status"),
                ],
            ),
        }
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
        schema: || action_schema(&["state", "navigate", "gpu", "toast", "follow"], json!({
            "route": { "type": "string", "description": "Route name (home|sources|jobs|datasets|review|search|export|studio|eval|diagnostics|settings)" },
            "split": { "type": "string", "description": "Split route or 'off'" },
            "query": { "type": "string" },
            "power": { "type": "string", "enum": ["on", "off", "toggle"] },
            "target": { "type": "string" },
            "title": { "type": "string" },
            "kind": { "type": "string", "enum": ["info", "success", "warning", "error"] },
            "detail": { "type": "string" },
            "enabled": { "type": "boolean" }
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
        description: "Manage Studio hardware probes, training runs, steering pairs, Colab, and SSH GPU hosts.",
        annotations: ToolAnnotations::mutating(true, false, true),
        schema: || action_schema(&[
            "overview", "local_probe", "runs_list", "runs_cancel", "runs_wait",
            "pairs_list", "pairs_add", "pairs_delete", "pairs_from_dataset", "pairs_export_preference",
            "import_pairs", "recipes_list", "bundles_list", "bundles_get", "bundles_register_asset",
            "bundles_build", "finetune_launch", "vlm_finetune_launch", "notebook_export",
            "colab_status", "colab_specs", "colab_configure", "colab_disconnect", "ssh_probe", "ssh_configure"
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
        description: "Evaluate rubrics/diffs, extract/compare steering vectors, inspect weights, and export models.",
        annotations: ToolAnnotations::mutating(true, false, false),
        schema: || action_schema(&[
            "steering_extract", "steering_compare", "adapter_compare", "model_export",
            "weights_inspect", "weights_edit", "weights_stream_bake", "vector_inspect", "vector_edit",
            "eval_run_rubric", "eval_results_list", "eval_diff_runs"
        ], json!({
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
            "payload": { "type": "object", "description": "Optional extra action parameters" }
        })),
    },
    ToolSpec {
        name: "dataforge_hub",
        description: "Search, pull, or push Hugging Face Hub artifacts and inspect/toggle plugins.",
        annotations: ToolAnnotations::mutating(true, false, true),
        schema: || action_schema(&[
            "hf_status", "hf_search", "hf_pull", "hf_push",
            "plugin_list", "plugin_enable", "plugin_disable", "plugin_install_status"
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
            "payload": { "type": "object", "description": "Optional extra action parameters" }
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
mod tests {
    use super::*;
    use crate::live_ipc::{dispatch_live_op_inprocess, LiveDiscoveryFile, LiveState, RpcTarget};
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvVarGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
            Self { key, prev }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            if let Some(ref v) = self.prev {
                std::env::set_var(self.key, v);
            } else {
                std::env::remove_var(self.key);
            }
        }
    }

    struct TempDirGuard {
        path: PathBuf,
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn test_server(headless: bool, max_bytes: usize) -> McpServer {
        let opts = CliGlobalOpts {
            headless,
            actor: "mcp-test".to_owned(),
            ..CliGlobalOpts::default()
        };
        McpServer::new(McpConfig {
            opts,
            max_bytes,
            print_config: None,
            show_help: false,
        })
    }

    fn is_valid_snake_case_tool(name: &str) -> bool {
        let mut chars = name.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        first.is_ascii_lowercase()
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    }

    #[test]
    fn tool_catalog_has_15_compact_snake_case_tools() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), 15);
        assert_eq!(
            defs.iter().map(|tool| tool.name).collect::<Vec<_>>(),
            [
                "dataforge_status",
                "dataforge_workspace",
                "dataforge_ui",
                "dataforge_source",
                "dataforge_job",
                "dataforge_dataset",
                "dataforge_review",
                "dataforge_search",
                "dataforge_export",
                "dataforge_diagnostics",
                "dataforge_studio",
                "dataforge_eval",
                "dataforge_hub",
                "dataforge_schema",
                "dataforge_rpc",
            ]
        );
        for t in &defs {
            assert!(
                is_valid_snake_case_tool(t.name),
                "invalid tool name: {}",
                t.name
            );
        }
        let serialized = serde_json::to_string(&json!({ "tools": defs })).unwrap();
        assert!(
            serialized.len() < 18_432,
            "tools/list payload too large: {} bytes",
            serialized.len()
        );
        let studio_props = defs
            .iter()
            .find(|t| t.name == "dataforge_studio")
            .unwrap()
            .input_schema["properties"]
            .as_object()
            .unwrap();
        for key in ["prompt", "positive_response", "negative_response"] {
            assert!(studio_props.contains_key(key), "dataforge_studio missing {key}");
        }
        let eval_props = defs
            .iter()
            .find(|t| t.name == "dataforge_eval")
            .unwrap()
            .input_schema["properties"]
            .as_object()
            .unwrap();
        assert!(eval_props.contains_key("output_name"), "dataforge_eval missing output_name");
    }

    #[test]
    fn initialize_negotiates_supported_and_fallback_versions() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let resp = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
            )
            .unwrap();
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(resp["result"]["serverInfo"]["name"], "dataforge");

        let fallback = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}"#,
            )
            .unwrap();
        assert_eq!(fallback["result"]["protocolVersion"], "2025-03-26");
    }

    #[test]
    fn notifications_emit_no_response_and_ping_succeeds() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        assert!(srv
            .handle_raw_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none());
        let pong = srv
            .handle_raw_line(r#"{"jsonrpc":"2.0","id":"p1","method":"ping"}"#)
            .unwrap();
        assert_eq!(pong["id"], "p1");
        assert_eq!(pong["result"], json!({}));
    }

    #[test]
    fn parse_and_method_errors_follow_jsonrpc_codes() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let parse_err = srv.handle_raw_line("{not-json").unwrap();
        assert_eq!(parse_err["error"]["code"], JSONRPC_PARSE_ERROR);

        let missing_method = srv
            .handle_raw_line(r#"{"jsonrpc":"2.0","id":9,"method":"unknown/op"}"#)
            .unwrap();
        assert_eq!(missing_method["id"], 9);
        assert_eq!(missing_method["error"]["code"], JSONRPC_METHOD_NOT_FOUND);

        let bad_tool = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"nope","arguments":{}}}"#,
            )
            .unwrap();
        assert_eq!(bad_tool["error"]["code"], JSONRPC_INVALID_PARAMS);
    }

    #[test]
    fn mcp_rejects_duplicate_keys_in_training_tool_arguments() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let reply = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"dataforge_rpc","arguments":{"method":"studio.import_training_preset","payload":{"preset_json":{"schema_version":"dataforge.training_preset.v1","pro_config":{"seed":1,"seed":2}}}}}}"#,
            )
            .unwrap();
        assert_eq!(reply["id"], 17);
        assert_eq!(reply["error"]["code"], JSONRPC_INVALID_PARAMS);
        assert_eq!(reply["error"]["data"]["code"], "DF618");
    }

    #[test]
    fn resources_list_and_read_schema_work() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let list = srv
            .handle_raw_line(r#"{"jsonrpc":"2.0","id":3,"method":"resources/list"}"#)
            .unwrap();
        let uris: Vec<&str> = list["result"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r["uri"].as_str())
            .collect();
        assert_eq!(uris, vec!["dataforge://status", "dataforge://schema"]);

        let read_schema = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":4,"method":"resources/read","params":{"uri":"dataforge://schema"}}"#,
            )
            .unwrap();
        let text = read_schema["result"]["contents"][0]["text"]
            .as_str()
            .unwrap();
        let doc: Value = serde_json::from_str(text).unwrap();
        assert_eq!(doc["protocol"], LIVE_PROTOCOL);

        let missing_res = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"dataforge://nope"}}"#,
            )
            .unwrap();
        assert_eq!(missing_res["error"]["code"], MCP_RESOURCE_NOT_FOUND);
    }

    #[test]
    fn dataforge_schema_and_rpc_safety_gates_work() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let schema_call = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"dataforge_schema","arguments":{"filter":"health.ping","full":true}}}"#,
            )
            .unwrap();
        assert_eq!(schema_call["result"]["isError"], false);
        let schema_txt = schema_call["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(schema_txt.contains("health.ping"));

        let dry = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"dataforge_rpc","arguments":{"method":"secrets.set","workspace":"/tmp/ws","payload":{"slot":"hf_token","value":"super-secret-value"},"dry_run":true}}}"#,
            )
            .unwrap();
        assert_eq!(dry["result"]["isError"], false);
        let dry_txt = dry["result"]["content"][0]["text"].as_str().unwrap();
        assert!(dry_txt.contains("\"dryRun\":true"));
        assert!(!dry_txt.contains("super-secret-value"));

        let blocked = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"dataforge_rpc","arguments":{"method":"plugin.remove","payload":{"plugin_id":"demo"}}}}"#,
            )
            .unwrap();
        assert_eq!(blocked["result"]["isError"], true);
        let blocked_txt = blocked["result"]["content"][0]["text"].as_str().unwrap();
        assert!(blocked_txt.contains("DF_CONFIRM_REQUIRED"));
    }

    #[test]
    fn ui_tool_returns_offline_in_headless_mode() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let res = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"dataforge_ui","arguments":{"action":"state"}}}"#,
            )
            .unwrap();
        assert_eq!(res["result"]["isError"], true);
        let txt = res["result"]["content"][0]["text"].as_str().unwrap();
        assert!(txt.contains("DF_IPC_OFFLINE"));
    }

    #[test]
    fn byte_budget_truncates_utf8_safely() {
        let long_vn = "Tiếng Việt có dấu ".repeat(400);
        let val = json!({ "data": long_vn });
        let out = serialize_bounded_json(&val, 4096);
        assert!(out.len() <= 4096);
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["truncated"], true);
        assert_eq!(parsed["maxBytes"], 4096);
    }

    #[test]
    fn serve_rejects_oversized_line_and_handles_stream() {
        let huge = format!("{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"{}\"}}\n", "a".repeat(MAX_REQUEST_BYTES + 16));
        let input = format!("{huge}{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}}\n");
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let mut out = Vec::new();
        srv.serve(Cursor::new(input.as_bytes()), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["error"]["code"], JSONRPC_INVALID_REQUEST);
        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[1]["result"], json!({}));
    }

    #[test]
    fn print_config_formats_clients_without_tokens() {
        let base = CliGlobalOpts::default();
        let ws = std::env::temp_dir().join("df-mcp-ws").display().to_string();
        let cfg = parse_mcp_args(
            &[
                "--headless".to_owned(),
                "--workspace".to_owned(),
                ws.clone(),
                "--print-config".to_owned(),
                "claude".to_owned(),
            ],
            &base,
        )
        .unwrap();
        let rendered = render_client_config("claude", &cfg).unwrap();
        let parsed: Value = serde_json::from_str(&rendered).unwrap();
        assert!(parsed["mcpServers"]["dataforge"]["command"].is_string());
        let args = parsed["mcpServers"]["dataforge"]["args"]
            .as_array()
            .unwrap();
        assert!(args.iter().any(|v| v == "mcp"));
        assert!(args.iter().any(|v| v == "--headless"));
        assert!(args.iter().any(|v| v == &ws));
        assert!(!rendered.contains("token"));

        let codex = render_client_config("codex", &cfg).unwrap();
        assert!(codex.contains("[mcp_servers.dataforge]"));

        let vscode = render_client_config("vscode", &cfg).unwrap();
        let vscode_json: Value = serde_json::from_str(&vscode).unwrap();
        assert_eq!(vscode_json["servers"]["dataforge"]["type"], "stdio");
    }

    #[test]
    fn extract_rpc_payload_merges_top_level_and_payload_and_rejects_invalid() {
        let mut args = Map::new();
        args.insert("action".to_owned(), json!("pairs_add"));
        args.insert("trait".to_owned(), json!("concise"));
        args.insert("dry_run".to_owned(), json!(true));
        args.insert(
            "payload".to_owned(),
            json!({
                "trait": "verbose",
                "prompt": "Hi",
                "positive_response": "Hey.",
                "negative_response": "Greetings!"
            }),
        );
        let merged = extract_rpc_payload(&args, &["action"]).unwrap();
        assert_eq!(merged["trait"], "concise");
        assert_eq!(merged["prompt"], "Hi");
        assert_eq!(merged["positive_response"], "Hey.");
        assert!(merged.get("action").is_none());
        assert!(merged.get("dry_run").is_none());

        let mut bad = Map::new();
        bad.insert("payload".to_owned(), json!("not-an-object"));
        let err = extract_rpc_payload(&bad, &[]).unwrap_err();
        assert_eq!(err.code, "DF_INVALID_PARAMS");
    }

    #[test]
    fn resources_templates_list_returns_empty_array() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let resp = srv
            .handle_raw_line(r#"{"jsonrpc":"2.0","id":77,"method":"resources/templates/list"}"#)
            .unwrap();
        assert_eq!(resp["id"], 77);
        assert_eq!(resp["result"]["resourceTemplates"], json!([]));
    }

    #[test]
    fn actor_flag_precedence_over_env_and_print_config_preserves_flags() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvVarGuard::set("DATAFORGE_ACTOR", "env-actor");

        let base = CliGlobalOpts {
            actor: "cli-actor".to_owned(),
            actor_explicit: true,
            no_follow: true,
            yes: true,
            dry_run: true,
            ..CliGlobalOpts::default()
        };
        let ws = std::env::temp_dir()
            .join("df-mcp-ws-flags")
            .display()
            .to_string();
        let cfg = parse_mcp_args(
            &[
                "--headless".to_owned(),
                "--max-bytes".to_owned(),
                "8192".to_owned(),
                "--timeout".to_owned(),
                "45".to_owned(),
                "--workspace".to_owned(),
                ws.clone(),
            ],
            &base,
        )
        .unwrap();
        assert_eq!(cfg.opts.actor, "cli-actor");
        assert!(!cfg.opts.yes);
        assert!(!cfg.opts.dry_run);

        let rendered = render_client_config("claude", &cfg).unwrap();
        let parsed: Value = serde_json::from_str(&rendered).unwrap();
        let args: Vec<&str> = parsed["mcpServers"]["dataforge"]["args"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for expected in [
            "mcp",
            "--headless",
            "--no-follow",
            "--actor",
            "cli-actor",
            "--max-bytes",
            "8192",
            "--timeout",
            "45",
            "--workspace",
            ws.as_str(),
        ] {
            assert!(args.contains(&expected), "missing {expected} in {args:?}");
        }

        let env_cfg = parse_mcp_args(&[], &CliGlobalOpts::default()).unwrap();
        assert_eq!(env_cfg.opts.actor, "env-actor");
    }

    #[test]
    fn batch_safety_gate_blocks_nested_payload_destructive_steps() {
        let mut srv = test_server(false, DEFAULT_MAX_BYTES);
        for req in [
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"dataforge_rpc","arguments":{"steps":[{"op":"live.rpc","method":"plugin.remove","payload":{"plugin_id":"x"}}]}}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"dataforge_rpc","arguments":{"steps":[{"op":"live.rpc","payload":{"method":"plugin.remove","payload":{"plugin_id":"x"}}}]}}}"#,
        ] {
            let resp = srv.handle_raw_line(req).unwrap();
            assert_eq!(resp["result"]["isError"], true);
            let txt = resp["result"]["content"][0]["text"].as_str().unwrap();
            assert!(txt.contains("DF_CONFIRM_REQUIRED"), "got: {txt}");
        }
    }

    #[test]
    fn live_ipc_tcp_round_trip_exercises_status_ui_dry_run_batch_and_wait() {
        use std::io::{BufRead, BufReader, Write};

        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp_root = std::env::temp_dir().join(format!("df-mcp-live-test-{}", uuid::Uuid::new_v4()));
        crate::discovery::prepare_directory(&tmp_root).unwrap();
        let _tmp_guard = TempDirGuard { path: tmp_root.clone() };
        let ws_dir = tmp_root.join("ws");
        std::fs::create_dir_all(&ws_dir).unwrap();
        let ws_open_dir = tmp_root.join("ws2");
        std::fs::create_dir_all(&ws_open_dir).unwrap();
        let live_path = tmp_root.join("live.json");
        let _live_guard = EnvVarGuard::set("DATAFORGE_LIVE_FILE", live_path.to_str().unwrap());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let token = "mcp-loopback-token".to_owned();

        let info = LiveDiscoveryFile {
            protocol: LIVE_PROTOCOL.to_owned(),
            pid: std::process::id(),
            host: "127.0.0.1".to_owned(),
            port,
            token: token.clone(),
            app_version: env!("CARGO_PKG_VERSION").to_owned(),
            started_at_ms: 1,
        };
        let mut f = crate::discovery::open_private(&live_path, true).unwrap();
        serde_json::to_writer(&mut f, &info).unwrap();
        f.flush().unwrap();
        // Close the exclusive write handle before live_ipc opens live.json for reading (Windows share_mode(0)).
        drop(f);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let ws_clone = ws_dir.clone();
        let handle = std::thread::spawn(move || {
            let live = LiveState::default();
            let prefs = Mutex::new(crate::WorkspacePreference {
                workspace: Some(ws_clone),
                recent_workspaces: Vec::new(),
                ..crate::WorkspacePreference::default()
            });
            let job_polls = AtomicUsize::new(0);
            let run_polls = AtomicUsize::new(0);
            let handler = |method: &str, payload: &Value| -> Result<Value, String> {
                match method {
                    "health.ping" => Ok(json!({ "state": "healthy" })),
                    "dataset.list" | "workspace.check" => Ok(json!({ "ok": true, "received": payload })),
                    "job.status" => {
                        let n = job_polls.fetch_add(1, Ordering::SeqCst);
                        Ok(json!({
                            "job_id": payload["job_id"],
                            "state": if n == 0 { "RUNNING" } else { "SUCCEEDED" },
                        }))
                    }
                    "studio.runs.list" => {
                        let n = run_polls.fetch_add(1, Ordering::SeqCst);
                        Ok(json!({
                            "runs": [{
                                "run_id": "r-1",
                                "status": if n == 0 { "running" } else { "completed" },
                            }]
                        }))
                    }
                    _ => Err(format!("unexpected mock rpc: {method}")),
                }
            };
            let target = RpcTarget::Mock {
                preferences: &prefs,
                handler: &handler,
            };
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(&stream);
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) > 0 {
                            if let Ok(req) = serde_json::from_str::<Value>(line.trim()) {
                                let op = req.get("op").and_then(Value::as_str).unwrap_or("");
                                let empty = json!({});
                                let pl = req.get("payload").unwrap_or(&empty);
                                let id = req.get("id").cloned().unwrap_or(Value::Null);
                                let valid_proto = req.get("protocol").and_then(Value::as_str) == Some(LIVE_PROTOCOL);
                                let valid_tok = req.get("token").and_then(Value::as_str) == Some(token.as_str());
                                let mut reply = if !valid_proto || !valid_tok {
                                    json!({ "id": id, "ok": false, "error": "unauthorized" })
                                } else {
                                    dispatch_live_op_inprocess(op, pl, &live, &target)
                                };
                                if let Some(obj) = reply.as_object_mut() {
                                    obj.insert("id".to_owned(), id);
                                }
                                let encoded = serde_json::to_string(&reply).unwrap();
                                let mut writer = &stream;
                                let _ = writer.write_all(encoded.as_bytes());
                                let _ = writer.write_all(b"\n");
                                let _ = writer.flush();
                            }
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let opts = CliGlobalOpts {
            headless: false,
            actor: "mcp".to_owned(),
            interval_ms: 10,
            ..CliGlobalOpts::default()
        };
        let mut srv = McpServer::new(McpConfig {
            opts,
            max_bytes: DEFAULT_MAX_BYTES,
            print_config: None,
            show_help: false,
        });

        let call = |srv: &mut McpServer, req: Value| -> (bool, Value) {
            let line = serde_json::to_string(&req).unwrap();
            let resp = srv.handle_raw_line(&line).unwrap();
            let is_err = resp["result"]["isError"].as_bool().unwrap();
            let txt = resp["result"]["content"][0]["text"].as_str().unwrap();
            let body: Value = serde_json::from_str(txt).unwrap();
            (is_err, body)
        };

        let (err, st) = call(&mut srv, json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"dataforge_status","arguments":{}}}));
        assert!(!err, "status err: {st}");
        assert_eq!(st["mode"], "live");
        assert_eq!(st["connected"], true);

        for ui_args in [
            json!({"action": "state"}),
            json!({"action": "navigate", "route": "studio"}),
            json!({"action": "gpu", "power": "on"}),
            json!({"action": "toast", "title": "Hi", "kind": "info"}),
            json!({"action": "follow", "enabled": false}),
        ] {
            let (err, body) = call(&mut srv, json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"dataforge_ui","arguments":ui_args}}));
            assert!(!err, "ui err: {body}");
        }

        // Bug #4 regression: live dry_run without --workspace must succeed using Desktop activeWorkspace.
        let (err, dry_ds) = call(&mut srv, json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"dataforge_dataset","arguments":{"action":"list","dry_run":true}}}));
        assert!(!err, "dry_run without workspace failed: {dry_ds}");
        assert_eq!(dry_ds["dryRun"], true);
        assert_eq!(dry_ds["normalizedPayload"]["workspace"], ws_dir.display().to_string());

        // Bug #1 regression: dataforge_rpc batch sends "ops" to real handle_live_batch.
        let (err, batch) = call(&mut srv, json!({
            "jsonrpc":"2.0","id":4,"method":"tools/call",
            "params":{"name":"dataforge_rpc","arguments":{"steps":[
                {"op":"live.rpc","method":"health.ping","payload":{}},
                {"op":"live.rpc","method":"dataset.list","payload":{}}
            ]}}
        }));
        assert!(!err, "batch failed: {batch}");
        assert_eq!(batch["allOk"], true);
        assert_eq!(batch["count"], 2);

        let (err, dry_sec) = call(&mut srv, json!({
            "jsonrpc":"2.0","id":5,"method":"tools/call",
            "params":{"name":"dataforge_rpc","arguments":{"method":"secrets.set","payload":{"slot":"hf_token","value":"top-secret"},"dry_run":true}}
        }));
        assert!(!err, "secrets dry_run failed: {dry_sec}");
        assert_eq!(dry_sec["normalizedPayload"]["value"], "[REDACTED]");

        let (err, job_wait) = call(&mut srv, json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"dataforge_job","arguments":{"action":"wait","job_id":"j-1","timeout_s":5}}}));
        assert!(!err, "job wait failed: {job_wait}");
        assert_eq!(job_wait["done"], true);
        assert_eq!(job_wait["exitCode"], 0);

        let (err, run_wait) = call(&mut srv, json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"dataforge_studio","arguments":{"action":"runs_wait","run_id":"r-1","timeout_s":5}}}));
        assert!(!err, "runs_wait failed: {run_wait}");
        assert_eq!(run_wait["done"], true);
        assert_eq!(run_wait["exitCode"], 0);

        let (err, ws_open) = call(&mut srv, json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"dataforge_workspace","arguments":{"action":"open","workspace":ws_open_dir.display().to_string()}}}));
        assert!(!err, "workspace open failed: {ws_open}");
        assert_eq!(srv.cfg.opts.workspace.as_deref(), Some(ws_open_dir.to_string_lossy().as_ref()));

        // Relative workspace & path normalization + navigate empty-string validation.
        let (err_rel, rel_ds) = call(&mut srv, json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"dataforge_dataset","arguments":{"action":"list","workspace":"./rel-ws","dry_run":true}}}));
        assert!(!err_rel, "relative workspace failed: {rel_ds}");
        let resolved_rel_ws = rel_ds["normalizedPayload"]["workspace"].as_str().unwrap();
        assert!(PathBuf::from(resolved_rel_ws).is_absolute());
        assert!(!resolved_rel_ws.contains("/./"), "got {resolved_rel_ws}");

        let (err_src, rel_src) = call(&mut srv, json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"dataforge_source","arguments":{"action":"ingest_file","source":"./sample.txt","dry_run":true}}}));
        assert!(!err_src, "relative source failed: {rel_src}");
        let resolved_src = rel_src["normalizedPayload"]["source"].as_str().unwrap();
        assert!(PathBuf::from(resolved_src).is_absolute());
        assert!(!resolved_src.contains("/./"), "got {resolved_src}");

        for bad_nav in [
            json!({"action": "navigate", "route": ""}),
            json!({"action": "navigate", "route": "   "}),
            json!({"action": "navigate", "split": ""}),
            json!({"action": "navigate", "route": Value::Null}),
        ] {
            let (err_nav, nav_body) = call(&mut srv, json!({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"dataforge_ui","arguments":bad_nav}}));
            assert!(err_nav, "expected navigate error, got: {nav_body}");
            assert_eq!(nav_body["error"]["code"], "DF_INVALID_PARAMS");
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn resolve_abs_path_collapses_relative_segments_and_preserves_template_literals() {
        let cwd = std::env::current_dir().unwrap();
        let dot = resolve_abs_path_str("./alpha/beta");
        assert_eq!(dot, cwd.join("alpha").join("beta").display().to_string());
        let parent = resolve_abs_path_str("alpha/../gamma");
        assert_eq!(parent, cwd.join("gamma").display().to_string());
        // Already-absolute paths retain segments intact so backend traversal guards still apply.
        let abs_parent = if cfg!(windows) {
            r"C:\tmp\..\etc"
        } else {
            "/tmp/../etc"
        };
        assert_eq!(resolve_abs_path_str(abs_parent), abs_parent);
        assert!(resolve_abs_if_literal_path("${steps[0].result.path}").is_none());
        assert_eq!(
            resolve_abs_if_literal_path(" ./sample.txt "),
            Some(cwd.join("sample.txt").display().to_string())
        );
    }

    #[test]
    fn v050_multimodal_and_v040_eval_mcp_actions_work() {
        let mut srv = test_server(true, DEFAULT_MAX_BYTES);
        let schema_res = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":90,"method":"tools/call","params":{"name":"dataforge_schema","arguments":{"filter":"studio.bundles","full":true}}}"#,
            )
            .unwrap();
        assert_eq!(schema_res["result"]["isError"], false);
        let schema_txt = schema_res["result"]["content"][0]["text"].as_str().unwrap();
        for method in [
            "studio.bundles.list",
            "studio.bundles.get",
            "studio.bundles.register_asset",
            "studio.bundles.build",
        ] {
            assert!(schema_txt.contains(method), "missing schema for {method}");
        }

        let rubric_dry = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":91,"method":"tools/call","params":{"name":"dataforge_eval","arguments":{"action":"eval_run_rubric","workspace":"/tmp/ws","rubric":{"rules":[{"kind":"exact_match","target":"ok"}]},"samples":[{"prompt":"p","output":"ok"}],"dry_run":true}}}"#,
            )
            .unwrap();
        assert_eq!(rubric_dry["result"]["isError"], false, "rubric dry_run: {rubric_dry}");
        assert!(rubric_dry["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("studio.eval.run_rubric"));

        let vlm_dry = srv
            .handle_raw_line(
                r#"{"jsonrpc":"2.0","id":92,"method":"tools/call","params":{"name":"dataforge_studio","arguments":{"action":"vlm_finetune_launch","workspace":"/tmp/ws","bundle_id":"bundle-1","base_model":"Qwen/Qwen2.5-VL-3B-Instruct","dry_run":true}}}"#,
            )
            .unwrap();
        assert_eq!(vlm_dry["result"]["isError"], false, "vlm dry_run: {vlm_dry}");
        assert!(vlm_dry["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("studio.vlm.finetune.launch"));
    }
}
