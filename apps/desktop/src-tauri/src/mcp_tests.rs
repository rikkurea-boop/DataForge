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
        profile: "default".into(),
        opts,
        max_bytes,
        print_config: None,
        install_target: None,
        show_help: false,
    })
}

#[test]
fn mcp_profile_isolation() {
    let mut server = test_server(true, DEFAULT_MAX_BYTES);
    let list = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
    let research = json!({"name":crate::mcp_research::RESEARCH_TOOL_NAME,"arguments":{"action":"broker_sign"}});
    // Default profile exposes 18 tools (17 TOOLS + dataforge_research).
    assert_eq!(server.handle_raw_line(list).unwrap()["result"]["tools"].as_array().unwrap().len(), 18);
    // Forbidden action on dataforge_research is rejected in default profile too.
    assert_eq!(server.handle_tools_call(json!(1), Some(&research))["error"]["code"], JSONRPC_INVALID_PARAMS);
    let opts = CliGlobalOpts::default();
    assert!(parse_mcp_args(&["--profile=unknown".into()], &opts).is_err());
    server.cfg = parse_mcp_args(&["--profile".into(),"paper2exec".into()], &opts).unwrap();
    assert!(mcp_command_and_args(&server.cfg).1.windows(2).any(|p| p == ["--profile","paper2exec"]));
    assert_eq!(server.handle_raw_line(list).unwrap()["result"]["tools"].as_array().unwrap().len(), 1);
    for tool in TOOLS {
        assert!(server.handle_tools_call(json!(1), Some(&json!({"name":tool.name})))["error"].is_object());
    }
    let forbidden = json!({"name":crate::mcp_research::RESEARCH_TOOL_NAME,"arguments":{"action":"broker_sign"}});
    assert_eq!(server.handle_tools_call(json!(1), Some(&forbidden))["error"]["code"], JSONRPC_INVALID_PARAMS);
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
fn tool_catalog_has_18_compact_snake_case_tools() {
    let defs = tool_definitions();
    assert_eq!(defs.len(), 17);
    let default_defs = default_profile_tool_definitions();
    assert_eq!(default_defs.len(), 18);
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
            "dataforge_labs",
            "dataforge_pro",
            "dataforge_schema",
            "dataforge_rpc",
        ]
    );
    for t in &default_defs {
        assert!(
            is_valid_snake_case_tool(t["name"].as_str().unwrap()),
            "invalid tool name: {}",
            t["name"]
        );
    }
    let serialized = serde_json::to_string(&json!({ "tools": default_defs })).unwrap();
    assert!(
        serialized.len() < 32_768,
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
fn v150_full_mcp_coverage_labs_pro_benchmarks_and_ui_dry_run() {
    let mut srv = test_server(true, DEFAULT_MAX_BYTES);
    let labs_dry = srv
        .handle_raw_line(
            r#"{"jsonrpc":"2.0","id":150,"method":"tools/call","params":{"name":"dataforge_labs","arguments":{"action":"auto_repair","op":"diagnose","workspace":"/tmp/ws","params":{"mode":"diagnose"},"dry_run":true}}}"#,
        )
        .unwrap();
    assert_eq!(labs_dry["result"]["isError"], false, "labs dry_run: {labs_dry}");
    let labs_txt = labs_dry["result"]["content"][0]["text"].as_str().unwrap();
    assert!(labs_txt.contains("labs.invoke"));
    assert!(labs_txt.contains("auto_repair"));
    assert!(labs_txt.contains("diagnose"));

    let pro_dry = srv
        .handle_raw_line(
            r#"{"jsonrpc":"2.0","id":151,"method":"tools/call","params":{"name":"dataforge_pro","arguments":{"action":"multiworker_status","workspace":"/tmp/ws","dry_run":true}}}"#,
        )
        .unwrap();
    assert_eq!(pro_dry["result"]["isError"], false, "pro dry_run: {pro_dry}");
    assert!(pro_dry["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("pro.multiworker.status"));

    let bench_dry = srv
        .handle_raw_line(
            r#"{"jsonrpc":"2.0","id":152,"method":"tools/call","params":{"name":"dataforge_eval","arguments":{"action":"settings_finder","workspace":"/tmp/ws","dry_run":true}}}"#,
        )
        .unwrap();
    assert_eq!(bench_dry["result"]["isError"], false, "bench dry_run: {bench_dry}");
    assert!(bench_dry["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("benchmark.settings_finder"));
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
        profile: "default".into(),
        opts,
        max_bytes: DEFAULT_MAX_BYTES,
        print_config: None,
        install_target: None,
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

    // Allow generous headroom on Windows CI, where each poll's discovery::open_private
    // runs four PowerShell ACL checks (two polls = eight spawns under parallel test load).
    let (err, job_wait) = call(&mut srv, json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"dataforge_job","arguments":{"action":"wait","job_id":"j-1","timeout_s":30}}}));
    assert!(!err, "job wait failed: {job_wait}");
    assert_eq!(job_wait["done"], true);
    assert_eq!(job_wait["exitCode"], 0);

    let (err, run_wait) = call(&mut srv, json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"dataforge_studio","arguments":{"action":"runs_wait","run_id":"r-1","timeout_s":30}}}));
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

#[test]
fn paper2exec_resolves_active_workspace_from_live_ipc_when_omitted() {
    use std::io::{BufRead, BufReader, Write};

    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp_root = std::env::temp_dir().join(format!("df-mcp-p2e-live-{}", uuid::Uuid::new_v4()));
    crate::discovery::prepare_directory(&tmp_root).unwrap();
    let _tmp_guard = TempDirGuard { path: tmp_root.clone() };
    let ws_dir = tmp_root.join("active-research-ws");
    std::fs::create_dir_all(&ws_dir).unwrap();
    let live_path = tmp_root.join("live.json");
    let _live_guard = EnvVarGuard::set("DATAFORGE_LIVE_FILE", live_path.to_str().unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let token = "p2e-loopback-token".to_owned();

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
        let handler = |_method: &str, _payload: &Value| -> Result<Value, String> {
            Ok(json!({}))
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
                            let mut reply = dispatch_live_op_inprocess(op, pl, &live, &target);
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

    let srv = McpServer::new(McpConfig {
        profile: crate::mcp_research::RESEARCH_PROFILE.to_owned(),
        opts: CliGlobalOpts {
            headless: false,
            launch: false,
            workspace: None,
            actor: "mcp".to_owned(),
            ..CliGlobalOpts::default()
        },
        max_bytes: DEFAULT_MAX_BYTES,
        print_config: None,
        install_target: None,
        show_help: false,
    });
    let resolved = srv.resolve_research_workspace().unwrap();
    assert_eq!(resolved, ws_dir);

    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
}

#[test]
fn mcp_install_flag_parses_default_and_explicit_targets() {
    let opts = CliGlobalOpts::default();
    let cfg_default = parse_mcp_args(&["--install".into()], &opts).unwrap();
    assert_eq!(cfg_default.install_target.as_deref(), Some("all"));
    let cfg_explicit = parse_mcp_args(&["--install=claude_code".into()], &opts).unwrap();
    assert_eq!(cfg_explicit.install_target.as_deref(), Some("claude_code"));
}
