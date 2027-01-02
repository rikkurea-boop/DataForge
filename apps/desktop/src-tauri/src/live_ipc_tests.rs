use super::*;

fn test_live_and_prefs() -> (LiveState, Mutex<crate::WorkspacePreference>) {
    let live = LiveState::default();
    {
        let mut g = live.inner.lock().unwrap();
        g.enabled = true;
        g.port = 45678;
        g.token = SecretString::from("secret-test-token-123");
    }
    let prefs = Mutex::new(crate::WorkspacePreference {
        workspace: Some(PathBuf::from("/tmp/df-test-ws")),
        recent_workspaces: vec![PathBuf::from("/tmp/df-test-ws")],
        ..crate::WorkspacePreference::default()
    });
    (live, prefs)
}

#[test]
fn dry_run_live_ops_and_batch_never_touch_workspace_or_publish_state() {
    let (live, prefs) = test_live_and_prefs();
    let handler =
        |_: &str, _: &Value| -> Result<Value, String> { panic!("dry run reached sidecar") };
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };
    let missing = std::env::temp_dir().join(format!("df-dry-run-{}", Uuid::new_v4()));
    let before = prefs.lock().unwrap().workspace.clone();
    let ops = vec![
        serde_json::json!({"op":"live.workspace.open", "payload":{"workspace":missing, "init":true, "dryRun":false}}),
        serde_json::json!({"op":"live.ui.navigate", "payload":{"route":"studio", "dry_run":false}}),
        serde_json::json!({"op":"live.ui.gpu", "payload":{"action":"on"}}),
        serde_json::json!({"op":"live.ui.follow", "payload":{"enabled":false}}),
        serde_json::json!({"op":"live.ui.toast", "payload":{"message":"preview"}}),
        serde_json::json!({"op":"live.notify", "payload":{"method":"job.submit"}}),
        serde_json::json!({"method":"workspace.init", "payload":{"workspace":missing}, "dryRun":false}),
        serde_json::json!({"op":"live.rpc", "payload":{"method":"secrets.set", "payload":{"slot":"hf_token", "value":"private-value"}, "dryRun":false}}),
    ];
    for step in &ops {
        let mut payload = step["payload"].clone();
        if let Some(method) = step.get("method") {
            payload = serde_json::json!({"method":method, "payload":payload});
        }
        payload["dryRun"] = Value::Bool(true);
        let reply = dispatch_live_op_inprocess(
            step["op"].as_str().unwrap_or("live.rpc"),
            &payload,
            &live,
            &target,
        );
        assert_eq!(reply["result"]["dryRun"], true, "{reply}");
    }
    for alias in ["dryRun", "dry_run"] {
        let mut batch = serde_json::json!({"ops":ops});
        batch[alias] = Value::Bool(true);
        let reply = handle_live_batch(Value::Null, &batch, &live, &target);
        assert_eq!(reply["result"]["allOk"], true, "{reply}");
        for result in reply["result"]["results"].as_array().unwrap() {
            assert_eq!(result["result"]["dryRun"], true, "{result}");
            assert!(!result.to_string().contains("private-value"));
        }
    }
    assert!(!missing.exists());
    assert_eq!(prefs.lock().unwrap().workspace, before);
    assert!(live.inner.lock().unwrap().recent_events.is_empty());
    assert_eq!(live.status_snapshot().active_route, "home");
    assert!(live.status_snapshot().auto_follow);
}

#[test]
fn step_dry_run_is_honored_when_batch_is_not_dry() {
    let (live, prefs) = test_live_and_prefs();
    let handler =
        |_: &str, _: &Value| -> Result<Value, String> { panic!("dry step reached sidecar") };
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };
    let reply = handle_live_batch(
        Value::Null,
        &serde_json::json!({
            "dryRun":false, "ops":[
                {"method":"workspace.init", "payload":{"workspace":"/not-created"}, "dry_run":true},
                {"op":"live.ui.follow", "dryRun":true, "payload":{"enabled":false}},
                {"op":"live.rpc", "payload":{"method":"workspace.init", "payload":{"workspace":"/not-created"}, "dryRun":true}}
            ]
        }),
        &live,
        &target,
    );
    assert_eq!(reply["result"]["allOk"], true, "{reply}");
    assert!(live.status_snapshot().auto_follow);
}

#[test]
fn malformed_batch_reference_preview_is_utf8_safe() {
    let input = format!("prefix $steps[{}", "界".repeat(40));
    let error = resolve_batch_refs(&Value::String(input), &[]).unwrap_err();
    assert_eq!(error.code, "DF_BATCH_REF");
    assert!(error.message.contains("malformed batch reference"));
}

#[test]
fn batch_expansion_shares_a_byte_budget_before_cloning_or_appending() {
    let prior = vec![serde_json::json!({"ok": true, "result": {"text": "a".repeat(512 * 1024)}})];
    assert!(resolve_batch_refs(&serde_json::json!("$steps[0].text"), &prior).is_ok());
    for template in [
        serde_json::json!("${steps[0].text}${steps[0].text}"),
        serde_json::json!(["$steps[0].text", "$steps[0].text"]),
        serde_json::json!({"a": "$steps[0].text", "b": "$steps[0].text"}),
    ] {
        let error = resolve_batch_refs(&template, &prior).unwrap_err();
        assert_eq!(error.code, "DF_BATCH_REF");
        assert!(error.message.contains("exceeds 1 MiB"));
    }
    let escaped = vec![serde_json::json!({"ok": true, "result": "\n".repeat(600_000)})];
    assert!(resolve_batch_refs(&serde_json::json!("$steps[0]"), &escaped).is_err());
}

#[test]
fn failed_batch_references_never_echo_credential_bearing_input() {
    let prior = vec![serde_json::json!({"ok": true, "result": {"items": []}})];
    for template in [
        "prefix $steps[SYNTHETIC_CREDENTIAL",
        "${steps[SYNTHETIC_CREDENTIAL]}",
        "${steps[0].SYNTHETIC_CREDENTIAL}",
        "${steps[0].items[SYNTHETIC_CREDENTIAL]}",
        "${steps[0].items[999].SYNTHETIC_CREDENTIAL}",
    ] {
        let error = resolve_batch_refs(&serde_json::json!(template), &prior).unwrap_err();
        assert_eq!(error.code, "DF_BATCH_REF");
        assert!(!serde_json::to_string(&error).unwrap().contains("SYNTHETIC_CREDENTIAL"));
    }
}

#[test]
fn broadcasts_share_bytes_and_keep_full_queues_and_history_bounded() {
    let live = LiveState::default();
    let first = live.subscribe();
    let second = live.subscribe();
    let event: AgentSyncEvent = serde_json::from_value(serde_json::json!({
        "opId": "test", "phase": "completed", "actor": "agent",
        "method": "live.ui.navigate", "summary": "Tiếng Việt", "timestamp": "now",
    })).unwrap();
    live.record_and_broadcast(None, event.clone());
    let first_bytes = first.try_recv().unwrap();
    let second_bytes = second.try_recv().unwrap();
    assert!(Arc::ptr_eq(&first_bytes, &second_bytes));
    assert_eq!(serde_json::from_str::<AgentSyncEvent>(&first_bytes).unwrap(), event);

    drop(second);
    for _ in 0..130 {
        live.record_and_broadcast(None, event.clone());
    }
    let inner = live.inner.lock().unwrap();
    assert_eq!(inner.subscribers.len(), 1);
    assert_eq!(inner.recent_events.len(), MAX_RECENT_EVENTS);
    assert_eq!(first.try_iter().count(), 128);
}

#[test]
fn normalization_preserves_input_and_structured_plugin_payloads() {
    let raw = serde_json::json!({
        "text": "unchanged", "flag": false, "number": 12, "nothing": null,
        "items": [{"name": "Tiếng Việt"}], "object": {"a": true},
    });
    let normalized = normalize_rpc_payload(find_method_spec("profile.list").unwrap(), &raw, None).unwrap();
    assert_eq!(normalized, serde_json::json!({
        "text": "unchanged", "flag": "false", "number": "12", "nothing": "",
        "items": "[{\"name\":\"Tiếng Việt\"}]", "object": "{\"a\":true}", "suffix": ".txt",
    }));
    assert_eq!(raw["flag"], false);
    assert!(raw["items"].is_array());
    let plugin = serde_json::json!({"plugin_id": "test", "payload": raw});
    let normalized = normalize_rpc_payload(find_method_spec("plugin.invoke").unwrap(), &plugin, Some(Path::new("/tmp/ws"))).unwrap();
    assert_eq!(normalized["payload"], plugin["payload"]);
    assert!(normalized.get("workspace").is_none());
}

#[test]
fn idle_disconnected_subscription_releases_client_capacity_without_events() {
    let live = LiveState::default();
    let guard = ClientGuard::acquire(&live.active_clients, MAX_LIVE_CLIENTS).unwrap();
    let (sender, receiver) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    thread::spawn(move || {
        let _guard = guard;
        forward_subscription_events(receiver, &mut Vec::new(), || true);
        drop(_guard);
        done.send(()).unwrap();
    });
    // Keep the broadcaster alive and silent, as in the leaking watcher case.
    finished.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(live.active_clients.load(Ordering::SeqCst), 0);
    assert!(sender.send(Arc::from("event")).is_err());
}

#[test]
fn destructive_rpc_and_batch_require_explicit_confirmation_regardless_of_enforcement_flags() {
    let (live, prefs) = test_live_and_prefs();
    let calls = AtomicUsize::new(0);
    let handler = |_: &str, _: &Value| {
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(serde_json::json!({}))
    };
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };
    for flags in [
        serde_json::json!({}),
        serde_json::json!({"enforceConfirm": false}),
        serde_json::json!({"enforce_confirm": false}),
        serde_json::json!({"confirm": false}),
        serde_json::json!({"confirm": "true"}),
        serde_json::json!({"confirm": null}),
    ] {
        let mut rpc =
            serde_json::json!({"method": "plugin.remove", "payload": {"plugin_id": "demo"}});
        rpc.as_object_mut()
            .unwrap()
            .extend(flags.as_object().unwrap().clone());
        let request = |op: &str, payload: Value| {
            serde_json::json!({
                "protocol": LIVE_PROTOCOL, "token": "secret-test-token-123", "op": op, "payload": payload
            })
        };
        let denied = handle_live_request(&request("live.rpc", rpc.clone()), &live, &target);
        assert_eq!(denied["errorDetail"]["code"], "DF_CONFIRM_REQUIRED");
        assert_eq!(denied["errorDetail"]["exitCode"], 10);
        for step in [
            rpc.clone(),
            serde_json::json!({"op": "live.rpc", "payload": rpc}),
        ] {
            let denied = handle_live_request(
                &request(
                    "live.batch",
                    serde_json::json!({
                        "ops": [step], "enforceConfirm": false
                    }),
                ),
                &live,
                &target,
            );
            assert_eq!(denied["result"]["allOk"], false);
            assert_eq!(
                denied["result"]["results"][0]["errorDetail"]["code"],
                "DF_CONFIRM_REQUIRED"
            );
        }
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let approved = handle_live_rpc(
        Value::Null,
        &serde_json::json!({
            "method": "plugin.remove", "payload": {"plugin_id": "demo"}, "confirm": true
        }),
        &live,
        &target,
    );
    assert_eq!(approved["ok"], true);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

fn test_socket_client(
    live: Arc<LiveState>,
    timeout: Duration,
) -> (TcpStream, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let (server, _) = listener.accept().unwrap();
    let pending = ClientGuard::acquire(&live.pending_clients, MAX_PENDING_CLIENTS).unwrap();
    let deadline = Instant::now() + timeout;
    let handle = thread::spawn(move || {
        let prefs = Mutex::new(crate::WorkspacePreference::default());
        let handler = |_: &str, _: &Value| Ok(serde_json::json!({}));
        let target = RpcTarget::Mock {
            preferences: &prefs,
            handler: &handler,
        };
        serve_client_stream(server, &live, &target, pending, deadline);
    });
    (client, handle)
}

#[test]
fn unauthenticated_idle_and_trickled_connections_expire() {
    for trickle in [false, true] {
        let live = Arc::new(test_live_and_prefs().0);
        let (mut client, server) =
            test_socket_client(Arc::clone(&live), Duration::from_millis(200));
        let start = Instant::now();
        let writer = if trickle {
            let mut socket = client.try_clone().unwrap();
            Some(thread::spawn(move || {
                for _ in 0..50 {
                    if socket.write_all(b" ").is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
            }))
        } else {
            None
        };
        let mut byte = [0];
        match client.read(&mut byte) {
            Ok(0) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted
                        | std::io::ErrorKind::BrokenPipe
                ) => {}
            result => panic!("expected closed unauthenticated socket, got {result:?}"),
        }
        assert!(start.elapsed() < Duration::from_millis(1500));
        server.join().unwrap();
        if let Some(writer) = writer {
            writer.join().unwrap();
        }
        assert_eq!(live.pending_clients.load(Ordering::SeqCst), 0);
        assert_eq!(live.active_clients.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn idle_tcp_subscriber_disconnect_releases_client_guard() {
    let live = Arc::new(test_live_and_prefs().0);
    let (mut client, server) = test_socket_client(Arc::clone(&live), Duration::from_secs(2));
    let mut reader = BufReader::new(client.try_clone().unwrap());
    write_json_line(
        &mut client,
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL, "token":"secret-test-token-123", "op":"live.subscribe"
        }),
    )
    .unwrap();
    let mut ack = String::new();
    reader.read_line(&mut ack).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&ack).unwrap()["type"],
        "subscribed"
    );
    assert_eq!(live.active_clients.load(Ordering::SeqCst), 1);
    client.shutdown(std::net::Shutdown::Both).unwrap();
    let (done, finished) = mpsc::channel();
    thread::spawn(move || {
        server.join().unwrap();
        done.send(()).unwrap();
    });
    finished.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(live.active_clients.load(Ordering::SeqCst), 0);
}

#[test]
fn authentication_promotes_capacity_and_clears_handshake_deadline() {
    let live = Arc::new(test_live_and_prefs().0);
    let (mut client, server) =
        test_socket_client(Arc::clone(&live), Duration::from_millis(200));
    let mut reader = BufReader::new(client.try_clone().unwrap());
    let ping = serde_json::json!({"protocol": LIVE_PROTOCOL, "token": "secret-test-token-123", "op": "live.ping"});
    for _ in 0..2 {
        write_json_line(&mut client, &ping).unwrap();
        let mut response = String::new();
        reader.read_line(&mut response).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&response).unwrap()["ok"],
            true
        );
        assert_eq!(live.pending_clients.load(Ordering::SeqCst), 0);
        assert_eq!(live.active_clients.load(Ordering::SeqCst), 1);
        thread::sleep(Duration::from_millis(250));
    }
    client.shutdown(std::net::Shutdown::Both).unwrap();
    server.join().unwrap();
    assert_eq!(live.active_clients.load(Ordering::SeqCst), 0);
}

#[test]
fn live_request_decoder_rejects_duplicate_keys_before_dry_run() {
    let raw = r#"{"id":"bad","protocol":"dataforge.live.v1","token":"secret-test-token-123","op":"live.rpc","payload":{"method":"studio.estimate_vram","dryRun":true,"payload":{"base_model":"model","pro_config":{"seed":1,"seed":2}}}}"#;
    let reply = decode_live_request(raw).unwrap_err();
    assert_eq!(reply["id"], "bad");
    assert_eq!(reply["errorDetail"]["code"], "DF618");
    assert!(decode_live_request(&raw.replace(r#""seed":1,"seed":2"#, r#""seed":2"#)).is_ok());
}

#[test]
fn authentication_deadline_does_not_slide_on_progress() {
    let start = Instant::now();
    let deadline = start + AUTH_HANDSHAKE_TIMEOUT;
    assert_eq!(
        remaining_auth_timeout(deadline, start).unwrap(),
        AUTH_HANDSHAKE_TIMEOUT
    );
    assert_eq!(
        remaining_auth_timeout(deadline, start + Duration::from_secs(2)).unwrap(),
        Duration::from_secs(1)
    );
    assert_eq!(
        remaining_auth_timeout(deadline, deadline)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::TimedOut
    );
    assert_eq!(
        remaining_auth_timeout(deadline, deadline + Duration::from_nanos(1))
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::TimedOut
    );
}

#[test]
fn pending_and_authenticated_capacity_are_independent_and_released() {
    let live = LiveState::default();
    let pending: Vec<_> = (0..MAX_PENDING_CLIENTS)
        .map(|_| ClientGuard::acquire(&live.pending_clients, MAX_PENDING_CLIENTS).unwrap())
        .collect();
    assert!(ClientGuard::acquire(&live.pending_clients, MAX_PENDING_CLIENTS).is_none());
    assert_eq!(live.active_clients.load(Ordering::SeqCst), 0);
    let active: Vec<_> = (0..MAX_LIVE_CLIENTS)
        .map(|_| ClientGuard::acquire(&live.active_clients, MAX_LIVE_CLIENTS).unwrap())
        .collect();
    assert!(ClientGuard::acquire(&live.active_clients, MAX_LIVE_CLIENTS).is_none());
    drop(pending);
    assert_eq!(live.pending_clients.load(Ordering::SeqCst), 0);
    assert_eq!(live.active_clients.load(Ordering::SeqCst), MAX_LIVE_CLIENTS);
    drop(active);
    assert_eq!(live.active_clients.load(Ordering::SeqCst), 0);
}

#[test]
fn cli_workspace_open_and_init_clear_dependent_selections_atomically() {
    let root = std::env::temp_dir().join(format!("df-live-selection-{}", Uuid::new_v4()));
    let a = root.join("a");
    let b = root.join("b");
    fs::create_dir_all(&a).unwrap();
    fs::create_dir_all(&b).unwrap();
    let file = root.join("source.txt");
    fs::write(&file, "source").unwrap();
    let (live, prefs) = test_live_and_prefs();
    let handler = |_: &str, _: &Value| Ok(serde_json::json!({"state": "valid"}));
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };
    for (op, payload) in [
        ("live.workspace.open", serde_json::json!({"workspace": b})),
        (
            "live.rpc",
            serde_json::json!({"method": "workspace.init", "payload": {"workspace": b}}),
        ),
    ] {
        {
            let mut pref = prefs.lock().unwrap();
            crate::record_recent_workspace(&mut pref, a.clone());
            let identity = crate::workspace_identity(&pref).unwrap();
            crate::select_source_for_workspace(
                &mut pref,
                &identity,
                crate::validate_source_selection(&file).unwrap(),
            )
            .unwrap();
            pref.selections.dropped_file = Some(file.clone());
            pref.selections.export_destination = Some(root.join("exports"));
        }
        let result = handle_live_request(
            &serde_json::json!({
                "protocol": LIVE_PROTOCOL, "token": "secret-test-token-123", "op": op, "payload": payload
            }),
            &live,
            &target,
        );
        assert_eq!(result["ok"], true);
        let pref = prefs.lock().unwrap();
        assert_eq!(pref.workspace.as_ref(), Some(&b));
        assert!(pref.selections.source.is_none());
        assert!(pref.selections.dropped_file.is_none());
        assert!(pref.selections.export_destination.is_none());
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn rejects_invalid_token_and_http_requests() {
    assert!(looks_like_http_request(b"GET / HTTP/1.1\r\n"));
    assert!(looks_like_http_request(b"POST /rpc HTTP/1.1\r\n"));
    assert!(!looks_like_http_request(b"{\"protocol\":\"dataforge.live.v1\"}"));

    let (live, prefs) = test_live_and_prefs();
    let handler = |_: &str, _: &Value| Ok(serde_json::json!({}));
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };
    let bad = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "1",
            "token": "wrong",
            "op": "live.ping"
        }),
        &live,
        &target,
    );
    assert_eq!(bad["ok"], false);
    assert!(bad["error"].as_str().unwrap().contains("unauthorized"));
}

#[test]
fn navigate_and_gpu_emit_sync_events_and_update_state() {
    let (live, prefs) = test_live_and_prefs();
    let handler = |_: &str, _: &Value| Ok(serde_json::json!({}));
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };

    let nav = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "n1",
            "token": "secret-test-token-123",
            "op": "live.ui.navigate",
            "payload": { "route": "review", "query": "item=rev-99", "split": "datasets", "actor": "codex" }
        }),
        &live,
        &target,
    );
    assert_eq!(nav["ok"], true);
    let snap = live.status_snapshot();
    assert_eq!(snap.active_route, "review");
    assert_eq!(snap.split_route.as_deref(), Some("datasets"));

    let gpu = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "g1",
            "token": "secret-test-token-123",
            "op": "live.ui.gpu",
            "payload": { "power": "off", "target": "local:mps" }
        }),
        &live,
        &target,
    );
    assert_eq!(gpu["ok"], true);
    let events = live.test_events.lock().unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].target_route.as_deref(), Some("review"));
    assert_eq!(events[0].target_query.as_deref(), Some("item=rev-99"));
    assert_eq!(events[1].gpu_action.as_ref().unwrap()["power"], "off");
    assert_eq!(events[1].target_route.as_deref(), Some("studio"));
}

#[test]
fn rpc_normalizes_non_workspace_and_coerces_scalars_and_batch_runs_sequentially() {
    let (live, prefs) = test_live_and_prefs();
    let rx = live.subscribe();
    let handler = |method: &str, payload: &Value| {
        if method == "profile.list" {
            assert!(payload.get("workspace").is_none(), "must NOT inject workspace into profile.list");
            assert_eq!(payload["suffix"], ".txt");
            return Ok(serde_json::json!({ "profiles": [] }));
        }
        if method == "review.accept" {
            assert_eq!(payload["workspace"], "/tmp/df-test-ws");
            assert_eq!(payload["expected_version"], "3");
            return Ok(serde_json::json!({ "state": "ACCEPTED" }));
        }
        Ok(serde_json::json!({ "echo": method }))
    };
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };

    let batch = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "b1",
            "token": "secret-test-token-123",
            "op": "live.batch",
            "payload": {
                "actor": "fairy-agent",
                "ops": [
                    { "op": "live.rpc", "method": "profile.list", "payload": {} },
                    { "op": "live.rpc", "method": "review.accept", "payload": { "review_id": "rev-7", "expected_version": 3 } },
                    { "op": "live.ui.follow", "payload": { "enabled": false } }
                ]
            }
        }),
        &live,
        &target,
    );
    assert_eq!(batch["ok"], true);
    assert_eq!(batch["result"]["allOk"], true);
    assert_eq!(batch["result"]["count"], 3);
    assert!(!live.status_snapshot().auto_follow);

    let mut streamed = Vec::new();
    while let Ok(line) = rx.try_recv() {
        streamed.push(line);
    }
    assert!(streamed.len() >= 4);
    assert!(streamed.iter().any(|l| l.contains("item=rev-7")));
}

#[test]
fn phase_one_rpc_normalizes_and_validates_studio_contracts() {
    let workspace = Some(Path::new("/tmp/ws"));
    let normalize = |method, payload: Value| {
        normalize_rpc_payload(find_method_spec(method).unwrap(), &payload, workspace)
    };
    let diff = "studio.eval.diff_runs";
    let rubric = "studio.eval.run_rubric";
    let results = "studio.eval.results.list";
    let configure = "studio.colab.configure";
    let launch = "studio.finetune.launch";

    let export = normalize("studio.pairs.export_preference", serde_json::json!({})).unwrap();
    assert_eq!(export["workspace"], "/tmp/ws");
    let ids = normalize(
        diff, serde_json::json!({"run_ids": ["base", "candidate"], "metrics": []}),
    ).unwrap();
    assert_eq!(ids["run_ids"], r#"["base","candidate"]"#);
    assert_eq!(ids["metrics"], "[]");
    let suite = normalize(rubric, serde_json::json!({
        "rubric": {"rubric_id": "basic"},
        "samples": [{"prompt": "Hi"}],
    })).unwrap();
    assert_eq!(suite["rubric"], r#"{"rubric_id":"basic"}"#);
    assert_eq!(suite["samples"], r#"[{"prompt":"Hi"}]"#);
    let rubric_spec = find_method_spec(rubric).unwrap();
    assert!(rubric_spec.mutates);
    for (size, allowed) in [(65_537, true), (524_288, true), (524_289, false)] {
        let output = "x".repeat(size - r#"[{"output":""}]"#.len());
        let suite = normalize(rubric, serde_json::json!({
            "rubric": {"rubric_id": "basic"},
            "samples": [{"output": output}],
        })).unwrap();
        assert_eq!(suite["samples"].as_str().unwrap().len(), size);
        assert_eq!(validate_required_params(rubric_spec, &suite).is_ok(), allowed);
    }
    assert_eq!(normalize(results, serde_json::json!({"limit": 200})).unwrap()["limit"], "200");

    let option = normalize(configure, serde_json::json!({"colab_gpu_fallback_order": ["g4", "T4"]})).unwrap();
    assert_eq!(option["colab_gpu_fallback_order"], r#"["g4","T4"]"#);
    for (method, payload) in [
        (diff, serde_json::json!({"run_ids": ["base"]})),
        (rubric, serde_json::json!({"rubric": {"rubric_id": "basic"}, "samples": [1]})),
        (rubric, serde_json::json!({"rubric": {"rubric_id": "basic"}, "adapter_path": "/tmp/../adapter"})),
        (results, serde_json::json!({"limit": 201})),
        (results, serde_json::json!({"limit": "٢٠"})),
        (configure, serde_json::json!({"colab_gpu_fallback_order": ["V100"]})),
        (launch, serde_json::json!({"base_model": "model", "manifest_artifact_id": "manifest", "beta": "NaN"})),
        ("studio.notebook.export", serde_json::json!({"base_model": "model", "resume_from_checkpoint": r"C:..\checkpoint"})),
    ] {
        let normalized = normalize(method, payload).unwrap();
        assert_eq!(
            validate_required_params(find_method_spec(method).unwrap(), &normalized).unwrap_err().code,
            "DF618",
        );
    }
    for (objective, source, allowed) in [
        ("sft", "", false), ("dpo", "", true), ("orpo", "pairs", true), ("dpo", "dataset", false),
    ] {
        let request = normalize(launch, serde_json::json!({
            "base_model": "model", "manifest_artifact_id": "",
            "training_objective": objective, "preference_source": source, "beta": 0.1,
        })).unwrap();
        let spec = find_method_spec(launch).unwrap();
        assert_eq!(validate_required_params(spec, &request).is_ok(), allowed);
        assert_eq!(request["beta"], "0.1");
    }
    let launch_spec = find_method_spec(launch).unwrap();
    for (payload, allowed) in [
        (serde_json::json!({"base_model": "model", "training_objective": "dpo"}), true),
        (serde_json::json!({
            "base_model": "model", "training_objective": "orpo",
            "preference_source": "pairs", "manifest_artifact_id": null,
        }), true),
        (serde_json::json!({
            "base_model": "model", "training_objective": "dpo", "preference_source": "",
        }), true),
        (serde_json::json!({
            "base_model": "model", "training_objective": "dpo", "preference_source": "dataset",
        }), false),
        (serde_json::json!({"base_model": "model", "training_objective": "sft"}), false),
    ] {
        let request = normalize(launch, payload).unwrap();
        assert_eq!(validate_required_params(launch_spec, &request).is_ok(), allowed);
        if allowed {
            assert_eq!(request["manifest_artifact_id"], "");
        }
    }
}

#[test]
fn schema_lists_all_routes_and_all_rpc_methods() {
    use sha2::{Digest, Sha256};

    let doc = schema_document();
    let methods = doc["methods"].as_array().unwrap();
    assert_eq!(methods.len(), RPC_METHODS.len());
    assert_eq!(methods.len(), 108);
    assert!(is_valid_route("local-ai"));
    assert!(doc["routes"].as_array().unwrap().iter().any(|route| route == "impact"));
    let bake = find_method_spec("studio.weights.stream_bake").unwrap();
    for (name, kind, default) in [
        ("preserve_norm", "boolean", Some("false")),
        ("head_surgery", "object", None),
        ("subspace_directions", "array", None),
    ] {
        let field = bake.params.iter().find(|p| p.name == name).unwrap();
        assert_eq!((field.param_type, field.required, field.default), (kind, false, default));
    }
    let added = [
        "studio.estimate_vram",
        "studio.export_training_preset",
        "studio.import_training_preset",
        "studio.whisper.finetune.launch",
        "studio.kaggle.configure",
        "studio.kaggle.probe",
        "studio.kaggle.poll_run",
        "studio.kaggle.reattach_run",
        "studio.colab.download_file",
    ];
    for method in added {
        let is_kaggle = method.starts_with("studio.kaggle.");
        let is_colab_dl = method == "studio.colab.download_file";
        let mutates = matches!(
            method,
            "studio.whisper.finetune.launch"
                | "studio.kaggle.configure"
                | "studio.kaggle.reattach_run"
                | "studio.colab.download_file"
        );
        let spec = find_method_spec(method).unwrap();
        let schema = schema_document_filtered(Some(method), true).unwrap();
        assert_eq!(spec.route, "studio");
        assert_eq!(
            spec.needs_workspace,
            is_kaggle || is_colab_dl || method == "studio.whisper.finetune.launch"
        );
        assert_eq!(schema["mutates"], mutates);
        if !is_kaggle && !is_colab_dl {
            assert_eq!(schema["readOnly"], !mutates);
        }
    }

    let full = schema_document_filtered(None, true).unwrap();
    let ft = find_method_spec("studio.finetune.launch").unwrap();
    let revision = ft.params.iter().find(|p| p.name == "model_revision").unwrap();
    assert_eq!((revision.param_type, revision.required, revision.default), ("string", false, None));
    let labs_and_pro = [
        "benchmark.lora_merge",
        "benchmark.mlx_eval",
        "benchmark.moe_cache_eval",
        "benchmark.pareto_eval",
        "benchmark.quant_plan",
        "benchmark.settings_finder",
        "labs.invoke",
        "labs.list",
        "pro.multiworker.status",
        "pro.sandbox.audit_list",
        "pro.sandbox.exec",
        "pro.sandbox.policy_get",
    ];
    for name in labs_and_pro {
        let spec = find_method_spec(name).unwrap();
        assert_eq!(spec.destructive, name == "pro.sandbox.exec");
    }
    let mut legacy = Vec::new();
    for method in full["methods"].as_array().unwrap() {
        let name = method["method"].as_str().unwrap();
        if added.contains(&name) || labs_and_pro.contains(&name) {
            continue;
        }
        assert!(method.get("readOnly").is_none());
        assert!(find_method_spec(name).is_some());
        let params: Vec<Value> = method["params"].as_array().unwrap().iter()
            .filter(|p| !(name == "studio.weights.stream_bake" && matches!(
                p["name"].as_str(), Some("preserve_norm" | "head_surgery" | "subspace_directions")
            )))
            .filter(|p| !(
                p["name"] == "pro_config" && matches!(
                    name, "studio.finetune.launch" | "studio.notebook.export" | "studio.vlm.finetune.launch",
                )
            ))
            .filter(|p| !(name == "studio.finetune.launch" && p["name"] == "model_revision"))
            .filter(|p| !(name == "studio.colab.exec_cell" && p["name"] == "allow_create"))
            .map(|p| serde_json::json!([p["name"], p["type"], p["required"], p["default"]]))
            .collect();
        legacy.push((name, serde_json::json!([
            name, method["needsWorkspace"], method["route"], method["refreshScopes"],
            method["longTimeout"], method["mutates"], method["destructive"], params,
        ])));
    }
    legacy.sort_unstable_by_key(|(name, _)| *name);
    assert_eq!(legacy.len(), 87);
    let schema: Vec<Value> = legacy.into_iter().map(|(_, schema)| schema).collect();
    // v0.5.0 (dba06a7): every legacy name, routing flag, and parameter name/type/requirement/default.
    assert_eq!(
        format!("{:x}", Sha256::digest(serde_json::to_vec(&schema).unwrap())),
        "962aaeb1cf39cb8763d0f574bfc852cb885ade71ea30cbaed39544b723a7ad17"
    );
}

#[test]
fn vram_objective_is_optional_and_checked_by_live_rpc() {
    let spec = find_method_spec("studio.estimate_vram").unwrap();
    let field = spec.params.iter().find(|p| p.name == "objective").unwrap();
    assert_eq!((field.param_type, field.required, field.default), ("string", false, Some("sft")));
    let legacy = serde_json::json!({"base_model": "model"});
    let baseline = normalize_rpc_payload(spec, &legacy, None).unwrap();
    assert!(baseline.get("objective").is_none());
    validate_required_params(spec, &baseline).unwrap();

    for objective in ["sft", "dpo", "orpo"] {
        let raw = serde_json::json!({"base_model": "model", "objective": objective});
        let normalized = normalize_rpc_payload(spec, &raw, None).unwrap();
        assert_eq!(normalized["objective"], objective);
        validate_required_params(spec, &normalized).unwrap();
    }
    for objective in [serde_json::json!(""), serde_json::json!("DPO"), Value::Null, Value::Bool(true)] {
        let raw = serde_json::json!({"base_model": "model", "objective": objective});
        let checked = normalize_rpc_payload(spec, &raw, None)
            .map_err(|err| classify_error(&err))
            .and_then(|payload| validate_required_params(spec, &payload));
        assert_eq!(checked.unwrap_err().code, "DF618");
    }
}

#[test]
fn pro_training_config_coerces_objects_and_preserves_omitted_legacy_parameters() {
    for (name, mut raw) in [
        ("studio.estimate_vram", serde_json::json!({"base_model": "openai/whisper-small"})),
        ("studio.export_training_preset", serde_json::json!({})),
        ("studio.finetune.launch", serde_json::json!({"base_model": "model", "manifest_artifact_id": "manifest-1"})),
        ("studio.notebook.export", serde_json::json!({"base_model": "model"})),
        ("studio.vlm.finetune.launch", serde_json::json!({"bundle_id": "bundle-1", "base_model": "model"})),
        ("studio.whisper.finetune.launch", serde_json::json!({"bundle_id": "audio-1", "base_model": "openai/whisper-small"})),
    ] {
        let spec = find_method_spec(name).unwrap();
        let pro = spec.params.iter().find(|p| p.name == "pro_config").unwrap();
        assert_eq!((pro.param_type, pro.required, pro.default), ("object", false, None));
        let ws = Some(Path::new("/tmp/ws"));
        let baseline = normalize_rpc_payload(spec, &raw, ws).unwrap();
        assert!(baseline.get("pro_config").is_none());
        raw["pro_config"] = Value::Null;
        assert_eq!(normalize_rpc_payload(spec, &raw, ws).unwrap(), baseline);

        for input in [serde_json::json!({"seed": 7}), serde_json::json!(r#"{"seed":7}"#)] {
            raw["pro_config"] = input;
            let normalized = normalize_rpc_payload(spec, &raw, ws).unwrap();
            assert_eq!(normalized["pro_config"], r#"{"seed":7}"#);
            validate_required_params(spec, &normalized).unwrap();
        }
        for input in ["[]", "{", "null", r#"{"seed":1,"seed":2}"#] {
            raw["pro_config"] = serde_json::json!(input);
            let normalized = normalize_rpc_payload(spec, &raw, ws).unwrap();
            assert_eq!(validate_required_params(spec, &normalized).unwrap_err().code, "DF618");
        }
    }
}

#[test]
fn training_rpc_validation_rejects_invalid_scalars_and_structures() {
    for (name, raw) in [
        ("studio.estimate_vram", serde_json::json!({"base_model": "model", "batch_size": true})),
        ("studio.estimate_vram", serde_json::json!({"base_model": "model", "available_vram_gb": "1e999"})),
        ("studio.export_training_preset", serde_json::json!({"hyperparameters": "[]"})),
        ("studio.import_training_preset", serde_json::json!({"preset_json": []})),
        ("studio.import_training_preset", serde_json::json!({"preset_json": "{"})),
        ("studio.whisper.finetune.launch", serde_json::json!({"bundle_id": "b", "base_model": "model", "max_duration_ms": 1.5})),
        ("studio.whisper.finetune.launch", serde_json::json!({"bundle_id": "b", "base_model": "model", "learning_rate": "nan"})),
        ("studio.whisper.finetune.launch", serde_json::json!({"bundle_id": "b", "base_model": "model", "async_mode": "yes"})),
    ] {
        let spec = find_method_spec(name).unwrap();
        let result = normalize_rpc_payload(spec, &raw, Some(Path::new("/tmp/ws")))
            .map_err(|err| classify_error(&err))
            .and_then(|payload| validate_required_params(spec, &payload));
        assert_eq!(result.unwrap_err().code, "DF618", "{name}: {raw}");
    }
}

#[test]
fn whisper_dry_run_rejects_explicit_empty_epochs_and_rank() {
    let (live, preferences) = test_live_and_prefs();
    let target = RpcTarget::Mock {
        preferences: &preferences,
        handler: &|_, _| panic!("dry-run reached the sidecar"),
    };
    for field in ["epochs", "lora_r"] {
        let reply = dispatch_live_op_inprocess("live.rpc", &serde_json::json!({
            "method": "studio.whisper.finetune.launch",
            "dryRun": true,
            "payload": {"workspace": "/tmp/ws", "bundle_id": "b", "base_model": "model", (field): ""}
        }), &live, &target);
        assert_eq!(reply["errorDetail"]["code"], "DF618", "{field}: {reply}");
    }
}

#[test]
fn schema_filtered_returns_single_method_namespace_and_error_on_unknown() {
    let index = schema_document();
    assert!(index["capabilities"].as_array().unwrap().iter().any(|c| c == "schema.v2"));
    assert!(index["methods"][0].get("params").is_none());

    let (live, prefs) = test_live_and_prefs();
    let handler = |_: &str, _: &Value| Ok(serde_json::json!({}));
    let target = RpcTarget::Mock { preferences: &prefs, handler: &handler };

    let single = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "s1",
            "token": "secret-test-token-123",
            "op": "live.schema",
            "payload": { "filter": "studio.finetune.launch" }
        }),
        &live,
        &target,
    );
    assert_eq!(single["ok"], true);
    assert_eq!(single["result"]["method"], "studio.finetune.launch");
    assert_eq!(single["result"]["mutates"], true);
    assert_eq!(single["result"]["destructive"], false);
    assert!(single["result"]["params"].as_array().unwrap().iter().any(|p| p["name"] == "base_model" && p["required"] == true));
    assert!(single["result"]["example"].as_str().unwrap().contains("dforge"));

    let ns = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "s2",
            "token": "secret-test-token-123",
            "op": "live.schema",
            "payload": { "filter": "review" }
        }),
        &live,
        &target,
    );
    assert_eq!(ns["ok"], true);
    assert_eq!(ns["result"]["count"], 5);
    assert!(ns["result"]["methods"][0].get("params").is_some());

    let missing = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "s3",
            "token": "secret-test-token-123",
            "op": "live.schema",
            "payload": { "filter": "does.not.exist" }
        }),
        &live,
        &target,
    );
    assert_eq!(missing["ok"], false);
    assert_eq!(missing["errorDetail"]["code"], "DF_SCHEMA_NOT_FOUND");
    assert_eq!(missing["errorDetail"]["exitCode"], 2);
}

#[test]
fn rpc_dry_run_validates_and_skips_sidecar_and_destructive_requires_confirm() {
    let (live, prefs) = test_live_and_prefs();
    let called = std::sync::atomic::AtomicUsize::new(0);
    let handler = |method: &str, _: &Value| {
        called.fetch_add(1, Ordering::SeqCst);
        Ok(serde_json::json!({ "ran": method }))
    };
    let target = RpcTarget::Mock { preferences: &prefs, handler: &handler };

    // Missing required param fails before sidecar
    let bad = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "r1",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": { "method": "dataset.rename", "payload": { "manifest_artifact_id": "ds-1" } }
        }),
        &live,
        &target,
    );
    assert_eq!(bad["ok"], false);
    assert_eq!(bad["errorDetail"]["code"], "DF_MISSING_PARAM");
    assert_eq!(bad["errorDetail"]["exitCode"], 2);
    assert_eq!(called.load(Ordering::SeqCst), 0);

    // dryRun validates and previews without invoking sidecar
    let dry = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "r2",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "plugin.remove",
                "payload": { "plugin_id": "demo" },
                "dryRun": true
            }
        }),
        &live,
        &target,
    );
    assert_eq!(dry["ok"], true);
    assert_eq!(dry["result"]["dryRun"], true);
    assert_eq!(dry["result"]["destructive"], true);
    assert_eq!(dry["result"]["normalizedPayload"]["plugin_id"], "demo");
    assert_eq!(called.load(Ordering::SeqCst), 0);

    // enforceConfirm blocks destructive op without confirm: true
    let blocked = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "r3",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "plugin.remove",
                "payload": { "plugin_id": "demo" },
                "enforceConfirm": true
            }
        }),
        &live,
        &target,
    );
    assert_eq!(blocked["ok"], false);
    assert_eq!(blocked["errorDetail"]["code"], "DF_CONFIRM_REQUIRED");
    assert_eq!(blocked["errorDetail"]["exitCode"], 10);
    assert_eq!(called.load(Ordering::SeqCst), 0);

    // confirm: true executes destructive op
    let ok = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "r4",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "plugin.remove",
                "payload": { "plugin_id": "demo" },
                "enforceConfirm": true,
                "confirm": true
            }
        }),
        &live,
        &target,
    );
    assert_eq!(ok["ok"], true);
    assert_eq!(ok["result"]["ran"], "plugin.remove");
    assert_eq!(called.load(Ordering::SeqCst), 1);
}

#[test]
fn batch_interpolates_step_refs_and_rejects_invalid_or_failed_refs() {
    let (live, prefs) = test_live_and_prefs();
    let handler = |method: &str, payload: &Value| match method {
        "job.submit" => Ok(serde_json::json!({
            "job_id": "job-42",
            "items": [{ "id": "item-a" }, { "id": "item-b" }]
        })),
        "job.status" => Ok(serde_json::json!({ "seen_job": payload["job_id"] })),
        "dataset.rename" => Ok(serde_json::json!({
            "id": payload["manifest_artifact_id"],
            "name": payload["display_name"]
        })),
        _ => Ok(serde_json::json!({})),
    };
    let target = RpcTarget::Mock { preferences: &prefs, handler: &handler };

    let ok_batch = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "br1",
            "token": "secret-test-token-123",
            "op": "live.batch",
            "payload": {
                "stopOnError": true,
                "ops": [
                    { "op": "live.rpc", "method": "job.submit", "payload": { "materialization_id": "m1", "profile": "plain_text" } },
                    { "op": "live.rpc", "method": "job.status", "payload": { "job_id": "$steps[0].result.job_id" } },
                    { "op": "live.rpc", "method": "dataset.rename", "payload": { "manifest_artifact_id": "$steps[0].items[1].id", "display_name": "run-${steps[0].job_id}" } }
                ]
            }
        }),
        &live,
        &target,
    );
    assert_eq!(ok_batch["ok"], true);
    assert_eq!(ok_batch["result"]["allOk"], true);
    assert_eq!(ok_batch["result"]["results"][1]["result"]["seen_job"], "job-42");
    assert_eq!(ok_batch["result"]["results"][2]["result"]["id"], "item-b");
    assert_eq!(ok_batch["result"]["results"][2]["result"]["name"], "run-job-42");

    // Invalid ref + stopOnError stops early with DF_BATCH_REF
    let bad_batch = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "br2",
            "token": "secret-test-token-123",
            "op": "live.batch",
            "payload": {
                "stopOnError": true,
                "ops": [
                    { "op": "live.rpc", "method": "job.status", "payload": {} },
                    { "op": "live.rpc", "method": "job.status", "payload": { "job_id": "$steps[0].job_id" } }
                ]
            }
        }),
        &live,
        &target,
    );
    assert_eq!(bad_batch["ok"], true);
    assert_eq!(bad_batch["result"]["allOk"], false);
    assert_eq!(bad_batch["result"]["count"], 1);
    assert_eq!(bad_batch["result"]["results"][0]["errorDetail"]["code"], "DF_MISSING_PARAM");

    // Continue on error: step 1 references failed step 0 -> DF_BATCH_REF
    let bad_ref = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "br3",
            "token": "secret-test-token-123",
            "op": "live.batch",
            "payload": {
                "stopOnError": false,
                "ops": [
                    { "op": "live.rpc", "method": "job.status", "payload": {} },
                    { "op": "live.rpc", "method": "job.status", "payload": { "job_id": "$steps[0].job_id" } }
                ]
            }
        }),
        &live,
        &target,
    );
    assert_eq!(bad_ref["result"]["allOk"], false);
    assert_eq!(bad_ref["result"]["results"][1]["errorDetail"]["code"], "DF_BATCH_REF");
    assert_eq!(bad_ref["result"]["results"][1]["errorDetail"]["exitCode"], 2);
}

#[test]
fn status_and_errors_expose_capabilities_and_structured_error_detail() {
    let (live, prefs) = test_live_and_prefs();
    let handler = |_: &str, _: &Value| Ok(serde_json::json!({}));
    let target = RpcTarget::Mock { preferences: &prefs, handler: &handler };

    let status = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "st1",
            "token": "secret-test-token-123",
            "op": "live.status"
        }),
        &live,
        &target,
    );
    assert_eq!(status["ok"], true);
    assert_eq!(status["result"]["protocol"], LIVE_PROTOCOL);
    let caps = status["result"]["capabilities"].as_array().unwrap();
    assert!(caps.iter().any(|c| c == "batch.refs.v2"));
    assert!(caps.iter().any(|c| c == "guardrails.v2"));

    let unauth = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "e1",
            "token": "wrong",
            "op": "live.ping"
        }),
        &live,
        &target,
    );
    assert_eq!(unauth["ok"], false);
    assert_eq!(unauth["errorDetail"]["category"], "auth");
    assert_eq!(unauth["errorDetail"]["exitCode"], 4);
    assert_eq!(unauth["errorDetail"]["retryable"], false);

    let empty_prefs = Mutex::new(crate::WorkspacePreference::default());
    let no_ws_target = RpcTarget::Mock { preferences: &empty_prefs, handler: &handler };
    let no_ws = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "e2",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": { "method": "job.list_recent", "payload": {} }
        }),
        &live,
        &no_ws_target,
    );
    assert_eq!(no_ws["ok"], false);
    assert_eq!(no_ws["errorDetail"]["category"], "workspace");
    assert_eq!(no_ws["errorDetail"]["exitCode"], 3);
    assert!(no_ws["error"]
        .as_str()
        .unwrap()
        .contains("dforge ws open"));
}

#[test]
fn plugin_confirmations_and_batch_workspace_override() {
    // 1. Plugin protocol confirmation phrases and defaults
    let dev_spec = find_method_spec("plugin.developer_mode.set").unwrap();
    let dev_norm = normalize_rpc_payload(dev_spec, &serde_json::json!({"enabled": true}), None).unwrap();
    assert_eq!(dev_norm["confirmation"], "OWNER_CONFIRMED_DEVELOPER_MODE");
    assert_eq!(dev_norm["enabled"], "true");

    let cap_spec = find_method_spec("plugin.capability.install").unwrap();
    let cap_norm = normalize_rpc_payload(cap_spec, &serde_json::json!({"capability": "documents"}), None).unwrap();
    assert_eq!(cap_norm["network_consent"], "false");
    assert_eq!(cap_norm["confirmation"], "INSTALL_FIRST_PARTY_CAPABILITY");

    // Explicit confirmation is preserved, not clobbered
    let explicit_norm = normalize_rpc_payload(
        cap_spec,
        &serde_json::json!({"capability": "asr", "network_consent": true, "confirmation": "CUSTOM"}),
        None,
    )
    .unwrap();
    assert_eq!(explicit_norm["network_consent"], "true");
    assert_eq!(explicit_norm["confirmation"], "CUSTOM");

    // 2. Destructive guardrail on plugin.remove + auto confirmation when confirmed
    let (live2, empty_prefs) = (
        test_live_and_prefs().0,
        Mutex::new(crate::WorkspacePreference::default()),
    );
    let seen = Mutex::new(Vec::<(String, Value)>::new());
    let handler = |method: &str, payload: &Value| {
        seen.lock().unwrap().push((method.to_owned(), payload.clone()));
        Ok(serde_json::json!({"method": method}))
    };
    let target = RpcTarget::Mock {
        preferences: &empty_prefs,
        handler: &handler,
    };
    let blocked2 = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "p2",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "plugin.remove",
                "payload": {"plugin_id": "demo-plugin"},
                "enforceConfirm": true
            }
        }),
        &live2,
        &target,
    );
    assert_eq!(blocked2["ok"], false);
    assert_eq!(blocked2["errorDetail"]["code"], "DF_CONFIRM_REQUIRED");
    assert_eq!(blocked2["errorDetail"]["exitCode"], 10);

    let allowed = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "p3",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "plugin.remove",
                "payload": {"plugin_id": "demo-plugin"},
                "confirm": true,
                "enforceConfirm": true
            }
        }),
        &live2,
        &target,
    );
    assert_eq!(allowed["ok"], true);

    // 3. Batch workspace override: applies to workspace RPCs, omitted from non-workspace RPCs
    let batch_ws = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "bw1",
            "token": "secret-test-token-123",
            "op": "live.batch",
            "payload": {
                "workspace": "/tmp/batch-ws-override",
                "ops": [
                    { "method": "health.ping", "payload": {} },
                    { "method": "diagnostics.status", "payload": {} }
                ]
            }
        }),
        &live2,
        &target,
    );
    assert_eq!(batch_ws["ok"], true);
    assert_eq!(batch_ws["result"]["allOk"], true);

    let calls = seen.lock().unwrap();
    assert_eq!(calls[0].0, "plugin.remove");
    assert_eq!(calls[0].1["confirmation"], "REMOVE_PLUGIN_RUNTIME_ONLY");
    assert_eq!(calls[1].0, "health.ping");
    assert!(calls[1].1.get("workspace").is_none());
    assert_eq!(calls[2].0, "diagnostics.status");
    assert_eq!(calls[2].1["workspace"], "/tmp/batch-ws-override");
    drop(calls);

    // 4. live.rpc top-level workspace fallback applies only to workspace RPCs
    let rpc_ds = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "tws1",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "dataset.list",
                "workspace": "/tmp/rpc-top-ws",
                "payload": {}
            }
        }),
        &live2,
        &target,
    );
    assert_eq!(rpc_ds["ok"], true);

    let rpc_pl = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "tws2",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "plugin.list",
                "workspace": "/tmp/rpc-top-ws",
                "payload": {}
            }
        }),
        &live2,
        &target,
    );
    assert_eq!(rpc_pl["ok"], true);
    let calls = seen.lock().unwrap();
    assert_eq!(calls[3].0, "dataset.list");
    assert_eq!(calls[3].1["workspace"], "/tmp/rpc-top-ws");
    assert_eq!(calls[4].0, "plugin.list");
    assert!(calls[4].1.get("workspace").is_none());
}

#[test]
fn hotfix_guardrails_partial_colab_config_and_schema_defaults() {
    // 1. All 4 owner-confirmed plugin RPCs require confirmation when enforceConfirm=true
    let (live, empty_prefs) = (
        test_live_and_prefs().0,
        Mutex::new(crate::WorkspacePreference {
            workspace: Some(PathBuf::from("/tmp/ws-hotfix")),
            recent_workspaces: Vec::new(),
            ..crate::WorkspacePreference::default()
        }),
    );
    let seen = Mutex::new(Vec::<(String, Value)>::new());
    let handler = |method: &str, payload: &Value| {
        seen.lock().unwrap().push((method.to_owned(), payload.clone()));
        Ok(serde_json::json!({ "ok": true }))
    };
    let target = RpcTarget::Mock {
        preferences: &empty_prefs,
        handler: &handler,
    };

    let guarded = [
        ("plugin.developer_mode.set", serde_json::json!({ "enabled": true })),
        (
            "plugin.repository.install",
            serde_json::json!({
                "repository_url": "https://example.com/p.git",
                "revision": "0123456789abcdef0123456789abcdef01234567",
                "manifest_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "tree_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            }),
        ),
        ("plugin.capability.install", serde_json::json!({ "capability": "documents", "network_consent": true })),
        (
            "plugin.trust_revision",
            serde_json::json!({
                "plugin_id": "demo-plugin",
                "repository_url": "https://example.com/p.git",
                "revision": "0123456789abcdef0123456789abcdef01234567"
            }),
        ),
    ];
    for (method, payload) in &guarded {
        assert!(find_method_spec(method).unwrap().destructive, "{method} must be destructive");
        let blocked = handle_live_request(
            &serde_json::json!({
                "protocol": LIVE_PROTOCOL,
                "id": format!("blk-{method}"),
                "token": "secret-test-token-123",
                "op": "live.rpc",
                "payload": { "method": method, "payload": payload, "enforceConfirm": true }
            }),
            &live,
            &target,
        );
        assert_eq!(blocked["ok"], false);
        assert_eq!(blocked["errorDetail"]["code"], "DF_CONFIRM_REQUIRED");
        assert_eq!(blocked["errorDetail"]["exitCode"], 10);
    }
    assert!(seen.lock().unwrap().is_empty());

    // 2. Partial studio.colab.configure does not inject client_id / execution_mode defaults
    let colab_spec = find_method_spec("studio.colab.configure").unwrap();
    let partial_cfg = normalize_rpc_payload(
        colab_spec,
        &serde_json::json!({ "default_spec": "gpu_l4" }),
        Some(Path::new("/tmp/ws-hotfix")),
    )
    .unwrap();
    assert_eq!(partial_cfg["default_spec"], "gpu_l4");
    assert!(partial_cfg.get("client_id").is_none());
    assert!(partial_cfg.get("execution_mode").is_none());

    // 3. dataset.search_names requires query; review.reject defaults reason_code to NOT_USABLE
    let ds_search_spec = find_method_spec("dataset.search_names").unwrap();
    let ds_norm = normalize_rpc_payload(ds_search_spec, &serde_json::json!({}), Some(Path::new("/tmp/ws-hotfix"))).unwrap();
    let err = validate_required_params(ds_search_spec, &ds_norm).unwrap_err();
    assert_eq!(err.code, "DF_MISSING_PARAM");

    let rej_spec = find_method_spec("review.reject").unwrap();
    let rej_norm = normalize_rpc_payload(
        rej_spec,
        &serde_json::json!({ "review_id": "rev-1", "expected_version": 1 }),
        Some(Path::new("/tmp/ws-hotfix")),
    )
    .unwrap();
    assert_eq!(rej_norm["reason_code"], "NOT_USABLE");
}

#[test]
fn previews_redact_nested_json_before_string_coercion() {
    let spec = find_method_spec("health.ping").unwrap();
    for extra in [
        serde_json::json!({"token": "NESTED_CREDENTIAL"}),
        serde_json::json!([{"nested": [{"password": "NESTED_CREDENTIAL"}]}]),
    ] {
        let raw = serde_json::json!({"extra": extra});
        let safe = redact_rpc_payload_for_preview(spec.canonical, &raw);
        let normalized = normalize_rpc_payload(spec, &safe, None).unwrap();
        assert!(!normalized.to_string().contains("NESTED_CREDENTIAL"));
        // Defense in depth for already normalized or caller-supplied JSON strings.
        let normalized_raw = normalize_rpc_payload(spec, &raw, None).unwrap();
        assert!(
            !redact_rpc_payload_for_preview(spec.canonical, &normalized_raw)
                .to_string()
                .contains("NESTED_CREDENTIAL")
        );
        let (live, prefs) = test_live_and_prefs();
        let handler = |_: &str, _: &Value| panic!("preview must not dispatch");
        let target = RpcTarget::Mock {
            preferences: &prefs,
            handler: &handler,
        };
        let reply = handle_live_rpc(
            Value::Null,
            &serde_json::json!({
                "method": spec.canonical, "payload": raw, "dryRun": true
            }),
            &live,
            &target,
        );
        assert_eq!(reply["ok"], true);
        assert!(!reply.to_string().contains("NESTED_CREDENTIAL"));
    }
    let spec = find_method_spec("secrets.set").unwrap();
    let error = normalize_rpc_payload(
        spec,
        &serde_json::json!({
            "slot": "hf", "value": "secret", "extra": {"token": "NESTED_CREDENTIAL"}
        }),
        None,
    )
    .unwrap_err();
    assert_eq!(error, "DF618: unsupported credential operation field");
}

#[test]
fn studio_dry_run_redacts_free_text() {
    let (live, prefs) = test_live_and_prefs();
    let handler = |_: &str, _: &Value| panic!("preview must not dispatch");
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };
    for (method, mut payload, fields) in [
        (
            "studio.eval.run_rubric",
            serde_json::json!({
                "rubric": {"rules": [{"target": "access_token=preview-fixture"}]},
                "samples": [{"prompt": "Authorization: Basic preview-fixture", "output": "hf_preview-fixture"}],
                "run_id": "run-1",
            }),
            &["rubric", "samples"][..],
        ),
        (
            "studio.colab.exec_cell",
            serde_json::json!({"code": "password = 'preview-fixture'"}),
            &["code"][..],
        ),
    ] {
        payload["workspace"] = serde_json::json!("/tmp/ws");
        let reply = handle_live_rpc(
            Value::Null,
            &serde_json::json!({
                "method": method,
                "payload": payload,
                "dryRun": true,
            }),
            &live,
            &target,
        );
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["result"]["mutates"], true);
        for field in fields {
            assert_eq!(reply["result"]["normalizedPayload"][*field], "[REDACTED]");
        }
        assert!(!reply.to_string().contains("preview-fixture"));
    }
}

#[test]
fn secrets_set_dry_run_redacts_secret_value() {
    let (live, prefs) = test_live_and_prefs();
    let seen = std::sync::Mutex::new(Vec::<String>::new());
    let handler = |method: &str, _payload: &Value| {
        seen.lock().unwrap().push(method.to_owned());
        Ok(serde_json::json!({ "ok": true }))
    };
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };
    let dry = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "sec-dry-1",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "secrets.set",
                "payload": {
                    "slot": "ssh_key:default",
                    "value": "-----BEGIN OPENSSH PRIVATE KEY-----\nsuper-secret-key\n-----END OPENSSH PRIVATE KEY-----"
                },
                "dryRun": true
            }
        }),
        &live,
        &target,
    );
    assert_eq!(dry["ok"], true);
    assert_eq!(dry["result"]["dryRun"], true);
    assert_eq!(dry["result"]["normalizedPayload"]["slot"], "ssh_key:default");
    assert_eq!(dry["result"]["normalizedPayload"]["value"], "[REDACTED]");
    assert!(!dry.to_string().contains("super-secret-key"));
    assert!(seen.lock().unwrap().is_empty());

    let hf_dry = handle_live_request(
        &serde_json::json!({
            "protocol": LIVE_PROTOCOL,
            "id": "sec-dry-2",
            "token": "secret-test-token-123",
            "op": "live.rpc",
            "payload": {
                "method": "studio.hf.auth",
                "payload": {
                    "workspace": "/tmp/ws",
                    "action": "set",
                    "token": "hf_super_secret_token_123"
                },
                "dryRun": true
            }
        }),
        &live,
        &target,
    );
    assert_eq!(hf_dry["ok"], true);
    assert_eq!(hf_dry["result"]["dryRun"], true);
    assert_eq!(hf_dry["result"]["normalizedPayload"]["action"], "set");
    assert_eq!(hf_dry["result"]["normalizedPayload"]["token"], "[REDACTED]");
    assert!(!hf_dry.to_string().contains("hf_super_secret_token_123"));
    assert!(seen.lock().unwrap().is_empty());
}

#[test]
fn df123_live_rpc_enforces_project_target_and_stale_session() {
    let base = std::env::temp_dir().join(format!("df123-live-rpc-{}", Uuid::new_v4()));
    let make_ws = |name: &str, pid: &str| {
        let dir = base.join(name);
        std::fs::create_dir_all(dir.join("state")).unwrap();
        std::fs::create_dir_all(dir.join("artifacts")).unwrap();
        std::fs::create_dir_all(dir.join(".dataforge")).unwrap();
        std::fs::write(dir.join("state").join("dataforge.sqlite"), b"sqlite").unwrap();
        std::fs::write(
            dir.join(".dataforge").join("project.json"),
            serde_json::json!({
                "schema_version": 1,
                "project_id": pid,
                "display_name": name,
                "origin": "created"
            })
            .to_string(),
        )
        .unwrap();
        dir
    };
    let dir_a = make_ws("alpha", "proj-alpha-11111111");
    let dir_b = make_ws("beta", "proj-beta-22222222");

    let live = LiveState::default();
    {
        let mut g = live.inner.lock().unwrap();
        g.enabled = true;
        g.port = 45679;
        g.token = SecretString::from("secret-test-token-123");
    }
    let prefs = Mutex::new(crate::WorkspacePreference {
        workspace: Some(dir_a.clone()),
        recent_workspaces: vec![dir_a.clone(), dir_b.clone()],
        ..crate::WorkspacePreference::default()
    });
    let calls = Mutex::new(Vec::<String>::new());
    let handler = |method: &str, _: &Value| -> Result<Value, String> {
        calls.lock().unwrap().push(method.to_owned());
        Ok(serde_json::json!({ "ok": true }))
    };
    let target = RpcTarget::Mock {
        preferences: &prefs,
        handler: &handler,
    };

    // 1. Mismatched project_id (authorized A, target B) -> fails closed with project_mismatch!
    let mismatch = handle_live_rpc_with_ws(
        Value::String("m1".to_owned()),
        &serde_json::json!({
            "method": "review.accept",
            "expected_project_id": "proj-alpha-11111111",
            "workspace": dir_b,
            "payload": { "review_id": "rev-1", "expected_version": 1 }
        }),
        &live,
        &target,
        None,
    );
    assert_eq!(mismatch["ok"], false);
    assert_eq!(mismatch["errorDetail"]["code"], "project_mismatch");
    assert!(calls.lock().unwrap().is_empty());

    // 2. Empty expected_project_id -> fails closed with project_required!
    let empty_id = handle_live_rpc_with_ws(
        Value::String("m2".to_owned()),
        &serde_json::json!({
            "method": "review.accept",
            "expected_project_id": "   ",
            "workspace": dir_a,
            "payload": { "review_id": "rev-1", "expected_version": 1 }
        }),
        &live,
        &target,
        None,
    );
    assert_eq!(empty_id["ok"], false);
    assert_eq!(empty_id["errorDetail"]["code"], "project_required");
    assert!(calls.lock().unwrap().is_empty());

    // 3. Stale session generation -> fails closed with stale_session!
    let stale = handle_live_rpc_with_ws(
        Value::String("m3".to_owned()),
        &serde_json::json!({
            "method": "review.accept",
            "expected_project_id": "proj-alpha-11111111",
            "expected_generation": 999,
            "workspace": dir_a,
            "payload": { "review_id": "rev-1", "expected_version": 1 }
        }),
        &live,
        &target,
        None,
    );
    assert_eq!(stale["ok"], false);
    assert_eq!(stale["errorDetail"]["code"], "stale_session");
    assert!(calls.lock().unwrap().is_empty());

    // 4. Matching project_id and generation succeeds!
    let active_gen = crate::workspace_prefs::current_workspace_generation(&prefs.lock().unwrap());
    let ok = handle_live_rpc_with_ws(
        Value::String("m4".to_owned()),
        &serde_json::json!({
            "method": "review.accept",
            "expected_project_id": "proj-alpha-11111111",
            "expected_generation": active_gen,
            "workspace": dir_a,
            "payload": { "review_id": "rev-1", "expected_version": 1 }
        }),
        &live,
        &target,
        None,
    );
    assert_eq!(ok["ok"], true, "{ok}");
    assert_eq!(*calls.lock().unwrap(), vec!["review.accept".to_owned()]);

    let _ = std::fs::remove_dir_all(&base);
}
