use super::sidecar_protocol::{diagnostic_code, encode_frame, parse_plugin_invocation_details, read_frame};
use super::*;
use std::fs;
use std::io::Cursor;
use std::process::Command as TestCommand;

struct TestPeer {
    directory: PathBuf,
    executable: PathBuf,
}

#[test]
fn studio_pro_config_omits_unset_and_requires_an_object() {
    let mut payload = Map::new();
    insert_pro_training_config(&mut payload, None).unwrap();
    assert!(!payload.contains_key("pro_config"));

    let config = serde_json::json!({ "seed": 0, "packing": false });
    insert_pro_training_config(&mut payload, Some(config.clone())).unwrap();
    assert_eq!(payload.get("pro_config"), Some(&config));

    let error = insert_pro_training_config(&mut payload, Some(serde_json::json!([]))).unwrap_err();
    assert_eq!(error.code, "DF618");
    assert_eq!(payload.get("pro_config"), Some(&config));
}

#[test]
fn status_returns_immediately_while_bridge_is_busy() {
    let bridge = Mutex::new(Bridge::default());
    let mut rpc = bridge.lock().unwrap();
    rpc.status.state = "connected".to_owned();
    let start = Instant::now();
    assert_eq!(backend_status_snapshot(&bridge).unwrap().state, "connected");
    assert!(start.elapsed() < Duration::from_millis(100));
    drop(rpc);
    assert_eq!(backend_status_snapshot(&bridge).unwrap().state, "connected");
}

#[test]
fn secret_backend_selection_normalizes_like_python_and_is_forwarded() {
    assert!(sidecar_forwarded_env_keys().contains(&"DATAFORGE_SECRET_BACKEND"));
    for backend in ["file", "file_fallback", " FILE ", " File_Fallback\n"] {
        assert!(!native_keychain_for_backend(backend));
    }
    for backend in ["", "auto", "os_keyring", "macos_keychain"] {
        assert!(native_keychain_for_backend(backend));
    }
}

#[test]
fn export_destination_serializes_the_selected_path_and_clears_on_cancel() {
    let selected = ExportDestinationResult {
        selected: true,
        display_name: Some("Exports".to_owned()),
        display_path: Some("/Users/example/Documents/Exports".to_owned()),
    };
    let selected_json = serde_json::to_value(selected).unwrap();
    assert_eq!(selected_json["selected"], true);
    assert_eq!(selected_json["displayName"], "Exports");
    assert_eq!(
        selected_json["displayPath"],
        "/Users/example/Documents/Exports"
    );

    let cancelled = ExportDestinationResult {
        selected: false,
        display_name: None,
        display_path: None,
    };
    let cancelled_json = serde_json::to_value(cancelled).unwrap();
    assert_eq!(cancelled_json["selected"], false);
    assert!(cancelled_json["displayName"].is_null());
    assert!(cancelled_json["displayPath"].is_null());
}

impl Drop for TestPeer {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

fn compile_peer(mode: &str) -> TestPeer {
    let directory = std::env::temp_dir().join(format!("dataforge-d2-peer-{}", Uuid::new_v4()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("peer.rs");
    let executable = directory.join(if cfg!(windows) { "fixed-peer.exe" } else { "fixed-peer" });
    fs::write(
        &source,
        include_str!("../tests/fixtures/sidecar_peer.rs.in").replace("__MODE__", mode),
    )
    .unwrap();
    let result = TestCommand::new("rustc")
        .arg("--edition=2021")
        .arg(&source)
        .arg("-o")
        .arg(&executable)
        .output()
        .expect("Rust integration tests require the configured Rust compiler");
    assert!(
        result.status.success(),
        "test peer compilation failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    TestPeer {
        directory,
        executable,
    }
}

#[test]
fn frame_round_trip_and_limits() {
    let frame = encode_frame(b"hello").unwrap();
    assert_eq!(
        read_frame(&mut Cursor::new(frame)).unwrap(),
        Some(b"hello".to_vec())
    );
    assert_eq!(encode_frame(b"").unwrap_err(), "DF615");
    assert_eq!(
        encode_frame(&vec![b'x'; MAX_FRAME + 1]).unwrap_err(),
        "DF616"
    );
}

#[test]
fn utf8_frames_distinguish_clean_eof_from_every_partial_second_frame() {
    // Mirror tests/desktop/test_protocol.py: the length counts bytes, not characters.
    let payload = r#"{"text":"Việt🙂"}"#.as_bytes();
    let frame = encode_json_frame(&serde_json::json!({"text": "Việt🙂"})).unwrap();
    assert_eq!(&frame[..4], &[0, 0, 0, 21]);
    assert_eq!(&frame[4..], payload);

    let pair = [frame.as_slice(), frame.as_slice()].concat();
    for cut in 0..=frame.len() {
        let mut reader = Cursor::new(&pair[..frame.len() + cut]);
        assert_eq!(read_frame(&mut reader).unwrap().as_deref(), Some(payload));
        let second = read_frame(&mut reader);
        if cut == 0 {
            assert_eq!(second.unwrap(), None);
        } else if cut == frame.len() {
            assert_eq!(second.unwrap().as_deref(), Some(payload));
            assert_eq!(read_frame(&mut reader).unwrap(), None);
        } else {
            assert_eq!(second.unwrap_err(), "DF615", "second frame cut at {cut}");
        }
    }
}

#[test]
fn json_frames_preserve_borrowed_requests_and_exact_size_limits() {
    let payload = serde_json::json!({"text": "Tiếng Việt\n\"", "items": [null, true, 12]});
    let request = SidecarRequest {
        protocol: PROTOCOL,
        message_type: "request",
        id: "id-1",
        method: "plugin.invoke",
        payload: &payload,
    };
    let frame = encode_json_frame(&request).unwrap();
    let expected = serde_json::json!({
        "protocol": PROTOCOL, "type": "request", "id": "id-1",
        "method": "plugin.invoke", "payload": payload,
    });
    assert_eq!(frame, encode_frame(&serde_json::to_vec(&expected).unwrap()).unwrap());
    let body = read_frame(&mut Cursor::new(frame)).unwrap().unwrap();
    assert_eq!(parse_strict_json(&body).unwrap(), expected);

    let at_limit = "x".repeat(MAX_FRAME - 2);
    assert_eq!(encode_json_frame(&at_limit).unwrap().len(), MAX_FRAME + 4);
    assert_eq!(encode_json_frame(&(at_limit + "x")).unwrap_err().0, "DF616");

    struct Invalid;
    impl Serialize for Invalid {
        fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("cannot serialize"))
        }
    }
    assert_eq!(encode_json_frame(&Invalid).unwrap_err().0, "DF629");
}

#[test]
fn rejects_partial_zero_and_oversized_frames() {
    assert_eq!(read_frame(&mut Cursor::new([0, 0])).unwrap_err(), "DF615");
    assert_eq!(
        read_frame(&mut Cursor::new([0, 0, 0, 0])).unwrap_err(),
        "DF615"
    );
    assert_eq!(
        read_frame(&mut Cursor::new(((MAX_FRAME + 1) as u32).to_be_bytes())).unwrap_err(),
        "DF616"
    );
}

#[test]
fn strict_json_rejects_duplicate_keys_and_trailing_data() {
    assert_eq!(
        parse_strict_json(br#"{"a":1,"a":2}"#).unwrap_err().0,
        "DF627"
    );
    assert_eq!(parse_strict_json(b"{}{} ").unwrap_err().0, "DF627");
    for invalid in [
        r#"{"nested":[{"x":1,"\u0078":2}]}"#,
        r#"[{"a":{"b":null,"b":false}}]"#,
        "[1e999]",
    ] {
        assert_eq!(parse_strict_json(invalid.as_bytes()).unwrap_err().0, "DF627");
    }
    let mixed = r#"{"a":[null,true,false,-3,18446744073709551615,1.25,"Tiếng Việt",{"x":[]}],"b":{"x":2}}"#;
    assert_eq!(parse_strict_json(mixed.as_bytes()).unwrap(), serde_json::from_str::<Value>(mixed).unwrap());
}

#[test]
fn shared_protocol_fixture_matches_rust_codec_contract() {
    let fixture = parse_strict_json(include_bytes!("../../protocol/dataforge.desktop.v1.json"))
        .expect("shared protocol fixture must be valid strict JSON");
    assert_eq!(fixture["protocol"], PROTOCOL);
    assert_eq!(fixture["hello"]["protocol"], PROTOCOL);
    assert_eq!(fixture["ready"]["type"], "ready");
    assert_eq!(
        fixture["request"]["id"], fixture["response"]["id"],
        "request and response fixture must share a correlation ID"
    );

    let ready = serde_json::to_vec(&fixture["ready"]).unwrap();
    assert!(validate_ready(&ready).is_ok());
    let response = serde_json::to_vec(&fixture["response"]).unwrap();
    let request_id = fixture["request"]["id"].as_str().unwrap();
    assert!(matches!(
        parse_response(&response, request_id),
        Ok(SidecarResponse::Success(_))
    ));
}

#[test]
fn dataset_review_responses_are_typed_and_preserve_opaque_policy_keys() {
    let dataset: DatasetDetail = serde_json::from_value(serde_json::json!({
        "manifest_artifact_id": "manifest-1",
        "manifest_content_hash": "sha256:manifest",
        "dataset_id": "dataset-1",
        "manifest_schema": "dataforge.dataset-manifest.json",
        "published_at": "2026-10-05T00:00:00Z",
        "verification_state": "VALID",
        "diagnostic_code": null,
        "counts": {"accepted": 1},
        "split_counts": {"train": 1, "validation": 0, "test": 0},
        "profile_id": "source_only",
        "quality_ceiling": "SILVER",
        "policies": {"custom_policy_id": "policy-1"},
        "split": {"seed_value": "seed"},
        "provenance": [{"role": "inputs.source", "artifact_id": "source-1", "content_hash": "sha256:source"}],
        "exports": {},
    }))
    .unwrap();
    let value = serde_json::to_value(dataset).unwrap();
    assert_eq!(value["manifestArtifactId"], "manifest-1");
    assert_eq!(value["policies"]["custom_policy_id"], "policy-1");
    assert_eq!(value["split"]["seed_value"], "seed");
    assert_eq!(value["provenance"][0]["artifactId"], "source-1");
    for code in [
        "DF436", "DF477", "DF809", "DF810", "DF812", "DF900", "DF901", "DF902", "DF903",
        "DF904", "DF905", "DF906", "DF907", "DF908", "DF909", "DF910", "DF911",
    ] {
        assert_eq!(diagnostic_code(code), Some(code));
        assert_eq!(
            diagnostic_summary(code),
            match code {
                "DF436" => "REVIEW_VERSION_CONFLICT",
                "DF477" => "DATASET_MANIFEST_HASH_MISMATCH",
                "DF809" => "CLEANUP_FILTER_FAILED",
                "DF810" => "CLEANUP_DEDUP_INCONSISTENT",
                "DF812" => "INSTRUCTION_TARGET_MISSING",
                "DF900" => "PLUGIN_MANIFEST_INVALID",
                "DF901" => "PLUGIN_API_INCOMPATIBLE",
                "DF902" => "PLUGIN_PERMISSION_DENIED",
                "DF903" => "PLUGIN_UNAVAILABLE",
                "DF904" => "PLUGIN_HEALTH_FAILED",
                "DF905" => "PLUGIN_PROCESS_START_FAILED",
                "DF906" => "PLUGIN_PROCESS_CRASHED",
                "DF907" => "PLUGIN_PROTOCOL_INVALID",
                "DF908" => "PLUGIN_OPERATION_TIMEOUT",
                "DF909" => "PLUGIN_OPERATION_CANCELLED",
                "DF910" => "PLUGIN_OPERATION_FAILED",
                "DF911" => "PLUGIN_URL_UNSUPPORTED",
                _ => unreachable!(),
            }
        );
    }
}

#[test]
fn url_inspection_response_uses_typed_camel_case_fields() {
    let result: UrlInspectionResult = serde_json::from_value(serde_json::json!({
        "canonical_url": "https://example.org/file.txt",
        "final_url": "https://example.org/file.txt",
        "url_class": "DIRECT_FILE",
        "plugin_id": "dataforge-plugin-direct-url",
        "plugin_version": "1.0.0",
        "permissions": ["network", "plugin_storage"],
        "logical_suffix": ".txt",
        "content_type": "text/plain",
        "content_length": 42,
    }))
    .unwrap();
    let value = serde_json::to_value(result).unwrap();
    assert_eq!(value["canonicalUrl"], "https://example.org/file.txt");
    assert_eq!(value["pluginId"], "dataforge-plugin-direct-url");
    assert_eq!(value["contentLength"], 42);
}

#[test]
fn ready_requires_exact_versioned_handshake() {
    assert!(validate_ready(
        br#"{"protocol":"dataforge.desktop.v1","type":"ready","dataforge_version":"0.1.0"}"#
    )
    .is_ok());
    assert_eq!(
        validate_ready(br#"{"protocol":"wrong","type":"ready","dataforge_version":"0.1"}"#)
            .unwrap_err()
            .0,
        "DF622"
    );
}

#[test]
fn sidecar_snake_case_results_serialize_as_frontend_camel_case() {
    let imported: SourceIngestResult = serde_json::from_value(serde_json::json!({
        "source_asset_id": "source-1",
        "materialization_id": "materialization-1",
        "artifact_id": "artifact-1",
        "content_hash": "sha256:abc",
        "logical_suffix": ".txt",
        "reused": false,
    }))
    .unwrap();
    let imported_json = serde_json::to_value(imported).unwrap();
    assert_eq!(imported_json["sourceAssetId"], "source-1");
    assert_eq!(imported_json["materializationId"], "materialization-1");
    assert_eq!(imported_json["artifactId"], "artifact-1");
    assert!(imported_json.get("source_asset_id").is_none());

    let jobs: JobListResult = serde_json::from_value(serde_json::json!({
        "jobs": [{
            "job_id": "job-1",
            "state": "QUEUED",
            "state_version": 1,
            "expected_task_count": 1,
            "expected_task_set_hash": "sha256:def",
            "retry_policy_id": "local-v1",
            "counts": {"QUEUED": 1},
            "metrics": {},
            "tasks_truncated": false,
            "tasks": [{
                "task_id": "task-1",
                "task_kind": "SOURCE_PROFILE",
                "state": "QUEUED",
                "state_version": 1,
                "attempt_count": 0,
                "attempt_outcomes": {},
                "run_id": null,
                "diagnostic_code": null,
            }],
            "created_at": null,
            "updated_at": null,
            "can_cancel": true,
            "can_resume": false,
            "can_retry": false,
        }]
    }))
    .unwrap();
    let jobs_json = serde_json::to_value(jobs).unwrap();
    assert_eq!(jobs_json["jobs"][0]["jobId"], "job-1");
    assert_eq!(jobs_json["jobs"][0]["expectedTaskCount"], 1);
    assert_eq!(jobs_json["jobs"][0]["tasks"][0]["taskId"], "task-1");
    assert!(jobs_json["jobs"][0].get("job_id").is_none());
}

#[test]
fn response_id_must_correlate_and_errors_are_allowlisted() {
    let good = br#"{"protocol":"dataforge.desktop.v1","type":"response","id":"id-1","ok":true,"result":{"state":"healthy","dataforge_version":"0.1.0"},"diagnostics":[]}"#;
    assert!(matches!(
        parse_response(good, "id-1"),
        Ok(SidecarResponse::Success(_))
    ));
    assert_eq!(parse_response(good, "id-2").unwrap_err().0, "DF627");
    let unsafe_error = br#"{"protocol":"dataforge.desktop.v1","type":"response","id":"id-1","ok":false,"result":null,"diagnostics":[{"code":"DF617","severity":"ERROR","summary":"secret text"}]}"#;
    assert_eq!(parse_response(unsafe_error, "id-1").unwrap_err().0, "DF627");
    let valid_source_error = br#"{"protocol":"dataforge.desktop.v1","type":"response","id":"id-1","ok":false,"result":null,"diagnostics":[{"code":"DF103","severity":"ERROR","summary":"LOCAL_SOURCE_UNSUPPORTED"}]}"#;
    assert!(matches!(
        parse_response(valid_source_error, "id-1"),
        Ok(SidecarResponse::Diagnostic(BridgeFault("DF103"), None))
    ));
    let destination_conflict = br#"{"protocol":"dataforge.desktop.v1","type":"response","id":"id-1","ok":false,"result":null,"diagnostics":[{"code":"DF612","severity":"ERROR","summary":"EXPORT_DESTINATION_CONFLICT"}]}"#;
    assert!(matches!(
        parse_response(destination_conflict, "id-1"),
        Ok(SidecarResponse::Diagnostic(BridgeFault("DF612"), None))
    ));
    let unregistered_error = br#"{"protocol":"dataforge.desktop.v1","type":"response","id":"id-1","ok":false,"result":null,"diagnostics":[{"code":"DF999","severity":"ERROR","summary":"UNKNOWN"}]}"#;
    assert_eq!(
        parse_response(unregistered_error, "id-1").unwrap_err().0,
        "DF627"
    );

    let plugin_failure = br#"{"protocol":"dataforge.desktop.v1","type":"response","id":"id-1","ok":false,"result":null,"diagnostics":[{"code":"DF910","severity":"ERROR","summary":"PLUGIN_OPERATION_FAILED","details":{"response_received":true,"response_valid":true,"operation_completed":false,"operation_phase":"REAP","protocol_stage":"OPERATION_RESPONSE_VALIDATE","child_spawn_attempted":true,"child_exit_code":0,"teardown_class":"CLEAN_EXIT"}}]}"#;
    match parse_response(plugin_failure, "id-1").unwrap() {
        SidecarResponse::Diagnostic(BridgeFault("DF910"), Some(details)) => {
            assert!(details.response_received);
            assert!(details.response_valid);
            assert!(!details.operation_completed);
            assert_eq!(details.operation_phase.as_deref(), Some("REAP"));
            assert_eq!(details.child_exit_code, Some(0));
        }
        other => panic!("unexpected parsed response: {other:?}"),
    }
    let unsafe_plugin_failure = br#"{"protocol":"dataforge.desktop.v1","type":"response","id":"id-1","ok":false,"result":null,"diagnostics":[{"code":"DF910","severity":"ERROR","summary":"PLUGIN_OPERATION_FAILED","details":{"response_received":true,"response_valid":true,"operation_completed":false,"operation_phase":"REAP","protocol_stage":"OPERATION_RESPONSE_VALIDATE","child_spawn_attempted":true,"child_exit_code":0,"teardown_class":"CLEAN_EXIT","path":"/private/user"}}]}"#;
    assert_eq!(
        parse_response(unsafe_plugin_failure, "id-1")
            .unwrap_err()
            .0,
        "DF627"
    );
}

#[test]
fn close_during_active_rpc_reaps_the_process_tree_and_prevents_restart() {
    assert_close_reaps_process_tree("busy_close");
}

#[cfg(unix)]
#[test]
fn close_reaps_detached_grandchild_after_parent_exits() {
    assert_close_reaps_process_tree("detached_close");
}

fn assert_close_reaps_process_tree(mode: &str) {
    let peer = compile_peer(mode);
    let mut bridge = Bridge::default();
    let control = Arc::clone(&bridge.control);
    bridge.start(&peer.executable).unwrap();
    let child = Arc::clone(&bridge.child.as_ref().unwrap().child);
    let executable = peer.executable.clone();
    let bridge = Arc::new(Mutex::new(bridge));
    let busy = Arc::clone(&bridge);
    let rpc = thread::spawn(move || {
        busy.lock().unwrap().request_payload_with_timeout(
            &executable,
            "health.ping",
            &serde_json::json!({}),
            false,
            Duration::from_secs(900),
        )
    });
    let heartbeat = peer.executable.with_extension("heartbeat");
    let ready_deadline = Instant::now() + Duration::from_secs(5);
    while !heartbeat.exists() && Instant::now() < ready_deadline {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(heartbeat.exists(), "descendant never started");
    if mode == "detached_close" {
        // Let the intermediate parent exit and the detached grandchild reparent.
        thread::sleep(Duration::from_millis(250));
    }
    let start = Instant::now();
    control.shutdown_until(start + Duration::from_millis(80));
    assert!(start.elapsed() < Duration::from_secs(1));
    assert!(child.lock().unwrap().try_wait().unwrap().is_some());
    assert!(rpc.join().unwrap().is_err());
    thread::sleep(Duration::from_millis(100));
    let stopped = fs::read(&heartbeat).unwrap();
    thread::sleep(Duration::from_millis(100));
    assert_eq!(
        fs::read(&heartbeat).unwrap(),
        stopped,
        "descendant survived close"
    );
    let mut bridge = bridge.lock().unwrap();
    assert_eq!(bridge.start(&peer.executable).unwrap_err().0, "DF628");
    assert_eq!(
        bridge
            .request(&peer.executable, "health.ping", true)
            .unwrap_err()
            .0,
        "DF628"
    );
}

#[cfg(unix)]
#[test]
fn rpc_timeout_reaps_detached_grandchild() {
    let peer = compile_peer("detached_close");
    let mut sidecar = Sidecar::spawn(&peer.executable).unwrap();
    assert_eq!(
        sidecar
            .request_with_timeout("health.ping", Duration::from_millis(400))
            .unwrap_err()
            .0,
        "DF626"
    );
    let heartbeat = peer.executable.with_extension("heartbeat");
    assert!(heartbeat.exists());
    thread::sleep(Duration::from_millis(100));
    let stopped = fs::read(&heartbeat).unwrap();
    thread::sleep(Duration::from_millis(100));
    assert_eq!(
        fs::read(&heartbeat).unwrap(),
        stopped,
        "detached grandchild survived timeout"
    );
    assert!(sidecar.child.lock().unwrap().try_wait().unwrap().is_some());
}

#[test]
fn close_shutdown_deadline_completes_even_when_cleanup_stalls() {
    let (release, blocked) = mpsc::channel();
    let (finished, result) = mpsc::channel();
    let start = Instant::now();
    let gate = Arc::new(app_shutdown::Gate::default());
    let ticket = gate.request(0, Duration::from_millis(50), || {}).unwrap();
    ticket.schedule(
        move |_| {
            let _ = blocked.recv();
        },
        || {},
        move |code| finished.send(code).unwrap(),
    );
    assert_eq!(result.recv_timeout(Duration::from_secs(1)).unwrap(), 0);
    assert!(start.elapsed() >= Duration::from_millis(50));
    release.send(()).unwrap();
}

#[test]
fn selected_sources_reject_stale_workspace_identity_and_are_never_persisted() {
    let root = std::env::temp_dir().join(format!("df-selection-{}", Uuid::new_v4()));
    let a = root.join("a");
    let b = root.join("b");
    fs::create_dir_all(&a).unwrap();
    fs::create_dir_all(&b).unwrap();
    let file = root.join("source.txt");
    fs::write(&file, "source").unwrap();
    let mut pref = WorkspacePreference::default();
    record_recent_workspace(&mut pref, a.clone());
    let identity = workspace_identity(&pref).unwrap();
    select_source_for_workspace(
        &mut pref,
        &identity,
        validate_source_selection(&file).unwrap(),
    )
    .unwrap();
    let stale_source = pref.selections.source.clone().unwrap();
    assert_eq!(
        selected_source_snapshot(&pref).unwrap().0,
        a.canonicalize().unwrap()
    );
    let json = serde_json::to_value(&pref).unwrap();
    assert!(json.get("selections").is_none());
    assert!(!json.to_string().contains("source.txt"));
    record_recent_workspace(&mut pref, b);
    assert!(pref.selections.source.is_none());
    // Even a stale source restored by a racing callback cannot be consumed in B.
    pref.selections.source = Some(stale_source);
    assert_eq!(selected_source_snapshot(&pref).unwrap_err().code, "DF618");
    record_recent_workspace(&mut pref, a);
    assert_eq!(
        select_source_for_workspace(
            &mut pref,
            &identity,
            validate_source_selection(&file).unwrap()
        )
        .unwrap_err()
        .code,
        "DF618"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn native_selection_validation_rejects_symlinks_and_hides_paths() {
    let directory =
        std::env::temp_dir().join(format!("dataforge-d3-picker-{}", Uuid::new_v4()));
    fs::create_dir_all(&directory).unwrap();
    let workspace = directory.join("workspace");
    fs::create_dir(&workspace).unwrap();
    validate_workspace_selection(&workspace).unwrap();

    let file = directory.join("chosen.TXT");
    fs::write(&file, "bounded selection").unwrap();
    let selected = validate_source_selection(&file).unwrap();
    let public_result = selected_source_result(&selected);
    assert_eq!(public_result.suffix, ".txt");
    let public_json = serde_json::to_string(&public_result).unwrap();
    assert!(!public_json.contains(directory.to_string_lossy().as_ref()));

    let link = directory.join("linked.txt");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&file, &link).unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_file(&file, &link).unwrap();
    assert_eq!(validate_source_selection(&link).unwrap_err().code, "DF103");
    assert_eq!(
        validate_source_selection(&workspace).unwrap_err().code,
        "DF103"
    );
    let workspace_link = directory.join("linked-workspace");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&workspace, &workspace_link).unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(&workspace, &workspace_link).unwrap();
    assert_eq!(
        validate_workspace_selection(&workspace_link)
            .unwrap_err()
            .code,
        "DF003"
    );
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn sidecar_path_is_fixed_beneath_resource_root() {
    let path = sidecar_path(Path::new("/app/Contents/Resources"));
    assert_eq!(
        path,
        PathBuf::from("/app/Contents/Resources")
            .join(SIDE_CAR_DIR)
            .join(SIDE_CAR_EXECUTABLE)
    );
}

#[test]
fn missing_sidecar_maps_to_unavailable_without_spawn() {
    let missing = PathBuf::from("/definitely/not/a/real/sidecar");
    assert!(matches!(
        Sidecar::spawn(&missing),
        Err(BridgeFault("DF620"))
    ));
}

#[test]
fn plugin_diagnostics_validate_optional_failure_and_timeout_fields() {
    let base = serde_json::json!({
        "response_received": false, "response_valid": false, "operation_completed": false,
        "operation_phase": "RESPONSE_READ", "protocol_stage": "OPERATION_RESPONSE_READ",
        "child_spawn_attempted": true, "child_exit_code": null, "teardown_class": "FORCED_REAP"
    });
    assert!(parse_plugin_invocation_details(&base).is_ok());
    for class in [
        "TIMEOUT",
        "PROTOCOL",
        "CHILD_EXIT",
        "IO",
        "OUTPUT_LIMIT",
        "CANCELLED",
    ] {
        let mut details = base.clone();
        details["failure_class"] = serde_json::json!(class);
        details["timeout_stage"] = serde_json::json!("RESPONSE_READ");
        let parsed = parse_plugin_invocation_details(&details).unwrap();
        assert_eq!(parsed.failure_class.as_deref(), Some(class));
        assert_eq!(parsed.timeout_stage.as_deref(), Some("RESPONSE_READ"));
    }
    for stage in [
        "HANDSHAKE_WRITE",
        "HANDSHAKE_READ",
        "REQUEST_WRITE",
        "RESPONSE_READ",
        "STDIN_CLOSE",
        "STDOUT_DRAIN",
        "STDERR_DRAIN",
        "WAIT",
        "TERM",
        "KILL",
        "REAP",
    ] {
        let mut details = base.clone();
        details["timeout_stage"] = serde_json::json!(stage);
        assert_eq!(
            parse_plugin_invocation_details(&details)
                .unwrap()
                .timeout_stage
                .as_deref(),
            Some(stage)
        );
    }
    for (key, value) in [
        ("failure_class", serde_json::json!("untrusted")),
        ("failure_class", serde_json::json!(42)),
        ("timeout_stage", serde_json::json!("arbitrary")),
        ("timeout_stage", serde_json::json!(true)),
        ("path", serde_json::json!("/private/user")),
    ] {
        let mut details = base.clone();
        details[key] = value;
        assert_eq!(
            parse_plugin_invocation_details(&details).unwrap_err().0,
            "DF627"
        );
    }
}

#[test]
fn valid_plugin_failure_stays_df910_and_keeps_the_bridge_connected() {
    let peer = compile_peer("plugin_diagnostic_then_health");
    let mut bridge = Bridge::default();
    bridge.start(&peer.executable).unwrap();
    assert_eq!(
        bridge
            .request(&peer.executable, "plugin.invoke", false)
            .unwrap_err()
            .0,
        "DF910"
    );
    assert_eq!(
        bridge
            .last_plugin_invocation_diagnostic
            .as_ref()
            .unwrap()
            .failure_class
            .as_deref(),
        Some("TIMEOUT")
    );
    assert!(bridge.child.is_some());
    assert_eq!(
        bridge
            .request(&peer.executable, "health.ping", false)
            .unwrap()["state"],
        "healthy"
    );
}

#[test]
fn transport_deadline_covers_blocked_stdin_and_combined_write_read_time() {
    for (mode, timeout) in [("never_reads", 50), ("split_deadline", 120)] {
        let peer = compile_peer(mode);
        let mut sidecar = Sidecar::spawn(&peer.executable).unwrap();
        let start = Instant::now();
        let result = sidecar.request_payload_with_timeout(
            "health.ping",
            &serde_json::json!({"padding": "x".repeat(MAX_FRAME / 2)}),
            Duration::from_millis(timeout),
        );
        assert_eq!(result.unwrap_err().0, "DF626", "{mode}");
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(
            sidecar.child.lock().unwrap_or_else(|e| e.into_inner()).try_wait().unwrap().is_some(),
            "timed-out child must be reaped"
        );
    }
}

#[test]
fn shutdown_deadline_kills_and_reaps_an_unresponsive_child() {
    let peer = compile_peer("shutdown_timeout");
    let mut sidecar = Sidecar::spawn(&peer.executable).unwrap();
    let start = Instant::now();
    assert_eq!(
        sidecar
            .graceful_shutdown_until(start + Duration::from_millis(50))
            .unwrap_err()
            .0,
        "DF628"
    );
    assert!(start.elapsed() < Duration::from_secs(1));
    assert!(sidecar.child.lock().unwrap_or_else(|e| e.into_inner()).try_wait().unwrap().is_some());
}

#[test]
fn headless_session_deadline_and_error_paths_reap_the_child() {
    for (mode, expected) in [
        ("startup_timeout", "DF623"),
        ("request_timeout", "DF626"),
        ("shutdown_timeout", "DF628"),
        ("bad_id", "DF627"),
    ] {
        let peer = compile_peer(mode);
        let start = Instant::now();
        let result = cli_fast::run_headless_sidecar_at(
            &peer.executable,
            "health.ping",
            &serde_json::json!({}),
            Duration::from_millis(1500),
        );
        assert_eq!(result.unwrap_err().0, expected, "{mode}");
        assert!(start.elapsed() < Duration::from_secs(3));
        #[cfg(unix)]
        {
            match fs::read_to_string(peer.executable.with_extension("pid")) {
                Ok(pid) => assert!(
                    !Command::new("kill")
                        .args(["-0", pid.trim()])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .unwrap()
                        .success(),
                    "{mode} child was left alive or unreaped"
                ),
                // A handshake timeout may kill the process before its main function records its PID.
                Err(_) => assert_eq!(mode, "startup_timeout"),
            }
        }
    }
    let peer = compile_peer("normal");
    assert_eq!(
        cli_fast::run_headless_sidecar_at(
            &peer.executable,
            "health.ping",
            &serde_json::json!({}),
            Duration::from_secs(3)
        )
        .unwrap()["state"],
        "healthy"
    );
}

#[test]
fn child_handshake_typed_requests_shutdown_and_reap() {
    let peer = compile_peer("normal");
    let mut sidecar = Sidecar::spawn(&peer.executable).unwrap();
    assert_eq!(sidecar.request("health.ping").unwrap()["state"], "healthy");
    assert_eq!(
        sidecar.request("workspace.check").unwrap()["state"],
        "not_selected"
    );
    sidecar.graceful_shutdown().unwrap();
    assert!(sidecar.child.lock().unwrap_or_else(|e| e.into_inner()).try_wait().unwrap().is_some());
}

#[test]
fn startup_frame_events_distinguish_eof_from_timeout_without_a_child() {
    fn received(bytes: &[u8]) -> Result<Vec<u8>, BridgeFault> {
        // Capacity two lets the actual parser report both one frame and EOF
        // without a background thread or a timing assumption about delivery.
        let (sender, frames) = mpsc::sync_channel(2);
        read_frames(Cursor::new(bytes), sender);
        classify_startup_frame(Ok(frames.try_recv().expect("pre-delivered fixture event")))
    }

    assert!(matches!(received(b""), Err(BridgeFault("DF622"))));
    assert!(matches!(received(&[0, 0]), Err(BridgeFault("DF615"))));
    let ready = br#"{"protocol":"dataforge.desktop.v1","type":"ready","dataforge_version":"0.1.0"}"#;
    let ready = received(&encode_frame(ready).unwrap()).unwrap();
    assert!(validate_ready(&ready).is_ok());

    let (sender, frames) = mpsc::sync_channel(1);
    assert!(matches!(
        classify_startup_frame(frames.recv_timeout(Duration::ZERO)),
        Err(BridgeFault("DF623"))
    ));
    drop(sender);
    assert!(matches!(
        classify_startup_frame(frames.recv_timeout(Duration::ZERO)),
        Err(BridgeFault("DF622"))
    ));
}

#[test]
fn startup_crash_timeout_and_bad_handshake_fail_closed() {
    let crash = compile_peer("crash_before_ready");
    let start = Instant::now();
    let crashed = Sidecar::spawn_with_timeout(&crash.executable, Duration::from_secs(2));
    assert!(
        matches!(&crashed, Err(BridgeFault("DF622"))),
        "post-hello EOF expected DF622, got {:?}; fixture_main_marker={}; budget_ms=2000; elapsed_ms={}",
        crashed.as_ref().err().map(|fault| fault.0),
        if crash.executable.with_extension("pid").is_file() { "observed" } else { "not_observed" },
        start.elapsed().as_millis(),
    );
    let slow = compile_peer("startup_timeout");
    assert!(matches!(
        Sidecar::spawn_with_timeout(&slow.executable, Duration::from_millis(25)),
        Err(BridgeFault("DF623"))
    ));
    let wrong = compile_peer("wrong_ready");
    assert!(matches!(
        Sidecar::spawn_with_timeout(&wrong.executable, Duration::from_secs(3)),
        Err(BridgeFault("DF622"))
    ));
}

#[test]
fn request_timeout_bad_correlation_and_malformed_or_oversized_reply() {
    let slow = compile_peer("request_timeout");
    let mut sidecar = Sidecar::spawn(&slow.executable).unwrap();
    assert!(matches!(
        sidecar.request_with_timeout("health.ping", Duration::from_millis(25)),
        Err(BridgeFault("DF626"))
    ));
    sidecar.force_reap();

    for (mode, expected) in [
        ("bad_id", "DF627"),
        ("malformed", "DF627"),
        ("oversized", "DF616"),
    ] {
        let peer = compile_peer(mode);
        let mut sidecar = Sidecar::spawn(&peer.executable).unwrap();
        assert!(matches!(
            sidecar.request("health.ping"),
            Err(BridgeFault(code)) if code == expected
        ));
        sidecar.force_reap();
    }
}

#[test]
fn crashed_child_is_reaped_and_restart_is_bounded_once() {
    let peer = compile_peer("crash_after_health");
    let mut bridge = Bridge::default();
    bridge.start(&peer.executable).unwrap();
    assert_eq!(
        bridge
            .request(&peer.executable, "health.ping", false)
            .unwrap()["state"],
        "healthy"
    );
    thread::sleep(Duration::from_millis(25));
    assert!(matches!(
        bridge.request(&peer.executable, "health.ping", false),
        Err(BridgeFault("DF624"))
    ));
    assert_eq!(
        bridge
            .request(&peer.executable, "health.ping", true)
            .unwrap()["state"],
        "healthy"
    );
    thread::sleep(Duration::from_millis(25));
    assert!(matches!(
        bridge.request(&peer.executable, "health.ping", false),
        Err(BridgeFault("DF624"))
    ));
    assert!(matches!(
        bridge.request(&peer.executable, "health.ping", true),
        Err(BridgeFault("DF620"))
    ));
}

#[test]
fn application_diagnostic_does_not_disconnect_sidecar() {
    let peer = compile_peer("diagnostic_then_health");
    let mut bridge = Bridge::default();
    bridge.start(&peer.executable).unwrap();

    assert!(matches!(
        bridge.request(&peer.executable, "export.run", false),
        Err(BridgeFault("DF612"))
    ));
    assert!(bridge.child.is_some());
    assert_eq!(bridge.status.state, "connected");
    assert_eq!(
        bridge
            .request(&peer.executable, "health.ping", false)
            .unwrap()["state"],
        "healthy"
    );
    bridge.shutdown().unwrap();
}

#[test]
fn sidecar_forwarded_env_keys_allows_runtime_vars_and_excludes_secrets() {
    let keys = sidecar_forwarded_env_keys();
    assert!(keys.contains(&"PATH"));
    assert!(keys.contains(&"HF_HOME"));
    assert!(keys.contains(&"SSL_CERT_FILE"));
    assert!(keys.contains(&"DATAFORGE_SECRET_BACKEND"));
    #[cfg(not(target_os = "windows"))]
    {
        assert!(keys.contains(&"HOME"));
        assert!(keys.contains(&"TMPDIR"));
    }
    assert!(!keys.contains(&"HF_TOKEN"));
    assert!(!keys.contains(&"OPENAI_API_KEY"));
    assert!(!keys.contains(&"GOOGLE_OAUTH_CLIENT_SECRET"));
}

#[test]
fn dropped_file_classification_covers_kinds_rejects_symlinks_and_hides_paths() {
    let dir = std::env::temp_dir().join(format!("df-drop-test-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let src_txt = dir.join("notes.txt");
    let pairs_jsonl = dir.join("sft.jsonl");
    let weights_file = dir.join("adapter_model.safetensors");
    let exe_file = dir.join("script.exe");
    let weights_dir = dir.join("checkpoint-dir");
    fs::create_dir_all(&weights_dir).unwrap();
    let nested_weights = weights_dir.join("model.safetensors");

    fs::write(&src_txt, b"hello").unwrap();
    fs::write(&pairs_jsonl, b"{}\n").unwrap();
    fs::write(&weights_file, b"w").unwrap();
    fs::write(&exe_file, b"x").unwrap();
    fs::write(&nested_weights, b"w2").unwrap();

    let p_src = classify_dropped_file_path(&src_txt).unwrap();
    assert_eq!(p_src.kind, "source");
    assert_eq!(p_src.suffix, ".txt");
    assert_eq!(p_src.display_name, "notes.txt");

    let p_pairs = classify_dropped_file_path(&pairs_jsonl).unwrap();
    assert_eq!(p_pairs.kind, "pairs");

    let p_w = classify_dropped_file_path(&weights_file).unwrap();
    assert_eq!(p_w.kind, "weights");

    let p_wdir = classify_dropped_file_path(&weights_dir).unwrap();
    assert_eq!(p_wdir.kind, "weights");

    fs::remove_file(&nested_weights).unwrap();
    fs::write(weights_dir.join("config.json"), b"{}").unwrap();
    fs::create_dir(weights_dir.join("nested.safetensors")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&weights_file, weights_dir.join("linked.safetensors")).unwrap();
    assert_eq!(classify_dropped_file_path(&weights_dir).unwrap().kind, "directory");
    for name in ["paper.tex", "repo.zip", "repo.tar.gz", "refs.BIB", "a.rst", "a.tar", "a.tgz"] {
        let path = dir.join(name);
        fs::write(&path, b"test").unwrap();
        assert_eq!(classify_dropped_file_path(&path).unwrap().kind, "research");
    }
    fs::write(weights_dir.join("MODEL.SAFETENSORS"), b"w3").unwrap();
    assert_eq!(classify_dropped_file_path(&weights_dir).unwrap().kind, "weights");

    let p_bad = classify_dropped_file_path(&exe_file).unwrap();
    assert_eq!(p_bad.kind, "unsupported");

    let wire = serde_json::to_string(&p_src).unwrap();
    assert!(!wire.contains(&dir.to_string_lossy().to_string()));
    assert!(!wire.contains("skippedFiles"));
    assert!(!wire.contains("skippedCount"));

    let extra: Vec<PathBuf> = (1..=22)
        .map(|i| dir.join(format!("extra-{i}.pdf")))
        .collect();
    let multi = attach_dropped_skipped_files(p_src.clone(), &extra);
    assert_eq!(multi.skipped_count, 22);
    assert_eq!(multi.skipped_files.len(), 20);
    assert_eq!(multi.skipped_files[0], "extra-1.pdf");
    let multi_wire = serde_json::to_string(&multi).unwrap();
    assert!(!multi_wire.contains(&dir.to_string_lossy().to_string()));
    assert!(multi_wire.contains("\"skippedCount\":22"));

    #[cfg(unix)]
    {
        let link_path = dir.join("alias.txt");
        std::os::unix::fs::symlink(&src_txt, &link_path).unwrap();
        let p_link = classify_dropped_file_path(&link_path).unwrap();
        assert_eq!(p_link.kind, "unsupported");
        let alias = dir.join("repo-link");
        std::os::unix::fs::symlink(&weights_dir, &alias).unwrap();
        assert_eq!(classify_dropped_file_path(&alias).unwrap().kind, "unsupported");
    }

    let _ = fs::remove_dir_all(&dir);
}

// QA only: assemble the real Wry builder without building an app, creating
// a Webview, registering commands, or supplying an authenticated Owner.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn with_review_lifecycle(
    builder: tauri::Builder<tauri::Wry>,
    registry: Arc<local_chat_v11::Registry>,
) -> tauri::Builder<tauri::Wry> {
    use tauri::plugin::Plugin;

    let plugin = local_chat_v11::lifecycle();
    assert_eq!(plugin.name(), "local-chat-v11-lifecycle");
    assert!(plugin.initialization_script_2().is_none());
    builder.manage(registry).plugin(plugin)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux_review_builder_holds_the_exact_registry_until_drop() {
    let registry = Arc::new(local_chat_v11::Registry::default());
    let original = Arc::downgrade(&registry);
    let builder = with_review_lifecycle(tauri::Builder::default(), registry);
    assert!(original.upgrade().is_some());
    drop(builder);
    assert!(original.upgrade().is_none());
}
