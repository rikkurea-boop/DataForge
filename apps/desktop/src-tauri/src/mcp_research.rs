//! Paper2Exec profile, isolated from the default 15-tool catalog in mcp.rs.

pub(crate) const RESEARCH_PROFILE: &str = "paper2exec";
pub(crate) const RESEARCH_TOOL_NAME: &str = "dataforge_research";

use serde_json::{json, Value};
use std::path::Path;

pub(crate) const RESEARCH_ACTIONS: &[&str] = &[
    "session_register",
    "session_heartbeat",
    "capabilities",
    "autonomy_status",
    "project_list",
    "project_get",
    "evidence_submit",
    "contract_submit",
    "discrepancy_resolve",
    "skill_export",
    "decision_upsert",
    "branch_create",
    "preview",
    "run_execute",
    "run_get",
    "compare",
    "revision_propose",
    "compile_plan",
    "compile_analysis",
    "compile_codegen",
    "verification_request",
    "implementation_get",
    "formal_verify_request",
    "batch_list",
    "batch_get",
    "batch_ingest",
    "batch_retry",
    "batch_attach",
    "fork_history",
    "fork_inspect",
    "fork_branch",
    "research_tool",
    "compat_get",
    "compat_analyze",
    "compat_constraints",
    "project_ingest",
    "upgrade_v2",
];

pub(crate) fn research_tool_definitions() -> Value {
    json!([{
        "name": RESEARCH_TOOL_NAME,
        "description": "Inspect and update Paper2Exec projects. Register with payload.agent_name, then send session_id heartbeats. Check autonomy_status to see whether human-granted sandbox_auto is active; when active, verification_request auto-approves within policy, runs offline sandbox tests, signs receipts, and promotes eligible claims. skill_export accepts optional payload.overwrite=true. Use project_ingest with project_id and payload.source (optional title, repo, text) to create a project, and upgrade_v2 with optional payload.profile to enable v2 contracts. For contract_submit use claim_id and record, for evidence_submit use claim_id and evidence_spans. For research_tool send project_id and payload.operation=catalog to discover operations, then payload.operation and payload.inputs. Use fork_history with the workspace project_id, fork_inspect with payload.checkpoint_id, fork_branch with payload.checkpoint_id, new_branch_name and fencing_token. Human approval, model serving and receipt signing are forbidden.",
        "inputSchema": {
            "type": "object", "additionalProperties": false, "required": ["action"],
            "properties": {
                "action": {"type":"string", "enum":RESEARCH_ACTIONS},
                "project_id": {"type":"string", "minLength":1},
                "payload": {"type":"object"},
                "expected_revision": {"type":"integer", "minimum":0}
            }
        }
    }])
}

fn restricted(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    lower.contains(".secrets") || lower.contains("broker_signature")
}

fn check_input(value: &Value) -> Result<(), String> {
    match value {
        Value::Object(map) => {
            for (key, v) in map {
                if restricted(key) || key.eq_ignore_ascii_case("broker_receipt") {
                    return Err("Restricted receipt or secret field".into());
                }
                check_input(v)?;
            }
        }
        Value::Array(items) => {
            for v in items {
                check_input(v)?
            }
        }
        Value::String(s) if restricted(s) => {
            return Err("Restricted secret path or signature".into())
        }
        _ => (),
    }
    Ok(())
}

pub(crate) fn handle_research_tool_call(
    workspace: &Path,
    args: &Value,
    run_cli: impl Fn(&[String]) -> Result<Value, String>,
) -> Result<Value, String> {
    let public_result = |argv: &[String]| {
        let mut output = run_cli(argv)?;
        redact(&mut output);
        Ok::<Value, String>(output)
    };
    let action = args["action"].as_str().ok_or("Missing research action")?;
    if matches!(action, "approve_bundle" | "sign_receipt" | "broker_sign" | "autonomy_set") {
        return Err("Human-only approval or broker signing is forbidden".into());
    }
    if !RESEARCH_ACTIONS.contains(&action) {
        return Err("Unknown research action".into());
    }
    check_input(args)?;
    if args.as_object().is_some_and(|m| {
        m.keys().any(|k| {
            !matches!(
                k.as_str(),
                "action" | "payload" | "project_id" | "expected_revision"
            )
        })
    }) {
        return Err("Unknown research argument".into());
    }
    if args.get("expected_revision").is_some()
        && !matches!(
            action,
            "revision_propose"
                | "branch_create"
                | "run_execute"
                | "batch_ingest"
                | "batch_retry"
                | "batch_attach"
                | "compat_analyze"
                | "compat_constraints"
        )
    {
        return Err("This action does not support expected_revision".into());
    }
    let ws = workspace.to_str().ok_or("Invalid workspace")?;
    if restricted(ws)
        || workspace
            .canonicalize()
            .is_ok_and(|path| restricted(&path.to_string_lossy()))
    {
        return Err("Restricted workspace".into());
    }
    let base = |cmd: &str| {
        vec![
            "research-map".to_owned(),
            cmd.to_owned(),
            "--workspace".into(),
            ws.into(),
            "--json".into(),
        ]
    };
    if action == "capabilities" {
        let mut runtimes = json!({"sympy":"unavailable","z3":"unavailable","lean4":"unavailable"});
        if let Ok(status) = public_result(&base("formal-status")) {
            let status = status.get("formal_runtimes").unwrap_or(&status);
            for (out_key, src_key) in [("sympy", "sympy"), ("z3", "z3"), ("lean4", "lean4"), ("lean4", "lean")] {
                let val = &status[src_key];
                if let Some(s) = val.as_str() {
                    runtimes[out_key] = json!(s);
                } else if let Some(s) = val.get("status").and_then(Value::as_str) {
                    runtimes[out_key] = json!(s);
                }
            }
        }
        return Ok(
            json!({"actions":RESEARCH_ACTIONS,"verification_profiles":["algo.deterministic","ml.train_merge","eval.benchmark"],"formal_runtimes":runtimes}),
        );
    }
    let empty = json!({});
    let payload = args.get("payload").unwrap_or(&empty);
    if !payload.is_object() {
        return Err("Expected object payload".into());
    }
    let field = |key: &str| {
        payload[key]
            .as_str()
            .filter(|s| !s.is_empty() && !s.starts_with('-'))
            .map(String::from)
            .ok_or_else(|| format!("Missing or invalid {key}"))
    };
    let project = args["project_id"].as_str().filter(|s| {
        let trimmed = s.trim();
        !trimmed.is_empty()
            && trimmed == *s
            && !s.starts_with('-')
            && !s.contains("..")
            && !s.contains('/')
            && !s.contains('\\')
            && !s.contains('\0')
    });
    if args.get("project_id").is_some() && project.is_none() {
        return Err("Invalid project_id".into());
    }
    if let (Some(pid), Some(payload_pid)) = (project, payload.get("project_id")) {
        if payload_pid.as_str() != Some(pid) {
            return Err("Mismatched payload project_id".into());
        }
    }
    if matches!(action, "fork_history" | "fork_inspect" | "fork_branch") {
        let pid = project.ok_or("Missing workspace project_id")?;
        let branch = action == "fork_branch";
        let mut argv = vec![
            "studio".to_owned(), if branch { "fork-branch" } else { "fork-history" }.into(),
            "--workspace".into(), ws.into(), "--project-id".into(), pid.into(), "--json".into(),
        ];
        let fields = match action {
            "fork_branch" => 3,
            "fork_inspect" => 1,
            _ => 0,
        };
        if payload.as_object().map(|p| p.len()) != Some(fields) {
            return Err("Unexpected fork fields".into());
        }
        if branch {
            argv.extend([
                "--checkpoint-id".into(), field("checkpoint_id")?,
                "--new-branch-name".into(), field("new_branch_name")?,
                "--fencing-token".into(), payload["fencing_token"].as_u64().ok_or("Missing fencing token")?.to_string(),
            ]);
        }
        let mut report = public_result(&argv)?;
        if report["ok"] != true || report["data"]["project_id"] != pid {
            return Err("Invalid project or stale fork operation".into());
        }
        let mut data = report["data"].take();
        if branch {
            return Ok(json!({"project_id":pid, "branch_name":data["branch_name"],
                "draft_checkpoint_id":data["draft_checkpoint_id"], "fencing_token":data["fencing_token"]}));
        }
        let rows = data["milestones"].as_array_mut().ok_or("Missing milestones")?;
        for row in rows.iter_mut() {
            if let Some(map) = row.as_object_mut() {
                map.retain(|key, _| matches!(key.as_str(), "checkpoint_id" | "name" | "branch_name" |
                    "parent_checkpoint_id" | "is_draft" | "created_at" | "run_id" | "eval_summary" | "delta_summary"));
            }
        }
        if action == "fork_inspect" {
            let id = field("checkpoint_id")?;
            return rows.iter().find(|row| row["checkpoint_id"] == id).cloned().ok_or("Unknown checkpoint".into());
        }
        return Ok(json!({"project_id":pid, "milestones":data["milestones"], "fencing_token":data["fencing_token"]}));
    }
    if matches!(action, "session_register" | "session_heartbeat") {
        let mut argv = base(&action.replace('_', "-"));
        if action == "session_register" {
            let client = if payload.get("client_kind").is_some() {
                field("client_kind")?
            } else {
                "mcp".into()
            };
            argv.extend([
                "--agent-name".into(),
                field("agent_name")?,
                "--client-kind".into(),
                client,
            ]);
            if let Some(pid) = project {
                argv.extend(["--project-id".into(), pid.into()]);
            }
        } else {
            argv.push(field("session_id")?);
            for (key, flag) in [("status", "--status"), ("current_action", "--action")] {
                if payload.get(key).is_some() {
                    argv.extend([flag.into(), field(key)?]);
                }
            }
        }
        return public_result(&argv);
    }
    if action == "project_ingest" {
        let pid = project.ok_or("Missing project_id")?;
        let source = field("source")?;
        let mut argv = base("ingest");
        argv.push(source);
        argv.extend(["--project-id".into(), pid.into()]);
        if payload.get("title").is_some() {
            argv.extend(["--title".into(), field("title")?]);
        }
        if payload.get("repo").is_some() {
            argv.extend(["--repo".into(), field("repo")?]);
        }
        if let Some(raw_text) = payload.get("text") {
            let text = raw_text.as_str().ok_or("Missing or invalid text")?;
            argv.push(format!("--text={text}"));
        }
        return public_result(&argv);
    }
    let cmd = match action {
        "autonomy_status" => "autonomy-get",
        "project_list" => "list-projects",
        "project_get" | "run_get" => "inspect",
        "contract_submit" | "evidence_submit" => "fidelity-put",
        "branch_create" => "branch",
        "run_execute" => "run",
        "verification_request" => "verify-run",
        "implementation_get" => "compile-get",
        "formal_verify_request" => "formal-verify",
        _ => action,
    };
    let mut argv = base(&cmd.replace('_', "-"));
    if action != "project_list" && action != "batch_list" && action != "autonomy_status" {
        argv.push(project.ok_or("Missing project_id")?.into());
    }
    if action == "run_get" {
        let id = field("run_id")?;
        let snapshot = public_result(&argv)?;
        let run = snapshot["runs"]
            .as_array()
            .and_then(|runs| runs.iter().find(|r| r["id"] == id))
            .ok_or("Unknown run_id")?;
        return Ok(json!({"run":run,"revision":snapshot["revision"]}));
    }
    if action == "revision_propose" && !args["expected_revision"].is_u64() {
        return Err("revision_propose requires expected_revision".into());
    }
    let flags: &[&str] = match action {
        "project_list" | "project_get" | "batch_list" | "batch_get" | "compat_get" | "upgrade_v2" | "autonomy_status" => &[],
        "compat_analyze" => {
            if !payload["methods"].is_array() {
                return Err("compat_analyze requires payload.methods array".into());
            }
            argv.extend(["--payload".into(), payload.to_string()]);
            &[]
        }
        "compat_constraints" => {
            argv.extend(["--payload".into(), payload.to_string()]);
            &[]
        }
        "batch_ingest" => {
            if !payload["sources"].is_array() {
                return Err("batch_ingest requires payload.sources array".into());
            }
            argv.extend(["--payload".into(), payload.to_string()]);
            &[]
        }
        "batch_retry" => &["item_id"],
        "batch_attach" => {
            let att = payload.get("attachment").unwrap_or(payload);
            if !att.is_object() {
                return Err("batch_attach requires attachment object".into());
            }
            argv.extend(["--payload".into(), att.to_string()]);
            &["item_id"]
        }
        "contract_submit" | "evidence_submit" => {
            let claim_id = field("claim_id")?;
            let pid = project.ok_or("Missing project_id")?;
            // fidelity-put replaces a whole record. Preserve the other sections when submitting a patch.
            let mut get = base("fidelity-get");
            get.push(pid.into());
            let refs = run_cli(&get)?;
            if let Some(actual_pid) = refs.get("project_id").and_then(Value::as_str) {
                if actual_pid != pid {
                    return Err("Mismatched project_id in fidelity response".into());
                }
            }
            let exists = refs["fidelity_refs"]
                .as_array()
                .ok_or("Invalid fidelity list")?
                .iter()
                .any(|item| item["claim_id"] == claim_id);
            let mut record = if exists {
                get.extend(["--claim-id".into(), claim_id.clone()]);
                let mut current = run_cli(&get)?;
                if let Some(actual_pid) = current.get("project_id").and_then(Value::as_str) {
                    if actual_pid != pid {
                        return Err("Mismatched project_id in claim response".into());
                    }
                }
                current["record"].take()
            } else {
                json!({})
            };
            let obj = record.as_object_mut().ok_or("Invalid claim record")?;
            obj.remove("broker_receipt");
            if action == "evidence_submit" {
                if !payload["evidence_spans"].is_array() {
                    return Err("Expected evidence_spans".into());
                }
                obj.insert("evidence_spans".into(), payload["evidence_spans"].clone());
            } else {
                let patch = payload
                    .get("record")
                    .unwrap_or(payload)
                    .as_object()
                    .ok_or("Expected claim record")?;
                obj.extend(patch.clone());
            }
            check_input(&record)?;
            argv.extend([
                "--claim-id".into(),
                claim_id,
                "--payload".into(),
                record.to_string(),
            ]);
            &[]
        }
        "branch_create" => {
            if !payload["params"].is_object() {
                return Err("Expected params object".into());
            }
            argv.extend(["--params".into(), payload["params"].to_string()]);
            &["parent", "branch_id", "name"]
        }
        "preview" | "run_execute" => &["branch"],
        "compare" => {
            argv.extend([field("branch_a")?, field("branch_b")?]);
            &[]
        }
        "discrepancy_resolve" => &["claim_id", "discrepancy_id", "resolution"],
        "skill_export" => &["out_dir"],
        "compile_analysis" | "compile_codegen" | "verification_request" => &["artifact_id"],
        "implementation_get" => &[],
        "formal_verify_request" => {
            if payload.get("opt_in").and_then(Value::as_bool) != Some(true) {
                return Err("formal_verify_request requires opt_in=true".into());
            }
            argv.extend(["--engine".into(), field("engine")?, "--opt-in".into(), "--payload".into(), payload.to_string()]);
            &[]
        }
        _ => {
            argv.extend(["--payload".into(), payload.to_string()]);
            &[]
        }
    };
    for key in flags {
        argv.extend([format!("--{}", key.replace('_', "-")), field(key)?]);
    }
    if matches!(action, "compile_analysis" | "compile_codegen") {
        argv.extend(["--payload".into(), payload.to_string()]);
    }
    if action == "skill_export" {
        if let Some(val) = payload.get("overwrite") {
            match val.as_bool() {
                Some(true) => argv.push("--overwrite".into()),
                Some(false) => (),
                None => return Err("overwrite must be a boolean".into()),
            }
        }
    }
    if action == "verification_request" {
        if let Some(val) = payload.get("timeout_s") {
            let t = val
                .as_f64()
                .filter(|n| n.is_finite() && (1.0..=120.0).contains(n))
                .ok_or("timeout_s must be a finite number between 1 and 120")?;
            argv.extend(["--timeout-s".into(), t.to_string()]);
        }
    }
    if action == "implementation_get" && payload.get("artifact_id").is_some() {
        argv.extend(["--artifact-id".into(), field("artifact_id")?]);
    }
    if action == "upgrade_v2" && payload.get("profile").is_some() {
        let profile = field("profile")?;
        if !matches!(
            profile.as_str(),
            "algo.deterministic" | "ml.train_merge" | "eval.benchmark"
        ) {
            return Err("Invalid verification profile".into());
        }
        argv.extend(["--profile".into(), profile]);
    }
    for (a, key) in [
        ("preview", "compare_to"),
        ("run_execute", "idempotency_key"),
        ("discrepancy_resolve", "rationale"),
        ("batch_retry", "source"),
    ] {
        if a == action && payload.get(key).is_some() {
            argv.extend([format!("--{}", key.replace('_', "-")), field(key)?]);
        }
    }
    if let Some(revision) = args.get("expected_revision") {
        argv.extend([
            "--expected-revision".into(),
            revision.as_u64().ok_or("Invalid revision")?.to_string(),
        ]);
    }
    public_result(&argv)
}

fn redact(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.retain(|k, _| !restricted(k) && !k.eq_ignore_ascii_case("broker_receipt"));
            for item in map.values_mut() {
                redact(item)
            }
        }
        Value::Array(items) => {
            for item in items {
                redact(item)
            }
        }
        Value::String(s) if restricted(s) => *value = Value::Null,
        _ => (),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fork_access_is_scoped_and_cannot_serve() {
        let args = json!({"action":"fork_inspect","project_id":"a","payload":{"checkpoint_id":"M2"}});
        let result = handle_research_tool_call(Path::new("."), &args, |argv| {
            assert_eq!(argv[1], "fork-history");
            Ok(json!({"ok":true,"data":{"project_id":"a","milestones":[
                {"checkpoint_id":"M2","config_summary":{"token":"hidden"}}
            ]}}))
        }).unwrap();
        assert_eq!(result, json!({"checkpoint_id":"M2"}));
        for action in ["fork_serve", "fork_branch", "fork_train"] {
            let mut invalid = args.clone();
            invalid["action"] = action.into();
            assert!(handle_research_tool_call(Path::new("."), &invalid, |_| panic!()).is_err());
        }
    }

    #[test]
    fn single_research_tool() {
        let tools = research_tool_definitions();
        assert_eq!(tools.as_array().unwrap().len(), 1);
        assert_eq!(tools[0]["name"], RESEARCH_TOOL_NAME);
        assert_eq!(
            tools[0]["inputSchema"]["properties"]["action"]["enum"],
            json!(RESEARCH_ACTIONS)
        );
    }
    #[test]
    fn forbidden_actions() {
        for action in ["approve_bundle", "sign_receipt", "broker_sign", "autonomy_set"] {
            assert!(handle_research_tool_call(
                Path::new("."),
                &json!({"action":action}),
                |_| panic!()
            )
            .unwrap_err()
            .contains("forbidden"));
        }
    }

    #[test]
    fn autonomy_status_and_export_overwrite_and_verify_timeout_route() {
        let reply = handle_research_tool_call(
            Path::new("."),
            &json!({"action": "autonomy_status"}),
            |argv| {
                assert_eq!(argv, ["research-map", "autonomy-get", "--workspace", ".", "--json"]);
                Ok(json!({"mode": "sandbox_auto", "active": true, "broker_signature": {"mac": "hidden"}}))
            },
        )
        .unwrap();
        assert_eq!(reply, json!({"mode": "sandbox_auto", "active": true}));

        handle_research_tool_call(
            Path::new("."),
            &json!({"action": "skill_export", "project_id": "p1", "payload": {"out_dir": "/tmp/s", "overwrite": true}}),
            |argv| {
                assert_eq!(
                    argv,
                    ["research-map", "skill-export", "--workspace", ".", "--json", "p1", "--out-dir", "/tmp/s", "--overwrite"]
                );
                Ok(json!({"files": {}}))
            },
        )
        .unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "skill_export", "project_id": "p1", "payload": {"out_dir": "/tmp/s", "overwrite": "yes"}}),
            |_| panic!(),
        )
        .is_err());

        handle_research_tool_call(
            Path::new("."),
            &json!({"action": "verification_request", "project_id": "p1", "payload": {"artifact_id": "a1", "timeout_s": 45}}),
            |argv| {
                assert_eq!(
                    argv,
                    ["research-map", "verify-run", "--workspace", ".", "--json", "p1", "--artifact-id", "a1", "--timeout-s", "45"]
                );
                Ok(json!({"verified": true}))
            },
        )
        .unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "verification_request", "project_id": "p1", "payload": {"artifact_id": "a1", "timeout_s": 999}}),
            |_| panic!(),
        )
        .is_err());
    }
    #[test]
    fn reject_secrets_and_signatures() {
        for v in [
            json!("tmp/.secrets/file"),
            json!(r"tmp\.SECRETS\key"),
            json!({"broker_signature":"fake"}),
        ] {
            assert!(handle_research_tool_call(
                Path::new("."),
                &json!({"action":"contract_submit","project_id":"x","payload":{"items":[v]}}),
                |_| panic!()
            )
            .is_err());
        }
    }
    #[test]
    fn revision_forwarded() {
        let args = json!({"action":"run_execute","project_id":"p","expected_revision":3,"payload":{"branch":"main"}});
        handle_research_tool_call(Path::new("."), &args, |v| {
            assert_eq!(
                v,
                [
                    "research-map",
                    "run",
                    "--workspace",
                    ".",
                    "--json",
                    "p",
                    "--branch",
                    "main",
                    "--expected-revision",
                    "3"
                ]
            );
            Ok(Value::Null)
        })
        .unwrap();
    }

    #[test]
    fn capability_probe_falls_back_and_filters_runtime_keys() {
        let args = json!({"action":"capabilities"});
        let missing =
            handle_research_tool_call(Path::new("."), &args, |_| Err("unsupported".into()))
                .unwrap();
        assert_eq!(
            missing["formal_runtimes"],
            json!({"sympy":"unavailable","z3":"unavailable","lean4":"unavailable"})
        );
        let status = handle_research_tool_call(Path::new("."), &args, |argv| {
            assert_eq!(argv[1], "formal-status");
            Ok(json!({"formal_runtimes":{"sympy":"available","other":"ignored"}}))
        })
        .unwrap();
        assert_eq!(status["formal_runtimes"]["sympy"], "available");
        assert!(status["formal_runtimes"].get("other").is_none());
    }

    #[test]
    fn session_flags_and_response_redaction() {
        let args =
            json!({"action":"session_register","project_id":"p","payload":{"agent_name":"agent"}});
        let reply=handle_research_tool_call(Path::new("."),&args,|argv|{
            assert_eq!(&argv[5..],["--agent-name","agent","--client-kind","mcp","--project-id","p"]);
            Ok(json!({"session_id":"s","nested":[{"broker_signature":"hidden","path":".secrets/key"}]}))
        }).unwrap();
        assert_eq!(reply, json!({"session_id":"s","nested":[{"path":null}]}));
    }

    #[test]
    fn batch_actions_route_and_validate() {
        handle_research_tool_call(Path::new("."), &json!({"action":"batch_list"}), |argv| {
            assert_eq!(argv, ["research-map", "batch-list", "--workspace", ".", "--json"]);
            Ok(json!({"batches":[]}))
        }).unwrap();
        handle_research_tool_call(
            Path::new("."),
            &json!({"action":"batch_get","project_id":"b1"}),
            |argv| {
                assert_eq!(argv, ["research-map", "batch-get", "--workspace", ".", "--json", "b1"]);
                Ok(json!({"project_id":"b1","items":[]}))
            },
        ).unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action":"batch_ingest","project_id":"b1","payload":{}}),
            |_| panic!(),
        ).is_err());
        handle_research_tool_call(
            Path::new("."),
            &json!({"action":"batch_ingest","project_id":"b1","expected_revision":2,"payload":{"sources":["https://arxiv.org/abs/2401.00001"]}}),
            |argv| {
                assert_eq!(argv[1], "batch-ingest");
                assert_eq!(argv[5], "b1");
                assert!(argv.contains(&"--payload".to_owned()));
                assert!(argv.contains(&"--expected-revision".to_owned()));
                Ok(json!({"project_id":"b1","revision":3}))
            },
        ).unwrap();
        handle_research_tool_call(
            Path::new("."),
            &json!({"action":"batch_retry","project_id":"b1","payload":{"item_id":"abc123","source":"/tmp/a.pdf"}}),
            |argv| {
                assert_eq!(argv, ["research-map", "batch-retry", "--workspace", ".", "--json", "b1", "--item-id", "abc123", "--source", "/tmp/a.pdf"]);
                Ok(json!({"ok":true}))
            },
        ).unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action":"batch_ingest","project_id":"b1","payload":{"sources":[".secrets/x.pdf"]}}),
            |_| panic!(),
        ).is_err());
    }

    #[test]
    fn research_tools_route_without_review_authority() {
        handle_research_tool_call(
            Path::new("."),
            &json!({"action":"research_tool","project_id":"p","payload":{"operation":"catalog"}}),
            |argv| {
                assert_eq!(argv[1], "research-tool");
                assert_eq!(argv[5], "p");
                assert_eq!(argv[6], "--payload");
                Ok(json!({}))
            },
        ).unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action":"research_review","project_id":"p"}),
            |_| panic!("approval must never reach the CLI"),
        ).is_err());
    }

    #[test]
    fn compat_actions_route_and_validate() {
        handle_research_tool_call(
            Path::new("."),
            &json!({"action":"compat_get","project_id":"b1"}),
            |argv| {
                assert_eq!(argv, ["research-map", "compat-get", "--workspace", ".", "--json", "b1"]);
                Ok(json!({"project_id":"b1","groups":[]}))
            },
        ).unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action":"compat_analyze","project_id":"b1","payload":{}}),
            |_| panic!(),
        ).is_err());
        handle_research_tool_call(
            Path::new("."),
            &json!({"action":"compat_analyze","project_id":"b1","expected_revision":1,"payload":{"methods":[]}}),
            |argv| {
                assert_eq!(argv[1], "compat-analyze");
                assert_eq!(argv[5], "b1");
                assert!(argv.contains(&"--payload".to_owned()));
                assert!(argv.contains(&"--expected-revision".to_owned()));
                Ok(json!({"project_id":"b1","revision":2}))
            },
        ).unwrap();
        handle_research_tool_call(
            Path::new("."),
            &json!({"action":"compat_constraints","project_id":"b1","payload":{"vram_budget_gb":8}}),
            |argv| {
                assert_eq!(argv[1], "compat-constraints");
                assert_eq!(argv[5], "b1");
                assert!(argv.contains(&"--payload".to_owned()));
                Ok(json!({"project_id":"b1","revision":3}))
            },
        ).unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action":"compat_get","project_id":"b1","expected_revision":1}),
            |_| panic!(),
        ).is_err());
    }

    #[test]
    fn project_ingest_and_upgrade_v2_route_and_validate() {
        handle_research_tool_call(
            Path::new("."),
            &json!({
                "action": "project_ingest",
                "project_id": "p1",
                "payload": {
                    "source": "/tmp/paper.pdf",
                    "title": "Paper",
                    "text": "- bullet"
                }
            }),
            |argv| {
                assert_eq!(
                    argv,
                    [
                        "research-map",
                        "ingest",
                        "--workspace",
                        ".",
                        "--json",
                        "/tmp/paper.pdf",
                        "--project-id",
                        "p1",
                        "--title",
                        "Paper",
                        "--text=- bullet",
                    ]
                );
                Ok(json!({"id": "p1", "store_version": "1.0"}))
            },
        )
        .unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "project_ingest", "project_id": "p1", "payload": {}}),
            |_| panic!(),
        )
        .is_err());
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "project_ingest", "project_id": "p1", "payload": {"source": ".secrets/a.pdf"}}),
            |_| panic!(),
        )
        .is_err());
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "project_ingest", "project_id": "p1", "expected_revision": 1, "payload": {"source": "/tmp/a.pdf"}}),
            |_| panic!(),
        )
        .is_err());

        handle_research_tool_call(
            Path::new("."),
            &json!({"action": "upgrade_v2", "project_id": "p1"}),
            |argv| {
                assert_eq!(argv, ["research-map", "upgrade-v2", "--workspace", ".", "--json", "p1"]);
                Ok(json!({"id": "p1", "store_version": "2.0"}))
            },
        )
        .unwrap();
        handle_research_tool_call(
            Path::new("."),
            &json!({"action": "upgrade_v2", "project_id": "p1", "payload": {"profile": "ml.train_merge"}}),
            |argv| {
                assert_eq!(
                    argv,
                    ["research-map", "upgrade-v2", "--workspace", ".", "--json", "p1", "--profile", "ml.train_merge"]
                );
                Ok(json!({"id": "p1", "store_version": "2.0"}))
            },
        )
        .unwrap();
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "upgrade_v2", "project_id": "p1", "payload": {"profile": "invalid"}}),
            |_| panic!(),
        )
        .is_err());
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "upgrade_v2", "project_id": "p1", "expected_revision": 1}),
            |_| panic!(),
        )
        .is_err());
    }

    #[test]
    fn df123_missing_invalid_and_mismatched_project_ids_fail_closed() {
        for action in [
            "evidence_submit",
            "contract_submit",
            "branch_create",
            "run_execute",
            "batch_ingest",
            "fork_branch",
            "research_tool",
            "compat_analyze",
            "project_ingest",
            "upgrade_v2",
        ] {
            let err = handle_research_tool_call(
                Path::new("."),
                &json!({"action": action, "payload": {}}),
                |_| panic!("missing project_id must fail closed"),
            )
            .unwrap_err();
            assert!(err.to_ascii_lowercase().contains("project_id"), "{action}: {err}");
        }
        for bad_pid in ["", "   ", " proj", "../other", "a/b", r"a\b", "-flag"] {
            assert!(
                handle_research_tool_call(
                    Path::new("."),
                    &json!({"action": "research_tool", "project_id": bad_pid, "payload": {"operation": "catalog"}}),
                    |_| panic!("invalid project_id must fail closed"),
                )
                .is_err(),
                "expected error for bad_pid={bad_pid:?}"
            );
        }
        assert!(handle_research_tool_call(
            Path::new("."),
            &json!({"action": "research_tool", "project_id": "proj-a", "payload": {"project_id": "proj-b", "operation": "catalog"}}),
            |_| panic!("conflicting payload.project_id must fail closed"),
        )
        .is_err());
        let put_called = std::cell::Cell::new(false);
        let err = handle_research_tool_call(
            Path::new("."),
            &json!({"action": "evidence_submit", "project_id": "proj-a", "payload": {"claim_id": "c1", "evidence_spans": []}}),
            |argv| {
                if argv[1] == "fidelity-put" {
                    put_called.set(true);
                }
                Ok(json!({"project_id": "proj-b", "fidelity_refs": []}))
            },
        )
        .unwrap_err();
        assert!(err.contains("Mismatched project_id"));
        assert!(!put_called.get(), "fidelity-put must not run after project mismatch");
    }
}
