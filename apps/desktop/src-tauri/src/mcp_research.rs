//! Paper2Exec profile, isolated from the default 15-tool catalog in mcp.rs.

pub(crate) const RESEARCH_PROFILE: &str = "paper2exec";
pub(crate) const RESEARCH_TOOL_NAME: &str = "dataforge_research";

use serde_json::{json, Value};
use std::path::Path;

pub(crate) const RESEARCH_ACTIONS: &[&str] = &[
    "session_register",
    "session_heartbeat",
    "capabilities",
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
    "compat_get",
    "compat_analyze",
    "compat_constraints",
];

pub(crate) fn research_tool_definitions() -> Value {
    json!([{
        "name": RESEARCH_TOOL_NAME,
        "description": "Inspect and update Paper2Exec projects. Register with payload.agent_name, then send session_id heartbeats. For contract_submit use claim_id and record, for evidence_submit use claim_id and evidence_spans. Human approval and receipt signing are forbidden.",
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
    if matches!(action, "approve_bundle" | "sign_receipt" | "broker_sign") {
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
    let project = args["project_id"]
        .as_str()
        .filter(|s| !s.is_empty() && !s.starts_with('-'));
    if args.get("project_id").is_some() && project.is_none() {
        return Err("Invalid project_id".into());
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
    let cmd = match action {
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
    if action != "project_list" && action != "batch_list" {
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
        "project_list" | "project_get" | "batch_list" | "batch_get" | "compat_get" => &[],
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
            // fidelity-put replaces a whole record. Preserve the other sections when submitting a patch.
            let mut get = base("fidelity-get");
            get.push(project.ok_or("Missing project_id")?.into());
            let refs = run_cli(&get)?;
            let exists = refs["fidelity_refs"]
                .as_array()
                .ok_or("Invalid fidelity list")?
                .iter()
                .any(|item| item["claim_id"] == claim_id);
            let mut record = if exists {
                get.extend(["--claim-id".into(), claim_id.clone()]);
                let mut current = run_cli(&get)?;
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
    if action == "implementation_get" && payload.get("artifact_id").is_some() {
        argv.extend(["--artifact-id".into(), field("artifact_id")?]);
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
        for action in ["approve_bundle", "sign_receipt", "broker_sign"] {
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
}
