use super::impact_commands::{workbench_cli_args, workbench_cli_request};
use super::{DesktopDiagnostic, WorkspacePreference};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use std::{fs, path::Path};
use tauri::{Emitter, State};
use tauri_plugin_dialog::DialogExt;

#[derive(serde::Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub(super) enum Request {
    List,
    Sessions,
    SessionHeartbeat {
        session_id: String,
        status: Option<String>,
        current_action: Option<String>,
    },
    RevisionPropose {
        expected_revision: u64,
        payload: Value,
    },
    SkillExport {
        out_dir: String,
        #[serde(default)]
        overwrite: Option<bool>,
    },
    AutonomyGet,
    AutonomySet {
        mode: String,
        actor: String,
        max_timeout_s: Option<f64>,
    },
    Simulate {
        algorithm_id: Option<String>,
        params: Option<Value>,
    },
    OracleVerify {
        suite: Option<String>,
    },
    FidelityGet {
        claim_id: Option<String>,
    },
    DiscrepancyResolve {
        claim_id: String,
        discrepancy_id: String,
        resolution: String,
        rationale: Option<String>,
    },
    UpgradeV2 {
        profile: Option<String>,
    },
    CompileGet {
        artifact_id: Option<String>,
    },
    ApproveBundle {
        artifact_id: String,
        bundle_sha256: String,
        actor: String,
    },
    VerifyRun {
        artifact_id: String,
    },
    SmokeCheck {
        payload: Value,
    },
    HypothesisAdd {
        payload: Value,
    },
    NegativeResultAdd {
        payload: Value,
    },
    NegativeResultList,
    EvalCompare {
        payload: Value,
    },
    StudioHandoff {
        branch: String,
        target: String,
        smoke_report: Value,
        merge_method: Option<String>,
    },
    FormalStatus,
    FormalVerify {
        engine: String,
        opt_in: bool,
        payload: Value,
    },
    ProofList,
    Inspect,
    Init {
        example: String,
    },
    Ingest {
        source: String,
        title: Option<String>,
        text: Option<String>,
    },
    BatchList,
    BatchGet,
    BatchIngest {
        payload: Value,
        expected_revision: Option<u64>,
    },
    BatchRetry {
        item_id: String,
        source: Option<String>,
        expected_revision: Option<u64>,
    },
    BatchAttach {
        item_id: String,
        attachment: Value,
        expected_revision: Option<u64>,
    },
    ResearchTool { payload: Value },
    ResearchReview { payload: Value },
    CompatGet,
    CompatAnalyze {
        payload: Value,
        expected_revision: Option<u64>,
    },
    CompatConstraints {
        payload: Value,
        expected_revision: Option<u64>,
    },
    Branch {
        parent: String,
        id: String,
        name: String,
        rule: String,
        revision: u64,
    },
    Run {
        branch: String,
        key: String,
        revision: u64,
    },
}

#[tauri::command]
pub(super) async fn research_map(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    project: String,
    request: Request,
) -> Result<Value, DesktopDiagnostic> {
    let changed = matches!(
        request,
        Request::Init { .. }
            | Request::Ingest { .. }
            | Request::BatchIngest { .. }
            | Request::BatchRetry { .. }
            | Request::BatchAttach { .. }
            | Request::ResearchTool { .. }
            | Request::ResearchReview { .. }
            | Request::CompatAnalyze { .. }
            | Request::CompatConstraints { .. }
            | Request::Branch { .. }
            | Request::Run { .. }
            | Request::RevisionPropose { .. }
            | Request::DiscrepancyResolve { .. }
            | Request::UpgradeV2 { .. }
            | Request::ApproveBundle { .. }
            | Request::VerifyRun { .. }
            | Request::AutonomySet { .. }
            | Request::HypothesisAdd { .. }
            | Request::NegativeResultAdd { .. }
            | Request::StudioHandoff { .. }
            | Request::FormalVerify { .. }
            | Request::SessionHeartbeat { .. }
    );
    let project_id = project.clone();
    let result = workbench_cli_request(app.clone(), preferences, move |ws| {
        let cmd = "research-map";
        match request {
            Request::Sessions => workbench_cli_args(cmd, "session-list", ws, [], [], &[]),
            Request::SessionHeartbeat {
                session_id,
                status,
                current_action,
            } => workbench_cli_args(
                cmd,
                "session-heartbeat",
                ws,
                [session_id],
                [
                    ("--status", status),
                    ("--action", current_action),
                ],
                &[],
            ),
            Request::RevisionPropose {
                expected_revision,
                payload,
            } => workbench_cli_args(
                cmd,
                "revision-propose",
                ws,
                [project],
                [
                    ("--expected-revision", Some(expected_revision.to_string())),
                    ("--payload", Some(payload.to_string())),
                ],
                &[],
            ),
            Request::SkillExport { out_dir, overwrite } => workbench_cli_args(
                cmd,
                "skill-export",
                ws,
                [project],
                [("--out-dir", Some(out_dir))],
                &[("--overwrite", overwrite)],
            ),
            Request::AutonomyGet => workbench_cli_args(cmd, "autonomy-get", ws, [], [], &[]),
            Request::AutonomySet {
                mode,
                actor,
                max_timeout_s,
            } => workbench_cli_args(
                cmd,
                "autonomy-set",
                ws,
                [],
                [
                    ("--mode", Some(mode)),
                    ("--actor", Some(actor)),
                    ("--max-timeout-s", max_timeout_s.map(|v| v.to_string())),
                ],
                &[],
            ),
            Request::Simulate {
                algorithm_id,
                params,
            } => workbench_cli_args(
                cmd,
                "simulate",
                ws,
                [project],
                [
                    ("--algorithm-id", algorithm_id),
                    ("--params", params.map(|v| v.to_string())),
                ],
                &[],
            ),
            Request::OracleVerify { suite } => {
                workbench_cli_args(cmd, "oracle-verify", ws, [], [("--suite", suite)], &[])
            }
            Request::FidelityGet { claim_id } => workbench_cli_args(
                cmd,
                "fidelity-get",
                ws,
                [project],
                [("--claim-id", claim_id)],
                &[],
            ),
            Request::DiscrepancyResolve {
                claim_id,
                discrepancy_id,
                resolution,
                rationale,
            } => workbench_cli_args(
                cmd,
                "discrepancy-resolve",
                ws,
                [project],
                [
                    ("--claim-id", Some(claim_id)),
                    ("--discrepancy-id", Some(discrepancy_id)),
                    ("--resolution", Some(resolution)),
                    ("--rationale", rationale),
                ],
                &[],
            ),
            Request::UpgradeV2 { profile } => workbench_cli_args(
                cmd,
                "upgrade-v2",
                ws,
                [project],
                [("--profile", profile)],
                &[],
            ),
            Request::CompileGet { artifact_id } => workbench_cli_args(
                cmd,
                "compile-get",
                ws,
                [project],
                [("--artifact-id", artifact_id)],
                &[],
            ),
            Request::ApproveBundle {
                artifact_id,
                bundle_sha256,
                actor,
            } => workbench_cli_args(
                cmd,
                "approve-bundle",
                ws,
                [project],
                [
                    ("--artifact-id", Some(artifact_id)),
                    ("--bundle-sha256", Some(bundle_sha256)),
                    ("--actor", Some(actor)),
                ],
                &[],
            ),
            Request::VerifyRun { artifact_id } => workbench_cli_args(
                cmd,
                "verify-run",
                ws,
                [project],
                [("--artifact-id", Some(artifact_id))],
                &[],
            ),
            Request::SmokeCheck { payload } => workbench_cli_args(
                cmd,
                "smoke-check",
                ws,
                [project],
                [("--payload", Some(payload.to_string()))],
                &[],
            ),
            Request::HypothesisAdd { payload } => workbench_cli_args(
                cmd,
                "hypothesis-add",
                ws,
                [project],
                [("--payload", Some(payload.to_string()))],
                &[],
            ),
            Request::NegativeResultAdd { payload } => workbench_cli_args(
                cmd,
                "negative-result-add",
                ws,
                [project],
                [("--payload", Some(payload.to_string()))],
                &[],
            ),
            Request::NegativeResultList => {
                workbench_cli_args(cmd, "negative-result-list", ws, [project], [], &[])
            }
            Request::EvalCompare { payload } => workbench_cli_args(
                cmd,
                "eval-compare",
                ws,
                [project],
                [("--payload", Some(payload.to_string()))],
                &[],
            ),
            Request::StudioHandoff {
                branch,
                target,
                smoke_report,
                merge_method,
            } => workbench_cli_args(
                cmd,
                "studio-handoff",
                ws,
                [project],
                [
                    ("--branch", Some(branch)),
                    ("--target", Some(target)),
                    ("--smoke-report", Some(smoke_report.to_string())),
                    ("--merge-method", merge_method),
                ],
                &[],
            ),
            Request::FormalStatus => workbench_cli_args(cmd, "formal-status", ws, [], [], &[]),
            Request::FormalVerify {
                engine,
                opt_in,
                payload,
            } => workbench_cli_args(
                cmd,
                "formal-verify",
                ws,
                [project],
                [
                    ("--engine", Some(engine)),
                    ("--payload", Some(payload.to_string())),
                ],
                &[("--opt-in", Some(opt_in))],
            ),
            Request::ProofList => workbench_cli_args(cmd, "proof-list", ws, [project], [], &[]),
            Request::List => workbench_cli_args(cmd, "list-projects", ws, [], [], &[]),
            Request::Inspect => workbench_cli_args(
                cmd,
                "inspect",
                ws,
                [project],
                [],
                &[("--allow-missing", Some(true))],
            ),
            Request::Init { example } => workbench_cli_args(
                cmd,
                "init",
                ws,
                [example],
                [("--project-id", Some(project))],
                &[],
            ),
            Request::Ingest {
                source,
                title,
                text,
            } => workbench_cli_args(
                cmd,
                "ingest",
                ws,
                [source],
                [
                    ("--project-id", Some(project)),
                    ("--title", title.filter(|v| !v.trim().is_empty())),
                    ("--text", text.filter(|v| !v.trim().is_empty())),
                ],
                &[],
            ),
            Request::BatchList => workbench_cli_args(cmd, "batch-list", ws, [], [], &[]),
            Request::BatchGet => workbench_cli_args(cmd, "batch-get", ws, [project], [], &[]),
            Request::BatchIngest {
                payload,
                expected_revision,
            } => workbench_cli_args(
                cmd,
                "batch-ingest",
                ws,
                [project],
                [
                    ("--payload", Some(payload.to_string())),
                    ("--expected-revision", expected_revision.map(|v| v.to_string())),
                ],
                &[],
            ),
            Request::BatchRetry {
                item_id,
                source,
                expected_revision,
            } => workbench_cli_args(
                cmd,
                "batch-retry",
                ws,
                [project],
                [
                    ("--item-id", Some(item_id)),
                    ("--source", source.filter(|v| !v.trim().is_empty())),
                    ("--expected-revision", expected_revision.map(|v| v.to_string())),
                ],
                &[],
            ),
            Request::BatchAttach {
                item_id,
                attachment,
                expected_revision,
            } => workbench_cli_args(
                cmd,
                "batch-attach",
                ws,
                [project],
                [
                    ("--item-id", Some(item_id)),
                    ("--payload", Some(attachment.to_string())),
                    ("--expected-revision", expected_revision.map(|v| v.to_string())),
                ],
                &[],
            ),
            Request::ResearchTool { payload } => workbench_cli_args(
                cmd, "research-tool", ws, [project], [("--payload", Some(payload.to_string()))], &[],
            ),
            Request::ResearchReview { payload } => workbench_cli_args(
                cmd, "research-review", ws, [project], [("--payload", Some(payload.to_string()))], &[("--confirm-review", Some(true))],
            ),
            Request::CompatGet => workbench_cli_args(cmd, "compat-get", ws, [project], [], &[]),
            Request::CompatAnalyze {
                payload,
                expected_revision,
            } => workbench_cli_args(
                cmd,
                "compat-analyze",
                ws,
                [project],
                [
                    ("--payload", Some(payload.to_string())),
                    ("--expected-revision", expected_revision.map(|v| v.to_string())),
                ],
                &[],
            ),
            Request::CompatConstraints {
                payload,
                expected_revision,
            } => workbench_cli_args(
                cmd,
                "compat-constraints",
                ws,
                [project],
                [
                    ("--payload", Some(payload.to_string())),
                    ("--expected-revision", expected_revision.map(|v| v.to_string())),
                ],
                &[],
            ),
            Request::Branch {
                parent,
                id,
                name,
                rule,
                revision,
            } => workbench_cli_args(
                cmd,
                "branch",
                ws,
                [project],
                [
                    ("--parent", Some(parent)),
                    ("--branch-id", Some(id)),
                    ("--name", Some(name)),
                    (
                        "--params",
                        Some(serde_json::json!({"rule": rule}).to_string()),
                    ),
                    ("--expected-revision", Some(revision.to_string())),
                ],
                &[],
            ),
            Request::Run {
                branch,
                key,
                revision,
            } => workbench_cli_args(
                cmd,
                "run",
                ws,
                [project],
                [
                    ("--branch", Some(branch)),
                    ("--idempotency-key", Some(key)),
                    ("--expected-revision", Some(revision.to_string())),
                ],
                &[],
            ),
        }
    })
    .await?;
    if changed {
        let _ = app.emit("dataforge:research-changed", project_id);
    }
    Ok(result)
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ResearchSourceSelection {
    path: String,
    display_name: String,
    is_dir: bool,
    suffix: String,
}

fn validate_research_source_path(
    path: &Path,
) -> Result<ResearchSourceSelection, DesktopDiagnostic> {
    let forbidden = |p: &Path| {
        p.components()
            .any(|part| part.as_os_str().eq_ignore_ascii_case(".secrets"))
    };
    if !path.is_absolute() || forbidden(path) {
        return Err(DesktopDiagnostic::new("DF102"));
    }
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if metadata.is_symlink() || !(metadata.is_file() || metadata.is_dir()) {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    if forbidden(&fs::canonicalize(path).map_err(|_| DesktopDiagnostic::new("DF102"))?) {
        return Err(DesktopDiagnostic::new("DF102"));
    }
    let suffix = if metadata.is_dir() {
        String::new()
    } else {
        path.extension()
            .map(|ext| format!(".{}", ext.to_string_lossy().to_ascii_lowercase()))
            .unwrap_or_default()
    };
    Ok(ResearchSourceSelection {
        path: path
            .to_str()
            .ok_or_else(|| DesktopDiagnostic::new("DF103"))?
            .to_owned(),
        display_name: path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned(),
        is_dir: metadata.is_dir(),
        suffix,
    })
}

#[tauri::command]
pub(super) async fn research_accept_dropped(
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Option<ResearchSourceSelection>, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    super::spawn_ipc(move || {
        let Some((_, picked)) = super::take_dropped_path_if_valid_workspace(&prefs)? else {
            return Ok(None);
        };
        validate_research_source_path(&picked).map(Some)
    })
    .await
}

#[tauri::command]
pub(super) async fn research_accept_dropped_all(
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Vec<ResearchSourceSelection>, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    super::spawn_ipc(move || {
        let Some((_, picked_paths)) = super::take_dropped_paths_if_valid_workspace(&prefs)? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(picked_paths.len());
        for path in &picked_paths {
            if let Ok(source) = validate_research_source_path(path) {
                out.push(source);
            }
        }
        if out.is_empty() {
            return Err(DesktopDiagnostic::new("DF103"));
        }
        Ok(out)
    })
    .await
}

#[tauri::command]
pub(super) async fn research_pick_source(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    mode: String,
) -> Result<Option<ResearchSourceSelection>, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    let check = Arc::clone(&prefs);
    let identity = super::spawn_ipc(move || {
        let guard = check.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        let identity = super::workspace_identity(&guard)?;
        if !super::has_initialized_workspace_layout(&identity.path) {
            return Err(DesktopDiagnostic::new("DF003"));
        }
        Ok(identity)
    })
    .await?;
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    let receive = move |selection| {
        let _ = sender.blocking_send(selection);
    };
    let dialog = app.dialog().file();
    if mode == "folder" {
        dialog.pick_folder(receive);
    } else {
        dialog
            .add_filter(
                "Paper / Research sources",
                &[
                    "pdf", "md", "txt", "tex", "bib", "rst", "zip", "tgz", "gz", "tar",
                ],
            )
            .pick_file(receive);
    }
    let Some(selection) = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?
    else {
        return Ok(None);
    };
    super::spawn_ipc(move || {
        let path = selection
            .into_path()
            .map_err(|_| DesktopDiagnostic::new("DF103"))?;
        let source = validate_research_source_path(&path)?;
        let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        super::require_workspace_identity(&guard, &identity)?;
        Ok(Some(source))
    })
    .await
}

#[tauri::command]
pub(super) async fn research_pick_sources(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Vec<ResearchSourceSelection>, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    let check = Arc::clone(&prefs);
    let identity = super::spawn_ipc(move || {
        let guard = check.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        let identity = super::workspace_identity(&guard)?;
        if !super::has_initialized_workspace_layout(&identity.path) {
            return Err(DesktopDiagnostic::new("DF003"));
        }
        Ok(identity)
    })
    .await?;
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .add_filter(
            "Paper / Research sources",
            &[
                "pdf", "md", "txt", "tex", "bib", "rst", "zip", "tgz", "gz", "tar",
            ],
        )
        .pick_files(move |selection| {
            let _ = sender.blocking_send(selection);
        });
    let Some(selections) = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?
    else {
        return Ok(Vec::new());
    };
    super::spawn_ipc(move || {
        let mut out = Vec::with_capacity(selections.len());
        for selection in selections {
            let path = selection
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF103"))?;
            out.push(validate_research_source_path(&path)?);
        }
        let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        super::require_workspace_identity(&guard, &identity)?;
        Ok(out)
    })
    .await
}

#[test]
fn dropped_file_research_validation() {
    let dir = std::env::temp_dir().join(format!("research-drop-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(dir.join(".secrets")).unwrap();
    let file = dir.join("paper.TEX");
    fs::write(&file, b"").unwrap();
    assert_eq!(validate_research_source_path(&file).unwrap().suffix, ".tex");
    assert!(validate_research_source_path(&dir).unwrap().is_dir);
    assert!(validate_research_source_path(Path::new("paper.TEX")).is_err());
    assert!(validate_research_source_path(&dir.join(".secrets")).is_err());
    assert!(validate_research_source_path(&dir.join("missing")).is_err());
    #[cfg(unix)]
    {
        let alias = dir.join("alias");
        std::os::unix::fs::symlink(&file, &alias).unwrap();
        assert!(validate_research_source_path(&alias).is_err());
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dropped_files_research_drains_multi_and_single_fallback() {
    let ws = std::env::temp_dir().join(format!("research-drop-multi-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(ws.join("datasets")).unwrap();
    fs::create_dir_all(ws.join("configs")).unwrap();
    fs::create_dir_all(ws.join("runs")).unwrap();
    fs::create_dir_all(ws.join("state")).unwrap();
    fs::create_dir_all(ws.join("artifacts")).unwrap();
    fs::write(ws.join("state").join("dataforge.sqlite"), b"").unwrap();
    fs::write(ws.join("dataforge.project.json"), r#"{"project_id":"drop-multi"}"#).unwrap();
    let p1 = ws.join("paper-a.pdf");
    let p2 = ws.join("paper-b.md");
    fs::write(&p1, b"%PDF-1.4").unwrap();
    fs::write(&p2, b"# Paper B").unwrap();

    let mut pref = WorkspacePreference::default();
    pref.workspace = Some(ws.clone());
    pref.selections.dropped_file = Some(p1.clone());
    pref.selections.dropped_files = vec![p1.clone(), p2.clone()];
    let prefs = Mutex::new(pref);

    let (_, drained) = super::take_dropped_paths_if_valid_workspace(&prefs)
        .unwrap()
        .unwrap();
    assert_eq!(drained, vec![p1.clone(), p2.clone()]);
    assert!(super::take_dropped_paths_if_valid_workspace(&prefs)
        .unwrap()
        .is_none());

    // Fallback to single dropped_file when dropped_files is empty.
    {
        let mut guard = prefs.lock().unwrap();
        guard.selections.dropped_file = Some(p1.clone());
    }
    let (_, fallback) = super::take_dropped_paths_if_valid_workspace(&prefs)
        .unwrap()
        .unwrap();
    assert_eq!(fallback, vec![p1]);
    fs::remove_dir_all(ws).unwrap();
}
