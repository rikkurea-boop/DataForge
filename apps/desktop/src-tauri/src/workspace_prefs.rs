use crate::{
    call_sidecar, spawn_ipc, Bridge, DesktopDiagnostic, RecentWorkspaceItem, RecentWorkspacesResult,
    WorkspaceResult,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{Manager, State};
use tauri_plugin_dialog::DialogExt;
use uuid::Uuid;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct WorkspacePreference {
    pub(super) workspace: Option<PathBuf>,
    #[serde(default)]
    pub(super) recent_workspaces: Vec<PathBuf>,
    #[serde(skip)]
    pub(super) selections: WorkspaceSelections,
}

const MAX_RECENT_WORKSPACES: usize = 6;

#[derive(Clone, Debug)]
pub(super) struct SelectedSource {
    pub(super) workspace: Option<WorkspaceIdentity>,
    pub(super) path: PathBuf,
    pub(super) suffix: String,
    pub(super) display_name: String,
    pub(super) size_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct WorkspaceIdentity {
    pub(super) path: PathBuf,
    generation: u64,
}

#[derive(Clone, Debug, Default)]
pub(super) struct WorkspaceSelections {
    generation: u64,
    pub(super) source: Option<SelectedSource>,
    pub(super) dropped_file: Option<PathBuf>,
    pub(super) export_destination: Option<PathBuf>,
}

fn clear_workspace_selections(pref: &mut WorkspacePreference) {
    pref.selections = WorkspaceSelections {
        generation: pref.selections.generation.wrapping_add(1),
        ..WorkspaceSelections::default()
    };
}

pub(super) fn workspace_identity(pref: &WorkspacePreference) -> Result<WorkspaceIdentity, DesktopDiagnostic> {
    let path = pref
        .workspace
        .as_deref()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    validate_workspace_selection(path)?;
    Ok(WorkspaceIdentity {
        path: path
            .canonicalize()
            .map_err(|_| DesktopDiagnostic::new("DF003"))?,
        generation: pref.selections.generation,
    })
}

pub(super) fn require_workspace_identity(
    pref: &WorkspacePreference,
    expected: &WorkspaceIdentity,
) -> Result<(), DesktopDiagnostic> {
    if workspace_identity(pref)? != *expected {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    Ok(())
}

pub(super) fn select_source_for_workspace(
    pref: &mut WorkspacePreference,
    expected: &WorkspaceIdentity,
    mut source: SelectedSource,
) -> Result<(), DesktopDiagnostic> {
    require_workspace_identity(pref, expected)?;
    source.workspace = Some(expected.clone());
    pref.selections.source = Some(source);
    Ok(())
}

pub(super) fn selected_source_snapshot(
    pref: &WorkspacePreference,
) -> Result<(PathBuf, SelectedSource), DesktopDiagnostic> {
    let identity = workspace_identity(pref)?;
    let source = pref
        .selections
        .source
        .as_ref()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    if source.workspace.as_ref() != Some(&identity) {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    Ok((identity.path, source.clone()))
}

fn preference_path(app: &tauri::AppHandle) -> Result<PathBuf, DesktopDiagnostic> {
    app.path()
        .app_config_dir()
        .map(|directory| directory.join("desktop-preferences.json"))
        .map_err(|_| DesktopDiagnostic::new("DF629"))
}

pub(super) fn record_recent_workspace(pref: &mut WorkspacePreference, workspace: PathBuf) {
    if pref.workspace.as_ref() != Some(&workspace) {
        clear_workspace_selections(pref);
    }
    pref.recent_workspaces.retain(|entry| entry != &workspace);
    pref.recent_workspaces.insert(0, workspace.clone());
    pref.recent_workspaces.truncate(MAX_RECENT_WORKSPACES);
    pref.workspace = Some(workspace);
}

fn recent_workspace_id(path: &Path) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in path.to_string_lossy().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("ws-{hash:016x}")
}

fn is_ephemeral_temp_path(path: &Path) -> bool {
    if path.starts_with(Path::new("/tmp"))
        || path.starts_with(Path::new("/private/tmp"))
        || path.starts_with(Path::new("/var/folders"))
        || path.starts_with(Path::new("/private/var/folders"))
    {
        return true;
    }
    let sys_temp = std::env::temp_dir();
    if path.starts_with(&sys_temp) {
        return true;
    }
    if let Ok(canonical_temp) = sys_temp.canonicalize() {
        if path.starts_with(&canonical_temp) {
            return true;
        }
    }
    false
}

pub(super) fn has_initialized_workspace_layout(path: &Path) -> bool {
    if validate_workspace_selection(path).is_err() {
        return false;
    }
    let db_ok = fs::symlink_metadata(path.join("state").join("dataforge.sqlite"))
        .map(|meta| !meta.file_type().is_symlink() && meta.is_file())
        .unwrap_or(false);
    let artifacts_ok = fs::symlink_metadata(path.join("artifacts"))
        .map(|meta| !meta.file_type().is_symlink() && meta.is_dir())
        .unwrap_or(false);
    db_ok && artifacts_ok
}

fn sanitize_preferences_for_persistence(pref: &WorkspacePreference) -> WorkspacePreference {
    let mut filtered_recent: Vec<PathBuf> = Vec::with_capacity(MAX_RECENT_WORKSPACES);
    for entry in &pref.recent_workspaces {
        if !is_ephemeral_temp_path(entry) && !filtered_recent.contains(entry) {
            filtered_recent.push(entry.clone());
            if filtered_recent.len() >= MAX_RECENT_WORKSPACES {
                break;
            }
        }
    }
    let persisted_ws = match pref.workspace.as_ref() {
        Some(ws) if !is_ephemeral_temp_path(ws) => Some(ws.clone()),
        _ => filtered_recent.first().cloned(),
    };
    WorkspacePreference {
        workspace: persisted_ws,
        recent_workspaces: filtered_recent,
        ..WorkspacePreference::default()
    }
}

fn sanitize_loaded_preference(mut pref: WorkspacePreference) -> (WorkspacePreference, bool) {
    if let Some(current) = pref.workspace.clone() {
        if !pref.recent_workspaces.contains(&current) {
            pref.recent_workspaces.insert(0, current);
            pref.recent_workspaces.truncate(MAX_RECENT_WORKSPACES);
        }
    }
    let mut changed = false;
    let prev_recent_len = pref.recent_workspaces.len();
    pref.recent_workspaces.retain(|entry| {
        entry.is_dir() && (!is_ephemeral_temp_path(entry) || has_initialized_workspace_layout(entry))
    });
    if pref.recent_workspaces.len() != prev_recent_len {
        changed = true;
    }
    if let Some(current) = pref.workspace.as_ref() {
        if is_ephemeral_temp_path(current) && !has_initialized_workspace_layout(current) {
            pref.workspace = pref
                .recent_workspaces
                .iter()
                .find(|entry| has_initialized_workspace_layout(entry))
                .cloned();
            changed = true;
        }
    }
    (pref, changed)
}

pub(super) fn load_workspace_preference(app: &tauri::AppHandle) -> WorkspacePreference {
    let Ok(path) = preference_path(app) else {
        return WorkspacePreference::default();
    };
    let parsed = fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<WorkspacePreference>(&bytes).ok())
        .unwrap_or_default();
    let (pref, changed) = sanitize_loaded_preference(parsed);
    if changed {
        let _ = save_workspace_preference(app, &pref);
    }
    pref
}

pub(super) fn update_workspace_preference(
    app: &tauri::AppHandle,
    preferences: &Mutex<WorkspacePreference>,
    update: impl FnOnce(&mut WorkspacePreference),
) -> Result<(), DesktopDiagnostic> {
    update_workspace_preference_with(preferences, update, |pref| {
        save_workspace_preference(app, pref)
    })
}

pub(super) fn update_workspace_preference_with(
    preferences: &Mutex<WorkspacePreference>,
    update: impl FnOnce(&mut WorkspacePreference),
    persist: impl FnOnce(&WorkspacePreference) -> Result<(), DesktopDiagnostic>,
) -> Result<(), DesktopDiagnostic> {
    let mut guard = preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let mut updated = guard.clone();
    update(&mut updated);
    // Keep the same lock until disk and memory both describe this revision.
    persist(&updated)?;
    *guard = updated;
    Ok(())
}

fn save_workspace_preference(
    app: &tauri::AppHandle,
    pref: &WorkspacePreference,
) -> Result<(), DesktopDiagnostic> {
    save_workspace_preference_at(&preference_path(app)?, pref)
}

fn save_workspace_preference_at(
    path: &Path,
    pref: &WorkspacePreference,
) -> Result<(), DesktopDiagnostic> {
    let parent = path
        .parent()
        .ok_or_else(|| DesktopDiagnostic::new("DF629"))?;
    fs::create_dir_all(parent).map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let temporary = parent.join(format!("desktop-preferences.{}.tmp", Uuid::new_v4()));
    let persisted = sanitize_preferences_for_persistence(pref);
    let bytes = serde_json::to_vec(&persisted).map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let result = fs::write(&temporary, bytes)
        .and_then(|()| {
            #[cfg(target_os = "windows")]
            if let Err(err) = fs::remove_file(&path) {
                if err.kind() != io::ErrorKind::NotFound {
                    return Err(err);
                }
            }
            fs::rename(&temporary, &path)
        })
        .map_err(|_| DesktopDiagnostic::new("DF629"));
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

pub(super) fn checked_workspace_path(
    preferences: &Mutex<WorkspacePreference>,
) -> Result<PathBuf, DesktopDiagnostic> {
    let path = preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .workspace
        .clone()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    validate_workspace_selection(&path)?;
    Ok(path)
}

pub(super) fn workspace_display_name(path: &Path) -> Option<String> {
    path.file_name()
        .map(|name| name.to_string_lossy().chars().take(160).collect())
}

pub(super) fn validate_workspace_selection(path: &Path) -> Result<(), DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF003"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    let root = path
        .canonicalize()
        .map_err(|_| DesktopDiagnostic::new("DF003"))?;
    for (relative, directory) in [
        ("state", true),
        ("state/dataforge.sqlite", false),
        ("artifacts", true),
    ] {
        let component = path.join(relative);
        let metadata = match fs::symlink_metadata(&component) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => return Err(DesktopDiagnostic::new("DF003")),
        };
        if metadata.file_type().is_symlink()
            || (directory && !metadata.is_dir())
            || (!directory && !metadata.is_file())
            || !component
                .canonicalize()
                .map_err(|_| DesktopDiagnostic::new("DF003"))?
                .starts_with(&root)
        {
            return Err(DesktopDiagnostic::new("DF003"));
        }
    }
    Ok(())
}

#[tauri::command]
pub(super) async fn workspace_check(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || workspace_check_for(&app, &bridge, &prefs)).await
}

pub(super) fn workspace_check_for(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    preferences: &Mutex<WorkspacePreference>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let workspace = preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .workspace
        .clone();
    let Some(workspace) = workspace else {
        return Ok(WorkspaceResult {
            state: "not_selected".to_owned(),
            created: None,
            display_name: None,
        });
    };
    validate_workspace_selection(&workspace)?;
    let mut result: WorkspaceResult = call_sidecar(
        app,
        bridge,
        "workspace.check",
        serde_json::json!({ "workspace": workspace }),
    )?;
    result.display_name = workspace_display_name(&workspace);
    Ok(result)
}

#[tauri::command]
pub(super) async fn workspace_select(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title("Choose a DataForge workspace")
        .pick_folder(move |selection| {
            let _ = sender.blocking_send(selection);
        });
    let selection = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF003"))?;
    spawn_ipc(move || {
        let selected = match selection {
            Some(path) => path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF003"))?,
            None => return workspace_check_for(&app, &bridge, &prefs),
        };
        validate_workspace_selection(&selected)?;
        update_workspace_preference(&app, &prefs, |pref| record_recent_workspace(pref, selected))?;
        workspace_check_for(&app, &bridge, &prefs)
    })
    .await
}

#[tauri::command]
pub(super) async fn workspace_recent(
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<RecentWorkspacesResult, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        let active_ws = guard.workspace.as_ref();
        let mut items = Vec::new();
        for path in &guard.recent_workspaces {
            if validate_workspace_selection(path).is_err()
                || (is_ephemeral_temp_path(path) && !has_initialized_workspace_layout(path))
            {
                continue;
            }
            items.push(RecentWorkspaceItem {
                id: recent_workspace_id(path),
                display_name: workspace_display_name(path)
                    .unwrap_or_else(|| "workspace".to_owned()),
                active: active_ws.is_some_and(|cur| cur == path),
            });
        }
        Ok(RecentWorkspacesResult { workspaces: items })
    })
    .await
}

#[tauri::command]
pub(super) async fn workspace_select_recent(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    id: String,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let matched = {
            let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
            guard
                .recent_workspaces
                .iter()
                .find(|path| recent_workspace_id(path) == id)
                .cloned()
        }
        .ok_or_else(|| DesktopDiagnostic::new("DF003"))?;
        validate_workspace_selection(&matched)?;
        update_workspace_preference(&app, &prefs, |pref| record_recent_workspace(pref, matched))?;
        workspace_check_for(&app, &bridge, &prefs)
    })
    .await
}

#[tauri::command]
pub(super) async fn workspace_init(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let workspace = checked_workspace_path(&prefs)?;
        let mut result: WorkspaceResult = call_sidecar(
            &app,
            &bridge,
            "workspace.init",
            serde_json::json!({ "workspace": workspace }),
        )?;
        update_workspace_preference(&app, &prefs, |pref| {
            if pref.workspace.as_ref() == Some(&workspace) {
                record_recent_workspace(pref, workspace.clone());
            }
        })?;
        result.display_name = workspace_display_name(&workspace);
        Ok(result)
    })
    .await
}

#[tauri::command]
pub(super) async fn workspace_clear(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        update_workspace_preference(&app, &prefs, |pref| {
            clear_workspace_selections(pref);
            if let Some(removed) = pref.workspace.take() {
                if !has_initialized_workspace_layout(&removed) {
                    pref.recent_workspaces.retain(|entry| entry != &removed);
                }
            }
        })?;
        Ok(WorkspaceResult {
            state: "not_selected".to_owned(),
            created: None,
            display_name: None,
        })
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::thread;
    use std::time::Duration;

    #[cfg(unix)]
    #[test]
    fn workspace_validation_rejects_symlinked_state_and_database_components() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("df-state-links-{}", Uuid::new_v4()));
        let workspace = root.join("workspace");
        let external = root.join("external");
        fs::create_dir_all(workspace.join("artifacts")).unwrap();
        fs::create_dir_all(&external).unwrap();
        fs::write(external.join("dataforge.sqlite"), "external").unwrap();
        validate_workspace_selection(&workspace).unwrap(); // empty workspaces may be initialized
        symlink(&external, workspace.join("state")).unwrap();
        assert_eq!(
            validate_workspace_selection(&workspace).unwrap_err().code,
            "DF003"
        );
        assert!(!has_initialized_workspace_layout(&workspace));
        fs::remove_file(workspace.join("state")).unwrap();
        fs::create_dir(workspace.join("state")).unwrap();
        for target in [
            external.join("dataforge.sqlite"),
            workspace.join("inside.sqlite"),
            root.join("missing.sqlite"),
        ] {
            fs::write(workspace.join("inside.sqlite"), "internal").unwrap();
            symlink(target, workspace.join("state/dataforge.sqlite")).unwrap();
            assert_eq!(
                validate_workspace_selection(&workspace).unwrap_err().code,
                "DF003"
            );
            assert!(!has_initialized_workspace_layout(&workspace));
            fs::remove_file(workspace.join("state/dataforge.sqlite")).unwrap();
        }
        fs::write(workspace.join("state/dataforge.sqlite"), "valid").unwrap();
        validate_workspace_selection(&workspace).unwrap();
        assert!(has_initialized_workspace_layout(&workspace));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn workspace_preference_updates_hold_one_lock_through_persistence() {
        let directory = std::env::temp_dir().join(format!("df-pref-order-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("preferences.json");
        let pref = Arc::new(Mutex::new(WorkspacePreference::default()));
        let (entered, saving) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let first_pref = Arc::clone(&pref);
        let first_path = path.clone();
        let first = thread::spawn(move || {
            update_workspace_preference_with(
                &first_pref,
                |pref| record_recent_workspace(pref, PathBuf::from("/Users/example/A")),
                |pref| {
                    entered.send(()).unwrap();
                    blocked.recv().unwrap();
                    save_workspace_preference_at(&first_path, pref)
                },
            )
            .unwrap();
        });
        saving.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(
            pref.try_lock().is_err(),
            "saving must retain the workspace lock"
        );
        let (attempted, waiting) = mpsc::channel();
        let (mutated, mutation) = mpsc::channel();
        let second_pref = Arc::clone(&pref);
        let second_path = path.clone();
        let second = thread::spawn(move || {
            attempted.send(()).unwrap();
            update_workspace_preference_with(
                &second_pref,
                |pref| {
                    record_recent_workspace(pref, PathBuf::from("/Users/example/B"));
                    mutated.send(()).unwrap();
                },
                |pref| save_workspace_preference_at(&second_path, pref),
            )
            .unwrap();
        });
        waiting.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(matches!(
            mutation.recv_timeout(Duration::from_millis(30)),
            Err(RecvTimeoutError::Timeout)
        ));
        release.send(()).unwrap();
        first.join().unwrap();
        second.join().unwrap();
        let disk: WorkspacePreference = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let memory = pref.lock().unwrap();
        assert_eq!(disk.workspace, memory.workspace);
        assert_eq!(disk.workspace, Some(PathBuf::from("/Users/example/B")));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn failed_preference_persistence_does_not_publish_a_new_selection() {
        let pref = Mutex::new(WorkspacePreference::default());
        let error = update_workspace_preference_with(
            &pref,
            |pref| record_recent_workspace(pref, PathBuf::from("/Users/example/B")),
            |_| Err(DesktopDiagnostic::new("DF629")),
        )
        .unwrap_err();
        assert_eq!(error.code, "DF629");
        let pref = pref.lock().unwrap();
        assert!(pref.workspace.is_none());
        assert!(pref.recent_workspaces.is_empty());
        assert_eq!(pref.selections.generation, 0);
    }

    #[test]
    fn recent_workspaces_dedup_caps_backward_compat_and_hides_raw_paths() {
        let legacy: WorkspacePreference =
            serde_json::from_str(r#"{"workspace":"/Users/demo/old-ws"}"#).unwrap();
        assert_eq!(legacy.workspace, Some(PathBuf::from("/Users/demo/old-ws")));
        assert!(legacy.recent_workspaces.is_empty());

        let mut pref = WorkspacePreference::default();
        for i in 0..8 {
            record_recent_workspace(&mut pref, PathBuf::from(format!("/tmp/secret-root/ws-{i}")));
        }
        record_recent_workspace(&mut pref, PathBuf::from("/tmp/secret-root/ws-2"));

        assert_eq!(pref.recent_workspaces.len(), MAX_RECENT_WORKSPACES);
        assert_eq!(
            pref.recent_workspaces[0],
            PathBuf::from("/tmp/secret-root/ws-2")
        );
        assert_eq!(pref.workspace, Some(PathBuf::from("/tmp/secret-root/ws-2")));

        let item = RecentWorkspaceItem {
            id: recent_workspace_id(&pref.recent_workspaces[0]),
            display_name: workspace_display_name(&pref.recent_workspaces[0]).unwrap(),
            active: true,
        };
        assert!(item.id.starts_with("ws-"));
        let wire = serde_json::to_string(&item).unwrap();
        assert!(!wire.contains("/tmp/secret-root"));
        assert!(wire.contains("\"displayName\":\"ws-2\""));
    }

    #[test]
    fn workspace_preference_sanitization_drops_ephemeral_tmp_and_preserves_real_folders() {
        assert!(is_ephemeral_temp_path(Path::new("/tmp/stage")));
        assert!(is_ephemeral_temp_path(Path::new(
            "/private/tmp/dataforge-v11-e0-e3-stage.fG7LIX"
        )));
        assert!(is_ephemeral_temp_path(Path::new("/var/folders/aa/bb/T/ws")));
        assert!(is_ephemeral_temp_path(&std::env::temp_dir().join("x")));
        assert!(!is_ephemeral_temp_path(Path::new(
            "/Users/demo/DataForgeWork"
        )));
        assert!(!is_ephemeral_temp_path(Path::new("/tmpfoo/ws")));

        // Prepare real temp dirs so entry.is_dir() checks behave deterministically
        let base = std::env::temp_dir().join(format!("df-ws-san-{}", Uuid::new_v4()));
        let stage_dir = base.join("stage-broken");
        let valid_ws_in_tmp = base.join("valid-tmp-ws");
        fs::create_dir_all(&stage_dir).unwrap();
        fs::create_dir_all(valid_ws_in_tmp.join("state")).unwrap();
        fs::create_dir_all(valid_ws_in_tmp.join("artifacts")).unwrap();
        fs::write(valid_ws_in_tmp.join("state").join("dataforge.sqlite"), b"").unwrap();
        assert!(!has_initialized_workspace_layout(&stage_dir));
        assert!(has_initialized_workspace_layout(&valid_ws_in_tmp));

        // 1. Persisting never writes ephemeral /tmp paths to disk, falling back to real workspaces
        let real_ws = PathBuf::from("/Users/demo/DataForgeWork");
        let persisted = sanitize_preferences_for_persistence(&WorkspacePreference {
            workspace: Some(PathBuf::from("/private/tmp/dataforge-v11-e0-e3-stage.fG7LIX")),
            recent_workspaces: vec![
                PathBuf::from("/private/tmp/dataforge-v11-e0-e3-stage.fG7LIX"),
                real_ws.clone(),
            ],
            ..WorkspacePreference::default()
        });
        assert_eq!(persisted.workspace, Some(real_ws.clone()));
        assert_eq!(persisted.recent_workspaces, vec![real_ws.clone()]);

        // 2. Loading uninitialized ephemeral active workspace prunes it and promotes initialized recent if available (or None)
        let (pruned_none, changed_none) = sanitize_loaded_preference(WorkspacePreference {
            workspace: Some(stage_dir.clone()),
            recent_workspaces: vec![stage_dir.clone()],
            ..WorkspacePreference::default()
        });
        assert!(changed_none);
        assert_eq!(pruned_none.workspace, None);
        assert!(pruned_none.recent_workspaces.is_empty());

        let (promoted, changed_promoted) = sanitize_loaded_preference(WorkspacePreference {
            workspace: Some(stage_dir.clone()),
            recent_workspaces: vec![stage_dir.clone(), valid_ws_in_tmp.clone()],
            ..WorkspacePreference::default()
        });
        assert!(changed_promoted);
        assert_eq!(promoted.workspace, Some(valid_ws_in_tmp.clone()));
        assert_eq!(promoted.recent_workspaces, vec![valid_ws_in_tmp.clone()]);

        // 3. Loading a non-ephemeral folder (even if missing/invalid on disk) keeps it active so UI offers explicit recovery
        let non_ephemeral_broken = PathBuf::from("/Users/demo/BrokenWorkspace");
        let (kept, changed_kept) = sanitize_loaded_preference(WorkspacePreference {
            workspace: Some(non_ephemeral_broken.clone()),
            recent_workspaces: vec![non_ephemeral_broken.clone()],
            ..WorkspacePreference::default()
        });
        assert_eq!(kept.workspace, Some(non_ephemeral_broken));
        assert!(changed_kept); // dropped non-existent recent entry, kept active workspace for explicit recovery UI

        let _ = fs::remove_dir_all(&base);
    }
}
