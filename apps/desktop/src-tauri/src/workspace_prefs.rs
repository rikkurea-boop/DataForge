use crate::{
    call_sidecar, spawn_ipc, Bridge, DesktopDiagnostic, ProjectLibraryItem, ProjectLibraryResult,
    RecentWorkspaceItem, RecentWorkspacesResult, WorkspaceResult,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{Manager, State};
use tauri_plugin_dialog::DialogExt;
use uuid::Uuid;

pub(super) const PROJECT_STATUS_READY: &str = "ready";
pub(super) const PROJECT_STATUS_NEEDS_RECONNECT: &str = "needs_reconnect";
pub(super) const PROJECT_STATUS_INVALID: &str = "invalid";
pub(super) const PROJECT_STATUS_MISSING: &str = "missing";
const MAX_DISPLAY_NAME_CHARS: usize = 120;
const MAX_PROJECT_METADATA_BYTES: u64 = 64 * 1024;
const DEFAULT_PROJECTS_DIR_NAME: &str = "DataForgeProjects";

fn default_project_status() -> String {
    PROJECT_STATUS_READY.to_owned()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(super) struct WorkspaceMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) display_name: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(super) struct ProjectLibraryEntry {
    pub(super) id: String,
    pub(super) path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) project_id: Option<String>,
    pub(super) display_name: String,
    pub(super) last_opened_at: String,
    #[serde(default)]
    pub(super) last_opened_ms: u64,
    #[serde(default = "default_project_status")]
    pub(super) status: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct WorkspacePreference {
    pub(super) workspace: Option<PathBuf>,
    #[serde(default)]
    pub(super) recent_workspaces: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) workspace_metadata: BTreeMap<String, WorkspaceMetadata>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) project_library: Vec<ProjectLibraryEntry>,
    #[serde(skip)]
    pub(super) index_degraded: bool,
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
    pub(super) project_id: Option<String>,
    generation: u64,
}

impl WorkspaceIdentity {
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProjectGateError {
    pub(super) code: &'static str,
    pub(super) message: String,
    pub(super) expected_project_id: Option<String>,
    pub(super) actual_project_id: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct WorkspaceSelections {
    generation: u64,
    pub(super) source: Option<SelectedSource>,
    pub(super) dropped_file: Option<PathBuf>,
    pub(super) dropped_files: Vec<PathBuf>,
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
    let canonical = path
        .canonicalize()
        .map_err(|_| DesktopDiagnostic::new("DF003"))?;
    let project_id = read_project_id_from_disk(&canonical);
    Ok(WorkspaceIdentity {
        path: canonical,
        project_id,
        generation: pref.selections.generation,
    })
}

#[cfg(test)]
pub(super) fn current_workspace_generation(pref: &WorkspacePreference) -> u64 {
    pref.selections.generation
}

/// Execution-time fail-closed project target verification (DF-123).
/// Returns structured codes: `project_required`, `project_mismatch`, `stale_session`.
pub(super) fn verify_project_target(
    pref: &WorkspacePreference,
    target_workspace: Option<&Path>,
    expected_project_id: Option<&str>,
    expected_generation: Option<u64>,
    require_target: bool,
) -> Result<Option<String>, ProjectGateError> {
    let actual_gen = pref.selections.generation;
    if let Some(expected_gen) = expected_generation {
        if expected_gen != actual_gen {
            return Err(ProjectGateError {
                code: "stale_session",
                message: format!(
                    "Project session generation changed (expected {expected_gen}, active {actual_gen})."
                ),
                expected_project_id: expected_project_id.map(str::to_owned),
                actual_project_id: None,
            });
        }
    }
    let norm_expected = expected_project_id
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if expected_project_id.is_some() && norm_expected.is_none() {
        return Err(ProjectGateError {
            code: "project_required",
            message: "expected_project_id must not be empty.".to_owned(),
            expected_project_id: None,
            actual_project_id: None,
        });
    }
    let Some(ws_path) = target_workspace.or(pref.workspace.as_deref()) else {
        if require_target || norm_expected.is_some() {
            return Err(ProjectGateError {
                code: "project_required",
                message: "A valid project must be selected before executing this operation."
                    .to_owned(),
                expected_project_id: norm_expected.map(str::to_owned),
                actual_project_id: None,
            });
        }
        return Ok(None);
    };
    if let Err(_diag) = validate_workspace_selection(ws_path) {
        return Err(ProjectGateError {
            code: "project_required",
            message: "Target workspace is missing or invalid.".to_owned(),
            expected_project_id: norm_expected.map(str::to_owned),
            actual_project_id: None,
        });
    }
    let actual_pid = read_project_id_from_disk(ws_path);
    if let Some(expected_pid) = norm_expected {
        if actual_pid.as_deref() != Some(expected_pid) {
            return Err(ProjectGateError {
                code: "project_mismatch",
                message: "Authorized project_id does not match the resolved target workspace."
                    .to_owned(),
                expected_project_id: Some(expected_pid.to_owned()),
                actual_project_id: actual_pid,
            });
        }
    }
    Ok(actual_pid)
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

fn epoch_ms_to_iso_utc(epoch_ms: u64) -> String {
    let total_secs = (epoch_ms / 1000) as i64;
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    // Howard Hinnant civil_from_days (UTC proleptic Gregorian)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if month <= 2 { 1 } else { 0 };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn utc_now_iso_and_ms() -> (String, u64) {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    (epoch_ms_to_iso_utc(ms), ms)
}

fn next_activity_timestamp(pref: &WorkspacePreference) -> (String, u64) {
    let (iso, now_ms) = utc_now_iso_and_ms();
    let max_existing = pref
        .project_library
        .iter()
        .map(|e| e.last_opened_ms)
        .max()
        .unwrap_or(0);
    if now_ms > max_existing {
        (iso, now_ms)
    } else {
        let bumped = max_existing.saturating_add(1);
        (epoch_ms_to_iso_utc(bumped), bumped)
    }
}

fn is_valid_project_id(value: &str) -> bool {
    let len = value.len();
    if !(8..=128).contains(&len) {
        return false;
    }
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

pub(super) fn read_project_id_from_disk(path: &Path) -> Option<String> {
    if validate_workspace_selection(path).is_err() {
        return None;
    }
    let root = path.canonicalize().ok()?;
    let meta_dir = path.join(".dataforge");
    let meta_dir_meta = fs::symlink_metadata(&meta_dir).ok()?;
    if meta_dir_meta.file_type().is_symlink() || !meta_dir_meta.is_dir() {
        return None;
    }
    let meta_file = meta_dir.join("project.json");
    let meta_file_meta = fs::symlink_metadata(&meta_file).ok()?;
    if meta_file_meta.file_type().is_symlink()
        || !meta_file_meta.is_file()
        || meta_file_meta.len() > MAX_PROJECT_METADATA_BYTES
    {
        return None;
    }
    if !meta_file.canonicalize().ok()?.starts_with(&root) {
        return None;
    }
    let mut bytes = Vec::new();
    fs::File::open(&meta_file)
        .ok()?
        .take(MAX_PROJECT_METADATA_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_PROJECT_METADATA_BYTES {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let id = parsed.get("project_id")?.as_str()?;
    is_valid_project_id(id).then(|| id.to_owned())
}

pub(super) fn validate_project_display_name(raw: &str) -> Result<String, DesktopDiagnostic> {
    if raw.chars().any(|ch| ch.is_control()) {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    let trimmed = raw.trim();
    let char_count = trimmed.chars().count();
    if trimmed.is_empty() || char_count > MAX_DISPLAY_NAME_CHARS {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed == "." || trimmed == ".." || trimmed.contains("..") {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    Ok(trimmed.to_owned())
}

fn transliterate_vn_char(ch: char) -> char {
    match ch {
        'à' | 'á' | 'ạ' | 'ả' | 'ã' | 'â' | 'ầ' | 'ấ' | 'ậ' | 'ẩ' | 'ẫ' | 'ă' | 'ằ' | 'ắ' | 'ặ' | 'ẳ' | 'ẵ' => 'a',
        'À' | 'Á' | 'Ạ' | 'Ả' | 'Ã' | 'Â' | 'Ầ' | 'Ấ' | 'Ậ' | 'Ẩ' | 'Ẫ' | 'Ă' | 'Ằ' | 'Ắ' | 'Ặ' | 'Ẳ' | 'Ẵ' => 'a',
        'è' | 'é' | 'ẹ' | 'ẻ' | 'ẽ' | 'ê' | 'ề' | 'ế' | 'ệ' | 'ể' | 'ễ' => 'e',
        'È' | 'É' | 'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ê' | 'Ề' | 'Ế' | 'Ệ' | 'Ể' | 'Ễ' => 'e',
        'ì' | 'í' | 'ị' | 'ỉ' | 'ĩ' | 'Ì' | 'Í' | 'Ị' | 'Ỉ' | 'Ĩ' => 'i',
        'ò' | 'ó' | 'ọ' | 'ỏ' | 'õ' | 'ô' | 'ồ' | 'ố' | 'ộ' | 'ổ' | 'ỗ' | 'ơ' | 'ờ' | 'ớ' | 'ợ' | 'ở' | 'ỡ' => 'o',
        'Ò' | 'Ó' | 'Ọ' | 'Ỏ' | 'Õ' | 'Ô' | 'Ồ' | 'Ố' | 'Ộ' | 'Ổ' | 'Ỗ' | 'Ơ' | 'Ờ' | 'Ớ' | 'Ợ' | 'Ở' | 'Ỡ' => 'o',
        'ù' | 'ú' | 'ụ' | 'ủ' | 'ũ' | 'ư' | 'ừ' | 'ứ' | 'ự' | 'ử' | 'ữ' => 'u',
        'Ù' | 'Ú' | 'Ụ' | 'Ủ' | 'Ũ' | 'Ư' | 'Ừ' | 'Ứ' | 'Ự' | 'Ử' | 'Ữ' => 'u',
        'ỳ' | 'ý' | 'ỵ' | 'ỷ' | 'ỹ' | 'Ỳ' | 'Ý' | 'Ỵ' | 'Ỷ' | 'Ỹ' => 'y',
        'đ' | 'Đ' => 'd',
        other => other,
    }
}

pub(super) fn folder_slug_from_name(name: &str) -> String {
    let mut out = String::new();
    let mut last_dash = true;
    for raw_ch in name.chars() {
        let ch = transliterate_vn_char(raw_ch).to_ascii_lowercase();
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_dash = false;
        } else if !last_dash && (ch.is_whitespace() || ch == '-' || ch == '_' || ch == '–' || ch == '—') {
            out.push('-');
            last_dash = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    let trimmed = out.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        "project".to_owned()
    } else {
        trimmed
    }
}

pub(super) fn prepare_new_project_dir(parent: &Path, name: &str) -> Result<PathBuf, DesktopDiagnostic> {
    let meta = fs::symlink_metadata(parent).map_err(|_| DesktopDiagnostic::new("DF003"))?;
    if !parent.is_absolute() || meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    let base_slug = folder_slug_from_name(name);
    for suffix in 0..1000u32 {
        let candidate_name = if suffix == 0 {
            base_slug.clone()
        } else {
            format!("{base_slug}-{}", suffix + 1)
        };
        let candidate = parent.join(&candidate_name);
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(_) => return Err(DesktopDiagnostic::new("DF002")),
        }
    }
    Err(DesktopDiagnostic::new("DF002"))
}

fn default_projects_root(app: &tauri::AppHandle) -> Result<PathBuf, DesktopDiagnostic> {
    let base = app
        .path()
        .home_dir()
        .or_else(|_| app.path().document_dir())
        .map_err(|_| DesktopDiagnostic::new("DF003"))?;
    let root = base.join(DEFAULT_PROJECTS_DIR_NAME);
    match fs::symlink_metadata(&root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(DesktopDiagnostic::new("DF003"));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            fs::create_dir_all(&root).map_err(|_| DesktopDiagnostic::new("DF002"))?;
        }
        Err(_) => return Err(DesktopDiagnostic::new("DF003")),
    }
    Ok(root)
}

pub(super) fn classify_project_status(path: &Path) -> &'static str {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(_) => return PROJECT_STATUS_NEEDS_RECONNECT,
    };
    if !path.is_absolute() || meta.file_type().is_symlink() || !meta.is_dir() {
        return PROJECT_STATUS_INVALID;
    }
    if validate_workspace_selection(path).is_err() {
        return PROJECT_STATUS_INVALID;
    }
    if has_initialized_workspace_layout(path) {
        return PROJECT_STATUS_READY;
    }
    match fs::read_dir(path) {
        Ok(mut entries) => {
            if entries.next().is_none() {
                PROJECT_STATUS_MISSING
            } else {
                PROJECT_STATUS_INVALID
            }
        }
        Err(_) => PROJECT_STATUS_NEEDS_RECONNECT,
    }
}

fn short_tag_from_id(raw: &str, prefix: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .collect();
    let tail = if cleaned.len() > 6 {
        &cleaned[cleaned.len() - 6..]
    } else {
        cleaned.as_str()
    };
    format!("{prefix}-{tail}")
}

/// Computes privacy-safe disambiguator tags for duplicate display names without exposing filesystem paths.
pub(super) fn compute_disambiguators(entries: &[&ProjectLibraryEntry]) -> BTreeMap<String, String> {
    let mut by_name: HashMap<String, Vec<&ProjectLibraryEntry>> = HashMap::new();
    for entry in entries {
        let key = entry.display_name.trim().to_lowercase();
        by_name.entry(key).or_default().push(*entry);
    }
    let mut result = BTreeMap::new();
    for group in by_name.values() {
        if group.len() < 2 {
            continue;
        }
        let mut counts: HashMap<String, usize> = HashMap::new();
        let candidates: Vec<(String, String)> = group
            .iter()
            .map(|entry| {
                let tag = match entry.project_id.as_deref() {
                    Some(pid) if !pid.trim().is_empty() => short_tag_from_id(pid, "id"),
                    _ => short_tag_from_id(&entry.id, "ref"),
                };
                *counts.entry(tag.clone()).or_insert(0) += 1;
                (entry.id.clone(), tag)
            })
            .collect();
        for (entry_id, tag) in candidates {
            let final_tag = if counts.get(&tag).copied().unwrap_or(0) > 1 {
                let ref_tail = short_tag_from_id(&entry_id, "ref");
                format!("{tag}·{ref_tail}")
            } else {
                tag
            };
            result.insert(entry_id, final_tag);
        }
    }
    result
}

fn upsert_library_entry(pref: &mut WorkspacePreference, workspace: &Path) {
    let id = recent_workspace_id(workspace);
    let (last_opened_at, last_opened_ms) = next_activity_timestamp(pref);
    let meta = pref
        .workspace_metadata
        .get(&workspace.to_string_lossy().into_owned())
        .cloned();
    let disk_project_id = read_project_id_from_disk(workspace);
    let live_status = classify_project_status(workspace).to_owned();
    let fallback_name = workspace_display_name(workspace).unwrap_or_else(|| "workspace".to_owned());

    if let Some(existing) = pref
        .project_library
        .iter_mut()
        .find(|entry| entry.path == workspace || entry.id == id)
    {
        existing.id = id;
        existing.path = workspace.to_path_buf();
        existing.last_opened_at = last_opened_at;
        existing.last_opened_ms = last_opened_ms;
        existing.status = live_status;
        if let Some(pid) = disk_project_id.or_else(|| meta.as_ref().and_then(|m| m.project_id.clone())) {
            existing.project_id = Some(pid);
        }
        if let Some(name) = meta
            .as_ref()
            .and_then(|m| m.display_name.clone())
            .filter(|s| !s.trim().is_empty())
        {
            if existing.display_name.trim().is_empty() {
                existing.display_name = name;
            }
        }
        if existing.display_name.trim().is_empty() {
            existing.display_name = fallback_name;
        }
    } else {
        let display_name = meta
            .as_ref()
            .and_then(|m| m.display_name.clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(fallback_name);
        let project_id = disk_project_id.or_else(|| meta.and_then(|m| m.project_id));
        pref.project_library.push(ProjectLibraryEntry {
            id,
            path: workspace.to_path_buf(),
            project_id,
            display_name,
            last_opened_at,
            last_opened_ms,
            status: live_status,
        });
    }
    sort_project_library(pref);
}

fn sort_project_library(pref: &mut WorkspacePreference) {
    pref.project_library.sort_by(|a, b| {
        b.last_opened_ms
            .cmp(&a.last_opened_ms)
            .then_with(|| b.last_opened_at.cmp(&a.last_opened_at))
            .then_with(|| a.id.cmp(&b.id))
    });
}

fn sync_legacy_entries_into_library(pref: &mut WorkspacePreference) -> bool {
    let mut changed = false;
    let mut seed_paths: Vec<PathBuf> = Vec::new();
    if let Some(cur) = pref.workspace.clone() {
        seed_paths.push(cur);
    }
    for path in &pref.recent_workspaces {
        if !seed_paths.contains(path) {
            seed_paths.push(path.clone());
        }
    }
    let total = seed_paths.len() as u64;
    let (_, now_ms) = utc_now_iso_and_ms();
    for (idx, path) in seed_paths.into_iter().enumerate() {
        if pref.project_library.iter().any(|e| e.path == path) {
            continue;
        }
        let id = recent_workspace_id(&path);
        let meta = pref
            .workspace_metadata
            .get(&path.to_string_lossy().into_owned());
        let display_name = meta
            .and_then(|m| m.display_name.clone())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| workspace_display_name(&path))
            .unwrap_or_else(|| "workspace".to_owned());
        let project_id = read_project_id_from_disk(&path)
            .or_else(|| meta.and_then(|m| m.project_id.clone()));
        let synthetic_ms = now_ms.saturating_sub(idx as u64).max(total.saturating_sub(idx as u64));
        pref.project_library.push(ProjectLibraryEntry {
            id,
            status: classify_project_status(&path).to_owned(),
            last_opened_at: epoch_ms_to_iso_utc(synthetic_ms),
            last_opened_ms: synthetic_ms,
            project_id,
            display_name,
            path,
        });
        changed = true;
    }
    if changed {
        sort_project_library(pref);
    }
    changed
}

pub(super) fn record_recent_workspace(pref: &mut WorkspacePreference, workspace: PathBuf) {
    if pref.workspace.as_ref() != Some(&workspace) {
        clear_workspace_selections(pref);
    }
    pref.recent_workspaces.retain(|entry| entry != &workspace);
    pref.recent_workspaces.insert(0, workspace.clone());
    pref.recent_workspaces.truncate(MAX_RECENT_WORKSPACES);
    upsert_library_entry(pref, &workspace);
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

pub(super) fn record_workspace_metadata(
    pref: &mut WorkspacePreference,
    workspace: &Path,
    project_id: Option<String>,
    display_name: Option<String>,
) {
    let key = workspace.to_string_lossy().into_owned();
    let cleaned_name = display_name
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let cleaned_id = project_id
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    if cleaned_id.is_none() && cleaned_name.is_none() {
        return;
    }
    pref.workspace_metadata.insert(
        key,
        WorkspaceMetadata {
            project_id: cleaned_id.clone(),
            display_name: cleaned_name.clone(),
        },
    );
    if let Some(entry) = pref
        .project_library
        .iter_mut()
        .find(|entry| entry.path == workspace)
    {
        if let Some(pid) = cleaned_id {
            entry.project_id = Some(pid);
        }
        if let Some(name) = cleaned_name {
            entry.display_name = name;
        }
    }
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
    let mut kept_library: Vec<ProjectLibraryEntry> = Vec::with_capacity(pref.project_library.len());
    for entry in &pref.project_library {
        if is_ephemeral_temp_path(&entry.path) && !has_initialized_workspace_layout(&entry.path) {
            continue;
        }
        if !kept_library.iter().any(|existing| existing.path == entry.path) {
            kept_library.push(entry.clone());
        }
    }
    kept_library.sort_by(|a, b| {
        b.last_opened_ms
            .cmp(&a.last_opened_ms)
            .then_with(|| b.last_opened_at.cmp(&a.last_opened_at))
            .then_with(|| a.id.cmp(&b.id))
    });
    let persisted_ws = match pref.workspace.as_ref() {
        Some(ws) if !is_ephemeral_temp_path(ws) || has_initialized_workspace_layout(ws) => {
            Some(ws.clone())
        }
        _ => filtered_recent.first().cloned(),
    };
    let mut kept_metadata = BTreeMap::new();
    for (key, value) in &pref.workspace_metadata {
        let key_path = Path::new(key);
        if is_ephemeral_temp_path(key_path) && !has_initialized_workspace_layout(key_path) {
            continue;
        }
        let is_kept = persisted_ws.as_deref() == Some(key_path)
            || filtered_recent.iter().any(|entry| entry.as_path() == key_path)
            || kept_library.iter().any(|entry| entry.path.as_path() == key_path);
        if is_kept {
            kept_metadata.insert(key.clone(), value.clone());
        }
    }
    WorkspacePreference {
        workspace: persisted_ws,
        recent_workspaces: filtered_recent,
        workspace_metadata: kept_metadata,
        project_library: kept_library,
        index_degraded: false,
        ..WorkspacePreference::default()
    }
}

fn sanitize_loaded_preference(mut pref: WorkspacePreference) -> (WorkspacePreference, bool) {
    let mut changed = sync_legacy_entries_into_library(&mut pref);
    if let Some(current) = pref.workspace.clone() {
        if !pref.recent_workspaces.contains(&current) {
            pref.recent_workspaces.insert(0, current);
            pref.recent_workspaces.truncate(MAX_RECENT_WORKSPACES);
        }
    }
    let prev_recent_len = pref.recent_workspaces.len();
    pref.recent_workspaces.retain(|entry| {
        entry.is_dir() && (!is_ephemeral_temp_path(entry) || has_initialized_workspace_layout(entry))
    });
    if pref.recent_workspaces.len() != prev_recent_len {
        changed = true;
    }
    // Preserve all non-ephemeral entries in project_library, marking detached/offline drives as needs_reconnect.
    let prev_lib_len = pref.project_library.len();
    pref.project_library.retain(|entry| {
        !is_ephemeral_temp_path(&entry.path) || has_initialized_workspace_layout(&entry.path)
    });
    if pref.project_library.len() != prev_lib_len {
        changed = true;
    }
    for entry in &mut pref.project_library {
        let next_status = classify_project_status(&entry.path).to_owned();
        if entry.status != next_status {
            entry.status = next_status;
            changed = true;
        }
        if entry.status == PROJECT_STATUS_READY {
            if let Some(pid) = read_project_id_from_disk(&entry.path) {
                if entry.project_id.as_deref() != Some(pid.as_str()) {
                    entry.project_id = Some(pid);
                    changed = true;
                }
            }
        }
    }
    sort_project_library(&mut pref);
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

fn load_workspace_preference_from(path: &Path) -> WorkspacePreference {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return WorkspacePreference::default();
        }
        Err(_) => {
            return WorkspacePreference {
                index_degraded: true,
                ..WorkspacePreference::default()
            };
        }
    };
    let parsed = match serde_json::from_slice::<WorkspacePreference>(&bytes) {
        Ok(pref) => pref,
        Err(_) => {
            return WorkspacePreference {
                index_degraded: true,
                ..WorkspacePreference::default()
            };
        }
    };
    let (pref, _) = sanitize_loaded_preference(parsed);
    pref
}

pub(super) fn load_workspace_preference(app: &tauri::AppHandle) -> WorkspacePreference {
    let Ok(path) = preference_path(app) else {
        return WorkspacePreference {
            index_degraded: true,
            ..WorkspacePreference::default()
        };
    };
    let pref = load_workspace_preference_from(&path);
    if !pref.index_degraded && path.exists() {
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
            project_id: None,
        });
    };
    validate_workspace_selection(&workspace)?;
    let mut result: WorkspaceResult = call_sidecar(
        app,
        bridge,
        "workspace.check",
        serde_json::json!({ "workspace": workspace }),
    )?;
    if let Some(custom_name) = preferences
        .lock()
        .ok()
        .and_then(|guard| {
            guard
                .project_library
                .iter()
                .find(|entry| entry.path == workspace)
                .map(|entry| entry.display_name.clone())
        })
        .filter(|name| !name.trim().is_empty())
    {
        if let Some(pid) = result.project_id.clone() {
            let _ = update_workspace_preference(app, preferences, |pref| {
                record_workspace_metadata(pref, &workspace, Some(pid), Some(custom_name.clone()));
            });
        }
        result.display_name = Some(custom_name);
    } else {
        if result
            .display_name
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            result.display_name = workspace_display_name(&workspace);
        }
        if let Some(pid) = result.project_id.clone() {
            let name = result.display_name.clone();
            let _ = update_workspace_preference(app, preferences, |pref| {
                record_workspace_metadata(pref, &workspace, Some(pid), name);
            });
        }
    }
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

pub(super) fn build_recent_workspaces_result(pref: &WorkspacePreference) -> RecentWorkspacesResult {
    let active_ws = pref.workspace.as_ref();
    let lib_refs: Vec<&ProjectLibraryEntry> = pref.project_library.iter().collect();
    let disambiguators = compute_disambiguators(&lib_refs);
    let mut items = Vec::new();
    for path in &pref.recent_workspaces {
        if validate_workspace_selection(path).is_err()
            || (is_ephemeral_temp_path(path) && !has_initialized_workspace_layout(path))
        {
            continue;
        }
        let id = recent_workspace_id(path);
        let lib_entry = pref
            .project_library
            .iter()
            .find(|entry| entry.path == *path || entry.id == id);
        let meta = pref
            .workspace_metadata
            .get(&path.to_string_lossy().into_owned());
        let display_name = lib_entry
            .map(|entry| entry.display_name.clone())
            .filter(|name| !name.trim().is_empty())
            .or_else(|| {
                meta.and_then(|entry| entry.display_name.clone())
                    .filter(|name| !name.trim().is_empty())
            })
            .or_else(|| workspace_display_name(path))
            .unwrap_or_else(|| "workspace".to_owned());
        let project_id = lib_entry
            .and_then(|entry| entry.project_id.clone())
            .or_else(|| meta.and_then(|entry| entry.project_id.clone()));
        items.push(RecentWorkspaceItem {
            id: id.clone(),
            display_name,
            active: active_ws.is_some_and(|cur| cur == path),
            project_id,
            last_opened_at: lib_entry.map(|entry| entry.last_opened_at.clone()),
            status: Some(classify_project_status(path).to_owned()),
            disambiguator: disambiguators.get(&id).cloned(),
        });
    }
    RecentWorkspacesResult { workspaces: items }
}

pub(super) fn build_project_library_result(pref: &WorkspacePreference) -> ProjectLibraryResult {
    let active_ws = pref.workspace.as_ref();
    let mut sorted_entries: Vec<&ProjectLibraryEntry> = pref.project_library.iter().collect();
    sorted_entries.sort_by(|a, b| {
        b.last_opened_ms
            .cmp(&a.last_opened_ms)
            .then_with(|| b.last_opened_at.cmp(&a.last_opened_at))
            .then_with(|| a.id.cmp(&b.id))
    });
    let disambiguators = compute_disambiguators(&sorted_entries);
    let projects = sorted_entries
        .into_iter()
        .map(|entry| ProjectLibraryItem {
            id: entry.id.clone(),
            project_id: entry.project_id.clone(),
            display_name: entry.display_name.clone(),
            active: active_ws.is_some_and(|cur| cur == &entry.path),
            last_opened_at: entry.last_opened_at.clone(),
            status: classify_project_status(&entry.path).to_owned(),
            disambiguator: disambiguators.get(&entry.id).cloned(),
        })
        .collect();
    ProjectLibraryResult {
        projects,
        index_degraded: pref.index_degraded,
        suggested_location_label: Some(DEFAULT_PROJECTS_DIR_NAME.to_owned()),
    }
}

pub(super) fn rename_project_library_entry(
    pref: &mut WorkspacePreference,
    id: &str,
    raw_name: &str,
) -> Result<ProjectLibraryItem, DesktopDiagnostic> {
    let validated = validate_project_display_name(raw_name)?;
    let entry_path = {
        let entry = pref
            .project_library
            .iter_mut()
            .find(|entry| entry.id == id)
            .ok_or_else(|| DesktopDiagnostic::new("DF003"))?;
        entry.display_name = validated.clone();
        entry.path.clone()
    };
    let key = entry_path.to_string_lossy().into_owned();
    let existing_meta = pref.workspace_metadata.get(&key).cloned().unwrap_or_default();
    pref.workspace_metadata.insert(
        key,
        WorkspaceMetadata {
            project_id: existing_meta.project_id,
            display_name: Some(validated),
        },
    );
    let library = build_project_library_result(pref);
    library
        .projects
        .into_iter()
        .find(|item| item.id == id)
        .ok_or_else(|| DesktopDiagnostic::new("DF003"))
}

pub(super) fn reconnect_project_library_entry(
    pref: &mut WorkspacePreference,
    id: &str,
    new_path: PathBuf,
    found_project_id: Option<String>,
) -> Result<(), DesktopDiagnostic> {
    let expected_project_id = pref
        .project_library
        .iter()
        .find(|entry| entry.id == id)
        .ok_or_else(|| DesktopDiagnostic::new("DF003"))?
        .project_id
        .clone();
    if let Some(expected_id) = expected_project_id {
        if found_project_id.as_deref() != Some(expected_id.as_str()) {
            return Err(DesktopDiagnostic::new("DF003"));
        }
    }
    let old_entry = pref
        .project_library
        .iter()
        .find(|entry| entry.id == id)
        .cloned()
        .ok_or_else(|| DesktopDiagnostic::new("DF003"))?;
    let new_id = recent_workspace_id(&new_path);
    let (last_opened_at, last_opened_ms) = next_activity_timestamp(pref);
    let live_status = classify_project_status(&new_path).to_owned();
    let preserved_name = old_entry.display_name;
    let resolved_project_id = found_project_id.or(old_entry.project_id);

    // Replace the old entry (and drop any duplicate entry already pointing at new_path).
    pref.project_library
        .retain(|entry| entry.id != id && entry.path != new_path);
    pref.project_library.push(ProjectLibraryEntry {
        id: new_id,
        path: new_path.clone(),
        project_id: resolved_project_id.clone(),
        display_name: preserved_name.clone(),
        last_opened_at,
        last_opened_ms,
        status: live_status,
    });
    sort_project_library(pref);

    pref.workspace_metadata
        .remove(&old_entry.path.to_string_lossy().into_owned());
    pref.workspace_metadata.insert(
        new_path.to_string_lossy().into_owned(),
        WorkspaceMetadata {
            project_id: resolved_project_id,
            display_name: Some(preserved_name),
        },
    );
    pref.recent_workspaces
        .retain(|entry| entry != &old_entry.path && entry != &new_path);
    pref.recent_workspaces.insert(0, new_path.clone());
    pref.recent_workspaces.truncate(MAX_RECENT_WORKSPACES);
    clear_workspace_selections(pref);
    pref.workspace = Some(new_path);
    Ok(())
}

pub(super) fn remove_project_library_entry(
    pref: &mut WorkspacePreference,
    id: &str,
) -> Result<(), DesktopDiagnostic> {
    let idx = pref
        .project_library
        .iter()
        .position(|entry| entry.id == id)
        .ok_or_else(|| DesktopDiagnostic::new("DF003"))?;
    let removed = pref.project_library.remove(idx);
    pref.recent_workspaces.retain(|entry| entry != &removed.path);
    pref.workspace_metadata
        .remove(&removed.path.to_string_lossy().into_owned());
    if pref.workspace.as_ref() == Some(&removed.path) {
        clear_workspace_selections(pref);
        pref.workspace = None;
    }
    Ok(())
}

#[tauri::command]
pub(super) async fn workspace_recent(
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<RecentWorkspacesResult, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        Ok(build_recent_workspaces_result(&guard))
    })
    .await
}

#[tauri::command]
pub(super) async fn project_library_list(
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<ProjectLibraryResult, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        Ok(build_project_library_result(&guard))
    })
    .await
}

#[tauri::command]
pub(super) async fn project_library_open(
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
                .project_library
                .iter()
                .find(|entry| entry.id == id)
                .map(|entry| entry.path.clone())
                .or_else(|| {
                    guard
                        .recent_workspaces
                        .iter()
                        .find(|path| recent_workspace_id(path) == id)
                        .cloned()
                })
        }
        .ok_or_else(|| DesktopDiagnostic::new("DF003"))?;
        validate_workspace_selection(&matched)?;
        let expected_pid = {
            let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
            guard
                .project_library
                .iter()
                .find(|entry| entry.path == matched)
                .and_then(|entry| entry.project_id.clone())
        };
        if let Some(expected) = expected_pid {
            if let Some(actual) = read_project_id_from_disk(&matched) {
                if actual != expected {
                    return Err(DesktopDiagnostic::new("DF003"));
                }
            }
        }
        update_workspace_preference(&app, &prefs, |pref| {
            record_recent_workspace(pref, matched.clone())
        })?;
        let mut result = workspace_check_for(&app, &bridge, &prefs)?;
        if let Some(custom_name) = {
            let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
            guard
                .project_library
                .iter()
                .find(|entry| entry.path == matched)
                .map(|entry| entry.display_name.clone())
        } {
            if !custom_name.trim().is_empty() {
                result.display_name = Some(custom_name);
            }
        }
        Ok(result)
    })
    .await
}

#[tauri::command]
pub(super) async fn project_library_create(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    name: String,
    use_default_location: bool,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let validated_name = validate_project_display_name(&name)?;
    let parent_dir = if use_default_location {
        default_projects_root(&app)?
    } else {
        let (sender, mut receiver) = tauri::async_runtime::channel(1);
        app.dialog()
            .file()
            .set_title("Choose parent folder for the new project")
            .pick_folder(move |selection| {
                let _ = sender.blocking_send(selection);
            });
        let selection = receiver
            .recv()
            .await
            .ok_or_else(|| DesktopDiagnostic::new("DF003"))?;
        match selection {
            Some(path) => path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF003"))?,
            None => {
                return Ok(WorkspaceResult {
                    state: "not_selected".to_owned(),
                    created: None,
                    display_name: None,
                    project_id: None,
                });
            }
        }
    };
    spawn_ipc(move || {
        let new_dir = prepare_new_project_dir(&parent_dir, &validated_name)?;
        let init_result: Result<WorkspaceResult, DesktopDiagnostic> = call_sidecar(
            &app,
            &bridge,
            "workspace.init",
            serde_json::json!({ "workspace": new_dir }),
        );
        let mut result = match init_result {
            Ok(res) => res,
            Err(err) => {
                let _ = fs::remove_dir(&new_dir);
                return Err(err);
            }
        };
        result.display_name = Some(validated_name.clone());
        let meta_project_id = result.project_id.clone();
        update_workspace_preference(&app, &prefs, |pref| {
            record_recent_workspace(pref, new_dir.clone());
            record_workspace_metadata(
                pref,
                &new_dir,
                meta_project_id,
                Some(validated_name),
            );
        })?;
        Ok(result)
    })
    .await
}

pub(super) fn update_workspace_preference_fallible<T>(
    app: &tauri::AppHandle,
    preferences: &Mutex<WorkspacePreference>,
    update: impl FnOnce(&mut WorkspacePreference) -> Result<T, DesktopDiagnostic>,
) -> Result<T, DesktopDiagnostic> {
    let mut guard = preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let mut updated = guard.clone();
    let value = update(&mut updated)?;
    save_workspace_preference(app, &updated)?;
    *guard = updated;
    Ok(value)
}

#[tauri::command]
pub(super) async fn project_library_rename(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    id: String,
    display_name: String,
) -> Result<ProjectLibraryItem, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        update_workspace_preference_fallible(&app, &prefs, |pref| {
            rename_project_library_entry(pref, &id, &display_name)
        })
    })
    .await
}

#[tauri::command]
pub(super) async fn project_library_reconnect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    id: String,
) -> Result<WorkspaceResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title("Locate this DataForge project folder")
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
            None => {
                return Ok(WorkspaceResult {
                    state: "not_selected".to_owned(),
                    created: None,
                    display_name: None,
                    project_id: None,
                });
            }
        };
        validate_workspace_selection(&selected)?;
        let disk_pid = read_project_id_from_disk(&selected);
        update_workspace_preference_fallible(&app, &prefs, |pref| {
            reconnect_project_library_entry(pref, &id, selected.clone(), disk_pid)
        })?;
        workspace_check_for(&app, &bridge, &prefs)
    })
    .await
}

#[tauri::command]
pub(super) async fn project_library_remove(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    id: String,
) -> Result<ProjectLibraryResult, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        update_workspace_preference_fallible(&app, &prefs, |pref| {
            remove_project_library_entry(pref, &id)?;
            Ok(build_project_library_result(pref))
        })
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
                .or_else(|| {
                    guard
                        .project_library
                        .iter()
                        .find(|entry| entry.id == id)
                        .map(|entry| entry.path.clone())
                })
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
        if result
            .display_name
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            result.display_name = workspace_display_name(&workspace);
        }
        let meta_project_id = result.project_id.clone();
        let meta_display_name = result.display_name.clone();
        update_workspace_preference(&app, &prefs, |pref| {
            if pref.workspace.as_ref() == Some(&workspace) {
                record_recent_workspace(pref, workspace.clone());
                record_workspace_metadata(
                    pref,
                    &workspace,
                    meta_project_id,
                    meta_display_name,
                );
            }
        })?;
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
            project_id: None,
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
            project_id: None,
            last_opened_at: None,
            status: Some(PROJECT_STATUS_READY.to_owned()),
            disambiguator: None,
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

    #[test]
    fn workspace_metadata_defaults_for_legacy_prefs_and_prunes_ephemeral_paths() {
        let legacy: WorkspacePreference =
            serde_json::from_str(r#"{"workspace":"/Users/demo/legacy-ws","recentWorkspaces":["/Users/demo/legacy-ws"]}"#).unwrap();
        assert!(legacy.workspace_metadata.is_empty());

        let mut pref = WorkspacePreference::default();
        let real = PathBuf::from("/Users/demo/project-folder");
        let tmp = PathBuf::from("/private/tmp/ephemeral-ws");
        record_recent_workspace(&mut pref, tmp.clone());
        record_workspace_metadata(
            &mut pref,
            &tmp,
            Some("proj-tmp-123".to_owned()),
            Some("Temp".to_owned()),
        );
        record_recent_workspace(&mut pref, real.clone());
        record_workspace_metadata(
            &mut pref,
            &real,
            Some("proj-real-456".to_owned()),
            Some("Independent Display Name".to_owned()),
        );

        let persisted = sanitize_preferences_for_persistence(&pref);
        assert_eq!(persisted.workspace_metadata.len(), 1);
        let entry = persisted
            .workspace_metadata
            .get("/Users/demo/project-folder")
            .unwrap();
        assert_eq!(entry.project_id.as_deref(), Some("proj-real-456"));
        assert_eq!(
            entry.display_name.as_deref(),
            Some("Independent Display Name")
        );

        let encoded = serde_json::to_string(&persisted).unwrap();
        let decoded: WorkspacePreference = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.workspace_metadata, persisted.workspace_metadata);

        let sidecar_result: WorkspaceResult = serde_json::from_str(
            r#"{"state":"valid","created":false,"display_name":"My Label","project_id":"proj-real-456"}"#,
        )
        .unwrap();
        assert_eq!(sidecar_result.display_name.as_deref(), Some("My Label"));
        assert_eq!(sidecar_result.project_id.as_deref(), Some("proj-real-456"));
    }

    fn init_fake_workspace(dir: &Path, project_id: &str) {
        fs::create_dir_all(dir.join("state")).unwrap();
        fs::create_dir_all(dir.join("artifacts")).unwrap();
        fs::create_dir_all(dir.join(".dataforge")).unwrap();
        fs::write(dir.join("state").join("dataforge.sqlite"), b"sqlite").unwrap();
        fs::write(
            dir.join(".dataforge").join("project.json"),
            serde_json::json!({
                "schema_version": 1,
                "project_id": project_id,
                "display_name": dir.file_name().unwrap().to_string_lossy(),
                "origin": "created"
            })
            .to_string(),
        )
        .unwrap();
    }

    #[test]
    fn df122_project_library_persists_more_than_six_projects_and_finds_first_after_reload() {
        let base = std::env::temp_dir().join(format!("df122-lib-{}", Uuid::new_v4()));
        fs::create_dir_all(&base).unwrap();
        let pref_path = base.join("desktop-preferences.json");
        let mut pref = WorkspacePreference::default();

        let mut dirs = Vec::new();
        for i in 1..=9 {
            let ws = base.join(format!("proj-{i}"));
            init_fake_workspace(&ws, &format!("proj_id_{i:08}"));
            record_recent_workspace(&mut pref, ws.clone());
            record_workspace_metadata(
                &mut pref,
                &ws,
                Some(format!("proj_id_{i:08}")),
                Some(if i == 1 {
                    "Dịch giao diện EN–VI".to_owned()
                } else {
                    format!("Dự án số {i}")
                }),
            );
            dirs.push(ws);
        }

        // Recent shortcut remains capped at 6 while full library keeps all 9 projects.
        assert_eq!(pref.recent_workspaces.len(), MAX_RECENT_WORKSPACES);
        assert_eq!(pref.project_library.len(), 9);

        save_workspace_preference_at(&pref_path, &pref).unwrap();
        let reloaded = load_workspace_preference_from(&pref_path);
        assert!(!reloaded.index_degraded);
        assert_eq!(reloaded.project_library.len(), 9);

        let result = build_project_library_result(&reloaded);
        assert_eq!(result.projects.len(), 9);
        assert_eq!(result.projects[0].display_name, "Dự án số 9");
        assert!(result.projects[0].active);
        let first = result
            .projects
            .iter()
            .find(|p| p.project_id.as_deref() == Some("proj_id_00000001"))
            .expect("project #1 must survive reload");
        assert_eq!(first.display_name, "Dịch giao diện EN–VI");
        assert_eq!(first.status, PROJECT_STATUS_READY);

        // No raw filesystem path ever appears on the wire.
        let wire = serde_json::to_string(&result).unwrap();
        assert!(!wire.contains(&base.to_string_lossy().into_owned()));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn df122_duplicate_names_get_distinct_privacy_safe_disambiguators() {
        let base = std::env::temp_dir().join(format!("df122-dup-{}", Uuid::new_v4()));
        let ws_a = base.join("secret-alpha-user").join("my-ws");
        let ws_b = base.join("secret-beta-user").join("my-ws");
        let ws_c = base.join("unique").join("other");
        init_fake_workspace(&ws_a, "proj_alpha_111111");
        init_fake_workspace(&ws_b, "proj_beta_222222");
        init_fake_workspace(&ws_c, "proj_unique_333333");

        let mut pref = WorkspacePreference::default();
        for (ws, name) in [(&ws_a, "Dịch truyện"), (&ws_b, "Dịch truyện"), (&ws_c, "Khác")] {
            record_recent_workspace(&mut pref, ws.clone());
            record_workspace_metadata(&mut pref, ws, None, Some(name.to_owned()));
        }

        let result = build_project_library_result(&pref);
        let dups: Vec<&ProjectLibraryItem> = result
            .projects
            .iter()
            .filter(|p| p.display_name == "Dịch truyện")
            .collect();
        assert_eq!(dups.len(), 2);
        let d0 = dups[0].disambiguator.as_deref().expect("must have disambiguator");
        let d1 = dups[1].disambiguator.as_deref().expect("must have disambiguator");
        assert_ne!(d0, d1);
        let unique = result.projects.iter().find(|p| p.display_name == "Khác").unwrap();
        assert!(unique.disambiguator.is_none());

        let wire = serde_json::to_string(&result).unwrap();
        assert!(!wire.contains("secret-alpha-user"));
        assert!(!wire.contains("secret-beta-user"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn df122_detached_drive_preserved_reconnect_checks_project_id_and_remove_preserves_disk() {
        let base = std::env::temp_dir().join(format!("df122-rec-{}", Uuid::new_v4()));
        fs::create_dir_all(&base).unwrap();
        let moved_ws = base.join("moved-project");
        let imposter_ws = base.join("imposter-project");
        init_fake_workspace(&moved_ws, "proj_real_999999");
        init_fake_workspace(&imposter_ws, "proj_other_888888");
        let sentinel_file = moved_ws.join("artifacts").join("keep-me.txt");
        fs::write(&sentinel_file, b"important user data").unwrap();

        // Simulate a non-ephemeral detached drive path that no longer exists on disk.
        let offline_path = PathBuf::from("/Volumes/ExternalDrive/MyProject");
        let offline_id = recent_workspace_id(&offline_path);
        let mut pref = WorkspacePreference {
            workspace: Some(offline_path.clone()),
            recent_workspaces: vec![offline_path.clone()],
            project_library: vec![ProjectLibraryEntry {
                id: offline_id.clone(),
                path: offline_path.clone(),
                project_id: Some("proj_real_999999".to_owned()),
                display_name: "Dự án ổ ngoài".to_owned(),
                last_opened_at: "2026-12-01T00:00:00Z".to_owned(),
                last_opened_ms: 1_000,
                status: PROJECT_STATUS_READY.to_owned(),
            }],
            ..WorkspacePreference::default()
        };

        // Reload preserves the offline project with status needs_reconnect (never silently dropped!).
        let (reloaded, changed) = sanitize_loaded_preference(pref.clone());
        assert!(changed);
        assert_eq!(reloaded.project_library.len(), 1);
        assert_eq!(reloaded.project_library[0].status, PROJECT_STATUS_NEEDS_RECONNECT);
        assert_eq!(reloaded.project_library[0].display_name, "Dự án ổ ngoài");

        // Reconnect refuses a different folder with mismatched project_id!
        pref = reloaded;
        let mismatch = reconnect_project_library_entry(
            &mut pref,
            &offline_id,
            imposter_ws.clone(),
            read_project_id_from_disk(&imposter_ws),
        );
        assert_eq!(mismatch.unwrap_err().code, "DF003");
        assert_eq!(pref.project_library[0].path, offline_path);

        // Reconnect refuses a folder missing project_id when original entry had one.
        let no_id_ws = base.join("no-id");
        fs::create_dir_all(no_id_ws.join("state")).unwrap();
        fs::create_dir_all(no_id_ws.join("artifacts")).unwrap();
        fs::write(no_id_ws.join("state").join("dataforge.sqlite"), b"s").unwrap();
        let missing_id = reconnect_project_library_entry(
            &mut pref,
            &offline_id,
            no_id_ws.clone(),
            read_project_id_from_disk(&no_id_ws),
        );
        assert_eq!(missing_id.unwrap_err().code, "DF003");

        // Reconnect succeeds when project_id matches exactly, preserving independent display name.
        reconnect_project_library_entry(
            &mut pref,
            &offline_id,
            moved_ws.clone(),
            read_project_id_from_disk(&moved_ws),
        )
        .unwrap();
        assert_eq!(pref.workspace, Some(moved_ws.clone()));
        let new_id = recent_workspace_id(&moved_ws);
        assert_eq!(pref.project_library[0].id, new_id);
        assert_eq!(pref.project_library[0].display_name, "Dự án ổ ngoài");
        assert_eq!(pref.project_library[0].status, PROJECT_STATUS_READY);

        // Rename updates display name independently of folder name and rejects path separators.
        assert_eq!(
            rename_project_library_entry(&mut pref, &new_id, "bad/name").unwrap_err().code,
            "DF618"
        );
        let renamed = rename_project_library_entry(&mut pref, &new_id, "Tên tiếng Việt mới").unwrap();
        assert_eq!(renamed.display_name, "Tên tiếng Việt mới");
        assert!(moved_ws.exists(), "rename must not rename folder on disk");

        // Remove-from-library deletes ONLY the index entry, NEVER files on disk.
        remove_project_library_entry(&mut pref, &new_id).unwrap();
        assert!(pref.project_library.is_empty());
        assert!(pref.workspace.is_none());
        assert!(sentinel_file.is_file());
        assert_eq!(fs::read(&sentinel_file).unwrap(), b"important user data");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn df122_corrupt_index_sets_degraded_flag_and_slug_handles_vietnamese() {
        let base = std::env::temp_dir().join(format!("df122-corrupt-{}", Uuid::new_v4()));
        fs::create_dir_all(&base).unwrap();
        let corrupt = base.join("desktop-preferences.json");
        fs::write(&corrupt, b"{not valid json!!!").unwrap();

        let loaded = load_workspace_preference_from(&corrupt);
        assert!(loaded.index_degraded);
        assert!(loaded.project_library.is_empty());
        let res = build_project_library_result(&loaded);
        assert!(res.index_degraded);

        let missing = base.join("does-not-exist.json");
        let fresh = load_workspace_preference_from(&missing);
        assert!(!fresh.index_degraded);

        assert_eq!(folder_slug_from_name("Dịch giao diện EN–VI"), "dich-giao-dien-en-vi");
        assert_eq!(folder_slug_from_name("Đọc truyện tiếng Việt!"), "doc-truyen-tieng-viet");
        assert_eq!(folder_slug_from_name("!!!"), "project");

        // prepare_new_project_dir creates non-colliding sibling folders safely.
        let p1 = prepare_new_project_dir(&base, "Dịch truyện").unwrap();
        let p2 = prepare_new_project_dir(&base, "Dịch truyện").unwrap();
        assert_ne!(p1, p2);
        assert!(p1.ends_with("dich-truyen"));
        assert!(p2.ends_with("dich-truyen-2"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn df123_verify_project_target_enforces_required_mismatch_and_stale_session() {
        let base = std::env::temp_dir().join(format!("df123-gate-{}", Uuid::new_v4()));
        let dir_a = base.join("proj-a");
        let dir_b = base.join("proj-b");
        init_fake_workspace(&dir_a, "proj-alpha-11111111");
        init_fake_workspace(&dir_b, "proj-beta-22222222");

        let mut pref = WorkspacePreference::default();
        // No workspace selected -> project_required.
        let err = verify_project_target(&pref, None, Some("proj-alpha-11111111"), None, true)
            .unwrap_err();
        assert_eq!(err.code, "project_required");

        // Empty expected_project_id -> project_required.
        pref.workspace = Some(dir_a.clone());
        let err = verify_project_target(&pref, None, Some("   "), None, true).unwrap_err();
        assert_eq!(err.code, "project_required");

        // Valid match succeeds and resolves project_id.
        let id_a = workspace_identity(&pref).unwrap();
        assert_eq!(id_a.project_id.as_deref(), Some("proj-alpha-11111111"));
        let verified = verify_project_target(
            &pref,
            None,
            Some("proj-alpha-11111111"),
            Some(id_a.generation()),
            true,
        )
        .unwrap();
        assert_eq!(verified.as_deref(), Some("proj-alpha-11111111"));

        // Mismatched project_id (target B while authorized for A) -> project_mismatch.
        let err = verify_project_target(
            &pref,
            Some(&dir_b),
            Some("proj-alpha-11111111"),
            Some(id_a.generation()),
            true,
        )
        .unwrap_err();
        assert_eq!(err.code, "project_mismatch");
        assert_eq!(err.expected_project_id.as_deref(), Some("proj-alpha-11111111"));
        assert_eq!(err.actual_project_id.as_deref(), Some("proj-beta-22222222"));

        // Switching A -> B -> A bumps generation monotonically; old A token is stale_session!
        clear_workspace_selections(&mut pref);
        pref.workspace = Some(dir_b);
        clear_workspace_selections(&mut pref);
        pref.workspace = Some(dir_a);
        let err = verify_project_target(
            &pref,
            None,
            Some("proj-alpha-11111111"),
            Some(id_a.generation()),
            true,
        )
        .unwrap_err();
        assert_eq!(err.code, "stale_session");

        let _ = fs::remove_dir_all(&base);
    }
}
