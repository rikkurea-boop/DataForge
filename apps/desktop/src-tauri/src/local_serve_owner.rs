//! Cross-platform production Local Serving owner, loopback OpenAI-compatible HTTP gateway,
//! native profile clipboard export, and tool-calling probe for DataForge v1.1.0.

use super::{spawn_ipc, DesktopDiagnostic, ManagedChild, WorkspacePreference};
use secrecy::{ExposeSecret, SecretString};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tauri::{ipc::Channel, Manager, State};
use uuid::Uuid;
use zeroize::Zeroizing;

const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
const MAX_HTTP_HEAD_BYTES: usize = 16 * 1024;
const MAX_HTTP_REQUEST_BYTES: usize = 256 * 1024;
const MAX_HTTP_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
const MAX_CHAT_MESSAGES: usize = 64;
const MAX_PROMPT_BYTES: usize = 64 * 1024;
const MAX_STREAM_DELTA_BYTES: usize = 64 * 1024;
const MAX_STREAM_TOTAL_BYTES: usize = 256 * 1024;
const MAX_HTTP_HEADERS: usize = 64;
const DEFAULT_CTX_TOKENS: u32 = 2048;
const MIN_CTX_TOKENS: u32 = 256;
const MAX_CTX_TOKENS: u32 = 8192;
const WORKER_LOAD_TIMEOUT: Duration = Duration::from_secs(60);
const WORKER_IO_TIMEOUT: Duration = Duration::from_secs(60);
const WORKER_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const WORKER_STDERR_DRAIN_WAIT: Duration = Duration::from_millis(250);
const MAX_WORKER_STDERR_TAIL_BYTES: usize = 8 * 1024;
const MAX_WORKER_DIAG_DETAIL_CHARS: usize = 240;
const HTTP_CLIENT_TIMEOUT: Duration = Duration::from_secs(10);
const TURN_CANCEL_WAIT: Duration = Duration::from_secs(5);
const GATEWAY_POOL_WORKERS: usize = 4;

fn diag(code: &'static str, detail: &str) -> DesktopDiagnostic {
    let mut d = DesktopDiagnostic::new(code);
    if !detail.is_empty() {
        d.summary = format!("{}: {}", d.summary, detail);
    }
    d
}

fn validate_hex64(value: &str) -> Result<(), DesktopDiagnostic> {
    let ok = value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && value.bytes().any(|b| b != b'0');
    if ok {
        Ok(())
    } else {
        Err(diag("DF618", "expected non-zero 64-char lowercase hex digest"))
    }
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn validate_relative_gguf_path(rel: &str) -> Result<(), DesktopDiagnostic> {
    if rel.is_empty()
        || rel.len() > 240
        || rel.starts_with('-')
        || rel.contains('\0')
        || !rel.to_ascii_lowercase().ends_with(".gguf")
    {
        return Err(diag("DF103", "invalid gguf filename"));
    }
    let path = Path::new(rel);
    let mut count = 0usize;
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                count += 1;
                if seg.to_string_lossy().contains('\\') {
                    return Err(diag("DF103", "invalid gguf path separator"));
                }
            }
            _ => return Err(diag("DF103", "path traversal not permitted")),
        }
    }
    if count != 1 {
        return Err(diag("DF103", "gguf must sit directly under snapshot directory"));
    }
    Ok(())
}

fn verify_gguf_file(path: &Path, expected_size: u64, expected_sha256: Option<&str>) -> Result<String, DesktopDiagnostic> {
    let meta = fs::symlink_metadata(path).map_err(|_| diag("DF476", "gguf artifact missing"))?;
    if is_link(&meta) || !meta.is_file() {
        return Err(diag("DF106", "gguf artifact must be a regular non-symlink file"));
    }
    if meta.len() != expected_size || expected_size < 24 {
        return Err(diag("DF106", "gguf artifact size mismatch"));
    }
    let mut file = File::open(path).map_err(|_| diag("DF476", "unable to open gguf artifact"))?;
    let mut header = [0u8; 24];
    file.read_exact(&mut header)
        .map_err(|_| diag("DF106", "unable to read gguf header"))?;
    if &header[..4] != b"GGUF" {
        return Err(diag("DF106", "invalid GGUF magic header"));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap_or([0; 4]));
    let tensor_count = u64::from_le_bytes(header[8..16].try_into().unwrap_or([0; 8]));
    let kv_count = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if !(2..=3).contains(&version) || tensor_count == 0 || kv_count == 0 {
        return Err(diag("DF106", "unsupported or empty GGUF structure"));
    }
    let mut hasher = Sha256::new();
    hasher.update(header);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|_| diag("DF106", "failed reading gguf for digest check"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = format!("{:x}", hasher.finalize());
    if expected_sha256.is_some_and(|sha| !ct_eq(actual.as_bytes(), sha.as_bytes())) {
        return Err(diag("DF106", "gguf sha256 verification failed"));
    }
    Ok(actual)
}

#[derive(Clone, Debug)]
struct VerifiedModelArtifact {
    snapshot_id: String,
    model_id: String,
    gguf_path: PathBuf,
}

fn is_link(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return true; // FILE_ATTRIBUTE_REPARSE_POINT
        }
    }
    meta.file_type().is_symlink()
}

fn ensure_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| !is_link(&m) && m.is_dir())
        .unwrap_or(false)
}

fn resolve_verified_gguf(
    workspace: &Path,
    snapshot_id: &str,
) -> Result<VerifiedModelArtifact, DesktopDiagnostic> {
    validate_hex64(snapshot_id)?;
    let studio = workspace.join("studio");
    let hf = studio.join("hf");
    let models_dir = hf.join("models");
    if !ensure_real_dir(&studio) || !ensure_real_dir(&hf) || !ensure_real_dir(&models_dir) {
        return Err(diag("DF102", "workspace studio hf models directory missing"));
    }
    resolve_manifest_gguf(&models_dir, snapshot_id)
}

fn resolve_manifest_gguf(models_dir: &Path, snapshot_id: &str) -> Result<VerifiedModelArtifact, DesktopDiagnostic> {
    let entries = fs::read_dir(models_dir)
        .map_err(|_| diag("DF102", "unable to enumerate workspace hf models"))?;

    let mut matched: Option<VerifiedModelArtifact> = None;
    for entry in entries.flatten() {
        let dir_path = entry.path();
        if !ensure_real_dir(&dir_path) {
            continue;
        }
        let Some(dir_name) = dir_path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let manifest_path = dir_path.join("manifest.json");
        let Ok(m_meta) = fs::symlink_metadata(&manifest_path) else {
            continue;
        };
        if is_link(&m_meta)
            || !m_meta.is_file()
            || m_meta.len() > MAX_MANIFEST_BYTES
        {
            continue;
        }
        let Ok(manifest_bytes) = fs::read(&manifest_path) else {
            continue;
        };
        let mut hasher = Sha256::new();
        hasher.update(dir_name.as_bytes());
        hasher.update(b"\0");
        hasher.update(&manifest_bytes);
        let check_id = format!("{:x}", hasher.finalize());
        if !ct_eq(check_id.as_bytes(), snapshot_id.as_bytes()) {
            continue;
        }

        let raw: Value = serde_json::from_slice(&manifest_bytes)
            .map_err(|_| diag("DF475", "invalid model snapshot manifest JSON"))?;
        if raw.get("kind").and_then(Value::as_str) != Some("model") {
            return Err(diag("DF103", "snapshot kind is not model"));
        }
        let files = raw
            .get("files")
            .and_then(Value::as_array)
            .ok_or_else(|| diag("DF475", "manifest missing files array"))?;
        if files.len() != 1 {
            return Err(diag("DF103", "only single-file GGUF snapshots are supported"));
        }
        let file_entry = &files[0];
        let rel_path = file_entry
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| diag("DF475", "manifest file missing path"))?;
        let expected_size = file_entry
            .get("size")
            .and_then(Value::as_u64)
            .ok_or_else(|| diag("DF475", "manifest file missing size"))?;
        let expected_sha = file_entry
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| diag("DF475", "manifest file missing sha256"))?;

        validate_relative_gguf_path(rel_path)?;
        validate_hex64(expected_sha)?;
        let gguf_path = dir_path.join(rel_path);
        verify_gguf_file(&gguf_path, expected_size, Some(expected_sha))?;

        matched = Some(VerifiedModelArtifact {
            snapshot_id: snapshot_id.to_owned(),
            model_id: format!("df-{}", expected_sha),
            gguf_path,
        });
        break;
    }

    matched.ok_or_else(|| diag("DF476", "verified GGUF snapshot not found in workspace"))
}

fn real_path(path: &Path) -> bool {
    path.is_absolute()
        && !path.components().any(|c| c == Component::ParentDir)
        && path.ancestors().all(|p| fs::symlink_metadata(p).is_ok_and(|m| !is_link(&m)))
}

fn store_json(path: &Path) -> Option<Value> {
    if !real_path(path) || !path.is_file() || path.metadata().ok()?.len() > MAX_MANIFEST_BYTES {
        return None;
    }
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn global_models_dir(home: &Path) -> PathBuf {
    if let Some(path) = std::env::var_os("DATAFORGE_MODEL_STORE_DIR").filter(|s| !s.is_empty()) {
        return path.into();
    }
    let settings = home.join(".dataforge");
    if let Some(config) = store_json(&settings.join("model_store_config.json")) {
        if let Some(path) = config["directory"].as_str() {
            return path.into();
        }
    }
    #[cfg(windows)]
    return std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("AppData/Local"))
        .join("DataForge/models");
    #[cfg(not(windows))]
    settings.join("models")
}

// Only registered roots are searched. No renderer path participates in resolution.
fn external_candidate(
    path: &Path,
    id: &str,
    depth: usize,
    budget: &mut usize,
) -> Option<PathBuf> {
    if *budget == 0 || !real_path(path) {
        return None;
    }
    if path.is_file() {
        if !path.extension()?.to_str()?.eq_ignore_ascii_case("gguf") {
            return None;
        }
        let key = format!("external\0{}", path.to_str()?);
        return (format!("{:x}", Sha256::digest(key.as_bytes())) == id).then(|| path.to_owned());
    }
    if depth > 5 {
        return None;
    }
    for entry in fs::read_dir(path).ok()?.flatten() {
        if *budget == 0 {
            break;
        }
        *budget -= 1;
        if matches!(entry.file_name().to_str(), Some(".secrets" | ".staging" | ".locks" | ".git")) {
            continue;
        }
        let Ok(kind) = entry.file_type() else { continue };
        if !kind.is_dir() && !(kind.is_file() && entry.file_name().to_string_lossy().to_ascii_lowercase().ends_with(".gguf")) {
            continue;
        }
        if let Some(found) = external_candidate(&entry.path(), id, depth + 1, budget) {
            return Some(found);
        }
    }
    None
}

fn resolve_external(registry: &Path, id: &str) -> Result<VerifiedModelArtifact, DesktopDiagnostic> {
    let doc = store_json(registry).unwrap_or(Value::Null);
    let mut budget = 20_000;
    for root in doc["paths"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        if let Some(path) = external_candidate(Path::new(root), id, 0, &mut budget) {
            let canonical = path.canonicalize().map_err(|_| diag("DF476", "missing external model"))?;
            if !real_path(&path) || !real_path(&canonical) || !canonical.is_file() {
                return Err(diag("DF106", "unsafe external model path"));
            }
            let size = canonical.metadata().map_err(|_| diag("DF476", "missing model"))?.len();
            let sha = verify_gguf_file(&canonical, size, None)?;
            // Hashing large files can take time. Reject a retargeted path before launch.
            if !real_path(&path) || path.canonicalize().ok().as_ref() != Some(&canonical) {
                return Err(diag("DF106", "external model path changed"));
            }
            return Ok(VerifiedModelArtifact {
                snapshot_id: id.to_owned(),
                model_id: format!("df-{sha}"),
                gguf_path: canonical,
            });
        }
    }
    Err(diag("DF476", "model is not registered"))
}

fn resolve_local_model(workspace: &Path, id: &str) -> Result<VerifiedModelArtifact, DesktopDiagnostic> {
    validate_hex64(id)?;
    let workspace_result = resolve_verified_gguf(workspace, id);
    // Only absent stores or unknown IDs may fall through. Preserve integrity errors.
    if !matches!(&workspace_result, Err(e) if matches!(e.code.as_str(), "DF102" | "DF476")) {
        return workspace_result;
    }
    let Some(home) = super::live_ipc::default_home_dir() else {
        return workspace_result;
    };
    let global = global_models_dir(&home);
    if real_path(&global) {
        match resolve_manifest_gguf(&global, id) {
            Err(e) if matches!(e.code.as_str(), "DF102" | "DF476") => {}
            result => return result,
        }
    }
    resolve_external(&home.join(".dataforge/model_registry.json"), id)
}

fn expected_runtime_filename() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ValidatedRuntimeBinary {
    path: PathBuf,
    sha256: String,
}

fn hash_file_sha256(path: &Path) -> Result<String, DesktopDiagnostic> {
    let mut file = File::open(path)
        .map_err(|_| diag("DF620", "unable to open runtime binary for digest check"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|_| diag("DF620", "failed reading runtime binary for digest check"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn validate_runtime_binary_with_digest(
    path: &Path,
    expected_sha256: Option<&str>,
) -> Result<ValidatedRuntimeBinary, DesktopDiagnostic> {
    let expected_name = expected_runtime_filename();
    let name_matches = path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|name| {
            if cfg!(windows) {
                name.eq_ignore_ascii_case(expected_name)
            } else {
                name == expected_name
            }
        });
    if !name_matches {
        return Err(diag("DF620", "runtime executable name mismatch"));
    }
    let meta = fs::symlink_metadata(path).map_err(|_| diag("DF620", "runtime binary absent"))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(diag("DF620", "runtime binary must be a regular non-symlink file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(diag("DF620", "runtime binary lacks execute permission"));
        }
    }
    let observed = hash_file_sha256(path)?;
    if let Some(expected) = expected_sha256 {
        validate_hex64(expected)
            .map_err(|_| diag("DF620", "invalid pinned runtime binary sha256"))?;
        if !ct_eq(observed.as_bytes(), expected.as_bytes()) {
            return Err(diag("DF620", "runtime binary sha256 mismatch"));
        }
    }
    Ok(ValidatedRuntimeBinary {
        path: path.to_path_buf(),
        sha256: observed,
    })
}

#[derive(Debug)]
enum RuntimeLookupError {
    Missing,
    Invalid(DesktopDiagnostic),
}

fn resolve_runtime_binary_from_pinned(
    resource_dir: Option<&Path>,
    exe_dir: Option<&Path>,
    env_override: Option<&Path>,
    expected_sha256: Option<&str>,
) -> Result<ValidatedRuntimeBinary, RuntimeLookupError> {
    let filename = expected_runtime_filename();
    if let Some(res) = resource_dir {
        let pack = res.join("dataforge-local-runtime");
        if ensure_real_dir(&pack) {
            let candidate = pack.join(filename);
            if candidate.symlink_metadata().is_ok() {
                return validate_runtime_binary_with_digest(&candidate, expected_sha256)
                    .map_err(RuntimeLookupError::Invalid);
            }
        }
    }
    if let Some(ed) = exe_dir {
        let pack = ed.join("dataforge-local-runtime");
        if ensure_real_dir(&pack) {
            let candidate = pack.join(filename);
            if candidate.symlink_metadata().is_ok() {
                return validate_runtime_binary_with_digest(&candidate, expected_sha256)
                    .map_err(RuntimeLookupError::Invalid);
            }
        }
    }
    if let Some(override_path) = env_override {
        if !override_path.as_os_str().is_empty() {
            if matches!(override_path.symlink_metadata(), Err(err) if err.kind() == std::io::ErrorKind::NotFound) {
                return Err(RuntimeLookupError::Missing);
            }
            return validate_runtime_binary_with_digest(override_path, expected_sha256)
                .map_err(RuntimeLookupError::Invalid);
        }
    }
    Err(RuntimeLookupError::Missing)
}

fn resolve_runtime_fallback(
    user_root: Option<&Path>,
    system_dirs: &[&Path],
    pinned_sha: Option<&str>,
) -> Result<ValidatedRuntimeBinary, DesktopDiagnostic> {
    let filename = expected_runtime_filename();
    if let Some(root) = user_root.filter(|root| root.is_absolute()) {
        let dir = root.join(if cfg!(windows) { "DataForge" } else { ".dataforge" }).join("runtime");
        let candidate = dir.join(filename);
        if ensure_real_dir(&dir) && candidate.symlink_metadata().is_ok() {
            return validate_runtime_binary_with_digest(&candidate, pinned_sha);
        }
    }
    // Only the fixed system locations may follow links (e.g. Homebrew's Cellar).
    for dir in system_dirs {
        if let Ok(canonical) = fs::canonicalize(dir.join(filename)) {
            return validate_runtime_binary_with_digest(&canonical, pinned_sha);
        }
    }
    Err(diag("DF620", "local llama-server runtime binary not found"))
}

fn resolve_runtime_binary(app: &tauri::AppHandle) -> Result<ValidatedRuntimeBinary, DesktopDiagnostic> {
    let res = app.path().resource_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let env_bin = std::env::var_os("DATAFORGE_LOCAL_RUNTIME_BIN").map(PathBuf::from);
    let pinned_sha = std::env::var("DATAFORGE_LOCAL_RUNTIME_SHA256")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    match resolve_runtime_binary_from_pinned(
        res.as_deref(), exe_dir.as_deref(), env_bin.as_deref(), pinned_sha.as_deref(),
    ) {
        Ok(binary) => return Ok(binary),
        Err(RuntimeLookupError::Invalid(error)) => return Err(error),
        Err(RuntimeLookupError::Missing) => {}
    }
    #[cfg(windows)]
    let user_root = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let user_root = app.path().home_dir().ok();
    #[cfg(unix)]
    let system_dirs = [Path::new("/opt/homebrew/bin"), Path::new("/usr/local/bin"), Path::new("/usr/bin")];
    #[cfg(not(unix))]
    let system_dirs = [];
    resolve_runtime_fallback(user_root.as_deref(), &system_dirs, pinned_sha.as_deref())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ProcessMemory {
    pss_bytes: Option<u64>,
    rss_bytes: Option<u64>,
    peak_rss_bytes: Option<u64>,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_kib_field(contents: &str, prefix: &str) -> Option<u64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            let trimmed = rest.trim_start();
            let digits = trimmed
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or("");
            if !digits.is_empty() {
                if let Ok(kib) = digits.parse::<u64>() {
                    return kib.checked_mul(1024);
                }
            }
        }
    }
    None
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_proc_memory_texts(smaps_rollup: Option<&str>, status: Option<&str>) -> ProcessMemory {
    let pss_bytes = smaps_rollup.and_then(|s| parse_kib_field(s, "Pss:"));
    let rss_bytes = status.and_then(|s| parse_kib_field(s, "VmRSS:"));
    ProcessMemory {
        pss_bytes,
        rss_bytes,
        peak_rss_bytes: status.and_then(|s| parse_kib_field(s, "VmHWM:")),
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_ps_rss_kib(output: &str) -> Option<u64> {
    let trimmed = output.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()?.checked_mul(1024)
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn parse_windows_working_set_bytes(output: &str) -> Option<u64> {
    let trimmed = output.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn run_bounded_pid_query(mut cmd: Command, timeout: Duration) -> Option<String> {
    const MAX_QUERY_STDOUT_BYTES: u64 = 4096;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    if !status.success() {
        return None;
    }
    let stdout = child.stdout.take()?;
    let mut buf = Vec::new();
    stdout.take(MAX_QUERY_STDOUT_BYTES).read_to_end(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn read_process_memory(pid: u32) -> ProcessMemory {
    if pid == 0 {
        return ProcessMemory::default();
    }
    #[cfg(target_os = "linux")]
    {
        let smaps = fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).ok();
        let status = fs::read_to_string(format!("/proc/{pid}/status")).ok();
        parse_proc_memory_texts(smaps.as_deref(), status.as_deref())
    }
    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("ps");
        cmd.args(["-o", "rss=", "-p", &pid.to_string()]);
        let rss_bytes = run_bounded_pid_query(cmd, Duration::from_millis(500))
            .and_then(|out| parse_ps_rss_kib(&out));
        ProcessMemory {
            pss_bytes: None,
            rss_bytes,
            peak_rss_bytes: None,
        }
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &format!("(Get-Process -Id {pid} -ErrorAction Stop).WorkingSet64"),
        ])
        .creation_flags(0x0800_0000);
        let rss_bytes = run_bounded_pid_query(cmd, Duration::from_millis(1000))
            .and_then(|out| parse_windows_working_set_bytes(&out));
        ProcessMemory {
            pss_bytes: None,
            rss_bytes,
            peak_rss_bytes: None,
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        ProcessMemory::default()
    }
}

fn build_worker_command(
    exe: &Path,
    model_path: &Path,
    port: u16,
    ctx_tokens: u32,
    alias: &str,
    worker_key: &SecretString,
) -> Result<Command, DesktopDiagnostic> {
    let exe_dir = exe
        .parent()
        .ok_or_else(|| diag("DF620", "runtime executable lacks parent directory"))?;
    let mut cmd = Command::new(exe);
    cmd.current_dir(exe_dir)
        .env_clear()
        .env("LLAMA_API_KEY", worker_key.expose_secret())
        .env("LLAMA_ARG_ALIAS", alias)
        .args(["--host", "127.0.0.1", "--port"])
        .arg(port.to_string())
        .args([
            "--offline",
            "--no-webui",
            "--no-slots",
            "--no-mmproj",
            "--parallel",
            "1",
        ])
        .arg("--ctx-size")
        .arg(ctx_tokens.to_string())
        .arg("--model")
        .arg(model_path);

    #[cfg(target_os = "linux")]
    {
        cmd.env("LD_LIBRARY_PATH", exe_dir);
    }
    #[cfg(target_os = "macos")]
    {
        cmd.env("DYLD_LIBRARY_PATH", exe_dir)
            .env("DYLD_FALLBACK_LIBRARY_PATH", exe_dir);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        if let Some(root) = std::env::var_os("SystemRoot") {
            let sys32 = Path::new(&root).join("System32");
            let path_val = format!("{};{}", exe_dir.display(), sys32.display());
            cmd.env("SystemRoot", root).env("PATH", path_val);
        } else {
            cmd.env("PATH", exe_dir);
        }
        if let Some(windir) = std::env::var_os("WINDIR") {
            cmd.env("WINDIR", windir);
        }
        cmd.creation_flags(0x0800_0000 | windows_sys::Win32::System::Threading::CREATE_SUSPENDED);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    Ok(cmd)
}

#[derive(Default)]
struct StderrTailState {
    bytes: Vec<u8>,
    done: bool,
}

struct StderrTailCapture {
    state: Arc<(Mutex<StderrTailState>, Condvar)>,
}

impl StderrTailCapture {
    fn start<R: Read + Send + 'static>(mut reader: R, max_bytes: usize) -> Self {
        let state = Arc::new((Mutex::new(StderrTailState::default()), Condvar::new()));
        let shared = Arc::clone(&state);
        let spawned = thread::Builder::new()
            .name("dataforge-worker-stderr".to_owned())
            .spawn(move || {
                let mut chunk = [0u8; 4096];
                loop {
                    match reader.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            let (lock, _) = &*shared;
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            let data = &chunk[..n];
                            if max_bytes == 0 {
                                continue;
                            }
                            if data.len() >= max_bytes {
                                guard.bytes.clear();
                                guard.bytes.extend_from_slice(&data[data.len() - max_bytes..]);
                            } else {
                                let overflow =
                                    (guard.bytes.len() + data.len()).saturating_sub(max_bytes);
                                if overflow > 0 {
                                    guard.bytes.drain(..overflow);
                                }
                                guard.bytes.extend_from_slice(data);
                            }
                        }
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
                let (lock, cvar) = &*shared;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                guard.done = true;
                cvar.notify_all();
            });
        if spawned.is_err() {
            let (lock, cvar) = &*state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.done = true;
            cvar.notify_all();
        }
        Self { state }
    }

    fn read_lossy_bounded(&self, wait: Duration) -> String {
        let deadline = Instant::now() + wait;
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.done {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, timeout) = cvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
            if timeout.timed_out() {
                break;
            }
        }
        String::from_utf8_lossy(&guard.bytes).into_owned()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerStartupFailureKind {
    ChatTemplateError,
    OutOfMemory,
    IncompatibleModel,
    Unknown,
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + n.len();
        let left_ok = idx == 0 || !h[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == h.len() || !h[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn classify_worker_startup_error(stderr: &str) -> (WorkerStartupFailureKind, &'static str) {
    let lower = stderr.to_ascii_lowercase();
    if lower.contains("target_lang") {
        return (
            WorkerStartupFailureKind::ChatTemplateError,
            "chat_template_error: model chat template requires target_lang; template was not auto-changed",
        );
    }
    const TEMPLATE_PATTERNS: &[&str] = &[
        "chat template",
        "chat_template",
        "apply_chat_template",
        "jinja",
        "minja",
        "template error",
        "failed to parse template",
        "failed to format prompt",
        "unknown template",
        "undefined variable",
    ];
    if TEMPLATE_PATTERNS.iter().any(|p| lower.contains(p)) {
        return (
            WorkerStartupFailureKind::ChatTemplateError,
            "chat_template_error: model chat template failed to parse or render; template was not auto-changed",
        );
    }
    const OOM_PATTERNS: &[&str] = &[
        "out of memory",
        "failed to allocate",
        "cannot allocate memory",
        "insufficient memory",
        "bad_alloc",
        "ggml_backend_buffer_alloc",
        "not enough memory",
        "mmap failed",
    ];
    if OOM_PATTERNS.iter().any(|p| lower.contains(p)) || contains_ascii_word(&lower, "oom") {
        return (
            WorkerStartupFailureKind::OutOfMemory,
            "out_of_memory: insufficient RAM/VRAM to load the model; try a smaller quantization or lower context size",
        );
    }
    const INCOMPATIBLE_PATTERNS: &[&str] = &[
        "invalid gguf",
        "not a gguf",
        "corrupt",
        "truncated",
        "unexpected eof",
        "failed to load model",
        "unknown model architecture",
        "unsupported architecture",
        "wrong magic",
        "invalid magic",
        "magic mismatch",
        "version mismatch",
        "invalid tensor",
        "unsupported tensor",
        "unknown tensor type",
        "gguf_init_from_file",
        "model file is invalid",
    ];
    if INCOMPATIBLE_PATTERNS.iter().any(|p| lower.contains(p)) {
        return (
            WorkerStartupFailureKind::IncompatibleModel,
            "incompatible_model: model file appears corrupt, truncated, or uses an unsupported GGUF format/architecture",
        );
    }
    (
        WorkerStartupFailureKind::Unknown,
        "startup_failed: see redacted stderr detail",
    )
}

fn strip_ansi_and_control(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            i += 2;
            while i < bytes.len() {
                let b = bytes[i];
                i += 1;
                if (0x40..=0x7e).contains(&b) {
                    break;
                }
            }
            out.push(' ');
            continue;
        }
        let ch = input[i..].chars().next().unwrap_or('\0');
        let step = ch.len_utf8();
        if ch.is_control() {
            out.push(' ');
        } else {
            out.push(ch);
        }
        i += step;
    }
    out
}

fn is_path_delim(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\'' | '"' | '(' | ')' | '[' | ']' | '=' | ':' | ',' | ';' | '<' | '>')
}

fn is_token_end(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\'' | '"' | ')' | ']' | ',' | ';' | '>')
}

fn starts_with_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

fn is_known_unix_root(s: &str) -> bool {
    const ROOTS: &[&str] = &[
        "/Users/", "/home/", "/root/", "/tmp/", "/var/", "/opt/", "/etc/", "/private/", "/Volumes/",
    ];
    ROOTS.iter().any(|r| starts_with_ci(s, r))
}

fn is_ipv4_addr(token: &str) -> bool {
    let parts: Vec<&str> = token.split('.').collect();
    parts.len() == 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.len() <= 3 && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u8>().is_ok())
}

fn is_ipv6_addr(token: &str) -> bool {
    let core = token.split('%').next().unwrap_or(token);
    let colons = core.bytes().filter(|&b| b == b':').count();
    if colons < 2 {
        return false;
    }
    let has_double = core.contains("::");
    if !has_double && colons < 3 {
        return false;
    }
    core.split(':').all(|seg| {
        seg.is_empty()
            || (seg.len() <= 4 && seg.bytes().all(|b| b.is_ascii_hexdigit()))
            || is_ipv4_addr(seg)
    })
}

fn is_email_addr(token: &str) -> bool {
    let Some((local, domain)) = token.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && !domain.is_empty()
        && !domain.contains('@')
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && local
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
        && domain
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
}

fn has_secret_token_prefix(token: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "sk-",
        "hf_",
        "ghp_",
        "github_pat_",
        "AIza",
        "df_worker_",
        "xoxb-",
        "xoxp-",
        "AKIA",
    ];
    PREFIXES.iter().any(|prefix| {
        token.len() > prefix.len()
            && token.starts_with(prefix)
            && token[prefix.len()..]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    })
}

fn is_secret_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "api_key"
            | "apikey"
            | "llama_api_key"
            | "hf_token"
            | "token"
            | "access_token"
            | "refresh_token"
            | "secret"
            | "client_secret"
            | "password"
            | "passwd"
            | "authorization"
            | "user"
            | "username"
            | "home"
    )
}

fn redact_worker_stderr(raw: &str, worker_key: Option<&SecretString>) -> String {
    let mut text = strip_ansi_and_control(raw);
    if let Some(key) = worker_key {
        let secret = key.expose_secret();
        if !secret.is_empty() {
            text = text.replace(secret, "[REDACTED_SECRET]");
        }
    }

    // Pass 1: URLs, quoted/unquoted OS paths, and auth key/value pairs.
    let mut pass1 = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut prev_char: Option<char> = None;
    while i < text.len() {
        let rest = &text[i..];
        let boundary = prev_char.map_or(true, is_path_delim);

        // URLs: http://, https://, ws://, wss://
        if boundary
            && (starts_with_ci(rest, "http://")
                || starts_with_ci(rest, "https://")
                || starts_with_ci(rest, "ws://")
                || starts_with_ci(rest, "wss://"))
        {
            let len = rest.find(is_token_end).unwrap_or(rest.len());
            pass1.push_str("[REDACTED_URL]");
            i += len;
            prev_char = Some(']');
            continue;
        }

        // Quoted paths that may contain spaces (e.g. '/Users/alice/My Models/model.gguf').
        if (rest.starts_with('\'') || rest.starts_with('"')) && rest.len() > 2 {
            let quote = rest.as_bytes()[0] as char;
            let inner = &rest[1..];
            let looks_windows_path = inner.len() >= 3
                && inner.as_bytes()[0].is_ascii_alphabetic()
                && inner.as_bytes()[1] == b':'
                && matches!(inner.as_bytes()[2], b'\\' | b'/');
            let looks_unc_path = inner.starts_with("\\\\");
            if is_known_unix_root(inner) || looks_windows_path || looks_unc_path {
                if let Some(close_rel) = inner.find(quote) {
                    pass1.push(quote);
                    pass1.push_str("[REDACTED_PATH]");
                    pass1.push(quote);
                    i += 1 + close_rel + 1;
                    prev_char = Some(quote);
                    continue;
                }
            }
        }

        // Unquoted Windows drive paths or UNC paths.
        if boundary
            && ((rest.len() >= 3
                && rest.as_bytes()[0].is_ascii_alphabetic()
                && rest.as_bytes()[1] == b':'
                && matches!(rest.as_bytes()[2], b'\\' | b'/'))
                || rest.starts_with("\\\\"))
        {
            let len = rest.find(is_token_end).unwrap_or(rest.len());
            pass1.push_str("[REDACTED_PATH]");
            i += len;
            prev_char = Some(']');
            continue;
        }

        // Unquoted absolute Unix paths.
        if boundary && rest.starts_with('/') {
            let len = rest.find(is_token_end).unwrap_or(rest.len());
            let candidate = &rest[..len];
            let slash_count = candidate.bytes().filter(|&b| b == b'/').count();
            if is_known_unix_root(candidate) || slash_count >= 2 {
                pass1.push_str("[REDACTED_PATH]");
                i += len;
                prev_char = Some(']');
                continue;
            }
        }

        // Key-value secrets/usernames (e.g. api_key=..., Authorization: Bearer ..., user=...).
        if boundary && rest.as_bytes()[0].is_ascii_alphabetic() {
            let key_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                .count();
            let key = &rest[..key_len];
            let after_key = &rest[key_len..];
            if is_secret_key(key)
                && (after_key.starts_with('=') || after_key.starts_with(':'))
            {
                let mut val_off = key_len + 1;
                while val_off < rest.len() && rest.as_bytes()[val_off] == b' ' {
                    val_off += 1;
                }
                let val_rest = &rest[val_off..];
                let consume = if val_rest.starts_with('\'') || val_rest.starts_with('"') {
                    let q = val_rest.as_bytes()[0] as char;
                    val_rest[1..].find(q).map(|p| p + 2).unwrap_or(val_rest.len())
                } else if key.eq_ignore_ascii_case("authorization")
                    && (starts_with_ci(val_rest, "bearer ") || starts_with_ci(val_rest, "basic "))
                {
                    let scheme_len = if starts_with_ci(val_rest, "bearer ") { 7 } else { 6 };
                    let tok_len = val_rest[scheme_len..]
                        .find(is_token_end)
                        .unwrap_or(val_rest.len() - scheme_len);
                    scheme_len + tok_len
                } else {
                    val_rest.find(is_token_end).unwrap_or(val_rest.len())
                };
                pass1.push_str(key);
                pass1.push_str("=[REDACTED]");
                i += val_off + consume;
                prev_char = Some(']');
                continue;
            }
            if (key.eq_ignore_ascii_case("bearer") || key.eq_ignore_ascii_case("basic"))
                && after_key.starts_with(' ')
            {
                let mut val_off = key_len;
                while val_off < rest.len() && rest.as_bytes()[val_off] == b' ' {
                    val_off += 1;
                }
                let tok_len = rest[val_off..]
                    .find(is_token_end)
                    .unwrap_or(rest.len() - val_off);
                if tok_len > 0 {
                    pass1.push_str(key);
                    pass1.push_str(" [REDACTED_SECRET]");
                    i += val_off + tok_len;
                    prev_char = Some(']');
                    continue;
                }
            }
        }

        let ch = rest.chars().next().unwrap_or(' ');
        pass1.push(ch);
        i += ch.len_utf8();
        prev_char = Some(ch);
    }

    // Pass 2: token prefixes, emails, and IPv4/IPv6 addresses (including key=value forms).
    fn redact_word_value(raw_word: &str) -> String {
        let trim_lead = |c: char| matches!(c, '\'' | '"' | '(' | '[' | '<');
        let trim_trail = |c: char| matches!(c, '\'' | '"' | ')' | ']' | '>' | ',' | ';' | ':' | '.');
        let lead_len = raw_word.bytes().take_while(|b| trim_lead(*b as char)).count();
        let after_lead = &raw_word[lead_len..];
        let trimmed = after_lead.trim_end_matches(trim_trail);
        let trail_len = after_lead.len() - trimmed.len();
        let lead = &raw_word[..lead_len];
        let trail = &after_lead[trimmed.len()..];

        let (host_part, port_suffix) = if let Some((h, p)) = trimmed.rsplit_once(':') {
            if is_ipv4_addr(h) && !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) {
                (h, &trimmed[h.len()..])
            } else {
                (trimmed, "")
            }
        } else {
            (trimmed, "")
        };

        if has_secret_token_prefix(trimmed) {
            format!("{lead}[REDACTED_TOKEN]{trail}")
        } else if is_email_addr(trimmed) {
            format!("{lead}[REDACTED_EMAIL]{trail}")
        } else if is_ipv4_addr(host_part) {
            format!("{lead}[REDACTED_IP]{port_suffix}{trail}")
        } else if is_ipv6_addr(trimmed) {
            if lead.ends_with('[') && trail.starts_with(']') {
                format!("{}[REDACTED_IP]{}", &lead[..lead.len() - 1], &trail[1..])
            } else {
                format!("{lead}[REDACTED_IP]{trail}")
            }
        } else if trail_len > 0 && is_ipv6_addr(after_lead) {
            format!("{lead}[REDACTED_IP]")
        } else {
            raw_word.to_owned()
        }
    }

    let mut words = Vec::new();
    for raw_word in pass1.split_whitespace() {
        if let Some((prefix, value)) = raw_word.split_once('=') {
            if !prefix.is_empty() && value != "[REDACTED]" {
                words.push(format!("{prefix}={}", redact_word_value(value)));
                continue;
            }
        }
        words.push(redact_word_value(raw_word));
    }

    let joined = words.join(" ");
    if joined.chars().count() <= MAX_WORKER_DIAG_DETAIL_CHARS {
        joined
    } else {
        let mut truncated: String = joined.chars().take(MAX_WORKER_DIAG_DETAIL_CHARS).collect();
        truncated.push_str("...");
        truncated
    }
}

fn format_worker_exit_diagnostic(
    stderr_tail: &str,
    worker_key: Option<&SecretString>,
) -> DesktopDiagnostic {
    let trimmed = stderr_tail.trim();
    if trimmed.is_empty() {
        return diag("DF624", "llama-server exited before becoming ready");
    }
    let (_kind, hint) = classify_worker_startup_error(trimmed);
    let detail = redact_worker_stderr(trimmed, worker_key);
    if detail.is_empty() {
        diag(
            "DF624",
            &format!("llama-server exited before becoming ready [{hint}]"),
        )
    } else {
        diag(
            "DF624",
            &format!("llama-server exited before becoming ready [{hint}; detail={detail}]"),
        )
    }
}

#[derive(Debug)]
struct HttpHead {
    status_or_request: String,
    headers: HashMap<String, String>,
    content_length: Option<usize>,
    chunked: bool,
}

fn read_http_head(
    stream: &mut TcpStream,
    timeout: Duration,
    max_bytes: usize,
) -> Result<(HttpHead, Vec<u8>), DesktopDiagnostic> {
    let deadline = Instant::now() + timeout;
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let split = loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(diag("DF626", "HTTP header read timed out"));
        };
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|_| diag("DF625", "failed setting read timeout"))?;
        let n = match stream.read(&mut chunk) {
            Ok(0) => return Err(diag("DF625", "HTTP stream closed before headers")),
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) => {
                return Err(diag("DF626", "HTTP header read timed out"));
            }
            Err(_) => return Err(diag("DF625", "HTTP header read error")),
        };
        if buf.len() + n > max_bytes {
            return Err(diag("DF618", "HTTP headers exceed size limit"));
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };

    let head_str =
        std::str::from_utf8(&buf[..split]).map_err(|_| diag("DF627", "non-UTF8 HTTP headers"))?;
    let leftover = buf[split + 4..].to_vec();
    let mut lines = head_str.split("\r\n");
    let status_or_request = lines
        .next()
        .ok_or_else(|| diag("DF627", "missing HTTP start line"))?
        .to_owned();

    let mut headers = HashMap::new();
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut count = 0usize;
    for line in lines {
        count += 1;
        if count > MAX_HTTP_HEADERS {
            return Err(diag("DF618", "too many HTTP headers"));
        }
        let (k, v) = line
            .split_once(':')
            .ok_or_else(|| diag("DF627", "malformed HTTP header line"))?;
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().to_owned();
        if key == "content-length" {
            let parsed = val
                .parse::<usize>()
                .map_err(|_| diag("DF618", "invalid content-length"))?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(diag("DF618", "conflicting content-length headers"));
                }
            }
            content_length = Some(parsed);
        } else if key == "transfer-encoding" {
            if val.eq_ignore_ascii_case("chunked") {
                chunked = true;
            } else {
                return Err(diag("DF618", "unsupported transfer-encoding"));
            }
        }
        headers.insert(key, val);
    }
    if chunked && content_length.is_some() {
        return Err(diag("DF618", "conflicting framing headers"));
    }
    Ok((
        HttpHead {
            status_or_request,
            headers,
            content_length,
            chunked,
        },
        leftover,
    ))
}

fn parse_status_code(status_line: &str) -> Result<u16, DesktopDiagnostic> {
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().unwrap_or("");
    if !proto.starts_with("HTTP/1.") {
        return Err(diag("DF627", "invalid upstream HTTP protocol"));
    }
    parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| diag("DF627", "missing upstream HTTP status code"))
}

struct ChunkedDecoder<R: BufRead> {
    inner: R,
    remaining_in_chunk: usize,
    done: bool,
}

impl<R: BufRead> ChunkedDecoder<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            remaining_in_chunk: 0,
            done: false,
        }
    }
}

impl<R: BufRead> Read for ChunkedDecoder<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.done || out.is_empty() {
            return Ok(0);
        }
        while self.remaining_in_chunk == 0 {
            let mut size_line = String::new();
            let n = self.inner.read_line(&mut size_line)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated chunk header",
                ));
            }
            let size_hex = size_line
                .trim_end_matches(['\r', '\n'])
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let size = usize::from_str_radix(size_hex, 16).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size")
            })?;
            if size == 0 {
                loop {
                    let mut trailer = String::new();
                    let t = self.inner.read_line(&mut trailer)?;
                    if t == 0 || trailer == "\r\n" || trailer == "\n" {
                        break;
                    }
                }
                self.done = true;
                return Ok(0);
            }
            self.remaining_in_chunk = size;
        }
        let to_read = out.len().min(self.remaining_in_chunk);
        let n = self.inner.read(&mut out[..to_read])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated chunk body",
            ));
        }
        self.remaining_in_chunk -= n;
        if self.remaining_in_chunk == 0 {
            let mut crlf = [0u8; 2];
            self.inner.read_exact(&mut crlf)?;
            if &crlf != b"\r\n" {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing chunk CRLF terminator",
                ));
            }
        }
        Ok(n)
    }
}

enum BodyReader {
    ContentLimited(io::Take<io::Chain<io::Cursor<Vec<u8>>, TcpStream>>),
    Chunked(ChunkedDecoder<BufReader<io::Chain<io::Cursor<Vec<u8>>, TcpStream>>>),
    RawEof(io::Chain<io::Cursor<Vec<u8>>, TcpStream>),
}

impl BodyReader {
    fn from_head(head: &HttpHead, leftover: Vec<u8>, stream: TcpStream) -> Self {
        let chained = io::Cursor::new(leftover).chain(stream);
        if let Some(len) = head.content_length {
            Self::ContentLimited(chained.take(len as u64))
        } else if head.chunked {
            Self::Chunked(ChunkedDecoder::new(BufReader::new(chained)))
        } else {
            Self::RawEof(chained)
        }
    }
}

impl Read for BodyReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::ContentLimited(r) => r.read(buf),
            Self::Chunked(r) => r.read(buf),
            Self::RawEof(r) => r.read(buf),
        }
    }
}

fn read_bounded_body(
    head: &HttpHead,
    leftover: Vec<u8>,
    stream: TcpStream,
    max_bytes: usize,
) -> Result<Vec<u8>, DesktopDiagnostic> {
    if let Some(len) = head.content_length {
        if len > max_bytes {
            return Err(diag("DF618", "HTTP body exceeds maximum limit"));
        }
    }
    let mut reader = BodyReader::from_head(head, leftover, stream);
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) => {
                return Err(diag("DF626", "HTTP body read timed out"));
            }
            Err(_) => return Err(diag("DF625", "HTTP body read failed")),
        };
        if out.len() + n > max_bytes {
            return Err(diag("DF618", "HTTP body exceeds maximum limit"));
        }
        out.extend_from_slice(&buf[..n]);
    }
    if let Some(expected) = head.content_length {
        if out.len() != expected {
            return Err(diag("DF625", "incomplete HTTP body"));
        }
    }
    Ok(out)
}

fn worker_probe_ready(
    endpoint: SocketAddr,
    worker_key: &SecretString,
    alias: &str,
    telemetry: &mut RuntimeTelemetrySnapshot,
) -> Result<bool, DesktopDiagnostic> {
    let Ok(mut stream) = TcpStream::connect_timeout(&endpoint, WORKER_PROBE_TIMEOUT) else {
        return Ok(false);
    };
    let _ = stream.set_write_timeout(Some(WORKER_PROBE_TIMEOUT));
    let req = format!(
        "GET /v1/models HTTP/1.1\r\nHost: {endpoint}\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n",
        worker_key.expose_secret()
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return Ok(false);
    }
    let Ok((head, leftover)) = read_http_head(&mut stream, WORKER_PROBE_TIMEOUT, MAX_HTTP_HEAD_BYTES) else {
        return Ok(false);
    };
    let status = parse_status_code(&head.status_or_request)?;
    if status == 503 {
        return Ok(false);
    }
    if status != 200 {
        return Err(diag("DF627", "unexpected worker /v1/models status"));
    }
    let body = read_bounded_body(&head, leftover, stream, MAX_HTTP_RESPONSE_BYTES)?;
    let parsed: Value = serde_json::from_slice(&body)
        .map_err(|_| diag("DF627", "invalid worker /v1/models JSON"))?;
    let model = matching_model(&parsed, alias)
        .ok_or_else(|| diag("DF627", "worker /v1/models alias mismatch"))?;
    telemetry.observe_headers(&head.headers);
    telemetry.observe(model);
    Ok(true)
}

fn matching_model<'a>(parsed: &'a Value, alias: &str) -> Option<&'a Value> {
    let matches = |key: &str, fields: &[&str]| {
        parsed.get(key)?.as_array()?.iter().find(|item| {
            fields.iter().any(|field| item.get(*field).and_then(Value::as_str) == Some(alias))
        })
    };
    matches("data", &["id"]).or_else(|| matches("models", &["name", "model"]))
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeTelemetrySnapshot {
    pub backend_requested: String,
    pub backend_actual: String,
    pub kv_cache_dtype_requested: String,
    pub kv_cache_dtype_actual: String,
    pub gpu_layers_requested: Option<u32>,
    pub gpu_layers_actual: Option<u32>,
    pub context_requested: Option<u32>,
    pub context_actual: Option<u32>,
    pub chat_template_source: String,
    pub ttft_ms: Option<f64>,
    pub prefill_tok_per_s: Option<f64>,
    pub decode_tok_per_s: Option<f64>,
    pub peak_rss_mb: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    pub free_vram_mb: Option<f64>,
    pub memory_status: String,
    pub backend_fallback_detected: bool,
    pub kv_cache_fallback_detected: bool,
    pub fallback_reason: Option<String>,
}

impl RuntimeTelemetrySnapshot {
    fn launch(cmd: &Command) -> Self {
        let arg = |key: &str| {
            let mut args = cmd.get_args();
            args.find(|a| *a == key)?;
            args.next()?.to_str().map(str::to_ascii_lowercase)
        };
        let kv = match (arg("--cache-type-k"), arg("--cache-type-v")) {
            (Some(k), Some(v)) if k == v => k,
            (None, None) => "auto".into(),
            _ => "unknown".into(), // A mixed cache has no single dtype.
        };
        Self {
            backend_requested: arg("--backend").unwrap_or_else(|| "auto".into()),
            backend_actual: "unknown".into(),
            kv_cache_dtype_requested: kv,
            kv_cache_dtype_actual: "unknown".into(),
            gpu_layers_requested: arg("--gpu-layers").and_then(|n| n.parse().ok()),
            gpu_layers_actual: None,
            context_requested: arg("--ctx-size").and_then(|n| n.parse().ok()),
            context_actual: None,
            chat_template_source: "unknown".into(),
            ttft_ms: None,
            prefill_tok_per_s: None,
            decode_tok_per_s: None,
            peak_rss_mb: None,
            peak_vram_mb: None,
            free_vram_mb: None,
            memory_status: "unavailable".into(),
            backend_fallback_detected: false,
            kv_cache_fallback_detected: false,
            fallback_reason: None,
        }
    }

    fn sample(&mut self, mem: ProcessMemory) {
        if let Some(bytes) = mem.peak_rss_bytes.or(mem.rss_bytes) {
            let mb = bytes as f64 / 1048576.0;
            self.peak_rss_mb = Some(self.peak_rss_mb.map_or(mb, |old| old.max(mb)));
        }
    }

    fn observe_headers(&mut self, headers: &HashMap<String, String>) {
        self.observe(&json!({
            "backend": headers.get("x-llama-backend"),
            "kv_cache_dtype": headers.get("x-llama-kv-cache-dtype"),
            "gpu_layers": headers.get("x-llama-gpu-layers"),
            "ctx_size": headers.get("x-llama-ctx-size"),
            "chat_template_source": headers.get("x-llama-chat-template-source"),
        }));
    }

    fn observe(&mut self, chunk: &Value) {
        if let Some(t) = chunk.get("timings") {
            let metric = |key: &str| t.get(key)?.as_f64().filter(|v| v.is_finite() && *v >= 0.0);
            let prefill = metric("prompt_per_second").or_else(|| {
                let ms = metric("prompt_ms").filter(|ms| *ms > 0.0)?;
                Some(metric("prompt_n")? * 1000.0 / ms).filter(|v| v.is_finite())
            });
            self.prefill_tok_per_s = prefill.or(self.prefill_tok_per_s);
            self.decode_tok_per_s = metric("predicted_per_second").or(self.decode_tok_per_s);
        }
        let info = chunk
            .get("model_info")
            .or_else(|| chunk.get("runtime"))
            .or_else(|| chunk.get("meta"))
            .unwrap_or(chunk);
        let label = |key: &str| info.get(key)?.as_str().map(str::to_ascii_lowercase);
        let count = |key: &str| {
            let n = info.get(key)?;
            n.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .or_else(|| n.as_str()?.parse().ok())
        };
        self.gpu_layers_actual = count("gpu_layers")
            .or_else(|| count("n_gpu_layers"))
            .or(self.gpu_layers_actual);
        self.context_actual = count("n_ctx")
            .or_else(|| count("ctx_size"))
            .or(self.context_actual);
        if let Some(source) = label("chat_template_source").filter(|s| {
            matches!(
                s.as_str(),
                "gguf" | "custom" | "default" | "builtin" | "file"
            )
        }) {
            self.chat_template_source = source;
        }
        let backends = ["cpu", "metal", "cuda", "vulkan"];
        let types = ["f16", "f32", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1"];
        if let Some(actual) = label("backend").filter(|s| backends.contains(&s.as_str())) {
            self.backend_actual = actual;
        }
        if let Some(actual) = label("kv_cache_dtype")
            .or_else(|| {
                let k = label("cache_type_k")?;
                (k == label("cache_type_v")?).then_some(k)
            })
            .filter(|s| types.contains(&s.as_str()))
        {
            self.kv_cache_dtype_actual = actual;
        }
        self.backend_fallback_detected = backends.contains(&self.backend_requested.as_str())
            && self.backend_actual != "unknown"
            && self.backend_requested != self.backend_actual;
        self.kv_cache_fallback_detected = types.contains(&self.kv_cache_dtype_requested.as_str())
            && self.kv_cache_dtype_actual != "unknown"
            && self.kv_cache_dtype_requested != self.kv_cache_dtype_actual;
        self.fallback_reason = match (
            self.backend_fallback_detected,
            self.kv_cache_fallback_detected,
        ) {
            (true, true) => Some("Backend and KV cache differ from launch settings".into()),
            (true, false) => Some("Backend differs from launch settings".into()),
            (false, true) => Some("KV cache differs from launch settings".into()),
            _ => None,
        };
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServeStatusSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_telemetry: Option<RuntimeTelemetrySnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_binary_sha256: Option<String>,
    pub runtime_available: bool,
    pub loaded: bool,
    pub owner_epoch: u64,
    pub listener_epoch: Option<u64>,
    pub snapshot_id: Option<String>,
    pub model: Option<String>,
    pub context_tokens: Option<u32>,
    pub resident_bytes: Option<u64>,
    pub pss_bytes: Option<u64>,
    pub rss_bytes: Option<u64>,
    pub vram_bytes: Option<u64>,
    pub http_serving: bool,
    pub http_port: Option<u16>,
    pub active_profiles: usize,
    pub chat_active: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnloadReceipt {
    pub owner_epoch: u64,
    pub ticket: u64,
    pub worker_exited: bool,
    pub port_closed: bool,
    pub invalidated: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CancelReceipt {
    pub owner_epoch: u64,
    pub ticket: u64,
    pub attempt: u64,
    pub cancel_applied: bool,
    pub quiescent: bool,
    pub reader_retired: bool,
    pub drained: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatTurnOutcome {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_telemetry: Option<RuntimeTelemetrySnapshot>,
    pub owner_epoch: u64,
    pub attempt: u64,
    pub completed: bool,
    pub cancelled: bool,
    pub truncated: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListenerSnapshot {
    pub owner_epoch: u64,
    pub ticket: u64,
    pub listener_epoch: u64,
    pub port: u16,
    pub base_url: String,
    pub model: String,
    pub listening: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HttpStopReceipt {
    pub owner_epoch: u64,
    pub ticket: u64,
    pub listener_epoch: Option<u64>,
    pub listener_closed: bool,
    pub port_released: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CopyProfileReceipt {
    pub copied: bool,
    pub profile_id: String,
    pub label: Option<String>,
    pub base_url: String,
    pub model: String,
    pub listener_epoch: u64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RevokeProfileReceipt {
    pub revoked_count: usize,
    pub active_profiles: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolProbeResult {
    pub supported: bool,
    pub model: String,
    pub owner_epoch: u64,
    pub listener_port: Option<u16>,
    pub tool_calls_count: usize,
    pub tool_names: Vec<String>,
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QuitReceipt {
    pub owner_epoch: u64,
    pub ticket: u64,
    pub listener_epoch: Option<u64>,
    pub listener_closed: bool,
    pub port_released: bool,
    pub worker_exited: bool,
    pub owner_retired: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StreamView {
    pub receipt: Option<u64>,
    pub kind: Option<&'static str>,
    pub last_delta: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum ChatStreamEvent {
    Bound {
        epoch: u64,
        attempt: u64,
        binding_id: String,
        turn_id: String,
        model: String,
    },
    Snapshot {
        epoch: u64,
        attempt: u64,
        binding_id: String,
        turn_id: String,
        view: StreamView,
        #[serde(rename = "ui_state")]
        ui_state: &'static str,
    },
    Owner {
        epoch: u64,
        attempt: u64,
        reason: &'static str,
        worker_done: bool,
        drained: bool,
    },
    Revoked {
        epoch: u64,
        attempt: u64,
        binding_id: String,
        turn_id: String,
    },
}

trait ChatSink: Send {
    fn send_event(&self, event: ChatStreamEvent);
}

impl ChatSink for Channel<ChatStreamEvent> {
    fn send_event(&self, event: ChatStreamEvent) {
        let _ = self.send(event);
    }
}

trait ClipboardWriter: Send + Sync {
    fn write_clipboard(&self, content: &str) -> Result<(), DesktopDiagnostic>;
}

struct NativeClipboardWriter;

impl ClipboardWriter for NativeClipboardWriter {
    fn write_clipboard(&self, content: &str) -> Result<(), DesktopDiagnostic> {
        #[cfg(target_os = "macos")]
        {
            return write_stdin_command("pbcopy", &[], content);
        }
        #[cfg(windows)]
        {
            return write_stdin_command("clip.exe", &[], content);
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let has_wayland = std::env::var_os("WAYLAND_DISPLAY")
                .is_some_and(|v| !v.is_empty());
            if has_wayland && write_stdin_command("wl-copy", &[], content).is_ok() {
                return Ok(());
            }
            if write_stdin_command("xclip", &["-selection", "clipboard"], content).is_ok() {
                return Ok(());
            }
            if write_stdin_command("xsel", &["--clipboard", "--input"], content).is_ok() {
                return Ok(());
            }
            Err(diag("DF629", "no supported Linux clipboard utility (wl-copy/xclip/xsel)"))
        }
    }
}

fn write_stdin_command(program: &str, args: &[&str], content: &str) -> Result<(), DesktopDiagnostic> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd
        .spawn()
        .map_err(|_| diag("DF629", "failed spawning native clipboard helper"))?;
    if let Some(mut stdin) = child.stdin.take() {
        if stdin.write_all(content.as_bytes()).is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(diag("DF629", "failed writing profile to clipboard"));
        }
    }
    let status = child
        .wait()
        .map_err(|_| diag("DF629", "failed waiting for native clipboard helper"))?;
    if status.success() {
        Ok(())
    } else {
        Err(diag("DF629", "native clipboard helper rejected input"))
    }
}

struct ActiveWorker {
    fork_origin: Option<(String, String)>,
    telemetry: RuntimeTelemetrySnapshot,
    runtime_binary_sha256: Option<String>,
    child: Option<ManagedChild>,
    pid: u32,
    endpoint: SocketAddr,
    worker_key: SecretString,
    snapshot_id: String,
    model_id: String,
    context_tokens: u32,
}

impl ActiveWorker {
    fn is_alive(&mut self) -> bool {
        let Some(child) = self.child.as_mut() else {
            return true;
        };
        matches!(child.try_wait(), Ok(None))
    }

    fn terminate(&mut self) {
        if let Some(mut child) = self.child.take() {
            child.terminate();
        }
        self.worker_key = SecretString::default();
    }
}

struct ActiveTurnState {
    epoch: u64,
    attempt: u64,
    cancelled: Arc<AtomicBool>,
    upstream: Arc<Mutex<Option<TcpStream>>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
}

impl ActiveTurnState {
    fn trigger_cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.upstream.lock() {
            if let Some(ref stream) = *guard {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
    }
}

struct HttpListenerHandle {
    listener_epoch: u64,
    port: u16,
    stop: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl HttpListenerHandle {
    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let _ = TcpStream::connect_timeout(&addr, Duration::from_millis(250));
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

struct WorkerTarget {
    endpoint: SocketAddr,
    worker_key: SecretString,
    model_id: String,
    owner_epoch: u64,
}

#[derive(Default)]
struct ControllerInner {
    owner_epoch: u64,
    listener_epoch: u64,
    ticket_seq: u64,
    worker: Option<ActiveWorker>,
    http_listener: Option<HttpListenerHandle>,
}

impl ControllerInner {
    fn next_ticket(&mut self) -> u64 {
        self.ticket_seq = self.ticket_seq.saturating_add(1);
        self.ticket_seq
    }
}

pub(crate) struct LocalServeController {
    inner: Arc<Mutex<ControllerInner>>,
    active_keys: Arc<Mutex<HashMap<String, SecretString>>>,
    active_turn: Arc<Mutex<Option<ActiveTurnState>>>,
    inference_gate: Arc<Mutex<()>>,
    clipboard: Arc<dyn ClipboardWriter>,
}

impl Default for LocalServeController {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalServeController {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ControllerInner::default())),
            active_keys: Arc::new(Mutex::new(HashMap::new())),
            active_turn: Arc::new(Mutex::new(None)),
            inference_gate: Arc::new(Mutex::new(())),
            clipboard: Arc::new(NativeClipboardWriter),
        }
    }

    fn clear_active_keys(&self) -> usize {
        let mut keys = self.active_keys.lock().unwrap_or_else(|e| e.into_inner());
        let count = keys.len();
        keys.clear();
        count
    }

    fn cancel_active_turn_and_wait(&self) {
        let existing = self
            .active_turn
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|t| {
                (
                    Arc::clone(&t.cancelled),
                    Arc::clone(&t.upstream),
                    Arc::clone(&t.finished),
                )
            });
        if let Some((cancelled, upstream, finished)) = existing {
            cancelled.store(true, Ordering::SeqCst);
            if let Ok(guard) = upstream.lock() {
                if let Some(ref stream) = *guard {
                    let _ = stream.shutdown(Shutdown::Both);
                }
            }
            let (lock, cvar) = &*finished;
            let deadline = Instant::now() + TURN_CANCEL_WAIT;
            let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                let (g, _) = cvar
                    .wait_timeout(done, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                done = g;
            }
        }
    }

    fn stop_http_handle(&self) -> (Option<u64>, bool) {
        let mut listener = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.http_listener.take()
        };
        self.clear_active_keys();
        if let Some(ref mut handle) = listener {
            let ep = handle.listener_epoch;
            handle.shutdown();
            (Some(ep), true)
        } else {
            (None, false)
        }
    }

    pub(crate) fn shutdown(&self) {
        self.cancel_active_turn_and_wait();
        let _ = self.stop_http_handle();
        let mut worker = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let w = inner.worker.take();
            if w.is_some() {
                inner.owner_epoch = inner.owner_epoch.saturating_add(1);
            }
            w
        };
        if let Some(ref mut w) = worker {
            w.terminate();
        }
    }

    fn status_with_runtime(&self, runtime_available: bool) -> Result<ServeStatusSnapshot, DesktopDiagnostic> {
        let mut dead_worker: Option<ActiveWorker> = None;
        let snapshot = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mut w) = inner.worker {
                if !w.is_alive() {
                    dead_worker = inner.worker.take();
                    inner.owner_epoch = inner.owner_epoch.saturating_add(1);
                }
            }
            let (loaded, snapshot_id, model, context_tokens, mem) = match inner.worker.as_ref() {
                Some(w) => {
                    let m = if w.child.is_some() {
                        read_process_memory(w.pid)
                    } else {
                        ProcessMemory::default()
                    };
                    (
                        true,
                        Some(w.snapshot_id.clone()),
                        Some(w.model_id.clone()),
                        Some(w.context_tokens),
                        m,
                    )
                }
                None => (false, None, None, None, ProcessMemory::default()),
            };
            let resident_bytes = mem.pss_bytes.or(mem.rss_bytes);
            let http_port = inner.http_listener.as_ref().map(|h| h.port);
            let listener_epoch = inner.http_listener.as_ref().map(|h| h.listener_epoch);
            let active_profiles = self
                .active_keys
                .lock()
                .map(|k| k.len())
                .unwrap_or(0);
            let chat_active = self
                .active_turn
                .lock()
                .map(|t| t.is_some())
                .unwrap_or(false);
            let runtime_binary_sha256 = inner
                .worker
                .as_ref()
                .and_then(|w| w.runtime_binary_sha256.clone());
            let runtime_telemetry = inner.worker.as_mut().map(|w| {
                w.telemetry.sample(mem);
                w.telemetry.clone()
            });
            ServeStatusSnapshot {
                runtime_telemetry,
                runtime_binary_sha256,
                runtime_available,
                loaded,
                owner_epoch: inner.owner_epoch,
                listener_epoch,
                snapshot_id,
                model,
                context_tokens,
                resident_bytes,
                pss_bytes: mem.pss_bytes,
                rss_bytes: mem.rss_bytes,
                vram_bytes: None,
                http_serving: http_port.is_some(),
                http_port,
                active_profiles,
                chat_active,
            }
        };
        if let Some(mut w) = dead_worker {
            w.terminate();
            let _ = self.stop_http_handle();
        }
        Ok(snapshot)
    }

    fn load_from_verified(
        &self,
        exe: &ValidatedRuntimeBinary,
        artifact: VerifiedModelArtifact,
        ctx_tokens: u32,
    ) -> Result<ServeStatusSnapshot, DesktopDiagnostic> {
        let clamped_ctx = ctx_tokens.clamp(MIN_CTX_TOKENS, MAX_CTX_TOKENS);
        // Shut down previous worker & HTTP listener cleanly before launching next.
        self.shutdown();

        let probe_listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .map_err(|_| diag("DF621", "unable to allocate loopback worker port"))?;
        let endpoint = probe_listener
            .local_addr()
            .map_err(|_| diag("DF621", "unable to inspect worker port"))?;
        let worker_key: SecretString = format!("df_worker_{}", Uuid::new_v4().simple()).into();
        let mut cmd = build_worker_command(
            &exe.path,
            &artifact.gguf_path,
            endpoint.port(),
            clamped_ctx,
            &artifact.model_id,
            &worker_key,
        )?;
        let mut telemetry = RuntimeTelemetrySnapshot::launch(&cmd);
        drop(probe_listener);

        let raw_child = cmd
            .spawn()
            .map_err(|_| diag("DF621", "failed spawning llama-server runtime"))?;
        let mut managed =
            ManagedChild::new(raw_child).map_err(|_| diag("DF621", "failed managing worker process tree"))?;
        let stderr_capture = managed
            .process
            .stderr
            .take()
            .map(|stderr| StderrTailCapture::start(stderr, MAX_WORKER_STDERR_TAIL_BYTES));
        let pid = managed.pid();

        let deadline = Instant::now() + WORKER_LOAD_TIMEOUT;
        loop {
            if !matches!(managed.try_wait(), Ok(None)) {
                managed.terminate();
                let tail = stderr_capture
                    .as_ref()
                    .map(|cap| cap.read_lossy_bounded(WORKER_STDERR_DRAIN_WAIT))
                    .unwrap_or_default();
                return Err(format_worker_exit_diagnostic(&tail, Some(&worker_key)));
            }
            match worker_probe_ready(endpoint, &worker_key, &artifact.model_id, &mut telemetry) {
                Ok(true) => break,
                Ok(false) => {
                    if Instant::now() >= deadline {
                        managed.terminate();
                        return Err(diag("DF626", "llama-server model load timed out"));
                    }
                    thread::sleep(Duration::from_millis(100));
                }
                Err(err) => {
                    managed.terminate();
                    return Err(err);
                }
            }
        }

        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.owner_epoch = inner.owner_epoch.saturating_add(1);
            inner.worker = Some(ActiveWorker {
            fork_origin: None,
                runtime_binary_sha256: Some(exe.sha256.clone()),
                child: Some(managed),
                pid,
                endpoint,
                worker_key,
                snapshot_id: artifact.snapshot_id,
                model_id: artifact.model_id,
                telemetry,
                context_tokens: clamped_ctx,
            });
        }
        self.status_with_runtime(true)
    }

    #[cfg(test)]
    fn attach_mock_worker(&self, endpoint: SocketAddr, worker_key: &str, snapshot_id: &str, sha256: &str) -> u64 {
        self.shutdown();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.owner_epoch = inner.owner_epoch.saturating_add(1);
        inner.worker = Some(ActiveWorker {
            fork_origin: None,
            runtime_binary_sha256: None,
            child: None,
            pid: std::process::id(),
            endpoint,
            worker_key: worker_key.to_owned().into(),
            snapshot_id: snapshot_id.to_owned(),
            model_id: format!("df-{sha256}"),
            telemetry: RuntimeTelemetrySnapshot::launch(Command::new("test").arg("--ctx-size").arg(DEFAULT_CTX_TOKENS.to_string())),
            context_tokens: DEFAULT_CTX_TOKENS,
        });
        inner.owner_epoch
    }

    fn current_worker_target(&self, expected_epoch: Option<u64>) -> Result<WorkerTarget, DesktopDiagnostic> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ep) = expected_epoch {
            if ep == 0 || ep != inner.owner_epoch {
                return Err(diag("DF618", "stale owner epoch"));
            }
        }
        let Some(ref mut w) = inner.worker else {
            return Err(diag("DF620", "no local model loaded"));
        };
        if !w.is_alive() {
            let mut dead = inner.worker.take().expect("checked worker");
            inner.owner_epoch = inner.owner_epoch.saturating_add(1);
            drop(inner);
            dead.terminate();
            let _ = self.stop_http_handle();
            return Err(diag("DF624", "local model worker exited unexpectedly"));
        }
        Ok(WorkerTarget {
            endpoint: w.endpoint,
            worker_key: w.worker_key.clone(),
            model_id: w.model_id.clone(),
            owner_epoch: inner.owner_epoch,
        })
    }

    pub(super) fn fork_origin(&self, project: &str) -> Option<String> {
        let mut inner = self.inner.lock().ok()?;
        let worker = inner.worker.as_mut()?;
        if !worker.is_alive() {
            return None;
        }
        let (pid, checkpoint) = worker.fork_origin.as_ref()?;
        (pid == project).then(|| checkpoint.clone())
    }

    pub(super) fn promote_fork(
        &self,
        app: &tauri::AppHandle,
        prefs: &Mutex<WorkspacePreference>,
        identity: &super::workspace_prefs::WorkspaceIdentity,
        checkpoint: String,
        validate: impl Fn(&str) -> Result<Value, DesktopDiagnostic>,
    ) -> Result<Value, DesktopDiagnostic> {
        let status = self.status_with_runtime(true)?;
        if status.http_serving || status.chat_active {
            return Err(diag("DF618", "Stop HTTP serving and active chat before switching models"));
        }
        let active = status.model.as_deref().and_then(|m| m.strip_prefix("df-"))
            .ok_or_else(|| diag("DF620", "Load the evaluated baseline first"))?;
        let pid = identity.project_id.as_deref().ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
        let plan = validate(active)?;
        let snapshot = plan["snapshot_id"].as_str().ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
        let artifact = resolve_verified_gguf(&identity.path, snapshot)?;
        if artifact.model_id.strip_prefix("df-") != plan["candidate_sha256"].as_str()
            || plan["project_id"] != pid || plan["checkpoint_id"] != checkpoint {
            return Err(diag("DF618", "Fork target differs from the evaluated artifact"));
        }
        // Keep the active worker alive until the candidate has passed its native probe.
        let staging = Self::new();
        staging.load_from_verified(&resolve_runtime_binary(app)?, artifact.clone(),
            status.context_tokens.unwrap_or(DEFAULT_CTX_TOKENS))?;
        let result = (|| {
            if validate(active)? != plan || plan["candidate_sha256"] != hash_file_sha256(&artifact.gguf_path)? {
                return Err(diag("DF618", "Fork artifacts changed during loading"));
            }
            let prefs = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
            super::workspace_prefs::require_workspace_identity(&prefs, identity)?;
            self.publish_fork(&staging, status.owner_epoch, pid, checkpoint)
        })();
        staging.shutdown();
        result
    }

    fn publish_fork(
        &self,
        staging: &Self,
        expected: u64,
        pid: &str,
        checkpoint: String,
    ) -> Result<Value, DesktopDiagnostic> {
        let _gate = self.inference_gate.try_lock().map_err(|_| DesktopDiagnostic::new("DF618"))?;
        let mut owner = self.inner.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        let mut next = staging.inner.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        if expected != owner.owner_epoch || owner.http_listener.is_some()
            || !next.worker.as_mut().is_some_and(|w| w.is_alive()) {
            return Err(diag("DF618", "Serving session changed during loading"));
        }
        let worker = next.worker.as_mut().ok_or_else(|| DesktopDiagnostic::new("DF620"))?;
        worker.fork_origin = Some((pid.into(), checkpoint.clone()));
        std::mem::swap(&mut owner.worker, &mut next.worker);
        owner.owner_epoch = owner.owner_epoch.saturating_add(1);
        Ok(json!({"status":"served", "project_id":pid, "serving_checkpoint_id":checkpoint,
            "serving_model_changed":true, "owner_epoch":owner.owner_epoch}))
    }

    fn unload(&self) -> Result<UnloadReceipt, DesktopDiagnostic> {
        self.cancel_active_turn_and_wait();
        let (_, listener_existed) = self.stop_http_handle();
        let (owner_epoch, ticket, mut worker) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let w = inner.worker.take();
            if w.is_some() {
                inner.owner_epoch = inner.owner_epoch.saturating_add(1);
            }
            let ticket = inner.next_ticket();
            (inner.owner_epoch, ticket, w)
        };
        let worker_exited = if let Some(ref mut w) = worker {
            w.terminate();
            true
        } else {
            true
        };
        let _ = listener_existed;
        Ok(UnloadReceipt {
            owner_epoch,
            ticket,
            worker_exited,
            port_closed: true,
            invalidated: true,
        })
    }

    fn chat_send_with_sink(
        &self,
        owner_epoch: u64,
        snapshot_id: &str,
        prompt: &str,
        attempt_id: u64,
        sink: &dyn ChatSink,
    ) -> Result<ChatTurnOutcome, DesktopDiagnostic> {
        validate_hex64(snapshot_id)?;
        if prompt.is_empty()
            || prompt.len() > MAX_PROMPT_BYTES
            || !prompt.chars().any(|c| !c.is_whitespace() && !('\u{001c}'..='\u{001f}').contains(&c))
        {
            return Err(diag("DF618", "chat prompt invalid or empty"));
        }

        let (target, mut telemetry) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if owner_epoch == 0 || owner_epoch != inner.owner_epoch {
                return Err(diag("DF618", "stale owner epoch"));
            }
            let Some(ref mut w) = inner.worker else {
                return Err(diag("DF620", "no local model loaded"));
            };
            if w.snapshot_id != snapshot_id {
                return Err(diag("DF618", "snapshot mismatch for loaded model"));
            }
            if !w.is_alive() {
                let mut dead = inner.worker.take().expect("checked worker");
                inner.owner_epoch = inner.owner_epoch.saturating_add(1);
                drop(inner);
                dead.terminate();
                return Err(diag("DF624", "worker process exited"));
            }
            let telemetry = w.telemetry.clone();
            (WorkerTarget {
                endpoint: w.endpoint,
                worker_key: w.worker_key.clone(),
                model_id: w.model_id.clone(),
                owner_epoch: inner.owner_epoch,
            }, telemetry)
        };
        telemetry.ttft_ms = None;
        telemetry.prefill_tok_per_s = None;
        telemetry.decode_tok_per_s = None;

        let cancelled = Arc::new(AtomicBool::new(false));
        let upstream_holder = Arc::new(Mutex::new(None));
        let finished = Arc::new((Mutex::new(false), Condvar::new()));

        {
            let mut slot = self.active_turn.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_some() {
                return Err(diag("DF108", "another local chat turn is already active"));
            }
            *slot = Some(ActiveTurnState {
                epoch: target.owner_epoch,
                attempt: attempt_id,
                cancelled: Arc::clone(&cancelled),
                upstream: Arc::clone(&upstream_holder),
                finished: Arc::clone(&finished),
            });
        }

        struct TurnCleanup<'a> {
            active_turn: &'a Mutex<Option<ActiveTurnState>>,
            finished: &'a (Mutex<bool>, Condvar),
        }
        impl Drop for TurnCleanup<'_> {
            fn drop(&mut self) {
                {
                    let mut slot = self.active_turn.lock().unwrap_or_else(|e| e.into_inner());
                    *slot = None;
                }
                let (lock, cvar) = self.finished;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                *done = true;
                cvar.notify_all();
            }
        }
        let _cleanup = TurnCleanup {
            active_turn: &self.active_turn,
            finished: &finished,
        };

        let binding_id = Uuid::new_v4().simple().to_string();
        let turn_id = Uuid::new_v4().simple().to_string();
        sink.send_event(ChatStreamEvent::Bound {
            epoch: target.owner_epoch,
            attempt: attempt_id,
            binding_id: binding_id.clone(),
            turn_id: turn_id.clone(),
            model: target.model_id.clone(),
        });

        let _gate = self.inference_gate.lock().unwrap_or_else(|e| e.into_inner());
        if cancelled.load(Ordering::SeqCst) {
            sink.send_event(ChatStreamEvent::Revoked {
                epoch: target.owner_epoch,
                attempt: attempt_id,
                binding_id,
                turn_id,
            });
            return Ok(ChatTurnOutcome {
                runtime_telemetry: None,
                owner_epoch: target.owner_epoch,
                attempt: attempt_id,
                completed: false,
                cancelled: true,
                truncated: false,
            });
        }

        let payload = json!({
            "model": target.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": true
        });
        let body_bytes = serde_json::to_vec(&payload)
            .map_err(|_| diag("DF629", "failed encoding worker chat payload"))?;
        let mut stream = TcpStream::connect_timeout(&target.endpoint, WORKER_IO_TIMEOUT)
            .map_err(|_| {
                sink.send_event(ChatStreamEvent::Revoked {
                    epoch: target.owner_epoch,
                    attempt: attempt_id,
                    binding_id: binding_id.clone(),
                    turn_id: turn_id.clone(),
                });
                diag("DF625", "failed connecting to local worker")
            })?;
        let _ = stream.set_write_timeout(Some(WORKER_IO_TIMEOUT));
        let req_head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            target.endpoint,
            target.worker_key.expose_secret(),
            body_bytes.len()
        );
        let started = Instant::now();
        if stream.write_all(req_head.as_bytes()).is_err() || stream.write_all(&body_bytes).is_err() {
            sink.send_event(ChatStreamEvent::Revoked {
                epoch: target.owner_epoch,
                attempt: attempt_id,
                binding_id,
                turn_id,
            });
            return Err(diag("DF625", "failed sending prompt to local worker"));
        }
        if let Ok(cancel_handle) = stream.try_clone() {
            let mut holder = upstream_holder.lock().unwrap_or_else(|e| e.into_inner());
            *holder = Some(cancel_handle);
        }

        let (head, leftover) = match read_http_head(&mut stream, WORKER_IO_TIMEOUT, MAX_HTTP_HEAD_BYTES) {
            Ok(res) => res,
            Err(err) => {
                if let Ok(mut holder) = upstream_holder.lock() {
                    *holder = None;
                }
                if cancelled.load(Ordering::SeqCst) {
                    sink.send_event(ChatStreamEvent::Revoked {
                        epoch: target.owner_epoch,
                        attempt: attempt_id,
                        binding_id,
                        turn_id,
                    });
                    return Ok(ChatTurnOutcome {
                        runtime_telemetry: None,
                        owner_epoch: target.owner_epoch,
                        attempt: attempt_id,
                        completed: false,
                        cancelled: true,
                        truncated: false,
                    });
                }
                sink.send_event(ChatStreamEvent::Revoked {
                    epoch: target.owner_epoch,
                    attempt: attempt_id,
                    binding_id,
                    turn_id,
                });
                return Err(err);
            }
        };
        let status = parse_status_code(&head.status_or_request)?;
        if status != 200 {
            if let Ok(mut holder) = upstream_holder.lock() {
                *holder = None;
            }
            sink.send_event(ChatStreamEvent::Revoked {
                epoch: target.owner_epoch,
                attempt: attempt_id,
                binding_id,
                turn_id,
            });
            return Err(diag("DF627", "local worker returned non-200 chat status"));
        }

        telemetry.observe_headers(&head.headers);
        let body_reader = BodyReader::from_head(&head, leftover, stream);
        let mut line_reader = BufReader::new(body_reader);
        let mut line = String::new();
        let mut receipt: u64 = 0;
        let mut total_bytes: usize = 0;
        let mut last_delta = String::new();
        let mut had_nonblank = false;
        let mut finish_reason: Option<&'static str> = None;
        let mut wire_error = false;
        let mut truncated = false;

        loop {
            if cancelled.load(Ordering::SeqCst) {
                break;
            }
            line.clear();
            match line_reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    wire_error = true;
                    break;
                }
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() || trimmed.starts_with(':') {
                continue;
            }
            let Some(data) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim_start();
            if data == "[DONE]" {
                break;
            }
            let Ok(chunk_json) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            telemetry.observe(&chunk_json);
            let Some(choice) = chunk_json
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
            else {
                continue;
            };
            if let Some(delta) = choice
                .get("delta")
                .and_then(|d| d.get("content"))
                .and_then(Value::as_str)
            {
                if !delta.is_empty() && !delta.contains('\0') {
                    let delta_len = delta.len();
                    if !truncated
                        && delta_len <= MAX_STREAM_DELTA_BYTES
                        && total_bytes + delta_len <= MAX_STREAM_TOTAL_BYTES
                        && receipt < 4096
                    {
                        if receipt == 0 {
                            telemetry.ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        receipt += 1;
                        total_bytes += delta_len;
                        last_delta = delta.to_owned();
                        if delta
                            .chars()
                            .any(|c| !c.is_whitespace() && !('\u{001c}'..='\u{001f}').contains(&c))
                        {
                            had_nonblank = true;
                        }
                        sink.send_event(ChatStreamEvent::Snapshot {
                            epoch: target.owner_epoch,
                            attempt: attempt_id,
                            binding_id: binding_id.clone(),
                            turn_id: turn_id.clone(),
                            view: StreamView {
                                receipt: Some(receipt),
                                kind: Some("delta"),
                                last_delta: last_delta.clone(),
                            },
                            ui_state: "receiving",
                        });
                    } else {
                        truncated = true;
                    }
                }
            }
            if let Some(reason_raw) = choice.get("finish_reason").and_then(Value::as_str) {
                finish_reason = match reason_raw {
                    "length" => Some("length"),
                    "stop" | "tool_calls" => Some("stop"),
                    _ => finish_reason,
                };
            }
        }

        if let Ok(mut holder) = upstream_holder.lock() {
            *holder = None;
        }

        let was_cancelled = cancelled.load(Ordering::SeqCst);
        if was_cancelled || wire_error {
            if receipt > 0 {
                sink.send_event(ChatStreamEvent::Snapshot {
                    epoch: target.owner_epoch,
                    attempt: attempt_id,
                    binding_id,
                    turn_id,
                    view: StreamView {
                        receipt: Some(receipt),
                        kind: Some("delta"),
                        last_delta,
                    },
                    ui_state: "interrupted",
                });
            } else {
                sink.send_event(ChatStreamEvent::Revoked {
                    epoch: target.owner_epoch,
                    attempt: attempt_id,
                    binding_id,
                    turn_id,
                });
            }
            return Ok(ChatTurnOutcome {
                runtime_telemetry: None,
                owner_epoch: target.owner_epoch,
                attempt: attempt_id,
                completed: false,
                cancelled: was_cancelled,
                truncated,
            });
        }

        let effective_terminal = if truncated && receipt > 0 && had_nonblank {
            Some("length")
        } else {
            finish_reason
        };
        if let Some(terminal_kind) = effective_terminal {
            if had_nonblank && receipt > 0 && receipt <= 4096 {
                // LocalChatShell requires `part === prev last_delta` on non-delta snapshots.
                let stop_receipt = receipt + 1;
                let end_receipt = receipt + 2;
                let end_ui_state = if terminal_kind == "length" {
                    "wire_cut"
                } else {
                    "wire_ended"
                };
                sink.send_event(ChatStreamEvent::Snapshot {
                    epoch: target.owner_epoch,
                    attempt: attempt_id,
                    binding_id: binding_id.clone(),
                    turn_id: turn_id.clone(),
                    view: StreamView {
                        receipt: Some(stop_receipt),
                        kind: Some(terminal_kind),
                        last_delta: last_delta.clone(),
                    },
                    ui_state: "receiving",
                });
                sink.send_event(ChatStreamEvent::Snapshot {
                    epoch: target.owner_epoch,
                    attempt: attempt_id,
                    binding_id,
                    turn_id,
                    view: StreamView {
                        receipt: Some(end_receipt),
                        kind: Some("end"),
                        last_delta,
                    },
                    ui_state: end_ui_state,
                });
                sink.send_event(ChatStreamEvent::Owner {
                    epoch: target.owner_epoch,
                    attempt: attempt_id,
                    reason: terminal_kind,
                    worker_done: true,
                    drained: true,
                });
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if inner.owner_epoch == target.owner_epoch {
                    if let Some(w) = inner.worker.as_mut() {
                        if w.child.is_some() {
                            telemetry.sample(read_process_memory(w.pid));
                        }
                        w.telemetry = telemetry.clone();
                    }
                }
                return Ok(ChatTurnOutcome {
                    runtime_telemetry: Some(telemetry),
                    owner_epoch: target.owner_epoch,
                    attempt: attempt_id,
                    completed: !truncated,
                    cancelled: false,
                    truncated,
                });
            }
        }

        if receipt > 0 {
            sink.send_event(ChatStreamEvent::Snapshot {
                epoch: target.owner_epoch,
                attempt: attempt_id,
                binding_id,
                turn_id,
                view: StreamView {
                    receipt: Some(receipt),
                    kind: Some("delta"),
                    last_delta,
                },
                ui_state: "interrupted",
            });
        } else {
            sink.send_event(ChatStreamEvent::Revoked {
                epoch: target.owner_epoch,
                attempt: attempt_id,
                binding_id,
                turn_id,
            });
        }
        Ok(ChatTurnOutcome {
            runtime_telemetry: None,
            owner_epoch: target.owner_epoch,
            attempt: attempt_id,
            completed: false,
            cancelled: false,
            truncated,
        })
    }

    fn chat_cancel(&self, owner_epoch: u64, attempt_id: u64) -> Result<CancelReceipt, DesktopDiagnostic> {
        let active = {
            let slot = self.active_turn.lock().unwrap_or_else(|e| e.into_inner());
            slot.as_ref().and_then(|t| {
                if t.epoch == owner_epoch && t.attempt == attempt_id {
                    t.trigger_cancel();
                    Some(Arc::clone(&t.finished))
                } else {
                    None
                }
            })
        };
        let quiescent = if let Some(finished) = active {
            let (lock, cvar) = &*finished;
            let deadline = Instant::now() + TURN_CANCEL_WAIT;
            let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                let (g, _) = cvar
                    .wait_timeout(done, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                done = g;
            }
            *done
        } else {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if owner_epoch != inner.owner_epoch {
                return Err(diag("DF618", "stale owner epoch on cancel"));
            }
            true
        };
        if !quiescent {
            return Err(diag("DF626", "timed out waiting for chat turn retirement"));
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = inner.next_ticket();
        Ok(CancelReceipt {
            owner_epoch,
            ticket,
            attempt: attempt_id,
            cancel_applied: true,
            quiescent: true,
            reader_retired: true,
            drained: true,
        })
    }

    fn http_start(&self, expected_epoch: Option<u64>) -> Result<ListenerSnapshot, DesktopDiagnostic> {
        let target = self.current_worker_target(expected_epoch)?;
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((listener_epoch, port)) = inner
                .http_listener
                .as_ref()
                .map(|existing| (existing.listener_epoch, existing.port))
            {
                let ticket = inner.next_ticket();
                let model = target.model_id;
                return Ok(ListenerSnapshot {
                    owner_epoch: inner.owner_epoch,
                    ticket,
                    listener_epoch,
                    port,
                    base_url: format!("http://127.0.0.1:{port}/v1"),
                    model,
                    listening: true,
                });
            }
        }

        let tcp_listener = bind_chat_gateway()
            .map_err(|_| diag("DF621", "failed binding loopback HTTP gateway"))?;
        let local_addr = tcp_listener
            .local_addr()
            .map_err(|_| diag("DF621", "failed inspecting HTTP gateway port"))?;
        let http_port = local_addr.port();
        if http_port == target.endpoint.port() {
            return Err(diag("DF621", "gateway port collided with worker port"));
        }

        let stop = Arc::new(AtomicBool::new(false));
        let inner_arc = Arc::clone(&self.inner);
        let keys_arc = Arc::clone(&self.active_keys);
        let gate_arc = Arc::clone(&self.inference_gate);
        let stop_clone = Arc::clone(&stop);

        let join_handle = thread::Builder::new()
            .name("dataforge-http-gateway".to_owned())
            .spawn(move || {
                run_http_gateway_loop(tcp_listener, stop_clone, inner_arc, keys_arc, gate_arc);
            })
            .map_err(|_| diag("DF621", "failed spawning HTTP gateway thread"))?;

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.owner_epoch != target.owner_epoch || inner.worker.is_none() {
            drop(inner);
            let mut cleanup = HttpListenerHandle {
                listener_epoch: 0,
                port: http_port,
                stop,
                join_handle: Some(join_handle),
            };
            cleanup.shutdown();
            return Err(diag("DF618", "owner changed while starting HTTP listener"));
        }
        inner.listener_epoch = inner.listener_epoch.saturating_add(1);
        let listener_epoch = inner.listener_epoch;
        let ticket = inner.next_ticket();
        inner.http_listener = Some(HttpListenerHandle {
            listener_epoch,
            port: http_port,
            stop,
            join_handle: Some(join_handle),
        });
        Ok(ListenerSnapshot {
            owner_epoch: inner.owner_epoch,
            ticket,
            listener_epoch,
            port: http_port,
            base_url: format!("http://127.0.0.1:{http_port}/v1"),
            model: target.model_id,
            listening: true,
        })
    }

    fn http_stop(
        &self,
        owner_epoch: u64,
        listener_epoch: Option<u64>,
    ) -> Result<HttpStopReceipt, DesktopDiagnostic> {
        {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if owner_epoch == 0 || owner_epoch != inner.owner_epoch {
                return Err(diag("DF618", "stale owner epoch on http stop"));
            }
            if let (Some(expected_le), Some(ref handle)) = (listener_epoch, &inner.http_listener) {
                if expected_le != handle.listener_epoch {
                    return Err(diag("DF618", "stale listener epoch on http stop"));
                }
            }
        }
        let (closed_le, _) = self.stop_http_handle();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = inner.next_ticket();
        Ok(HttpStopReceipt {
            owner_epoch: inner.owner_epoch,
            ticket,
            listener_epoch: closed_le.or(listener_epoch),
            listener_closed: true,
            port_released: true,
        })
    }

    fn copy_profile(
        &self,
        owner_epoch: Option<u64>,
        label: Option<String>,
    ) -> Result<CopyProfileReceipt, DesktopDiagnostic> {
        if let Some(ref lbl) = label {
            if lbl.len() > 80 || lbl.chars().any(|c| c.is_control()) {
                return Err(diag("DF618", "invalid profile label"));
            }
        }
        let (model, http_port, listener_epoch) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ep) = owner_epoch {
                if ep == 0 || ep != inner.owner_epoch {
                    return Err(diag("DF618", "stale owner epoch for profile issue"));
                }
            }
            let Some(ref w) = inner.worker else {
                return Err(diag("DF620", "no local model loaded"));
            };
            let Some(ref http) = inner.http_listener else {
                return Err(diag("DF618", "local HTTP server must be running before copying profile"));
            };
            (w.model_id.clone(), http.port, http.listener_epoch)
        };

        let profile_id = Uuid::new_v4().simple().to_string();
        let raw_key: SecretString = format!(
            "df_local_{}{}",
            Uuid::new_v4().simple(),
            Uuid::new_v4().simple()
        )
        .into();
        let base_url = format!("http://127.0.0.1:{http_port}/v1");
        let clip_text = Zeroizing::new(format!(
            "OPENAI_BASE_URL={base_url}\nOPENAI_MODEL={model}\nOPENAI_API_KEY={}\n",
            raw_key.expose_secret()
        ));

        // Fail-closed: only activate bearer key after OS clipboard write returns success.
        self.clipboard.write_clipboard(&clip_text)?;

        {
            let mut keys = self.active_keys.lock().unwrap_or_else(|e| e.into_inner());
            keys.insert(profile_id.clone(), raw_key);
        }

        Ok(CopyProfileReceipt {
            copied: true,
            profile_id,
            label,
            base_url,
            model,
            listener_epoch,
        })
    }

    fn revoke_profile(&self, profile_id: Option<String>) -> Result<RevokeProfileReceipt, DesktopDiagnostic> {
        let mut keys = self.active_keys.lock().unwrap_or_else(|e| e.into_inner());
        let revoked_count = match profile_id {
            Some(id) => usize::from(keys.remove(&id).is_some()),
            None => {
                let n = keys.len();
                keys.clear();
                n
            }
        };
        Ok(RevokeProfileReceipt {
            revoked_count,
            active_profiles: keys.len(),
        })
    }

    fn probe_tools(&self, owner_epoch: Option<u64>) -> Result<ToolProbeResult, DesktopDiagnostic> {
        let target = self.current_worker_target(owner_epoch)?;
        let listener_port = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.http_listener.as_ref().map(|h| h.port)
        };
        let payload = json!({
            "model": target.model_id,
            "stream": false,
            "max_tokens": 128,
            "temperature": 0.0,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_local_time",
                    "description": "Read a benign local UTC offset status label",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "format": { "type": "string", "enum": ["iso", "short"] }
                        },
                        "required": []
                    }
                }
            }],
            "tool_choice": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": "Call get_local_time once with format \"short\"."
                }
            ]
        });
        let body = serde_json::to_vec(&payload)
            .map_err(|_| diag("DF629", "failed encoding tool probe payload"))?;

        let _gate = self.inference_gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut stream = TcpStream::connect_timeout(&target.endpoint, WORKER_IO_TIMEOUT)
            .map_err(|_| diag("DF625", "failed connecting to local worker for tool probe"))?;
        let _ = stream.set_write_timeout(Some(WORKER_IO_TIMEOUT));
        let req_head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            target.endpoint,
            target.worker_key.expose_secret(),
            body.len()
        );
        stream
            .write_all(req_head.as_bytes())
            .and_then(|()| stream.write_all(&body))
            .map_err(|_| diag("DF625", "failed sending tool probe request"))?;

        let (head, leftover) = read_http_head(&mut stream, WORKER_IO_TIMEOUT, MAX_HTTP_HEAD_BYTES)?;
        let status = parse_status_code(&head.status_or_request)?;
        if status != 200 {
            return Err(diag("DF627", "tool probe returned non-200 status"));
        }
        let resp_bytes = read_bounded_body(&head, leftover, stream, MAX_HTTP_RESPONSE_BYTES)?;
        let parsed: Value = serde_json::from_slice(&resp_bytes)
            .map_err(|_| diag("DF627", "invalid JSON response on tool probe"))?;
        let choice = parsed
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .ok_or_else(|| diag("DF627", "tool probe response missing choices"))?;

        let finish_reason = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let tool_calls = choice
            .get("message")
            .and_then(|m| m.get("tool_calls"))
            .and_then(Value::as_array);

        let mut tool_names = Vec::new();
        let mut tool_calls_count = 0usize;
        if let Some(calls) = tool_calls {
            tool_calls_count = calls.len();
            for call in calls.iter().take(8) {
                if let Some(name) = call
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                {
                    tool_names.push(name.chars().take(64).collect());
                }
            }
        }
        let supported = matches_time_probe(choice);

        Ok(ToolProbeResult {
            supported,
            model: target.model_id,
            owner_epoch: target.owner_epoch,
            listener_port,
            tool_calls_count,
            tool_names,
            finish_reason,
        })
    }

    fn quit(&self) -> Result<QuitReceipt, DesktopDiagnostic> {
        let listener_epoch = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.http_listener.as_ref().map(|h| h.listener_epoch)
        };
        self.shutdown();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = inner.next_ticket();
        Ok(QuitReceipt {
            owner_epoch: inner.owner_epoch,
            ticket,
            listener_epoch,
            listener_closed: true,
            port_released: true,
            worker_exited: true,
            owner_retired: true,
        })
    }
}

fn write_http_json_error(stream: &mut TcpStream, status: &str, code: &str, message: &str) {
    let payload = json!({
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "code": code
        }
    });
    let body = serde_json::to_string(&payload).unwrap_or_else(|_| "{\"error\":{\"code\":\"internal_error\"}}".to_owned());
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_http_json_ok(stream: &mut TcpStream, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    if stream.write_all(head.as_bytes()).is_ok() {
        let _ = stream.write_all(body);
        let _ = stream.flush();
    }
}

fn bind_chat_gateway() -> io::Result<TcpListener> {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
}

// A normal text completion or a tool name alone is not a successful probe.
fn matches_time_probe(choice: &Value) -> bool {
    let Some([call]) = choice.pointer("/message/tool_calls")
        .and_then(Value::as_array).map(Vec::as_slice) else { return false };
    call["type"] == "function"
        && call["id"].as_str().is_some_and(|id| !id.trim().is_empty())
        && call["function"]["name"] == "get_local_time"
        && call["function"]["arguments"].as_str()
            .and_then(|args| serde_json::from_str::<Value>(args).ok())
            == Some(json!({"format": "short"}))
}

fn verify_bearer_header(
    headers: &HashMap<String, String>,
    active_keys: &Mutex<HashMap<String, SecretString>>,
) -> bool {
    let Some(auth) = headers.get("authorization") else {
        return false;
    };
    let mut parts = auth.splitn(2, ' ');
    let scheme = parts.next().unwrap_or("");
    let token = parts.next().unwrap_or("").trim();
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return false;
    }
    let keys = active_keys.lock().unwrap_or_else(|e| e.into_inner());
    let mut matched = false;
    for secret in keys.values() {
        // Check every active key to avoid early timing leaks.
        matched |= ct_eq(token.as_bytes(), secret.expose_secret().as_bytes());
    }
    matched
}

fn run_http_gateway_loop(
    listener: TcpListener,
    stop: Arc<AtomicBool>,
    inner: Arc<Mutex<ControllerInner>>,
    active_keys: Arc<Mutex<HashMap<String, SecretString>>>,
    inference_gate: Arc<Mutex<()>>,
) {
    let (tx, rx) = std::sync::mpsc::sync_channel::<TcpStream>(16);
    let rx = Arc::new(Mutex::new(rx));
    let mut workers = Vec::with_capacity(GATEWAY_POOL_WORKERS);
    for idx in 0..GATEWAY_POOL_WORKERS {
        let rx_clone = Arc::clone(&rx);
        let inner_clone = Arc::clone(&inner);
        let keys_clone = Arc::clone(&active_keys);
        let gate_clone = Arc::clone(&inference_gate);
        if let Ok(handle) = thread::Builder::new()
            .name(format!("dataforge-http-worker-{idx}"))
            .spawn(move || loop {
                let conn = {
                    let guard = rx_clone.lock().unwrap_or_else(|e| e.into_inner());
                    guard.recv()
                };
                match conn {
                    Ok(stream) => {
                        handle_http_client(stream, &inner_clone, &keys_clone, &gate_clone);
                    }
                    Err(_) => break,
                }
            })
        {
            workers.push(handle);
        }
    }

    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                if stop.load(Ordering::SeqCst) {
                    drop(stream);
                    break;
                }
                if tx.try_send(stream).is_err() {
                    // Saturated pool cleanly drops overflow connection after brief error.
                }
            }
            Err(_) => {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
    drop(tx);
    for handle in workers {
        let _ = handle.join();
    }
}

fn handle_http_client(
    mut stream: TcpStream,
    inner: &Mutex<ControllerInner>,
    active_keys: &Mutex<HashMap<String, SecretString>>,
    inference_gate: &Mutex<()>,
) {
    let (head, leftover) = match read_http_head(&mut stream, HTTP_CLIENT_TIMEOUT, MAX_HTTP_HEAD_BYTES) {
        Ok(res) => res,
        Err(_) => {
            write_http_json_error(&mut stream, "400 Bad Request", "invalid_http", "Malformed HTTP request");
            return;
        }
    };
    let mut parts = head.status_or_request.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("");
    let path = raw_target.split('?').next().unwrap_or("");
    let proto = parts.next().unwrap_or("");
    if !matches!(proto, "HTTP/1.1" | "HTTP/1.0") || parts.next().is_some() {
        write_http_json_error(&mut stream, "400 Bad Request", "invalid_http", "Unsupported HTTP version");
        return;
    }

    if !verify_bearer_header(&head.headers, active_keys) {
        write_http_json_error(&mut stream, "401 Unauthorized", "unauthorized", "Unauthorized");
        return;
    }

    if method == "GET" && path == "/v1/models" {
        let model_id = {
            let mut g = inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref mut w) = g.worker else {
                write_http_json_error(&mut stream, "503 Service Unavailable", "model_unavailable", "No loaded model");
                return;
            };
            if !w.is_alive() {
                write_http_json_error(&mut stream, "503 Service Unavailable", "model_unavailable", "Worker exited");
                return;
            }
            w.model_id.clone()
        };
        let payload = json!({
            "object": "list",
            "data": [{
                "id": model_id,
                "object": "model",
                "owned_by": "dataforge"
            }]
        });
        let bytes = serde_json::to_vec(&payload).unwrap_or_default();
        write_http_json_ok(&mut stream, &bytes);
        return;
    }

    if method != "POST" || path != "/v1/chat/completions" {
        write_http_json_error(&mut stream, "404 Not Found", "not_found", "Endpoint not found");
        return;
    }

    if head.chunked {
        write_http_json_error(&mut stream, "400 Bad Request", "invalid_body", "Chunked request body not supported");
        return;
    }
    let Some(req_len) = head.content_length else {
        write_http_json_error(&mut stream, "411 Length Required", "length_required", "Content-Length required");
        return;
    };
    if req_len > MAX_HTTP_REQUEST_BYTES {
        write_http_json_error(&mut stream, "413 Payload Too Large", "payload_too_large", "Request exceeds 256 KiB limit");
        return;
    }

    let mut body_buf = Vec::with_capacity(req_len);
    body_buf.extend_from_slice(&leftover);
    if body_buf.len() > req_len {
        body_buf.truncate(req_len);
    } else if body_buf.len() < req_len {
        let _ = stream.set_read_timeout(Some(HTTP_CLIENT_TIMEOUT));
        let mut rest = vec![0u8; req_len - body_buf.len()];
        if stream.read_exact(&mut rest).is_err() {
            write_http_json_error(&mut stream, "400 Bad Request", "invalid_body", "Incomplete request body");
            return;
        }
        body_buf.extend_from_slice(&rest);
    }

    let Ok(mut req_json) = serde_json::from_slice::<Value>(&body_buf) else {
        write_http_json_error(&mut stream, "400 Bad Request", "invalid_json", "Invalid JSON payload");
        return;
    };

    let (worker_endpoint, worker_key, model_id) = {
        let mut g = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref mut w) = g.worker else {
            write_http_json_error(&mut stream, "503 Service Unavailable", "model_unavailable", "No loaded model");
            return;
        };
        if !w.is_alive() {
            write_http_json_error(&mut stream, "503 Service Unavailable", "model_unavailable", "Worker exited");
            return;
        }
        (w.endpoint, w.worker_key.clone(), w.model_id.clone())
    };

    let Some(req_obj) = req_json.as_object_mut() else {
        write_http_json_error(&mut stream, "400 Bad Request", "invalid_json", "Request body must be a JSON object");
        return;
    };
    if req_obj.get("model").and_then(Value::as_str) != Some(model_id.as_str()) {
        write_http_json_error(&mut stream, "400 Bad Request", "model_mismatch", "Requested model does not match loaded model");
        return;
    }
    let Some(messages) = req_obj.get("messages").and_then(Value::as_array) else {
        write_http_json_error(&mut stream, "400 Bad Request", "invalid_messages", "messages array required");
        return;
    };
    if messages.is_empty() || messages.len() > MAX_CHAT_MESSAGES {
        write_http_json_error(&mut stream, "400 Bad Request", "invalid_messages", "messages count out of bounds");
        return;
    }
    let want_stream = req_obj
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    req_obj.insert("model".to_owned(), Value::String(model_id));

    let forward_bytes = match serde_json::to_vec(&req_json) {
        Ok(b) => b,
        Err(_) => {
            write_http_json_error(&mut stream, "500 Internal Server Error", "encode_error", "Encoding failed");
            return;
        }
    };

    let _gate = inference_gate.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mut upstream) = TcpStream::connect_timeout(&worker_endpoint, WORKER_IO_TIMEOUT) else {
        write_http_json_error(&mut stream, "503 Service Unavailable", "upstream_unavailable", "Worker connection failed");
        return;
    };
    let _ = upstream.set_write_timeout(Some(WORKER_IO_TIMEOUT));
    let up_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {worker_endpoint}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        worker_key.expose_secret(),
        forward_bytes.len()
    );
    if upstream.write_all(up_head.as_bytes()).is_err() || upstream.write_all(&forward_bytes).is_err() {
        write_http_json_error(&mut stream, "502 Bad Gateway", "upstream_write_failed", "Failed forwarding request to worker");
        return;
    }

    let Ok((up_res_head, up_leftover)) = read_http_head(&mut upstream, WORKER_IO_TIMEOUT, MAX_HTTP_HEAD_BYTES) else {
        write_http_json_error(&mut stream, "502 Bad Gateway", "upstream_read_failed", "Failed reading worker headers");
        return;
    };
    let Ok(up_status) = parse_status_code(&up_res_head.status_or_request) else {
        write_http_json_error(&mut stream, "502 Bad Gateway", "upstream_invalid", "Malformed worker response");
        return;
    };
    if up_status != 200 {
        let _ = read_bounded_body(&up_res_head, up_leftover, upstream, 16 * 1024);
        write_http_json_error(&mut stream, "502 Bad Gateway", "upstream_error", "Local worker rejected request");
        return;
    }

    if !want_stream {
        let Ok(body) = read_bounded_body(&up_res_head, up_leftover, upstream, MAX_HTTP_RESPONSE_BYTES) else {
            write_http_json_error(&mut stream, "502 Bad Gateway", "upstream_read_failed", "Worker response failed");
            return;
        };
        write_http_json_ok(&mut stream, &body);
        return;
    }

    // Streaming relay: write SSE header and flush each upstream line immediately.
    let sse_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\nConnection: close\r\n\r\n";
    if stream.write_all(sse_head.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }
    let body_reader = BodyReader::from_head(&up_res_head, up_leftover, upstream);
    let mut lines = BufReader::new(body_reader);
    let mut line = Vec::with_capacity(512);
    loop {
        line.clear();
        match lines.read_until(b'\n', &mut line) {
            Ok(0) => break,
            Ok(_) => {
                if stream.write_all(&line).is_err() || stream.flush().is_err() {
                    break;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

#[tauri::command]
pub(crate) async fn local_serve_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<LocalServeController>>,
) -> Result<ServeStatusSnapshot, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || {
        let runtime_available = resolve_runtime_binary(&app).is_ok();
        controller.status_with_runtime(runtime_available)
    })
    .await
}

#[tauri::command]
pub(crate) async fn local_serve_load(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    state: State<'_, Arc<LocalServeController>>,
    snapshot_id: String,
    ctx_tokens: Option<u32>,
) -> Result<ServeStatusSnapshot, DesktopDiagnostic> {
    let workspace = super::workspace_prefs::checked_workspace_path(&preferences)?;
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || {
        let exe = resolve_runtime_binary(&app)?;
        let artifact = resolve_local_model(&workspace, &snapshot_id)?;
        controller.load_from_verified(&exe, artifact, ctx_tokens.unwrap_or(DEFAULT_CTX_TOKENS))
    })
    .await
}

#[tauri::command]
pub(crate) async fn local_serve_unload(
    state: State<'_, Arc<LocalServeController>>,
) -> Result<UnloadReceipt, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.unload()).await
}

#[tauri::command]
pub(crate) async fn local_serve_chat_send(
    state: State<'_, Arc<LocalServeController>>,
    owner_epoch: u64,
    snapshot_id: String,
    prompt: String,
    attempt_id: u64,
    on_event: Channel<ChatStreamEvent>,
) -> Result<ChatTurnOutcome, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || {
        controller.chat_send_with_sink(owner_epoch, &snapshot_id, &prompt, attempt_id, &on_event)
    })
    .await
}

#[tauri::command]
pub(crate) async fn local_serve_chat_cancel(
    state: State<'_, Arc<LocalServeController>>,
    owner_epoch: u64,
    attempt_id: u64,
) -> Result<CancelReceipt, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.chat_cancel(owner_epoch, attempt_id)).await
}

#[tauri::command]
pub(crate) async fn local_serve_http_start(
    state: State<'_, Arc<LocalServeController>>,
    owner_epoch: Option<u64>,
) -> Result<ListenerSnapshot, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.http_start(owner_epoch)).await
}

#[tauri::command]
pub(crate) async fn local_serve_http_stop(
    state: State<'_, Arc<LocalServeController>>,
    owner_epoch: u64,
    listener_epoch: Option<u64>,
) -> Result<HttpStopReceipt, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.http_stop(owner_epoch, listener_epoch)).await
}

#[tauri::command]
pub(crate) async fn local_serve_copy_profile(
    state: State<'_, Arc<LocalServeController>>,
    owner_epoch: Option<u64>,
    label: Option<String>,
) -> Result<CopyProfileReceipt, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.copy_profile(owner_epoch, label)).await
}

#[tauri::command]
pub(crate) async fn local_serve_revoke_profile(
    state: State<'_, Arc<LocalServeController>>,
    profile_id: Option<String>,
) -> Result<RevokeProfileReceipt, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.revoke_profile(profile_id)).await
}

#[tauri::command]
pub(crate) async fn local_serve_probe_tools(
    state: State<'_, Arc<LocalServeController>>,
    owner_epoch: Option<u64>,
) -> Result<ToolProbeResult, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.probe_tools(owner_epoch)).await
}

#[tauri::command]
pub(crate) async fn local_serve_quit(
    state: State<'_, Arc<LocalServeController>>,
) -> Result<QuitReceipt, DesktopDiagnostic> {
    let controller = Arc::clone(state.inner());
    spawn_ipc(move || controller.quit()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[derive(Default)]
    struct MockClipboard {
        written: Mutex<Vec<String>>,
        should_fail: AtomicBool,
    }

    impl ClipboardWriter for MockClipboard {
        fn write_clipboard(&self, content: &str) -> Result<(), DesktopDiagnostic> {
            if self.should_fail.load(Ordering::SeqCst) {
                return Err(diag("DF629", "mock clipboard unavailable"));
            }
            self.written
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(content.to_owned());
            Ok(())
        }
    }

    struct VecChatSink(Mutex<Vec<ChatStreamEvent>>);
    impl VecChatSink {
        fn new() -> Self {
            Self(Mutex::new(Vec::new()))
        }
        fn take(&self) -> Vec<ChatStreamEvent> {
            std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
        }
    }
    impl ChatSink for VecChatSink {
        fn send_event(&self, event: ChatStreamEvent) {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push(event);
        }
    }

    fn controller_with_clipboard(clip: Arc<MockClipboard>) -> LocalServeController {
        LocalServeController {
            inner: Arc::new(Mutex::new(ControllerInner::default())),
            active_keys: Arc::new(Mutex::new(HashMap::new())),
            active_turn: Arc::new(Mutex::new(None)),
            inference_gate: Arc::new(Mutex::new(())),
            clipboard: clip,
        }
    }

    fn extract_bearer_from_clipboard(text: &str) -> String {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("OPENAI_API_KEY=") {
                return rest.to_owned();
            }
        }
        panic!("missing OPENAI_API_KEY line");
    }

    fn start_mock_worker(worker_key: &str, model_id: &str) -> (SocketAddr, Arc<AtomicBool>, JoinHandle<()>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let expected_key = worker_key.to_owned();
        let expected_model = model_id.to_owned();

        let handle = thread::spawn(move || {
            while !stop_clone.load(Ordering::SeqCst) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_clone.load(Ordering::SeqCst) {
                    break;
                }
                let Ok((head, leftover)) = read_http_head(&mut stream, Duration::from_secs(2), MAX_HTTP_HEAD_BYTES) else {
                    continue;
                };
                let auth_ok = head
                    .headers
                    .get("authorization")
                    .and_then(|v| v.strip_prefix("Bearer "))
                    .is_some_and(|tok| ct_eq(tok.as_bytes(), expected_key.as_bytes()));
                if !auth_ok {
                    write_http_json_error(&mut stream, "401 Unauthorized", "unauthorized", "bad worker auth");
                    continue;
                }
                let len = head.content_length.unwrap_or(0);
                let mut body = leftover;
                let mut tmp = [0u8; 4096];
                while body.len() < len {
                    match stream.read(&mut tmp) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => body.extend_from_slice(&tmp[..n]),
                    }
                }
                body.truncate(len);
                let req_json: Value = serde_json::from_slice(&body).unwrap_or_default();
                let is_stream = req_json.get("stream").and_then(Value::as_bool).unwrap_or(false);
                let has_tools = req_json.get("tools").and_then(Value::as_array).is_some_and(|a| !a.is_empty());

                if is_stream {
                    // Use chunked transfer encoding just like llama.cpp HTTP server can.
                    let head_bytes = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(head_bytes);
                    let chunks = [
                        format!("data: {{\"id\":\"c1\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"Xin \"}},\"finish_reason\":null}}]}}\n\n"),
                        format!("data: {{\"id\":\"c1\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"chào\"}},\"finish_reason\":null}}]}}\n\n"),
                        format!("data: {{\"id\":\"c1\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n"),
                        "data: {\"choices\":[],\"timings\":{\"predicted_per_second\":7.5}}\n\n".to_owned(),
                        "data: [DONE]\n\n".to_owned(),
                    ];
                    for part in chunks {
                        let frame = format!("{:x}\r\n{part}\r\n", part.len());
                        let _ = stream.write_all(frame.as_bytes());
                        let _ = stream.flush();
                    }
                    let _ = stream.write_all(b"0\r\n\r\n");
                    let _ = stream.flush();
                } else if has_tools {
                    let resp = json!({
                        "id": "t1",
                        "model": expected_model,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_local_time",
                                        "arguments": "{\"format\":\"short\"}"
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }]
                    });
                    write_http_json_ok(&mut stream, &serde_json::to_vec(&resp).unwrap());
                } else {
                    let resp = json!({
                        "id": "n1",
                        "model": expected_model,
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "OK-NONSTREAM" },
                            "finish_reason": "stop"
                        }]
                    });
                    write_http_json_ok(&mut stream, &serde_json::to_vec(&resp).unwrap());
                }
            }
        });
        (addr, stop, handle)
    }

    fn stop_mock_worker(addr: SocketAddr, stop: &AtomicBool, handle: JoinHandle<()>) {
        stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&addr, Duration::from_millis(200));
        let _ = handle.join();
    }

    #[test]
    fn fork_promotion_preserves_worker_on_stale_epoch_and_rebinds_only_after_acceptance() {
        let controller = LocalServeController::new();
        let staging = LocalServeController::new();
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, 1));
        let epoch = controller.attach_mock_worker(addr, "old", "base", &"a".repeat(64));
        staging.attach_mock_worker(addr, "new", "next", &"b".repeat(64));
        assert!(controller.publish_fork(&staging, epoch + 1, "p", "c".into()).is_err());
        assert_eq!(controller.status_with_runtime(true).unwrap().snapshot_id.as_deref(), Some("base"));
        assert_eq!(controller.fork_origin("p"), None);
        controller.publish_fork(&staging, epoch, "p", "c".into()).unwrap();
        staging.shutdown();
        assert_eq!(controller.status_with_runtime(true).unwrap().snapshot_id.as_deref(), Some("next"));
        assert_eq!(controller.fork_origin("p").as_deref(), Some("c"));
        assert_eq!(controller.fork_origin("q"), None);
        assert!(controller.current_worker_target(Some(epoch)).is_err());
        controller.shutdown();
        assert_eq!(controller.fork_origin("p"), None);
    }

    #[test]
    fn model_probe_reads_only_matching_runtime_and_ignores_training_context() {
        let mut t = RuntimeTelemetrySnapshot::launch(&Command::new("test"));
        let models = json!({"data": [
            {"id":"other", "backend":"cuda"},
            {"id":"selected", "meta":{"n_ctx_train":8192,"n_gpu_layers":3}}
        ]});
        assert!(matching_model(&models, "missing").is_none());
        t.observe(matching_model(&models, "selected").unwrap());
        assert_eq!(t.backend_actual, "unknown");
        assert_eq!(t.context_actual, None);
        assert_eq!(t.gpu_layers_actual, Some(3));
        t.observe_headers(&HashMap::from([
            ("x-llama-backend".into(), "Metal".into()),
            ("x-llama-ctx-size".into(), "1024".into()),
        ]));
        assert_eq!(t.backend_actual, "metal");
        assert_eq!(t.context_actual, Some(1024));
        assert!(!t.backend_fallback_detected);
        let wire = serde_json::to_value(t).unwrap();
        assert_eq!(wire["kvCacheDtypeActual"], "unknown");
        assert!(wire["peakVramMb"].is_null());
    }

    #[test]
    fn timings_extract_rates_without_confusing_prefill_with_ttft() {
        let mut t = RuntimeTelemetrySnapshot::launch(&Command::new("test"));
        t.observe(&json!({"timings":{"prompt_ms":20,"prompt_n":3,"predicted_per_second":8.5}}));
        assert_eq!(t.prefill_tok_per_s, Some(150.0));
        assert_eq!(t.decode_tok_per_s, Some(8.5));
        assert_eq!(t.ttft_ms, None);
        t.observe(&json!({"timings":{"prompt_per_second":99}}));
        assert_eq!(t.prefill_tok_per_s, Some(99.0));
    }

    #[test]
    fn missing_observations_do_not_invent_gpu_or_context() {
        let mut t = RuntimeTelemetrySnapshot::launch(Command::new("test").args(["--ctx-size", "512"]));
        t.observe(&json!({"choices":[]}));
        t.sample(parse_proc_memory_texts(None, Some("VmHWM: 2048 kB")));
        assert_eq!(t.peak_rss_mb, Some(2.0));
        assert_eq!((t.context_requested, t.context_actual), (Some(512), None));
        assert_eq!((t.peak_vram_mb, t.free_vram_mb, t.gpu_layers_actual), (None, None, None));
        assert_eq!(t.backend_actual, "unknown");
        assert_eq!(t.kv_cache_dtype_actual, "unknown");
        assert!(!t.backend_fallback_detected && !t.kv_cache_fallback_detected);
    }

    #[test]
    fn silent_fallback_requires_concrete_observations() {
        let mut t = RuntimeTelemetrySnapshot::launch(Command::new("test").args([
            "--backend", "cuda", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        ]));
        t.observe(&json!({"backend":"unknown","kv_cache_dtype":"unsupported"}));
        assert!(!t.backend_fallback_detected && !t.kv_cache_fallback_detected);
        t.observe(&json!({"model_info":{"backend":"cpu","kv_cache_dtype":"f16"}}));
        assert!(t.backend_fallback_detected && t.kv_cache_fallback_detected);
        assert!(t.fallback_reason.is_some());
    }

    #[test]
    fn proc_memory_parser_reads_pss_and_rss_kib() {
        let smaps = "Rss: 102400 kB\nPss: 84210 kB\nShared_Clean: 1200 kB\n";
        let status = "Name:\tllama-server\nVmRSS:\t  102400 kB\n";
        let mem = parse_proc_memory_texts(Some(smaps), Some(status));
        assert_eq!(mem.pss_bytes, Some(84210 * 1024));
        assert_eq!(mem.rss_bytes, Some(102400 * 1024));
        assert_eq!(parse_proc_memory_texts(None, None), ProcessMemory::default());
    }

    #[test]
    fn workspace_gguf_resolution_verifies_check_id_magic_and_sha256() {
        let base = std::env::temp_dir().join(format!("df_v11_gguf_test_{}", Uuid::new_v4().simple()));
        let dir_name = "smollm2-test";
        let snap_dir = base.join("studio").join("hf").join("models").join(dir_name);
        fs::create_dir_all(&snap_dir).unwrap();

        let mut gguf_bytes = Vec::new();
        gguf_bytes.extend_from_slice(b"GGUF");
        gguf_bytes.extend_from_slice(&3u32.to_le_bytes());
        gguf_bytes.extend_from_slice(&1u64.to_le_bytes());
        gguf_bytes.extend_from_slice(&2u64.to_le_bytes());
        gguf_bytes.extend_from_slice(&[0xAB; 32]);
        let gguf_sha = format!("{:x}", Sha256::digest(&gguf_bytes));
        fs::write(snap_dir.join("model.gguf"), &gguf_bytes).unwrap();

        let manifest = serde_json::to_vec(&json!({
            "kind": "model",
            "repo_id": "test/smol",
            "files": [{
                "path": "model.gguf",
                "size": gguf_bytes.len(),
                "sha256": gguf_sha
            }]
        }))
        .unwrap();
        fs::write(snap_dir.join("manifest.json"), &manifest).unwrap();

        let mut check_hasher = Sha256::new();
        check_hasher.update(dir_name.as_bytes());
        check_hasher.update(b"\0");
        check_hasher.update(&manifest);
        let check_id = format!("{:x}", check_hasher.finalize());

        let verified = resolve_verified_gguf(&base, &check_id).unwrap();
        assert_eq!(verified.model_id, format!("df-{gguf_sha}"));
        assert!(resolve_verified_gguf(&base, &"a".repeat(64)).is_err());

        // Corrupt GGUF magic -> rejected.
        let mut corrupt = gguf_bytes.clone();
        corrupt[0] = b'X';
        fs::write(snap_dir.join("model.gguf"), &corrupt).unwrap();
        assert!(resolve_verified_gguf(&base, &check_id).is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn registered_file_and_folder_require_matching_id_and_valid_header() {
        let base = std::env::temp_dir().canonicalize().unwrap().join(Uuid::new_v4().to_string());
        let folder = base.join("external");
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join("test.gguf");
        let registry = base.join("model_registry.json");
        let id = format!("{:x}", Sha256::digest(format!("external\0{}", path.display())));
        let bytes = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &1u64.to_le_bytes(), &1u64.to_le_bytes()].concat();
        fs::write(&path, &bytes).unwrap();
        assert!(resolve_external(&registry, &id).is_err());
        for root in [&path, &folder] {
            fs::write(&registry, json!({"paths": [root]}).to_string()).unwrap();
            let model = resolve_external(&registry, &id).unwrap();
            assert_eq!(model.model_id, format!("df-{:x}", Sha256::digest(&bytes)));
            assert_eq!(model.gguf_path, path.canonicalize().unwrap());
            assert!(resolve_external(&registry, "arbitrary/path.gguf").is_err());
        }
        fs::write(&path, [0; 32]).unwrap();
        assert!(resolve_external(&registry, &id).is_err());
        fs::write(&path, []).unwrap();
        assert!(resolve_external(&registry, &id).is_err());
        #[cfg(unix)]
        {
            fs::remove_file(&path).unwrap();
            fs::write(base.join("outside.gguf"), &bytes).unwrap();
            std::os::unix::fs::symlink(base.join("outside.gguf"), &path).unwrap();
            assert!(resolve_external(&registry, &id).is_err());
        }
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn global_manifest_requires_bound_id_and_matching_content() {
        let root = std::env::temp_dir().join(Uuid::new_v4().to_string());
        let folder = root.join("snapshot");
        fs::create_dir_all(&folder).unwrap();
        let bytes = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &1u64.to_le_bytes(), &1u64.to_le_bytes()].concat();
        let path = folder.join("model.gguf");
        fs::write(&path, &bytes).unwrap();
        let manifest = json!({"kind":"model", "files":[{
            "path":"model.gguf", "size":bytes.len(), "sha256":format!("{:x}", Sha256::digest(&bytes))
        }]}).to_string();
        fs::write(folder.join("manifest.json"), &manifest).unwrap();
        let id = format!("{:x}", Sha256::digest(format!("snapshot\0{manifest}")));
        assert!(resolve_manifest_gguf(&root, &id).is_ok());
        assert!(resolve_manifest_gguf(&root, &"a".repeat(64)).is_err());
        let mut changed = bytes;
        changed[8] = 2;
        fs::write(path, changed).unwrap();
        assert!(resolve_manifest_gguf(&root, &id).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn runtime_binary_resolution_rejects_bad_name_or_missing() {
        let base = std::env::temp_dir().join(format!("df_v11_bin_test_{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&base).unwrap();
        let wrong = base.join("python3");
        fs::write(&wrong, b"not-llama").unwrap();
        assert!(resolve_runtime_binary_from_pinned(None, None, Some(&wrong), None).is_err());
        assert!(resolve_runtime_binary_from_pinned(None, None, None, None).is_err());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn chat_gateway_binds_only_ipv4_loopback() {
        let addr = bind_chat_gateway().unwrap().local_addr().unwrap();
        assert_eq!(addr.ip(), Ipv4Addr::LOCALHOST);
    }

    #[test]
    fn tool_probe_requires_the_requested_structured_call() {
        for reason in ["stop", "tool_calls"] {
            assert!(!matches_time_probe(&json!({"finish_reason": reason, "message": {"content": "OK"}})));
        }
        let mut choice = json!({"message":{"tool_calls":[{
            "id":"call_1", "type":"function",
            "function":{"name":"get_local_time", "arguments":"{}"}
        }]}});
        assert!(!matches_time_probe(&choice));
        choice["message"]["tool_calls"][0]["function"]["arguments"] = json!(r#"{"format":"short"}"#);
        assert!(matches_time_probe(&choice));
        choice["message"]["tool_calls"][0]["function"]["name"] = json!("other");
        assert!(!matches_time_probe(&choice));
    }

    #[test]
    fn gateway_auth_isolation_and_nonstream_are_quiet() {
        // Capture both process streams, including output from gateway threads.
        if std::env::var_os("DF_TEST_GATEWAY_CHILD").is_none() {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", concat!(module_path!(), "::gateway_auth_isolation_and_nonstream_are_quiet")
                    .split_once("::").unwrap().1, "--nocapture"])
                .env("DF_TEST_GATEWAY_CHILD", "1")
                .output().unwrap();
            assert!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            for bytes in [&output.stdout, &output.stderr] {
                let logs = String::from_utf8_lossy(bytes);
                for marker in ["df_local_", "wrong-key-marker", "private-body-marker", "mock-worker-marker"] {
                    assert!(!logs.contains(marker), "gateway logged sensitive input");
                }
            }
            return;
        }
        let sha = "b".repeat(64);
        let model = format!("df-{sha}");
        let (worker, stop, handle) = start_mock_worker("mock-worker-marker", &model);
        let clip = Arc::new(MockClipboard::default());
        let controller = controller_with_clipboard(Arc::clone(&clip));
        let epoch = controller.attach_mock_worker(worker, "mock-worker-marker", &"c".repeat(64), &sha);
        let listener = controller.http_start(Some(epoch)).unwrap();
        let profile = controller.copy_profile(Some(epoch), None).unwrap();
        let key = extract_bearer_from_clipboard(clip.written.lock().unwrap().last().unwrap());
        assert!(!serde_json::to_string(&profile).unwrap().contains(&key));
        let request = |route: &str, token: &str, body: &str| {
            let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, listener.port)).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            write!(stream, "{route} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            assert!(!response.contains(token) && !response.contains("private-body-marker"));
            response
        };
        assert!(request("GET /v1/models", "wrong-key-marker", "").starts_with("HTTP/1.1 401"));
        for route in ["GET /workspace", "POST /v1/workspace", "POST /v1/training", "POST /mcp",
                      "GET /v1/mcp", "POST /v1/models", "GET /v1/chat/completions"] {
            assert!(request(route, &key, "").starts_with("HTTP/1.1 404"), "{route}");
        }
        let chat = "POST /v1/chat/completions";
        let mut payload = json!({"model":model, "stream":false,
            "messages":[{"role":"user","content":"private-body-marker"}]});
        let response = request(chat, &key, &payload.to_string());
        assert!(response.starts_with("HTTP/1.1 200"));
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(reply["model"], model);
        assert_eq!(reply["choices"][0]["message"]["content"], "OK-NONSTREAM");
        payload["model"] = json!("other");
        assert!(request(chat, &key, &payload.to_string()).starts_with("HTTP/1.1 400"));
        assert_eq!(controller.revoke_profile(Some(profile.profile_id)).unwrap().revoked_count, 1);
        for route in ["GET /v1/models", chat] {
            assert!(request(route, &key, "").starts_with("HTTP/1.1 401"));
        }
        controller.shutdown();
        stop_mock_worker(worker, &stop, handle);
    }

    #[test]
    fn chat_stream_and_http_gateway_end_to_end_with_mock_worker() {
        let sha = "b".repeat(64);
        let snap_id = "c".repeat(64);
        let worker_key = "worker_secret_123";
        let model_id = format!("df-{sha}");
        let (worker_addr, stop_flag, worker_handle) = start_mock_worker(worker_key, &model_id);

        let clip = Arc::new(MockClipboard::default());
        let controller = controller_with_clipboard(Arc::clone(&clip));
        let epoch = controller.attach_mock_worker(worker_addr, worker_key, &snap_id, &sha);

        // 1) Chat streaming emits exact LocalChatShell sequence (bound -> deltas -> stop matching last_delta -> end -> owner).
        let sink = VecChatSink::new();
        let outcome = controller
            .chat_send_with_sink(epoch, &snap_id, "Chào", 7, &sink)
            .unwrap();
        assert!(outcome.completed);
        let telemetry = outcome.runtime_telemetry.unwrap();
        assert!(telemetry.ttft_ms.is_some());
        assert_eq!(telemetry.decode_tok_per_s, Some(7.5));
        assert_eq!(controller.status_with_runtime(true).unwrap().runtime_telemetry, Some(telemetry));
        let events = sink.take();
        assert!(matches!(events[0], ChatStreamEvent::Bound { .. }));
        assert!(matches!(
            &events[1],
            ChatStreamEvent::Snapshot { view: StreamView { receipt: Some(1), kind: Some("delta"), last_delta }, ui_state: "receiving", .. }
                if last_delta == "Xin "
        ));
        assert!(matches!(
            &events[2],
            ChatStreamEvent::Snapshot { view: StreamView { receipt: Some(2), kind: Some("delta"), last_delta }, ui_state: "receiving", .. }
                if last_delta == "chào"
        ));
        assert!(matches!(
            &events[3],
            ChatStreamEvent::Snapshot { view: StreamView { receipt: Some(3), kind: Some("stop"), last_delta }, ui_state: "receiving", .. }
                if last_delta == "chào"
        ));
        assert!(matches!(
            &events[4],
            ChatStreamEvent::Snapshot { view: StreamView { receipt: Some(4), kind: Some("end"), last_delta }, ui_state: "wire_ended", .. }
                if last_delta == "chào"
        ));
        assert!(matches!(
            &events[5],
            ChatStreamEvent::Owner { reason: "stop", worker_done: true, drained: true, .. }
        ));

        // 2) Start HTTP gateway & verify clipboard failure fails closed (key not activated).
        let listener = controller.http_start(Some(epoch)).unwrap();
        assert_ne!(listener.port, worker_addr.port());
        clip.should_fail.store(true, Ordering::SeqCst);
        assert!(controller.copy_profile(Some(epoch), Some("hermes".into())).is_err());
        assert_eq!(controller.active_keys.lock().unwrap().len(), 0);

        // 3) Copy profile succeeds -> issue key only in clipboard, never in IPC response.
        clip.should_fail.store(false, Ordering::SeqCst);
        let copied = controller.copy_profile(Some(epoch), Some("hermes".into())).unwrap();
        assert!(copied.copied);
        let clip_text = clip.written.lock().unwrap().last().cloned().unwrap();
        let api_key = extract_bearer_from_clipboard(&clip_text);

        // 4) Unauthenticated request -> 401; authenticated GET /v1/models -> 200; stream POST -> incremental SSE; probe_tools -> tool call.
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, listener.port));
        let mut unauth = TcpStream::connect(addr).unwrap();
        unauth.write_all(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").unwrap();
        let mut raw_unauth = String::new();
        unauth.read_to_string(&mut raw_unauth).unwrap();
        assert!(raw_unauth.starts_with("HTTP/1.1 401"));

        let mut models_req = TcpStream::connect(addr).unwrap();
        write!(
            models_req,
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {api_key}\r\nConnection: close\r\n\r\n"
        ).unwrap();
        let mut models_resp = String::new();
        models_req.read_to_string(&mut models_resp).unwrap();
        assert!(models_resp.starts_with("HTTP/1.1 200") && models_resp.contains(&model_id));

        let req_body = serde_json::to_vec(&json!({
            "model": model_id,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        })).unwrap();
        let mut stream_req = TcpStream::connect(addr).unwrap();
        write!(
            stream_req,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {api_key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            req_body.len()
        ).unwrap();
        stream_req.write_all(&req_body).unwrap();
        let mut sse_resp = String::new();
        stream_req.read_to_string(&mut sse_resp).unwrap();
        assert!(sse_resp.contains("text/event-stream") && sse_resp.contains("Xin ") && sse_resp.contains("[DONE]"));

        // Oversized Content-Length -> 413.
        let mut big_req = TcpStream::connect(addr).unwrap();
        write!(
            big_req,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {api_key}\r\nContent-Length: 300000\r\nConnection: close\r\n\r\n"
        ).unwrap();
        let mut big_resp = String::new();
        big_req.read_to_string(&mut big_resp).unwrap();
        assert!(big_resp.starts_with("HTTP/1.1 413"));

        let tool_probe = controller.probe_tools(Some(epoch)).unwrap();
        assert!(tool_probe.supported && tool_probe.tool_calls_count == 1);
        assert_eq!(tool_probe.tool_names, vec!["get_local_time".to_owned()]);

        // 5) stop_http closes port & revokes keys WITHOUT unloading worker.
        let stop_receipt = controller.http_stop(epoch, Some(listener.listener_epoch)).unwrap();
        assert!(stop_receipt.listener_closed && stop_receipt.port_released);
        assert!(TcpStream::connect_timeout(&addr, Duration::from_millis(150)).is_err());
        assert_eq!(controller.active_keys.lock().unwrap().len(), 0);
        let status_after_stop = controller.status_with_runtime(false).unwrap();
        assert!(status_after_stop.loaded && !status_after_stop.http_serving);

        // 6) Cancel quiescence works safely even when idle on current epoch.
        let cancel_receipt = controller.chat_cancel(epoch, 99).unwrap();
        assert!(cancel_receipt.quiescent && cancel_receipt.drained);

        // 7) Quit stops everything cleanly.
        let quit = controller.quit().unwrap();
        assert!(quit.worker_exited && quit.owner_retired);
        assert!(!controller.status_with_runtime(false).unwrap().loaded);
        assert!(mpsc::channel::<()>().0.send(()).is_ok());

        stop_mock_worker(worker_addr, &stop_flag, worker_handle);
    }

    #[test]
    fn runtime_fallback_prefers_user_install_and_checks_digest() {
        let home = std::env::temp_dir().join(Uuid::new_v4().to_string());
        let dir = home.join(if cfg!(windows) { "DataForge/runtime" } else { ".dataforge/runtime" });
        fs::create_dir_all(&dir).unwrap();
        let bin = dir.join(expected_runtime_filename());
        fs::write(&bin, b"user").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::write(home.join(expected_runtime_filename()), b"system").unwrap();
        let found = resolve_runtime_fallback(Some(&home), &[&home], None).unwrap();
        assert_eq!(found.path, bin);
        assert!(resolve_runtime_fallback(Some(&home), &[], Some(&"0".repeat(64))).is_err());
        fs::remove_dir_all(home).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn runtime_system_link_requires_named_executable_and_matching_digest() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let base = std::env::temp_dir().join(Uuid::new_v4().to_string());
        let dir = base.join("Cellar");
        fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("llama-server");
        let link = base.join("llama-server");
        fs::write(&bin, b"runtime").unwrap();
        symlink(&bin, &link).unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(resolve_runtime_fallback(None, &[&base], None).is_err());
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        let found = resolve_runtime_fallback(None, &[&base], None).unwrap();
        assert_eq!(found.path, fs::canonicalize(&bin).unwrap());
        assert!(resolve_runtime_fallback(None, &[&base], Some(&"0".repeat(64))).is_err());
        assert!(matches!(resolve_runtime_binary_from_pinned(None, None, Some(&link), None),
            Err(RuntimeLookupError::Invalid(_))));
        let other = dir.join("other");
        fs::rename(&bin, &other).unwrap();
        symlink(&other, &bin).unwrap();
        assert!(resolve_runtime_fallback(None, &[&base], None).is_err());
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn runtime_binary_computes_sha256_and_enforces_pinned_digest() {
        let base = std::env::temp_dir().join(format!("df_v121_sha_test_{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&base).unwrap();
        let bin = base.join(expected_runtime_filename());
        let payload = b"#!/bin/sh\necho llama\n";
        fs::write(&bin, payload).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&bin).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&bin, perms).unwrap();
        }
        let expected_sha = format!("{:x}", Sha256::digest(payload));

        // Unpinned mode computes and returns observed SHA-256.
        let unpinned = resolve_runtime_binary_from_pinned(None, None, Some(&bin), None).unwrap();
        assert_eq!(unpinned.sha256, expected_sha);

        // Matching pinned digest succeeds.
        let pinned_ok = resolve_runtime_binary_from_pinned(
            None,
            None,
            Some(&bin),
            Some(&expected_sha),
        )
        .unwrap();
        assert_eq!(pinned_ok.sha256, expected_sha);

        // Mismatched or malformed pinned digest fails closed.
        let wrong_sha = "a".repeat(64);
        assert!(resolve_runtime_binary_from_pinned(None, None, Some(&bin), Some(&wrong_sha)).is_err());
        assert!(resolve_runtime_binary_from_pinned(None, None, Some(&bin), Some("not-hex")).is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn cross_os_memory_parsers_and_fallback() {
        assert_eq!(parse_ps_rss_kib("  2048 \n"), Some(2048 * 1024));
        assert_eq!(parse_ps_rss_kib(""), None);
        assert_eq!(parse_ps_rss_kib("RSS\n2048"), None);
        assert_eq!(parse_ps_rss_kib("-10"), None);

        assert_eq!(parse_windows_working_set_bytes("  4194304 \r\n"), Some(4194304));
        assert_eq!(parse_windows_working_set_bytes(""), None);
        assert_eq!(parse_windows_working_set_bytes("bad"), None);

        // Invalid PID 0 returns unavailable/empty memory, never fabricated VRAM.
        assert_eq!(read_process_memory(0), ProcessMemory::default());
        let mut t = RuntimeTelemetrySnapshot::launch(&Command::new("test"));
        t.sample(ProcessMemory {
            pss_bytes: None,
            rss_bytes: Some(8 * 1048576),
            peak_rss_bytes: None,
        });
        assert_eq!(t.peak_rss_mb, Some(8.0));
        assert_eq!(t.peak_vram_mb, None);
        assert_eq!(t.memory_status, "unavailable");
    }

    #[test]
    fn stream_truncation_marks_outcome_and_emits_length_wire_cut() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let worker_addr = listener.local_addr().unwrap();
        let worker_key = "worker_trunc_key";
        let snap_id = "d".repeat(64);
        let sha = "e".repeat(64);

        let handle = thread::spawn(move || {
            for idx in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let (head, leftover) =
                    read_http_head(&mut stream, Duration::from_secs(2), MAX_HTTP_HEAD_BYTES).unwrap();
                let req_len = head.content_length.unwrap_or(0);
                let mut drained = leftover.len();
                let mut req_buf = [0u8; 4096];
                while drained < req_len {
                    match stream.read(&mut req_buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => drained += n,
                    }
                }
                let head_bytes = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(head_bytes);
                if idx == 0 {
                    // Valid first delta followed by an oversized delta (> MAX_STREAM_DELTA_BYTES) and a deceptive "stop".
                    let big = "A".repeat(MAX_STREAM_DELTA_BYTES + 1);
                    let c1 = r#"data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}"#;
                    let c2 = format!(r#"data: {{"choices":[{{"delta":{{"content":"{big}"}},"finish_reason":null}}]}}"#);
                    let c3 = r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#;
                    let body = format!("{c1}\n\n{c2}\n\n{c3}\n\ndata: [DONE]\n\n");
                    let _ = stream.write_all(body.as_bytes());
                } else {
                    // First delta itself exceeds limit -> receipt == 0, Revoked + truncated.
                    let big = "B".repeat(MAX_STREAM_DELTA_BYTES + 1);
                    let c1 = format!(r#"data: {{"choices":[{{"delta":{{"content":"{big}"}},"finish_reason":"stop"}}]}}"#);
                    let body = format!("{c1}\n\ndata: [DONE]\n\n");
                    let _ = stream.write_all(body.as_bytes());
                }
                let _ = stream.flush();
                let _ = stream.shutdown(Shutdown::Write);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut eof_buf = [0u8; 256];
                while matches!(stream.read(&mut eof_buf), Ok(n) if n > 0) {}
            }
        });

        let clip = Arc::new(MockClipboard::default());
        let controller = controller_with_clipboard(clip);
        let epoch = controller.attach_mock_worker(worker_addr, worker_key, &snap_id, &sha);

        // Case 1: Truncation after non-empty delta forces length / wire_cut and truncated=true, completed=false.
        let sink1 = VecChatSink::new();
        let outcome1 = controller
            .chat_send_with_sink(epoch, &snap_id, "hi", 1, &sink1)
            .unwrap();
        assert!(outcome1.truncated);
        assert!(!outcome1.completed);
        let events1 = sink1.take();
        assert!(events1.iter().any(|ev| matches!(
            ev,
            ChatStreamEvent::Snapshot {
                view: StreamView { kind: Some("length"), .. },
                ui_state: "receiving",
                ..
            }
        )));
        assert!(events1.iter().any(|ev| matches!(
            ev,
            ChatStreamEvent::Snapshot {
                view: StreamView { kind: Some("end"), .. },
                ui_state: "wire_cut",
                ..
            }
        )));
        assert!(events1.iter().any(|ev| matches!(
            ev,
            ChatStreamEvent::Owner { reason: "length", .. }
        )));

        // Case 2: First delta exceeds limit -> Revoked and truncated=true, completed=false.
        let sink2 = VecChatSink::new();
        let outcome2 = controller
            .chat_send_with_sink(epoch, &snap_id, "hi", 2, &sink2)
            .unwrap();
        assert!(outcome2.truncated);
        assert!(!outcome2.completed);
        assert!(matches!(sink2.take().last(), Some(ChatStreamEvent::Revoked { .. })));

        handle.join().unwrap();
    }

    #[test]
    fn worker_startup_failure_classifies_template_oom_and_incompatible_model() {
        let (kind, hint) = classify_worker_startup_error(
            "common_chat_templates_init: failed to parse chat template: Undefined variable: target_lang",
        );
        assert_eq!(kind, WorkerStartupFailureKind::ChatTemplateError);
        assert!(hint.contains("target_lang"));
        assert!(hint.contains("not auto-changed"));

        let (kind_jinja, hint_jinja) =
            classify_worker_startup_error("minja: jinja template error while applying chat template");
        assert_eq!(kind_jinja, WorkerStartupFailureKind::ChatTemplateError);
        assert!(hint_jinja.contains("not auto-changed"));

        let (kind_oom, _) =
            classify_worker_startup_error("llama_init_from_model: failed to allocate compute buffer (OOM)");
        assert_eq!(kind_oom, WorkerStartupFailureKind::OutOfMemory);

        let (kind_not_oom, _) =
            classify_worker_startup_error("model bloom filter room check exited");
        assert_eq!(kind_not_oom, WorkerStartupFailureKind::Unknown);

        let (kind_bad_model, _) =
            classify_worker_startup_error("gguf_init_from_file: invalid magic header in model");
        assert_eq!(kind_bad_model, WorkerStartupFailureKind::IncompatibleModel);

        let (kind_arch, _) =
            classify_worker_startup_error("llama_model_load: unknown model architecture: 'custom'");
        assert_eq!(kind_arch, WorkerStartupFailureKind::IncompatibleModel);
    }

    #[test]
    fn worker_exit_diagnostic_redacts_paths_tokens_ips_usernames_and_secrets() {
        let worker_key: SecretString = "df_worker_synthetic_key_123456".to_owned().into();
        let raw = concat!(
            "common_chat_templates_init: failed to load '/Users/alice_dev/My Models/plamo.gguf': ",
            "Undefined variable target_lang at http://192.168.10.20:8080/v1 ",
            "peer=100.64.1.9 ip=[2001:db8::1] user=alice_dev email=alice@example.org ",
            "Authorization: Bearer sk-synthSecretValue999 token=hf_FakeToken888 ",
            "api_key=raw_synth_key df_worker_synthetic_key_123456 ",
            "C:\\Users\\alice_dev\\models\\bad.gguf"
        );
        let d = format_worker_exit_diagnostic(raw, Some(&worker_key));
        assert_eq!(d.code, "DF624");
        assert!(d.summary.contains("chat_template_error"));
        assert!(d.summary.contains("target_lang"));
        assert!(d.summary.contains("not auto-changed"));
        for forbidden in [
            "alice_dev",
            "My Models",
            "plamo.gguf",
            "192.168.10.20",
            "100.64.1.9",
            "2001:db8::1",
            "alice@example.org",
            "sk-synthSecretValue999",
            "hf_FakeToken888",
            "raw_synth_key",
            "df_worker_synthetic_key_123456",
            "bad.gguf",
        ] {
            assert!(
                !d.summary.contains(forbidden),
                "leaked sensitive token {forbidden:?} in summary: {}",
                d.summary
            );
        }
    }

    #[test]
    fn worker_command_pipes_stderr_and_never_auto_swaps_chat_template() {
        let exe = Path::new("/tmp/fake-bin/llama-server");
        let model = Path::new("/tmp/fake-models/model.gguf");
        let key: SecretString = "df_worker_cmd_test_key".to_owned().into();
        let cmd = build_worker_command(exe, model, 8089, 2048, "df-test-model", &key).unwrap();
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().to_ascii_lowercase())
            .collect();
        for forbidden_flag in ["--chat-template", "--chat-template-file", "chatml", "target_lang"] {
            assert!(
                !args.iter().any(|a| a.contains(forbidden_flag)),
                "unexpected chat template override {forbidden_flag:?} in args: {args:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn stderr_tail_capture_bounds_output_and_reads_real_child_exit() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "i=0; while [ $i -lt 400 ]; do printf 'pad-%03d-xxxxxxxxxxxx\\n' $i >&2; i=$((i+1)); done; printf 'chat_template error: target_lang at /Users/alice_dev/m.gguf token=sk-synth999\\n' >&2; exit 2",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
        let mut child = ManagedChild::new(cmd.spawn().unwrap()).unwrap();
        let cap = StderrTailCapture::start(
            child.process.stderr.take().expect("piped stderr"),
            1024,
        );
        while matches!(child.try_wait(), Ok(None)) {
            thread::sleep(Duration::from_millis(10));
        }
        let tail = cap.read_lossy_bounded(Duration::from_secs(2));
        assert!(tail.len() <= 1024, "tail exceeded bound: {}", tail.len());
        let d = format_worker_exit_diagnostic(&tail, None);
        assert_eq!(d.code, "DF624");
        assert!(d.summary.contains("chat_template_error"));
        assert!(d.summary.contains("target_lang"));
        assert!(!d.summary.contains("alice_dev"));
        assert!(!d.summary.contains("sk-synth999"));
    }
}
