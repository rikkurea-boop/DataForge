pub mod cli_fast;
mod cli_sidecar_passthrough;
pub mod mcp;
pub mod mcp_setup;
#[allow(dead_code)]
mod mcp_research;
mod live_ipc;
mod discovery;
mod update_download;
mod bounded_json;
mod multimodal_commands;
mod hf_browser_commands;
mod local_runtime;
mod managed_llama;
mod local_serve_bridge;
mod local_serve_owner;
mod local_profile_clipboard;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod local_chat_v11;
mod behavior_commands;
mod research_map_commands;
mod research_agent_runner;
mod voice_stt;
mod impact_commands;
#[cfg(unix)]
mod process_tree;
pub mod secrets;
mod app_updater;
mod app_shutdown;
mod types;
mod diagnostics_preflight;
mod workspace_prefs;
mod sidecar_protocol;
mod convert_commands;
mod studio_commands;

use sidecar_protocol::{
    drain_stderr, encode_json_frame, parse_response, parse_strict_json, read_frames, validate_ready,
    StrictJson,
};
use studio_commands::*;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;
use uuid::Uuid;

#[cfg(test)]
use app_updater::GITHUB_RELEASE_API_URL;
use app_updater::TempUpdateDir;
pub use types::*;
use workspace_prefs::{
    SelectedSource,
    WorkspaceIdentity,
    WorkspacePreference,
    checked_workspace_path,
    has_initialized_workspace_layout,
    load_workspace_preference,
    record_recent_workspace,
    require_workspace_identity,
    select_source_for_workspace,
    selected_source_snapshot,
    update_workspace_preference,
    validate_workspace_selection,
    workspace_check_for,
    workspace_display_name,
    workspace_identity,
};
#[cfg(test)]
use workspace_prefs::update_workspace_preference_with;

const PROTOCOL: &str = "dataforge.desktop.v1";
const MAX_FRAME: usize = 1024 * 1024;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const WEIGHTS_OP_TIMEOUT: Duration = Duration::from_secs(60);
const URL_INSPECT_TIMEOUT: Duration = Duration::from_secs(30);
const HF_PULL_TIMEOUT: Duration = Duration::from_secs(14_400);
const EXPORT_TIMEOUT: Duration = Duration::from_secs(900);
const URL_IMPORT_TIMEOUT: Duration = Duration::from_secs(900);
const PLUGIN_INSTALL_TIMEOUT: Duration = Duration::from_secs(1800);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);
const SIDE_CAR_DIR: &str = "dataforge-sidecar";
#[cfg(target_os = "windows")]
const SIDE_CAR_EXECUTABLE: &str = "dataforge-sidecar.exe";
#[cfg(not(target_os = "windows"))]
const SIDE_CAR_EXECUTABLE: &str = "dataforge-sidecar";

const SOURCE_DROP_EXTENSIONS: &[&str] = &[
    ".txt", ".md", ".srt", ".vtt", ".ass", ".ssa", ".pdf", ".docx", ".pptx", ".wav", ".mp3",
    ".m4a", ".flac", ".aac", ".ogg", ".mp4", ".mov", ".mkv", ".webm",
];

const RESEARCH_DROP_EXTENSIONS: &[&str] = &[".tex", ".bib", ".rst", ".zip", ".gz", ".tgz", ".tar"];
const PAIRS_DROP_EXTENSIONS: &[&str] = &[".jsonl", ".csv", ".tsv"];
const MAX_DROPPED_SKIPPED_PREVIEW: usize = 20;

fn dropped_display_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().chars().take(240).collect::<String>())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "file".to_owned())
}

fn attach_dropped_skipped_files(mut payload: DroppedFilePayload, extra_paths: &[PathBuf]) -> DroppedFilePayload {
    if !extra_paths.is_empty() {
        payload.skipped_count = extra_paths.len();
        payload.skipped_files = extra_paths
            .iter()
            .take(MAX_DROPPED_SKIPPED_PREVIEW)
            .map(|path| dropped_display_name(path))
            .collect();
    }
    payload
}

fn classify_dropped_file_path(path: &Path) -> Result<DroppedFilePayload, DesktopDiagnostic> {
    let display_name = dropped_display_name(path);
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() {
        return Ok(DroppedFilePayload {
            display_name,
            suffix: String::new(),
            size_bytes: 0,
            kind: "unsupported".to_owned(),
            ..Default::default()
        });
    }
    if metadata.is_dir() {
        let mut has_safetensors = false;
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                let entry_path = entry.path();
                if !entry_path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                {
                    continue;
                }
                let Ok(entry_meta) = fs::symlink_metadata(&entry_path) else {
                    continue;
                };
                if entry_meta.file_type().is_symlink() || !entry_meta.is_file() {
                    continue;
                }
                has_safetensors = true;
                break;
            }
        }
        return Ok(DroppedFilePayload {
            display_name,
            suffix: String::new(),
            size_bytes: 0,
            kind: if has_safetensors {
                "weights".to_owned()
            } else {
                "directory".to_owned()
            },
            ..Default::default()
        });
    }
    if !metadata.is_file() {
        return Ok(DroppedFilePayload {
            display_name,
            suffix: String::new(),
            size_bytes: 0,
            kind: "unsupported".to_owned(),
            ..Default::default()
        });
    }
    let suffix = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| format!(".{}", extension.to_ascii_lowercase()))
        .unwrap_or_default();
    let kind = if SOURCE_DROP_EXTENSIONS.contains(&suffix.as_str()) {
        "source"
    } else if RESEARCH_DROP_EXTENSIONS.contains(&suffix.as_str()) {
        "research"
    } else if PAIRS_DROP_EXTENSIONS.contains(&suffix.as_str()) {
        "pairs"
    } else if suffix == ".safetensors" {
        "weights"
    } else {
        "unsupported"
    };
    Ok(DroppedFilePayload {
        display_name,
        suffix,
        size_bytes: metadata.len(),
        kind: kind.to_owned(),
        ..Default::default()
    })
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewDetail {
    #[serde(flatten)]
    pub summary: ReviewSummary,
    pub candidate: ReviewCandidateDetail,
    pub qa: ReviewQaDetail,
    pub decision: Option<ReviewDecisionDetail>,
    pub replacement: Option<ReviewReplacementDetail>,
    pub events: Vec<ReviewEventDetail>,
    pub provenance: BTreeMap<String, Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement_job_id: Option<String>,
}

#[derive(Debug)]
struct BridgeFault(&'static str);

impl BridgeFault {
    fn diagnostic(&self) -> DesktopDiagnostic {
        DesktopDiagnostic::new(self.0)
    }
}

#[derive(Debug)]
enum SidecarResponse {
    Success(Value),
    Diagnostic(BridgeFault, Option<PluginInvocationDiagnostic>),
}

type FrameMessage = Result<Option<Vec<u8>>, &'static str>;
type SidecarWrite = (Vec<u8>, SyncSender<Result<(), &'static str>>);

struct ManagedChild {
    process: Child,
    terminated: bool,
    #[cfg(unix)]
    tree: process_tree::ProcessTree,
    #[cfg(windows)]
    job: std::os::windows::io::OwnedHandle,
}

#[cfg(windows)]
fn resume_sidecar(process_id: u32) -> Result<(), BridgeFault> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::{
        Foundation::INVALID_HANDLE_VALUE,
        System::{Diagnostics::ToolHelp::*, Threading::*},
    };
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(BridgeFault("DF621"));
    }
    let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot) };
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = std::mem::size_of_val(&entry) as u32;
    let mut found = unsafe { Thread32First(snapshot.as_raw_handle(), &mut entry) };
    while found != 0 {
        if entry.th32OwnerProcessID == process_id {
            let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID) };
            if thread.is_null() {
                return Err(BridgeFault("DF621"));
            }
            let thread = unsafe { OwnedHandle::from_raw_handle(thread) };
            return if unsafe { ResumeThread(thread.as_raw_handle()) } == 1 {
                Ok(())
            } else {
                Err(BridgeFault("DF621"))
            };
        }
        found = unsafe { Thread32Next(snapshot.as_raw_handle(), &mut entry) };
    }
    Err(BridgeFault("DF621"))
}

impl ManagedChild {
    fn new(mut process: Child) -> Result<Self, BridgeFault> {
        #[cfg(unix)]
        let tree = match process_tree::ProcessTree::new(process.id()) {
            Ok(tree) => tree,
            Err(_) => {
                terminate_child(&mut process);
                return Err(BridgeFault("DF621"));
            }
        };
        #[cfg(windows)]
        let job = {
            use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
            use windows_sys::Win32::System::JobObjects::*;
            let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if raw.is_null() {
                terminate_child(&mut process);
                return Err(BridgeFault("DF621"));
            }
            let job = unsafe { OwnedHandle::from_raw_handle(raw) };
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if unsafe {
                SetInformationJobObject(
                    raw,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const _,
                    std::mem::size_of_val(&info) as u32,
                )
            } == 0
                || unsafe { AssignProcessToJobObject(raw, process.as_raw_handle()) } == 0
            {
                terminate_child(&mut process);
                return Err(BridgeFault("DF621"));
            }
            // Assign the suspended process before it can create descendants outside the job.
            if let Err(error) = resume_sidecar(process.id()) {
                unsafe {
                    TerminateJobObject(raw, 1);
                }
                terminate_child(&mut process);
                return Err(error);
            }
            job
        };
        Ok(Self {
            process,
            terminated: false,
            #[cfg(unix)]
            tree,
            #[cfg(windows)]
            job,
        })
    }

    pub(crate) fn pid(&self) -> u32 {
        self.process.id()
    }

    fn try_wait(&mut self) -> io::Result<Option<std::process::ExitStatus>> {
        self.process.try_wait()
    }

    fn terminate(&mut self) {
        if self.terminated {
            return;
        }
        #[cfg(unix)]
        {
            self.tree.terminate();
            unsafe { libc::kill(-(self.process.id() as i32), libc::SIGKILL); }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(
                    self.job.as_raw_handle(),
                    1,
                );
            }
        }
        let _ = self.process.kill();
        let _ = self.process.wait();
        self.terminated = true;
    }
}

#[derive(Default)]
struct SidecarControl {
    stopping: AtomicBool,
    process: Mutex<Option<(Arc<Mutex<ManagedChild>>, SyncSender<SidecarWrite>)>>,
}

impl SidecarControl {
    fn shutdown_until(&self, deadline: Instant) {
        self.stopping.store(true, Ordering::SeqCst);
        let process = self
            .process
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some((child, writes)) = process {
            let json = serde_json::json!({"protocol": PROTOCOL, "type": "request", "id": Uuid::new_v4().to_string(), "method": "shutdown", "payload": {}});
            let bytes = serde_json::to_vec(&json).expect("shutdown JSON");
            let mut frame = (bytes.len() as u32).to_be_bytes().to_vec();
            frame.extend(bytes);
            let (done, _) = mpsc::sync_channel(1);
            let _ = writes.try_send((frame, done));
            while Instant::now() < deadline {
                if child
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .try_wait()
                    .ok()
                    .flatten()
                    .is_some()
                {
                    break;
                }
                thread::sleep(
                    Duration::from_millis(10)
                        .min(deadline.saturating_duration_since(Instant::now())),
                );
            }
            child.lock().unwrap_or_else(|e| e.into_inner()).terminate();
        }
    }

    fn terminate(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        if let Some((child, _)) = self
            .process
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            child.lock().unwrap_or_else(|e| e.into_inner()).terminate();
        }
    }
}

struct Sidecar {
    session_id: String,
    child: Arc<Mutex<ManagedChild>>,
    writes: SyncSender<SidecarWrite>,
    frames: Receiver<FrameMessage>,
}

fn sidecar_forwarded_env_keys() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &[
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "APPDATA",
            "LOCALAPPDATA",
            "USERPROFILE",
            "COMSPEC",
            "PATHEXT",
            "PATH",
            "DATAFORGE_MODEL_STORE_DIR",
            "HF_HOME",
            "HUGGINGFACE_HUB_CACHE",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "VIRTUAL_ENV",
            "DATAFORGE_SECRET_BACKEND",
        ]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "HOME",
            "TMPDIR",
            "PATH",
            "LANG",
            "LC_ALL",
            "USER",
            "DATAFORGE_MODEL_STORE_DIR",
            "HF_HOME",
            "HUGGINGFACE_HUB_CACHE",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "VIRTUAL_ENV",
            "DATAFORGE_SECRET_BACKEND",
        ]
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        &[
            "HOME",
            "TMPDIR",
            "XDG_DATA_HOME",
            "XDG_CONFIG_HOME",
            "XDG_RUNTIME_DIR",
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "DBUS_SESSION_BUS_ADDRESS",
            "LANG",
            "PATH",
            "DATAFORGE_MODEL_STORE_DIR",
            "HF_HOME",
            "HUGGINGFACE_HUB_CACHE",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "VIRTUAL_ENV",
            "DATAFORGE_SECRET_BACKEND",
        ]
    }
}

// Classify one already-observed event; waiting and the original deadline stay in spawn.
fn classify_startup_frame(event: Result<FrameMessage, RecvTimeoutError>) -> Result<Vec<u8>, BridgeFault> {
    match event {
        Ok(Ok(Some(frame))) => Ok(frame),
        Ok(Ok(None)) => Err(BridgeFault("DF622")),
        Ok(Err(code)) => Err(BridgeFault(code)),
        Err(RecvTimeoutError::Timeout) => Err(BridgeFault("DF623")),
        Err(RecvTimeoutError::Disconnected) => Err(BridgeFault("DF622")),
    }
}

impl Sidecar {
    #[cfg(test)]
    fn spawn(executable: &Path) -> Result<Self, BridgeFault> {
        Self::spawn_with_timeout(executable, HANDSHAKE_TIMEOUT)
    }

    #[cfg(test)]
    fn spawn_with_timeout(
        executable: &Path,
        handshake_timeout: Duration,
    ) -> Result<Self, BridgeFault> {
        Self::spawn_until(executable, Instant::now() + handshake_timeout)
    }

    fn spawn_until(executable: &Path, deadline: Instant) -> Result<Self, BridgeFault> {
        Self::spawn_controlled(executable, deadline, None)
    }

    fn spawn_controlled(executable: &Path, deadline: Instant, control: Option<&SidecarControl>) -> Result<Self, BridgeFault> {
        // Keep creation and registration atomic with respect to close, without holding the RPC lock.
        let mut registration = control.map(|control| control.process.lock().unwrap_or_else(|e| e.into_inner()));
        if control.is_some_and(|control| control.stopping.load(Ordering::SeqCst)) { return Err(BridgeFault("DF628")); }
        if Instant::now() >= deadline {
            return Err(BridgeFault("DF623"));
        }
        if !executable.is_file() {
            return Err(BridgeFault("DF620"));
        }
        let mut command = Command::new(executable);
        command
            .env_clear()
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONUTF8", "1");
        for key in sidecar_forwarded_env_keys() {
            if let Some(value) = std::env::var_os(key) {
                command.env(key, value);
            }
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000 | windows_sys::Win32::System::Threading::CREATE_SUSPENDED);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|_| BridgeFault("DF621"))?;
        let mut child = ManagedChild::new(child)?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.process.stdin.take(), child.process.stdout.take(), child.process.stderr.take())
        else {
            child.terminate();
            return Err(BridgeFault("DF621"));
        };

        let (sender, frames) = mpsc::sync_channel(1);
        if thread::Builder::new()
            .name("dataforge-sidecar-stdout".to_owned())
            .spawn(move || read_frames(stdout, sender))
            .is_err()
        {
            child.terminate();
            return Err(BridgeFault("DF621"));
        }
        if thread::Builder::new()
            .name("dataforge-sidecar-stderr".to_owned())
            .spawn(move || drain_stderr(stderr))
            .is_err()
        {
            child.terminate();
            return Err(BridgeFault("DF621"));
        }

        let (writes, pending_writes) = mpsc::sync_channel::<SidecarWrite>(1);
        if thread::Builder::new()
            .name("dataforge-sidecar-stdin".to_owned())
            .spawn(move || {
                let mut stdin = stdin;
                while let Ok((frame, done)) = pending_writes.recv() {
                    let result = stdin
                        .write_all(&frame)
                        .and_then(|_| stdin.flush())
                        .map_err(|_| "DF625");
                    let failed = result.is_err();
                    let _ = done.send(result);
                    if failed {
                        break;
                    }
                }
            })
            .is_err()
        {
            child.terminate();
            return Err(BridgeFault("DF621"));
        }
        let child = Arc::new(Mutex::new(child));
        let mut sidecar = Self {
            session_id: Uuid::new_v4().to_string(),
            child,
            writes,
            frames,
        };
        if let Some(registration) = registration.as_mut() {
            if control.is_some_and(|control| control.stopping.load(Ordering::SeqCst)) {
                sidecar.force_reap();
                return Err(BridgeFault("DF628"));
            }
            **registration = Some((Arc::clone(&sidecar.child), sidecar.writes.clone()));
        }
        drop(registration);
        sidecar.write_json_until(
            &serde_json::json!({"protocol": PROTOCOL, "type": "hello"}),
            deadline,
            "DF623",
        )?;
        let frame = classify_startup_frame(
            sidecar.frames.recv_timeout(deadline.saturating_duration_since(Instant::now())),
        )?;
        if Instant::now() >= deadline {
            return Err(BridgeFault("DF623"));
        }
        validate_ready(&frame)?;
        Ok(sidecar)
    }

    fn write_json_until<T: Serialize + ?Sized>(
        &mut self,
        value: &T,
        deadline: Instant,
        timeout_code: &'static str,
    ) -> Result<(), BridgeFault> {
        let frame = encode_json_frame(value)?;
        let (done, result) = mpsc::sync_channel(1);
        let sent = if Instant::now() >= deadline {
            Err(BridgeFault(timeout_code))
        } else {
            self.writes
                .try_send((frame, done))
                .map_err(|_| BridgeFault("DF625"))
        };
        let result = sent.and_then(|()| {
            match result.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(Ok(())) => Ok(()),
                Ok(Err(code)) => Err(BridgeFault(code)),
                Err(RecvTimeoutError::Timeout) => Err(BridgeFault(timeout_code)),
                Err(RecvTimeoutError::Disconnected) => Err(BridgeFault("DF625")),
            }
        });
        let result = result.and_then(|()| {
            if Instant::now() >= deadline {
                Err(BridgeFault(timeout_code))
            } else {
                Ok(())
            }
        });
        if result.is_err() {
            self.force_reap();
        }
        result
    }

    fn request_with_timeout(
        &mut self,
        method: &'static str,
        timeout: Duration,
    ) -> Result<SidecarResponse, BridgeFault> {
        self.request_payload_with_timeout(method, &serde_json::json!({}), timeout)
    }

    #[cfg(test)]
    fn request(&mut self, method: &'static str) -> Result<Value, BridgeFault> {
        match self.request_with_timeout(method, REQUEST_TIMEOUT)? {
            SidecarResponse::Success(value) => Ok(value),
            SidecarResponse::Diagnostic(fault, _) => Err(fault),
        }
    }

    fn request_payload_with_timeout(
        &mut self,
        method: &'static str,
        payload: &Value,
        timeout: Duration,
    ) -> Result<SidecarResponse, BridgeFault> {
        self.request_payload_until(method, payload, Instant::now() + timeout)
    }

    fn request_payload_until(
        &mut self,
        method: &'static str,
        payload: &Value,
        deadline: Instant,
    ) -> Result<SidecarResponse, BridgeFault> {
        if self
            .child
            .lock().unwrap_or_else(|e| e.into_inner())
            .try_wait()
            .map_err(|_| BridgeFault("DF624"))?
            .is_some()
        {
            return Err(BridgeFault("DF624"));
        }
        let request_id = Uuid::new_v4().to_string();
        self.write_json_until(
            &SidecarRequest {
                protocol: PROTOCOL,
                message_type: "request",
                id: &request_id,
                method,
                payload,
            },
            deadline,
            "DF626",
        )?;
        let frame = match self
            .frames
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(Ok(Some(frame))) => frame,
            Ok(Ok(None)) => return Err(self.closed_code()),
            Ok(Err(code)) => return Err(BridgeFault(code)),
            Err(RecvTimeoutError::Timeout) => {
                self.force_reap();
                return Err(BridgeFault("DF626"));
            }
            Err(RecvTimeoutError::Disconnected) => return Err(self.closed_code()),
        };
        if Instant::now() >= deadline {
            self.force_reap();
            return Err(BridgeFault("DF626"));
        }
        parse_response(&frame, &request_id)
    }

    fn closed_code(&mut self) -> BridgeFault {
        match self.child.lock().unwrap_or_else(|e| e.into_inner()).try_wait() {
            Ok(Some(_)) => BridgeFault("DF624"),
            _ => BridgeFault("DF625"),
        }
    }

    fn graceful_shutdown(&mut self) -> Result<(), BridgeFault> {
        self.graceful_shutdown_until(Instant::now() + SHUTDOWN_TIMEOUT)
    }

    fn graceful_shutdown_until(&mut self, deadline: Instant) -> Result<(), BridgeFault> {
        let result = self.shutdown_until(deadline);
        if result.is_err() {
            self.force_reap();
        }
        result
    }

    fn shutdown_until(&mut self, deadline: Instant) -> Result<(), BridgeFault> {
        let request_id = Uuid::new_v4().to_string();
        self.write_json_until(
            &SidecarRequest {
                protocol: PROTOCOL,
                message_type: "request",
                id: &request_id,
                method: "shutdown",
                payload: &serde_json::json!({}),
            },
            deadline,
            "DF628",
        )?;
        let frame = match self
            .frames
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(Ok(Some(frame))) => frame,
            _ => return Err(BridgeFault("DF628")),
        };
        if !matches!(
            parse_response(&frame, &request_id),
            Ok(SidecarResponse::Success(_))
        ) {
            return Err(BridgeFault("DF628"));
        }
        loop {
            if Instant::now() >= deadline {
                return Err(BridgeFault("DF628"));
            }
            match self.child.lock().unwrap_or_else(|e| e.into_inner()).try_wait() {
                Ok(Some(_)) => return Ok(()),
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(
                        Duration::from_millis(10)
                            .min(deadline.saturating_duration_since(Instant::now())),
                    );
                }
                _ => return Err(BridgeFault("DF628")),
            }
        }
    }

    fn force_reap(&mut self) {
        self.child.lock().unwrap_or_else(|e| e.into_inner()).terminate();
    }
}

fn terminate_child(child: &mut Child) {
    #[cfg(unix)]
    unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL); }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill.exe").args(["/PID", &child.id().to_string(), "/T", "/F"])
            .creation_flags(0x0800_0000).stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        self.force_reap();
    }
}

fn sidecar_path(resource_dir: &Path) -> PathBuf {
    resource_dir.join(SIDE_CAR_DIR).join(SIDE_CAR_EXECUTABLE)
}

// The host advertises support only for its current child, not for the protocol ID.
fn vram_objective_capability(health: &Value) -> Result<bool, BridgeFault> {
    if health.get("state").and_then(Value::as_str) != Some("healthy")
        || !health.get("dataforge_version").and_then(Value::as_str)
            .is_some_and(|version| !version.trim().is_empty() && version.len() <= 32)
    {
        return Err(BridgeFault("DF627"));
    }
    Ok(health.get("vram_objective") == Some(&Value::Bool(true)))
}

fn checked_vram_payload(health: &Value, payload: &Value) -> Result<Value, BridgeFault> {
    let supported = vram_objective_capability(health)?;
    let mut checked = payload.as_object().ok_or(BridgeFault("DF618"))?.clone();
    match checked.get("objective") {
        None => {}
        Some(Value::String(value)) if value == "sft" => {
            if !supported { checked.remove("objective"); }
        }
        Some(Value::String(value)) if supported && matches!(value.as_str(), "dpo" | "orpo")
            && checked.get("target_family").map_or(true, |family| family == "text_causal") => {}
        _ => return Err(BridgeFault("DF618")),
    }
    Ok(Value::Object(checked))
}

#[cfg(test)]
mod vram_compatibility {
    use super::*;
    use serde_json::json;

    #[test]
    fn unsupported_child_cannot_receive_a_preference_or_explicit_sft() {
        for flag in [Value::Null, json!(false), json!(1), json!("true"), json!({})] {
            let health = json!({"state":"healthy","dataforge_version":"1.1","vram_objective":flag});
            let sft = json!({"base_model":"model","objective":"sft"});
            assert_eq!(checked_vram_payload(&health, &sft).unwrap(), json!({"base_model":"model"}));
            for objective in ["dpo","orpo","invalid"] {
                let p = json!({"base_model":"model","objective":objective});
                assert_eq!(checked_vram_payload(&health, &p).unwrap_err().0, "DF618");
            }
        }
        assert!(!vram_objective_capability(&json!({"state":"healthy","dataforge_version":"1.9"})).unwrap());
        for health in [json!({}), json!({"state":"offline","vram_objective":true}),
                       json!({"state":"healthy","dataforge_version":" ","vram_objective":true})] {
            assert_eq!(checked_vram_payload(&health, &json!({"base_model":"m"})).unwrap_err().0, "DF627");
        }
    }

    #[test]
    fn preference_requires_a_capable_causal_target() {
        let health = json!({"state":"healthy","dataforge_version":"1.0.0","vram_objective":true});
        for objective in ["dpo","orpo"] {
            let p = json!({"base_model":"model","objective":objective});
            assert_eq!(checked_vram_payload(&health, &p).unwrap(), p);
            for family in ["text_mlx","text_seq2seq"] {
                let q = json!({"base_model":"model","target_family":family,"objective":objective});
                assert_eq!(checked_vram_payload(&health, &q).unwrap_err().0, "DF618");
            }
        }
    }
}

struct Bridge {
    child: Option<Sidecar>,
    control: Arc<SidecarControl>,
    status: BackendStatus,
    initial_attempted: bool,
    ever_connected: bool,
    restart_attempted: bool,
    last_plugin_invocation_diagnostic: Option<PluginInvocationDiagnostic>,
}

impl Default for Bridge {
    fn default() -> Self {
        Self {
            child: None,
            control: Arc::new(SidecarControl::default()),
            status: BackendStatus::default(),
            initial_attempted: false,
            ever_connected: false,
            restart_attempted: false,
            last_plugin_invocation_diagnostic: None,
        }
    }
}

impl Bridge {
    fn start(&mut self, executable: &Path) -> Result<(), BridgeFault> {
        if self.control.stopping.load(Ordering::SeqCst) { return Err(BridgeFault("DF628")); }
        if self.child.is_some() {
            return Ok(());
        }
        if self.initial_attempted {
            if !self.ever_connected || self.restart_attempted {
                return Err(BridgeFault("DF620"));
            }
            self.restart_attempted = true;
        } else {
            self.initial_attempted = true;
        }
        self.status = BackendStatus {
            state: "starting".to_owned(),
            diagnostic: None,
        };
        match Sidecar::spawn_controlled(executable, Instant::now() + HANDSHAKE_TIMEOUT, Some(&self.control)) {
            Ok(child) => {
                self.child = Some(child);
                self.ever_connected = true;
                self.status = BackendStatus {
                    state: "connected".to_owned(),
                    diagnostic: None,
                };
                Ok(())
            }
            Err(fault) => {
                self.status = BackendStatus {
                    state: if matches!(fault.0, "DF620" | "DF621" | "DF622" | "DF623") {
                        "unavailable".to_owned()
                    } else {
                        "disconnected".to_owned()
                    },
                    diagnostic: Some(fault.diagnostic()),
                };
                Err(fault)
            }
        }
    }

    fn request(
        &mut self,
        executable: &Path,
        method: &'static str,
        retry_start: bool,
    ) -> Result<Value, BridgeFault> {
        self.request_payload(executable, method, &serde_json::json!({}), retry_start)
    }

    fn request_payload(
        &mut self,
        executable: &Path,
        method: &'static str,
        payload: &Value,
        retry_start: bool,
    ) -> Result<Value, BridgeFault> {
        self.request_payload_with_timeout(executable, method, payload, retry_start, REQUEST_TIMEOUT)
    }

    fn request_payload_with_timeout(
        &mut self,
        executable: &Path,
        method: &'static str,
        payload: &Value,
        retry_start: bool,
        timeout: Duration,
    ) -> Result<Value, BridgeFault> {
        if self.control.stopping.load(Ordering::SeqCst) { return Err(BridgeFault("DF628")); }
        // The UI may have seen a previous child. Recheck under this bridge lock,
        // including for direct Live RPC. Never start/retry a child for an estimate.
        let checked;
        let (payload, timeout) = if method == "studio.estimate_vram" {
            if self.child.is_none() || self.status.state != "connected" {
                return Err(BridgeFault("DF620"));
            }
            let start = Instant::now();
            let health = self.request_payload_with_timeout(
                executable, "health.ping", &serde_json::json!({}), false, timeout,
            )?;
            checked = checked_vram_payload(&health, payload)?;
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() { return Err(BridgeFault("DF626")); }
            (&checked, remaining)
        } else {
            (payload, timeout)
        };
        if method == "plugin.invoke" {
            self.last_plugin_invocation_diagnostic = None;
        }
        if self.child.is_none() && retry_start {
            self.start(executable)?;
        }
        let Some(sidecar) = self.child.as_mut() else {
            return Err(BridgeFault("DF620"));
        };
        let response = if payload.as_object().is_some_and(Map::is_empty) {
            sidecar.request_with_timeout(method, timeout)
        } else {
            sidecar.request_payload_with_timeout(method, payload, timeout)
        };
        match response {
            Ok(SidecarResponse::Success(result)) => Ok(result),
            Ok(SidecarResponse::Diagnostic(fault, details)) => {
                if method == "plugin.invoke" && fault.0 == "DF910" {
                    self.last_plugin_invocation_diagnostic = details;
                }
                Err(fault)
            }
            Err(fault) => {
                self.status = BackendStatus {
                    state: "disconnected".to_owned(),
                    diagnostic: Some(fault.diagnostic()),
                };
                if let Some(mut child) = self.child.take() {
                    child.force_reap();
                }
                Err(fault)
            }
        }
    }

    fn shutdown(&mut self) -> Result<(), BridgeFault> {
        let Some(mut child) = self.child.take() else {
            self.status = BackendStatus {
                state: "disconnected".to_owned(),
                diagnostic: None,
            };
            return Ok(());
        };
        let result = child.graceful_shutdown();
        if result.is_err() {
            child.force_reap();
            self.status = BackendStatus {
                state: "disconnected".to_owned(),
                diagnostic: Some(DesktopDiagnostic::new("DF628")),
            };
            return Err(BridgeFault("DF628"));
        }
        self.status = BackendStatus {
            state: "disconnected".to_owned(),
            diagnostic: None,
        };
        Ok(())
    }

    fn status(&mut self) -> BackendStatus {
        let exited = self
            .child
            .as_mut()
            .and_then(|sidecar| sidecar.child.lock().unwrap_or_else(|e| e.into_inner()).try_wait().ok().flatten())
            .is_some();
        if exited {
            self.child.take();
            self.status = BackendStatus {
                state: "disconnected".to_owned(),
                diagnostic: Some(DesktopDiagnostic::new("DF624")),
            };
        }
        self.status.clone()
    }
}

fn lock_bridge(state: &Mutex<Bridge>) -> Result<MutexGuard<'_, Bridge>, DesktopDiagnostic> {
    state.lock().map_err(|_| DesktopDiagnostic::new("DF629"))
}

fn resource_sidecar_path(app: &tauri::AppHandle) -> Result<PathBuf, DesktopDiagnostic> {
    #[cfg(debug_assertions)]
    {
        // Development uses the same fixed project-local build output, never a UI-supplied path.
        let _ = app;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("sidecar")
            .join("dist");
        return Ok(sidecar_path(&root));
    }
    #[cfg(not(debug_assertions))]
    {
        let resource_dir = app
            .path()
            .resource_dir()
            .map_err(|_| DesktopDiagnostic::new("DF620"))?;
        Ok(sidecar_path(&resource_dir.join(SIDE_CAR_DIR).join("dist")))
    }
}

async fn spawn_ipc<T, F>(task: F) -> Result<T, DesktopDiagnostic>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, DesktopDiagnostic> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(task)
        .await
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
}

fn call_sidecar<T: DeserializeOwned>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    method: &'static str,
    payload: Value,
) -> Result<T, DesktopDiagnostic> {
    let executable = resource_sidecar_path(app)?;
    let mut bridge = lock_bridge(bridge)?;
    let value = bridge
        .request_payload(&executable, method, &payload, true)
        .map_err(|fault| fault.diagnostic())?;
    serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627"))
}

fn call_sidecar_with_timeout<T: DeserializeOwned>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    method: &'static str,
    payload: Value,
    timeout: Duration,
) -> Result<T, DesktopDiagnostic> {
    let executable = resource_sidecar_path(app)?;
    let mut bridge = lock_bridge(bridge)?;
    let value = bridge
        .request_payload_with_timeout(&executable, method, &payload, true, timeout)
        .map_err(|fault| fault.diagnostic())?;
    serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627"))
}

async fn call_sidecar_async<T: DeserializeOwned + Send + 'static>(
    app: tauri::AppHandle,
    bridge: Arc<Mutex<Bridge>>,
    method: &'static str,
    payload: Value,
) -> Result<T, DesktopDiagnostic> {
    spawn_ipc(move || call_sidecar(&app, &bridge, method, payload)).await
}

async fn call_sidecar_with_timeout_async<T: DeserializeOwned + Send + 'static>(
    app: tauri::AppHandle,
    bridge: Arc<Mutex<Bridge>>,
    method: &'static str,
    payload: Value,
    timeout: Duration,
) -> Result<T, DesktopDiagnostic> {
    spawn_ipc(move || call_sidecar_with_timeout(&app, &bridge, method, payload, timeout)).await
}

fn workspace_request_with_timeout<T: DeserializeOwned + Serialize>(
    app: &tauri::AppHandle,
    bridge: &Mutex<Bridge>,
    preferences: &Mutex<WorkspacePreference>,
    method: &'static str,
    mut payload: Value,
    timeout: Duration,
) -> Result<T, DesktopDiagnostic> {
    let workspace = checked_workspace_path(preferences)?;
    let object = payload
        .as_object_mut()
        .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    object.insert("workspace".to_owned(), serde_json::json!(workspace));
    call_sidecar_with_timeout(app, bridge, method, payload, timeout)
}

fn native_keychain_for_backend(backend: &str) -> bool {
    !matches!(
        backend.trim().to_ascii_lowercase().as_str(),
        "file" | "file_fallback"
    )
}

pub(crate) fn use_rust_native_keychain() -> bool {
    native_keychain_for_backend(&std::env::var("DATAFORGE_SECRET_BACKEND").unwrap_or_default())
}

async fn workspace_secret_rpc_async(
    app: tauri::AppHandle,
    bridge: Arc<Mutex<Bridge>>,
    preferences: Arc<Mutex<WorkspacePreference>>,
    method: &'static str,
    mut payload: Value,
) -> Result<Value, DesktopDiagnostic> {
    if use_rust_native_keychain() {
        return spawn_ipc(move || {
            let workspace = checked_workspace_path(&preferences)?;
            let object = payload
                .as_object_mut()
                .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
            object.insert("workspace".to_owned(), serde_json::json!(workspace));
            secrets::handle_secret_rpc(Path::new(&workspace), method, &payload).map_err(
                |(code, summary)| {
                    let diag_code = if code == "DF618" { "DF618" } else { "DF099" };
                    DesktopDiagnostic {
                        code: diag_code.to_owned(),
                        severity: diagnostic_severity(diag_code).to_owned(),
                        summary,
                        plugin_invocation: None,
                    }
                },
            )
        })
        .await;
    }
    workspace_data_request_async(app, bridge, preferences, method, payload).await
}

async fn workspace_request_with_timeout_async<T: DeserializeOwned + Serialize + Send + 'static>(
    app: tauri::AppHandle,
    bridge: Arc<Mutex<Bridge>>,
    preferences: Arc<Mutex<WorkspacePreference>>,
    method: &'static str,
    payload: Value,
    timeout: Duration,
) -> Result<T, DesktopDiagnostic> {
    spawn_ipc(move || {
        workspace_request_with_timeout(&app, &bridge, &preferences, method, payload, timeout)
    })
    .await
}

async fn workspace_data_request_async<T: DeserializeOwned + Serialize + Send + 'static>(
    app: tauri::AppHandle,
    bridge: Arc<Mutex<Bridge>>,
    preferences: Arc<Mutex<WorkspacePreference>>,
    method: &'static str,
    payload: Value,
) -> Result<T, DesktopDiagnostic> {
    workspace_request_with_timeout_async(
        app,
        bridge,
        preferences,
        method,
        payload,
        REQUEST_TIMEOUT,
    )
    .await
}

async fn workspace_long_request_async<T: DeserializeOwned + Serialize + Send + 'static>(
    app: tauri::AppHandle,
    bridge: Arc<Mutex<Bridge>>,
    preferences: Arc<Mutex<WorkspacePreference>>,
    method: &'static str,
    payload: Value,
) -> Result<T, DesktopDiagnostic> {
    workspace_request_with_timeout_async(app, bridge, preferences, method, payload, EXPORT_TIMEOUT)
        .await
}

fn validate_source_selection(path: &Path) -> Result<SelectedSource, DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    let suffix = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| format!(".{}", extension.to_ascii_lowercase()))
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    if ![
        ".txt", ".md", ".srt", ".vtt", ".ass", ".ssa", ".pdf", ".docx", ".pptx", ".wav", ".mp3",
        ".m4a", ".flac", ".aac", ".ogg", ".mp4", ".mov", ".mkv", ".webm",
    ]
    .contains(&suffix.as_str())
    {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    let display_name = path
        .file_name()
        .map(|name| name.to_string_lossy().chars().take(240).collect::<String>())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    Ok(SelectedSource {
        workspace: None,
        path: path.to_path_buf(),
        suffix,
        display_name,
        size_bytes: metadata.len(),
    })
}

fn selected_source_result(source: &SelectedSource) -> SelectedFileResult {
    SelectedFileResult {
        display_name: source.display_name.clone(),
        suffix: source.suffix.clone(),
        size_bytes: source.size_bytes,
    }
}

#[tauri::command]
async fn initialize_backend(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
) -> Result<BackendStatus, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    spawn_ipc(move || {
        let executable = resource_sidecar_path(&app)?;
        let mut guard = lock_bridge(&bridge)?;
        if let Err(fault) = guard.start(&executable) {
            return Err(fault.diagnostic());
        }
        Ok(guard.status())
    })
    .await
}

fn backend_status_snapshot(bridge: &Mutex<Bridge>) -> Result<BackendStatus, DesktopDiagnostic> {
    match bridge.try_lock() {
        Ok(mut guard) => Ok(guard.status()),
        Err(std::sync::TryLockError::WouldBlock) => Ok(BackendStatus {
            state: "connected".to_owned(),
            diagnostic: None,
        }),
        Err(std::sync::TryLockError::Poisoned(_)) => Err(DesktopDiagnostic::new("DF629")),
    }
}

#[tauri::command]
fn backend_status(
    state: State<'_, Arc<Mutex<Bridge>>>,
) -> Result<BackendStatus, DesktopDiagnostic> {
    backend_status_snapshot(state.inner())
}

#[tauri::command]
async fn health_ping(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
) -> Result<HealthResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    spawn_ipc(move || {
        let executable = resource_sidecar_path(&app)?;
        let mut guard = lock_bridge(&bridge)?;
        let value = guard
            .request(&executable, "health.ping", true)
            .map_err(|fault| fault.diagnostic())?;
        let vram_objective = vram_objective_capability(&value).map_err(|fault| fault.diagnostic())?;
        let vram_session = guard.child.as_ref().ok_or_else(|| DesktopDiagnostic::new("DF620"))?
            .session_id.clone();
        let wire: SidecarHealthResult =
            serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627"))?;
        Ok(HealthResult {
            vram_session,
            vram_objective,
            state: wire.state,
            dataforge_version: wire.dataforge_version,
        })
    })
    .await
}

#[tauri::command]
async fn source_select_file(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Option<SelectedFileResult>, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let app_check = app.clone();
    let check_prefs = Arc::clone(&prefs);
    let identity = spawn_ipc(move || {
        let identity = workspace_identity(
            &*check_prefs
                .lock()
                .map_err(|_| DesktopDiagnostic::new("DF629"))?,
        )?;
        let workspace_state: WorkspaceResult = call_sidecar(
            &app_check,
            &bridge,
            "workspace.check",
            serde_json::json!({"workspace": identity.path}),
        )?;
        if workspace_state.state != "valid" {
            return Err(DesktopDiagnostic::new("DF003"));
        }
        Ok(identity)
    })
    .await?;
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title("Choose one source file")
        .add_filter(
            "Supported source files",
            &[
                "txt", "md", "srt", "vtt", "ass", "ssa", "pdf", "docx", "pptx", "wav", "mp3",
                "m4a", "flac", "aac", "ogg", "mp4", "mov", "mkv", "webm",
            ],
        )
        .pick_file(move |selection| {
            let _ = sender.blocking_send(selection);
        });
    let selection = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    spawn_ipc(move || {
        let selected = match selection {
            Some(path) => path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF103"))?,
            None => return Ok(None),
        };
        let source = validate_source_selection(&selected)?;
        let result = selected_source_result(&source);
        let mut guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        select_source_for_workspace(&mut guard, &identity, source)?;
        Ok(Some(result))
    })
    .await
}

fn take_dropped_path_if_valid_workspace(
    prefs: &Mutex<WorkspacePreference>,
) -> Result<Option<(WorkspaceIdentity, PathBuf)>, DesktopDiagnostic> {
    let mut guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let identity = workspace_identity(&guard)?;
    if !has_initialized_workspace_layout(&identity.path) {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    guard.selections.dropped_files.clear();
    Ok(guard
        .selections
        .dropped_file
        .take()
        .map(|path| (identity, path)))
}

fn take_dropped_paths_if_valid_workspace(
    prefs: &Mutex<WorkspacePreference>,
) -> Result<Option<(WorkspaceIdentity, Vec<PathBuf>)>, DesktopDiagnostic> {
    let mut guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
    let identity = workspace_identity(&guard)?;
    if !has_initialized_workspace_layout(&identity.path) {
        return Err(DesktopDiagnostic::new("DF003"));
    }
    let single = guard.selections.dropped_file.take();
    let multi = std::mem::take(&mut guard.selections.dropped_files);
    let paths = if !multi.is_empty() {
        multi
    } else if let Some(path) = single {
        vec![path]
    } else {
        return Ok(None);
    };
    Ok(Some((identity, paths)))
}


#[tauri::command]
async fn source_accept_dropped(
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Option<SelectedFileResult>, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let Some((identity, picked)) = take_dropped_path_if_valid_workspace(&prefs)? else {
            return Ok(None);
        };
        let source = validate_source_selection(&picked)?;
        let result = selected_source_result(&source);
        let mut guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        select_source_for_workspace(&mut guard, &identity, source)?;
        Ok(Some(result))
    })
    .await
}


#[tauri::command]
async fn studio_import_dropped_pairs(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let Some((identity, picked)) = take_dropped_path_if_valid_workspace(&prefs)? else {
            return Ok(None);
        };
        let source = validate_regular_file_with_exts(&picked, PAIRS_DROP_EXTENSIONS)?;
        let res = call_sidecar_with_timeout(
            &app,
            &bridge,
            "studio.dataset.import_pairs",
            serde_json::json!({
                "workspace": identity.path,
                "source": source,
                "display_name": "",
            }),
            EXPORT_TIMEOUT,
        )?;
        Ok(Some(res))
    })
    .await
}


#[tauri::command]
async fn studio_accept_dropped_weights(
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let Some((identity, picked)) = take_dropped_path_if_valid_workspace(&prefs)? else {
            return Ok(None);
        };
        let valid_src = validate_checkpoint_or_file_with_exts(&picked, &[".safetensors"])?;
        require_workspace_identity(
            &*prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?,
            &identity,
        )?;
        let display_name = picked
            .file_name()
            .map(|name| name.to_string_lossy().chars().take(240).collect::<String>())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "weights".to_owned());
        Ok(Some(serde_json::json!({
            "displayName": display_name,
            "sourcePath": valid_src,
        })))
    })
    .await
}


#[tauri::command]
async fn profile_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<ProfileListResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let (_, source) = selected_source_snapshot(
        &*preferences
            .lock()
            .map_err(|_| DesktopDiagnostic::new("DF629"))?,
    )?;
    call_sidecar_async(
        app,
        bridge,
        "profile.list",
        serde_json::json!({ "suffix": source.suffix }),
    )
    .await
}


#[tauri::command]
async fn profile_list_for_suffix(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    suffix: String,
) -> Result<ProfileListResult, DesktopDiagnostic> {
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "profile.list",
        serde_json::json!({ "suffix": suffix }),
    )
    .await
}

#[tauri::command]
async fn source_url_inspect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    url: String,
) -> Result<UrlInspectionResult, DesktopDiagnostic> {
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "source.url.inspect",
        serde_json::json!({ "url": url }),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn source_url_ingest(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    url: String,
) -> Result<SourceIngestResult, DesktopDiagnostic> {
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "source.url.ingest",
        serde_json::json!({ "url": url }),
        URL_IMPORT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn source_ingest_file(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<SourceIngestResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let (workspace, source) =
            selected_source_snapshot(&*prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?)?;
        if !has_initialized_workspace_layout(&workspace) {
            return Err(DesktopDiagnostic::new("DF003"));
        }
        call_sidecar(
            &app,
            &bridge,
            "source.ingest_file",
            serde_json::json!({ "workspace": workspace, "source": source.path }),
        )
    })
    .await
}


#[tauri::command]
async fn job_submit(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    materialization_id: String,
    profile: String,
) -> Result<JobSubmissionResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "job.submit",
        serde_json::json!({
            "materialization_id": materialization_id,
            "profile": profile,
        }),
    )
    .await
}

#[tauri::command]
async fn job_list_recent(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<JobListResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "job.list_recent",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
async fn job_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "job.status",
        serde_json::json!({ "job_id": job_id }),
    )
    .await
}

#[tauri::command]
async fn job_cancel(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "job.cancel",
        serde_json::json!({ "job_id": job_id }),
    )
    .await
}

#[tauri::command]
async fn job_resume(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "job.resume",
        serde_json::json!({ "job_id": job_id }),
    )
    .await
}

#[tauri::command]
async fn job_retry(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    job_id: String,
) -> Result<JobDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "job.retry",
        serde_json::json!({ "job_id": job_id }),
    )
    .await
}

#[tauri::command]
async fn dataset_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    limit: String,
    cursor: String,
) -> Result<DatasetListResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "dataset.list",
        serde_json::json!({"limit": limit, "cursor": cursor}),
    )
    .await
}

#[tauri::command]
async fn dataset_search_names(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    query: String,
    limit: String,
    cursor: String,
) -> Result<DatasetListResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "dataset.search_names",
        serde_json::json!({"query": query, "limit": limit, "cursor": cursor}),
    )
    .await
}

#[tauri::command]
async fn dataset_get(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
) -> Result<DatasetDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "dataset.get",
        serde_json::json!({"manifest_artifact_id": manifest_artifact_id}),
    )
    .await
}

#[tauri::command]
async fn dataset_rename(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
    display_name: String,
) -> Result<DatasetDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "dataset.rename",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "display_name": display_name,
        }),
    )
    .await
}

#[tauri::command]
async fn dataset_page(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
    split: String,
    limit: String,
    cursor: String,
) -> Result<DatasetPageResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "dataset.page",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "split": split,
            "limit": limit,
            "cursor": cursor,
        }),
    )
    .await
}

#[tauri::command]
async fn search_query(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
    manifest_content_hash: String,
    query: String,
    limit: String,
    cursor: String,
) -> Result<SearchResponse, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "search.query",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "manifest_content_hash": manifest_content_hash,
            "query": query,
            "limit": limit,
            "cursor": cursor,
        }),
    )
    .await
}

#[tauri::command]
async fn export_pick_destination(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<ExportDestinationResult, DesktopDiagnostic> {
    preferences
        .lock()
        .map_err(|_| DesktopDiagnostic::new("DF629"))?
        .selections
        .export_destination = None;
    let prefs = Arc::clone(preferences.inner());
    let identity =
        workspace_identity(&*prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?)?;
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title("Choose an export destination")
        .pick_folder(move |selection| {
            let _ = sender.blocking_send(selection);
        });
    let selection = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF601"))?;
    spawn_ipc(move || {
        let Some(selection) = selection else {
            return Ok(ExportDestinationResult {
                selected: false,
                display_name: None,
                display_path: None,
            });
        };
        let path = selection
            .into_path()
            .map_err(|_| DesktopDiagnostic::new("DF601"))?;
        validate_export_destination(&path)?;
        let display_name = workspace_display_name(&path);
        let display_path = path
            .to_str()
            .ok_or_else(|| DesktopDiagnostic::new("DF601"))?
            .to_owned();
        let mut guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
        require_workspace_identity(&guard, &identity)?;
        guard.selections.export_destination = Some(path);
        Ok(ExportDestinationResult {
            selected: true,
            display_name,
            display_path: Some(display_path),
        })
    })
    .await
}

fn validate_export_destination(path: &Path) -> Result<(), DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF601"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(DesktopDiagnostic::new("DF601"));
    }
    Ok(())
}

#[tauri::command]
async fn export_prepare(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
    manifest_content_hash: String,
) -> Result<ExportPreparation, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "export.prepare",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "manifest_content_hash": manifest_content_hash,
        }),
    )
    .await
}

#[tauri::command]
async fn export_run(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
    manifest_content_hash: String,
) -> Result<ExportResult, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let (workspace, root) = {
            let guard = prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?;
            let identity = workspace_identity(&guard)?;
            let root = guard
                .selections
                .export_destination
                .clone()
                .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
            (identity.path, root)
        };
        validate_export_destination(&root)?;
        let payload = serde_json::json!({
            "workspace": workspace,
            "manifest_artifact_id": manifest_artifact_id,
            "manifest_content_hash": manifest_content_hash,
            "destination_root": root,
        });
        call_sidecar_with_timeout(&app, &bridge, "export.run", payload, EXPORT_TIMEOUT)
    })
    .await
}


#[tauri::command]
async fn diagnostics_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<DiagnosticReportResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "diagnostics.status",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
async fn diagnostics_doctor(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<DiagnosticDoctorResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "diagnostics.doctor",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
async fn diagnostics_verify(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    kind: String,
    identifier: String,
) -> Result<DiagnosticReportResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "diagnostics.verify",
        serde_json::json!({"kind": kind, "identifier": identifier}),
    )
    .await
}

#[tauri::command]
async fn diagnostics_fix_safe(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    confirmation: String,
    expected_count: String,
) -> Result<DiagnosticFixResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "diagnostics.fix_safe",
        serde_json::json!({"confirmation": confirmation, "expected_count": expected_count}),
    )
    .await
}

#[tauri::command]
async fn plugin_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_async(app, Arc::clone(state.inner()), "plugin.list", serde_json::json!({}))
        .await
}

#[tauri::command]
async fn plugin_invoke(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    plugin_id: String,
    payload: Value,
) -> Result<Value, DesktopDiagnostic> {
    if !payload.is_object() {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    let bridge = Arc::clone(state.inner());
    spawn_ipc(move || {
        let executable = resource_sidecar_path(&app)?;
        let mut guard = lock_bridge(&bridge)?;
        match guard.request_payload(
            &executable,
            "plugin.invoke",
            &serde_json::json!({"plugin_id": plugin_id, "payload": payload}),
            true,
        ) {
            Ok(value) => serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627")),
            Err(fault) => {
                let mut diagnostic = fault.diagnostic();
                if fault.0 == "DF910" {
                    diagnostic.plugin_invocation = guard.last_plugin_invocation_diagnostic.take();
                }
                Err(diagnostic)
            }
        }
    })
    .await
}

#[tauri::command]
async fn plugin_developer_mode_set(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    enabled: bool,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "plugin.developer_mode.set",
        serde_json::json!({
            "enabled": if enabled { "true" } else { "false" },
            "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE",
        }),
    )
    .await
}

#[tauri::command]
async fn plugin_repository_inspect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    repository_url: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        "plugin.repository.inspect",
        serde_json::json!({ "repository_url": repository_url }),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn plugin_repository_install(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    repository_url: String,
    revision: String,
    manifest_sha256: String,
    tree_sha256: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        "plugin.repository.install",
        serde_json::json!({
            "repository_url": repository_url,
            "revision": revision,
            "manifest_sha256": manifest_sha256,
            "tree_sha256": tree_sha256,
            "confirmation": "INSTALL_PINNED_PLUGIN_REVISION",
        }),
        PLUGIN_INSTALL_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn plugin_capability_install(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    capability: String,
    network_consent: bool,
) -> Result<Value, DesktopDiagnostic> {
    if !matches!(capability.as_str(), "documents" | "asr") {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    if !network_consent {
        return Err(DesktopDiagnostic::new("DF902"));
    }
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "plugin.capability.install",
        serde_json::json!({
            "capability": capability,
            "network_consent": if network_consent { "true" } else { "false" },
            "confirmation": "INSTALL_FIRST_PARTY_CAPABILITY",
        }),
    )
    .await
}

#[tauri::command]
async fn capability_select_path(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    key: String,
) -> Result<Value, DesktopDiagnostic> {
    let title = match key.as_str() {
        "docling_artifacts" => "Choose local Docling model assets",
        "asr_model" => "Choose a local speech recognition model",
        _ => return Err(DesktopDiagnostic::new("DF618")),
    };
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title(title)
        .pick_folder(move |selection| {
            let _ = sender.blocking_send(selection);
        });
    let selection = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF910"))?;
    let bridge = Arc::clone(state.inner());
    spawn_ipc(move || {
        let Some(selection) = selection else {
            return Ok(serde_json::json!({"selected": false}));
        };
        let path = selection
            .into_path()
            .map_err(|_| DesktopDiagnostic::new("DF910"))?;
        let metadata = fs::symlink_metadata(&path).map_err(|_| DesktopDiagnostic::new("DF910"))?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(DesktopDiagnostic::new("DF910"));
        }
        call_sidecar(
            &app,
            &bridge,
            "capability.path.set",
            serde_json::json!({"key": key, "path": path}),
        )
    })
    .await
}

#[tauri::command]
async fn plugin_install_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    install_id: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "plugin.install.status",
        serde_json::json!({ "install_id": install_id }),
    )
    .await
}

#[tauri::command]
async fn plugin_trust_revision(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    plugin_id: String,
    repository_url: String,
    revision: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        "plugin.trust_revision",
        serde_json::json!({
            "plugin_id": plugin_id,
            "repository_url": repository_url,
            "revision": revision,
            "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
        }),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn plugin_set_enabled(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    plugin_id: String,
    enabled: bool,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        "plugin.set_enabled",
        serde_json::json!({ "plugin_id": plugin_id, "enabled": if enabled { "true" } else { "false" } }),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn plugin_remove(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    plugin_id: String,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "plugin.remove",
        serde_json::json!({
            "plugin_id": plugin_id,
            "confirmation": "REMOVE_PLUGIN_RUNTIME_ONLY",
        }),
    )
    .await
}

#[tauri::command]
async fn review_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    state_filter: String,
    limit: String,
    cursor: String,
) -> Result<ReviewListResult, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "review.list",
        serde_json::json!({"state": state_filter, "limit": limit, "cursor": cursor}),
    )
    .await
}

#[tauri::command]
async fn review_get(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    review_id: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "review.get",
        serde_json::json!({"review_id": review_id}),
    )
    .await
}

#[tauri::command]
async fn review_accept(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    review_id: String,
    expected_version: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "review.accept",
        serde_json::json!({"review_id": review_id, "expected_version": expected_version}),
    )
    .await
}

#[tauri::command]
async fn review_reject(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    review_id: String,
    expected_version: String,
    reason_code: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "review.reject",
        serde_json::json!({
            "review_id": review_id,
            "expected_version": expected_version,
            "reason_code": reason_code,
        }),
    )
    .await
}

#[tauri::command]
async fn review_edit(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    review_id: String,
    expected_version: String,
    input: String,
) -> Result<ReviewDetail, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "review.edit",
        serde_json::json!({
            "review_id": review_id,
            "expected_version": expected_version,
            "input": input,
        }),
    )
    .await
}

fn validate_regular_file_with_exts(
    path: &Path,
    allowed_exts: &[&str],
) -> Result<String, DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    let suffix = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| format!(".{}", extension.to_ascii_lowercase()))
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    if !allowed_exts.contains(&suffix.as_str()) {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))
}

fn validate_checkpoint_or_file_with_exts(
    path: &Path,
    allowed_exts: &[&str],
) -> Result<String, DesktopDiagnostic> {
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() {
        return Err(DesktopDiagnostic::new("DF103"));
    }
    if metadata.is_dir() {
        return path
            .to_str()
            .map(str::to_owned)
            .ok_or_else(|| DesktopDiagnostic::new("DF103"));
    }
    validate_regular_file_with_exts(path, allowed_exts)
}

#[tauri::command]
async fn secrets_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    slot: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(s) = slot.filter(|v| !v.trim().is_empty()) {
        payload.insert("slot".to_owned(), Value::String(s));
    }
    workspace_secret_rpc_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "secrets.status",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn secrets_set(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    slot: String,
    value: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("slot".to_owned(), Value::String(slot));
    payload.insert("value".to_owned(), Value::String(value));
    workspace_secret_rpc_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "secrets.set",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn secrets_delete(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    slot: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("slot".to_owned(), Value::String(slot));
    workspace_secret_rpc_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "secrets.delete",
        Value::Object(payload),
    )
    .await
}

fn request_app_shutdown(app: &tauri::AppHandle, code: i32, prevent_exit: impl FnOnce()) {
    let gate = app.state::<Arc<app_shutdown::Gate>>();
    let Some(ticket) = gate.inner().request(code, SHUTDOWN_TIMEOUT, prevent_exit) else {
        return;
    };
    let control = Arc::clone(app.state::<Arc<SidecarControl>>().inner());
    control.stopping.store(true, Ordering::SeqCst);
    let force = Arc::clone(&control);
    let live = Arc::clone(app.state::<Arc<live_ipc::LiveState>>().inner());
    let engine = Arc::clone(app.state::<Arc<managed_llama::Controller>>().inner());
    let local_serve = Arc::clone(app.state::<Arc<local_serve_owner::LocalServeController>>().inner());
    app.state::<voice_stt::VoiceSttController>().shutdown();
    let pty = Arc::clone(app.state::<Arc<research_agent_runner::AgentPtyController>>().inner());
    let research_agent = Arc::clone(app.state::<Arc<research_agent_runner::Paper2ExecAgentController>>().inner());
    let app = app.clone();
    ticket.schedule(
        move |deadline| {
            pty.shutdown_all();
            research_agent.shutdown();
            local_serve.shutdown();
            engine.shutdown();
            live_ipc::shutdown_live_server(&live);
            control.shutdown_until(deadline);
        },
        move || force.terminate(),
        move |code| app.exit(code),
    );
}

#[tauri::command]
async fn shutdown_backend(state: State<'_, Arc<Mutex<Bridge>>>) -> Result<(), DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    spawn_ipc(move || {
        lock_bridge(&bridge)?
            .shutdown()
            .map_err(|fault| fault.diagnostic())
    })
    .await
}

#[tauri::command]
async fn local_runtime_control(
    app: tauri::AppHandle,
    state: State<'_, Arc<managed_llama::Controller>>,
    action: String,
) -> Result<Value, DesktopDiagnostic> {
    if !matches!(action.as_str(), "status" | "start" | "stop") {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    let controller = Arc::clone(state.inner());
    let root = app.path().resource_dir().map_err(|_| DesktopDiagnostic::new("DF620"))?;
    spawn_ipc(move || {
        Ok(controller.request(&action, &root, option_env!("DATAFORGE_LOCAL_RUNTIME_PIN")))
    })
    .await
}

#[tauri::command]
fn live_ipc_status(live: State<'_, Arc<live_ipc::LiveState>>) -> live_ipc::LiveIpcStatus {
    live.status_snapshot()
}

#[tauri::command]
fn live_report_ui_state(
    live: State<'_, Arc<live_ipc::LiveState>>,
    active_route: String,
    split_route: Option<String>,
    auto_follow: Option<bool>,
) -> live_ipc::LiveIpcStatus {
    live.update_ui_state(active_route, split_route, auto_follow)
}

#[tauri::command]
fn live_set_auto_follow(
    live: State<'_, Arc<live_ipc::LiveState>>,
    enabled: bool,
) -> live_ipc::LiveIpcStatus {
    live.set_auto_follow(enabled)
}

#[tauri::command]
fn cli_install_status() -> Result<cli_fast::CliInstallStatus, DesktopDiagnostic> {
    cli_fast::cli_install_status_sync(None).map_err(|summary| DesktopDiagnostic {
        code: "DF629".to_owned(),
        severity: "ERROR".to_owned(),
        summary,
        plugin_invocation: None,
    })
}

#[tauri::command]
async fn cli_run_command(
    app: tauri::AppHandle,
    bridge: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    live: State<'_, Arc<live_ipc::LiveState>>,
    command: String,
    mode: Option<String>,
    follow: Option<bool>,
) -> Result<cli_fast::CliCommandRunResult, String> {
    let app_handle = app.clone();
    let bridge_arc = Arc::clone(bridge.inner());
    let prefs_arc = Arc::clone(preferences.inner());
    let live_arc = Arc::clone(live.inner());
    let mode_str = mode.unwrap_or_else(|| "single".to_owned());
    let follow_flag = follow.unwrap_or(true);
    tauri::async_runtime::spawn_blocking(move || {
        let target = live_ipc::RpcTarget::App {
            app: &app_handle,
            bridge: bridge_arc.as_ref(),
            preferences: prefs_arc.as_ref(),
        };
        cli_fast::run_embedded_cli_command(
            &command,
            &mode_str,
            "terminal",
            follow_flag,
            live_arc.as_ref(),
            &target,
        )
    })
    .await
    .map_err(|e| format!("CLI task failed: {e}"))
}

#[tauri::command]
fn cli_install_link(dir: Option<String>) -> Result<cli_fast::CliInstallStatus, DesktopDiagnostic> {
    let custom = dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    cli_fast::cli_install_link_sync(custom.as_deref()).map_err(|summary| DesktopDiagnostic {
        code: "DF629".to_owned(),
        severity: "ERROR".to_owned(),
        summary,
        plugin_invocation: None,
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let bridge = Bridge::default();
    let control = Arc::clone(&bridge.control);
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Arc::new(Mutex::new(bridge)))
        .manage(control)
        .manage(Arc::new(managed_llama::Controller::default()))
        .manage(Arc::new(local_serve_owner::LocalServeController::new()))
        .manage(voice_stt::VoiceSttController::default())
        .manage(Arc::new(research_agent_runner::AgentPtyController::default()))
        .manage(Arc::new(research_agent_runner::Paper2ExecAgentController::new()))
        .manage(Arc::new(app_shutdown::Gate::default()))
        .manage(Arc::new(Mutex::new(WorkspacePreference::default())))
        .manage(Arc::new(live_ipc::LiveState::default()))
        .setup(|app| {
            let preferences = load_workspace_preference(app.handle());
            if let Ok(mut state) = app.state::<Arc<Mutex<WorkspacePreference>>>().lock() {
                *state = preferences;
            }
            live_ipc::start_live_server(app.handle().clone());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            initialize_backend,
            backend_status,
            health_ping,
            convert_commands::convert_list_presets,
            convert_commands::convert_check_toolchains,
            convert_commands::convert_inspect_model,
            convert_commands::convert_recipes,
            convert_commands::convert_learn_recipe,
            convert_commands::convert_preflight,
            convert_commands::convert_run_model,
            convert_commands::convert_verify_model,
            convert_commands::convert_format_schema,
            convert_commands::convert_format_validate,
            convert_commands::convert_format_plan,
            convert_commands::convert_format_run,
            convert_commands::convert_format_verify,
            convert_commands::convert_format_inspect,
            workspace_prefs::workspace_check,
            workspace_prefs::workspace_select,
            workspace_prefs::workspace_recent,
            workspace_prefs::workspace_select_recent,
            workspace_prefs::workspace_init,
            workspace_prefs::workspace_clear,
            workspace_prefs::project_library_list,
            workspace_prefs::project_library_open,
            workspace_prefs::project_library_create,
            workspace_prefs::project_library_rename,
            workspace_prefs::project_library_reconnect,
            workspace_prefs::project_library_remove,
            source_select_file,
            source_accept_dropped,
            profile_list,
            profile_list_for_suffix,
            source_url_inspect,
            source_url_ingest,
            source_ingest_file,
            job_submit,
            job_list_recent,
            job_status,
            job_cancel,
            job_resume,
            job_retry,
            dataset_list,
            dataset_search_names,
            dataset_get,
            dataset_rename,
            dataset_page,
            search_query,
            export_pick_destination,
            export_prepare,
            export_run,
            diagnostics_preflight::diagnostics_preflight,
            diagnostics_preflight::diagnostics_mic_test,
            mcp_setup::mcp_setup_status,
            mcp_setup::mcp_setup_install,
            diagnostics_status,
            diagnostics_doctor,
            diagnostics_verify,
            diagnostics_fix_safe,
            plugin_list,
            plugin_invoke,
            plugin_developer_mode_set,
            plugin_repository_inspect,
            plugin_repository_install,
            plugin_capability_install,
            capability_select_path,
            plugin_install_status,
            plugin_trust_revision,
            plugin_set_enabled,
            plugin_remove,
            review_list,
            review_get,
            review_accept,
            review_reject,
            review_edit,
            studio_overview,
            studio_colab_status,
            studio_colab_configure,
            studio_colab_login,
            studio_colab_specs,
            studio_colab_exec_cell,
            studio_colab_disconnect,
            studio_notebook_export,
            studio_local_probe,
            studio_import_pairs_file,
            studio_import_dropped_pairs,
            studio_accept_dropped_weights,
            studio_pairs_list,
            studio_pairs_add,
            studio_pairs_delete,
            studio_pairs_from_dataset,
            studio_pairs_export_preference,
            studio_eval_diff_runs,
            studio_eval_run_rubric,
            studio_eval_results_list,
            studio_finetune_launch,
            studio_estimate_vram,
            studio_export_training_preset,
            studio_import_training_preset,
            studio_whisper_finetune_launch,
            multimodal_commands::studio_bundles_list,
            multimodal_commands::studio_bundles_get,
            multimodal_commands::studio_bundles_register_asset,
            multimodal_commands::studio_bundles_build,
            multimodal_commands::studio_vlm_finetune_launch,
            impact_commands::impact_list_artifacts,
            impact_commands::impact_import_artifact,
            impact_commands::impact_xray,
            impact_commands::impact_ingest_eval,
            impact_commands::impact_compare,
            impact_commands::impact_gate,
            impact_commands::impact_export_report,
            impact_commands::impact_lora_sweep,
            research_map_commands::research_map,
            research_map_commands::research_accept_dropped,
            research_map_commands::research_accept_dropped_all,
            research_map_commands::research_pick_source,
            research_map_commands::research_pick_sources,
            research_agent_runner::research_agent_models,
            voice_stt::research_agent_voice_start,
            voice_stt::research_agent_voice_stop,
            voice_stt::research_agent_voice_cancel,
            research_agent_runner::research_agent_pty_start,
            research_agent_runner::research_agent_pty_write,
            research_agent_runner::research_agent_pty_resize,
            research_agent_runner::research_agent_pty_kill,
            research_agent_runner::research_agent_engines,
            research_agent_runner::research_agent_run,
            research_agent_runner::research_agent_install,
            research_agent_runner::research_agent_cancel,
            behavior_commands::behavior_list,
            behavior_commands::behavior_capture,
            behavior_commands::behavior_import,
            behavior_commands::behavior_approve,
            behavior_commands::behavior_review,
            behavior_commands::behavior_replay,
            behavior_commands::behavior_export,
            behavior_commands::behavior_handoff,
            studio_steering_extract,
            studio_steering_compare,
            studio_adapter_compare,
            studio_model_export,
            studio_weights_inspect,
            studio_weights_edit,
            studio_weights_stream_bake,
            studio_vector_inspect,
            studio_vector_edit,
            studio_fork,
            studio_runs_list,
            studio_run_cancel,
            hf_browser_commands::model_store_get_config,
            hf_browser_commands::model_store_set_dir,
            hf_browser_commands::list_local_models,
            hf_browser_commands::scan_external_models,
            hf_browser_commands::register_external_model_path,
            hf_browser_commands::unregister_external_model_path,
            hf_browser_commands::hf_model_tree,
            hf_browser_commands::hf_downloads_list,
            hf_browser_commands::hf_import_gguf,
            local_runtime_control,
            local_serve_owner::local_serve_status,
            local_serve_owner::local_serve_load,
            local_serve_owner::local_serve_unload,
            local_serve_owner::local_serve_chat_send,
            local_serve_owner::local_serve_chat_cancel,
            local_serve_owner::local_serve_http_start,
            local_serve_owner::local_serve_http_stop,
            local_serve_owner::local_serve_copy_profile,
            local_serve_owner::local_serve_revoke_profile,
            local_serve_owner::local_serve_probe_tools,
            local_serve_owner::local_serve_quit,
            hf_browser_commands::hf_download_cancel,
            studio_hf_status,
            studio_hf_auth,
            studio_hf_search,
            studio_hf_pull,
            studio_hf_push,
            studio_ssh_configure,
            studio_ssh_probe,
            studio_kaggle_configure,
            studio_kaggle_probe,
            studio_kaggle_poll_run,
            studio_kaggle_reattach_run,
            sidecar_labs_pro_rpc,
            secrets_status,
            secrets_set,
            secrets_delete,
            app_updater::app_update_check,
            app_updater::app_update_install,
            app_updater::app_relaunch,
            live_ipc_status,
            live_report_ui_state,
            live_set_auto_follow,
            cli_install_status,
            cli_install_link,
            cli_run_command,
            shutdown_backend
        ])
        .on_window_event(|window, event| {
            match event {
                tauri::WindowEvent::CloseRequested { api, .. } => {
                    api.prevent_close();
                    request_app_shutdown(window.app_handle(), 0, || {});
                }
                tauri::WindowEvent::DragDrop(drag_event) => match drag_event {
                    tauri::DragDropEvent::Enter { .. } => {
                        let _ = window.app_handle().emit(
                            "dataforge:drag-state",
                            serde_json::json!({ "dragging": true }),
                        );
                    }
                    tauri::DragDropEvent::Leave => {
                        let _ = window.app_handle().emit(
                            "dataforge:drag-state",
                            serde_json::json!({ "dragging": false }),
                        );
                    }
                    tauri::DragDropEvent::Drop { paths, .. } => {
                        let _ = window.app_handle().emit(
                            "dataforge:drag-state",
                            serde_json::json!({ "dragging": false }),
                        );
                        if let Some((first, extra)) = paths.split_first() {
                            let base_payload = classify_dropped_file_path(first).unwrap_or_else(|_| {
                                DroppedFilePayload {
                                    display_name: dropped_display_name(first),
                                    suffix: String::new(),
                                    size_bytes: 0,
                                    kind: "unsupported".to_owned(),
                                    ..Default::default()
                                }
                            });
                            let payload = attach_dropped_skipped_files(base_payload, extra);
                            let valid_dropped_paths: Vec<PathBuf> = paths
                                .iter()
                                .filter(|p| {
                                    classify_dropped_file_path(p)
                                        .map(|item| item.kind != "unsupported")
                                        .unwrap_or(false)
                                })
                                .cloned()
                                .collect();
                            let preferences = window.state::<Arc<Mutex<WorkspacePreference>>>();
                            if let Ok(mut guard) = preferences.lock() {
                                guard.selections.dropped_file = if payload.kind != "unsupported" {
                                    Some(first.clone())
                                } else {
                                    None
                                };
                                guard.selections.dropped_files = valid_dropped_paths;
                            }
                            let _ = window.app_handle().emit("dataforge:file-dropped", &payload);
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        })
        .build(tauri::generate_context!())
        .expect("failed to build DataForge desktop shell")
        .run(|app_handle, event| {
            if let tauri::RunEvent::ExitRequested { api, code, .. } = event {
                request_app_shutdown(app_handle, code.unwrap_or(0), || api.prevent_exit());
            }
        });
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
