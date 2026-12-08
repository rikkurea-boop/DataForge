pub mod cli_fast;
pub mod mcp;
mod live_ipc;
mod discovery;
mod update_download;
mod bounded_json;
mod multimodal_commands;
mod hf_browser_commands;
mod impact_commands;
#[cfg(unix)]
mod process_tree;
pub mod secrets;
mod app_updater;
mod types;
mod workspace_prefs;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read, Write};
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

const PAIRS_DROP_EXTENSIONS: &[&str] = &[".jsonl", ".csv", ".tsv"];

fn classify_dropped_file_path(path: &Path) -> Result<DroppedFilePayload, DesktopDiagnostic> {
    let display_name = path
        .file_name()
        .map(|name| name.to_string_lossy().chars().take(240).collect::<String>())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "file".to_owned());
    let metadata = fs::symlink_metadata(path).map_err(|_| DesktopDiagnostic::new("DF102"))?;
    if !path.is_absolute() || metadata.file_type().is_symlink() {
        return Ok(DroppedFilePayload {
            display_name,
            suffix: String::new(),
            size_bytes: 0,
            kind: "unsupported".to_owned(),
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
                "unsupported".to_owned()
            },
        });
    }
    if !metadata.is_file() {
        return Ok(DroppedFilePayload {
            display_name,
            suffix: String::new(),
            size_bytes: 0,
            kind: "unsupported".to_owned(),
        });
    }
    let suffix = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| format!(".{}", extension.to_ascii_lowercase()))
        .unwrap_or_default();
    let kind = if SOURCE_DROP_EXTENSIONS.contains(&suffix.as_str()) {
        "source"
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

struct StrictJson(Value);

impl StrictJson {
    fn into_value(self) -> Value {
        self.0
    }
}

impl<'de> Deserialize<'de> for StrictJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct JsonVisitor;

        impl<'de> serde::de::Visitor<'de> for JsonVisitor {
            type Value = StrictJson;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a JSON value without duplicate object keys")
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson(Value::Null))
            }

            fn visit_none<E>(self) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson(Value::Null))
            }

            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson(Value::Bool(value)))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson(Value::Number(Number::from(value))))
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson(Value::Number(Number::from(value))))
            }

            fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Number::from_f64(value)
                    .map(|number| StrictJson(Value::Number(number)))
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson(Value::String(value.to_owned())))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(StrictJson(Value::String(value)))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut values = Vec::new();
                while let Some(value) = seq.next_element::<StrictJson>()? {
                    values.push(value.into_value());
                }
                Ok(StrictJson(Value::Array(values)))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut values = Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if values.contains_key(&key) {
                        return Err(serde::de::Error::custom("duplicate object key"));
                    }
                    values.insert(key, map.next_value::<StrictJson>()?.into_value());
                }
                Ok(StrictJson(Value::Object(values)))
            }
        }

        deserializer.deserialize_any(JsonVisitor)
    }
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
            "HF_HOME",
            "HUGGINGFACE_HUB_CACHE",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "VIRTUAL_ENV",
            "DATAFORGE_SECRET_BACKEND",
        ]
    }
}

impl Sidecar {
    fn spawn(executable: &Path) -> Result<Self, BridgeFault> {
        Self::spawn_with_timeout(executable, HANDSHAKE_TIMEOUT)
    }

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
        let frame = match sidecar
            .frames
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(Ok(Some(frame))) => frame,
            Ok(Ok(None)) => return Err(BridgeFault("DF622")),
            Ok(Err(code)) => return Err(BridgeFault(code)),
            Err(RecvTimeoutError::Timeout) => return Err(BridgeFault("DF623")),
            Err(RecvTimeoutError::Disconnected) => return Err(BridgeFault("DF622")),
        };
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

fn read_frames<R: Read>(mut reader: R, sender: SyncSender<FrameMessage>) {
    loop {
        match read_frame(&mut reader) {
            Ok(Some(frame)) => {
                if sender.send(Ok(Some(frame))).is_err() {
                    return;
                }
            }
            Ok(None) => {
                let _ = sender.send(Ok(None));
                return;
            }
            Err(code) => {
                let _ = sender.send(Err(code));
                return;
            }
        }
    }
}

fn drain_stderr<R: Read>(mut reader: R) {
    let mut buffer = [0_u8; 4096];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) | Err(_) => return,
            Ok(_) => {} // Drop bounded operational output; never surface secrets or paths.
        }
    }
}

fn read_frame<R: Read>(reader: &mut R) -> Result<Option<Vec<u8>>, &'static str> {
    let mut prefix = [0_u8; 4];
    let mut read = 0;
    while read < prefix.len() {
        match reader.read(&mut prefix[read..]) {
            Ok(0) if read == 0 => return Ok(None),
            Ok(0) => return Err("DF615"),
            Ok(count) => read += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("DF625"),
        }
    }
    let size = u32::from_be_bytes(prefix) as usize;
    if size == 0 {
        return Err("DF615");
    }
    if size > MAX_FRAME {
        return Err("DF616");
    }
    let mut payload = vec![0_u8; size];
    reader.read_exact(&mut payload).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            "DF615"
        } else {
            "DF625"
        }
    })?;
    Ok(Some(payload))
}

#[cfg(test)]
fn encode_frame(payload: &[u8]) -> Result<Vec<u8>, &'static str> {
    if payload.is_empty() {
        return Err("DF615");
    }
    if payload.len() > MAX_FRAME {
        return Err("DF616");
    }
    let size = u32::try_from(payload.len()).map_err(|_| "DF616")?;
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&size.to_be_bytes());
    frame.extend_from_slice(payload);
    Ok(frame)
}

fn encode_json_frame<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, BridgeFault> {
    let mut frame = Vec::with_capacity(128);
    frame.extend_from_slice(&[0; 4]);
    let mut bounded = bounded_json::BoundedWriter::new(&mut frame, MAX_FRAME);
    if serde_json::to_writer(&mut bounded, value).is_err() {
        return Err(BridgeFault(if bounded.exceeded { "DF616" } else { "DF629" }));
    }
    let size = frame.len() - 4;
    if size == 0 {
        return Err(BridgeFault("DF615"));
    }
    if size > MAX_FRAME {
        return Err(BridgeFault("DF616"));
    }
    frame[..4].copy_from_slice(&(size as u32).to_be_bytes());
    Ok(frame)
}

fn parse_strict_json(payload: &[u8]) -> Result<Value, BridgeFault> {
    let mut deserializer = serde_json::Deserializer::from_slice(payload);
    let value = StrictJson::deserialize(&mut deserializer)
        .map_err(|_| BridgeFault("DF627"))?
        .into_value();
    deserializer.end().map_err(|_| BridgeFault("DF627"))?;
    Ok(value)
}

fn object_has_exact_keys(value: &Value, keys: &[&str]) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    object.len() == keys.len() && keys.iter().all(|key| object.contains_key(*key))
}

fn validate_ready(payload: &[u8]) -> Result<(), BridgeFault> {
    let value = parse_strict_json(payload)?;
    if !object_has_exact_keys(&value, &["protocol", "type", "dataforge_version"])
        || value.get("protocol").and_then(Value::as_str) != Some(PROTOCOL)
        || value.get("type").and_then(Value::as_str) != Some("ready")
        || value
            .get("dataforge_version")
            .and_then(Value::as_str)
            .is_none_or(|version| version.is_empty() || version.len() > 32)
    {
        return Err(BridgeFault("DF622"));
    }
    Ok(())
}

fn parse_response(payload: &[u8], expected_id: &str) -> Result<SidecarResponse, BridgeFault> {
    let mut value = parse_strict_json(payload)?;
    if !object_has_exact_keys(
        &value,
        &["protocol", "type", "id", "ok", "result", "diagnostics"],
    ) || value.get("protocol").and_then(Value::as_str) != Some(PROTOCOL)
        || value.get("type").and_then(Value::as_str) != Some("response")
        || value.get("id").and_then(Value::as_str) != Some(expected_id)
    {
        return Err(BridgeFault("DF627"));
    }
    let ok = value
        .get("ok")
        .and_then(Value::as_bool)
        .ok_or(BridgeFault("DF627"))?;
    let diagnostics = value
        .get("diagnostics")
        .and_then(Value::as_array)
        .ok_or(BridgeFault("DF627"))?;
    if ok {
        if !diagnostics.is_empty() || !value.get("result").is_some_and(Value::is_object) {
            return Err(BridgeFault("DF627"));
        }
        return Ok(SidecarResponse::Success(value["result"].take()));
    }
    if !value.get("result").is_some_and(Value::is_null) || diagnostics.len() != 1 {
        return Err(BridgeFault("DF627"));
    }
    let diagnostic = &diagnostics[0];
    let raw_code = diagnostic
        .get("code")
        .and_then(Value::as_str)
        .ok_or(BridgeFault("DF627"))?;
    let code = diagnostic_code(raw_code).ok_or(BridgeFault("DF627"))?;
    let has_details = diagnostic.get("details").is_some();
    if (!has_details && !object_has_exact_keys(diagnostic, &["code", "severity", "summary"]))
        || (has_details
            && (code != "DF910"
                || !object_has_exact_keys(
                    diagnostic,
                    &["code", "severity", "summary", "details"],
                )))
    {
        return Err(BridgeFault("DF627"));
    }
    if diagnostic.get("severity").and_then(Value::as_str) != Some(diagnostic_severity(code))
        || diagnostic.get("summary").and_then(Value::as_str) != Some(diagnostic_summary(code))
    {
        return Err(BridgeFault("DF627"));
    }
    let details = diagnostic
        .get("details")
        .map(parse_plugin_invocation_details)
        .transpose()?;
    Ok(SidecarResponse::Diagnostic(BridgeFault(code), details))
}

fn parse_plugin_invocation_details(
    value: &Value,
) -> Result<PluginInvocationDiagnostic, BridgeFault> {
    let required = [
        "response_received",
        "response_valid",
        "operation_completed",
        "operation_phase",
        "protocol_stage",
        "child_spawn_attempted",
        "child_exit_code",
        "teardown_class",
    ];
    let optional = ["failure_class", "timeout_stage"];
    let object = value.as_object().ok_or(BridgeFault("DF627"))?;
    if required.iter().any(|key| !object.contains_key(*key))
        || object
            .keys()
            .any(|key| !required.contains(&key.as_str()) && !optional.contains(&key.as_str()))
    {
        return Err(BridgeFault("DF627"));
    }
    let details: PluginInvocationDiagnostic =
        serde_json::from_value(value.clone()).map_err(|_| BridgeFault("DF627"))?;
    let phase_valid = details.operation_phase.as_deref().is_none_or(|phase| {
        matches!(
            phase,
            "SPAWN"
                | "REQUEST_WRITE"
                | "RESPONSE_READ"
                | "RESPONSE_VALIDATE"
                | "OPERATION_COMPLETE"
                | "TEARDOWN"
                | "REAP"
        )
    });
    let stage_valid = details.protocol_stage.as_deref().is_none_or(|stage| {
        matches!(
            stage,
            "MANIFEST_VALIDATION"
                | "REGISTRY_VERIFICATION"
                | "CHILD_SPAWN"
                | "READY_REQUEST_WRITE"
                | "READY_RESPONSE_READ"
                | "READY_RESPONSE_VALIDATE"
                | "HEALTH_REQUEST_WRITE"
                | "HEALTH_RESPONSE_READ"
                | "HEALTH_RESPONSE_VALIDATE"
                | "OPERATION_REQUEST_WRITE"
                | "OPERATION_RESPONSE_READ"
                | "OPERATION_RESPONSE_VALIDATE"
                | "STDIN_EOF"
                | "STDOUT_DRAIN"
                | "CHILD_REAP"
        )
    });
    let teardown_valid = details.teardown_class.as_deref().is_none_or(|teardown| {
        matches!(
            teardown,
            "CLEAN_EXIT"
                | "PEER_ALREADY_EXITED_CLEANLY"
                | "PEER_EXITED_NONZERO"
                | "PEER_CLOSED_DURING_EOF"
                | "FORCED_REAP"
        )
    });
    let failure_valid = details.failure_class.as_deref().is_none_or(|value| {
        matches!(
            value,
            "TIMEOUT" | "PROTOCOL" | "CHILD_EXIT" | "IO" | "OUTPUT_LIMIT" | "CANCELLED"
        )
    });
    let timeout_valid = details.timeout_stage.as_deref().is_none_or(|value| {
        matches!(
            value,
            "HANDSHAKE_WRITE"
                | "HANDSHAKE_READ"
                | "REQUEST_WRITE"
                | "RESPONSE_READ"
                | "STDIN_CLOSE"
                | "STDOUT_DRAIN"
                | "STDERR_DRAIN"
                | "WAIT"
                | "TERM"
                | "KILL"
                | "REAP"
        )
    });
    if !failure_valid
        || !timeout_valid
        || !phase_valid
        || !stage_valid
        || !teardown_valid
        || details
            .child_exit_code
            .is_some_and(|code| !(-255..=65535).contains(&code))
    {
        return Err(BridgeFault("DF627"));
    }
    Ok(details)
}

fn diagnostic_code(code: &str) -> Option<&'static str> {
    match code {
        "DF002" => Some("DF002"),
        "DF003" => Some("DF003"),
        "DF021" => Some("DF021"),
        "DF026" => Some("DF026"),
        "DF027" => Some("DF027"),
        "DF099" => Some("DF099"),
        "DF102" => Some("DF102"),
        "DF103" => Some("DF103"),
        "DF105" => Some("DF105"),
        "DF106" => Some("DF106"),
        "DF107" => Some("DF107"),
        "DF108" => Some("DF108"),
        "DF109" => Some("DF109"),
        "DF110" => Some("DF110"),
        "DF111" => Some("DF111"),
        "DF199" => Some("DF199"),
        "DF431" => Some("DF431"),
        "DF433" => Some("DF433"),
        "DF434" => Some("DF434"),
        "DF435" => Some("DF435"),
        "DF436" => Some("DF436"),
        "DF438" => Some("DF438"),
        "DF441" => Some("DF441"),
        "DF444" => Some("DF444"),
        "DF445" => Some("DF445"),
        "DF446" => Some("DF446"),
        "DF448" => Some("DF448"),
        "DF449" => Some("DF449"),
        "DF475" => Some("DF475"),
        "DF476" => Some("DF476"),
        "DF477" => Some("DF477"),
        "DF478" => Some("DF478"),
        "DF479" => Some("DF479"),
        "DF480" => Some("DF480"),
        "DF481" => Some("DF481"),
        "DF499" => Some("DF499"),
        "DF600" => Some("DF600"),
        "DF601" => Some("DF601"),
        "DF602" => Some("DF602"),
        "DF603" => Some("DF603"),
        "DF604" => Some("DF604"),
        "DF605" => Some("DF605"),
        "DF606" => Some("DF606"),
        "DF607" => Some("DF607"),
        "DF608" => Some("DF608"),
        "DF609" => Some("DF609"),
        "DF610" => Some("DF610"),
        "DF611" => Some("DF611"),
        "DF612" => Some("DF612"),
        "DF613" => Some("DF613"),
        "DF809" => Some("DF809"),
        "DF810" => Some("DF810"),
        "DF812" => Some("DF812"),
        "DF900" => Some("DF900"),
        "DF901" => Some("DF901"),
        "DF902" => Some("DF902"),
        "DF903" => Some("DF903"),
        "DF904" => Some("DF904"),
        "DF905" => Some("DF905"),
        "DF906" => Some("DF906"),
        "DF907" => Some("DF907"),
        "DF908" => Some("DF908"),
        "DF909" => Some("DF909"),
        "DF910" => Some("DF910"),
        "DF911" => Some("DF911"),
        "DF614" => Some("DF614"),
        "DF615" => Some("DF615"),
        "DF616" => Some("DF616"),
        "DF617" => Some("DF617"),
        "DF618" => Some("DF618"),
        "DF619" => Some("DF619"),
        "DF620" => Some("DF620"),
        "DF621" => Some("DF621"),
        "DF622" => Some("DF622"),
        "DF623" => Some("DF623"),
        "DF624" => Some("DF624"),
        "DF625" => Some("DF625"),
        "DF626" => Some("DF626"),
        "DF627" => Some("DF627"),
        "DF628" => Some("DF628"),
        "DF629" => Some("DF629"),
        _ => None,
    }
}

fn sidecar_path(resource_dir: &Path) -> PathBuf {
    resource_dir.join(SIDE_CAR_DIR).join(SIDE_CAR_EXECUTABLE)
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
        let wire: SidecarHealthResult =
            serde_json::from_value(value).map_err(|_| DesktopDiagnostic::new("DF627"))?;
        if wire.state != "healthy"
            || wire.dataforge_version.is_empty()
            || wire.dataforge_version.len() > 32
        {
            return Err(DesktopDiagnostic::new("DF627"));
        }
        Ok(HealthResult {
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
    Ok(guard
        .selections
        .dropped_file
        .take()
        .map(|path| (identity, path)))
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
async fn studio_overview(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.overview",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
async fn studio_colab_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.status",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
async fn studio_colab_configure(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    client_id: String,
    default_spec: String,
    execution_mode: String,
    allow_gpu_fallback: Option<bool>,
    local_python: Option<String>,
    local_device: Option<String>,
    idle_timeout_minutes: Option<i64>,
    colab_gpu_fallback_order: Option<Vec<String>>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::json!({
        "client_id": client_id,
        "default_spec": default_spec,
        "execution_mode": execution_mode,
    });
    if let Some(enabled) = allow_gpu_fallback {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "allow_gpu_fallback".to_string(),
                Value::String(if enabled { "true" } else { "false" }.to_string()),
            );
        }
    }
    if let Some(py) = local_python {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("local_python".to_string(), Value::String(py));
        }
    }
    if let Some(dev) = local_device {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("local_device".to_string(), Value::String(dev));
        }
    }
    if let Some(idle_min) = idle_timeout_minutes {
        if !(0..=240).contains(&idle_min) {
            return Err(DesktopDiagnostic {
                code: "DF618".to_string(),
                severity: "ERROR".to_string(),
                summary: "idle_timeout_minutes must be between 0 and 240".to_string(),
                plugin_invocation: None,
            });
        }
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "idle_timeout_minutes".to_string(),
                Value::String(idle_min.to_string()),
            );
        }
    }
    if let Some(order) = colab_gpu_fallback_order {
        payload["colab_gpu_fallback_order"] = Value::String(serde_json::json!(order).to_string());
    }
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.configure",
        payload,
    )
    .await
}

#[tauri::command]
async fn studio_local_probe(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    python_executable: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(py) = python_executable.filter(|s| !s.trim().is_empty()) {
        payload.insert("python_executable".to_owned(), Value::String(py));
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.local.probe",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn studio_colab_login(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    client_id: String,
    pick_client_file: bool,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let workspace = checked_workspace_path(&prefs)?;
    let selection = if pick_client_file {
        let (sender, mut receiver) = tauri::async_runtime::channel(1);
        app.dialog()
            .file()
            .set_title("Select Google Desktop OAuth JSON")
            .add_filter("Google OAuth JSON", &["json"])
            .pick_file(move |picked| {
                let _ = sender.blocking_send(picked);
            });
        match receiver
            .recv()
            .await
            .ok_or_else(|| DesktopDiagnostic::new("DF103"))?
        {
            Some(path) => Some(path),
            None => return Ok(None),
        }
    } else {
        None
    };
    spawn_ipc(move || {
        let client_id_file = if let Some(path) = selection {
            let picked = path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF103"))?;
            validate_regular_file_with_exts(&picked, &[".json"])?
        } else {
            String::new()
        };
        let payload = serde_json::json!({
            "workspace": workspace,
            "client_id": client_id,
            "client_id_file": client_id_file,
        });
        let res = call_sidecar_with_timeout(
            &app,
            &bridge,
            "studio.colab.login",
            payload,
            Duration::from_secs(240),
        )?;
        Ok(Some(res))
    })
    .await
}

#[tauri::command]
async fn studio_colab_specs(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.specs",
        serde_json::json!({}),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn studio_import_pairs_file(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let app_check = app.clone();
    let bridge_check = Arc::clone(&bridge);
    let prefs_check = Arc::clone(&prefs);
    let identity = spawn_ipc(move || {
        let identity = workspace_identity(
            &*prefs_check
                .lock()
                .map_err(|_| DesktopDiagnostic::new("DF629"))?,
        )?;
        let workspace_state = workspace_check_for(&app_check, &bridge_check, &prefs_check)?;
        if workspace_state.state != "valid" {
            return Err(DesktopDiagnostic::new("DF003"));
        }
        Ok(identity)
    })
    .await?;
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title("Choose SFT pairs file (.jsonl, .csv, .tsv)")
        .add_filter("SFT training pairs", &["jsonl", "csv", "tsv"])
        .pick_file(move |picked| {
            let _ = sender.blocking_send(picked);
        });
    let selection = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    spawn_ipc(move || {
        let picked = match selection {
            Some(path) => path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF103"))?,
            None => return Ok(None),
        };
        require_workspace_identity(
            &*prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?,
            &identity,
        )?;
        let source = validate_regular_file_with_exts(&picked, &[".jsonl", ".csv", ".tsv"])?;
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
async fn studio_pairs_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    trait_name: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.list",
        serde_json::json!({ "trait": trait_name }),
    )
    .await
}

#[tauri::command]
async fn studio_pairs_add(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    trait_name: String,
    prompt: String,
    positive_response: String,
    negative_response: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.add",
        serde_json::json!({
            "trait": trait_name,
            "prompt": prompt,
            "positive_response": positive_response,
            "negative_response": negative_response,
        }),
    )
    .await
}

#[tauri::command]
async fn studio_pairs_delete(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    pair_id: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.delete",
        serde_json::json!({ "pair_id": pair_id }),
    )
    .await
}

#[tauri::command]
async fn studio_pairs_from_dataset(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
    trait_name: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.from_dataset",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "trait": trait_name,
        }),
    )
    .await
}

fn studio_optional_payload<const N: usize>(
    fields: [(&str, Option<String>); N],
) -> serde_json::Map<String, Value> {
    fields
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_owned(), Value::String(value?))))
        .collect()
}

fn insert_pro_training_config(
    payload: &mut Map<String, Value>,
    pro_config: Option<Value>,
) -> Result<(), DesktopDiagnostic> {
    if let Some(config) = pro_config {
        if !config.is_object() {
            return Err(DesktopDiagnostic::new("DF618"));
        }
        payload.insert("pro_config".to_owned(), config);
    }
    Ok(())
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_estimate_vram(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    base_model: String,
    target_family: Option<String>,
    quantization_mode: Option<String>,
    gradient_checkpointing: Option<String>,
    batch_size: Option<u64>,
    max_seq_length: Option<u64>,
    lora_r: Option<u64>,
    max_pixels: Option<u64>,
    available_vram_gb: Option<f64>,
    known_model_params_b: Option<f64>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = studio_optional_payload([
        ("base_model", Some(base_model)),
        ("target_family", target_family),
        ("quantization_mode", quantization_mode),
        ("gradient_checkpointing", gradient_checkpointing),
        ("batch_size", batch_size.map(|value| value.to_string())),
        ("max_seq_length", max_seq_length.map(|value| value.to_string())),
        ("lora_r", lora_r.map(|value| value.to_string())),
        ("max_pixels", max_pixels.map(|value| value.to_string())),
        ("available_vram_gb", available_vram_gb.map(|value| value.to_string())),
        ("known_model_params_b", known_model_params_b.map(|value| value.to_string())),
    ]);
    insert_pro_training_config(&mut payload, pro_config)?;
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "studio.estimate_vram",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_export_training_preset(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    pro_config: Option<Value>,
    name: Option<String>,
    target_family: Option<String>,
    notes: Option<String>,
    hyperparameters: Option<Map<String, Value>>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = studio_optional_payload([
        ("name", name),
        ("target_family", target_family),
        ("notes", notes),
    ]);
    insert_pro_training_config(&mut payload, pro_config)?;
    if let Some(hyperparameters) = hyperparameters {
        payload.insert("hyperparameters".to_owned(), Value::Object(hyperparameters));
    }
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "studio.export_training_preset",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_import_training_preset(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preset_json: Value,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "studio.import_training_preset",
        serde_json::json!({ "preset_json": preset_json }),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_whisper_finetune_launch(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    bundle_id: String,
    base_model: String,
    output_name: Option<String>,
    epochs: Option<u64>,
    lora_r: Option<u64>,
    lora_alpha: Option<u64>,
    learning_rate: Option<f64>,
    batch_size: Option<u64>,
    language: Option<String>,
    task: Option<String>,
    max_duration_ms: Option<u64>,
    load_in_4bit: Option<bool>,
    model_revision: Option<String>,
    execution_mode: Option<String>,
    runtime_spec: Option<String>,
    async_mode: Option<bool>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = studio_optional_payload([
        ("bundle_id", Some(bundle_id)),
        ("base_model", Some(base_model)),
        ("output_name", output_name),
        ("epochs", epochs.map(|value| value.to_string())),
        ("lora_r", lora_r.map(|value| value.to_string())),
        ("lora_alpha", lora_alpha.map(|value| value.to_string())),
        ("learning_rate", learning_rate.map(|value| value.to_string())),
        ("batch_size", batch_size.map(|value| value.to_string())),
        ("language", language),
        ("task", task),
        ("max_duration_ms", max_duration_ms.map(|value| value.to_string())),
        ("load_in_4bit", load_in_4bit.map(|value| value.to_string())),
        ("model_revision", model_revision),
        ("execution_mode", execution_mode),
        ("runtime_spec", runtime_spec),
        ("async_mode", async_mode.map(|value| value.to_string())),
    ]);
    insert_pro_training_config(&mut payload, pro_config)?;
    let result = workspace_long_request_async(
        app.clone(),
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.whisper.finetune.launch",
        Value::Object(payload),
    )
    .await?;
    let _ = app.emit(
        "dataforge:studio-runs-changed",
        serde_json::json!({ "kind": "launch" }),
    );
    Ok(result)
}

#[tauri::command]
async fn studio_pairs_export_preference(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    trait_name: Option<String>,
    output_name: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.export_preference",
        Value::Object(studio_optional_payload([("trait", trait_name), ("output_name", output_name)])),
    )
    .await
}

#[tauri::command]
async fn studio_eval_diff_runs(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_ids: Vec<String>,
    metrics: Option<Vec<String>>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("run_ids", Some(serde_json::json!(run_ids).to_string())),
        ("metrics", metrics.map(|items| serde_json::json!(items).to_string())),
    ]);
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.eval.diff_runs",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_eval_run_rubric(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    rubric: serde_json::Map<String, Value>,
    suite_name: Option<String>,
    run_id: Option<String>,
    adapter_path: Option<String>,
    samples: Option<Vec<serde_json::Map<String, Value>>>,
    execution_mode: Option<String>,
    runtime_spec: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("rubric", Some(Value::Object(rubric).to_string())),
        ("suite_name", suite_name),
        ("run_id", run_id),
        ("adapter_path", adapter_path),
        ("samples", samples.map(|items| serde_json::json!(items).to_string())),
        ("execution_mode", execution_mode),
        ("runtime_spec", runtime_spec),
    ]);
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.eval.run_rubric",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_eval_results_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    limit: Option<i64>,
    run_id: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("limit", limit.map(|value| value.to_string())),
        ("run_id", run_id),
    ]);
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.eval.results.list",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_finetune_launch(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    base_model: String,
    manifest_artifact_id: String,
    epochs: String,
    lora_r: String,
    learning_rate: String,
    runtime_spec: String,
    execution_mode: String,
    vaccine_vector_id: String,
    lisa_layers: Option<String>,
    training_objective: Option<String>,
    beta: Option<f64>,
    preference_source: Option<String>,
    pair_trait_filter: Option<String>,
    resume_from_checkpoint: Option<String>,
    colab_gpu_fallback_order: Option<Vec<String>>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    insert_pro_training_config(&mut payload, pro_config)?;
    payload.insert("base_model".to_owned(), Value::String(base_model));
    payload.insert(
        "manifest_artifact_id".to_owned(),
        Value::String(manifest_artifact_id),
    );
    payload.insert("epochs".to_owned(), Value::String(epochs));
    payload.insert("lora_r".to_owned(), Value::String(lora_r));
    payload.insert("learning_rate".to_owned(), Value::String(learning_rate));
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    payload.insert("vaccine_vector_id".to_owned(), Value::String(vaccine_vector_id));
    if let Some(lisa) = lisa_layers.filter(|s| !s.trim().is_empty()) {
        payload.insert("lisa_layers".to_owned(), Value::String(lisa));
    }
    payload.extend(studio_optional_payload([
        ("training_objective", training_objective),
        ("beta", beta.map(|value| value.to_string())),
        ("preference_source", preference_source),
        ("pair_trait_filter", pair_trait_filter),
        ("resume_from_checkpoint", resume_from_checkpoint),
        ("colab_gpu_fallback_order", colab_gpu_fallback_order.map(|order| serde_json::json!(order).to_string())),
    ]));
    let result = workspace_long_request_async(
        app.clone(),
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.finetune.launch",
        Value::Object(payload),
    )
    .await?;
    let _ = app.emit(
        "dataforge:studio-runs-changed",
        serde_json::json!({ "kind": "launch" }),
    );
    Ok(result)
}

#[tauri::command]
async fn studio_steering_extract(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    base_model: String,
    trait_name: String,
    layer_fraction: String,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.steering.extract",
        serde_json::json!({
            "base_model": base_model,
            "trait": trait_name,
            "layer_fraction": layer_fraction,
            "runtime_spec": runtime_spec,
            "execution_mode": execution_mode,
        }),
    )
    .await
}

#[tauri::command]
async fn studio_steering_compare(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    vector_id: String,
    prompt: String,
    prompts: Option<String>,
    alpha: String,
    bake_mode: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("vector_id".to_owned(), Value::String(vector_id));
    payload.insert("prompt".to_owned(), Value::String(prompt));
    if let Some(batch) = prompts.filter(|s| !s.trim().is_empty()) {
        payload.insert("prompts".to_owned(), Value::String(batch));
    }
    payload.insert("alpha".to_owned(), Value::String(alpha));
    payload.insert("bake_mode".to_owned(), Value::String(bake_mode));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.steering.compare",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_adapter_compare(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: String,
    prompt: String,
    prompts: Option<String>,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("run_id".to_owned(), Value::String(run_id));
    payload.insert("prompt".to_owned(), Value::String(prompt));
    if let Some(batch) = prompts.filter(|s| !s.trim().is_empty()) {
        payload.insert("prompts".to_owned(), Value::String(batch));
    }
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.adapter.compare",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_model_export(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: Option<String>,
    vector_id: Option<String>,
    export_format: String,
    bake_mode: String,
    alpha: String,
    output_name: Option<String>,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("run_id".to_owned(), Value::String(id));
    }
    if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("vector_id".to_owned(), Value::String(vid));
    }
    if let Some(name) = output_name.filter(|s| !s.trim().is_empty()) {
        payload.insert("output_name".to_owned(), Value::String(name));
    }
    payload.insert("export_format".to_owned(), Value::String(export_format));
    payload.insert("bake_mode".to_owned(), Value::String(bake_mode));
    payload.insert("alpha".to_owned(), Value::String(alpha));
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.model.export",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_weights_inspect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: Option<String>,
    path: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let mut payload = serde_json::Map::new();
        if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
            payload.insert("run_id".to_owned(), Value::String(id));
        }
        if let Some(raw_path) = path.filter(|s| !s.trim().is_empty()) {
            let valid_path =
                validate_checkpoint_or_file_with_exts(Path::new(&raw_path), &[".safetensors", ".zip"])?;
            payload.insert("path".to_owned(), Value::String(valid_path));
        }
        workspace_request_with_timeout(
            &app,
            &bridge,
            &prefs,
            "studio.weights.inspect",
            Value::Object(payload),
            WEIGHTS_OP_TIMEOUT,
        )
    })
    .await
}

#[tauri::command]
async fn studio_weights_edit(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: Option<String>,
    path: Option<String>,
    output_name: String,
    global_scale: String,
    layer_scales: Option<String>,
    zero_modules: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let mut payload = serde_json::Map::new();
        if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
            payload.insert("run_id".to_owned(), Value::String(id));
        }
        if let Some(raw_path) = path.filter(|s| !s.trim().is_empty()) {
            let valid_path =
                validate_regular_file_with_exts(Path::new(&raw_path), &[".safetensors", ".zip"])?;
            payload.insert("path".to_owned(), Value::String(valid_path));
        }
        payload.insert("output_name".to_owned(), Value::String(output_name));
        payload.insert("global_scale".to_owned(), Value::String(global_scale));
        if let Some(ls) = layer_scales.filter(|s| !s.trim().is_empty()) {
            payload.insert("layer_scales".to_owned(), Value::String(ls));
        }
        if let Some(zm) = zero_modules.filter(|s| !s.trim().is_empty()) {
            payload.insert("zero_modules".to_owned(), Value::String(zm));
        }
        workspace_request_with_timeout(
            &app,
            &bridge,
            &prefs,
            "studio.weights.edit",
            Value::Object(payload),
            WEIGHTS_OP_TIMEOUT,
        )
    })
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_weights_stream_bake(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    source_path: String,
    mode: String,
    vector_id: Option<String>,
    output_name: Option<String>,
    alpha: Option<String>,
    layer_indices: Option<String>,
    target_submodules: Option<String>,
    layer_scale: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let valid_src = validate_checkpoint_or_file_with_exts(
            Path::new(source_path.trim()),
            &[".safetensors"],
        )?;
        let mut payload = serde_json::Map::new();
        payload.insert("source_path".to_owned(), Value::String(valid_src));
        payload.insert("mode".to_owned(), Value::String(mode));
        if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
            payload.insert("vector_id".to_owned(), Value::String(vid));
        }
        if let Some(out) = output_name.filter(|s| !s.trim().is_empty()) {
            payload.insert("output_name".to_owned(), Value::String(out));
        }
        if let Some(a) = alpha.filter(|s| !s.trim().is_empty()) {
            payload.insert("alpha".to_owned(), Value::String(a));
        }
        if let Some(layers) = layer_indices.filter(|s| !s.trim().is_empty()) {
            payload.insert("layer_indices".to_owned(), Value::String(layers));
        }
        if let Some(subs) = target_submodules.filter(|s| !s.trim().is_empty()) {
            payload.insert("target_submodules".to_owned(), Value::String(subs));
        }
        if let Some(scale) = layer_scale.filter(|s| !s.trim().is_empty()) {
            payload.insert("layer_scale".to_owned(), Value::String(scale));
        }
        workspace_request_with_timeout(
            &app,
            &bridge,
            &prefs,
            "studio.weights.stream_bake",
            Value::Object(payload),
            EXPORT_TIMEOUT,
        )
    })
    .await
}

#[tauri::command]
async fn studio_vector_inspect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    vector_id: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.vector.inspect",
        serde_json::json!({ "vector_id": vector_id }),
    )
    .await
}

#[tauri::command]
async fn studio_vector_edit(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    vector_id: String,
    new_trait_name: Option<String>,
    scale: String,
    clamp_abs: Option<String>,
    zero_neuron_indices: Option<String>,
    keep_top_k: Option<String>,
    normalize: bool,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("vector_id".to_owned(), Value::String(vector_id));
    payload.insert("scale".to_owned(), Value::String(scale));
    payload.insert(
        "normalize".to_owned(),
        Value::String(if normalize { "true" } else { "false" }.to_owned()),
    );
    if let Some(name) = new_trait_name.filter(|s| !s.trim().is_empty()) {
        payload.insert("new_trait_name".to_owned(), Value::String(name));
    }
    if let Some(clamp) = clamp_abs.filter(|s| !s.trim().is_empty()) {
        payload.insert("clamp_abs".to_owned(), Value::String(clamp));
    }
    if let Some(indices) = zero_neuron_indices.filter(|s| !s.trim().is_empty()) {
        payload.insert("zero_neuron_indices".to_owned(), Value::String(indices));
    }
    if let Some(top_k) = keep_top_k.filter(|s| !s.trim().is_empty()) {
        payload.insert("keep_top_k".to_owned(), Value::String(top_k));
    }
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.vector.edit",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_runs_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.runs.list",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
async fn studio_run_cancel(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: String,
) -> Result<Value, DesktopDiagnostic> {
    let result = workspace_data_request_async(
        app.clone(),
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.runs.cancel",
        serde_json::json!({ "run_id": run_id }),
    )
    .await?;
    let _ = app.emit(
        "dataforge:studio-runs-changed",
        serde_json::json!({ "kind": "cancel" }),
    );
    Ok(result)
}

#[tauri::command]
async fn studio_colab_exec_cell(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    code: String,
    execution_mode: Option<String>,
    runtime_spec: Option<String>,
    timeout_s: Option<u32>,
    reset_runtime: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("code".to_owned(), Value::String(code));
    if let Some(mode) = execution_mode.filter(|s| !s.trim().is_empty()) {
        payload.insert("execution_mode".to_owned(), Value::String(mode));
    }
    if let Some(spec) = runtime_spec.filter(|s| !s.trim().is_empty()) {
        payload.insert("runtime_spec".to_owned(), Value::String(spec));
    }
    if let Some(timeout) = timeout_s {
        payload.insert("timeout_s".to_owned(), Value::String(timeout.to_string()));
    }
    if let Some(reset) = reset_runtime {
        payload.insert(
            "reset_runtime".to_owned(),
            Value::String(if reset { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.exec_cell",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_colab_disconnect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    suppress_errors: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(suppress) = suppress_errors {
        payload.insert(
            "suppress_errors".to_owned(),
            Value::String(if suppress { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.disconnect",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn studio_notebook_export(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    base_model: String,
    manifest_artifact_id: Option<String>,
    epochs: Option<String>,
    lora_r: Option<String>,
    learning_rate: Option<String>,
    runtime_spec: Option<String>,
    vaccine_vector_id: Option<String>,
    lisa_layers: Option<String>,
    scratchpad_code: Option<String>,
    training_objective: Option<String>,
    beta: Option<f64>,
    preference_source: Option<String>,
    pair_trait_filter: Option<String>,
    resume_from_checkpoint: Option<String>,
    colab_gpu_fallback_order: Option<Vec<String>>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    insert_pro_training_config(&mut payload, pro_config)?;
    payload.insert("base_model".to_owned(), Value::String(base_model));
    payload.insert(
        "manifest_artifact_id".to_owned(),
        Value::String(manifest_artifact_id.unwrap_or_default()),
    );
    payload.insert(
        "epochs".to_owned(),
        Value::String(epochs.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "1".to_owned())),
    );
    payload.insert(
        "lora_r".to_owned(),
        Value::String(lora_r.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "16".to_owned())),
    );
    payload.insert(
        "learning_rate".to_owned(),
        Value::String(
            learning_rate
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "0.0002".to_owned()),
        ),
    );
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec.unwrap_or_default()));
    payload.insert(
        "vaccine_vector_id".to_owned(),
        Value::String(vaccine_vector_id.unwrap_or_default()),
    );
    payload.insert("lisa_layers".to_owned(), Value::String(lisa_layers.unwrap_or_default()));
    payload.insert(
        "scratchpad_code".to_owned(),
        Value::String(scratchpad_code.unwrap_or_default()),
    );
    payload.extend(studio_optional_payload([
        ("training_objective", training_objective),
        ("beta", beta.map(|value| value.to_string())),
        ("preference_source", preference_source),
        ("pair_trait_filter", pair_trait_filter),
        ("resume_from_checkpoint", resume_from_checkpoint),
        ("colab_gpu_fallback_order", colab_gpu_fallback_order.map(|order| serde_json::json!(order).to_string())),
    ]));
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.notebook.export",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn studio_hf_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    verify: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert(
        "verify".to_owned(),
        Value::String(if verify.unwrap_or(false) { "true" } else { "false" }.to_owned()),
    );
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.status",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn studio_hf_auth(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    action: String,
    token: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("action".to_owned(), Value::String(action));
    if let Some(tok) = token.filter(|s| !s.trim().is_empty()) {
        payload.insert("token".to_owned(), Value::String(tok));
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.auth",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn studio_hf_search(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    query: String,
    kind: Option<String>,
    limit: Option<u32>,
    safetensors_only: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("query".to_owned(), Value::String(query));
    if let Some(k) = kind.filter(|s| !s.trim().is_empty()) {
        payload.insert("kind".to_owned(), Value::String(k));
    }
    if let Some(lim) = limit {
        payload.insert("limit".to_owned(), Value::String(lim.to_string()));
    }
    if let Some(st) = safetensors_only {
        payload.insert(
            "safetensors_only".to_owned(),
            Value::String(if st { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.search",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
async fn studio_hf_pull(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    repo_id: String,
    revision: String,
    kind: Option<String>,
    files: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("repo_id".to_owned(), Value::String(repo_id));
    payload.insert("revision".to_owned(), Value::String(revision));
    if let Some(k) = kind.filter(|s| !s.trim().is_empty()) {
        payload.insert("kind".to_owned(), Value::String(k));
    }
    if let Some(f) = files.filter(|s| !s.trim().is_empty()) {
        payload.insert("files".to_owned(), Value::String(f));
    }
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.pull",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_hf_push(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    repo_id: String,
    artifact_kind: String,
    run_id: Option<String>,
    vector_id: Option<String>,
    source_path: Option<String>,
    private: Option<bool>,
    license: Option<String>,
    commit_message: Option<String>,
    branch: Option<String>,
    confirmation: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("repo_id".to_owned(), Value::String(repo_id));
    payload.insert("artifact_kind".to_owned(), Value::String(artifact_kind));
    payload.insert(
        "confirmation".to_owned(),
        Value::String(
            confirmation
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "PUSH_HUGGINGFACE_HUB".to_owned()),
        ),
    );
    if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("run_id".to_owned(), Value::String(id));
    }
    if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("vector_id".to_owned(), Value::String(vid));
    }
    if let Some(src) = source_path.filter(|s| !s.trim().is_empty()) {
        payload.insert("source_path".to_owned(), Value::String(src));
    }
    if let Some(priv_flag) = private {
        payload.insert(
            "private".to_owned(),
            Value::String(if priv_flag { "true" } else { "false" }.to_owned()),
        );
    }
    if let Some(lic) = license.filter(|s| !s.trim().is_empty()) {
        payload.insert("license".to_owned(), Value::String(lic));
    }
    if let Some(msg) = commit_message.filter(|s| !s.trim().is_empty()) {
        payload.insert("commit_message".to_owned(), Value::String(msg));
    }
    if let Some(br) = branch.filter(|s| !s.trim().is_empty()) {
        payload.insert("branch".to_owned(), Value::String(br));
    }
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.push",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn studio_ssh_configure(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    host_id: Option<String>,
    hostname: Option<String>,
    port: Option<u16>,
    username: Option<String>,
    remote_work_dir: Option<String>,
    remote_python: Option<String>,
    host_key_policy: Option<String>,
    known_hosts_path: Option<String>,
    connect_timeout_s: Option<u16>,
    set_as_default_mode: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(v) = host_id {
        payload.insert("host_id".to_owned(), Value::String(v));
    }
    if let Some(v) = hostname {
        payload.insert("hostname".to_owned(), Value::String(v));
    }
    if let Some(p) = port {
        payload.insert("port".to_owned(), Value::String(p.to_string()));
    }
    if let Some(v) = username {
        payload.insert("username".to_owned(), Value::String(v));
    }
    if let Some(v) = remote_work_dir {
        payload.insert("remote_work_dir".to_owned(), Value::String(v));
    }
    if let Some(v) = remote_python {
        payload.insert("remote_python".to_owned(), Value::String(v));
    }
    if let Some(v) = host_key_policy {
        payload.insert("host_key_policy".to_owned(), Value::String(v));
    }
    if let Some(v) = known_hosts_path {
        payload.insert("known_hosts_path".to_owned(), Value::String(v));
    }
    if let Some(t) = connect_timeout_s {
        payload.insert("connect_timeout_s".to_owned(), Value::String(t.to_string()));
    }
    if let Some(def) = set_as_default_mode {
        payload.insert(
            "set_as_default_mode".to_owned(),
            Value::String(if def { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.ssh.configure",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
async fn studio_ssh_probe(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    host_id: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(v) = host_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("host_id".to_owned(), Value::String(v));
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.ssh.probe",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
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

fn schedule_bounded_shutdown(
    timeout: Duration,
    cleanup: impl FnOnce() + Send + 'static,
    finish: impl FnOnce() + Send + 'static,
) {
    let deadline = Instant::now() + timeout;
    let (done, receiver) = mpsc::channel();
    thread::spawn(move || {
        cleanup();
        let _ = done.send(());
    });
    thread::spawn(move || {
        let _ = receiver.recv_timeout(deadline.saturating_duration_since(Instant::now()));
        finish();
    });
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
        .manage(Arc::new(AtomicBool::new(false)))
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
            workspace_prefs::workspace_check,
            workspace_prefs::workspace_select,
            workspace_prefs::workspace_recent,
            workspace_prefs::workspace_select_recent,
            workspace_prefs::workspace_init,
            workspace_prefs::workspace_clear,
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
            studio_steering_extract,
            studio_steering_compare,
            studio_adapter_compare,
            studio_model_export,
            studio_weights_inspect,
            studio_weights_edit,
            studio_weights_stream_bake,
            studio_vector_inspect,
            studio_vector_edit,
            studio_runs_list,
            studio_run_cancel,
            hf_browser_commands::hf_model_tree,
            hf_browser_commands::hf_downloads_list,
            hf_browser_commands::hf_download_cancel,
            studio_hf_status,
            studio_hf_auth,
            studio_hf_search,
            studio_hf_pull,
            studio_hf_push,
            studio_ssh_configure,
            studio_ssh_probe,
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
                    let closing = window.state::<Arc<AtomicBool>>();
                    if !closing.swap(true, Ordering::SeqCst) {
                        let control = Arc::clone(window.state::<Arc<SidecarControl>>().inner());
                        control.stopping.store(true, Ordering::SeqCst);
                        let force = Arc::clone(&control);
                        let live = Arc::clone(window.state::<Arc<live_ipc::LiveState>>().inner());
                        let app = window.app_handle().clone();
                        schedule_bounded_shutdown(SHUTDOWN_TIMEOUT, move || {
                            live_ipc::shutdown_live_server(&live);
                            control.shutdown_until(Instant::now() + SHUTDOWN_TIMEOUT);
                        }, move || { force.terminate(); app.exit(0); });
                    }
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
                        if let Some(first) = paths.first() {
                            let payload = classify_dropped_file_path(first).unwrap_or_else(|_| {
                                DroppedFilePayload {
                                    display_name: first
                                        .file_name()
                                        .map(|name| name.to_string_lossy().chars().take(240).collect::<String>())
                                        .filter(|name| !name.is_empty())
                                        .unwrap_or_else(|| "file".to_owned()),
                                    suffix: String::new(),
                                    size_bytes: 0,
                                    kind: "unsupported".to_owned(),
                                }
                            });
                            let preferences = window.state::<Arc<Mutex<WorkspacePreference>>>();
                            if let Ok(mut guard) = preferences.lock() {
                                guard.selections.dropped_file = if payload.kind != "unsupported" {
                                    Some(first.clone())
                                } else {
                                    None
                                };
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
                let closing = app_handle.state::<Arc<AtomicBool>>();
                if !closing.swap(true, Ordering::SeqCst) {
                    api.prevent_exit();
                    let control = Arc::clone(app_handle.state::<Arc<SidecarControl>>().inner());
                    control.stopping.store(true, Ordering::SeqCst);
                    let force = Arc::clone(&control);
                    let live = Arc::clone(app_handle.state::<Arc<live_ipc::LiveState>>().inner());
                    let app = app_handle.clone();
                    schedule_bounded_shutdown(
                        SHUTDOWN_TIMEOUT,
                        move || {
                            live_ipc::shutdown_live_server(&live);
                            control.shutdown_until(Instant::now() + SHUTDOWN_TIMEOUT);
                        },
                        move || { force.terminate(); app.exit(code.unwrap_or(0)); },
                    );
                }
            }
        });
}

#[cfg(test)]
mod tests {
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
        schedule_bounded_shutdown(
            Duration::from_millis(50),
            move || {
                let _ = blocked.recv();
            },
            move || {
                finished.send(()).unwrap();
            },
        );
        result.recv_timeout(Duration::from_secs(1)).unwrap();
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
            ("headless_deadline", "DF628"),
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
    fn startup_crash_timeout_and_bad_handshake_fail_closed() {
        let crash = compile_peer("crash_before_ready");
        let crashed = Sidecar::spawn_with_timeout(&crash.executable, Duration::from_secs(2));
        assert!(
            matches!(&crashed, Err(BridgeFault("DF622"))),
            "{:?}",
            crashed.as_ref().err().map(|fault| fault.0)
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
        assert_eq!(classify_dropped_file_path(&weights_dir).unwrap().kind, "unsupported");
        fs::write(weights_dir.join("MODEL.SAFETENSORS"), b"w3").unwrap();
        assert_eq!(classify_dropped_file_path(&weights_dir).unwrap().kind, "weights");

        let p_bad = classify_dropped_file_path(&exe_file).unwrap();
        assert_eq!(p_bad.kind, "unsupported");

        let wire = serde_json::to_string(&p_src).unwrap();
        assert!(!wire.contains(&dir.to_string_lossy().to_string()));

        #[cfg(unix)]
        {
            let link_path = dir.join("alias.txt");
            std::os::unix::fs::symlink(&src_txt, &link_path).unwrap();
            let p_link = classify_dropped_file_path(&link_path).unwrap();
            assert_eq!(p_link.kind, "unsupported");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
