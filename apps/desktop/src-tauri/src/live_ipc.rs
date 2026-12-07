use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{Emitter, Manager};
use uuid::Uuid;

pub const LIVE_PROTOCOL: &str = "dataforge.live.v1";
pub(crate) const DUPLICATE_JSON_KEY: &str = "DF618: duplicate JSON object key";
pub const LIVE_CAPABILITIES: &[&str] = &[
    "schema.v2",
    "errors.v2",
    "batch.refs.v2",
    "guardrails.v2",
    "output.filter.v2",
];
const MAX_LIVE_LINE_BYTES: usize = 1024 * 1024;
const MAX_LIVE_CLIENTS: usize = 16;
const MAX_PENDING_CLIENTS: usize = 16;
const AUTH_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(3);
const MAX_RECENT_EVENTS: usize = 50;
const LONG_RPC_TIMEOUT: Duration = Duration::from_secs(900);

pub(crate) fn parse_request_json(raw: &str) -> Result<Value, serde_json::Error> {
    serde_json::from_str::<crate::StrictJson>(raw).map(crate::StrictJson::into_value)
}

pub(crate) fn invalid_request_id(raw: &str) -> Value {
    #[derive(Deserialize)]
    struct Envelope {
        id: Option<Value>,
    }

    // Recover only the response ID. Serde skips the invalid request body.
    serde_json::from_str::<Envelope>(raw)
        .ok()
        .and_then(|envelope| envelope.id)
        .filter(|id| id.is_string() || id.is_number())
        .unwrap_or(Value::Null)
}

const VALID_ROUTES: &[&str] = &[
    "home",
    "sources",
    "jobs",
    "datasets",
    "review",
    "search",
    "export",
    "studio",
    "eval",
    "diagnostics",
    "settings",
];

const HTTP_METHOD_PREFIXES: &[&[u8]] = &[
    b"GET ",
    b"POST ",
    b"PUT ",
    b"DELETE ",
    b"HEAD ",
    b"OPTIONS ",
    b"PATCH ",
    b"CONNECT ",
    b"TRACE ",
];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AgentSyncEvent {
    pub op_id: String,
    pub phase: String,
    pub actor: String,
    pub method: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_query: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_route: Option<String>,
    #[serde(default)]
    pub refresh_scopes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_action: Option<Value>,
    pub timestamp: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveIpcStatus {
    pub active: bool,
    pub protocol: String,
    pub host: String,
    pub port: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub discovery_path: Option<String>,
    pub auto_follow: bool,
    pub active_route: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_route: Option<String>,
    pub recent_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveDiscoveryFile {
    pub protocol: String,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub token: String,
    pub app_version: String,
    pub started_at_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ErrorDetail {
    pub code: String,
    pub category: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    pub retryable: bool,
    pub exit_code: i32,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ParamSpec {
    pub name: &'static str,
    #[serde(rename = "type")]
    pub param_type: &'static str,
    pub required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<&'static str>,
    pub description: &'static str,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MethodCatalogEntry {
    pub method: &'static str,
    pub needs_workspace: bool,
    pub route: &'static str,
    pub refresh_scopes: &'static [&'static str],
    pub long_timeout: bool,
    pub mutates: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_only: Option<bool>,
    pub destructive: bool,
    pub summary: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<&'static [ParamSpec]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub example: Option<&'static str>,
}

#[derive(Clone, Copy)]
pub struct MethodSpec {
    pub canonical: &'static str,
    pub needs_workspace: bool,
    pub route: &'static str,
    pub refresh_scopes: &'static [&'static str],
    pub long_timeout: bool,
    pub mutates: bool,
    pub destructive: bool,
    pub summary: &'static str,
    pub params: &'static [ParamSpec],
    pub example: &'static str,
}

impl MethodSpec {
    fn read_only(&self) -> bool {
        !self.mutates
    }
}

fn is_pro_training_rpc(method: &str) -> bool {
    matches!(
        method,
        "studio.estimate_vram" | "studio.export_training_preset"
            | "studio.import_training_preset" | "studio.whisper.finetune.launch"
    )
}

const fn p_req(name: &'static str, param_type: &'static str, description: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        param_type,
        required: true,
        default: None,
        description,
    }
}

const fn p_opt(
    name: &'static str,
    param_type: &'static str,
    default: Option<&'static str>,
    description: &'static str,
) -> ParamSpec {
    ParamSpec {
        name,
        param_type,
        required: false,
        default,
        description,
    }
}

const fn spec(
    canonical: &'static str,
    needs_workspace: bool,
    route: &'static str,
    refresh_scopes: &'static [&'static str],
    long_timeout: bool,
    mutates: bool,
    destructive: bool,
    summary: &'static str,
    params: &'static [ParamSpec],
    example: &'static str,
) -> MethodSpec {
    MethodSpec {
        canonical,
        needs_workspace,
        route,
        refresh_scopes,
        long_timeout,
        mutates,
        destructive,
        summary,
        params,
        example,
    }
}

const NO_PARAMS: &[ParamSpec] = &[];
const P_WORKSPACE_OPT: &[ParamSpec] = &[p_opt("workspace", "path", None, "Absolute workspace directory path")];
const P_SOURCE_FILE: &[ParamSpec] = &[p_req("source", "path", "Absolute path to local source file")];
const P_URL: &[ParamSpec] = &[p_req("url", "string", "HTTP/HTTPS source URL")];
const P_PROFILE_LIST: &[ParamSpec] = &[p_opt("suffix", "string", Some(".txt"), "File extension filter (e.g. .txt, .srt, .pdf)")];
const P_JOB_SUBMIT: &[ParamSpec] = &[
    p_req("materialization_id", "string", "Source materialization ID"),
    p_req("profile", "string", "Extraction profile (text|subtitle|document|media)"),
];
const P_JOB_ID: &[ParamSpec] = &[p_req("job_id", "string", "Worker job ID")];
const P_PAGE_LIMIT_CURSOR: &[ParamSpec] = &[
    p_opt("limit", "integer", Some("20"), "Maximum items to return"),
    p_opt("cursor", "string", Some(""), "Pagination cursor"),
];
const P_DATASET_SEARCH: &[ParamSpec] = &[
    p_req("query", "string", "Dataset display name substring"),
    p_opt("limit", "integer", Some("20"), "Maximum datasets to return"),
    p_opt("cursor", "string", Some(""), "Pagination cursor"),
];
const P_MANIFEST_ID: &[ParamSpec] = &[p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID")];
const P_DATASET_RENAME: &[ParamSpec] = &[
    p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID"),
    p_req("display_name", "string", "New human-readable dataset name"),
];
const P_DATASET_PAGE: &[ParamSpec] = &[
    p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID"),
    p_opt("split", "string", Some("train"), "Dataset split name (train|validation|test)"),
    p_opt("limit", "integer", Some("20"), "Maximum records to return"),
    p_opt("cursor", "string", Some(""), "Pagination cursor"),
];
const P_REVIEW_LIST: &[ParamSpec] = &[
    p_opt("state", "string", Some("OPEN"), "Review state filter (OPEN|CLAIMED|DECIDED|CANCELLED|INVALID or empty for all)"),
    p_opt("limit", "integer", Some("20"), "Maximum review items to return"),
    p_opt("cursor", "string", Some(""), "Pagination cursor"),
];
const P_REVIEW_ID: &[ParamSpec] = &[p_req("review_id", "string", "Review item ID")];
const P_REVIEW_ACCEPT: &[ParamSpec] = &[
    p_req("review_id", "string", "Review item ID"),
    p_req("expected_version", "integer", "Optimistic concurrency version"),
];
const P_REVIEW_REJECT: &[ParamSpec] = &[
    p_req("review_id", "string", "Review item ID"),
    p_req("expected_version", "integer", "Optimistic concurrency version"),
    p_opt("reason_code", "string", Some("NOT_USABLE"), "Rejection reason code"),
];
const P_REVIEW_EDIT: &[ParamSpec] = &[
    p_req("review_id", "string", "Review item ID"),
    p_req("expected_version", "integer", "Optimistic concurrency version"),
    p_req("input", "string", "Updated record text"),
];
const P_SEARCH_QUERY: &[ParamSpec] = &[
    p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID"),
    p_req("manifest_content_hash", "string", "Dataset manifest content hash"),
    p_req("query", "string", "Full-text search query"),
    p_opt("limit", "integer", Some("20"), "Maximum matches to return"),
    p_opt("cursor", "string", Some(""), "Pagination cursor"),
];
const P_MANIFEST_HASH: &[ParamSpec] = &[
    p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID"),
    p_req("manifest_content_hash", "string", "Dataset manifest content hash"),
];
const P_EXPORT_RUN: &[ParamSpec] = &[
    p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID"),
    p_req("manifest_content_hash", "string", "Dataset manifest content hash"),
    p_req("destination_root", "path", "Absolute output directory path"),
];
const P_DIAG_VERIFY: &[ParamSpec] = &[
    p_req("kind", "string", "Verification target kind (run|artifact)"),
    p_req("identifier", "string", "Run ID or artifact ID"),
];
const P_DIAG_FIX_SAFE: &[ParamSpec] = &[
    p_req("confirmation", "string", "Safety phrase REVALIDATE_STALE_CACHE_MAPPINGS"),
    p_req("expected_count", "integer", "Expected stale mapping count from diagnostics.status"),
];
const P_ENABLED: &[ParamSpec] = &[
    p_req("enabled", "boolean", "Whether feature is enabled"),
    p_opt("confirmation", "string", Some("OWNER_CONFIRMED_DEVELOPER_MODE"), "Protocol confirmation phrase (auto-populated)"),
];
const P_PLUGIN_INVOKE: &[ParamSpec] = &[
    p_req("plugin_id", "string", "Installed plugin ID"),
    p_opt("payload", "object", Some("{}"), "JSON payload object passed to plugin process"),
];
const P_REPO_URL: &[ParamSpec] = &[p_req("repository_url", "string", "Plugin Git repository URL")];
const P_REPO_INSTALL: &[ParamSpec] = &[
    p_req("repository_url", "string", "Plugin Git repository URL"),
    p_req("revision", "string", "Pinned Git commit SHA"),
    p_req("manifest_sha256", "string", "Expected plugin manifest SHA-256"),
    p_req("tree_sha256", "string", "Expected Git tree SHA-256"),
    p_opt("confirmation", "string", Some("INSTALL_PINNED_PLUGIN_REVISION"), "Protocol confirmation phrase (auto-populated)"),
];
const P_CAP_INSTALL: &[ParamSpec] = &[
    p_req("capability", "string", "Capability pack name (documents|asr)"),
    p_opt("network_consent", "boolean", Some("false"), "Must be true to allow download"),
    p_opt("confirmation", "string", Some("INSTALL_FIRST_PARTY_CAPABILITY"), "Protocol confirmation phrase (auto-populated)"),
];
const P_INSTALL_ID: &[ParamSpec] = &[p_req("install_id", "string", "Async install operation ID")];
const P_CAP_PATH: &[ParamSpec] = &[
    p_req("key", "string", "Capability path key (docling_artifacts|asr_model)"),
    p_req("path", "path", "Absolute local path to capability assets"),
];
const P_PLUGIN_TRUST: &[ParamSpec] = &[
    p_req("plugin_id", "string", "Plugin ID"),
    p_req("repository_url", "string", "Plugin Git repository URL"),
    p_req("revision", "string", "Trusted Git commit SHA"),
    p_opt("confirmation", "string", Some("TRUST_EXACT_PLUGIN_REVISION"), "Protocol confirmation phrase (auto-populated)"),
];
const P_PLUGIN_ENABLED: &[ParamSpec] = &[
    p_req("plugin_id", "string", "Plugin ID"),
    p_req("enabled", "boolean", "Enable or disable plugin"),
];
const P_PLUGIN_ID: &[ParamSpec] = &[
    p_req("plugin_id", "string", "Plugin ID"),
    p_opt("confirmation", "string", Some("REMOVE_PLUGIN_RUNTIME_ONLY"), "Protocol confirmation phrase (auto-populated)"),
];
const P_COLAB_CONFIGURE: &[ParamSpec] = &[
    p_opt("client_id", "string", None, "Google OAuth client ID (omit to keep current)"),
    p_opt("default_spec", "string", None, "Default Colab runtime spec (omit to keep current)"),
    p_opt("execution_mode", "string", None, "Execution backend (colab_api|local|notebook_fallback; omit to keep current)"),
    p_opt("allow_gpu_fallback", "boolean", None, "Fallback when preferred GPU spec is unavailable"),
    p_opt("idle_timeout_minutes", "integer", None, "Auto-disconnect idle timeout in minutes"),
    p_opt("local_device", "string", None, "Preferred local device (auto|mps|cuda|cpu)"),
    p_opt("local_python", "path", None, "Absolute path to local Python interpreter"),
    p_opt("colab_gpu_fallback_order", "array", None, "Ordered fallback GPU names (H100|A100|L4|G4|T4)"),
];
const P_COLAB_LOGIN: &[ParamSpec] = &[
    p_opt("client_id", "string", Some(""), "Google OAuth client ID"),
    p_opt("client_id_file", "path", Some(""), "Absolute path to Google OAuth client_secret JSON file"),
];
const P_COLAB_EXEC_CELL: &[ParamSpec] = &[
    p_req("code", "string", "Python code cell to run on active runtime"),
    p_opt("execution_mode", "string", Some(""), "Backend override (colab_api|local)"),
    p_opt("runtime_spec", "string", Some(""), "Colab runtime tier spec"),
    p_opt("reset_runtime", "boolean", Some("false"), "Reset Jupyter/kernel state before execution"),
    p_opt("timeout_s", "integer", Some("120"), "Execution timeout in seconds"),
];
const P_COLAB_DISCONNECT: &[ParamSpec] = &[p_opt("suppress_errors", "boolean", Some("true"), "Suppress API errors when already disconnected")];
const P_NOTEBOOK_EXPORT: &[ParamSpec] = &[
    p_req("base_model", "string", "Hugging Face model ID or local model path"),
    p_opt("manifest_artifact_id", "string", Some(""), "Optional dataset manifest artifact ID"),
    p_opt("epochs", "integer", Some("1"), "Training epochs"),
    p_opt("lora_r", "integer", Some("16"), "LoRA rank"),
    p_opt("learning_rate", "number", Some("0.0002"), "AdamW learning rate"),
    p_opt("runtime_spec", "string", Some(""), "Target Colab runtime spec"),
    p_opt("vaccine_vector_id", "string", Some(""), "Optional vaccine steering vector ID"),
    p_opt("lisa_layers", "string", Some(""), "Optional LISA layer count"),
    p_opt("scratchpad_code", "string", Some(""), "Extra Python cell appended to notebook"),
    p_opt("training_objective", "string", None, "Training objective (sft|dpo|orpo)"),
    p_opt("beta", "number", None, "Preference objective beta (0.01..5.0)"),
    p_opt("preference_source", "string", None, "Preference source (pairs|dataset)"),
    p_opt("pair_trait_filter", "string", None, "Optional pair trait filter"),
    p_opt("resume_from_checkpoint", "path", None, "Optional checkpoint path"),
    p_opt("colab_gpu_fallback_order", "array", None, "Ordered fallback GPU names (H100|A100|L4|G4|T4)"),
    p_opt("pro_config", "object", None, "Optional Pro Training overrides"),
];
const P_LOCAL_PROBE: &[ParamSpec] = &[p_opt("python_executable", "path", Some(""), "Optional Python executable path to probe")];
const P_IMPORT_PAIRS: &[ParamSpec] = &[
    p_req("source", "path", "Absolute path to SFT/contrastive JSONL file"),
    p_opt("display_name", "string", Some(""), "Optional display name"),
];
const P_PAIRS_LIST: &[ParamSpec] = &[p_opt("trait", "string", Some(""), "Optional trait name filter")];
const P_PAIRS_ADD: &[ParamSpec] = &[
    p_req("trait", "string", "Steering trait identifier"),
    p_req("prompt", "string", "Contrastive prompt"),
    p_req("positive_response", "string", "Desired response"),
    p_req("negative_response", "string", "Undesired response"),
];
const P_PAIR_ID: &[ParamSpec] = &[p_req("pair_id", "string", "Contrastive pair ID")];
const P_PAIRS_FROM_DS: &[ParamSpec] = &[
    p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID"),
    p_req("trait", "string", "Target trait name"),
];
const P_PAIRS_EXPORT_PREFERENCE: &[ParamSpec] = &[
    p_opt("trait", "string", None, "Optional pair trait filter"),
    p_opt("output_name", "string", None, "Optional preference export name"),
];
const P_EVAL_DIFF_RUNS: &[ParamSpec] = &[
    p_req("run_ids", "array", "Ordered run IDs; the first is the baseline"),
    p_opt("metrics", "array", None, "Metric names to compare"),
];
const P_EVAL_RUN_RUBRIC: &[ParamSpec] = &[
    p_req("rubric", "object", "Inline rubric or saved rubric ID object"),
    p_opt("suite_name", "string", None, "Optional suite name"),
    p_opt("run_id", "string", None, "Optional Studio run ID"),
    p_opt("adapter_path", "path", None, "Optional absolute adapter path"),
    p_opt("samples", "array", None, "Optional list of sample objects"),
    p_opt("execution_mode", "string", None, "Optional execution backend"),
    p_opt("runtime_spec", "string", None, "Optional Colab runtime spec"),
];
const P_EVAL_RESULTS_LIST: &[ParamSpec] = &[
    p_opt("limit", "integer", Some("20"), "Maximum number of results (1..200)"),
    p_opt("run_id", "string", None, "Optional Studio run ID filter"),
];
const P_BUNDLES_LIST: &[ParamSpec] = &[
    p_opt("modality", "string", None, "Optional modality filter (text|vlm|audio_stt)"),
    p_opt("limit", "integer", Some("50"), "Maximum number of bundles (1..200)"),
];
const P_BUNDLES_GET: &[ParamSpec] = &[
    p_req("bundle_id", "string", "Multimodal bundle ID"),
    p_opt("verify", "boolean", None, "Verify shard and asset SHA-256 digests"),
];
const P_BUNDLES_REGISTER_ASSET: &[ParamSpec] = &[
    p_req("source_path", "path", "Absolute local path to the image/audio asset"),
    p_req("media_type", "string", "MIME type (e.g. image/png, audio/wav)"),
    p_opt("metadata", "object", None, "Optional asset metadata JSON object"),
    p_opt("rights", "object", None, "Optional provenance/rights JSON object"),
    p_opt("parent_digest", "string", None, "Optional parent asset sha256:<hex> digest"),
    p_opt("transform_fingerprint", "string", None, "Optional transform fingerprint"),
];
const P_BUNDLES_BUILD: &[ParamSpec] = &[
    p_req("modality", "string", "Bundle modality (text|vlm|audio_stt)"),
    p_req("samples", "array", "List of multimodal sample objects"),
    p_opt("shard_size", "integer", None, "Optional positive samples-per-shard count"),
];
const P_ESTIMATE_VRAM: &[ParamSpec] = &[
    p_req("base_model", "string", "Hugging Face model ID or local model path"),
    p_opt("target_family", "string", Some("text_causal"), "Training model family"),
    p_opt("batch_size", "integer", Some("2"), "Per-device train batch size"),
    p_opt("max_seq_length", "integer", Some("2048"), "Maximum sequence length"),
    p_opt("lora_r", "integer", Some("16"), "LoRA rank"),
    p_opt("quantization_mode", "string", None, "Weight quantization (none|4bit|8bit)"),
    p_opt("gradient_checkpointing", "string", None, "Checkpointing mode (off|standard|unsloth)"),
    p_opt("available_vram_gb", "number", None, "Available VRAM in GiB"),
    p_opt("pro_config", "object", None, "Optional Pro Training overrides"),
    p_opt("max_pixels", "integer", None, "Image pixel budget for VLM input"),
    p_opt("known_model_params_b", "number", None, "Known parameter count in billions"),
];
const P_EXPORT_TRAINING_PRESET: &[ParamSpec] = &[
    p_opt("pro_config", "object", None, "Optional Pro Training overrides"),
    p_opt("name", "string", Some(""), "Preset name"),
    p_opt("target_family", "string", Some("text_causal"), "Training model family"),
    p_opt("notes", "string", Some(""), "Preset notes"),
    p_opt("hyperparameters", "object", None, "Optional preset hyperparameters"),
];
const P_IMPORT_TRAINING_PRESET: &[ParamSpec] = &[
    p_req("preset_json", "object", "Training preset object or serialized JSON"),
];
const P_VLM_FINETUNE_LAUNCH: &[ParamSpec] = &[
    p_req("bundle_id", "string", "Verified multimodal VLM bundle ID"),
    p_req("base_model", "string", "Hugging Face model ID or local model path"),
    p_opt("output_name", "string", None, "Optional adapter output directory slug"),
    p_opt("epochs", "integer", Some("1"), "Training epochs (1..20)"),
    p_opt("lora_r", "integer", Some("16"), "LoRA rank (4|8|16|32|64|128)"),
    p_opt("lora_alpha", "integer", None, "LoRA alpha scaling parameter"),
    p_opt("learning_rate", "number", Some("0.0002"), "Learning rate"),
    p_opt("batch_size", "integer", Some("1"), "Per-device train batch size"),
    p_opt("max_seq_length", "integer", Some("2048"), "Maximum sequence length"),
    p_opt("min_pixels", "integer", None, "Minimum vision processor pixel budget"),
    p_opt("max_pixels", "integer", None, "Maximum vision processor pixel budget"),
    p_opt("load_in_4bit", "boolean", Some("false"), "Enable 4-bit quantization on CUDA"),
    p_opt("model_revision", "string", None, "Optional 40-char pinned Hugging Face commit SHA"),
    p_opt("execution_mode", "string", None, "Execution backend (local|ssh_remote|colab_api|notebook_fallback)"),
    p_opt("runtime_spec", "string", None, "Optional runtime spec override"),
    p_opt("allow_unsloth_lgpl", "boolean", Some("false"), "Explicit opt-in to LGPL/AGPL Unsloth VLM fast-path"),
    p_opt("async_mode", "boolean", Some("true"), "Run training asynchronously in background"),
    p_opt("pro_config", "object", None, "Optional Pro Training overrides"),
];
const P_WHISPER_FINETUNE_LAUNCH: &[ParamSpec] = &[
    p_req("bundle_id", "string", "Verified multimodal audio_stt bundle ID"),
    p_req("base_model", "string", "Hugging Face Whisper model ID or local model path"),
    p_opt("output_name", "string", None, "Optional adapter output directory slug"),
    p_opt("epochs", "integer", Some("1"), "Training epochs (1..20)"),
    p_opt("lora_r", "integer", Some("16"), "LoRA rank (4|8|16|32|64|128)"),
    p_opt("lora_alpha", "integer", None, "LoRA alpha scaling parameter"),
    p_opt("learning_rate", "number", Some("0.0002"), "Learning rate"),
    p_opt("batch_size", "integer", Some("1"), "Per-device train batch size"),
    p_opt("language", "string", None, "Optional spoken language"),
    p_opt("task", "string", Some("transcribe"), "Whisper task (transcribe|translate)"),
    p_opt("max_duration_ms", "integer", Some("30000"), "Maximum audio clip duration in milliseconds"),
    p_opt("load_in_4bit", "boolean", Some("false"), "Enable 4-bit quantization on CUDA"),
    p_opt("model_revision", "string", None, "Optional 40-char pinned Hugging Face commit SHA"),
    p_opt("execution_mode", "string", None, "Optional execution backend"),
    p_opt("runtime_spec", "string", None, "Optional runtime spec override"),
    p_opt("async_mode", "boolean", Some("true"), "Run training asynchronously in background"),
    p_opt("pro_config", "object", None, "Optional Pro Training overrides"),
];
const P_FINETUNE_LAUNCH: &[ParamSpec] = &[
    p_req("base_model", "string", "Hugging Face model ID or local model path"),
    p_req("manifest_artifact_id", "string", "Dataset manifest artifact ID"),
    p_opt("epochs", "integer", Some("1"), "Training epochs"),
    p_opt("lora_r", "integer", Some("16"), "LoRA rank"),
    p_opt("learning_rate", "number", Some("0.0002"), "Learning rate"),
    p_opt("runtime_spec", "string", Some(""), "Colab runtime spec"),
    p_opt("execution_mode", "string", Some(""), "Execution backend (colab_api|local|notebook_fallback)"),
    p_opt("vaccine_vector_id", "string", Some(""), "Optional vaccine steering vector ID"),
    p_opt("lisa_layers", "integer", None, "Optional LISA active layer count"),
    p_opt("training_objective", "string", None, "Training objective (sft|dpo|orpo)"),
    p_opt("beta", "number", None, "Preference objective beta (0.01..5.0)"),
    p_opt("preference_source", "string", None, "Preference source (pairs|dataset)"),
    p_opt("pair_trait_filter", "string", None, "Optional pair trait filter"),
    p_opt("resume_from_checkpoint", "path", None, "Optional checkpoint path"),
    p_opt("colab_gpu_fallback_order", "array", None, "Ordered fallback GPU names (H100|A100|L4|G4|T4)"),
    p_opt("pro_config", "object", None, "Optional Pro Training overrides"),
];
const P_STEER_EXTRACT: &[ParamSpec] = &[
    p_req("base_model", "string", "Base model ID or local path"),
    p_req("trait", "string", "Steering trait name"),
    p_opt("layer_fraction", "number", Some("0.6"), "Normalized layer depth (0..1)"),
    p_opt("runtime_spec", "string", Some(""), "Colab runtime spec"),
    p_opt("execution_mode", "string", Some(""), "Execution backend"),
];
const P_STEER_COMPARE: &[ParamSpec] = &[
    p_req("vector_id", "string", "Steering vector ID"),
    p_opt("prompt", "string", Some(""), "Single evaluation prompt"),
    p_opt("prompts", "array", None, "List of evaluation prompts"),
    p_opt("alpha", "number", Some("1.0"), "Steering multiplier alpha"),
    p_opt("bake_mode", "string", Some("none"), "Steering mode (none|orthogonalize|bias_shift)"),
    p_opt("execution_mode", "string", Some(""), "Execution backend"),
];
const P_ADAPTER_COMPARE: &[ParamSpec] = &[
    p_req("run_id", "string", "Fine-tune run ID"),
    p_opt("prompt", "string", Some(""), "Single evaluation prompt"),
    p_opt("prompts", "array", None, "List of evaluation prompts"),
    p_opt("runtime_spec", "string", Some(""), "Colab runtime spec"),
    p_opt("execution_mode", "string", Some(""), "Execution backend"),
];
const P_MODEL_EXPORT: &[ParamSpec] = &[
    p_opt("run_id", "string", Some(""), "Fine-tune run ID (if exporting an adapter/model)"),
    p_opt("vector_id", "string", Some(""), "Optional steering vector ID to bake"),
    p_opt("export_format", "string", Some("gguf_q4_k_m"), "Output format (gguf_q4_k_m|gguf_q8_0|gguf_f16|hf_merged)"),
    p_opt("bake_mode", "string", Some("none"), "Steering bake mode (none|orthogonalize|bias_shift)"),
    p_opt("alpha", "number", Some("1.0"), "Steering multiplier alpha"),
    p_opt("output_name", "string", Some(""), "Output artifact name"),
    p_opt("runtime_spec", "string", Some(""), "Colab runtime spec"),
    p_opt("execution_mode", "string", Some(""), "Execution backend"),
];
const P_WEIGHTS_INSPECT: &[ParamSpec] = &[
    p_opt("run_id", "string", Some(""), "Studio run ID"),
    p_opt("path", "path", Some(""), "Absolute path to safetensors/zip artifact"),
];
const P_WEIGHTS_EDIT: &[ParamSpec] = &[
    p_req("output_name", "string", "Output weight artifact name"),
    p_opt("run_id", "string", Some(""), "Source Studio run ID"),
    p_opt("path", "path", Some(""), "Source safetensors/zip artifact path"),
    p_opt("global_scale", "number", Some("1.0"), "Global weight scale factor"),
    p_opt("layer_scales", "object", None, "Per-layer scale map {layer: scale}"),
    p_opt("zero_modules", "array", None, "Module names to zero out"),
];
const P_WEIGHTS_STREAM_BAKE: &[ParamSpec] = &[
    p_req("source_path", "path", "Absolute path to model safetensors/checkpoint"),
    p_opt("vector_id", "string", Some(""), "Steering vector ID (required for vector modes)"),
    p_opt("mode", "string", Some("orthogonalize"), "Surgery mode (orthogonalize|bias_shift|layer_scale)"),
    p_opt("output_name", "string", Some(""), "Output model directory/file name"),
    p_opt("alpha", "number", Some("1.0"), "Steering multiplier alpha"),
    p_opt("layer_indices", "array", None, "Target transformer layer indices"),
    p_opt("layer_scale", "number", Some("1.0"), "Per-layer scale factor"),
    p_opt("target_submodules", "array", None, "Target linear submodules (default o_proj, down_proj)"),
];
const P_VECTOR_ID: &[ParamSpec] = &[p_req("vector_id", "string", "Steering vector ID")];
const P_VECTOR_EDIT: &[ParamSpec] = &[
    p_req("vector_id", "string", "Steering vector ID"),
    p_opt("scale", "number", Some("1.0"), "Multiplier applied to vector"),
    p_opt("normalize", "boolean", Some("false"), "Unit-normalize vector"),
    p_opt("clamp_abs", "number", None, "Clamp absolute magnitude"),
    p_opt("keep_top_k", "integer", None, "Keep top-K components by magnitude"),
    p_opt("zero_neuron_indices", "array", None, "Neuron indices to zero out"),
    p_opt("new_trait_name", "string", None, "Optional derived vector trait name"),
];
const P_RUN_ID: &[ParamSpec] = &[p_req("run_id", "string", "Studio run ID")];
const P_HF_STATUS: &[ParamSpec] = &[p_opt(
    "verify",
    "boolean",
    Some("false"),
    "Verify stored Hugging Face token with /api/whoami-v2",
)];
const P_HF_AUTH: &[ParamSpec] = &[
    p_req("action", "string", "Auth action (set|clear|verify)"),
    p_opt(
        "token",
        "string",
        Some(""),
        "Hugging Face access token (used when action=set)",
    ),
];
const P_HF_SEARCH: &[ParamSpec] = &[
    p_req("query", "string", "Search query"),
    p_opt("kind", "string", Some("model"), "Repository kind (model|dataset)"),
    p_opt("limit", "integer", Some("10"), "Maximum results (1..20)"),
    p_opt(
        "safetensors_only",
        "boolean",
        Some("true"),
        "Filter models to safetensors format",
    ),
];
const P_HF_PULL: &[ParamSpec] = &[
    p_req("repo_id", "string", "Hugging Face repository ID (owner/name)"),
    p_req(
        "revision",
        "string",
        "Pinned 40-character hexadecimal Commit-SHA revision",
    ),
    p_opt("kind", "string", Some("model"), "Repository kind (model|dataset)"),
    p_opt(
        "files",
        "string",
        Some(""),
        "Optional comma-separated or JSON list of files",
    ),
];
const P_HF_PUSH: &[ParamSpec] = &[
    p_req("repo_id", "string", "Target Hugging Face repository ID (owner/name)"),
    p_req(
        "artifact_kind",
        "string",
        "Artifact kind (lora_adapter|steering_vector|gguf|hf_merged)",
    ),
    p_opt("run_id", "string", Some(""), "Source Studio run ID"),
    p_opt("vector_id", "string", Some(""), "Source steering vector ID"),
    p_opt(
        "source_path",
        "path",
        Some(""),
        "Optional absolute path to artifact file or directory",
    ),
    p_opt("private", "boolean", Some("true"), "Create private Hugging Face repo"),
    p_opt("license", "string", Some("apache-2.0"), "Model Card license identifier"),
    p_opt("commit_message", "string", Some(""), "Optional commit summary"),
    p_opt("branch", "string", Some("main"), "Target Hugging Face repository branch"),
    p_opt(
        "confirmation",
        "string",
        Some("PUSH_HUGGINGFACE_HUB"),
        "Confirmation phrase PUSH_HUGGINGFACE_HUB",
    ),
];
const P_SSH_CONFIGURE: &[ParamSpec] = &[
    p_opt("host_id", "string", None, "SSH host profile identifier (default: default)"),
    p_opt("hostname", "string", None, "Remote GPU host IP or DNS name"),
    p_opt("port", "integer", None, "Remote SSH port (1..65535, default 22)"),
    p_opt("username", "string", None, "Remote SSH login user (default root)"),
    p_opt("remote_work_dir", "string", None, "Remote working directory for scripts and artifacts"),
    p_opt("remote_python", "string", None, "Remote Python interpreter binary path"),
    p_opt("host_key_policy", "string", None, "Host key policy (strict|accept_new)"),
    p_opt("known_hosts_path", "path", None, "Optional absolute known_hosts file path"),
    p_opt("connect_timeout_s", "integer", None, "SSH connect timeout in seconds (3..120)"),
    p_opt("set_as_default_mode", "boolean", None, "Switch Studio execution_mode to ssh_remote"),
];
const P_SSH_PROBE: &[ParamSpec] = &[
    p_opt("host_id", "string", Some(""), "Optional SSH host profile identifier"),
];
const P_SECRETS_STATUS: &[ParamSpec] = &[
    p_opt("slot", "string", Some(""), "Optional secret slot name to inspect"),
];
const P_SECRETS_SET: &[ParamSpec] = &[
    p_req("slot", "string", "Secret slot identifier (for example ssh_key:default)"),
    p_req("value", "string", "Secret material to store in OS Keychain"),
];
const P_SECRETS_DELETE: &[ParamSpec] = &[
    p_req("slot", "string", "Secret slot identifier to delete"),
];

pub const RPC_METHODS: &[MethodSpec] = &[
    spec("health.ping", false, "home", &[], false, false, false, "Check sidecar health and version", NO_PARAMS, r#"dforge rpc health.ping"#),
    spec("workspace.check", true, "home", &["workspace"], false, false, false, "Validate workspace integrity", P_WORKSPACE_OPT, r#"dforge ws check"#),
    spec("workspace.init", true, "home", &["workspace", "jobs", "datasets", "review", "studio", "eval"], false, true, false, "Initialize a DataForge workspace", P_WORKSPACE_OPT, r#"dforge ws open /path/to/ws --init"#),
    spec("source.ingest_file", true, "sources", &["sources", "jobs"], true, true, false, "Ingest a local file into workspace sources", P_SOURCE_FILE, r#"dforge src ingest ./notes.md"#),
    spec("source.url.inspect", true, "sources", &["sources"], false, false, false, "Inspect a URL source without downloading", P_URL, r#"dforge src url-inspect https://example.com/doc.txt"#),
    spec("source.url.ingest", true, "sources", &["sources", "jobs"], true, true, false, "Ingest content from a URL source", P_URL, r#"dforge src url-ingest https://example.com/doc.txt"#),
    spec("profile.list", false, "sources", &[], false, false, false, "List ingestion profiles available for a file suffix", P_PROFILE_LIST, r#"dforge src profiles .pdf"#),
    spec("job.submit", true, "jobs", &["jobs"], false, true, false, "Submit an extraction job for a materialized source", P_JOB_SUBMIT, r#"dforge --wait job submit <mat_id> text"#),
    spec("job.list_recent", true, "jobs", &["jobs"], false, false, false, "List recent background jobs", NO_PARAMS, r#"dforge job ls"#),
    spec("job.status", true, "jobs", &["jobs"], false, false, false, "Get status and metrics for a job", P_JOB_ID, r#"dforge job status <job_id>"#),
    spec("job.cancel", true, "jobs", &["jobs"], false, true, false, "Cancel an active job", P_JOB_ID, r#"dforge job cancel <job_id>"#),
    spec("job.resume", true, "jobs", &["jobs"], false, true, false, "Resume an interrupted job", P_JOB_ID, r#"dforge job resume <job_id>"#),
    spec("job.retry", true, "jobs", &["jobs"], false, true, false, "Retry retryable failed tasks in a job", P_JOB_ID, r#"dforge job retry <job_id>"#),
    spec("dataset.list", true, "datasets", &["datasets"], false, false, false, "List verified datasets in workspace", P_PAGE_LIMIT_CURSOR, r#"dforge ds ls --limit 20"#),
    spec("dataset.search_names", true, "datasets", &["datasets"], false, false, false, "Search dataset names by substring", P_DATASET_SEARCH, r#"dforge ds search sft"#),
    spec("dataset.get", true, "datasets", &["datasets"], false, false, false, "Get dataset manifest summary", P_MANIFEST_ID, r#"dforge ds get <manifest_id>"#),
    spec("dataset.rename", true, "datasets", &["datasets", "search", "export", "studio"], false, true, false, "Rename a dataset display label", P_DATASET_RENAME, r#"dforge ds rename <manifest_id> "Clean SFT""#),
    spec("dataset.page", true, "datasets", &["datasets"], false, false, false, "Paginate records in a dataset split", P_DATASET_PAGE, r#"dforge ds page <manifest_id> --split train --limit 10"#),
    spec("review.list", true, "review", &["review"], false, false, false, "List review queue items by state", P_REVIEW_LIST, r#"dforge rev ls --state OPEN --limit 10"#),
    spec("review.get", true, "review", &["review"], false, false, false, "Inspect a single review item", P_REVIEW_ID, r#"dforge rev get <review_id>"#),
    spec("review.accept", true, "review", &["review", "datasets", "workspace"], false, true, false, "Accept a review item at expected version", P_REVIEW_ACCEPT, r#"dforge rev accept <review_id> 1"#),
    spec("review.reject", true, "review", &["review", "workspace"], false, true, false, "Reject a review item with optional reason code", P_REVIEW_REJECT, r#"dforge rev reject <review_id> 1 --reason NOT_USABLE"#),
    spec("review.edit", true, "review", &["review", "jobs", "workspace"], false, true, false, "Edit review item text at expected version", P_REVIEW_EDIT, r#"dforge rev edit <review_id> 1 "Corrected text""#),
    spec("search.query", true, "search", &["search"], false, false, false, "Search records inside a verified dataset", P_SEARCH_QUERY, r#"dforge find <manifest_id> <hash> "keyword""#),
    spec("export.prepare", true, "export", &["export"], false, false, false, "Preview export metadata and checksums", P_MANIFEST_HASH, r#"dforge exp prepare <manifest_id> <hash>"#),
    spec("export.run", true, "export", &["export", "datasets"], true, true, false, "Export verified dataset files to destination", P_EXPORT_RUN, r#"dforge exp run <manifest_id> <hash> /tmp/out"#),
    spec("diagnostics.status", true, "diagnostics", &["diagnostics"], false, false, false, "Get workspace diagnostics summary", NO_PARAMS, r#"dforge diag status"#),
    spec("diagnostics.doctor", true, "diagnostics", &["diagnostics"], false, false, false, "Run integrity checks across workspace state", NO_PARAMS, r#"dforge diag doctor"#),
    spec("diagnostics.verify", true, "diagnostics", &["diagnostics"], false, false, false, "Verify integrity of a run or artifact", P_DIAG_VERIFY, r#"dforge diag verify artifact <artifact_id>"#),
    spec("diagnostics.fix_safe", true, "diagnostics", &["diagnostics"], false, true, true, "Revalidate stale cache mappings safely", P_DIAG_FIX_SAFE, r#"dforge --yes diag fix --confirm REVALIDATE_STALE_CACHE_MAPPINGS --expected 1"#),
    spec("plugin.list", false, "settings", &["settings", "diagnostics"], false, false, false, "List installed plugins and capabilities", NO_PARAMS, r#"dforge plugin ls"#),
    spec("plugin.developer_mode.set", false, "settings", &["settings"], false, true, true, "Toggle plugin developer mode", P_ENABLED, r#"dforge --yes plugin dev on"#),
    spec("plugin.invoke", false, "settings", &["settings"], false, true, false, "Invoke a plugin process operation", P_PLUGIN_INVOKE, r#"dforge plugin invoke my-plugin '{}'"#),
    spec("plugin.repository.inspect", false, "settings", &["settings"], false, false, false, "Inspect remote plugin repository manifest", P_REPO_URL, r#"dforge plugin repo-inspect https://example.com/plugin.git"#),
    spec("plugin.repository.install", false, "settings", &["settings"], true, true, true, "Install plugin from pinned git revision", P_REPO_INSTALL, r#"dforge --yes plugin repo-install https://example.com/plugin.git --rev <sha> --manifest-sha <sha256> --tree-sha <sha256>"#),
    spec("plugin.capability.install", false, "settings", &["settings", "diagnostics"], true, true, true, "Install optional documents/ASR capability pack", P_CAP_INSTALL, r#"dforge --yes plugin cap-install documents --consent"#),
    spec("plugin.install.status", false, "settings", &["settings"], false, false, false, "Check background plugin/capability install status", P_INSTALL_ID, r#"dforge plugin install-status <install_id>"#),
    spec("capability.path.set", false, "settings", &["settings", "diagnostics"], false, true, false, "Set local path override for capability assets", P_CAP_PATH, r#"dforge plugin cap-path asr_model /path/to/model"#),
    spec("plugin.trust_revision", false, "settings", &["settings"], false, true, true, "Trust pinned revision for an installed plugin", P_PLUGIN_TRUST, r#"dforge --yes plugin trust <plugin_id> https://example.com/plugin.git <sha>"#),
    spec("plugin.set_enabled", false, "settings", &["settings"], false, true, false, "Enable or disable an installed plugin", P_PLUGIN_ENABLED, r#"dforge plugin enable <plugin_id>"#),
    spec("plugin.remove", false, "settings", &["settings"], false, true, true, "Remove an installed plugin", P_PLUGIN_ID, r#"dforge --yes plugin rm <plugin_id>"#),
    spec("studio.overview", true, "studio", &["studio"], false, false, false, "Get Studio datasets, vectors, runs, and hardware summary", NO_PARAMS, r#"dforge studio overview"#),
    spec("studio.colab.status", true, "studio", &["studio"], false, false, false, "Get Colab OAuth and runtime status", NO_PARAMS, r#"dforge studio colab"#),
    spec("studio.colab.configure", true, "studio", &["studio", "eval"], false, true, false, "Configure Studio execution mode and Colab/local defaults", P_COLAB_CONFIGURE, r#"dforge studio colab-config --mode local --local-device mps"#),
    spec("studio.colab.login", true, "studio", &["studio"], true, true, false, "Start Google OAuth flow for Colab runtime access", P_COLAB_LOGIN, r#"dforge studio colab-login --client-id <oauth_client_id>"#),
    spec("studio.colab.specs", true, "studio", &["studio"], false, false, false, "List supported Colab GPU/TPU runtime specs", NO_PARAMS, r#"dforge studio specs"#),
    spec("studio.colab.exec_cell", true, "studio", &["studio"], true, true, false, "Execute Python cell on Colab or local runtime", P_COLAB_EXEC_CELL, r#"dforge studio cell "import torch; print(torch.__version__)""#),
    spec("studio.colab.disconnect", true, "studio", &["studio"], false, true, true, "Disconnect and release active Colab runtime", P_COLAB_DISCONNECT, r#"dforge --yes studio disconnect"#),
    spec("studio.notebook.export", true, "studio", &["studio"], false, true, false, "Generate Colab fine-tuning notebook (.ipynb)", P_NOTEBOOK_EXPORT, r#"dforge studio nb --model unsloth/Qwen3-0.6B"#),
    spec("studio.local.probe", true, "studio", &["studio"], false, false, false, "Probe local GPU/MPS/RAM and Python packages", P_LOCAL_PROBE, r#"dforge studio local"#),
    spec("studio.dataset.import_pairs", true, "studio", &["studio"], false, true, false, "Import SFT or contrastive pairs from JSONL file", P_IMPORT_PAIRS, r#"dforge studio pairs-import /abs/pairs.jsonl"#),
    spec("studio.pairs.list", true, "studio", &["studio"], false, false, false, "List contrastive steering pairs", P_PAIRS_LIST, r#"dforge studio pairs"#),
    spec("studio.pairs.add", true, "studio", &["studio"], false, true, false, "Add a contrastive steering pair", P_PAIRS_ADD, r#"dforge studio pairs-add --trait concise --prompt "..." --pos "..." --neg "...""#),
    spec("studio.pairs.delete", true, "studio", &["studio"], false, true, true, "Delete a contrastive steering pair", P_PAIR_ID, r#"dforge --yes studio pairs-del <pair_id>"#),
    spec("studio.pairs.from_dataset", true, "studio", &["studio"], false, true, false, "Import contrastive pairs from a verified dataset", P_PAIRS_FROM_DS, r#"dforge studio pairs-from-ds <manifest_id> --trait style"#),
    spec("studio.pairs.export_preference", true, "studio", &["studio"], false, true, false, "Export preference pairs to JSONL", P_PAIRS_EXPORT_PREFERENCE, r#"dforge rpc studio.pairs.export_preference '{}'"#),
    spec("studio.eval.diff_runs", true, "eval", &["eval"], false, false, false, "Compare Studio experiment runs", P_EVAL_DIFF_RUNS, r#"dforge rpc studio.eval.diff_runs '{"run_ids":["baseline","candidate"]}'"#),
    spec("studio.eval.run_rubric", true, "eval", &["eval"], false, true, false, "Grade samples with a rubric and save the evaluation results", P_EVAL_RUN_RUBRIC, r#"dforge rpc studio.eval.run_rubric '{"rubric":{"rubric_id":"example","name":"Example","rules":[{"rule_id":"exact","kind":"exact_match","target":"Yes"}]},"samples":[{"prompt":"Reply Yes","output":"Yes"}]}'"#),
    spec("studio.eval.results.list", true, "eval", &["eval"], false, false, false, "List rubric evaluation results", P_EVAL_RESULTS_LIST, r#"dforge rpc studio.eval.results.list '{}'"#),
    spec("studio.recipes.list", true, "studio", &["studio"], false, false, false, "List registered Studio training recipes and execution baselines", NO_PARAMS, r#"dforge rpc studio.recipes.list '{}'"#),
    spec("studio.estimate_vram", false, "studio", &[], false, false, false, "Estimate LoRA training memory without probing hardware", P_ESTIMATE_VRAM, r#"dforge rpc studio.estimate_vram '{"base_model":"Qwen/Qwen2.5-0.5B-Instruct","quantization_mode":"4bit","gradient_checkpointing":"standard"}'"#),
    spec("studio.export_training_preset", false, "studio", &[], false, false, false, "Serialize an inert Pro Training preset", P_EXPORT_TRAINING_PRESET, r#"dforge rpc studio.export_training_preset '{"name":"My preset","pro_config":{"seed":42}}'"#),
    spec("studio.import_training_preset", false, "studio", &[], false, false, false, "Validate and decode a Pro Training preset", P_IMPORT_TRAINING_PRESET, r#"dforge rpc studio.import_training_preset -"#),
    spec("studio.bundles.list", true, "studio", &["studio"], false, false, false, "List workspace multimodal bundles without loading media bytes", P_BUNDLES_LIST, r#"dforge rpc studio.bundles.list '{"modality":"vlm"}'"#),
    spec("studio.bundles.get", true, "studio", &["studio"], false, false, false, "Load multimodal bundle manifest metadata and optional SHA-256 verification", P_BUNDLES_GET, r#"dforge rpc studio.bundles.get '{"bundle_id":"bundle-1","verify":true}'"#),
    spec("studio.bundles.register_asset", true, "studio", &["studio"], false, true, false, "Register a local image or audio file into MultimodalBundleStore", P_BUNDLES_REGISTER_ASSET, r#"dforge rpc studio.bundles.register_asset '{"source_path":"/abs/img.png","media_type":"image/png"}'"#),
    spec("studio.bundles.build", true, "studio", &["studio"], false, true, false, "Build a verified sharded multimodal bundle with split-leakage checks", P_BUNDLES_BUILD, r#"dforge rpc studio.bundles.build '{"modality":"vlm","samples":[{"sample_id":"s1","split":"train","split_group":"g1","messages":[{"role":"user","content":"Describe"}]}]}'"#),
    spec("studio.vlm.finetune.launch", true, "studio", &["studio", "eval"], true, true, false, "Compile, launch, and verify a VLM SFT run against an immutable MultimodalBundle", P_VLM_FINETUNE_LAUNCH, r#"dforge rpc studio.vlm.finetune.launch '{"bundle_id":"bundle-1","base_model":"Qwen/Qwen2.5-VL-3B-Instruct","execution_mode":"notebook_fallback"}'"#),
    spec("studio.whisper.finetune.launch", true, "studio", &["studio", "eval"], true, true, false, "Launch Whisper LoRA fine-tuning against a verified audio bundle", P_WHISPER_FINETUNE_LAUNCH, r#"dforge --wait rpc studio.whisper.finetune.launch '{"bundle_id":"bundle-1","base_model":"openai/whisper-small"}'"#),
    spec("studio.finetune.launch", true, "studio", &["studio", "eval"], true, true, false, "Launch LoRA/QLoRA fine-tuning run", P_FINETUNE_LAUNCH, r#"dforge --wait studio ft --model unsloth/Qwen3-0.6B --manifest <manifest_id>"#),
    spec("studio.steering.extract", true, "studio", &["studio", "eval"], true, true, false, "Extract contrastive steering vector from model layers", P_STEER_EXTRACT, r#"dforge --wait studio extract --model unsloth/Qwen3-0.6B --trait concise"#),
    spec("studio.steering.compare", true, "eval", &["eval"], true, false, false, "Evaluate steering vector vs unsteered baseline", P_STEER_COMPARE, r#"dforge eval steer --vector <vector_id> --prompt "Explain LoRA""#),
    spec("studio.adapter.compare", true, "eval", &["eval"], true, false, false, "Evaluate fine-tuned adapter vs base model", P_ADAPTER_COMPARE, r#"dforge eval adapter --run <run_id> --prompt "Explain LoRA""#),
    spec("studio.model.export", true, "eval", &["eval"], true, true, false, "Export fine-tuned or steered model (GGUF/Safetensors)", P_MODEL_EXPORT, r#"dforge eval export --run <run_id> --format gguf_q4_k_m"#),
    spec("studio.weights.inspect", true, "eval", &["eval"], false, false, false, "Inspect tensors and shapes of a model checkpoint", P_WEIGHTS_INSPECT, r#"dforge eval weights <run_id>"#),
    spec("studio.weights.edit", true, "eval", &["eval", "studio"], true, true, false, "Scale or zero selected tensors in model weights", P_WEIGHTS_EDIT, r#"dforge studio weights-edit --run <run_id> --name scaled --scale 0.95"#),
    spec("studio.weights.stream_bake", true, "eval", &["eval", "studio"], true, true, true, "Stream-bake steering vector directly into safetensors weights", P_WEIGHTS_STREAM_BAKE, r#"dforge --yes studio bake --source /abs/model.safetensors --vector <vector_id> --mode orthogonalize"#),
    spec("studio.vector.inspect", true, "eval", &["eval"], false, false, false, "Inspect steering vector norms and layer magnitudes", P_VECTOR_ID, r#"dforge eval vector <vector_id>"#),
    spec("studio.vector.edit", true, "eval", &["eval", "studio"], false, true, false, "Scale, clamp, or prune neurons in a steering vector", P_VECTOR_EDIT, r#"dforge studio vector-edit <vector_id> --scale 1.2"#),
    spec("studio.runs.list", true, "studio", &["studio", "eval"], false, false, false, "List all Studio fine-tune and evaluation runs", NO_PARAMS, r#"dforge studio runs"#),
    spec("studio.runs.cancel", true, "studio", &["studio", "eval"], false, true, false, "Cancel a running Studio job", P_RUN_ID, r#"dforge studio cancel <run_id>"#),
    spec("studio.hf.status", true, "studio", &["studio"], false, false, false, "Get Hugging Face Hub Keychain auth status, pulled items, and push history", P_HF_STATUS, r#"dforge studio hf-status --verify"#),
    spec("studio.hf.auth", true, "studio", &["studio"], false, true, false, "Store, verify, or clear Hugging Face token in OS Keychain", P_HF_AUTH, r#"dforge studio hf-auth verify"#),
    spec("studio.hf.search", true, "studio", &["studio"], false, false, false, "Search Hugging Face Hub models or datasets with safetensors & Commit-SHA metadata", P_HF_SEARCH, r#"dforge studio hf-search Qwen2.5 --kind model --limit 10"#),
    spec("studio.hf.pull", true, "studio", &["studio"], true, true, false, "Pull a pinned 40-char Commit-SHA model or dataset safely", P_HF_PULL, r#"dforge studio hf-pull Qwen/Qwen2.5-0.5B-Instruct --revision <40-char-sha>"#),
    spec("studio.hf.push", true, "eval", &["eval", "studio"], true, true, true, "Verify artifact, generate Model Card README.md, and push to Hugging Face Hub", P_HF_PUSH, r#"dforge --yes studio hf-push user/my-model --kind lora_adapter --run <run_id>"#),
    spec("studio.ssh.configure", true, "studio", &["studio", "eval"], false, true, false, "Configure SSH remote GPU host profile without storing secrets in config JSON", P_SSH_CONFIGURE, r#"dforge studio ssh-config --hostname gpu.example.com --user root --default"#),
    spec("studio.ssh.probe", true, "studio", &["studio"], false, false, false, "Probe configured SSH remote GPU host connectivity, CUDA, VRAM, and ML packages", P_SSH_PROBE, r#"dforge studio ssh-probe"#),
    spec("secrets.status", true, "studio", &["studio"], false, false, false, "Check workspace secret presence across OS Keychain slots without reading plaintext", P_SECRETS_STATUS, r#"dforge secrets status"#),
    spec("secrets.set", true, "studio", &["studio"], false, true, false, "Store a workspace secret or SSH private key in OS Keychain without echoing value", P_SECRETS_SET, r#"dforge secrets set ssh_key:default --value-file ~/.ssh/id_ed25519"#),
    spec("secrets.delete", true, "studio", &["studio"], false, true, false, "Remove a workspace secret slot from OS Keychain", P_SECRETS_DELETE, r#"dforge secrets delete ssh_key:default"#),
];

pub fn find_method_spec(method: &str) -> Option<&'static MethodSpec> {
    RPC_METHODS.iter().find(|spec| spec.canonical == method)
}

fn extract_df_code(raw: &str) -> Option<String> {
    let trimmed = raw.trim_start();
    if !trimmed.starts_with("DF") {
        return None;
    }
    let code: String = trimmed
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if code.len() >= 3 {
        Some(code)
    } else {
        None
    }
}

pub fn classify_error(raw: &str) -> ErrorDetail {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let extracted = extract_df_code(trimmed);

    if extracted.as_deref() == Some("DF_CONFIRM_REQUIRED") || lower.contains("requires explicit confirmation") {
        return ErrorDetail {
            code: "DF_CONFIRM_REQUIRED".to_owned(),
            category: "policy".to_owned(),
            message: trimmed.to_owned(),
            hint: Some("Re-run with --yes (or confirm: true), or preview first with --dry-run.".to_owned()),
            retryable: false,
            exit_code: 10,
        };
    }

    if matches!(
        extracted.as_deref(),
        Some("DF_MISSING_PARAM" | "DF_SCHEMA_NOT_FOUND" | "DF_BATCH_REF" | "DF619")
    ) {
        let code = extracted.unwrap_or_else(|| "DF_VALIDATION".to_owned());
        let hint = match code.as_str() {
            "DF619" => Some("Run `dforge schema` to list valid RPC methods.".to_owned()),
            "DF_SCHEMA_NOT_FOUND" => Some("Run `dforge schema` to list valid routes and method names.".to_owned()),
            "DF_MISSING_PARAM" => Some("Run `dforge schema <method>` to inspect required parameters.".to_owned()),
            _ => Some("Ensure step index succeeded and referenced JSON path exists.".to_owned()),
        };
        return ErrorDetail {
            code,
            category: "validation".to_owned(),
            message: trimmed.to_owned(),
            hint,
            retryable: false,
            exit_code: 2,
        };
    }

    if lower.contains("no active workspace")
        || lower.contains("not a valid workspace")
        || lower.contains("not a workspace")
        || extracted.as_deref() == Some("DF003")
        || (extracted.as_deref() == Some("DF618") && lower.contains("workspace"))
    {
        return ErrorDetail {
            code: extracted.unwrap_or_else(|| "DF_WORKSPACE_REQUIRED".to_owned()),
            category: "workspace".to_owned(),
            message: trimmed.to_owned(),
            hint: Some("Run `dforge ws open <dir>` or pass `--ws <dir>`.".to_owned()),
            retryable: false,
            exit_code: 3,
        };
    }

    if lower.contains("unauthorized") || lower.contains("invalid live session token") {
        return ErrorDetail {
            code: extracted.unwrap_or_else(|| "DF_AUTH_INVALID".to_owned()),
            category: "auth".to_owned(),
            message: trimmed.to_owned(),
            hint: Some("Verify token matches ~/.dataforge/live.json or restart DataForge.app.".to_owned()),
            retryable: false,
            exit_code: 4,
        };
    }

    if extracted.as_deref() == Some("DF_IPC_OFFLINE")
        || matches!(extracted.as_deref(), Some("DF622" | "DF625"))
        || lower.contains("not reachable")
        || lower.contains("live.json not found")
        || lower.contains("live discovery path unavailable")
        || lower.contains("connect failed")
        || lower.contains("socket ")
        || lower.contains("not running")
        || lower.contains("closed during handshake")
        || lower.contains("closed before responding")
    {
        return ErrorDetail {
            code: extracted.unwrap_or_else(|| "DF_IPC_OFFLINE".to_owned()),
            category: "ipc".to_owned(),
            message: trimmed.to_owned(),
            hint: Some("Open DataForge.app, pass --launch, or pass --headless.".to_owned()),
            retryable: true,
            exit_code: 4,
        };
    }

    if lower.contains("timed out") || lower.contains("timeout") || lower.contains("cancelled") || lower.contains("canceled") {
        return ErrorDetail {
            code: extracted.unwrap_or_else(|| "DF_TIMEOUT".to_owned()),
            category: "timeout".to_owned(),
            message: trimmed.to_owned(),
            hint: Some("Retry or inspect status via `dforge job status` / `dforge studio runs`.".to_owned()),
            retryable: true,
            exit_code: 5,
        };
    }

    if extracted.as_deref() == Some("DF618")
        || lower.contains("unsupported method")
        || lower.contains("unsupported live op")
        || lower.contains("unsupported batch sub-op")
        || lower.contains("unsupported or missing protocol")
        || lower.starts_with("missing ")
        || lower.starts_with("usage:")
        || lower.contains("invalid ")
        || lower.contains("must be")
        || lower.starts_with("unknown ")
        || lower.contains("at most 64")
        || lower.contains("empty response")
        || lower.contains("requires payload.")
    {
        return ErrorDetail {
            code: extracted.unwrap_or_else(|| "DF_VALIDATION".to_owned()),
            category: "validation".to_owned(),
            message: trimmed.to_owned(),
            hint: None,
            retryable: false,
            exit_code: 2,
        };
    }

    ErrorDetail {
        code: extracted.unwrap_or_else(|| "DF_BACKEND_ERROR".to_owned()),
        category: "backend".to_owned(),
        message: trimmed.to_owned(),
        hint: None,
        retryable: false,
        exit_code: 1,
    }
}

pub fn validate_required_params(spec: &MethodSpec, normalized: &Value) -> Result<(), ErrorDetail> {
    let obj = normalized.as_object();
    let missing: Vec<&'static str> = spec
        .params
        .iter()
        .filter(|p| p.required)
        .filter(|p| {
            !(p.name == "manifest_artifact_id"
                && spec.canonical == "studio.finetune.launch"
                && normalized["manifest_artifact_id"].as_str() == Some("")
                && matches!(normalized["training_objective"].as_str(), Some("dpo" | "orpo"))
                && matches!(normalized["preference_source"].as_str(), None | Some("" | "pairs")))
        })
        .filter(|p| match obj.and_then(|m| m.get(p.name)) {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => s.trim().is_empty(),
            _ => false,
        })
        .map(|p| p.name)
        .collect();

    if missing.is_empty() {
        return match obj {
            Some(map) => validate_studio_phase_one(spec.canonical, map).map_err(|err| classify_error(&err)),
            None => Ok(()),
        };
    }

    Err(ErrorDetail {
        code: "DF_MISSING_PARAM".to_owned(),
        category: "validation".to_owned(),
        message: format!(
            "DF_MISSING_PARAM: {} missing required parameter(s): {}",
            spec.canonical,
            missing.join(", ")
        ),
        hint: Some(format!("Run `dforge schema {}` to see required parameters.", spec.canonical)),
        retryable: false,
        exit_code: 2,
    })
}

pub fn is_valid_route(route: &str) -> bool {
    VALID_ROUTES.contains(&route)
}

pub fn default_home_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

pub fn live_discovery_path() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("DATAFORGE_LIVE_FILE") {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }
    default_home_dir().map(|home| home.join(".dataforge").join("live.json"))
}

struct LiveInner {
    enabled: bool,
    host: String,
    port: u16,
    token: SecretString,
    discovery_path: Option<PathBuf>,
    active_route: String,
    split_route: Option<String>,
    auto_follow: bool,
    recent_events: VecDeque<AgentSyncEvent>,
    subscribers: Vec<SyncSender<Arc<str>>>,
}

impl Default for LiveInner {
    fn default() -> Self {
        Self {
            enabled: false,
            host: "127.0.0.1".to_owned(),
            port: 0,
            token: SecretString::from(String::new()),
            discovery_path: None,
            active_route: "home".to_owned(),
            split_route: None,
            auto_follow: true,
            recent_events: VecDeque::with_capacity(MAX_RECENT_EVENTS),
            subscribers: Vec::new(),
        }
    }
}

pub struct LiveState {
    inner: Mutex<LiveInner>,
    active_clients: Arc<AtomicUsize>,
    pending_clients: Arc<AtomicUsize>,
    #[cfg(test)]
    test_events: Mutex<Vec<AgentSyncEvent>>,
}

impl Default for LiveState {
    fn default() -> Self {
        Self {
            inner: Mutex::new(LiveInner::default()),
            active_clients: Arc::new(AtomicUsize::new(0)),
            pending_clients: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            test_events: Mutex::new(Vec::new()),
        }
    }
}

impl LiveState {
    pub fn status_snapshot(&self) -> LiveIpcStatus {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        LiveIpcStatus {
            active: guard.enabled && guard.port > 0,
            protocol: LIVE_PROTOCOL.to_owned(),
            host: guard.host.clone(),
            port: guard.port,
            discovery_path: guard
                .discovery_path
                .as_ref()
                .map(|p| p.display().to_string()),
            auto_follow: guard.auto_follow,
            active_route: guard.active_route.clone(),
            split_route: guard.split_route.clone(),
            recent_count: guard.recent_events.len(),
        }
    }

    pub fn update_ui_state(
        &self,
        active_route: String,
        split_route: Option<String>,
        auto_follow: Option<bool>,
    ) -> LiveIpcStatus {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if is_valid_route(&active_route) {
                guard.active_route = active_route;
            }
            guard.split_route = split_route.filter(|r| is_valid_route(r));
            if let Some(flag) = auto_follow {
                guard.auto_follow = flag;
            }
        }
        self.status_snapshot()
    }

    pub fn set_auto_follow(&self, enabled: bool) -> LiveIpcStatus {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.auto_follow = enabled;
        }
        self.status_snapshot()
    }

    fn verify_token(&self, candidate: &str) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let expected = guard.token.expose_secret();
        guard.enabled && !expected.is_empty() && constant_time_eq(expected.as_bytes(), candidate.as_bytes())
    }

    fn subscribe(&self) -> mpsc::Receiver<Arc<str>> {
        let (tx, rx) = mpsc::sync_channel(128);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.subscribers.push(tx);
        rx
    }

    fn record_and_broadcast(&self, emitter: Option<&tauri::AppHandle>, event: AgentSyncEvent) {
        let serialized: Arc<str> = serde_json::to_string(&event)
            .unwrap_or_else(|_| "{}".to_owned())
            .into();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.recent_events.len() >= MAX_RECENT_EVENTS {
                guard.recent_events.pop_front();
            }
            guard.recent_events.push_back(event.clone());
            guard.subscribers.retain(|tx| match tx.try_send(Arc::clone(&serialized)) {
                Ok(()) | Err(TrySendError::Full(_)) => true,
                Err(TrySendError::Disconnected(_)) => false,
            });
        }
        #[cfg(test)]
        if let Ok(mut recorded) = self.test_events.lock() {
            recorded.push(event.clone());
        }
        if let Some(app) = emitter {
            let _ = app.emit("dataforge:agent-sync", &event);
        }
    }
}

pub(crate) enum RpcTarget<'a> {
    App {
        app: &'a tauri::AppHandle,
        bridge: &'a Mutex<crate::Bridge>,
        preferences: &'a Mutex<crate::WorkspacePreference>,
    },
    #[cfg(test)]
    Mock {
        preferences: &'a Mutex<crate::WorkspacePreference>,
        handler: &'a dyn Fn(&str, &Value) -> Result<Value, String>,
    },
}

impl<'a> RpcTarget<'a> {
    fn app_handle(&self) -> Option<&tauri::AppHandle> {
        match self {
            RpcTarget::App { app, .. } => Some(app),
            #[cfg(test)]
            RpcTarget::Mock { .. } => None,
        }
    }

    fn preferences(&self) -> &Mutex<crate::WorkspacePreference> {
        match self {
            RpcTarget::App { preferences, .. } => preferences,
            #[cfg(test)]
            RpcTarget::Mock { preferences, .. } => preferences,
        }
    }

    fn active_workspace(&self) -> Option<PathBuf> {
        self.preferences()
            .lock()
            .ok()
            .and_then(|g| g.workspace.clone())
    }

    fn backend_status_json(&self) -> Value {
        match self {
            RpcTarget::App { bridge, .. } => match bridge.try_lock() {
                Ok(mut guard) => serde_json::to_value(guard.status()).unwrap_or(Value::Null),
                Err(_) => serde_json::json!({ "state": "connected", "busy": true }),
            },
            #[cfg(test)]
            RpcTarget::Mock { .. } => serde_json::json!({ "state": "connected", "diagnostic": null }),
        }
    }

    fn invoke_sidecar(&self, spec: &MethodSpec, payload: &Value) -> Result<Value, String> {
        match self {
            RpcTarget::App { app, bridge, .. } => {
                if matches!(
                    spec.canonical,
                    "secrets.status" | "secrets.set" | "secrets.delete"
                ) && crate::use_rust_native_keychain()
                {
                    let ws = payload
                        .get("workspace")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "DF618: workspace is required for secrets RPC".to_owned())?;
                    return crate::secrets::handle_secret_rpc(
                        Path::new(ws),
                        spec.canonical,
                        payload,
                    )
                    .map_err(|(code, msg)| format!("{code}: {msg}"));
                }
                let executable = crate::resource_sidecar_path(app)
                    .map_err(|diag| format!("{}: {}", diag.code, diag.summary))?;
                let timeout = if spec.long_timeout {
                    LONG_RPC_TIMEOUT
                } else if spec.canonical.starts_with("studio.weights.")
                    || spec.canonical.starts_with("studio.vector.")
                {
                    crate::WEIGHTS_OP_TIMEOUT
                } else if spec.canonical == "source.url.inspect"
                    || spec.canonical == "studio.local.probe"
                    || spec.canonical == "studio.ssh.probe"
                {
                    crate::URL_INSPECT_TIMEOUT
                } else {
                    crate::REQUEST_TIMEOUT
                };
                let mut guard = crate::lock_bridge(bridge)
                    .map_err(|diag| format!("{}: {}", diag.code, diag.summary))?;
                guard
                    .request_payload_with_timeout(&executable, spec.canonical, payload, true, timeout)
                    .map_err(|fault| {
                        let diag = fault.diagnostic();
                        format!("{}: {}", diag.code, diag.summary)
                    })
            }
            #[cfg(test)]
            RpcTarget::Mock { handler, .. } => handler(spec.canonical, payload),
        }
    }

    fn persist_workspace_selection(&self, workspace: PathBuf) -> Result<(), String> {
        match self {
            RpcTarget::App {
                app, preferences, ..
            } => crate::update_workspace_preference(app, preferences, |pref| {
                crate::record_recent_workspace(pref, workspace);
            })
            .map_err(|d| format!("{}: {}", d.code, d.summary)),
            #[cfg(test)]
            RpcTarget::Mock { preferences, .. } => crate::update_workspace_preference_with(
                preferences,
                |pref| {
                    crate::record_recent_workspace(pref, workspace);
                },
                |_| Ok(()),
            )
            .map_err(|d| format!("{}: {}", d.code, d.summary)),
        }
    }

}

struct ClientGuard(Arc<AtomicUsize>);

impl ClientGuard {
    fn acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let mut count = counter.load(Ordering::SeqCst);
        while count < limit {
            match counter.compare_exchange_weak(
                count,
                count + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return Some(Self(Arc::clone(counter))),
                Err(current) => count = current,
            }
        }
        None
    }
}

// Each socket read uses the remaining total deadline, so trickled bytes cannot extend it.
struct ClientReader {
    stream: TcpStream,
    auth_deadline: Option<Instant>,
}

fn remaining_auth_timeout(deadline: Instant, now: Instant) -> std::io::Result<Duration> {
    deadline
        .checked_duration_since(now)
        .filter(|remaining| !remaining.is_zero())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "authentication deadline exceeded",
            )
        })
}

impl Read for ClientReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if let Some(deadline) = self.auth_deadline {
            let remaining = remaining_auth_timeout(deadline, Instant::now())?;
            self.stream
                .set_read_timeout(Some(remaining.max(Duration::from_millis(1))))?;
        }
        self.stream.read(buf)
    }
}

impl Drop for ClientGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub fn start_live_server(app: tauri::AppHandle) {
    if std::env::var("DATAFORGE_LIVE_IPC").as_deref() == Ok("0") {
        return;
    }
    let listener = match TcpListener::bind("127.0.0.1:0") {
        Ok(l) => l,
        Err(_) => return,
    };
    let port = match listener.local_addr() {
        Ok(addr) => addr.port(),
        Err(_) => return,
    };
    let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let pid = std::process::id();
    let app_version = app.package_info().version.to_string();
    let discovery_path = live_discovery_path();

    if let Some(ref path) = discovery_path {
        let info = LiveDiscoveryFile {
            protocol: LIVE_PROTOCOL.to_owned(),
            pid,
            host: "127.0.0.1".to_owned(),
            port,
            token: token.clone(),
            app_version: app_version.clone(),
            started_at_ms: now_ms(),
        };
        if write_discovery_file(path, &info).is_err() { return; }
    }

    {
        let live_state = app.state::<Arc<LiveState>>();
        let mut guard = live_state.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.enabled = true;
        guard.host = "127.0.0.1".to_owned();
        guard.port = port;
        guard.token = SecretString::from(token);
        guard.discovery_path = discovery_path;
    }

    let _ = thread::Builder::new()
        .name("dataforge-live-ipc".to_owned())
        .spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else {
                    break;
                };
                let live_state = Arc::clone(app.state::<Arc<LiveState>>().inner());
                if !live_state.inner.lock().unwrap_or_else(|e| e.into_inner()).enabled { break; }
                let Some(pending_guard) = ClientGuard::acquire(&live_state.pending_clients, MAX_PENDING_CLIENTS) else {
                    drop(stream);
                    continue;
                };
                let auth_deadline = Instant::now() + AUTH_HANDSHAKE_TIMEOUT;
                let app_clone = app.clone();
                let _ = thread::Builder::new()
                    .name("dataforge-live-client".to_owned())
                    .spawn(move || {
                        handle_client_stream(stream, &app_clone, pending_guard, auth_deadline);
                    });
            }
        });
}

pub fn shutdown_live_server(live: &LiveState) {
    let discovery_path = {
        let mut guard = live.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.enabled = false;
        guard.subscribers.clear();
        guard.discovery_path.clone()
    };
    if let Some(path) = discovery_path {
        if let Ok(file) = crate::discovery::open_private(&path, false) {
            let mut raw = Vec::new();
            if file.take(65537).read_to_end(&mut raw).is_err() || raw.len() > 65536 { return; }
            if let Ok(parsed) = serde_json::from_slice::<LiveDiscoveryFile>(&raw) {
                if parsed.pid == std::process::id() {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
}

fn write_discovery_file(path: &Path, info: &LiveDiscoveryFile) -> std::io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid discovery path"))?;
    crate::discovery::prepare_directory(parent)?;
    match fs::symlink_metadata(path) {
        Ok(_) => crate::discovery::validate(path, false)?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {},
        Err(err) => return Err(err),
    }
    let tmp = parent.join(format!("live.{}.tmp", Uuid::new_v4()));
    let bytes = serde_json::to_vec_pretty(info)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    let mut file = crate::discovery::open_private(&tmp, true)?;
    if let Err(err) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    drop(file);
    #[cfg(target_os = "windows")]
    if let Err(err) = fs::remove_file(path) {
        if err.kind() != std::io::ErrorKind::NotFound {
            return Err(err);
        }
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

fn handle_client_stream(
    stream: TcpStream,
    app: &tauri::AppHandle,
    pending: ClientGuard,
    auth_deadline: Instant,
) {
    let live_state = app.state::<Arc<LiveState>>().inner();
    let bridge = app.state::<Arc<Mutex<crate::Bridge>>>().inner();
    let preferences = app
        .state::<Arc<Mutex<crate::WorkspacePreference>>>()
        .inner();
    let target = RpcTarget::App {
        app,
        bridge,
        preferences,
    };

    serve_client_stream(stream, live_state, &target, pending, auth_deadline);
}

fn decode_live_request(line: &str) -> Result<Value, Value> {
    parse_request_json(line).map_err(|err| {
        if err.is_data() {
            err_reply(invalid_request_id(line), DUPLICATE_JSON_KEY)
        } else {
            serde_json::json!({ "ok": false, "error": "invalid JSON request" })
        }
    })
}

fn serve_client_stream(
    mut stream: TcpStream,
    live_state: &LiveState,
    target: &RpcTarget<'_>,
    pending: ClientGuard,
    auth_deadline: Instant,
) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let mut pending = Some(pending);
    let mut authenticated = None;
    let reader_stream = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(ClientReader {
        stream: reader_stream,
        auth_deadline: Some(auth_deadline),
    });

    loop {
        if authenticated.is_none() && Instant::now() >= auth_deadline {
            break;
        }
        let line = match read_bounded_line(&mut reader, MAX_LIVE_LINE_BYTES) {
            Ok(Some(l)) => l,
            Ok(None) => break,
            Err(HttpOrSize::Http) => break,
            Err(HttpOrSize::TooLarge) => {
                let _ = write_json_line(
                    &mut stream,
                    &serde_json::json!({ "ok": false, "error": "request line exceeds 1 MiB" }),
                );
                break;
            }
            Err(HttpOrSize::Io) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let req_val = match decode_live_request(&line) {
            Ok(v) => v,
            Err(reply) => {
                let _ = write_json_line(&mut stream, &reply);
                if authenticated.is_none() {
                    break;
                }
                continue;
            }
        };
        if authenticated.is_none() {
            let token = req_val.get("token").and_then(Value::as_str).unwrap_or("");
            if Instant::now() >= auth_deadline
                || req_val.get("protocol").and_then(Value::as_str) != Some(LIVE_PROTOCOL)
                || !live_state.verify_token(token)
            {
                let _ = write_json_line(
                    &mut stream,
                    &serde_json::json!({"ok": false, "error": "unauthorized"}),
                );
                break;
            }
            authenticated = ClientGuard::acquire(&live_state.active_clients, MAX_LIVE_CLIENTS);
            if authenticated.is_none() {
                break;
            }
            pending.take();
            reader.get_mut().auth_deadline = None;
            if reader
                .get_ref()
                .stream
                .set_read_timeout(Some(Duration::from_secs(30)))
                .is_err()
            {
                break;
            }
        }
        if req_val.get("op").and_then(Value::as_str) == Some("live.subscribe") {
            let token = req_val.get("token").and_then(Value::as_str).unwrap_or("");
            if !live_state.verify_token(token) {
                let _ = write_json_line(
                    &mut stream,
                    &serde_json::json!({ "ok": false, "error": "unauthorized" }),
                );
                break;
            }
            let id = req_val.get("id").cloned().unwrap_or(Value::Null);
            let rx = live_state.subscribe();
            let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
            if write_json_line(
                &mut stream,
                &serde_json::json!({ "protocol": LIVE_PROTOCOL, "id": id, "ok": true, "type": "subscribed" }),
            )
            .is_err()
            {
                break;
            }
            forward_subscription_events(rx, &mut stream, || {
                let mut probe = [0u8; 1];
                match reader.get_ref().stream.peek(&mut probe) {
                    // Subscribers send no more requests; any data is also a protocol violation.
                    Ok(_) => true,
                    Err(err) => !matches!(
                        err.kind(),
                        std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::TimedOut
                            | std::io::ErrorKind::Interrupted
                    ),
                }
            });
            break;
        }

        let response = handle_live_request(&req_val, live_state, target);
        if write_json_line(&mut stream, &response).is_err() {
            break;
        }
    }
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn forward_subscription_events(
    rx: mpsc::Receiver<Arc<str>>,
    writer: &mut impl Write,
    mut disconnected: impl FnMut() -> bool,
) {
    loop {
        let event = match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(event) => event,
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                if disconnected() {
                    break;
                }
                continue;
            }
        };
        if writer.write_all(event.as_bytes()).is_err()
            || writer.write_all(b"\n").is_err()
            || writer.flush().is_err()
        {
            break;
        }
    }
}

enum HttpOrSize {
    Http,
    TooLarge,
    Io,
}

fn read_bounded_line<R: Read>(reader: &mut BufReader<R>, max_bytes: usize) -> Result<Option<String>, HttpOrSize> {
    let mut buf = Vec::new();
    let mut total = 0usize;
    loop {
        let available = match reader.fill_buf() {
            Ok([]) => {
                if total == 0 {
                    return Ok(None);
                }
                break;
            }
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(HttpOrSize::Io),
        };
        if total == 0 && looks_like_http_request(available) {
            return Err(HttpOrSize::Http);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if total + pos > max_bytes {
                return Err(HttpOrSize::TooLarge);
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            break;
        }
        if total + available.len() > max_bytes {
            return Err(HttpOrSize::TooLarge);
        }
        buf.extend_from_slice(available);
        total += available.len();
        let len = available.len();
        reader.consume(len);
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| HttpOrSize::Io)
}

fn looks_like_http_request(prefix: &[u8]) -> bool {
    HTTP_METHOD_PREFIXES
        .iter()
        .any(|method| prefix.starts_with(method))
}

fn write_json_line<W: Write>(writer: &mut W, value: &Value) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    writer.write_all(&bytes)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

pub fn handle_live_request(request: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    if request.get("protocol").and_then(Value::as_str) != Some(LIVE_PROTOCOL) {
        return err_reply(id, "unsupported or missing protocol; expected dataforge.live.v1");
    }
    let token = request.get("token").and_then(Value::as_str).unwrap_or("");
    if !live.verify_token(token) {
        return err_reply(id, "unauthorized: invalid live session token");
    }
    let Some(op) = request.get("op").and_then(Value::as_str) else {
        return err_reply(id, "missing op");
    };
    let empty_payload = Value::Object(Map::new());
    let payload = request.get("payload").unwrap_or(&empty_payload);

    dispatch_live_op_internal(id, op, payload, live, target)
}

/// Dispatch an already-authorized in-process live operation (used by the embedded UI terminal
/// and unit tests without looping over localhost TCP). External callers MUST still enter via
/// `handle_live_request`, which enforces protocol and session token checks.
pub(crate) fn dispatch_live_op_inprocess(
    op: &str,
    payload: &Value,
    live: &LiveState,
    target: &RpcTarget<'_>,
) -> Value {
    dispatch_live_op_internal(Value::String("inprocess".to_owned()), op, payload, live, target)
}

fn dry_run_requested(payload: &Value) -> bool {
    payload
        .get("dryRun")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || payload
            .get("dry_run")
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

fn dispatch_live_op_internal(
    id: Value,
    op: &str,
    payload: &Value,
    live: &LiveState,
    target: &RpcTarget<'_>,
) -> Value {
    if dry_run_requested(payload)
        && matches!(
            op,
            "live.ui.navigate"
                | "live.ui.gpu"
                | "live.ui.toast"
                | "live.ui.follow"
                | "live.workspace.open"
                | "live.notify"
        )
    {
        if op == "live.workspace.open"
            && payload
                .get("workspace")
                .and_then(Value::as_str)
                .is_none_or(|p| p.trim().is_empty())
        {
            return err_reply(id, "workspace path is required");
        }
        return ok_reply(
            id,
            serde_json::json!({
                "dryRun": true, "op": op, "mutates": true, "normalizedPayload": payload,
            }),
        );
    }
    match op {
        "live.ping" | "live.status" => {
            let status = live.status_snapshot();
            let ws = target.active_workspace().map(|p| p.display().to_string());
            let recent = {
                let guard = live.inner.lock().unwrap_or_else(|e| e.into_inner());
                guard.recent_events.iter().rev().take(10).cloned().collect::<Vec<_>>()
            };
            ok_reply(
                id,
                serde_json::json!({
                    "protocol": LIVE_PROTOCOL,
                    "capabilities": LIVE_CAPABILITIES,
                    "pid": std::process::id(),
                    "appVersion": target.app_handle().map(|a| a.package_info().version.to_string()).unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned()),
                    "host": status.host,
                    "port": status.port,
                    "activeWorkspace": ws,
                    "activeRoute": status.active_route,
                    "splitRoute": status.split_route,
                    "autoFollow": status.auto_follow,
                    "backend": target.backend_status_json(),
                    "recentEvents": recent,
                }),
            )
        }
        "live.ui.state" => {
            let status = live.status_snapshot();
            let ws = target.active_workspace().map(|p| p.display().to_string());
            ok_reply(
                id,
                serde_json::json!({
                    "activeRoute": status.active_route,
                    "splitRoute": status.split_route,
                    "autoFollow": status.auto_follow,
                    "activeWorkspace": ws,
                    "recentCount": status.recent_count,
                }),
            )
        }
        "live.ui.navigate" => handle_ui_navigate(id, &payload, live, target),
        "live.ui.gpu" => handle_ui_gpu(id, &payload, live, target),
        "live.ui.toast" => handle_ui_toast(id, &payload, live, target),
        "live.ui.follow" => handle_ui_follow(id, &payload, live, target),
        "live.workspace.open" => handle_workspace_open(id, &payload, live, target),
        "live.notify" => handle_live_notify(id, &payload, live, target),
        "live.rpc" => handle_live_rpc(id, &payload, live, target),
        "live.batch" => handle_live_batch(id, &payload, live, target),
        "live.schema" => {
            let filter = payload
                .get("filter")
                .or_else(|| payload.get("method"))
                .or_else(|| payload.get("namespace"))
                .and_then(Value::as_str);
            let include_params = payload
                .get("includeParams")
                .or_else(|| payload.get("include_params"))
                .or_else(|| payload.get("full"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            match schema_document_filtered(filter, include_params) {
                Ok(doc) => ok_reply(id, doc),
                Err(detail) => err_reply_detail(id, detail),
            }
        }
        _ => err_reply(id, format!("unsupported live op: {op}")),
    }
}

fn handle_ui_navigate(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let route = payload
        .get("route")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|r| !r.is_empty());
    let split = payload
        .get("split")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned());

    if let Some(r) = route {
        if !is_valid_route(r) {
            return err_reply(id, format!("unknown route: {r}"));
        }
    }
    if let Some(ref s) = split {
        if !s.is_empty() && s != "off" && !is_valid_route(s) {
            return err_reply(id, format!("unknown split route: {s}"));
        }
    }
    let normalized_split = split.map(|s| if s == "off" { String::new() } else { s });
    let query = payload
        .get("query")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_owned);
    let actor = actor_from(payload);
    let summary = payload
        .get("label")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| match (route, normalized_split.as_deref()) {
            (Some(r), Some("")) => format!("Navigate #{r} · close split"),
            (Some(r), Some(s)) => format!("Navigate #{r} · split #{s}"),
            (Some(r), None) => format!("Navigate #{r}"),
            (None, Some("")) => "Close split view".to_owned(),
            (None, Some(s)) => format!("Split view #{s}"),
            (None, None) => "UI focus".to_owned(),
        });

    {
        let mut guard = live.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = route {
            guard.active_route = r.to_owned();
        }
        if let Some(ref s) = normalized_split {
            guard.split_route = if s.is_empty() { None } else { Some(s.clone()) };
        }
    }

    let event = AgentSyncEvent {
        op_id: Uuid::new_v4().to_string(),
        phase: "ui".to_owned(),
        actor,
        method: "live.ui.navigate".to_owned(),
        summary,
        target_route: route.map(str::to_owned),
        target_query: query,
        split_route: normalized_split,
        refresh_scopes: Vec::new(),
        gpu_action: None,
        timestamp: iso_timestamp_now(),
        duration_ms: Some(0),
        error: None,
    };
    live.record_and_broadcast(target.app_handle(), event.clone());
    ok_reply(id, serde_json::json!({ "synced": true, "event": event }))
}

fn handle_ui_gpu(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let power = payload
        .get("power")
        .and_then(Value::as_str)
        .unwrap_or("toggle");
    if !matches!(power, "on" | "off" | "toggle") {
        return err_reply(id, "gpu power must be on | off | toggle");
    }
    let gpu_target = payload
        .get("target")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let follow = payload
        .get("follow")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let actor = actor_from(payload);

    let mut action_obj = Map::new();
    action_obj.insert("power".to_owned(), Value::String(power.to_owned()));
    if let Some(ref t) = gpu_target {
        action_obj.insert("target".to_owned(), Value::String(t.clone()));
    }
    let summary = match gpu_target.as_deref() {
        Some(t) => format!("GPU {power} ({t})"),
        None => format!("GPU {power}"),
    };
    let event = AgentSyncEvent {
        op_id: Uuid::new_v4().to_string(),
        phase: "ui".to_owned(),
        actor,
        method: "live.ui.gpu".to_owned(),
        summary,
        target_route: if follow { Some("studio".to_owned()) } else { None },
        target_query: None,
        split_route: None,
        refresh_scopes: vec!["studio".to_owned()],
        gpu_action: Some(Value::Object(action_obj)),
        timestamp: iso_timestamp_now(),
        duration_ms: Some(0),
        error: None,
    };
    live.record_and_broadcast(target.app_handle(), event.clone());
    ok_reply(id, serde_json::json!({ "synced": true, "event": event }))
}

fn handle_ui_toast(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let title = payload
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    if title.is_empty() {
        return err_reply(id, "toast title is required");
    }
    let kind = payload
        .get("kind")
        .and_then(Value::as_str)
        .filter(|k| matches!(*k, "info" | "success" | "warning" | "error"))
        .unwrap_or("info")
        .to_owned();
    let detail = payload
        .get("detail")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let event = AgentSyncEvent {
        op_id: Uuid::new_v4().to_string(),
        phase: "ui".to_owned(),
        actor: actor_from(payload),
        method: "live.ui.toast".to_owned(),
        summary: title,
        target_route: None,
        target_query: Some(kind),
        split_route: None,
        refresh_scopes: Vec::new(),
        gpu_action: None,
        timestamp: iso_timestamp_now(),
        duration_ms: Some(0),
        error: detail,
    };
    live.record_and_broadcast(target.app_handle(), event.clone());
    ok_reply(id, serde_json::json!({ "synced": true, "event": event }))
}

fn handle_ui_follow(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let Some(enabled) = payload.get("enabled").and_then(Value::as_bool) else {
        return err_reply(id, "enabled boolean is required");
    };
    let status = live.set_auto_follow(enabled);
    let event = AgentSyncEvent {
        op_id: Uuid::new_v4().to_string(),
        phase: "ui".to_owned(),
        actor: actor_from(payload),
        method: "live.ui.follow".to_owned(),
        summary: if enabled {
            "Auto-Follow ON".to_owned()
        } else {
            "Auto-Follow OFF".to_owned()
        },
        target_route: None,
        target_query: Some(if enabled { "on".to_owned() } else { "off".to_owned() }),
        split_route: None,
        refresh_scopes: Vec::new(),
        gpu_action: None,
        timestamp: iso_timestamp_now(),
        duration_ms: Some(0),
        error: None,
    };
    live.record_and_broadcast(target.app_handle(), event);
    ok_reply(id, serde_json::json!({ "autoFollow": status.auto_follow }))
}

fn handle_workspace_open(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let raw_ws = payload
        .get("workspace")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let Some(ws_str) = raw_ws else {
        return err_reply(id, "workspace path is required");
    };
    let path = PathBuf::from(ws_str);
    let init = payload
        .get("init")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let actor = actor_from(payload);
    let op_id = Uuid::new_v4().to_string();
    let started = Instant::now();

    if init && !path.exists() {
        if let Err(err) = fs::create_dir_all(&path) {
            return err_reply(id, format!("DF003: could not create workspace ({err})"));
        }
    }
    if let Err(diag) = crate::validate_workspace_selection(&path) {
        return err_reply(id, format!("{}: {}", diag.code, diag.summary));
    }

    let method = if init { "workspace.init" } else { "workspace.check" };
    let spec = find_method_spec(method).expect("workspace spec present");
    let display = crate::workspace_display_name(&path).unwrap_or_else(|| "workspace".to_owned());

    live.record_and_broadcast(
        target.app_handle(),
        AgentSyncEvent {
            op_id: op_id.clone(),
            phase: "started".to_owned(),
            actor: actor.clone(),
            method: "live.workspace.open".to_owned(),
            summary: format!("Opening {display}"),
            target_route: Some("home".to_owned()),
            target_query: None,
            split_route: None,
            refresh_scopes: Vec::new(),
            gpu_action: None,
            timestamp: iso_timestamp_now(),
            duration_ms: None,
            error: None,
        },
    );

    let sidecar_payload = serde_json::json!({ "workspace": path });
    match target.invoke_sidecar(spec, &sidecar_payload) {
        Ok(mut result) => {
            if let Err(err) = target.persist_workspace_selection(path.clone()) {
                return err_reply(id, err);
            }
            if let Some(obj) = result.as_object_mut() {
                obj.insert("display_name".to_owned(), Value::String(display.clone()));
            }
            live.record_and_broadcast(
                target.app_handle(),
                AgentSyncEvent {
                    op_id,
                    phase: "completed".to_owned(),
                    actor,
                    method: "live.workspace.open".to_owned(),
                    summary: format!("Workspace: {display}"),
                    target_route: Some("home".to_owned()),
                    target_query: None,
                    split_route: None,
                    refresh_scopes: vec![
                        "workspace".to_owned(),
                        "jobs".to_owned(),
                        "datasets".to_owned(),
                        "review".to_owned(),
                        "studio".to_owned(),
                        "eval".to_owned(),
                        "diagnostics".to_owned(),
                    ],
                    gpu_action: None,
                    timestamp: iso_timestamp_now(),
                    duration_ms: Some(started.elapsed().as_millis() as u64),
                    error: None,
                },
            );
            ok_reply(id, result)
        }
        Err(err) => {
            live.record_and_broadcast(
                target.app_handle(),
                AgentSyncEvent {
                    op_id,
                    phase: "failed".to_owned(),
                    actor,
                    method: "live.workspace.open".to_owned(),
                    summary: format!("Failed opening {display}"),
                    target_route: Some("home".to_owned()),
                    target_query: None,
                    split_route: None,
                    refresh_scopes: Vec::new(),
                    gpu_action: None,
                    timestamp: iso_timestamp_now(),
                    duration_ms: Some(started.elapsed().as_millis() as u64),
                    error: Some(err.clone()),
                },
            );
            err_reply(id, err)
        }
    }
}

fn handle_live_notify(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let method = payload
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("cli.notify")
        .to_owned();
    let route = payload
        .get("route")
        .and_then(Value::as_str)
        .filter(|r| is_valid_route(r))
        .map(str::to_owned);
    let query = payload
        .get("query")
        .and_then(Value::as_str)
        .filter(|q| !q.is_empty())
        .map(str::to_owned);
    let scopes = payload
        .get("scopes")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec!["workspace".to_owned()]);
    let phase = payload
        .get("phase")
        .and_then(Value::as_str)
        .filter(|p| matches!(*p, "started" | "completed" | "failed" | "ui"))
        .unwrap_or("completed")
        .to_owned();
    let summary = payload
        .get("summary")
        .and_then(Value::as_str)
        .unwrap_or(&method)
        .to_owned();
    let event = AgentSyncEvent {
        op_id: Uuid::new_v4().to_string(),
        phase,
        actor: actor_from(payload),
        method,
        summary,
        target_route: route,
        target_query: query,
        split_route: None,
        refresh_scopes: scopes,
        gpu_action: None,
        timestamp: iso_timestamp_now(),
        duration_ms: Some(0),
        error: None,
    };
    live.record_and_broadcast(target.app_handle(), event.clone());
    ok_reply(id, serde_json::json!({ "notified": true, "event": event }))
}

fn handle_live_rpc(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    handle_live_rpc_with_ws(id, payload, live, target, None)
}

fn handle_live_rpc_with_ws(
    id: Value,
    payload: &Value,
    live: &LiveState,
    target: &RpcTarget<'_>,
    workspace_override: Option<&Path>,
) -> Value {
    let Some(method) = payload.get("method").and_then(Value::as_str) else {
        return err_reply(id, "missing rpc method");
    };
    let Some(spec) = find_method_spec(method) else {
        return err_reply(id, format!("DF619: unsupported method {method}"));
    };
    let empty_params = Value::Object(Map::new());
    let raw_params = payload.get("payload").unwrap_or(&empty_params);
    let follow = payload
        .get("follow")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let dry_run = dry_run_requested(payload);
    let confirm = payload
        .get("confirm")
        .or_else(|| payload.get("yes"))
        .and_then(Value::as_bool);
    let actor = actor_from(payload);

    let top_ws = payload
        .get("workspace")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let fallback_ws = workspace_override
        .map(Path::to_path_buf)
        .or(top_ws)
        .or_else(|| target.active_workspace());
    let normalized = match normalize_rpc_payload(spec, raw_params, fallback_ws.as_deref()) {
        Ok(val) => val,
        Err(msg) => return err_reply(id, msg),
    };
    if let Err(detail) = validate_required_params(spec, &normalized) {
        return err_reply_detail(id, detail);
    }
    if dry_run {
        return ok_reply(
            id,
            serde_json::json!({
                "dryRun": true,
                "method": spec.canonical,
                "mutates": spec.mutates,
                "destructive": spec.destructive,
                "needsConfirmation": spec.destructive,
                "route": spec.route,
                "refreshScopes": spec.refresh_scopes,
                "normalizedPayload": normalize_rpc_payload(
                    spec, &redact_rpc_payload_for_preview(spec.canonical, raw_params), fallback_ws.as_deref()
                ).expect("validated payload remains valid after redaction"),
            }),
        );
    }
    if spec.destructive && confirm != Some(true) {
        return err_reply_detail(
            id,
            ErrorDetail {
                code: "DF_CONFIRM_REQUIRED".to_owned(),
                category: "policy".to_owned(),
                message: format!(
                    "DF_CONFIRM_REQUIRED: destructive method '{}' requires explicit confirmation",
                    spec.canonical
                ),
                hint: Some("Re-run with --yes (or confirm: true), or preview first with --dry-run.".to_owned()),
                retryable: false,
                exit_code: 10,
            },
        );
    }

    let op_id = Uuid::new_v4().to_string();
    let start = Instant::now();
    let pre_query = derive_target_query(spec.canonical, &normalized, None);
    let summary = summarize_rpc(spec.canonical, &normalized);

    live.record_and_broadcast(
        target.app_handle(),
        AgentSyncEvent {
            op_id: op_id.clone(),
            phase: "started".to_owned(),
            actor: actor.clone(),
            method: spec.canonical.to_owned(),
            summary: summary.clone(),
            target_route: if follow { Some(spec.route.to_owned()) } else { None },
            target_query: if follow { pre_query.clone() } else { None },
            split_route: None,
            refresh_scopes: Vec::new(),
            gpu_action: None,
            timestamp: iso_timestamp_now(),
            duration_ms: None,
            error: None,
        },
    );

    match target.invoke_sidecar(spec, &normalized) {
        Ok(result) => {
            if spec.canonical == "workspace.init" {
                if let Some(ws) = normalized.get("workspace").and_then(Value::as_str) {
                    if let Err(error) = target.persist_workspace_selection(PathBuf::from(ws)) {
                        return err_reply(id, error);
                    }
                }
            }
            let post_query = derive_target_query(spec.canonical, &normalized, Some(&result))
                .or(pre_query);
            live.record_and_broadcast(
                target.app_handle(),
                AgentSyncEvent {
                    op_id,
                    phase: "completed".to_owned(),
                    actor,
                    method: spec.canonical.to_owned(),
                    summary,
                    target_route: if follow { Some(spec.route.to_owned()) } else { None },
                    target_query: if follow { post_query } else { None },
                    split_route: None,
                    refresh_scopes: spec
                        .refresh_scopes
                        .iter()
                        .map(|s| (*s).to_owned())
                        .collect(),
                    gpu_action: None,
                    timestamp: iso_timestamp_now(),
                    duration_ms: Some(start.elapsed().as_millis() as u64),
                    error: None,
                },
            );
            ok_reply(id, result)
        }
        Err(err) => {
            live.record_and_broadcast(
                target.app_handle(),
                AgentSyncEvent {
                    op_id,
                    phase: "failed".to_owned(),
                    actor,
                    method: spec.canonical.to_owned(),
                    summary,
                    target_route: if follow { Some(spec.route.to_owned()) } else { None },
                    target_query: if follow { pre_query } else { None },
                    split_route: None,
                    refresh_scopes: Vec::new(),
                    gpu_action: None,
                    timestamp: iso_timestamp_now(),
                    duration_ms: Some(start.elapsed().as_millis() as u64),
                    error: Some(err.clone()),
                },
            );
            err_reply(id, err)
        }
    }
}

fn batch_ref_err(msg: impl Into<String>) -> ErrorDetail {
    ErrorDetail {
        code: "DF_BATCH_REF".to_owned(),
        category: "validation".to_owned(),
        message: format!("DF_BATCH_REF: {}", msg.into()),
        hint: Some("Use `$steps[<i>].result.<path>` (or `$steps[<i>].<field>`) referencing an earlier succeeded step.".to_owned()),
        retryable: false,
        exit_code: 2,
    }
}

enum RefSeg<'a> {
    Key(&'a str),
    Index(usize),
}

fn parse_step_ref_expr(expr: &str) -> Result<(usize, Vec<RefSeg<'_>>), ErrorDetail> {
    let body = expr
        .strip_prefix("${")
        .and_then(|s| s.strip_suffix('}'))
        .or_else(|| expr.strip_prefix('$'))
        .unwrap_or(expr);
    let after_steps = body
        .strip_prefix("steps[")
        .ok_or_else(|| batch_ref_err("invalid reference syntax"))?;
    let close = after_steps
        .find(']')
        .ok_or_else(|| batch_ref_err("missing closing ']' in batch reference"))?;
    let idx_str = &after_steps[..close];
    let step_idx: usize = idx_str
        .parse()
        .map_err(|_| batch_ref_err("invalid step index in batch reference"))?;
    let mut rest = &after_steps[close + 1..];
    let mut segs = Vec::new();
    while !rest.is_empty() {
        if let Some(after_dot) = rest.strip_prefix('.') {
            rest = after_dot;
            if rest.is_empty() {
                return Err(batch_ref_err("trailing '.' in batch reference"));
            }
            let end = rest.find(['.', '[']).unwrap_or(rest.len());
            let tok = &rest[..end];
            if tok.is_empty() {
                return Err(batch_ref_err("empty path segment in batch reference"));
            }
            if !rest[end..].starts_with('[') && tok.chars().all(|c| c.is_ascii_digit()) {
                let arr_idx: usize = tok
                    .parse()
                    .map_err(|_| batch_ref_err("invalid array index in batch reference"))?;
                segs.push(RefSeg::Index(arr_idx));
            } else {
                segs.push(RefSeg::Key(tok));
            }
            rest = &rest[end..];
        } else if let Some(after_br) = rest.strip_prefix('[') {
            let end = after_br
                .find(']')
                .ok_or_else(|| batch_ref_err("unclosed '[' in batch reference"))?;
            let idx_tok = &after_br[..end];
            let arr_idx: usize = idx_tok
                .parse()
                .map_err(|_| batch_ref_err("invalid array index in batch reference"))?;
            segs.push(RefSeg::Index(arr_idx));
            rest = &after_br[end + 1..];
        } else {
            return Err(batch_ref_err("unexpected token in batch reference"));
        }
    }
    Ok((step_idx, segs))
}

fn lookup_step_ref<'a>(expr: &str, prior_results: &'a [Value]) -> Result<&'a Value, ErrorDetail> {
    let (step_idx, segs) = parse_step_ref_expr(expr)?;
    let step_reply = prior_results
        .get(step_idx)
        .ok_or_else(|| batch_ref_err(format!("step index {step_idx} out of bounds (completed: {})", prior_results.len())))?;
    if step_reply.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(batch_ref_err(format!("referenced step {step_idx} did not succeed")));
    }

    let mut cur: &Value = match segs.first() {
        None => step_reply.get("result").unwrap_or(&Value::Null),
        Some(RefSeg::Key(k)) if matches!(*k, "ok" | "result" | "error" | "errorDetail" | "id" | "protocol") => step_reply,
        Some(_) => step_reply
            .get("result")
            .ok_or_else(|| batch_ref_err(format!("step {step_idx} has no result object")))?,
    };

    for seg in segs {
        cur = match seg {
            RefSeg::Key(k) => cur
                .get(k)
                .ok_or_else(|| batch_ref_err(format!("missing field in step {step_idx}")))?,
            RefSeg::Index(i) => cur
                .as_array()
                .and_then(|a| a.get(i))
                .ok_or_else(|| batch_ref_err(format!("missing array index in step {step_idx}")))?,
        };
    }
    Ok(cur)
}

fn value_to_scalar_str(val: &Value) -> Result<std::borrow::Cow<'_, str>, ErrorDetail> {
    match val {
        Value::String(s) => Ok(std::borrow::Cow::Borrowed(s)),
        Value::Number(n) => Ok(std::borrow::Cow::Owned(n.to_string())),
        Value::Bool(b) => Ok(std::borrow::Cow::Borrowed(if *b { "true" } else { "false" })),
        _ => Err(batch_ref_err("cannot interpolate non-scalar value into string template")),
    }
}

fn is_standalone_step_ref(trimmed: &str) -> bool {
    if trimmed.starts_with("$steps[") {
        return parse_step_ref_expr(trimmed).is_ok();
    }
    if trimmed.starts_with("${steps[") && trimmed.ends_with('}') {
        let close_count = trimmed.matches('}').count();
        return close_count == 1 && parse_step_ref_expr(trimmed).is_ok();
    }
    false
}

fn scan_bare_step_ref_end(s: &str, start_after_dollar: usize) -> usize {
    let bytes = s.as_bytes();
    let mut pos = start_after_dollar;
    if !s[pos..].starts_with("steps[") {
        return start_after_dollar;
    }
    pos += "steps[".len();
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] != b']' {
        return start_after_dollar;
    }
    pos += 1;
    while pos < bytes.len() {
        if bytes[pos] == b'.' {
            let next_start = pos + 1;
            let mut end = next_start;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            if end == next_start {
                break;
            }
            pos = end;
        } else if bytes[pos] == b'[' {
            let mut end = pos + 1;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end == pos + 1 || end >= bytes.len() || bytes[end] != b']' {
                break;
            }
            pos = end + 1;
        } else {
            break;
        }
    }
    pos
}

fn batch_size_error() -> ErrorDetail {
    batch_ref_err("resolved batch payload exceeds 1 MiB")
}

fn charge_batch_bytes(count: usize, remaining: &mut usize) -> Result<(), ErrorDetail> {
    *remaining = remaining.checked_sub(count).ok_or_else(batch_size_error)?;
    Ok(())
}

fn charge_batch_value(value: &Value, remaining: &mut usize) -> Result<(), ErrorDetail> {
    let mut writer = crate::bounded_json::BoundedWriter::new(std::io::sink(), *remaining);
    serde_json::to_writer(&mut writer, value).map_err(|_| batch_size_error())?;
    *remaining = writer.remaining();
    Ok(())
}

fn append_batch_text(out: &mut String, text: &str, remaining: usize) -> Result<(), ErrorDetail> {
    if out.len().saturating_add(text.len()) > remaining { return Err(batch_size_error()); }
    out.push_str(text);
    Ok(())
}

fn resolve_batch_refs_inner(
    value: &Value,
    prior_results: &[Value],
    depth: usize,
    remaining: &mut usize,
) -> Result<Value, ErrorDetail> {
    if depth > 32 {
        return Err(batch_ref_err("batch reference nesting exceeded maximum depth (32)"));
    }
    match value {
        Value::String(s) => {
            let trimmed = s.trim();
            if is_standalone_step_ref(trimmed) {
                let referenced = lookup_step_ref(trimmed, prior_results)?;
                charge_batch_value(referenced, remaining)?;
                return Ok(referenced.clone());
            }
            if !s.contains("${steps[") && !s.contains("$steps[") {
                charge_batch_value(value, remaining)?;
                return Ok(Value::String(s.clone()));
            }
            let mut out = String::with_capacity(s.len());
            let mut i = 0;
            while i < s.len() {
                let tail = &s[i..];
                if tail.starts_with("${steps[") {
                    let close = tail
                        .find('}')
                        .ok_or_else(|| batch_ref_err("unclosed '${steps[...}' template"))?;
                    let expr = &tail[..=close];
                    let resolved = lookup_step_ref(expr, prior_results)?;
                    append_batch_text(&mut out, &value_to_scalar_str(resolved)?, *remaining)?;
                    i += close + 1;
                } else if tail.starts_with("$steps[") {
                    let end = scan_bare_step_ref_end(s, i + 1);
                    if end > i + 1 {
                        let expr = &s[i..end];
                        let resolved = lookup_step_ref(expr, prior_results)?;
                        append_batch_text(&mut out, &value_to_scalar_str(resolved)?, *remaining)?;
                        i = end;
                    } else {
                        return Err(batch_ref_err("malformed batch reference"));
                    }
                } else if let Some(ch) = tail.chars().next() {
                    if out.len().saturating_add(ch.len_utf8()) > *remaining {
                        return Err(batch_size_error());
                    }
                    out.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            let result = Value::String(out);
            charge_batch_value(&result, remaining)?;
            Ok(result)
        }
        Value::Array(arr) => {
            charge_batch_bytes(arr.len().saturating_add(2), remaining)?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(resolve_batch_refs_inner(item, prior_results, depth + 1, remaining)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            charge_batch_bytes(map.len().saturating_mul(2).saturating_add(2), remaining)?;
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                charge_batch_value(&Value::String(k.clone()), remaining)?;
                out.insert(k.clone(), resolve_batch_refs_inner(v, prior_results, depth + 1, remaining)?);
            }
            Ok(Value::Object(out))
        }
        _ => {
            charge_batch_value(value, remaining)?;
            Ok(value.clone())
        }
    }
}

pub fn resolve_batch_refs(value: &Value, prior_results: &[Value]) -> Result<Value, ErrorDetail> {
    let mut remaining = MAX_LIVE_LINE_BYTES;
    resolve_batch_refs_inner(value, prior_results, 0, &mut remaining)
}

fn handle_live_batch(id: Value, payload: &Value, live: &LiveState, target: &RpcTarget<'_>) -> Value {
    let Some(ops) = payload.get("ops").and_then(Value::as_array) else {
        return err_reply(id, "live.batch requires payload.ops array");
    };
    if ops.len() > 64 {
        return err_reply(id, "live.batch supports at most 64 ops per request");
    }
    let stop_on_error = payload
        .get("stopOnError")
        .or_else(|| payload.get("stop_on_error"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let batch_dry_run = dry_run_requested(payload);
    let batch_confirm = payload
        .get("confirm")
        .or_else(|| payload.get("yes"))
        .and_then(Value::as_bool);
    let batch_workspace = payload
        .get("workspace")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let default_actor = actor_from(payload);
    let start = Instant::now();
    let mut results = Vec::with_capacity(ops.len());
    let mut all_ok = true;

    for (idx, item) in ops.iter().enumerate() {
        let sub_id = Value::Number((idx as u64).into());
        let sub_op = item
            .get("op")
            .and_then(Value::as_str)
            .unwrap_or("live.rpc");
        let sub_payload = if sub_op == "live.rpc" {
            if let Some(method_val) = item.get("method") {
                let mut rpc_wrap = Map::new();
                rpc_wrap.insert("method".to_owned(), method_val.clone());
                rpc_wrap.insert(
                    "payload".to_owned(),
                    item.get("payload")
                        .cloned()
                        .unwrap_or_else(|| Value::Object(Map::new())),
                );
                if let Some(f) = item.get("follow") {
                    rpc_wrap.insert("follow".to_owned(), f.clone());
                }
                if let Some(cf) = item.get("confirm").or_else(|| item.get("yes")).and_then(Value::as_bool).or(batch_confirm) {
                    rpc_wrap.insert("confirm".to_owned(), Value::Bool(cf));
                }
                let actor_val = item
                    .get("actor")
                    .cloned()
                    .unwrap_or_else(|| Value::String(default_actor.clone()));
                rpc_wrap.insert("actor".to_owned(), actor_val);
                Value::Object(rpc_wrap)
            } else if let Some(inner) = item.get("payload") {
                let mut merged = inner.as_object().cloned().unwrap_or_default();
                if !merged.contains_key("actor") {
                    merged.insert("actor".to_owned(), Value::String(default_actor.clone()));
                }
                if let Some(cf) = batch_confirm {
                    merged.entry("confirm").or_insert(Value::Bool(cf));
                }
                Value::Object(merged)
            } else {
                let mut cloned = item.as_object().cloned().unwrap_or_default();
                cloned.remove("op");
                if !cloned.contains_key("actor") {
                    cloned.insert("actor".to_owned(), Value::String(default_actor.clone()));
                }
                Value::Object(cloned)
            }
        } else if let Some(inner) = item.get("payload") {
            let mut merged = inner.as_object().cloned().unwrap_or_default();
            if !merged.contains_key("actor") {
                merged.insert("actor".to_owned(), Value::String(default_actor.clone()));
            }
            Value::Object(merged)
        } else {
            let mut cloned = item.as_object().cloned().unwrap_or_default();
            cloned.remove("op");
            if !cloned.contains_key("actor") {
                cloned.insert("actor".to_owned(), Value::String(default_actor.clone()));
            }
            Value::Object(cloned)
        };

        let mut resolved_payload = match resolve_batch_refs(&sub_payload, &results) {
            Ok(p) => p,
            Err(detail) => {
                let reply = err_reply_detail(sub_id, detail);
                results.push(reply);
                all_ok = false;
                if stop_on_error {
                    break;
                }
                continue;
            }
        };

        let dry_run =
            batch_dry_run || dry_run_requested(item) || dry_run_requested(&resolved_payload);
        resolved_payload["dryRun"] = Value::Bool(dry_run);
        let reply = match sub_op {
            "live.ui.navigate"
            | "live.ui.gpu"
            | "live.ui.toast"
            | "live.ui.follow"
            | "live.workspace.open"
            | "live.notify" => {
                dispatch_live_op_internal(sub_id.clone(), sub_op, &resolved_payload, live, target)
            }
            "live.rpc" => handle_live_rpc_with_ws(
                sub_id.clone(),
                &resolved_payload,
                live,
                target,
                batch_workspace.as_deref(),
            ),
            other => err_reply(sub_id, format!("unsupported batch sub-op: {other}")),
        };
        let step_ok = reply.get("ok").and_then(Value::as_bool).unwrap_or(false);
        results.push(reply);
        if !step_ok {
            all_ok = false;
            if stop_on_error {
                break;
            }
        }
    }

    ok_reply(
        id,
        serde_json::json!({
            "allOk": all_ok,
            "count": results.len(),
            "durationMs": start.elapsed().as_millis() as u64,
            "results": results,
        }),
    )
}

fn validate_studio_phase_one(method: &str, map: &Map<String, Value>) -> Result<(), String> {
    let value = |key| map.get(key).and_then(Value::as_str).unwrap_or_default();
    let invalid = |key: &str| format!("DF618: invalid {key}");
    let parse = |key| -> Result<Value, String> {
        let raw = value(key);
        let max_chars = match key {
            "samples" => 524_288,
            "rubric" | "preset_json" | "pro_config" | "hyperparameters" => 65_536,
            _ => 16_384,
        };
        if raw.chars().count() > max_chars {
            return Err(invalid(key));
        }
        crate::parse_strict_json(raw.as_bytes()).map_err(|_| invalid(key))
    };
    let positive_int = |key| {
        let text = value(key).trim();
        text.len() <= 4300 && text.bytes().all(|b| b.is_ascii_digit()) && text.bytes().any(|b| b != b'0')
    };
    let positive_number = |key| {
        value(key).trim().parse::<f64>().is_ok_and(|n| n.is_finite() && n > 0.0)
    };
    let valid_text = |item: &Value| {
        item.as_str().is_some_and(|text| {
            !text.trim().is_empty() && !text.contains('\0') && text.trim().chars().count() <= 128
        })
    };
    let has_drive_prefix = |path: &str| {
        let bytes = path.as_bytes();
        bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
    };
    let has_traversal = |path: &str| {
        let without_drive = if has_drive_prefix(path) { &path[2..] } else { path };
        without_drive.split(['/', '\\']).any(|part| part == "..")
    };
    let valid_abs_path = |path: &str| {
        let windows_absolute = (has_drive_prefix(path) && path[2..].starts_with(['/', '\\']))
            || (path.starts_with("\\\\") && path[2..].split(['/', '\\']).take(2).filter(|p| !p.is_empty()).count() == 2);
        (path.starts_with('/') || windows_absolute)
            && !path.contains('\0')
            && !has_traversal(path)
    };

    if map.contains_key("pro_config")
        && matches!(
            method,
            "studio.estimate_vram" | "studio.export_training_preset"
                | "studio.finetune.launch" | "studio.notebook.export"
                | "studio.vlm.finetune.launch" | "studio.whisper.finetune.launch"
        )
        && !parse("pro_config")?.is_object()
    {
        return Err(invalid("pro_config"));
    }

    if matches!(method, "studio.finetune.launch" | "studio.notebook.export" | "studio.colab.configure") {
        if !matches!(value("training_objective"), "" | "sft" | "dpo" | "orpo") {
            return Err(invalid("training_objective"));
        }
        if !matches!(value("preference_source"), "" | "pairs" | "dataset") {
            return Err(invalid("preference_source"));
        }
        let beta = value("beta").trim();
        if !value("beta").is_empty() && !beta.parse::<f64>().is_ok_and(|n| (0.01..=5.0).contains(&n)) {
            return Err(invalid("beta"));
        }
        let checkpoint = value("resume_from_checkpoint");
        if checkpoint.chars().count() > 1024
            || checkpoint.chars().any(|c| c < ' ')
            || has_traversal(checkpoint)
        {
            return Err(invalid("resume_from_checkpoint"));
        }
        let trait_filter = value("pair_trait_filter");
        if trait_filter.trim().chars().count() > 128 || trait_filter.contains('\0') {
            return Err(invalid("pair_trait_filter"));
        }
        if !value("colab_gpu_fallback_order").is_empty() {
            let order = parse("colab_gpu_fallback_order")?;
            let order = order.as_array().ok_or_else(|| invalid("colab_gpu_fallback_order"))?;
            let mut has_gpu = false;
            for gpu in order {
                match gpu.as_str().map(|gpu| gpu.trim().to_ascii_uppercase()).as_deref() {
                    Some("H100" | "A100" | "L4" | "G4" | "T4") => has_gpu = true,
                    Some("") => {}
                    _ => return Err(invalid("colab_gpu_fallback_order")),
                }
            }
            if !has_gpu {
                return Err(invalid("colab_gpu_fallback_order"));
            }
        }
    }

    match method {
        "studio.estimate_vram" => {
            for key in ["batch_size", "max_seq_length", "lora_r", "max_pixels"] {
                if map.contains_key(key) && !positive_int(key) {
                    return Err(invalid(key));
                }
            }
            for key in ["available_vram_gb", "known_model_params_b"] {
                if map.contains_key(key) && !positive_number(key) {
                    return Err(invalid(key));
                }
            }
        }
        "studio.export_training_preset" => {
            if map.contains_key("hyperparameters") && !parse("hyperparameters")?.is_object() {
                return Err(invalid("hyperparameters"));
            }
        }
        "studio.import_training_preset" => {
            if value("preset_json").len() > 65_536 || !parse("preset_json")?.is_object() {
                return Err(invalid("preset_json"));
            }
        }
        "studio.eval.diff_runs" => {
            if map.contains_key("run_ids")
                && !parse("run_ids")?.as_array().is_some_and(|ids| ids.len() >= 2 && ids.iter().all(valid_text))
            {
                return Err(invalid("run_ids"));
            }
            if !value("metrics").is_empty()
                && !parse("metrics")?.as_array().is_some_and(|metrics| metrics.iter().all(valid_text))
            {
                return Err(invalid("metrics"));
            }
        }
        "studio.eval.run_rubric" => {
            if map.contains_key("rubric") {
                let rubric = parse("rubric")?;
                if !rubric.is_object()
                    || !(rubric["rules"].as_array().is_some_and(|rules| !rules.is_empty())
                        || rubric["rubric_id"].as_str().is_some_and(|id| !id.trim().is_empty()))
                {
                    return Err(invalid("rubric"));
                }
            }
            let has_samples = if value("samples").is_empty() {
                false
            } else {
                let samples = parse("samples")?;
                let samples = samples.as_array().ok_or_else(|| invalid("samples"))?;
                if !samples.iter().all(Value::is_object) {
                    return Err(invalid("samples"));
                }
                !samples.is_empty()
            };
            let adapter = value("adapter_path");
            if !adapter.is_empty() && !valid_abs_path(adapter) {
                return Err(invalid("adapter_path"));
            }
            if !has_samples && adapter.is_empty() && value("run_id").trim().is_empty() {
                return Err(invalid("samples, run_id or adapter_path"));
            }
        }
        "studio.eval.results.list" | "studio.bundles.list" => {
            let limit = value("limit");
            if map.contains_key("limit")
                && (limit.len() > 3 || !limit.bytes().all(|byte| byte.is_ascii_digit())
                    || !limit.parse::<u16>().is_ok_and(|value| (1..=200).contains(&value)))
            {
                return Err(invalid("limit"));
            }
            if method == "studio.bundles.list"
                && !matches!(value("modality").trim(), "" | "text" | "vlm" | "audio_stt")
            {
                return Err(invalid("modality"));
            }
        }
        "studio.bundles.get" => {
            if !matches!(value("verify"), "" | "true" | "false") {
                return Err(invalid("verify"));
            }
        }
        "studio.bundles.register_asset" => {
            let source = value("source_path");
            if !valid_abs_path(source) {
                return Err(invalid("source_path"));
            }
            for json_key in ["metadata", "rights"] {
                if !value(json_key).trim().is_empty() && !parse(json_key)?.is_object() {
                    return Err(invalid(json_key));
                }
            }
        }
        "studio.bundles.build" => {
            if !matches!(value("modality"), "text" | "vlm" | "audio_stt") {
                return Err(invalid("modality"));
            }
            let samples = parse("samples")?;
            if !samples
                .as_array()
                .is_some_and(|arr| !arr.is_empty() && arr.iter().all(Value::is_object))
            {
                return Err(invalid("samples"));
            }
            let shard_size = value("shard_size").trim();
            if !shard_size.is_empty()
                && (!shard_size.bytes().all(|b| b.is_ascii_digit())
                    || !shard_size.parse::<u64>().is_ok_and(|n| n >= 1))
            {
                return Err(invalid("shard_size"));
            }
        }
        "studio.vlm.finetune.launch" | "studio.whisper.finetune.launch" => {
            if method == "studio.whisper.finetune.launch" {
                for key in ["epochs", "lora_r", "lora_alpha", "batch_size", "max_duration_ms"] {
                    if map.contains_key(key) && !positive_int(key) {
                        return Err(invalid(key));
                    }
                }
                for key in ["load_in_4bit", "async_mode"] {
                    if map.contains_key(key) && !matches!(value(key), "true" | "false") {
                        return Err(invalid(key));
                    }
                }
                if map.contains_key("learning_rate") && !positive_number("learning_rate") {
                    return Err(invalid("learning_rate"));
                }
                if map.contains_key("task") && !matches!(value("task").trim(), "transcribe" | "translate") {
                    return Err(invalid("task"));
                }
                let revision = value("model_revision").trim();
                if !revision.is_empty()
                    && (revision.len() != 40 || !revision.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
                {
                    return Err(invalid("model_revision"));
                }
                if !matches!(value("execution_mode"), "" | "local" | "local_mlx" | "ssh_remote" | "colab_api" | "notebook_fallback") {
                    return Err(invalid("execution_mode"));
                }
                if value("output_name").trim() == "." {
                    return Err(invalid("output_name"));
                }
            }
            for flag in ["load_in_4bit", "allow_unsloth_lgpl", "async_mode"] {
                if !matches!(value(flag), "" | "true" | "false") {
                    return Err(invalid(flag));
                }
            }
            let epochs = value("epochs").trim();
            if !epochs.is_empty()
                && (!epochs.bytes().all(|b| b.is_ascii_digit())
                    || !epochs.parse::<u16>().is_ok_and(|n| (1..=20).contains(&n)))
            {
                return Err(invalid("epochs"));
            }
            let lora_r = value("lora_r").trim();
            if !lora_r.is_empty()
                && (!lora_r.bytes().all(|b| b.is_ascii_digit())
                    || !matches!(lora_r.parse::<u16>(), Ok(4 | 8 | 16 | 32 | 64 | 128)))
            {
                return Err(invalid("lora_r"));
            }
            let out_name = value("output_name").trim();
            if out_name.chars().count() > 128
                || has_traversal(out_name)
                || out_name.contains(['/', '\\', '\0'])
            {
                return Err(invalid("output_name"));
            }
        }
        _ => {}
    }
    Ok(())
}

pub fn normalize_rpc_payload(
    spec: &MethodSpec,
    raw: &Value,
    active_workspace: Option<&Path>,
) -> Result<Value, String> {
    let mut map = match raw {
        Value::Object(m) => m.clone(),
        Value::Null => Map::new(),
        _ => return Err("DF618: rpc payload must be a JSON object".to_owned()),
    };

    if spec.params.iter().any(|param| param.name == "pro_config")
        && map.get("pro_config").is_some_and(Value::is_null)
    {
        map.remove("pro_config");
    }
    if is_pro_training_rpc(spec.canonical) {
        for (key, value) in &map {
            if key == "workspace" && spec.needs_workspace {
                continue;
            }
            let param = spec.params.iter().find(|param| param.name == key)
                .ok_or_else(|| "DF618: unsupported training operation field".to_owned())?;
            let valid = value.is_string() || match param.param_type {
                "object" => value.is_object(),
                "integer" | "number" => value.is_number(),
                "boolean" => value.is_boolean(),
                _ => false,
            };
            if !valid {
                return Err(format!("DF618: invalid {}", param.name));
            }
        }
    }

    if matches!(spec.canonical, "secrets.set" | "secrets.delete" | "secrets.status" | "studio.hf.auth")
        && map.keys().any(|key| key != "workspace" && !spec.params.iter().any(|p| p.name == key))
    {
        return Err("DF618: unsupported credential operation field".to_owned());
    }

    if spec.needs_workspace {
        let has_ws = map
            .get("workspace")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !has_ws {
            if let Some(ws) = active_workspace {
                map.insert("workspace".to_owned(), Value::String(ws.display().to_string()));
            } else if spec.canonical != "workspace.check" {
                return Err("DF618: no active workspace selected; run `dforge ws open <path>` or pass --ws".to_owned());
            } else {
                map.insert("workspace".to_owned(), Value::Null);
            }
        }
    }

    // Apply safe defaults for bounded list/page queries so agents can run short calls without boilerplate.
    match spec.canonical {
        "profile.list" => {
            map.entry("suffix").or_insert_with(|| Value::String(".txt".to_owned()));
        }
        "dataset.list" => {
            map.entry("limit").or_insert_with(|| Value::String("20".to_owned()));
            map.entry("cursor").or_insert_with(|| Value::String(String::new()));
        }
        "dataset.search_names" => {
            map.entry("limit").or_insert_with(|| Value::String("20".to_owned()));
            map.entry("cursor").or_insert_with(|| Value::String(String::new()));
        }
        "dataset.page" => {
            map.entry("split").or_insert_with(|| Value::String("train".to_owned()));
            map.entry("limit").or_insert_with(|| Value::String("20".to_owned()));
            map.entry("cursor").or_insert_with(|| Value::String(String::new()));
        }
        "review.list" => {
            map.entry("state").or_insert_with(|| Value::String("OPEN".to_owned()));
            map.entry("limit").or_insert_with(|| Value::String("20".to_owned()));
            map.entry("cursor").or_insert_with(|| Value::String(String::new()));
        }
        "review.reject" => {
            map.entry("reason_code").or_insert_with(|| Value::String("NOT_USABLE".to_owned()));
        }
        "plugin.developer_mode.set" => {
            map.entry("confirmation")
                .or_insert_with(|| Value::String("OWNER_CONFIRMED_DEVELOPER_MODE".to_owned()));
        }
        "plugin.repository.install" => {
            map.entry("confirmation")
                .or_insert_with(|| Value::String("INSTALL_PINNED_PLUGIN_REVISION".to_owned()));
        }
        "plugin.capability.install" => {
            map.entry("network_consent")
                .or_insert_with(|| Value::String("false".to_owned()));
            map.entry("confirmation")
                .or_insert_with(|| Value::String("INSTALL_FIRST_PARTY_CAPABILITY".to_owned()));
        }
        "plugin.trust_revision" => {
            map.entry("confirmation")
                .or_insert_with(|| Value::String("TRUST_EXACT_PLUGIN_REVISION".to_owned()));
        }
        "plugin.remove" => {
            map.entry("confirmation")
                .or_insert_with(|| Value::String("REMOVE_PLUGIN_RUNTIME_ONLY".to_owned()));
        }
        "plugin.invoke" => {
            map.entry("payload").or_insert_with(|| Value::Object(Map::new()));
        }
        "search.query" => {
            map.entry("limit").or_insert_with(|| Value::String("20".to_owned()));
            map.entry("cursor").or_insert_with(|| Value::String(String::new()));
        }
        "studio.colab.exec_cell" => {
            map.entry("execution_mode").or_insert_with(|| Value::String(String::new()));
            map.entry("runtime_spec").or_insert_with(|| Value::String(String::new()));
        }
        "studio.notebook.export" => {
            map.entry("manifest_artifact_id").or_insert_with(|| Value::String(String::new()));
            map.entry("epochs").or_insert_with(|| Value::String("1".to_owned()));
            map.entry("lora_r").or_insert_with(|| Value::String("16".to_owned()));
            map.entry("learning_rate").or_insert_with(|| Value::String("0.0002".to_owned()));
            map.entry("runtime_spec").or_insert_with(|| Value::String(String::new()));
            map.entry("vaccine_vector_id").or_insert_with(|| Value::String(String::new()));
            map.entry("lisa_layers").or_insert_with(|| Value::String(String::new()));
            map.entry("scratchpad_code").or_insert_with(|| Value::String(String::new()));
        }
        "studio.colab.login" => {
            map.entry("client_id").or_insert_with(|| Value::String(String::new()));
            map.entry("client_id_file").or_insert_with(|| Value::String(String::new()));
        }
        "studio.dataset.import_pairs" => {
            map.entry("display_name").or_insert_with(|| Value::String(String::new()));
        }
        "studio.pairs.list" => {
            map.entry("trait").or_insert_with(|| Value::String(String::new()));
        }
        "studio.finetune.launch" => {
            if matches!(map.get("training_objective").and_then(Value::as_str), Some("dpo" | "orpo"))
                && map.get("preference_source").is_none_or(|source| {
                    source.is_null() || matches!(source.as_str(), Some("" | "pairs"))
                })
                && map.get("manifest_artifact_id").is_none_or(Value::is_null)
            {
                map.insert("manifest_artifact_id".to_owned(), Value::String(String::new()));
            }
            map.entry("epochs").or_insert_with(|| Value::String("1".to_owned()));
            map.entry("lora_r").or_insert_with(|| Value::String("16".to_owned()));
            map.entry("learning_rate").or_insert_with(|| Value::String("0.0002".to_owned()));
            map.entry("runtime_spec").or_insert_with(|| Value::String(String::new()));
            map.entry("execution_mode").or_insert_with(|| Value::String(String::new()));
            map.entry("vaccine_vector_id").or_insert_with(|| Value::String(String::new()));
        }
        "studio.steering.extract" => {
            map.entry("layer_fraction").or_insert_with(|| Value::String("0.6".to_owned()));
            map.entry("runtime_spec").or_insert_with(|| Value::String(String::new()));
            map.entry("execution_mode").or_insert_with(|| Value::String(String::new()));
        }
        "studio.steering.compare" => {
            if map.contains_key("prompts") {
                map.entry("prompt").or_insert_with(|| Value::String(String::new()));
            }
            map.entry("alpha").or_insert_with(|| Value::String("1.0".to_owned()));
            map.entry("bake_mode").or_insert_with(|| Value::String("none".to_owned()));
            map.entry("execution_mode").or_insert_with(|| Value::String(String::new()));
        }
        "studio.adapter.compare" => {
            if map.contains_key("prompts") {
                map.entry("prompt").or_insert_with(|| Value::String(String::new()));
            }
            map.entry("runtime_spec").or_insert_with(|| Value::String(String::new()));
            map.entry("execution_mode").or_insert_with(|| Value::String(String::new()));
        }
        "studio.model.export" => {
            map.entry("export_format").or_insert_with(|| Value::String("gguf_q4_k_m".to_owned()));
            map.entry("bake_mode").or_insert_with(|| Value::String("none".to_owned()));
            map.entry("alpha").or_insert_with(|| Value::String("1.0".to_owned()));
            map.entry("runtime_spec").or_insert_with(|| Value::String(String::new()));
            map.entry("execution_mode").or_insert_with(|| Value::String(String::new()));
        }
        "studio.weights.edit" => {
            map.entry("global_scale").or_insert_with(|| Value::String("1.0".to_owned()));
        }
        "studio.weights.stream_bake" => {
            map.entry("mode").or_insert_with(|| Value::String("orthogonalize".to_owned()));
        }
        "studio.vector.edit" => {
            map.entry("scale").or_insert_with(|| Value::String("1.0".to_owned()));
            map.entry("normalize").or_insert_with(|| Value::String("false".to_owned()));
        }
        "studio.hf.status" => {
            map.entry("verify").or_insert_with(|| Value::String("false".to_owned()));
        }
        "studio.hf.auth" => {}
        "studio.hf.search" => {
            map.entry("kind").or_insert_with(|| Value::String("model".to_owned()));
            map.entry("limit").or_insert_with(|| Value::String("10".to_owned()));
            map.entry("safetensors_only").or_insert_with(|| Value::String("true".to_owned()));
        }
        "studio.hf.pull" => {
            map.entry("kind").or_insert_with(|| Value::String("model".to_owned()));
        }
        "studio.hf.push" => {
            map.entry("confirmation").or_insert_with(|| Value::String("PUSH_HUGGINGFACE_HUB".to_owned()));
            map.entry("private").or_insert_with(|| Value::String("true".to_owned()));
            map.entry("license").or_insert_with(|| Value::String("apache-2.0".to_owned()));
            map.entry("branch").or_insert_with(|| Value::String("main".to_owned()));
        }
        "studio.bundles.list" => {
            map.entry("limit").or_insert_with(|| Value::String("50".to_owned()));
        }
        "studio.bundles.get" => {
            map.entry("verify").or_insert_with(|| Value::String("false".to_owned()));
        }
        "studio.ssh.configure" | "studio.ssh.probe" | "studio.recipes.list" | "studio.bundles.register_asset" | "studio.bundles.build" | "studio.vlm.finetune.launch" | "secrets.status" | "secrets.set" | "secrets.delete" => {}
        _ => {}
    }

    // Coerce scalar JSON numbers/booleans (or arrays for structured sidecar fields) into strings
    // expected by `dataforge.desktop.v1`, keeping `plugin.invoke.payload` as a JSON object and
    // `workspace.check.workspace == null` as null.
    for (key, val) in &mut map {
        if spec.canonical == "plugin.invoke" && key == "payload" {
            continue;
        }
        if spec.canonical == "workspace.check" && key == "workspace" && val.is_null() {
            continue;
        }
        let text = match val {
            Value::String(_) => continue,
            Value::Bool(b) => if *b { "true".to_owned() } else { "false".to_owned() },
            Value::Number(n) => n.to_string(),
            Value::Null => String::new(),
            Value::Array(_) | Value::Object(_) => val.to_string(),
        };
        *val = Value::String(text);
    }

    Ok(Value::Object(map))
}

fn derive_target_query(method: &str, payload: &Value, result: Option<&Value>) -> Option<String> {
    if method.starts_with("review.") {
        if let Some(id) = payload.get("review_id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            return Some(format!("item={}", pct_encode(id)));
        }
        if let Some(first) = result
            .and_then(|r| r.get("items"))
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|item| item.get("review_id").or_else(|| item.get("reviewId")))
            .and_then(Value::as_str)
        {
            return Some(format!("item={}", pct_encode(first)));
        }
    } else if method.starts_with("dataset.") {
        if let Some(id) = payload
            .get("manifest_artifact_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(format!("dataset={}", pct_encode(id)));
        }
    } else if method.starts_with("job.") {
        if let Some(id) = payload.get("job_id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            return Some(format!("job={}", pct_encode(id)));
        }
    } else if method == "search.query" {
        if let Some(q) = payload.get("query").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            return Some(format!("q={}", pct_encode(q)));
        }
    } else if method.starts_with("studio.") {
        if let Some(vec_id) = payload
            .get("vector_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                result
                    .and_then(|r| r.get("vector"))
                    .and_then(|v| v.get("vector_id"))
                    .and_then(Value::as_str)
            })
        {
            return Some(format!("vector={}", pct_encode(vec_id)));
        }
        if let Some(run_id) = payload
            .get("run_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                result
                    .and_then(|r| r.get("run"))
                    .and_then(|v| v.get("run_id"))
                    .and_then(Value::as_str)
            })
        {
            return Some(format!("run={}", pct_encode(run_id)));
        }
    }
    None
}

pub(crate) fn redact_rpc_payload_for_preview(method: &str, payload: &Value) -> Value {
    let mut cloned = payload.clone();
    fn redact(value: &mut Value) {
        match value {
            Value::Object(obj) => {
                for (key, value) in obj {
                    let lower = key.to_ascii_lowercase();
                    let credential_field = [
                        "token", "secret", "password", "passphrase", "credential", "private_key",
                        "api_key", "api-key", "authorization",
                    ].iter().any(|word| lower.contains(word));
                    // Free-text and plugin inputs can carry credentials under any name.
                    let free_text = matches!(
                        lower.as_str(),
                        "code" | "scratchpad_code" | "prompt" | "prompts" | "positive_response"
                            | "negative_response" | "rubric" | "samples" | "input" | "query"
                            | "commit_message" | "url" | "repository_url" | "payload"
                    ) && !value.is_null() && value.as_str() != Some("");
                    if credential_field || free_text {
                        *value = Value::String("[REDACTED]".to_owned());
                    } else {
                        redact(value);
                    }
                }
            }
            Value::Array(values) => values.iter_mut().for_each(redact),
            Value::String(text) => {
                if let Ok(mut nested @ (Value::Object(_) | Value::Array(_))) = serde_json::from_str(text) {
                    redact(&mut nested);
                    *text = nested.to_string();
                }
            }
            _ => {}
        }
    }
    redact(&mut cloned);
    if let Some(obj) = cloned.as_object_mut() {
        if method == "secrets.set" && obj.contains_key("value") {
            obj.insert("value".to_owned(), Value::String("[REDACTED]".to_owned()));
        } else if method == "studio.hf.auth" && obj.contains_key("token") {
            obj.insert("token".to_owned(), Value::String("[REDACTED]".to_owned()));
        }
    }
    cloned
}

fn summarize_rpc(method: &str, payload: &Value) -> String {
    for key in [
        "review_id",
        "manifest_artifact_id",
        "run_id",
        "vector_id",
        "job_id",
        "trait",
        "base_model",
        "query",
        "plugin_id",
        "slot",
        "hostname",
        "host_id",
    ] {
        if let Some(val) = payload.get(key).and_then(Value::as_str) {
            if !val.is_empty() {
                let short: String = val.chars().take(48).collect();
                return format!("{method} · {short}");
            }
        }
    }
    method.to_owned()
}

fn catalog_entry(m: &MethodSpec, include_params: bool) -> MethodCatalogEntry {
    MethodCatalogEntry {
        method: m.canonical,
        needs_workspace: m.needs_workspace,
        route: m.route,
        refresh_scopes: m.refresh_scopes,
        long_timeout: m.long_timeout,
        mutates: m.mutates,
        read_only: is_pro_training_rpc(m.canonical).then(|| m.read_only()),
        destructive: m.destructive,
        summary: m.summary,
        params: if include_params { Some(m.params) } else { None },
        example: if include_params { Some(m.example) } else { None },
    }
}

pub fn schema_document_filtered(
    filter: Option<&str>,
    include_params: bool,
) -> Result<Value, ErrorDetail> {
    let trimmed = filter.map(str::trim).filter(|s| !s.is_empty());
    if let Some(target) = trimmed {
        if let Some(spec) = find_method_spec(target) {
            let mut entry = serde_json::json!(catalog_entry(spec, true));
            entry["protocol"] = serde_json::json!(LIVE_PROTOCOL);
            entry["capabilities"] = serde_json::json!(LIVE_CAPABILITIES);
            return Ok(entry);
        }
        let prefix = format!("{target}.");
        let matched: Vec<MethodCatalogEntry> = RPC_METHODS
            .iter()
            .filter(|m| m.canonical == target || m.canonical.starts_with(&prefix))
            .map(|m| catalog_entry(m, true))
            .collect();
        if !matched.is_empty() {
            return Ok(serde_json::json!({
                "protocol": LIVE_PROTOCOL,
                "capabilities": LIVE_CAPABILITIES,
                "filter": target,
                "count": matched.len(),
                "methods": matched,
            }));
        }
        return Err(ErrorDetail {
            code: "DF_SCHEMA_NOT_FOUND".to_owned(),
            category: "validation".to_owned(),
            message: format!("DF_SCHEMA_NOT_FOUND: unknown schema target '{target}'"),
            hint: Some("Run `dforge schema` to list all routes and RPC method names.".to_owned()),
            retryable: false,
            exit_code: 2,
        });
    }

    let methods: Vec<MethodCatalogEntry> = RPC_METHODS
        .iter()
        .map(|m| catalog_entry(m, include_params))
        .collect();
    Ok(serde_json::json!({
        "protocol": LIVE_PROTOCOL,
        "capabilities": LIVE_CAPABILITIES,
        "routes": VALID_ROUTES,
        "liveOps": [
            "live.ping",
            "live.status",
            "live.ui.state",
            "live.ui.navigate",
            "live.ui.gpu",
            "live.ui.toast",
            "live.ui.follow",
            "live.workspace.open",
            "live.notify",
            "live.rpc",
            "live.batch",
            "live.schema",
            "live.subscribe",
        ],
        "cliAliases": {
            "st": "status",
            "ws": "workspace",
            "go": "ui.navigate",
            "gpu": "ui.gpu",
            "src": "source",
            "rev": "review",
            "ds": "dataset",
            "find": "search",
            "exp": "export",
            "s": "studio",
            "diag": "diagnostics",
            "b": "batch",
            "w": "watch",
        },
        "exitCodes": {
            "0": "ok",
            "1": "backend_error",
            "2": "validation_or_usage",
            "3": "workspace_or_state",
            "4": "auth_or_ipc_offline",
            "5": "timeout_or_cancelled",
            "10": "confirmation_required",
        },
        "methods": methods,
    }))
}

#[allow(dead_code)]
pub fn schema_document() -> Value {
    schema_document_filtered(None, false).unwrap_or(Value::Null)
}

fn actor_from(payload: &Value) -> String {
    payload
        .get("actor")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(64).collect())
        .unwrap_or_else(|| "agent".to_owned())
}

fn ok_reply(id: Value, result: Value) -> Value {
    serde_json::json!({
        "protocol": LIVE_PROTOCOL,
        "id": id,
        "ok": true,
        "result": result,
    })
}

pub fn err_reply_detail(id: Value, detail: ErrorDetail) -> Value {
    serde_json::json!({
        "protocol": LIVE_PROTOCOL,
        "id": id,
        "ok": false,
        "error": detail.message,
        "errorDetail": detail,
    })
}

fn err_reply(id: Value, error: impl Into<String>) -> Value {
    let msg = error.into();
    let detail = classify_error(&msg);
    serde_json::json!({
        "protocol": LIVE_PROTOCOL,
        "id": id,
        "ok": false,
        "error": msg,
        "errorDetail": detail,
    })
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn iso_timestamp_now() -> String {
    // Emit compact epoch-seconds-based HH:MM:SSZ or unix-ms string without pulling chrono into deps.
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let s = secs % 60;
    let m = (secs / 60) % 60;
    let h = (secs / 3600) % 24;
    format!("{h:02}:{m:02}:{s:02}Z")
}

fn pct_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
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
        assert_eq!(methods.len(), 91);
        let added = [
            "studio.estimate_vram",
            "studio.export_training_preset",
            "studio.import_training_preset",
            "studio.whisper.finetune.launch",
        ];
        for method in added {
            let whisper = method == "studio.whisper.finetune.launch";
            let spec = find_method_spec(method).unwrap();
            let schema = schema_document_filtered(Some(method), true).unwrap();
            assert_eq!(spec.route, "studio");
            assert_eq!(spec.needs_workspace, whisper);
            assert_eq!(schema["mutates"], whisper);
            assert_eq!(schema["readOnly"], !whisper);
        }

        let full = schema_document_filtered(None, true).unwrap();
        let mut legacy = Vec::new();
        for method in full["methods"].as_array().unwrap() {
            let name = method["method"].as_str().unwrap();
            if added.contains(&name) {
                continue;
            }
            assert!(method.get("readOnly").is_none());
            assert!(find_method_spec(name).is_some());
            let params: Vec<Value> = method["params"].as_array().unwrap().iter()
                .filter(|p| !(
                    p["name"] == "pro_config" && matches!(
                        name, "studio.finetune.launch" | "studio.notebook.export" | "studio.vlm.finetune.launch",
                    )
                ))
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
}
