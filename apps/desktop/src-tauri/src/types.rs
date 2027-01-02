use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DesktopDiagnostic {
    pub code: String,
    pub severity: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plugin_invocation: Option<PluginInvocationDiagnostic>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PluginInvocationDiagnostic {
    #[serde(alias = "response_received")]
    pub response_received: bool,
    #[serde(alias = "response_valid")]
    pub response_valid: bool,
    #[serde(alias = "operation_completed")]
    pub operation_completed: bool,
    #[serde(alias = "operation_phase")]
    pub operation_phase: Option<String>,
    #[serde(alias = "protocol_stage")]
    pub protocol_stage: Option<String>,
    #[serde(alias = "child_spawn_attempted")]
    pub child_spawn_attempted: bool,
    #[serde(alias = "child_exit_code")]
    pub child_exit_code: Option<i32>,
    #[serde(alias = "teardown_class")]
    pub teardown_class: Option<String>,
    #[serde(
        default,
        alias = "failure_class",
        skip_serializing_if = "Option::is_none"
    )]
    pub failure_class: Option<String>,
    #[serde(
        default,
        alias = "timeout_stage",
        skip_serializing_if = "Option::is_none"
    )]
    pub timeout_stage: Option<String>,
}

impl DesktopDiagnostic {
    pub(super) fn new(code: &'static str) -> Self {
        Self {
            code: code.to_owned(),
            severity: diagnostic_severity(code).to_owned(),
            summary: diagnostic_summary(code).to_owned(),
            plugin_invocation: None,
        }
    }

    pub(super) fn with_summary(code: &'static str, summary: impl Into<String>) -> Self {
        Self {
            code: code.to_owned(),
            severity: diagnostic_severity(code).to_owned(),
            summary: summary.into(),
            plugin_invocation: None,
        }
    }
}

pub(super) fn diagnostic_summary(code: &str) -> &'static str {
    match code {
        "DF002" => "STATE_DB_OPEN_FAILED",
        "DF003" => "STATE_SCHEMA_UNSUPPORTED",
        "DF021" => "SCHEDULER_CLAIM_CONFLICT",
        "DF026" => "SCHEDULER_ACCOUNTING_INCONSISTENCY",
        "DF027" => "SCHEDULER_COORDINATOR_RECOVERY_FAILED",
        "DF099" => "DIAGNOSTIC_INTERNAL_ERROR",
        "DF102" => "LOCAL_SOURCE_NOT_FOUND",
        "DF103" => "LOCAL_SOURCE_UNSUPPORTED",
        "DF105" => "SOURCE_CHANGED_DURING_INGESTION",
        "DF106" => "SOURCE_ARTIFACT_INVALID",
        "DF107" => "SOURCE_HISTORY_CONFLICT",
        "DF108" => "SOURCE_LOCK_BUSY",
        "DF109" => "SOURCE_STATE_INVALID",
        "DF110" => "SOURCE_IDENTITY_COLLISION",
        "DF111" => "SOURCE_MATERIALIZATION_FAILED",
        "DF199" => "CONNECTOR_INTERNAL_ERROR",
        "DF431" => "REVIEW_SELECTION_IDENTITY_INVALID",
        "DF433" => "REVIEW_REGISTRATION_CONFLICT",
        "DF434" => "REVIEW_ITEM_NOT_FOUND",
        "DF435" => "REVIEW_STATE_TRANSITION_INVALID",
        "DF436" => "REVIEW_VERSION_CONFLICT",
        "DF438" => "REVIEW_DECISION_INVALID",
        "DF441" => "REVIEW_PACKAGE_INVALID",
        "DF444" => "REVIEW_IMPORT_STALE_ITEM",
        "DF445" => "REVIEW_REPLACEMENT_INVALID",
        "DF446" => "REVIEW_REPLACEMENT_LINEAGE_INVALID",
        "DF448" => "REVIEW_REQA_LINK_INVALID",
        "DF449" => "REVIEW_INTERNAL_ERROR",
        "DF475" => "DATASET_MANIFEST_INVALID",
        "DF476" => "DATASET_MANIFEST_ARTIFACT_MISSING",
        "DF477" => "DATASET_MANIFEST_HASH_MISMATCH",
        "DF478" => "DATASET_MANIFEST_COUNT_MISMATCH",
        "DF479" => "DATASET_IDENTITY_MISMATCH",
        "DF480" => "DATASET_EXPORT_POLICY_INVALID",
        "DF481" => "DATASET_MANIFEST_GROUP_LEAKAGE",
        "DF499" => "DATASET_INTERNAL_ERROR",
        "DF600" => "TOOL_REQUEST_INVALID",
        "DF601" => "TOOL_PERMISSION_DENIED",
        "DF602" => "TOOL_LIMIT_INVALID",
        "DF603" => "TOOL_CURSOR_INVALID",
        "DF604" => "SEARCH_INDEX_UNAVAILABLE",
        "DF605" => "SEARCH_INDEX_CORRUPT",
        "DF606" => "SEARCH_INDEX_CORPUS_MISMATCH",
        "DF607" => "SEARCH_EXECUTION_FAILED",
        "DF608" => "SEARCH_MODE_UNSUPPORTED",
        "DF609" => "JOB_REQUEST_UNSUPPORTED",
        "DF610" => "REVIEW_QUERY_INVALID",
        "DF611" => "TOOL_TRANSPORT_UNAVAILABLE",
        "DF612" => "EXPORT_DESTINATION_CONFLICT",
        "DF613" => "TOOL_TARGET_NOT_FOUND",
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
        "DF614" => "DESKTOP_PROTOCOL_VERSION_UNSUPPORTED",
        "DF615" => "DESKTOP_FRAME_INVALID",
        "DF616" => "DESKTOP_FRAME_TOO_LARGE",
        "DF617" => "DESKTOP_JSON_INVALID",
        "DF618" => "DESKTOP_REQUEST_INVALID",
        "DF619" => "DESKTOP_METHOD_UNSUPPORTED",
        "DF620" => "DESKTOP_SIDECAR_UNAVAILABLE",
        "DF621" => "DESKTOP_SIDECAR_START_FAILED",
        "DF622" => "DESKTOP_HANDSHAKE_FAILED",
        "DF623" => "DESKTOP_HANDSHAKE_TIMEOUT",
        "DF624" => "DESKTOP_SIDECAR_CRASHED",
        "DF625" => "DESKTOP_CHANNEL_CLOSED",
        "DF626" => "DESKTOP_REQUEST_TIMEOUT",
        "DF627" => "DESKTOP_RESPONSE_INVALID",
        "DF628" => "DESKTOP_SHUTDOWN_FAILED",
        "DF630" => "DESKTOP_UPDATE_CHECK_FAILED",
        "DF631" => "DESKTOP_UPDATE_INSTALL_FAILED",
        "DF632" => "DESKTOP_UPDATE_CHECKSUM_MISMATCH",
        _ => "DESKTOP_INTERNAL_ERROR",
    }
}

pub(super) fn diagnostic_severity(code: &str) -> &'static str {
    match code {
        "DF021" => "INFO",
        "DF108" => "WARNING",
        "DF002" | "DF003" | "DF026" | "DF027" => "CRITICAL",
        _ => "ERROR",
    }
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BackendStatus {
    pub state: String,
    pub diagnostic: Option<DesktopDiagnostic>,
}

impl Default for BackendStatus {
    fn default() -> Self {
        Self {
            state: "starting".to_owned(),
            diagnostic: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct HealthResult {
    #[serde(default)]
    pub vram_session: String,
    #[serde(default)]
    pub vram_objective: bool,
    pub state: String,
    pub dataforge_version: String,
}

#[derive(Deserialize)]
pub(super) struct SidecarHealthResult {
    pub(super) state: String,
    pub(super) dataforge_version: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct WorkspaceResult {
    pub state: String,
    #[serde(default)]
    pub created: Option<bool>,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RecentWorkspaceItem {
    pub id: String,
    pub display_name: String,
    pub active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_opened_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disambiguator: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RecentWorkspacesResult {
    pub workspaces: Vec<RecentWorkspaceItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ProjectLibraryItem {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    pub display_name: String,
    pub active: bool,
    pub last_opened_at: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disambiguator: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ProjectLibraryResult {
    pub projects: Vec<ProjectLibraryItem>,
    #[serde(default)]
    pub index_degraded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_location_label: Option<String>,
}

fn is_zero_usize(value: &usize) -> bool {
    *value == 0
}

#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(super) struct DroppedFilePayload {
    pub(super) display_name: String,
    pub(super) suffix: String,
    pub(super) size_bytes: u64,
    pub(super) kind: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) skipped_files: Vec<String>,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub(super) skipped_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SelectedFileResult {
    pub display_name: String,
    pub suffix: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SourceIngestResult {
    pub source_asset_id: String,
    pub materialization_id: String,
    pub artifact_id: String,
    pub content_hash: String,
    pub logical_suffix: String,
    pub reused: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct UrlInspectionResult {
    pub canonical_url: String,
    pub final_url: String,
    pub url_class: String,
    pub plugin_id: String,
    pub plugin_version: String,
    pub permissions: Vec<String>,
    pub logical_suffix: String,
    pub content_type: String,
    pub content_length: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ProfileCapability {
    pub id: String,
    pub available: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ProfileListResult {
    pub profiles: Vec<ProfileCapability>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct CapabilityStatus {
    pub id: String,
    pub state: String,
    pub formats: Vec<String>,
    pub ocr_enabled: bool,
    pub reason: Option<String>,
    pub fingerprint: Option<String>,
    pub diagnostic_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobSubmissionResult {
    pub job_id: String,
    pub reused: bool,
    pub state: String,
    pub expected_task_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobTask {
    pub task_id: String,
    pub task_kind: String,
    pub state: String,
    pub state_version: u64,
    pub attempt_count: u64,
    pub attempt_outcomes: BTreeMap<String, u64>,
    pub run_id: Option<String>,
    pub diagnostic_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobDetail {
    pub job_id: String,
    pub state: String,
    pub state_version: u64,
    pub expected_task_count: u64,
    pub expected_task_set_hash: String,
    pub retry_policy_id: String,
    pub counts: BTreeMap<String, u64>,
    pub metrics: BTreeMap<String, u64>,
    pub tasks_truncated: bool,
    pub tasks: Vec<JobTask>,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
    pub can_cancel: bool,
    pub can_resume: bool,
    pub can_retry: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct JobListResult {
    pub jobs: Vec<JobDetail>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetSummary {
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub dataset_id: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
    pub manifest_schema: String,
    pub published_at: String,
    pub verification_state: String,
    pub diagnostic_code: Option<String>,
    pub counts: Option<BTreeMap<String, u64>>,
    pub split_counts: Option<BTreeMap<String, Option<u64>>>,
    pub profile_id: Option<String>,
    pub quality_ceiling: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetListResult {
    pub datasets: Vec<DatasetSummary>,
    pub next_cursor: String,
    pub end: bool,
    pub limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetProvenanceRef {
    pub role: String,
    pub artifact_id: String,
    pub content_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetExportRef {
    pub artifact_id: String,
    pub content_hash: String,
    pub record_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetDetail {
    #[serde(flatten)]
    pub summary: DatasetSummary,
    pub policies: BTreeMap<String, Value>,
    pub split: BTreeMap<String, Value>,
    pub provenance: Vec<DatasetProvenanceRef>,
    pub exports: BTreeMap<String, DatasetExportRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetRecordPreview {
    pub record_id: String,
    pub input_preview: Option<String>,
    pub output_preview: Option<String>,
    pub source_record_id: Option<String>,
    pub source_group_id: Option<String>,
    pub source_pair_evidence_id: Option<String>,
    pub qa_status: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DatasetPageResult {
    pub dataset_id: String,
    pub split: String,
    pub total_count: u64,
    pub start_ordinal: u64,
    pub rows: Vec<DatasetRecordPreview>,
    pub previous_cursor: String,
    pub next_cursor: String,
    pub end: bool,
    pub limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SearchResultRow {
    pub record_id: String,
    pub source_asset_id: String,
    pub record_content_sha256: String,
    pub record_artifact_id: String,
    pub record_artifact_hash: String,
    pub snippet: String,
    pub matched_terms: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SearchPageResult {
    pub limit: u64,
    pub next_cursor: String,
    pub end: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct SearchResponse {
    pub dataset_id: String,
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub results: Vec<SearchResultRow>,
    pub page: SearchPageResult,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ExportPreparation {
    pub verification_state: String,
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub dataset_id: Option<String>,
    pub manifest_schema: String,
    pub quality_ceiling: String,
    pub counts: Option<BTreeMap<String, u64>>,
    pub split_counts: Option<BTreeMap<String, Option<u64>>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ExportResult {
    pub dataset_id: String,
    pub manifest_artifact_id: String,
    pub manifest_content_hash: String,
    pub output_name: String,
    pub files: Vec<String>,
    pub result: String,
    pub quality_ceiling: String,
    pub overwrite: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ExportDestinationResult {
    pub selected: bool,
    pub display_name: Option<String>,
    pub display_path: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticFindingView {
    pub code: String,
    pub severity: u64,
    pub stage: Option<String>,
    pub artifact: Option<String>,
    pub safe_summary: String,
    pub suggested_action: Option<String>,
    pub auto_fixable: bool,
    pub evidence: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticReportResult {
    pub schema_version: String,
    pub command: String,
    pub ok: bool,
    pub summary: BTreeMap<String, u64>,
    pub data: BTreeMap<String, Value>,
    pub findings: Vec<DiagnosticFindingView>,
    pub findings_truncated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticDoctorResult {
    pub reports: Vec<DiagnosticReportResult>,
    pub capabilities: Vec<CapabilityStatus>,
    pub safe_fix_candidate_count: u64,
    pub safe_fix_available: bool,
    pub safe_fix_limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct DiagnosticFixResult {
    pub reports: Vec<DiagnosticReportResult>,
    pub fix_results: Vec<DiagnosticFindingView>,
    pub applied_count: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewFinding {
    #[serde(default)]
    pub validator_id: Option<String>,
    pub severity: String,
    #[serde(default)]
    pub detail_code: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewSummary {
    pub review_id: String,
    pub candidate_id: String,
    pub qa_result_id: String,
    pub qa_status: String,
    pub state: String,
    pub version: u64,
    pub updated_at: String,
    pub mode: String,
    pub source_preview: Option<String>,
    pub output_preview: Option<String>,
    pub source_record_id: Option<String>,
    pub source_group_id: Option<String>,
    pub findings: Vec<ReviewFinding>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewListResult {
    pub items: Vec<ReviewSummary>,
    pub next_cursor: String,
    pub end: bool,
    pub limit: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewCandidateDetail {
    pub mode: String,
    pub input_preview: Option<String>,
    pub editable_input: Option<String>,
    pub edit_available: bool,
    pub target_preview: Option<String>,
    pub target_is_null: bool,
    pub lineage: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewQaDetail {
    pub status: String,
    pub qa_result_id: String,
    pub policy_id: String,
    pub findings: Vec<ReviewFinding>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewDecisionDetail {
    pub action: String,
    pub decision_id: String,
    pub actor_ref: Option<String>,
    pub accepted_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewReplacementDetail {
    pub candidate_id: String,
    pub input_preview: Option<String>,
    pub target_preview: Option<String>,
    pub artifact_id: String,
    pub artifact_hash: String,
    pub reqa: Option<ReviewQaDetail>,
    pub accepted_artifact_id: Option<String>,
    pub accepted_artifact_hash: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all(serialize = "camelCase", deserialize = "snake_case"))]
pub struct ReviewEventDetail {
    pub event_seq: u64,
    pub event_type: String,
    pub state_after: String,
    pub item_version: u64,
    pub created_at: String,
    pub reason_code: Option<String>,
}

#[derive(Serialize)]
pub(super) struct SidecarRequest<'a> {
    pub(super) id: &'a str,
    pub(super) method: &'a str,
    pub(super) payload: &'a Value,
    pub(super) protocol: &'static str,
    #[serde(rename = "type")]
    pub(super) message_type: &'static str,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(super) struct AppUpdateInfo {
    pub(super) current_version: String,
    pub(super) latest_version: Option<String>,
    pub(super) update_available: bool,
    pub(super) release_url: Option<String>,
    pub(super) asset_name: Option<String>,
    pub(super) published_at: Option<String>,
    pub(super) can_install_in_app: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(super) struct AppUpdateInstallResult {
    pub(super) status: String,
    pub(super) version: String,
    pub(super) asset_name: String,
    pub(super) relaunch_required: bool,
}
