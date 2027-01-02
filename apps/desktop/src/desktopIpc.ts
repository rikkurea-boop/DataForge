import type { ForkMilestone } from "./studio/ForkHistoryDrawer";
import { Channel, invoke } from "@tauri-apps/api/core";
import { redactSensitiveText } from "./cliRedaction";

export type ForkHistoryResult = {
  project_id: string;
  workspace_generation: number;
  fencing_token: number;
  milestones: ForkMilestone[];
};

type ForkCapture = Omit<ForkHistoryResult, "milestones"> & { run_id: string };
type ForkAction = Omit<ForkHistoryResult, "milestones"> & { checkpoint_id: string; confirmed: true };

export type ForkBranchRequest = Omit<ForkHistoryResult, "milestones"> & {
  checkpoint_id: string;
  new_branch_name: string;
};

export function subscribeStudioRefresh(refresh: () => void, listenNative: boolean) {
  return subscribeRefresh(refresh, listenNative, "dataforge:studio-runs-changed");
}

export function subscribeResearchRefresh(refresh: () => void) {
  const dispose = subscribeRefresh(refresh, true, "dataforge:research-changed");
  const timer = window.setInterval(refresh, 5000);
  return () => { window.clearInterval(timer); dispose(); };
}

export type Paper2ExecAgentEngine = {
  vendor?: string;
  install_supported?: boolean;
  install_hint?: string;
  docs_url?: string;
  id: string;
  label: string;
  available: boolean;
  executable_path?: string | null;
  kind: "cli" | "local_ai";
};

export type Paper2ExecAgentEnginesResponse = {
  engines: Paper2ExecAgentEngine[];
  workspace_path: string;
  cli_command: string;
};

export type Paper2ExecAgentChatTurn = {
  role: "user" | "assistant";
  content: string;
};

export type Paper2ExecAgentRunRequest = {
  run_id: string;
  project_id?: string | null;
  engine: string;
  prompt: string;
  history?: Paper2ExecAgentChatTurn[];
};

export type Paper2ExecAgentEvent = {
  run_id: string;
  project_id?: string | null;
  kind: "started" | "log" | "delta" | "message" | "done" | "cancelled";
  engine?: string;
  phase?: string;
  text?: string;
  ok?: boolean;
  exit_code?: number | null;
  final_text?: string;
  error?: string | null;
};

export type AgentModelOption = { id: string; label: string };
export type PtyLaunchOptions = { model?: string; effort?: string; mode?: string };
export type AgentVoiceEvent = {
  kind: "listening" | "partial" | "final" | "stopped" | "cancelled" | "error";
  text?: string;
};

export async function subscribeAgentVoiceEvents(handler: (event: AgentVoiceEvent) => void) {
  const { listen } = await import("@tauri-apps/api/event");
  return listen<AgentVoiceEvent>("dataforge:agent-voice-event", event => handler(event.payload));
}

export type AgentPtyEvent =
  | { session_id: string; kind: "data"; data_b64: string }
  | { session_id: string; kind: "exit"; exit_code: number | null };

export async function subscribeAgentPtyEvents(handler: (event: AgentPtyEvent) => void) {
  const { listen } = await import("@tauri-apps/api/event");
  return listen<AgentPtyEvent>("dataforge:agent-pty-event", event => handler(event.payload));
}

export function subscribeResearchAgentEvents(
  handler: (event: Paper2ExecAgentEvent) => void,
) {
  let active = true;
  let unlisten: (() => void) | undefined;
  void import("@tauri-apps/api/event")
    .then(({ listen }) =>
      listen<Paper2ExecAgentEvent>("dataforge:research-agent-event", (ev) => {
        if (active && ev?.payload) handler(ev.payload);
      }),
    )
    .then((dispose) => {
      if (active) unlisten = dispose;
      else dispose();
    })
    .catch(() => undefined);
  return () => {
    active = false;
    unlisten?.();
  };
}

function subscribeRefresh(refresh: () => void, listenNative: boolean, event: string) {
  let active = true;
  let unlisten: (() => void) | undefined;
  window.addEventListener("focus", refresh);
  if (listenNative) {
    void import("@tauri-apps/api/event")
      .then(({ listen }) => listen(event, () => {
        if (active) refresh();
      }))
      .then((dispose) => {
        if (active) unlisten = dispose;
        else dispose();
      })
      .catch(() => undefined);
  }
  return () => {
    active = false;
    window.removeEventListener("focus", refresh);
    unlisten?.();
  };
}

export type DesktopDiagnosticCode =
  | "DF002" | "DF003" | "DF021" | "DF026" | "DF027"
  | "DF099"
  | "DF102" | "DF103" | "DF105" | "DF106" | "DF107" | "DF108"
  | "DF109" | "DF110" | "DF111" | "DF199"
  | "DF431" | "DF433" | "DF434" | "DF435" | "DF436" | "DF438"
  | "DF441" | "DF444" | "DF445" | "DF446" | "DF448" | "DF449"
  | "DF475" | "DF476" | "DF477" | "DF478" | "DF479" | "DF480" | "DF481" | "DF499"
  | "DF600" | "DF601" | "DF602" | "DF603" | "DF604" | "DF605" | "DF606" | "DF607" | "DF608" | "DF609" | "DF610" | "DF611" | "DF612" | "DF613"
  | "DF809" | "DF810" | "DF812"
  | "DF900" | "DF901" | "DF902" | "DF903" | "DF904" | "DF905"
  | "DF906" | "DF907" | "DF908" | "DF909" | "DF910" | "DF911"
  | "DF614" | "DF615" | "DF616" | "DF617" | "DF618" | "DF619"
  | "DF620" | "DF621" | "DF622" | "DF623" | "DF624" | "DF625"
  | "DF626" | "DF627" | "DF628" | "DF629" | "DF630" | "DF631" | "DF632";

export type LocalServeRuntimeTelemetry = {
  backendRequested: string;
  backendActual: string;
  kvCacheDtypeRequested: string;
  kvCacheDtypeActual: string;
  gpuLayersRequested: number | null;
  gpuLayersActual: number | null;
  contextRequested: number | null;
  contextActual: number | null;
  chatTemplateSource: string;
  ttftMs: number | null;
  prefillTokPerS: number | null;
  decodeTokPerS: number | null;
  peakRssMb: number | null;
  peakVramMb: number | null;
  freeVramMb: number | null;
  memoryStatus: "measured" | "unavailable" | "query_failed" | "unknown";
  backendFallbackDetected: boolean;
  kvCacheFallbackDetected: boolean;
  fallbackReason: string | null;
};

export type ModelStoreConfig = {
  directory: string;
  default_directory: string;
  configured_directory: string | null;
  source: "default" | "config" | "env";
};

export type LocalModel = {
  source: "global" | "workspace" | "external";
  name: string;
  path: string;
  size_bytes: number;
  format: ".gguf" | ".safetensors" | "adapter";
  quantization: string | null;
  runnable_gguf: boolean;
  snapshot_id?: string;
  model_id?: string;
  sha256?: string;
};

export type ModelScanResult = { models: LocalModel[]; truncated: boolean };
export type LocalModelList = ModelScanResult & { registered_paths: string[] };
export type RegistrationResult = { path: string; registered: boolean };

export type LocalServeStatusSnapshot = {
  runtimeTelemetry?: LocalServeRuntimeTelemetry | null;
  runtimeAvailable: boolean;
  loaded: boolean;
  ownerEpoch: number;
  listenerEpoch: number | null;
  snapshotId: string | null;
  model: string | null;
  contextTokens: number | null;
  residentBytes: number | null;
  pssBytes: number | null;
  rssBytes: number | null;
  vramBytes: number | null;
  httpServing: boolean;
  httpPort: number | null;
  activeProfiles: number;
  chatActive: boolean;
};

export type LocalServeUnloadReceipt = {
  ownerEpoch: number;
  ticket: number;
  workerExited: boolean;
  portClosed: boolean;
  invalidated: boolean;
};

export type LocalServeCancelReceipt = {
  ownerEpoch: number;
  ticket: number;
  attempt: number;
  cancelApplied: boolean;
  quiescent: boolean;
  readerRetired: boolean;
  drained: boolean;
};

export type LocalServeChatTurnOutcome = {
  runtimeTelemetry?: LocalServeRuntimeTelemetry | null;
  ownerEpoch: number;
  attempt: number;
  completed: boolean;
  cancelled: boolean;
};

export type LocalServeListenerSnapshot = {
  ownerEpoch: number;
  ticket: number;
  listenerEpoch: number;
  port: number;
  baseUrl: string;
  model: string;
  listening: boolean;
};

export type LocalServeHttpStopReceipt = {
  ownerEpoch: number;
  ticket: number;
  listenerEpoch: number | null;
  listenerClosed: boolean;
  portReleased: boolean;
};

export type LocalServeCopyProfileReceipt = {
  copied: boolean;
  profileId: string;
  label: string | null;
  baseUrl: string;
  model: string;
  listenerEpoch: number;
};

export type LocalServeRevokeProfileReceipt = {
  revokedCount: number;
  activeProfiles: number;
};

export type LocalServeToolProbeResult = {
  supported: boolean;
  model: string;
  ownerEpoch: number;
  listenerPort: number | null;
  toolCallsCount: number;
  toolNames: string[];
  finishReason: string | null;
};

export type LocalServeQuitReceipt = {
  ownerEpoch: number;
  ticket: number;
  listenerEpoch: number | null;
  listenerClosed: boolean;
  portReleased: boolean;
  workerExited: boolean;
  ownerRetired: boolean;
};

export type LocalServeChatStreamEvent =
  | {
    type: "bound";
    epoch: number;
    attempt: number;
    bindingId: string;
    turnId: string;
    model: string;
  }
  | {
    type: "snapshot";
    epoch: number;
    attempt: number;
    bindingId: string;
    turnId: string;
    view: {
      receipt: number | null;
      kind: "delta" | "stop" | "length" | "end" | "error" | null;
      last_delta: string;
    };
    ui_state: "receiving" | "wire_ended" | "wire_cut" | "interrupted" | "unconfirmed";
  }
  | {
    type: "owner";
    epoch: number;
    attempt: number;
    reason: "stop" | "length";
    workerDone: boolean;
    drained: boolean;
  }
  | {
    type: "revoked";
    epoch: number;
    attempt: number;
    bindingId: string;
    turnId: string;
  };

export type DesktopDiagnostic = {
  code: DesktopDiagnosticCode;
  severity: "INFO" | "WARNING" | "ERROR" | "CRITICAL";
  summary: string;
  message?: string;
  pluginInvocation?: PluginInvocationDiagnostic;
};

export type PluginInvocationDiagnostic = {
  responseReceived: boolean;
  responseValid: boolean;
  operationCompleted: boolean;
  operationPhase: "SPAWN" | "REQUEST_WRITE" | "RESPONSE_READ" | "RESPONSE_VALIDATE"
    | "OPERATION_COMPLETE" | "TEARDOWN" | "REAP" | null;
  protocolStage: string | null;
  childSpawnAttempted: boolean;
  childExitCode: number | null;
  teardownClass: "CLEAN_EXIT" | "PEER_ALREADY_EXITED_CLEANLY" | "PEER_EXITED_NONZERO"
    | "PEER_CLOSED_DURING_EOF" | "FORCED_REAP" | null;
};

export type BackendStatus = {
  state: "starting" | "connected" | "unavailable" | "disconnected";
  diagnostic: DesktopDiagnostic | null;
};

export type WorkspaceResult = {
  /** Frontend identity from the host's path-based recent-workspace ID. */
  workspaceId?: string;
  /** Stable DF-121 project UUID read from .dataforge/project.json when available. */
  projectId?: string | null;
  state: "not_selected" | "missing" | "valid" | "invalid" | "version_mismatch";
  created?: boolean | null;
  displayName?: string | null;
};

export type SelectedFile = {
  displayName: string;
  suffix: string;
  sizeBytes: number;
};

export type SourceIngestResult = {
  sourceAssetId: string;
  materializationId: string;
  artifactId: string;
  contentHash: string;
  logicalSuffix: string;
  reused: boolean;
};

export type UrlInspection = {
  canonicalUrl: string;
  finalUrl: string;
  urlClass: string;
  pluginId: string;
  pluginVersion: string;
  permissions: string[];
  logicalSuffix: string;
  contentType: string;
  contentLength: number | null;
};

export type ProfileCapability = {
  id: "text" | "subtitle" | "document" | "media";
  available: boolean;
  reason: string | null;
};

export type JobTask = {
  taskId: string;
  taskKind: string;
  state: string;
  stateVersion: number;
  attemptCount: number;
  attemptOutcomes: Record<string, number>;
  runId: string | null;
  diagnosticCode: string | null;
};

export type JobDetail = {
  jobId: string;
  state: string;
  stateVersion: number;
  expectedTaskCount: number;
  expectedTaskSetHash: string;
  retryPolicyId: string;
  counts: Record<string, number>;
  metrics: Record<string, number>;
  tasksTruncated: boolean;
  tasks: JobTask[];
  createdAt?: string | null;
  updatedAt?: string | null;
  canCancel: boolean;
  canResume: boolean;
  canRetry: boolean;
};

export type JobSubmission = {
  jobId: string;
  reused: boolean;
  state: string;
  expectedTaskCount: number;
};

export type DatasetSummary = {
  manifestArtifactId: string;
  manifestContentHash: string;
  datasetId: string | null;
  displayName: string | null;
  manifestSchema: string;
  publishedAt: string;
  verificationState: "VALID" | "FAILED";
  diagnosticCode: string | null;
  counts: Record<string, number> | null;
  splitCounts: Record<string, number | null> | null;
  profileId: string | null;
  qualityCeiling: string;
};

export type DatasetListResult = {
  datasets: DatasetSummary[];
  nextCursor: string;
  end: boolean;
  limit: number;
};

export type DatasetDetail = DatasetSummary & {
  policies: Record<string, unknown>;
  split: Record<string, unknown>;
  provenance: { role: string; artifactId: string; contentHash: string }[];
  exports: Record<string, { artifactId: string; contentHash: string; recordCount: number }>;
};

export type DatasetPage = {
  datasetId: string;
  split: "train" | "validation" | "test";
  totalCount: number;
  startOrdinal: number;
  rows: {
    recordId: string;
    inputPreview: string | null;
    outputPreview: string | null;
    sourceRecordId: string | null;
    sourceGroupId: string | null;
    sourcePairEvidenceId: string | null;
    qaStatus: "ACCEPT";
  }[];
  previousCursor: string;
  nextCursor: string;
  end: boolean;
  limit: number;
};

export type SearchResponse = {
  datasetId: string;
  manifestArtifactId: string;
  manifestContentHash: string;
  results: {
    recordId: string;
    sourceAssetId: string;
    recordContentSha256: string;
    recordArtifactId: string;
    recordArtifactHash: string;
    snippet: string;
    matchedTerms: string[];
  }[];
  page: { limit: number; nextCursor: string; end: boolean };
};

export type ExportPreparation = {
  verificationState: "VALID" | "FAILED";
  manifestArtifactId: string;
  manifestContentHash: string;
  datasetId: string | null;
  manifestSchema: string;
  qualityCeiling: string;
  counts: Record<string, number> | null;
  splitCounts: Record<string, number | null> | null;
};

export type ExportDestination = { selected: boolean; displayName: string | null; displayPath: string | null };
export type ExportResult = {
  datasetId: string;
  manifestArtifactId: string;
  manifestContentHash: string;
  outputName: string;
  files: string[];
  result: "TECHNICAL EXPORT SUCCESS";
  qualityCeiling: "SILVER";
  overwrite: false;
};

export type DiagnosticFindingView = {
  code: string;
  severity: number;
  stage?: string | null;
  artifact?: string | null;
  safeSummary: string;
  suggestedAction?: string | null;
  autoFixable: boolean;
  evidence: Record<string, string | number | boolean>;
};

export type PreflightEngineItem = {
  id: string;
  label: string;
  available: boolean;
  version_hint: string | null;
  install_hint: string | null;
};

export type DiagnosticsPreflightResult = {
  python_core_ok: boolean;
  pty_available: boolean;
  sandbox_offline: boolean;
  mcp_tools_count: number;
  mic_status: string;
  mic_input_available: boolean;
  system_ram_gb: number | null;
  engines: PreflightEngineItem[];
  workspace_configured: boolean;
  redacted_report_json: string;
};

export type McpClientStatus = {
  id: string;
  label: string;
  detected: boolean;
  configured: boolean;
  paper2execConfigured: boolean;
  autoLaunch: boolean;
  configDisplayPath: string;
  format: string;
};

export type McpSetupStatus = {
  executableAvailable: boolean;
  clients: McpClientStatus[];
  manualSnippetDefault: string;
  manualSnippetPaper2exec: string;
};

export type McpInstallItemResult = {
  id: string;
  label: string;
  status: "installed" | "already_configured" | "skipped" | "error";
  backupCreated: boolean;
  message: string;
};

export type McpInstallReport = {
  results: McpInstallItemResult[];
  status: McpSetupStatus;
};

export type DiagnosticsMicTestResult = {
  status: string;
  input_available: boolean;
  prompt_triggered: boolean;
  message: string;
};

export type DiagnosticReportResult = {
  schemaVersion: "dataforge.diagnostics.v1";
  command: string;
  ok: boolean;
  summary: Record<string, number>;
  data: Record<string, unknown>;
  findings: DiagnosticFindingView[];
  findingsTruncated: boolean;
};

export type DiagnosticDoctorResult = {
  reports: DiagnosticReportResult[];
  capabilities: CapabilityStatus[];
  safeFixCandidateCount: number;
  safeFixAvailable: boolean;
  safeFixLimit: number;
};

export type CapabilityStatus = {
  id: "documents" | "media" | "asr" | "text" | "subtitle";
  state: string;
  formats: string[];
  ocrEnabled: boolean;
  reason: string | null;
  fingerprint: string | null;
  diagnosticCode: DesktopDiagnosticCode | null;
};

export type DiagnosticFixResult = {
  reports: DiagnosticReportResult[];
  fixResults: DiagnosticFindingView[];
  appliedCount: number;
};

export type PluginView = {
  id: string;
  name: string;
  version: string;
  source: string;
  revision: string;
  repository_url: string | null;
  runtime_type: "builtin" | "python";
  trust_class: "DATAFORGE_VERIFIED" | "COMMUNITY" | "LOCAL_DEVELOPMENT" | "UNVERIFIED";
  trusted_revision: string | null;
  state: string;
  enabled: boolean;
  health: string;
  capabilities: string[];
  permissions: string[];
  permission_semantics: "DECLARED_NOT_OS_ENFORCED" | "DATAFORGE_HOST_MEDIATED";
  execution_boundary: "OUT_OF_PROCESS_NOT_OS_SANDBOXED";
  manifest_sha256: string | null;
  tree_sha256: string | null;
  dependency_lock_sha256: string | null;
  installed_at: string | null;
};

export type RecentCapabilityFailure = {
  capability: "documents" | "asr";
  error_code: string;
  technical_detail: string | null;
};
export type RecentPluginFailure = {
  plugin_id: string;
  diagnostic_code: "DF910";
  phase: "INPUT_VALIDATION" | "MANIFEST_VALIDATION" | "HEALTH_CHECK" | "TIMEOUT_VALIDATION"
    | "REGISTRY_VERIFICATION" | "CHILD_SPAWN" | "STARTUP_HANDSHAKE" | "REQUEST_SEND"
    | "RESPONSE_WAIT" | "SHUTDOWN" | "TEARDOWN" | "COMPLETE" | "UNKNOWN";
};
export type PluginManagerResult = {
  plugins: PluginView[];
  developer_mode: boolean;
  capabilities: CapabilityStatus[];
  recent_capability_failure?: RecentCapabilityFailure | null;
  recent_plugin_failure?: RecentPluginFailure | null;
};

export type StudioExecutionMode = "colab_api" | "notebook_fallback" | "local" | "local_mlx" | "ssh_remote" | "kaggle_api";
export type StudioKaggleAcceleratorSpec = "gpu_t4_x2" | "gpu_p100";
export type StudioKaggleConfig = {
  username: string;
  default_spec: StudioKaggleAcceleratorSpec;
  dataset_slug: string;
  kernel_slug: string;
  enable_internet: boolean;
  max_wall_clock_seconds: number;
  poll_interval_seconds: number;
};
export type StudioKaggleStatusSummary = StudioKaggleConfig & {
  configured: boolean;
  has_credentials: boolean;
};
export type StudioKaggleProbeResult = {
  backend: "kaggle_api";
  ready: boolean;
  username: string;
  has_credentials: boolean;
  auth_type?: string;
  specs: StudioColabSpec[];
  warning?: string;
  note?: string;
};
export type StudioKagglePollResult = {
  run_id: string;
  kernel_ref: string;
  status: string;
  failure_message: string;
  polled_at: string;
};
export type StudioLocalDevicePreference = "auto" | "cuda" | "mps" | "cpu";
export type StudioBakeMode = "none" | "orthogonalize" | "bias_shift";
export type StudioStreamSurgeryMode = "orthogonalize" | "bias_shift" | "layer_scale";
export type StudioSshHostKeyPolicy = "strict" | "accept_new";
export type StudioTrainingObjective = "sft" | "dpo" | "orpo";
export type StudioPreferenceSource = "pairs" | "dataset";

export type StudioColabFallbackState = {
  requested_spec: string;
  active_spec: string;
  fallback_order: string[];
  attempted_specs: string[];
  fallback_triggered: boolean;
  reason: string;
  resumed_checkpoint: string | null;
  updated_at: string;
};

export type StudioPreferenceQaReport = {
  identical_response_count: number;
  empty_fields_count?: number;
  duplicate_prompt_count?: number;
  length_ratio_warnings?: number;
  valid_count?: number;
  dropped_count?: number;
  warnings?: Array<{ code: string; severity: string; count: number }>;
};

export type StudioPreferenceExportResult = {
  path: string;
  pair_count: number;
  valid_count: number;
  dropped_count: number;
  trait: string | null;
  sha256: string;
  qa: StudioPreferenceQaReport;
};

export type EvalRubricRule = {
  rule_id: string;
  kind: "exact_match" | "contains" | "not_contains" | "regex" | "json_valid"
    | "json_schema" | "json_keys_present" | "min_length" | "max_length" | "token_overlap" | "word_count" | "max_wer" | "max_cer"
    | "tool_call_json_valid" | "tool_call_abstain_correct" | "tool_call_name_match" | "tool_call_args_match";
  weight?: number;
  target?: string | null;
  schema?: Record<string, unknown> | null;
  threshold?: number | null;
  case_sensitive?: boolean;
  normalization_profile?: "legacy_v1" | "strict_unicode_v1" | "vi_asr_v1";
  description?: string;
};

export type EvalRubricSpec = {
  rubric_id: string;
  name: string;
  rules: EvalRubricRule[];
  pass_threshold?: number;
};

export type EvalOutputStatus = "completed" | "empty_output" | "missing" | "incomplete";

export type EvalSampleScore = {
  sample_id: string;
  prompt: string;
  output: string;
  reference: string;
  score: number;
  passed: boolean;
  rule_scores: Record<string, unknown>[];
  output_status?: EvalOutputStatus;
};

export type EvalSuiteResult = {
  tool_call_breakdown?: Partial<Record<"json_valid_rate" | "abstain_rate" | "name_match_rate" | "args_match_rate", number>>;
  eval_id: string;
  suite_name: string;
  rubric_id: string;
  run_id: string | null;
  adapter_path: string | null;
  overall_score: number;
  pass_rate: number;
  sample_count: number;
  passed_count: number;
  samples: EvalSampleScore[];
  samples_truncated?: boolean;
  expected_count?: number;
  completed_count?: number;
  empty_output_count?: number;
  missing_count?: number;
  incomplete_count?: number;
  duplicate_count?: number;
  duplicate_sample_ids?: string[];
  created_at: string;
  artifact_path: string;
};

export type ExperimentMetricDelta = {
  metric: string;
  baseline_value: unknown;
  candidate_value: unknown;
  delta: number | null;
  pct_delta: number | null;
  direction: "improved" | "regressed" | "unchanged" | "unknown";
};

export type ExperimentDiffResult = {
  baseline_run_id: string;
  run_ids: string[];
  runs: Record<string, unknown>[];
  deltas: ExperimentMetricDelta[];
  summary?: {
    metrics?: string[];
    comparisons?: Array<{ candidate_run_id: string; deltas: ExperimentMetricDelta[] }>;
    eval_comparable?: boolean;
    objective_mismatch?: boolean;
  };
  generated_at: string;
};

export type EvalResultsList = {
  results: EvalSuiteResult[];
};

export type ProTrainingConfig = {
  lora_alpha?: number;
  lora_dropout?: number;
  target_modules?: "auto" | "all_linear" | "attention_only" | "attention_mlp" | string[];
  gradient_accumulation_steps?: number;
  lr_scheduler_type?: "linear" | "cosine" | "cosine_with_restarts" | "polynomial" | "constant" | "constant_with_warmup";
  warmup_ratio?: number;
  weight_decay?: number;
  max_grad_norm?: number;
  seed?: number;
  optim?: "adamw_8bit" | "paged_adamw_8bit" | "adamw_torch" | "adamw_torch_fused" | "adafactor" | "sgd";
  quantization_mode?: "none" | "4bit" | "8bit";
  gradient_checkpointing?: "off" | "standard" | "unsloth";
  neftune_noise_alpha?: number;
  packing?: boolean;
  eval_split_ratio?: number;
  eval_steps?: number;
  early_stopping_patience?: number;
  load_best_model_at_end?: boolean;
};

export type TrainingTargetFamily = "text_causal" | "text_seq2seq" | "text_mlx" | "vlm" | "whisper";

type BackendHealth = {
  state: "healthy"; dataforgeVersion: string;
  vramSession?: unknown; vramObjective?: unknown;
};

export type VramSession = { id: string; objective: boolean };

export function vramSessionFor(health: BackendHealth | undefined): VramSession | undefined {
  if (health?.state !== "healthy" || typeof health.dataforgeVersion !== "string"
      || !health.dataforgeVersion.trim() || health.dataforgeVersion.length > 32) return undefined;
  // Only a compatible native host returns an ID bound to the current sidecar.
  // A verified older host can still estimate SFT without the new argument.
  const id = health.vramSession;
  if (typeof id !== "string" || !id.trim() || id.length > 64) {
    return { id: "legacy:" + health.dataforgeVersion, objective: false };
  }
  return { id, objective: health.vramObjective === true };
}

type VramEstimatePayload = {
  baseModel: string;
  objective?: StudioTrainingObjective;
  targetFamily?: TrainingTargetFamily;
  quantizationMode?: ProTrainingConfig["quantization_mode"];
  gradientCheckpointing?: ProTrainingConfig["gradient_checkpointing"];
  batchSize?: number;
  maxSeqLength?: number;
  loraR?: number;
  maxPixels?: number;
  availableVramGb?: number;
  knownModelParamsB?: number;
  pro_config?: ProTrainingConfig;
};

export type VramEstimateResult = {
  status: "fits" | "tight" | "exceeds" | "unknown";
  min_gb: number | null;
  max_gb: number | null;
  available_vram_gb: number | null;
  known_model_params_b: number | null;
  warnings: string[];
  assumptions: string[];
};

export type TrainingPresetHyperparameters = Partial<Record<
  "epochs" | "lora_r" | "learning_rate" | "max_seq_length" | "batch_size" | "runtime_spec" | "src_lang" | "tgt_lang"
  | "lisa_layers" | "training_objective" | "beta" | "preference_source" | "pair_trait_filter" | "min_pixels"
  | "max_pixels" | "max_duration_ms",
  string | number | boolean | null
>>;

export type TrainingPresetImportResult = {
  schema_version: "dataforge.training_preset.v1";
  name: string;
  target_family: TrainingTargetFamily;
  notes: string;
  pro_config: ProTrainingConfig;
  hyperparameters: TrainingPresetHyperparameters;
};

export type TrainingPresetExportResult = {
  preset: TrainingPresetImportResult;
  preset_json: string;
};

export type StudioBundleModality = "text" | "vlm" | "audio_stt";
export type StudioBundleSplit = "train" | "val" | "test";

type StudioBundleAssetRef = { asset_digest: string; rel_path: string };
type StudioBundleMessage = {
  role: string;
  content: string | (
    { type: "text"; text: string }
    | ({ type: "image" | "audio"; clip_start_ms?: number; clip_end_ms?: number } & StudioBundleAssetRef)
  )[];
};

type StudioBundleSample = {
  sample_id: string;
  split: StudioBundleSplit;
  split_group: string;
  messages: StudioBundleMessage[];
  target?: string;
  asset_refs?: StudioBundleAssetRef[];
};

export type StudioHeldOutSample = {
  sample_id: string;
  split: "val" | "test";
  prompt: string;
  reference: string;
  messages: StudioBundleMessage[];
  asset_refs: StudioBundleAssetRef[];
};

type StudioBundleIdentity = {
  bundle_id: string;
  schema_version: string;
  modality: StudioBundleModality;
  bundle_digest: string;
  manifest_artifact_id: string;
  total_asset_bytes: number;
  created_at: string;
};

export type StudioBundleSummary = StudioBundleIdentity & { sample_count: number; shard_count: number };
export type StudioBundleAsset = StudioBundleAssetRef & {
  artifact_id: string;
  media_type: string;
  byte_size: number;
  split: StudioBundleSplit;
  split_group: string;
  parent_digest?: string | null;
};
export type StudioBundleManifest = StudioBundleIdentity & {
  assets: StudioBundleAsset[];
  shards: {
    rel_path: string;
    artifact_id: string;
    sha256: string;
    byte_size: number;
    sample_count: number;
    split_counts: Partial<Record<StudioBundleSplit, number>>;
  }[];
  split_counts: Partial<Record<StudioBundleSplit, number>>;
  digest_version?: number;
};

export type StudioAssetPreview = {
  asset_digest: string;
  media_type: string;
  byte_size: number;
  max_bytes: number;
  truncated: boolean;
  truncation_reason?: "ipc_limit";
  metadata: { width?: number; height?: number; duration_ms?: number };
  data_uri?: string;
  data_base64?: string;
};

export type StudioWaveformPreview =
  | { available: true; peaks: number[]; duration_ms: number; sample_rate: number; channels: number }
  | { available: false; reason: string; duration_ms?: number; ffmpeg_available: boolean; faster_whisper_available: boolean };

export type StudioBundleGetResult = {
  bundle: StudioBundleManifest;
  verification?: Pick<StudioBundleIdentity, "bundle_id" | "bundle_digest" | "modality" | "total_asset_bytes"> & {
    ok: boolean;
    shard_count: number;
    asset_count: number;
    split_counts: StudioBundleManifest["split_counts"];
  };
  asset_preview?: StudioAssetPreview;
  waveform_preview?: StudioWaveformPreview;
  held_out_samples?: StudioHeldOutSample[];
};

type StudioRegisteredAsset = {
  artifact_id: string;
  asset_digest: string;
  media_type: string;
  byte_size: number;
  metadata: Record<string, unknown>;
  rights: Record<string, unknown>;
  parent_digest: string | null;
  transform_fingerprint: string;
  created_at: string;
};

type MultimodalFinetuneLaunchPayload = {
  bundleId: string;
  baseModel: string;
  outputName?: string;
  epochs?: number;
  loraR?: number;
  loraAlpha?: number;
  learningRate?: number;
  batchSize?: number;
  loadIn4bit?: boolean;
  modelRevision?: string;
  executionMode?: Exclude<StudioExecutionMode, "local_mlx">;
  runtimeSpec?: string;
  asyncMode?: boolean;
  pro_config?: ProTrainingConfig;
};

export type WhisperFinetuneLaunchPayload = MultimodalFinetuneLaunchPayload & {
  language?: string;
  task?: "transcribe" | "translate";
  maxDurationMs?: number;
};

export type VlmFinetuneLaunchPayload = MultimodalFinetuneLaunchPayload & {
  maxSeqLength?: number;
  minPixels?: number;
  maxPixels?: number;
  allowUnslothLgpl?: boolean;
};

type StudioFinetuneOptions = {
  trainingObjective?: StudioTrainingObjective;
  beta?: number;
  preferenceSource?: StudioPreferenceSource;
  pairTraitFilter?: string;
  resumeFromCheckpoint?: string;
  colabGpuFallbackOrder?: string[];
  pro_config?: ProTrainingConfig;
};

export type StudioSshHostConfig = {
  host_id: string;
  hostname: string;
  port: number;
  username: string;
  remote_work_dir: string;
  remote_python: string;
  host_key_policy: StudioSshHostKeyPolicy;
  known_hosts_path: string;
  connect_timeout_s: number;
};

export type StudioSshSummary = {
  configured: boolean;
  host_id: string;
  target: string;
  host_key_policy: StudioSshHostKeyPolicy;
  has_key: boolean;
};

export type StudioSshProbeResult = {
  backend: "ssh_remote" | string;
  configured: boolean;
  reachable: boolean;
  host: StudioSshHostConfig;
  target: string;
  key_slot: string;
  key_present: boolean;
  key_backend: string;
  remote_os: string;
  python_version: string;
  cuda_available: boolean;
  gpu_name: string | null;
  gpu_vram_gb: number;
  disk_free_gb: number;
  packages: Record<string, string | null>;
  finetune_ready: boolean;
  steering_ready: boolean;
  probe_error: string | null;
};

export type SecretSlotStatus = {
  slot: string;
  present: boolean;
  backend: string;
};

export type SecretsStatusResult = {
  backend: string;
  windows_max_blob_bytes: number;
  slots: SecretSlotStatus[];
};

export type SecretsSetResult = {
  slot: string;
  present: boolean;
  backend: string;
  encoded_bytes: number;
  windows_compatible: boolean;
  warning: string | null;
};

export type SecretsDeleteResult = {
  slot: string;
  deleted: boolean;
  present: boolean;
  backend: string;
};

export type StudioActiveRuntime = {
  active: boolean;
  runtime_name: string;
  spec_id: string;
  started_at: string | null;
  last_used_at: string | null;
  idle_timeout_minutes: number;
  idle_seconds: number;
  expires_in_seconds: number | null;
  expired: boolean;
};

export type StudioOauthCheckItem = {
  id: "client_id" | "sign_in" | "runtime_ready" | string;
  ok: boolean;
  detail: string;
};

export type StudioColabStatus = {
  client_id: string;
  default_spec: string;
  execution_mode: StudioExecutionMode;
  byo_account_only: boolean;
  keep_alive: boolean;
  allow_gpu_fallback?: boolean;
  colab_gpu_fallback_order?: string[];
  local_python?: string;
  local_device?: StudioLocalDevicePreference;
  idle_timeout_minutes?: number;
  connected: boolean;
  has_refresh_token: boolean;
  expires_at: string | null;
  scopes: string[];
  oauth_ready: boolean;
  specs_count: number;
  active_runtime?: StudioActiveRuntime;
  oauth_checklist?: StudioOauthCheckItem[];
  ssh_host?: StudioSshHostConfig;
  ssh?: StudioSshSummary;
  kaggle?: StudioKaggleStatusSummary;
};

export type StudioColabExecCellResult = {
  ok: boolean;
  execution_mode: StudioExecutionMode | string;
  runtime_spec: string;
  reused_runtime: boolean;
  stdout: string;
  stderr: string;
  events: Record<string, unknown>[];
  duration_ms: number;
  active_runtime?: StudioActiveRuntime;
};

export type StudioColabDisconnectResult = {
  disconnected: boolean;
  runtime_name: string;
  colab_status: StudioColabStatus;
};

export type StudioNotebookExportResult = {
  filename: string;
  relative_path: string;
  cell_count: number;
  notebook_json: string;
};

export type StudioLocalTierRecommendation = {
  tier: string;
  status: "ready" | "caution" | "limited" | string;
  note: string;
};

export type StudioLocalProbeResult = {
  os: string;
  arch: string;
  cpu_count: number;
  system_ram_gb: number;
  disk_free_gb: number;
  python_found: boolean;
  python_executable: string;
  python_version: string | null;
  probe_error: string | null;
  accelerator: "cuda" | "mps" | "cpu" | string;
  cuda_available: boolean;
  cuda_bf16_supported: boolean;
  cuda_device_name: string | null;
  cuda_vram_gb: number;
  cuda_free_vram_gb: number;
  mps_available: boolean;
  apple_silicon?: boolean;
  mlx_available?: boolean;
  mlx_metal_available?: boolean;
  mlx_device?: string | null;
  mlx_ready?: boolean;
  mlx_missing_packages?: string[];
  mlx_install_hint?: string;
  effective_memory_gb: number;
  packages: Record<string, string | null>;
  missing_packages: string[];
  finetune_ready: boolean;
  steering_ready: boolean;
  streaming_surgery_ready: boolean;
  install_hint: string;
  tier_recommendations: StudioLocalTierRecommendation[];
  configured_local_python?: string;
  configured_local_device?: StudioLocalDevicePreference;
  execution_mode?: StudioExecutionMode;
};

export type StudioColabSpec = {
  spec_id?: string;
  accelerator_type?: string;
  acceleratorType?: string;
  variant?: string;
  shape?: string;
  vram_gb?: number;
  recommended_for?: string;
  eligible?: boolean;
  source?: string;
};

export type StudioPair = {
  pair_id: string;
  trait: string;
  prompt: string;
  positive_response: string;
  negative_response: string;
  source_dataset_id: string | null;
  source_record_id: string | null;
  tags: string[];
  created_at: string;
};

export type StudioNeuronAttribution = {
  neuron_index: number;
  weight: number;
  polarity: "positive" | "negative";
};

export type StudioVector = {
  vector_id: string;
  trait: string;
  base_model: string;
  target_layers: number[];
  layer_fraction: number;
  pair_count: number;
  vector_dim: number;
  top_neurons: StudioNeuronAttribution[];
  vector_path: string;
  notebook_path: string | null;
  source: string;
  created_at: string;
};

export type StudioRun = {
  unavailable_artifacts?: string[];
  run_id: string;
  kind: "finetune" | "steering_extract" | "steering_eval" | "steering_bake" | "adapter_eval" | "model_export" | "weight_surgery";
  status: string;
  execution_mode: StudioExecutionMode;
  base_model: string;
  runtime_spec: string;
  created_at: string;
  updated_at: string;
  config_summary: Record<string, unknown>;
  artifacts: Record<string, string>;
  events: Record<string, unknown>[];
  error: string | null;
};

export type StudioStreamSurgerySummary = {
  source_path: string;
  output_dir: string;
  mode: StudioStreamSurgeryMode;
  alpha: number;
  layer_scale: number;
  is_sharded: boolean;
  shard_count: number;
  modified_shards: number;
  copied_untouched_shards: number;
  modified_tensors: number;
  synthesized_biases: number;
  skipped_shape_mismatches: number;
  modified_layers: number[];
  target_submodules: string[];
  peak_tensor_bytes: number;
  bytes_written: number;
  estimated_ssd_tbw_pct_of_600tbw: number;
  used_numpy_fastpath: boolean;
  executed_with_local_python?: boolean;
  bias_reload_supported?: boolean;
  warnings?: string[];
};

export type StudioStreamBakeResult = {
  run: StudioRun;
  surgery: StudioStreamSurgerySummary;
  output_dir: string;
};

export type StudioExportFormat = "hf_merged" | "gguf_q4_k_m" | "gguf_q8_0" | "gguf_f16" | "mlx_4bit" | "mlx_8bit";

export type StudioHfArtifactKind = "lora_adapter" | "steering_vector" | "gguf" | "hf_merged";

export type LocalRuntimeStatus = {
  phase: "unavailable" | "stopped" | "loading" | "ready" | "failed";
  build?: string;
  reason?: string;
  probeSha256?: string;
  context?: number;
};

export type StudioHfPulledItem = {
  gguf_verify_id?: string;
  gguf_origin?: {
    source: "hub" | "unknown";
    repo_id: string | null;
    revision: string | null;
    base_models: string[];
    files: { filename: string; sha256: string }[];
    file_count: number;
  };
  repo_id: string;
  kind: "model" | "dataset";
  revision: string;
  local_dir: string;
  total_bytes: number;
  file_count: number;
  pulled_at: string;
  artifact_path?: string | null;
  base_model_path?: string | null;
};

export type StudioHfPushRecord = {
  repo_id: string;
  repo_url: string;
  commit_url: string;
  commit_oid: string;
  artifact_kind: StudioHfArtifactKind;
  run_id: string;
  vector_id: string;
  private: boolean;
  pushed_at: string;
};

export type StudioHfStatus = {
  authenticated: boolean;
  verified: boolean;
  username: string;
  fullname: string;
  auth_type: string;
  auth_error: string;
  token_backend: string;
  token_masked: string;
  pulled_models: StudioHfPulledItem[];
  pulled_datasets: StudioHfPulledItem[];
  push_history: StudioHfPushRecord[];
};

export type StudioHfSearchItem = {
  linked_file?: string;
  repo_id: string;
  kind: "model" | "dataset";
  sha: string;
  downloads: number;
  likes: number;
  private: boolean;
  gated: boolean;
  pipeline_tag: string;
  license: string;
  tags: string[];
  has_safetensors: boolean;
  safetensors_files: string[];
  unsafe_weight_files: string[];
  total_safetensors_bytes: number;
  has_gguf?: boolean;
  gguf_files?: Array<{ path: string; size: number; quant: string; recommended: boolean }>;
  total_gguf_bytes?: number;
  model_family_hint?: "text_llm" | "vlm" | "whisper_asr";
  parameter_count_hint?: string;
  avatar_data_url?: string;
};

export type StudioHfSearchResult = {
  query: string;
  kind: "model" | "dataset";
  safetensors_only: boolean;
  count: number;
  results: StudioHfSearchItem[];
};

export type StudioHfPullResult = {
  repo_id: string;
  kind: "model" | "dataset";
  revision: string;
  local_dir: string;
  manifest_path: string;
  files: Array<{ path: string; size: number; sha256: string }>;
  skipped_files: Array<{ path: string; reason: string }>;
  total_bytes: number;
  security_report: Record<string, unknown>;
  pulled_at: string;
};

export type StudioHfHardwareFit = {
  fit_tier: "FULL_GPU_FIT" | "PARTIAL_OFFLOAD" | "CPU_ONLY" | "TOO_LARGE" | "UNKNOWN";
  estimated_memory_bytes: number;
  vram_bytes: number | null;
  ram_bytes: number | null;
  unified_memory: boolean;
};

export type StudioHfCatalogFile = {
  path: string;
  size_bytes: number;
  lfs_oid: string | null;
};

export type StudioHfGgufVariant = StudioHfCatalogFile & {
  quant: string;
  bits_per_weight: number | null;
  quality_tier: "ultra_compact" | "balanced" | "high_quality" | "lossless" | "unknown";
  recommended: boolean;
  hardware_fit: StudioHfHardwareFit;
  shard_count?: number;
  variant_size_bytes?: number;
};

export type StudioHfTreeResult = {
  free_disk_bytes?: number | null;
  repo_id: string;
  revision: string;
  kind: "model" | "dataset";
  readme_markdown?: string;
  gguf_variants: StudioHfGgufVariant[];
  safetensors_bundle: {
    files: StudioHfCatalogFile[];
    total_bytes: number;
    is_lora_adapter: boolean;
    hardware_fit: StudioHfHardwareFit;
  };
  config_files: StudioHfCatalogFile[];
  dataset_files: StudioHfCatalogFile[];
  blocked_files: Array<{ path: string; reason: string }>;
};

export type StudioHfDownload = {
  error?: string | null;
  error_code?: string | null;
  download_id: string;
  status: "queued" | "downloading" | "verifying" | "finalizing" | "completed" | "failed" | "cancelled";
  repo_id?: string;
  file?: string;
  revision?: string;
  kind?: "model" | "dataset";
  updated_at?: string;
  speed_bps?: number | null;
  eta_seconds?: number | null;
  retry_count?: number;
  retry_attempt?: number;
  freed_bytes?: number;
  downloaded_bytes: number | null;
  total_bytes: number | null;
};

export type StudioHfDownloadsResult = {
  verified_gguf?: string;
  downloads: StudioHfDownload[];
  pulled_models: StudioHfPulledItem[];
  pulled_datasets: StudioHfPulledItem[];
};

export type StudioHfPushResult = {
  repo_id: string;
  repo_url: string;
  commit_url: string;
  commit_oid: string;
  branch: string;
  private: boolean;
  uploaded_files: string[];
  lfs_files: string[];
  total_bytes: number;
  artifact_kind: StudioHfArtifactKind;
  model_card_preview: string;
};

export type StudioOverview = {
  pillars: Record<string, string[]>;
  frozen_modules: string[];
  base_models: string[];
  colab: StudioColabStatus;
  datasets: DatasetSummary[];
  counts: { datasets: number; pairs: number; vectors: number; runs: number };
  vectors: StudioVector[];
  runs: StudioRun[];
};

export type StudioSftQaWarning = {
  code: string;
  severity: "info" | "warning";
  count: number;
  message: string;
  sample_rows?: number[];
};

export type StudioSftImportResult = {
  manifest_artifact_id: string;
  dataset_id: string | null;
  display_name: string;
  record_count: number;
  accepted_count: number;
  skipped_count: number;
  split_counts: Record<string, number | null>;
  source_format: string;
  qa_warnings?: StudioSftQaWarning[];
};

export type StudioSteeringBatchItem = {
  index: number;
  prompt: string;
  base_output: string;
  steered_output: string;
  trait_score_base: number;
  trait_score_steered: number;
  trait_score_delta: number;
  changed: boolean;
};

export type StudioSteeringBatchSummary = {
  prompt_count: number;
  evaluated_count: number;
  changed_count: number;
  changed_vs_base_pct: number;
  mean_trait_score_base: number;
  mean_trait_score_steered: number;
  mean_trait_score_delta: number;
};

export type StudioComparison = {
  vector_id: string;
  prompt: string;
  alpha: number;
  bake_mode: StudioBakeMode;
  base_output: string;
  steered_output: string;
  finetuned_output: string | null;
  trait_score_base: number;
  trait_score_steered: number;
  trait_score_delta: number;
  top_neurons: StudioNeuronAttribution[];
  execution_mode: StudioExecutionMode;
  mode: string;
  notebook_path: string | null;
  script_path: string | null;
  batch_results?: StudioSteeringBatchItem[];
  batch_summary?: StudioSteeringBatchSummary | null;
};

export type StudioAdapterBatchItem = {
  index: number;
  prompt: string;
  base_output: string;
  finetuned_output: string;
  changed: boolean;
};

export type StudioAdapterBatchSummary = {
  prompt_count: number;
  evaluated_count: number;
  changed_count: number;
  changed_vs_base_pct: number;
  mean_base_chars: number;
  mean_finetuned_chars: number;
};

export type StudioAdapterComparison = {
  run_id: string;
  base_model: string;
  adapter_zip_path: string;
  prompt: string;
  base_output: string;
  finetuned_output: string;
  execution_mode: StudioExecutionMode;
  mode: string;
  notebook_path: string | null;
  script_path: string | null;
  train_loss: number | null;
  batch_results?: StudioAdapterBatchItem[];
  batch_summary?: StudioAdapterBatchSummary | null;
};

export type StudioModelExportResult = {
  run: StudioRun;
  export_format: StudioExportFormat;
  output_name: string;
  exported_model_path: string | null;
  modelfile_path: string | null;
  notebook_path: string | null;
  script_path: string | null;
  local_run_hint: string;
  size_bytes: number | null;
  download_skipped_reason: string | null;
  remote_artifact_path: string | null;
  requires_oauth_for_live_api: boolean;
};

export type WeightHistogramBin = {
  start: number;
  end: number;
  count: number;
  norm: number;
};

export type WeightTensorSummary = {
  name: string;
  dtype: string;
  shape: number[];
  numel: number;
  bytes: number;
  block_group: string;
  layer_index: number | null;
  layer_key: string;
  submodule: string;
  lora_side: string;
  sampled: boolean;
  l2_norm: number;
  rms: number;
  mean: number;
  std: number;
  min_val: number;
  max_val: number;
  abs_max: number;
  zero_fraction: number;
  histogram: WeightHistogramBin[];
  tile: number[][];
};

export type WeightSubmoduleStats = {
  l2_norm: number;
  effective_norm: number;
  rms: number;
  params: number;
  rank: number | null;
};

export type WeightLayerSummary = {
  layer_key: string;
  block_group: string;
  layer_index: number | null;
  total_params: number;
  l2_norm: number;
  effective_norm: number;
  submodules: Record<string, WeightSubmoduleStats>;
};

export type WeightInspectionResult = {
  source_path: string;
  tensor_file: string;
  file_bytes: number;
  architecture_summary: string;
  total_tensors: number;
  total_params: number;
  dtype_counts: Record<string, number>;
  metadata: Record<string, string>;
  adapter_config: Record<string, unknown> | null;
  submodules: string[];
  layers: WeightLayerSummary[];
  tensors: WeightTensorSummary[];
  run_id: string | null;
  base_model: string | null;
};

export type CheckpointShardSummary = {
  name: string;
  bytes: number;
  tensor_count: number;
  layers: number[];
};

export type CheckpointInspectionResult = {
  source_path: string;
  checkpoint_dir: string;
  is_sharded: boolean;
  index_file: string | null;
  shard_count: number;
  shards: CheckpointShardSummary[];
  total_tensors: number;
  total_params: number;
  total_bytes: number;
  dtype_counts: Record<string, number>;
  layer_indices: number[];
  layer_count: number;
  targetable_submodules: string[];
  hidden_sizes: number[];
  estimated_peak_ram_bytes: number;
  run_id: string | null;
  base_model: string | null;
};

export type StudioWeightsInspectResult = WeightInspectionResult | CheckpointInspectionResult;

export function isCheckpointDirectoryInspection(
  res: StudioWeightsInspectResult,
): res is CheckpointInspectionResult {
  return (
    typeof (res as CheckpointInspectionResult).checkpoint_dir === "string" &&
    !Array.isArray((res as WeightInspectionResult).layers)
  );
}

export type WeightEditSummary = {
  output_path: string;
  output_bytes: number;
  modified_tensors: number;
  zeroed_tensors: number;
  global_scale: number;
  layer_scales: Record<string, number>;
  zero_modules: string[];
};

export type WeightEditResult = {
  run: StudioRun;
  edit_summary: WeightEditSummary;
  inspection: WeightInspectionResult;
};

export type VectorInspectionResult = {
  vector_id: string;
  trait: string;
  base_model: string;
  target_layers: number[];
  layer_fraction: number;
  vector_path: string;
  has_dense_vector: boolean;
  status: string;
  vector_dim: number;
  l2_norm: number;
  mean: number;
  std: number;
  min_val: number;
  max_val: number;
  abs_max: number;
  raw_diff_norm?: number | null;
  mean_hidden_norm?: number | null;
  top_neurons: StudioNeuronAttribution[];
  histogram: WeightHistogramBin[];
  magnitude_profile: number[];
};

export type VectorEditResult = {
  vector: StudioVector;
  inspection: VectorInspectionResult;
};

export type ProjectLibraryStatus = "ready" | "needs_reconnect" | "invalid" | "missing";

export type RecentWorkspaceItem = {
  id: string;
  displayName: string;
  active: boolean;
  projectId?: string;
  lastOpenedAt?: string;
  status?: ProjectLibraryStatus;
  disambiguator?: string;
};

export type RecentWorkspacesResult = {
  workspaces: RecentWorkspaceItem[];
};

export type ProjectLibraryItem = {
  id: string;
  projectId?: string;
  displayName: string;
  active: boolean;
  lastOpenedAt: string;
  status: ProjectLibraryStatus;
  disambiguator?: string;
};

export type ProjectLibraryResult = {
  projects: ProjectLibraryItem[];
  indexDegraded?: boolean;
  suggestedLocationLabel?: string;
};

export type StudioRunCancelResult = {
  run: StudioRun;
  already_terminal?: boolean;
};

export type DroppedWeightsResult = {
  displayName: string;
  sourcePath: string;
};

export type ResearchSourceSelection = {
  path: string;
  displayName: string;
  isDir: boolean;
  suffix: string;
};
export type DroppedFileEventPayload = {
  displayName: string;
  suffix: string;
  sizeBytes: number;
  kind: "source" | "pairs" | "weights" | "research" | "directory" | "unsupported";
  skippedFiles?: string[];
  skippedCount?: number;
};
export type PluginInstallOperation = {
  install_id: string;
  state: "PREPARING" | "DOWNLOADING" | "INSTALLING" | "VERIFYING" | "READY" | "FAILED";
  plugin: PluginView | null;
  error_code: string | null;
  capability?: string;
  technical_detail?: string | null;
};

export type PluginInspection = {
  status: "READY_TO_REVIEW" | "ADAPTER_REQUIRED";
  repository_url?: string;
  revision?: string;
  manifest?: {
    plugin_id: string;
    name: string;
    version: string;
    plugin_api: number;
    description: string;
    author: string;
    license: string;
    entrypoint: string;
    capabilities: string[];
    permissions: string[];
    platforms: string[];
    dataforge_compatibility: string;
    source: string;
    revision: string;
    dependencies: string[];
    runtime_type: "builtin" | "python";
  };
  manifest_sha256?: string;
  tree_sha256?: string;
  permission_diff?: { added: string[]; removed: string[] };
  existing_plugin?: boolean;
};

export type ReviewSummary = {
  reviewId: string;
  candidateId: string;
  qaResultId: string;
  qaStatus: "REJECT" | "SUSPICIOUS";
  state: "OPEN" | "CLAIMED" | "DECIDED" | "CANCELLED" | "INVALID";
  version: number;
  updatedAt: string;
  mode: string;
  sourcePreview: string | null;
  outputPreview: string | null;
  sourceRecordId: string | null;
  sourceGroupId: string | null;
  findings: { validator_id?: string; validatorId?: string; severity: string; detail_code?: string; detailCode?: string }[];
};

export type ReviewListResult = {
  items: ReviewSummary[];
  nextCursor: string;
  end: boolean;
  limit: number;
};

export type ReviewDetail = ReviewSummary & {
  candidate: {
    mode: string;
    inputPreview: string | null;
    editableInput: string | null;
    editAvailable: boolean;
    targetPreview: string | null;
    targetIsNull: boolean;
    lineage: Record<string, string>;
  };
  qa: {
    status: string;
    qaResultId: string;
    policyId: string;
    findings: { validatorId: string; severity: string; detailCode: string }[];
  };
  decision: { action: string; decisionId: string; actorRef: string | null; acceptedAt: string } | null;
  replacement: {
    candidateId: string;
    inputPreview: string | null;
    targetPreview: string | null;
    artifactId: string;
    artifactHash: string;
    reqa: { status: string; qaResultId: string; policyId: string } | null;
    acceptedArtifactId: string | null;
    acceptedArtifactHash: string | null;
  } | null;
  events: { eventSeq: number; eventType: string; stateAfter: string; itemVersion: number; createdAt: string; reasonCode: string | null }[];
  provenance: Record<string, string | null>;
  replacementJobId?: string | null;
};

const summaries: Record<DesktopDiagnosticCode, string> = {
  DF002: "STATE_DB_OPEN_FAILED",
  DF003: "STATE_SCHEMA_UNSUPPORTED",
  DF021: "SCHEDULER_CLAIM_CONFLICT",
  DF026: "SCHEDULER_ACCOUNTING_INCONSISTENCY",
  DF027: "SCHEDULER_COORDINATOR_RECOVERY_FAILED",
  DF099: "DIAGNOSTIC_INTERNAL_ERROR",
  DF102: "LOCAL_SOURCE_NOT_FOUND",
  DF103: "LOCAL_SOURCE_UNSUPPORTED",
  DF105: "SOURCE_CHANGED_DURING_INGESTION",
  DF106: "SOURCE_ARTIFACT_INVALID",
  DF107: "SOURCE_HISTORY_CONFLICT",
  DF108: "SOURCE_LOCK_BUSY",
  DF109: "SOURCE_STATE_INVALID",
  DF110: "SOURCE_IDENTITY_COLLISION",
  DF111: "SOURCE_MATERIALIZATION_FAILED",
  DF199: "CONNECTOR_INTERNAL_ERROR",
  DF431: "REVIEW_SELECTION_IDENTITY_INVALID",
  DF433: "REVIEW_REGISTRATION_CONFLICT",
  DF434: "REVIEW_ITEM_NOT_FOUND",
  DF435: "REVIEW_STATE_TRANSITION_INVALID",
  DF436: "REVIEW_VERSION_CONFLICT",
  DF438: "REVIEW_DECISION_INVALID",
  DF441: "REVIEW_PACKAGE_INVALID",
  DF444: "REVIEW_IMPORT_STALE_ITEM",
  DF445: "REVIEW_REPLACEMENT_INVALID",
  DF446: "REVIEW_REPLACEMENT_LINEAGE_INVALID",
  DF448: "REVIEW_REQA_LINK_INVALID",
  DF449: "REVIEW_INTERNAL_ERROR",
  DF475: "DATASET_MANIFEST_INVALID",
  DF476: "DATASET_MANIFEST_ARTIFACT_MISSING",
  DF477: "DATASET_MANIFEST_HASH_MISMATCH",
  DF478: "DATASET_MANIFEST_COUNT_MISMATCH",
  DF479: "DATASET_IDENTITY_MISMATCH",
  DF480: "DATASET_EXPORT_POLICY_INVALID",
  DF481: "DATASET_MANIFEST_GROUP_LEAKAGE",
  DF499: "DATASET_INTERNAL_ERROR",
  DF600: "TOOL_REQUEST_INVALID",
  DF601: "TOOL_PERMISSION_DENIED",
  DF602: "TOOL_LIMIT_INVALID",
  DF603: "TOOL_CURSOR_INVALID",
  DF604: "SEARCH_INDEX_UNAVAILABLE",
  DF605: "SEARCH_INDEX_CORRUPT",
  DF606: "SEARCH_INDEX_CORPUS_MISMATCH",
  DF607: "SEARCH_EXECUTION_FAILED",
  DF608: "SEARCH_MODE_UNSUPPORTED",
  DF609: "JOB_REQUEST_UNSUPPORTED",
  DF610: "REVIEW_QUERY_INVALID",
  DF611: "TOOL_TRANSPORT_UNAVAILABLE",
  DF612: "EXPORT_DESTINATION_CONFLICT",
  DF613: "TOOL_TARGET_NOT_FOUND",
  DF809: "CLEANUP_FILTER_FAILED",
  DF810: "CLEANUP_DEDUP_INCONSISTENT",
  DF812: "INSTRUCTION_TARGET_MISSING",
  DF900: "PLUGIN_MANIFEST_INVALID",
  DF901: "PLUGIN_API_INCOMPATIBLE",
  DF902: "PLUGIN_PERMISSION_DENIED",
  DF903: "PLUGIN_UNAVAILABLE",
  DF904: "PLUGIN_HEALTH_FAILED",
  DF905: "PLUGIN_PROCESS_START_FAILED",
  DF906: "PLUGIN_PROCESS_CRASHED",
  DF907: "PLUGIN_PROTOCOL_INVALID",
  DF908: "PLUGIN_OPERATION_TIMEOUT",
  DF909: "PLUGIN_OPERATION_CANCELLED",
  DF910: "PLUGIN_OPERATION_FAILED",
  DF911: "PLUGIN_URL_UNSUPPORTED",
  DF614: "DESKTOP_PROTOCOL_VERSION_UNSUPPORTED",
  DF615: "DESKTOP_FRAME_INVALID",
  DF616: "DESKTOP_FRAME_TOO_LARGE",
  DF617: "DESKTOP_JSON_INVALID",
  DF618: "DESKTOP_REQUEST_INVALID",
  DF619: "DESKTOP_METHOD_UNSUPPORTED",
  DF620: "DESKTOP_SIDECAR_UNAVAILABLE",
  DF621: "DESKTOP_SIDECAR_START_FAILED",
  DF622: "DESKTOP_HANDSHAKE_FAILED",
  DF623: "DESKTOP_HANDSHAKE_TIMEOUT",
  DF624: "DESKTOP_SIDECAR_CRASHED",
  DF625: "DESKTOP_CHANNEL_CLOSED",
  DF626: "DESKTOP_REQUEST_TIMEOUT",
  DF627: "DESKTOP_RESPONSE_INVALID",
  DF628: "DESKTOP_SHUTDOWN_FAILED",
  DF629: "DESKTOP_INTERNAL_ERROR",
  DF630: "DESKTOP_UPDATE_CHECK_FAILED",
  DF631: "DESKTOP_UPDATE_INSTALL_FAILED",
  DF632: "DESKTOP_UPDATE_CHECKSUM_MISMATCH",
};

const diagnosticCodes = new Set<string>(Object.keys(summaries));

export class DesktopIpcError extends Error {
  readonly diagnostic: DesktopDiagnostic;

  constructor(diagnostic: DesktopDiagnostic) {
    super(diagnostic.summary);
    this.name = "DesktopIpcError";
    this.diagnostic = diagnostic;
  }
}

export function mapDesktopIpcError(error: unknown, includeMessage = false): DesktopIpcError {
  const objectError = typeof error === "object" && error !== null
    ? error as Record<string, unknown>
    : undefined;
  const diagnostic = error instanceof DesktopIpcError ? error.diagnostic : objectError;
  const candidate = diagnostic?.code;
  const code = typeof candidate === "string" && diagnosticCodes.has(candidate)
    ? candidate as DesktopDiagnosticCode
    : "DF620";
  const severity = code === "DF021" ? "INFO" : code === "DF108" ? "WARNING"
    : ["DF002", "DF003", "DF026", "DF027"].includes(code) ? "CRITICAL" : "ERROR";
  const pluginInvocation = code === "DF910" ? parsePluginInvocationDiagnostic(objectError?.pluginInvocation) : undefined;
  const message = includeMessage && diagnostic?.code === code
    ? diagnostic?.message ?? (typeof diagnostic.summary === "string" ? summaries[code] : undefined)
    : undefined;
  return new DesktopIpcError({ code, severity, summary: summaries[code],
    ...(typeof message === "string" && message.trim() ? { message: redactSensitiveText(message.trim()) } : {}),
    ...(pluginInvocation ? { pluginInvocation } : {}) });
}

function parsePluginInvocationDiagnostic(value: unknown): PluginInvocationDiagnostic | undefined {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return undefined;
  const details = value as Record<string, unknown>;
  const phases = new Set(["SPAWN", "REQUEST_WRITE", "RESPONSE_READ", "RESPONSE_VALIDATE", "OPERATION_COMPLETE", "TEARDOWN", "REAP"]);
  const stages = new Set([
    "MANIFEST_VALIDATION", "REGISTRY_VERIFICATION", "CHILD_SPAWN",
    "READY_REQUEST_WRITE", "READY_RESPONSE_READ", "READY_RESPONSE_VALIDATE",
    "HEALTH_REQUEST_WRITE", "HEALTH_RESPONSE_READ", "HEALTH_RESPONSE_VALIDATE",
    "OPERATION_REQUEST_WRITE", "OPERATION_RESPONSE_READ", "OPERATION_RESPONSE_VALIDATE",
    "STDIN_EOF", "STDOUT_DRAIN", "CHILD_REAP",
  ]);
  const teardowns = new Set(["CLEAN_EXIT", "PEER_ALREADY_EXITED_CLEANLY", "PEER_EXITED_NONZERO", "PEER_CLOSED_DURING_EOF", "FORCED_REAP"]);
  const validEnum = (item: unknown, allowed: Set<string>) => item === null || (typeof item === "string" && allowed.has(item));
  if (typeof details.responseReceived !== "boolean"
    || typeof details.responseValid !== "boolean"
    || typeof details.operationCompleted !== "boolean"
    || typeof details.childSpawnAttempted !== "boolean"
    || !(details.childExitCode === null || (typeof details.childExitCode === "number" && Number.isInteger(details.childExitCode) && details.childExitCode >= -255 && details.childExitCode <= 65535))
    || !validEnum(details.operationPhase, phases)
    || !validEnum(details.protocolStage, stages)
    || !validEnum(details.teardownClass, teardowns)) return undefined;
  return {
    responseReceived: details.responseReceived,
    responseValid: details.responseValid,
    operationCompleted: details.operationCompleted,
    operationPhase: details.operationPhase as PluginInvocationDiagnostic["operationPhase"],
    protocolStage: details.protocolStage as string | null,
    childSpawnAttempted: details.childSpawnAttempted,
    childExitCode: details.childExitCode as number | null,
    teardownClass: details.teardownClass as PluginInvocationDiagnostic["teardownClass"],
  };
}

export type ImpactArtifactKind = "hf_checkpoint" | "peft_lora_adapter" | "gguf_export" | "hf_merged_export";
export type ImpactModelFamily = "text_llm" | "vlm" | "whisper_asr";
export type ImpactTrainer = "unsloth" | "axolotl" | "llama_factory" | "trl" | "peft" | "dataforge" | "generic_hf" | "unknown";
export type ImpactVerificationTier = "VERIFIED_LOCAL" | "VERIFIED_HARNESS" | "REPORT_ONLY_UNVERIFIED";
export type ImpactComparisonStatus = "COMPARABLE" | "STALE" | "NOT_COMPARABLE" | "INCONCLUSIVE" | "CONTAMINATION_UNKNOWN";
export type ImpactContaminationStatus = "CLEAN" | "CONTAMINATION_UNKNOWN" | "CONTAMINATED";
export type ImpactGateVerdict = "PASS" | "FAIL" | "INCONCLUSIVE";
export type ImpactSplit = "held_out" | "dev" | "unknown";
export type ImpactScoreSource = "live_eval" | "machine_run" | "user_imported";

export interface ImpactArtifact {
  schema: "dataforge.impact.artifact.v1";
  artifact_id: string;
  content_digest: string;
  source_path: string;
  artifact_kind: ImpactArtifactKind;
  model_family: ImpactModelFamily;
  trainer_source: ImpactTrainer;
  model_id: string | null;
  model_revision: string | null;
  base_artifact_id: string | null;
  base_model_name_or_path: string | null;
  base_revision: string | null;
  lora_r: number | null;
  lora_alpha: number | null;
  target_modules: string[];
  lora_scale: number;
  adapter_enabled: boolean;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface ImpactEvalRun {
  schema: "dataforge.impact.eval_run.v1";
  eval_id: string;
  artifact_id: string;
  verification_tier: ImpactVerificationTier;
  dataset_digest: string | null;
  split: ImpactSplit | null;
  harness: string | null;
  metrics: Record<string, unknown>;
  metadata: Record<string, unknown>;
  stale: boolean;
  stale_reason: string | null;
  created_at: string;
}

export interface ImpactXrayTensorDelta {
  name: string;
  relative_delta: number | null;
  delta_l2_norm: number | null;
  cosine_similarity: number | null;
  max_abs_delta: number | null;
  changed: boolean;
}

interface ImpactXrayModule {
  module_name: string;
  adapter_name?: string;
}

export interface ImpactXrayCompatibility {
  compatible: boolean;
  matched_modules: ImpactXrayModule[];
  missing_modules: ImpactXrayModule[];
  dimension_mismatches: (ImpactXrayModule & {
    base_shape: number[] | null;
    lora_a_shape: number[];
    lora_b_shape: number[];
  })[];
  unpaired_modules: ImpactXrayModule[];
}

export interface ImpactXrayInspection {
  schema_version: "dataforge.impact.xray.v1";
  source_digest: string;
  tensor_count: number;
  nan_tensor_count: number;
  inf_tensor_count: number;
  zero_tensor_count: number;
  total_parameters: number;
  total_bytes: number;
  dtype_histogram: Record<string, number>;
  tensors: {
    name: string;
    shape: number[];
    dtype: string;
    numel: number;
    l2_norm: number | null;
    rms: number | null;
    mean: number | null;
    std: number | null;
    min: number | null;
    max: number | null;
    zero_fraction: number;
    nan_count: number;
    inf_count: number;
  }[];
  lora_summary: Record<string, unknown> | null;
  config_summary: Record<string, unknown> | null;
  tokenizer_summary: Record<string, unknown> | null;
}

export interface ImpactXrayDiff {
  schema_version: "dataforge.impact.xray.v1";
  baseline_digest: string;
  candidate_digest: string;
  changed_tensor_count: number;
  max_relative_delta: number | null;
  mean_relative_delta: number | null;
  added_tensors: string[];
  removed_tensors: string[];
  shape_changed_tensors: string[];
  dtype_changed_tensors: string[];
  tensor_diffs: ImpactXrayTensorDelta[];
  top_changed_tensors: ImpactXrayTensorDelta[];
  adapter_compatibility: ImpactXrayCompatibility | null;
  config_diff: {
    added: Record<string, unknown>;
    removed: Record<string, unknown>;
    changed: Record<string, { baseline: unknown; candidate: unknown }>;
  };
  tokenizer_diff: {
    vocab_size_delta: number | null;
    chat_template_changed: boolean;
    added_special_tokens: string[];
    removed_special_tokens: string[];
  };
}

export type ImpactXrayResult = ImpactXrayInspection | ImpactXrayDiff;

export interface ImpactBootstrapInterval {
  mean_delta: number | null;
  ci_low: number | null;
  ci_high: number | null;
  alpha: number;
  n_resamples: number;
}

export interface ImpactSampleDetail {
  sample_id: string;
  bucket: "fixed" | "regressed" | "unchecked";
  prompt?: string;
  baseline_output?: string;
  candidate_output?: string;
  baseline_passed?: boolean | null;
  candidate_passed?: boolean | null;
  missing_side?: "baseline" | "candidate";
}

export interface ImpactPairedMetrics {
  n_clusters?: number;
  coverage_ratio?: number | null;
  aa_noise_band?: number | null;
  aggregation_mode?: "all_trials_mean";
  score_source?: ImpactScoreSource;
  score_provenance?: {
    baseline: ImpactScoreSource;
    candidate: ImpactScoreSource;
    effective: ImpactScoreSource;
    verified_live: boolean;
  };
  summary_counts?: { fixed: number; regressed: number; unchecked: number };
  status_reasons: string[];
  n_paired: number;
  unmatched_baseline_count: number;
  unmatched_candidate_count: number;
  matrix: { pass_to_pass: number; fail_to_pass: number; pass_to_fail: number; fail_to_fail: number };
  baseline_pass_rate: number | null;
  candidate_pass_rate: number | null;
  pass_rate_delta: number | null;
  regression_rate: number | null;
  improvement_rate: number | null;
  n_discordant: number;
  insufficient_discordant: boolean;
  mcnemar: { n01: number; n10: number; p_value: number; chi2_corrected: number };
  bootstrap_pass_rate: ImpactBootstrapInterval;
  bootstrap_score: ImpactBootstrapInterval;
  regression_sample_ids: string[];
  improvement_sample_ids: string[];
  unchecked_sample_ids?: string[];
  sample_details?: Record<string, ImpactSampleDetail>;
}

interface ImpactComparisonIdentity {
  comparison_id: string;
  baseline_eval_id: string;
  candidate_eval_id: string;
  status: ImpactComparisonStatus;
  contamination_status: ImpactContaminationStatus;
}

export type ImpactComparison = ImpactComparisonIdentity & ImpactPairedMetrics;

export interface ImpactStoredComparison extends ImpactComparisonIdentity {
  schema: "dataforge.impact.comparison.v1";
  gate_verdict: ImpactGateVerdict;
  metrics: ImpactPairedMetrics;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface ImpactInventory {
  artifacts: ImpactArtifact[];
  eval_runs: ImpactEvalRun[];
  comparisons: ImpactStoredComparison[];
}

export interface ImpactGatePolicy {
  aa_noise_band?: number | null;
  min_coverage_ratio?: number | null;
  max_regression_rate: number;
  max_pass_to_fail: number | null;
  min_pass_rate: number;
  min_samples: number;
  require_stat_sig_improvement: boolean;
  alpha: number;
  require_exact_release_artifact: boolean;
  allow_contamination_unknown: boolean;
  allow_report_only: boolean;
  reject_xray_nan_inf: boolean;
  max_relative_weight_delta: number | null;
}

export interface ImpactGateResult {
  schema: "dataforge.impact.gate.v1";
  verdict: ImpactGateVerdict;
  exit_code: 0 | 1 | 2;
  reasons: string[];
  policy: ImpactGatePolicy;
  score_source?: ImpactScoreSource;
  release_artifact_verified: boolean;
  comparison_id: string;
}

export interface ImpactReportResult {
  schema: "dataforge.impact.report.v1";
  json_path: string;
  html_path: string;
  report: Record<string, unknown>;
}

export interface ImpactSweepResult {
  artifact: ImpactArtifact;
  sweep: {
    schema: "dataforge.impact.lora_sweep.v1";
    sweep_id: string;
    artifact_id: string;
    enabled: boolean;
    points: { scale: number; effective_scale: number; result: unknown }[];
    created_at: string;
  };
}

export interface BehaviorCaseRecord {
  task?: string;
  case_id: string;
  prompt: string;
  bad_output: string;
  expected_rule?: Record<string, unknown> | null;
  model_id?: string;
  model_sha256?: string;
  runtime_attestation?: Record<string, unknown>;
  source: "manual" | "local_chat" | "hermes_import";
  split: "train" | "holdout";
  status: "pending" | "approved" | "rejected";
  corrected_output?: string | null;
  created_at?: string;
  redaction_count: number;
}

export interface BehaviorReplayDiff {
  case_id: string;
  split?: "train" | "holdout";
  outcome: "fixed" | "still_failing" | "regressed" | "still_passing" | "not_scored";
  rubric_source?: "case" | "explicit_suite" | "missing";
  ai_improvement_verified?: boolean;
  matches_saved_correction?: boolean;
  baseline: { output: string; passed?: boolean | null; status?: "passed" | "failed" | "not_scored" };
  candidate: { output: string; passed?: boolean | null; status?: "passed" | "failed" | "not_scored" };
}

export interface BehaviorReplayResult {
  ok: boolean;
  replay_mode?: "saved_answer_diff" | "model_rerun";
  verified_ai_fixed_count?: number;
  warnings?: string[];
  model_verification?: {
    baseline_model_id: string | null;
    candidate_model_id: string | null;
    same_model_verified: boolean;
  };
  cases: BehaviorReplayDiff[];
  config_diagnosis?: {
    checked_dimensions: Record<"prompt" | "chat_template" | "missing_context" | "tool_config",
      { baseline: unknown; candidate: unknown; changed: boolean }>;
    config_diff: Record<string, { baseline: unknown; candidate: unknown }>;
  };
  recommendation?: {
    action: "config_fix_sufficient" | "consider_training" | "saved_diff_only" | "insufficient_evidence";
    suggest_training: boolean;
    recommend_keep_config?: boolean;
    verified_ai_fixed_count?: number;
    reason: string;
  };
  summary: Record<string, unknown>;
  dev_summary?: Record<string, unknown> | null;
  holdout_summary?: Record<string, unknown> | null;
  splits?: {
    dev: Record<string, unknown> | null;
    holdout: Record<string, unknown> | null;
  };
}

export interface BehaviorExportResult {
  ok: boolean;
  path: string;
  count: number;
  format: "sft" | "preference";
  holdout_count: number;
}

export interface BehaviorImportResult {
  ok: boolean;
  count?: number;
  case_ids?: string[];
  redaction_count?: number;
  error?: string;
}

export interface BehaviorHandoffResult {
  ok: boolean;
  status?: "ready";
  format?: "sft" | "preference";
  objective?: "sft" | "dpo" | "orpo";
  dataset_path?: string;
  dataset_count?: number;
  accepted_count?: number;
  skipped_count?: number;
  holdout_count?: number;
  manifest_artifact_id?: string;
  dataset_id?: string;
  display_name?: string;
  preference_source?: "pairs" | "dataset" | null;
  pair_trait_filter?: string | null;
  sha256?: string;
  error?: string;
}

type CommandPayloads = {
  research_accept_dropped: undefined;
  research_accept_dropped_all: undefined;
  research_pick_source: { mode: "file" | "folder" };
  research_pick_sources: undefined;
  research_map: { project: string; request: ResearchRequest };
  research_agent_engines: undefined;
  research_agent_install: { runId: string; engine: string };
  research_agent_models: { engine: string };
  research_agent_pty_start: PtyLaunchOptions & { sessionId: string, engine: string, cols: number, rows: number, projectId: string | null };
  research_agent_pty_write: { sessionId: string, data: string };
  research_agent_pty_resize: { sessionId: string, cols: number, rows: number };
  research_agent_pty_kill: { sessionId: string };
  research_agent_run: { request: Paper2ExecAgentRunRequest };
  research_agent_cancel: { runId: string };
  behavior_list: { status?: "pending" | "approved" | "rejected"; split?: "train" | "holdout" } | undefined;
  behavior_capture: {
    task?: string;
    expectedOutput?: string;
    prompt: string;
    badOutput: string;
    source?: "manual" | "local_chat" | "hermes_import";
    split?: "train" | "holdout";
    modelId?: string;
    modelSha256?: string;
    runtimeAttestation?: Record<string, unknown>;
    expectedRule?: Record<string, unknown>;
  };
  behavior_import: {
    transcriptPath?: string;
    transcriptText?: string;
    fileName?: string;
    split?: "train" | "holdout";
  };
  behavior_approve: { caseId: string; correctedOutput?: string };
  behavior_review: {
    caseId: string;
    status: "pending" | "approved" | "rejected";
    correctedOutput?: string;
  };
  behavior_replay: {
    candidateOutputs: Record<string, string>;
    baselineConfig?: Record<string, unknown>;
    candidateConfig?: Record<string, unknown>;
    rubric?: Record<string, unknown>;
  };
  behavior_export: { format?: "sft" | "preference"; outDir?: string };
  behavior_handoff: {
    format?: "sft" | "preference";
    objective?: "sft" | "dpo" | "orpo";
    displayName?: string;
  };
  impact_list_artifacts: undefined;
  impact_import_artifact: {
    path: string;
    kind?: ImpactArtifactKind;
    family?: ImpactModelFamily;
    trainer?: ImpactTrainer;
    baseId?: string;
    strictPin?: boolean;
  };
  impact_xray: { target: string; baseline?: string };
  impact_ingest_eval: {
    artifactId: string;
    reportPath: string;
    platform?: string;
    split?: ImpactSplit;
    metric?: string;
    threshold?: number;
    trainDigests?: string;
  };
  impact_compare: {
    baselineEvalId: string;
    candidateEvalId: string;
    releaseArtifactId?: string;
    minSamples?: number;
    aaNoiseBand?: number;
    minCoverageRatio?: number;
  };
  impact_gate: {
    comparisonId: string;
    releaseArtifactId?: string;
    maxRegressionRate?: number;
    maxPassToFail?: number;
    minPassRate?: number;
    minSamples?: number;
    aaNoiseBand?: number;
    minCoverageRatio?: number;
    requireStatSigImprovement?: boolean;
    allowContaminationUnknown?: boolean;
    allowReportOnly?: boolean;
    xrayBaseline?: string;
    xrayCandidate?: string;
  };
  impact_export_report: {
    comparisonId: string;
    outputDir?: string;
    stem?: string;
    releaseArtifactId?: string;
  };
  impact_lora_sweep: { artifactId: string; scales: string; disabled?: boolean };
  initialize_backend: undefined;
  backend_status: undefined;
  health_ping: undefined;
  workspace_check: undefined;
  workspace_select: undefined;
  workspace_recent: undefined;
  workspace_select_recent: { id: string };
  workspace_init: undefined;
  workspace_clear: undefined;
  project_library_list: undefined;
  project_library_open: { id: string };
  project_library_create: { name: string; useDefaultLocation: boolean };
  project_library_rename: { id: string; displayName: string };
  project_library_reconnect: { id: string };
  project_library_remove: { id: string };
  source_select_file: undefined;
  source_accept_dropped: undefined;
  profile_list: undefined;
  profile_list_for_suffix: { suffix: string };
  source_url_inspect: { url: string };
  source_url_ingest: { url: string };
  source_ingest_file: undefined;
  job_submit: { materializationId: string; profile: string };
  job_list_recent: undefined;
  job_status: { jobId: string };
  job_cancel: { jobId: string };
  job_resume: { jobId: string };
  job_retry: { jobId: string };
  dataset_list: { limit: string; cursor: string };
  dataset_search_names: { query: string; limit: string; cursor: string };
  dataset_get: { manifestArtifactId: string };
  dataset_rename: { manifestArtifactId: string; displayName: string };
  dataset_page: { manifestArtifactId: string; split: string; limit: string; cursor: string };
  review_list: { stateFilter: string; limit: string; cursor: string };
  review_get: { reviewId: string };
  review_accept: { reviewId: string; expectedVersion: string };
  review_reject: { reviewId: string; expectedVersion: string; reasonCode: string };
  review_edit: { reviewId: string; expectedVersion: string; input: string };
  search_query: { manifestArtifactId: string; manifestContentHash: string; query: string; limit: string; cursor: string };
  export_pick_destination: undefined;
  export_prepare: { manifestArtifactId: string; manifestContentHash: string };
  export_run: { manifestArtifactId: string; manifestContentHash: string };
  diagnostics_preflight: undefined;
  diagnostics_mic_test: undefined;
  mcp_setup_status: undefined;
  mcp_setup_install: { client?: string };
  diagnostics_status: undefined;
  diagnostics_doctor: undefined;
  diagnostics_verify: { kind: "run" | "artifact"; identifier: string };
  diagnostics_fix_safe: { confirmation: string; expectedCount: string };
  plugin_list: undefined;
  plugin_invoke: { pluginId: string; payload: Record<string, unknown> };
  plugin_developer_mode_set: { enabled: boolean };
  plugin_repository_inspect: { repositoryUrl: string };
  plugin_repository_install: { repositoryUrl: string; revision: string; manifestSha256: string; treeSha256: string };
  plugin_capability_install: { capability: "documents" | "asr"; networkConsent: boolean };
  capability_select_path: { key: "docling_artifacts" | "asr_model" };
  plugin_install_status: { installId: string };
  plugin_trust_revision: { pluginId: string; repositoryUrl: string; revision: string };
  plugin_set_enabled: { pluginId: string; enabled: boolean };
  plugin_remove: { pluginId: string };
  studio_overview: undefined;
  studio_colab_status: undefined;
  studio_colab_configure: {
    clientId: string;
    defaultSpec: string;
    executionMode: StudioExecutionMode;
    allowGpuFallback?: boolean;
    localPython?: string;
    localDevice?: StudioLocalDevicePreference;
    idleTimeoutMinutes?: number;
    colabGpuFallbackOrder?: string[];
  };
  studio_colab_login: { clientId: string; pickClientFile: boolean };
  studio_colab_specs: undefined;
  studio_colab_exec_cell: {
    code: string;
    executionMode?: StudioExecutionMode | string;
    runtimeSpec?: string;
    timeoutS?: number;
    resetRuntime?: boolean;
    allowCreate?: boolean;
  };
  studio_colab_disconnect: { suppressErrors?: boolean };
  studio_notebook_export: StudioFinetuneOptions & {
    baseModel: string;
    manifestArtifactId?: string;
    epochs?: string;
    loraR?: string;
    learningRate?: string;
    runtimeSpec?: string;
    vaccineVectorId?: string;
    lisaLayers?: string;
    scratchpadCode?: string;
  };
  studio_local_probe: { pythonExecutable?: string };
  studio_import_pairs_file: undefined;
  studio_import_dropped_pairs: undefined;
  studio_accept_dropped_weights: undefined;
  studio_pairs_list: { traitName: string };
  studio_pairs_add: { traitName: string; prompt: string; positiveResponse: string; negativeResponse: string };
  studio_pairs_delete: { pairId: string };
  studio_pairs_from_dataset: { manifestArtifactId: string; traitName: string };
  studio_pairs_export_preference: { traitName?: string; outputName?: string };
  studio_eval_diff_runs: { runIds: string[]; metrics?: string[] };
  studio_eval_run_rubric: {
    rubric: EvalRubricSpec | Record<string, unknown>;
    suiteName?: string;
    runId?: string;
    adapterPath?: string;
    samples?: Array<Record<string, unknown>>;
    executionMode?: StudioExecutionMode | string;
    runtimeSpec?: string;
  };
  studio_eval_results_list: { limit?: number; runId?: string };
  studio_estimate_vram: VramEstimatePayload;
  studio_export_training_preset: {
    pro_config?: ProTrainingConfig;
    name?: string;
    targetFamily?: TrainingTargetFamily;
    notes?: string;
    hyperparameters?: TrainingPresetHyperparameters;
  };
  studio_import_training_preset: { presetJson: string | Record<string, unknown> };
  studio_bundles_list: { modality?: StudioBundleModality; limit?: number };
  studio_bundles_get: {
    bundleId: string;
    verify?: boolean;
    previewAssetDigest?: string;
    previewMaxBytes?: number;
    includeWaveform?: boolean;
    waveformBins?: number;
    includeHeldOutSamples?: boolean;
  };
  studio_bundles_register_asset: {
    sourcePath: string;
    mediaType: string;
    metadata?: Record<string, unknown>;
    rights?: Record<string, unknown>;
    parentDigest?: string;
    transformFingerprint?: string;
  };
  studio_bundles_build: { modality: StudioBundleModality; samples: StudioBundleSample[]; shardSize?: number };
  studio_vlm_finetune_launch: VlmFinetuneLaunchPayload;
  studio_whisper_finetune_launch: WhisperFinetuneLaunchPayload;
  studio_finetune_launch: StudioFinetuneOptions & {
    modelRevision?: string;
    baseModel: string;
    manifestArtifactId: string;
    epochs: string;
    loraR: string;
    learningRate: string;
    runtimeSpec: string;
    executionMode: string;
    vaccineVectorId: string;
    lisaLayers?: string;
  };
  studio_steering_extract: {
    baseModel: string;
    traitName: string;
    layerFraction: string;
    runtimeSpec: string;
    executionMode: string;
  };
  studio_steering_compare: {
    vectorId: string;
    prompt: string;
    prompts?: string;
    alpha: string;
    bakeMode: StudioBakeMode;
    executionMode: string;
  };
  studio_adapter_compare: {
    runId: string;
    prompt: string;
    prompts?: string;
    runtimeSpec: string;
    executionMode: string;
  };
  studio_model_export: {
    runId?: string;
    vectorId?: string;
    exportFormat: StudioExportFormat;
    bakeMode: StudioBakeMode;
    alpha: string;
    outputName?: string;
    runtimeSpec: string;
    executionMode: string;
  };
  studio_weights_inspect: {
    runId?: string;
    path?: string;
  };
  studio_weights_edit: {
    runId?: string;
    path?: string;
    outputName: string;
    globalScale: string;
    layerScales?: string;
    zeroModules?: string;
  };
  studio_weights_stream_bake: {
    sourcePath: string;
    mode: StudioStreamSurgeryMode;
    vectorId?: string;
    outputName?: string;
    alpha?: string;
    layerIndices?: string;
    targetSubmodules?: string;
    layerScale?: string;
    preserveNorm?: boolean;
    headSurgery?: string;
    subspaceDirections?: string;
  };
  studio_vector_inspect: {
    vectorId: string;
  };
  studio_vector_edit: {
    vectorId: string;
    newTraitName?: string;
    scale: string;
    clampAbs?: string;
    zeroNeuronIndices?: string;
    keepTopK?: string;
    normalize: boolean;
  };
  studio_fork: { request: { action: "history" } | ({ action: "branch" } & ForkBranchRequest) | ({ action: "train" | "serve" } & ForkAction) | ({ action: "capture" } & ForkCapture) };
  studio_runs_list: undefined;
  studio_run_cancel: { runId: string };
  hf_model_tree: {
    repoId: string;
    revision: string;
    kind?: "model" | "dataset";
    vramMb?: number;
    ramMb?: number;
    unified?: boolean;
  };
  hf_downloads_list: { verifyGguf: string } | undefined;
  hf_import_gguf: undefined;
  local_runtime_control: { action: "status" | "start" | "stop" };
  model_store_get_config: Record<string, never>;
  model_store_set_dir: { directory: string | null };
  list_local_models: Record<string, never>;
  scan_external_models: { folders?: string[] };
  register_external_model_path: { path: string };
  unregister_external_model_path: { path: string };
  local_serve_status: undefined;
  local_serve_load: { snapshotId: string; ctxTokens?: number };
  local_serve_unload: undefined;
  local_serve_chat_cancel: { ownerEpoch: number; attemptId: number };
  local_serve_http_start: { ownerEpoch?: number };
  local_serve_http_stop: { ownerEpoch: number; listenerEpoch?: number };
  local_serve_copy_profile: { ownerEpoch?: number; label?: string };
  local_serve_revoke_profile: { profileId?: string };
  local_serve_probe_tools: { ownerEpoch?: number };
  local_serve_quit: undefined;
  hf_download_cancel: { downloadId: string; cleanupPartial?: boolean };
  studio_hf_status: { verify?: boolean };
  studio_hf_auth: { action: "set" | "clear" | "verify"; token?: string };
  studio_hf_search: { query: string; kind?: "model" | "dataset"; limit?: number; safetensorsOnly?: boolean };
  studio_hf_pull: { repoId: string; revision: string; kind?: "model" | "dataset"; files?: string };
  studio_hf_push: {
    repoId: string;
    artifactKind: StudioHfArtifactKind;
    runId?: string;
    vectorId?: string;
    sourcePath?: string;
    private?: boolean;
    license?: string;
    commitMessage?: string;
    branch?: string;
    confirmation: "PUSH_HUGGINGFACE_HUB";
  };
  studio_ssh_configure: {
    hostId?: string;
    hostname?: string;
    port?: number;
    username?: string;
    remoteWorkDir?: string;
    remotePython?: string;
    hostKeyPolicy?: StudioSshHostKeyPolicy;
    knownHostsPath?: string;
    connectTimeoutS?: number;
    setAsDefaultMode?: boolean;
  };
  studio_ssh_probe: { hostId?: string };
  studio_kaggle_configure: {
    username?: string;
    defaultSpec?: StudioKaggleAcceleratorSpec;
    datasetSlug?: string;
    kernelSlug?: string;
    enableInternet?: boolean;
    maxWallClockSeconds?: number;
    pollIntervalSeconds?: number;
    setAsDefaultMode?: boolean;
  };
  studio_kaggle_probe: undefined;
  studio_kaggle_poll_run: { runId: string };
  studio_kaggle_reattach_run: { runId: string };
  sidecar_labs_pro_rpc: { method: string; payload?: Record<string, unknown> };
  secrets_status: { slot?: string };
  secrets_set: { slot: string; value: string };
  secrets_delete: { slot: string };
  app_update_check: undefined;
  app_update_install: undefined;
  app_relaunch: undefined;
  live_ipc_status: undefined;
  live_report_ui_state: { activeRoute: string; splitRoute: string | null; autoFollow: boolean };
  live_set_auto_follow: { enabled: boolean };
  cli_install_status: undefined;
  cli_install_link: { dir?: string };
  cli_run_command: { command: string; mode?: "single" | "batch"; follow?: boolean };
  shutdown_backend: undefined;
};

export type CliCommandRunResult = {
  ok: boolean;
  command: string;
  exitCode: number;
  mode: string;
  method: string;
  durationMs: number;
  output: string;
  data: unknown;
};

export type LiveIpcStatus = {
  active: boolean;
  protocol: string;
  host: string;
  port: number;
  discoveryPath?: string;
  autoFollow: boolean;
  activeRoute: string;
  splitRoute?: string | null;
  recentCount: number;
};

export type CliInstallStatus = {
  installDir: string;
  targetExecutable: string;
  dataforgeInstalled: boolean;
  dforgeInstalled: boolean;
  inPath: boolean;
  conflict?: string | null;
};

export type AppUpdateInfo = {
  currentVersion: string;
  latestVersion: string | null;
  updateAvailable: boolean;
  releaseUrl: string | null;
  assetName: string | null;
  publishedAt: string | null;
  canInstallInApp: boolean;
};

export type AppUpdateInstallResult = {
  status: "installed" | "downloaded" | "up_to_date";
  version: string;
  assetName: string;
  relaunchRequired: boolean;
};

async function call<K extends keyof CommandPayloads, T>(
  command: K,
  payload: CommandPayloads[K],
): Promise<T> {
  try {
    if (payload === undefined) return await invoke<T>(command, undefined);
    const args = { ...(payload as Record<string, unknown>) };
    if ("pro_config" in args) {
      if (args.pro_config !== undefined) args.proConfig = args.pro_config;
      delete args.pro_config;
    }
    return await invoke<T>(command, args);
  } catch (error) {
    throw mapDesktopIpcError(error, command.startsWith("studio_eval_"));
  }
}

function normalizeDatasetSummary(raw: DatasetSummary | Record<string, unknown>): DatasetSummary {
  const item = raw as Record<string, unknown>;
  const verification = item.verificationState ?? item.verification_state;
  return {
    manifestArtifactId: String(item.manifestArtifactId ?? item.manifest_artifact_id ?? ""),
    manifestContentHash: String(item.manifestContentHash ?? item.manifest_content_hash ?? ""),
    datasetId: (item.datasetId ?? item.dataset_id ?? null) as string | null,
    displayName: (item.displayName ?? item.display_name ?? null) as string | null,
    manifestSchema: String(item.manifestSchema ?? item.manifest_schema ?? ""),
    publishedAt: String(item.publishedAt ?? item.published_at ?? ""),
    verificationState: verification === "VALID" ? "VALID" : "FAILED",
    diagnosticCode: (item.diagnosticCode ?? item.diagnostic_code ?? null) as string | null,
    counts: (item.counts ?? null) as Record<string, number> | null,
    splitCounts: (item.splitCounts ?? item.split_counts ?? null) as Record<string, number | null> | null,
    profileId: (item.profileId ?? item.profile_id ?? null) as string | null,
    qualityCeiling: String(item.qualityCeiling ?? item.quality_ceiling ?? "SILVER"),
  };
}

export const desktopIpc = {
  researchAcceptDropped: () =>
    call<"research_accept_dropped", ResearchSourceSelection | null>("research_accept_dropped", undefined),
  researchAcceptDroppedAll: () =>
    call<"research_accept_dropped_all", ResearchSourceSelection[]>("research_accept_dropped_all", undefined),
  researchPickSource: (mode: "file" | "folder") =>
    call<"research_pick_source", ResearchSourceSelection | null>("research_pick_source", { mode }),
  researchPickSources: () =>
    call<"research_pick_sources", ResearchSourceSelection[]>("research_pick_sources", undefined),
  researchAgentEngines: () =>
    call<"research_agent_engines", Paper2ExecAgentEnginesResponse>("research_agent_engines", undefined),
  researchAgentInstall: (runId: string, engine: string) =>
    call<"research_agent_install", { run_id: string; started: boolean; open_url?: string | null; message?: string | null }>(
      "research_agent_install", { runId, engine }),
  researchAgentModels: (engine: string) => call<"research_agent_models", AgentModelOption[]>("research_agent_models", { engine }),
  // Preserve voice_unsupported so callers can select Web Speech.
  researchAgentVoiceStart: (locale?: string) => invoke<void>("research_agent_voice_start", { locale }),
  researchAgentVoiceStop: () => invoke<void>("research_agent_voice_stop"),
  researchAgentVoiceCancel: () => invoke<void>("research_agent_voice_cancel"),
  researchAgentPtyStart: (sessionId: string, engine: string, cols: number, rows: number, projectId: string | null, options?: PtyLaunchOptions) =>
    call<"research_agent_pty_start", void>("research_agent_pty_start", { sessionId, engine, cols, rows, projectId, ...options }),
  researchAgentPtyWrite: (sessionId: string, data: string) =>
    call<"research_agent_pty_write", void>("research_agent_pty_write", { sessionId, data }),
  researchAgentPtyResize: (sessionId: string, cols: number, rows: number) =>
    call<"research_agent_pty_resize", void>("research_agent_pty_resize", { sessionId, cols, rows }),
  researchAgentPtyKill: (sessionId: string) =>
    call<"research_agent_pty_kill", void>("research_agent_pty_kill", { sessionId }),
  researchAgentRun: (request: Paper2ExecAgentRunRequest) =>
    call<"research_agent_run", { run_id: string; started: boolean }>("research_agent_run", { request }),
  researchAgentCancel: (runId: string) =>
    call<"research_agent_cancel", { run_id: string; cancelled: boolean }>("research_agent_cancel", { runId }),
  researchMap: <R extends ResearchRequest>(project: string, request: R) =>
    call<
      "research_map",
      R extends { action: "run" } ? { run: ResearchRun; revision: number }
        : R extends { action: "inspect" } ? ResearchProject | { missing: true }
          : R extends { action: "list" } ? { projects: ResearchProjectSummary[] }
            : R extends { action: "sessions" } ? { sessions: ResearchSession[] }
            : R extends { action: "session_heartbeat" } ? ResearchSession
            : R extends { action: "fidelity_get" } ? { fidelity_refs?: ClaimFidelitySummary[]; record?: ClaimRecord; ref?: ClaimFidelitySummary }
            : R extends { action: "simulate" } ? SimulationResult
            : R extends { action: "revision_propose" | "skill_export" | "oracle_verify" | "discrepancy_resolve" | "upgrade_v2" } ? Record<string, unknown>
            : R extends { action: "batch_list" } ? { batches: ResearchBatchSummary[] }
            : R extends { action: "batch_get" | "batch_ingest" | "batch_retry" | "batch_attach" } ? ResearchBatch
            : R extends { action: "research_tool" | "research_review" } ? unknown
            : R extends { action: "compat_get" | "compat_analyze" | "compat_constraints" } ? ResearchCompatPlan
            : R extends { action: "autonomy_get" | "autonomy_set" } ? ResearchAutonomyPolicy
            : ResearchProject
    >("research_map", { project, request }),
  behaviorList: (payload?: CommandPayloads["behavior_list"]) =>
    call<"behavior_list", { ok: boolean; cases: BehaviorCaseRecord[]; count: number }>(
      "behavior_list",
      payload,
    ),
  behaviorCapture: (payload: CommandPayloads["behavior_capture"]) =>
    call<"behavior_capture", BehaviorCaseRecord & { ok: boolean }>("behavior_capture", payload),
  behaviorImport: (payload: CommandPayloads["behavior_import"]) =>
    call<"behavior_import", BehaviorImportResult>("behavior_import", payload),
  behaviorApprove: (payload: CommandPayloads["behavior_approve"]) =>
    call<"behavior_approve", BehaviorCaseRecord & { ok: boolean }>("behavior_approve", payload),
  behaviorReview: (payload: CommandPayloads["behavior_review"]) =>
    call<"behavior_review", (BehaviorCaseRecord & { ok: boolean }) | { ok: false; error: string }>(
      "behavior_review",
      payload,
    ),
  behaviorReplay: (payload: CommandPayloads["behavior_replay"]) =>
    call<"behavior_replay", BehaviorReplayResult>("behavior_replay", payload),
  behaviorExport: (payload?: CommandPayloads["behavior_export"]) =>
    call<"behavior_export", BehaviorExportResult>("behavior_export", payload ?? {}),
  behaviorHandoff: (payload?: CommandPayloads["behavior_handoff"]) =>
    call<"behavior_handoff", BehaviorHandoffResult>("behavior_handoff", payload ?? {}),
  impactListArtifacts: async () => {
    const inventory = await call<"impact_list_artifacts", ImpactInventory>("impact_list_artifacts", undefined);
    if (!Array.isArray(inventory?.artifacts) || !Array.isArray(inventory.eval_runs) || !Array.isArray(inventory.comparisons)) {
      throw mapDesktopIpcError({ code: "DF627" });
    }
    return inventory;
  },
  impactImportArtifact: (payload: CommandPayloads["impact_import_artifact"]) =>
    call<"impact_import_artifact", { artifact: ImpactArtifact }>("impact_import_artifact", payload),
  impactXray: (payload: CommandPayloads["impact_xray"]) =>
    call<"impact_xray", ImpactXrayResult>("impact_xray", payload),
  impactIngestEval: (payload: CommandPayloads["impact_ingest_eval"]) =>
    call<"impact_ingest_eval", { eval_run: ImpactEvalRun; sample_count: number }>("impact_ingest_eval", payload),
  impactCompare: (payload: CommandPayloads["impact_compare"]) =>
    call<"impact_compare", ImpactComparison>("impact_compare", payload),
  impactGate: (payload: CommandPayloads["impact_gate"]) =>
    call<"impact_gate", ImpactGateResult>("impact_gate", payload),
  impactExportReport: (payload: CommandPayloads["impact_export_report"]) =>
    call<"impact_export_report", ImpactReportResult>("impact_export_report", payload),
  impactLoraSweep: (payload: CommandPayloads["impact_lora_sweep"]) =>
    call<"impact_lora_sweep", ImpactSweepResult>("impact_lora_sweep", payload),
  initializeBackend: () => call<"initialize_backend", BackendStatus>("initialize_backend", undefined),
  backendStatus: () => call<"backend_status", BackendStatus>("backend_status", undefined),
  healthPing: () => call<"health_ping", BackendHealth>("health_ping", undefined),
  workspaceCheck: () => call<"workspace_check", WorkspaceResult>("workspace_check", undefined),
  selectWorkspace: () => call<"workspace_select", WorkspaceResult>("workspace_select", undefined),
  workspaceRecent: () => call<"workspace_recent", RecentWorkspacesResult>("workspace_recent", undefined),
  workspaceSelectRecent: (id: string) => call<"workspace_select_recent", WorkspaceResult>("workspace_select_recent", { id }),
  initializeWorkspace: () => call<"workspace_init", WorkspaceResult>("workspace_init", undefined),
  clearWorkspace: () => call<"workspace_clear", WorkspaceResult>("workspace_clear", undefined),
  projectLibraryList: () => call<"project_library_list", ProjectLibraryResult>("project_library_list", undefined),
  projectLibraryOpen: (id: string) => call<"project_library_open", WorkspaceResult>("project_library_open", { id }),
  projectLibraryCreate: (name: string, useDefaultLocation = true) =>
    call<"project_library_create", WorkspaceResult>("project_library_create", { name, useDefaultLocation }),
  projectLibraryRename: (id: string, displayName: string) =>
    call<"project_library_rename", ProjectLibraryItem>("project_library_rename", { id, displayName }),
  projectLibraryReconnect: (id: string) =>
    call<"project_library_reconnect", WorkspaceResult>("project_library_reconnect", { id }),
  projectLibraryRemove: (id: string) =>
    call<"project_library_remove", ProjectLibraryResult>("project_library_remove", { id }),
  selectSourceFile: () => call<"source_select_file", SelectedFile | null>("source_select_file", undefined),
  acceptDroppedSource: () => call<"source_accept_dropped", SelectedFile | null>("source_accept_dropped", undefined),
  listProfiles: () => call<"profile_list", { profiles: ProfileCapability[] }>("profile_list", undefined),
  listProfilesForSuffix: (suffix: string) => call<"profile_list_for_suffix", { profiles: ProfileCapability[] }>("profile_list_for_suffix", { suffix }),
  inspectUrl: (url: string) => call<"source_url_inspect", UrlInspection>("source_url_inspect", { url }),
  ingestUrl: (url: string) => call<"source_url_ingest", SourceIngestResult>("source_url_ingest", { url }),
  ingestSelectedFile: () => call<"source_ingest_file", SourceIngestResult>("source_ingest_file", undefined),
  submitJob: (materializationId: string, profile: string) => call<"job_submit", JobSubmission>("job_submit", { materializationId, profile }),
  listRecentJobs: () => call<"job_list_recent", { jobs: JobDetail[] }>("job_list_recent", undefined),
  jobStatus: (jobId: string) => call<"job_status", JobDetail>("job_status", { jobId }),
  cancelJob: (jobId: string) => call<"job_cancel", JobDetail>("job_cancel", { jobId }),
  resumeJob: (jobId: string) => call<"job_resume", JobDetail>("job_resume", { jobId }),
  retryJob: (jobId: string) => call<"job_retry", JobDetail>("job_retry", { jobId }),
  listDatasets: (limit = "20", cursor = "") => call<"dataset_list", DatasetListResult>("dataset_list", { limit, cursor }),
  searchDatasetNames: (query: string, limit = "20", cursor = "") => call<"dataset_search_names", DatasetListResult>("dataset_search_names", { query, limit, cursor }),
  getDataset: (manifestArtifactId: string) => call<"dataset_get", DatasetDetail>("dataset_get", { manifestArtifactId }),
  renameDataset: (manifestArtifactId: string, displayName: string) => call<"dataset_rename", DatasetDetail>("dataset_rename", { manifestArtifactId, displayName }),
  datasetPage: (manifestArtifactId: string, split: DatasetPage["split"], cursor = "") => call<"dataset_page", DatasetPage>("dataset_page", { manifestArtifactId, split, limit: "50", cursor }),
  listReviews: (stateFilter = "OPEN", limit = "20", cursor = "") => call<"review_list", ReviewListResult>("review_list", { stateFilter, limit, cursor }),
  getReview: (reviewId: string) => call<"review_get", ReviewDetail>("review_get", { reviewId }),
  acceptReview: (reviewId: string, expectedVersion: number) => call<"review_accept", ReviewDetail>("review_accept", { reviewId, expectedVersion: String(expectedVersion) }),
  rejectReview: (reviewId: string, expectedVersion: number, reasonCode: string) => call<"review_reject", ReviewDetail>("review_reject", { reviewId, expectedVersion: String(expectedVersion), reasonCode }),
  editReview: (reviewId: string, expectedVersion: number, input: string) => call<"review_edit", ReviewDetail>("review_edit", { reviewId, expectedVersion: String(expectedVersion), input }),
  searchCorpus: (manifestArtifactId: string, manifestContentHash: string, query: string, cursor = "") => call<"search_query", SearchResponse>("search_query", { manifestArtifactId, manifestContentHash, query, limit: "20", cursor }),
  selectExportDestination: () => call<"export_pick_destination", ExportDestination>("export_pick_destination", undefined),
  prepareExport: (manifestArtifactId: string, manifestContentHash: string) => call<"export_prepare", ExportPreparation>("export_prepare", { manifestArtifactId, manifestContentHash }),
  runExport: (manifestArtifactId: string, manifestContentHash: string) => call<"export_run", ExportResult>("export_run", { manifestArtifactId, manifestContentHash }),
  diagnosticsPreflight: () => call<"diagnostics_preflight", DiagnosticsPreflightResult>("diagnostics_preflight", undefined),
  diagnosticsMicTest: () => call<"diagnostics_mic_test", DiagnosticsMicTestResult>("diagnostics_mic_test", undefined),
  mcpSetupStatus: () => call<"mcp_setup_status", McpSetupStatus>("mcp_setup_status", undefined),
  mcpSetupInstall: (client = "all") => call<"mcp_setup_install", McpInstallReport>("mcp_setup_install", { client }),
  diagnosticStatus: () => call<"diagnostics_status", DiagnosticReportResult>("diagnostics_status", undefined),
  diagnosticDoctor: () => call<"diagnostics_doctor", DiagnosticDoctorResult>("diagnostics_doctor", undefined),
  diagnosticVerify: (kind: "run" | "artifact", identifier: string) => call<"diagnostics_verify", DiagnosticReportResult>("diagnostics_verify", { kind, identifier }),
  diagnosticFixSafe: (expectedCount: number) => call<"diagnostics_fix_safe", DiagnosticFixResult>("diagnostics_fix_safe", { confirmation: "REVALIDATE_STALE_CACHE_MAPPINGS", expectedCount: String(expectedCount) }),
  listPlugins: () => call<"plugin_list", PluginManagerResult>("plugin_list", undefined),
  invokePlugin: (pluginId: string, payload: Record<string, unknown>) => call<"plugin_invoke", Record<string, unknown>>("plugin_invoke", { pluginId, payload }),
  setDeveloperMode: (enabled: boolean) => call<"plugin_developer_mode_set", { developer_mode: boolean }>("plugin_developer_mode_set", { enabled }),
  inspectPluginRepository: (repositoryUrl: string) => call<"plugin_repository_inspect", PluginInspection>("plugin_repository_inspect", { repositoryUrl }),
  installPluginRepository: (inspection: PluginInspection) => call<"plugin_repository_install", PluginInstallOperation>("plugin_repository_install", {
    repositoryUrl: inspection.repository_url ?? "",
    revision: inspection.revision ?? "",
    manifestSha256: inspection.manifest_sha256 ?? "",
    treeSha256: inspection.tree_sha256 ?? "",
  }),
  pluginInstallStatus: (installId: string) => call<"plugin_install_status", PluginInstallOperation>("plugin_install_status", { installId }),
  installCapability: (capability: "documents" | "asr", networkConsent: boolean) => call<"plugin_capability_install", PluginInstallOperation>("plugin_capability_install", { capability, networkConsent }),
  selectCapabilityPath: (key: "docling_artifacts" | "asr_model") => call<"capability_select_path", { selected?: boolean; capabilities?: CapabilityStatus[] }>("capability_select_path", { key }),
  trustPluginRevision: (pluginId: string, repositoryUrl: string, revision: string) => call<"plugin_trust_revision", { plugin: PluginView }>("plugin_trust_revision", { pluginId, repositoryUrl, revision }),
  setPluginEnabled: (pluginId: string, enabled: boolean) => call<"plugin_set_enabled", { plugin: PluginView }>("plugin_set_enabled", { pluginId, enabled }),
  removePlugin: (pluginId: string) => call<"plugin_remove", { plugins: PluginView[] }>("plugin_remove", { pluginId }),
  studioOverview: async () => {
    const raw = await call<"studio_overview", StudioOverview>("studio_overview", undefined);
    return {
      ...raw,
      datasets: Array.isArray(raw.datasets) ? raw.datasets.map(normalizeDatasetSummary) : [],
    };
  },
  studioColabStatus: () => call<"studio_colab_status", StudioColabStatus>("studio_colab_status", undefined),
  studioColabConfigure: (
    clientId: string,
    defaultSpec: string,
    executionMode: StudioExecutionMode,
    allowGpuFallback?: boolean,
    localPython?: string,
    localDevice?: StudioLocalDevicePreference,
    idleTimeoutMinutes?: number,
    colabGpuFallbackOrder?: string[],
  ) => {
    const payload: CommandPayloads["studio_colab_configure"] = {
      clientId,
      defaultSpec,
      executionMode,
      ...(allowGpuFallback !== undefined ? { allowGpuFallback } : {}),
      ...(localPython !== undefined ? { localPython } : {}),
      ...(localDevice !== undefined ? { localDevice } : {}),
      ...(idleTimeoutMinutes !== undefined ? { idleTimeoutMinutes } : {}),
      ...(colabGpuFallbackOrder !== undefined ? { colabGpuFallbackOrder } : {}),
    };
    return call<"studio_colab_configure", StudioColabStatus>("studio_colab_configure", payload);
  },
  studioColabLogin: (clientId: string, pickClientFile: boolean) =>
    call<"studio_colab_login", StudioColabStatus | null>("studio_colab_login", { clientId, pickClientFile }),
  studioColabSpecs: () => call<"studio_colab_specs", { specs: StudioColabSpec[]; source: string; warning?: string }>("studio_colab_specs", undefined),
  studioColabExecCell: (payload: CommandPayloads["studio_colab_exec_cell"]) =>
    call<"studio_colab_exec_cell", StudioColabExecCellResult>("studio_colab_exec_cell", payload),
  studioColabDisconnect: (suppressErrors = true) =>
    call<"studio_colab_disconnect", StudioColabDisconnectResult>("studio_colab_disconnect", { suppressErrors }),
  studioNotebookExport: (payload: CommandPayloads["studio_notebook_export"]) =>
    call<"studio_notebook_export", StudioNotebookExportResult>("studio_notebook_export", payload),
  studioLocalProbe: (pythonExecutable?: string) =>
    call<"studio_local_probe", StudioLocalProbeResult>(
      "studio_local_probe",
      pythonExecutable ? { pythonExecutable } : {},
    ),
  studioImportPairsFile: () =>
    call<"studio_import_pairs_file", StudioSftImportResult | null>("studio_import_pairs_file", undefined),
  importDroppedPairs: () =>
    call<"studio_import_dropped_pairs", StudioSftImportResult | null>("studio_import_dropped_pairs", undefined),
  acceptDroppedWeights: () =>
    call<"studio_accept_dropped_weights", DroppedWeightsResult | null>("studio_accept_dropped_weights", undefined),
  studioPairsList: (traitName = "") => call<"studio_pairs_list", { pairs: StudioPair[]; traits: string[]; total: number }>("studio_pairs_list", { traitName }),
  studioPairsAdd: (traitName: string, prompt: string, positiveResponse: string, negativeResponse: string) =>
    call<"studio_pairs_add", { pair: StudioPair; created: boolean }>("studio_pairs_add", { traitName, prompt, positiveResponse, negativeResponse }),
  studioPairsDelete: (pairId: string) => call<"studio_pairs_delete", { pair_id: string; deleted: boolean }>("studio_pairs_delete", { pairId }),
  studioPairsFromDataset: (manifestArtifactId: string, traitName: string) =>
    call<"studio_pairs_from_dataset", { imported_count: number; duplicate_count: number; pairs: StudioPair[] }>("studio_pairs_from_dataset", { manifestArtifactId, traitName }),
  studioPairsExportPreference: (payload: CommandPayloads["studio_pairs_export_preference"] = {}) =>
    call<"studio_pairs_export_preference", StudioPreferenceExportResult>("studio_pairs_export_preference", payload),
  studioEvalDiffRuns: (payload: CommandPayloads["studio_eval_diff_runs"]) =>
    call<"studio_eval_diff_runs", ExperimentDiffResult>("studio_eval_diff_runs", payload),
  studioEvalRunRubric: (payload: CommandPayloads["studio_eval_run_rubric"]) =>
    call<"studio_eval_run_rubric", EvalSuiteResult>("studio_eval_run_rubric", payload),
  studioEvalResultsList: (payload: CommandPayloads["studio_eval_results_list"] = {}) =>
    call<"studio_eval_results_list", EvalResultsList>("studio_eval_results_list", payload),
  studioFinetuneLaunch: (payload: CommandPayloads["studio_finetune_launch"]) =>
    call<"studio_finetune_launch", { run: StudioRun; requires_oauth_for_live_api: boolean }>("studio_finetune_launch", payload),
  studioEstimateVram: (payload: VramEstimatePayload) =>
    call<"studio_estimate_vram", VramEstimateResult>("studio_estimate_vram", payload),
  studioExportTrainingPreset: (payload: CommandPayloads["studio_export_training_preset"]) =>
    call<"studio_export_training_preset", TrainingPresetExportResult>("studio_export_training_preset", payload),
  studioImportTrainingPreset: (payload: CommandPayloads["studio_import_training_preset"]) =>
    call<"studio_import_training_preset", TrainingPresetImportResult>("studio_import_training_preset", payload),
  studioBundlesList: (payload: CommandPayloads["studio_bundles_list"] = {}) =>
    call<"studio_bundles_list", { bundles: StudioBundleSummary[]; count: number }>("studio_bundles_list", payload),
  studioBundlesGet: (payload: CommandPayloads["studio_bundles_get"]) =>
    call<"studio_bundles_get", StudioBundleGetResult>("studio_bundles_get", payload),
  studioBundlesRegisterAsset: (payload: CommandPayloads["studio_bundles_register_asset"]) =>
    call<"studio_bundles_register_asset", { asset: StudioRegisteredAsset }>("studio_bundles_register_asset", payload),
  studioBundlesBuild: (payload: CommandPayloads["studio_bundles_build"]) =>
    call<"studio_bundles_build", { bundle: StudioBundleManifest }>("studio_bundles_build", payload),
  studioVlmFinetuneLaunch: (payload: VlmFinetuneLaunchPayload) =>
    call<"studio_vlm_finetune_launch", {
      run: StudioRun;
      bundle: StudioBundleManifest;
      plan_digest: string;
      effective_settings_digest?: string;
      requires_oauth_for_live_api: boolean;
    }>("studio_vlm_finetune_launch", payload),
  studioWhisperFinetuneLaunch: (payload: WhisperFinetuneLaunchPayload) =>
    call<"studio_whisper_finetune_launch", { run: StudioRun }>("studio_whisper_finetune_launch", payload),
  studioSteeringExtract: (payload: CommandPayloads["studio_steering_extract"]) =>
    call<"studio_steering_extract", { vector: StudioVector; run: StudioRun; requires_oauth_for_live_api: boolean }>("studio_steering_extract", payload),
  studioSteeringCompare: (payload: CommandPayloads["studio_steering_compare"]) =>
    call<"studio_steering_compare", { comparison: StudioComparison; run: StudioRun; requires_oauth_for_live_api: boolean }>("studio_steering_compare", payload),
  studioAdapterCompare: (payload: CommandPayloads["studio_adapter_compare"]) =>
    call<"studio_adapter_compare", { comparison: StudioAdapterComparison; run: StudioRun; requires_oauth_for_live_api: boolean }>("studio_adapter_compare", payload),
  studioModelExport: (payload: CommandPayloads["studio_model_export"]) =>
    call<"studio_model_export", StudioModelExportResult>("studio_model_export", payload),
  studioWeightsInspect: (payload: CommandPayloads["studio_weights_inspect"]) =>
    call<"studio_weights_inspect", StudioWeightsInspectResult>("studio_weights_inspect", payload),
  studioWeightsEdit: (payload: CommandPayloads["studio_weights_edit"]) =>
    call<"studio_weights_edit", WeightEditResult>("studio_weights_edit", payload),
  studioWeightsStreamBake: (payload: CommandPayloads["studio_weights_stream_bake"]) =>
    call<"studio_weights_stream_bake", StudioStreamBakeResult>("studio_weights_stream_bake", payload),
  studioVectorInspect: (vectorId: string) =>
    call<"studio_vector_inspect", VectorInspectionResult>("studio_vector_inspect", { vectorId }),
  studioVectorEdit: (payload: CommandPayloads["studio_vector_edit"]) =>
    call<"studio_vector_edit", VectorEditResult>("studio_vector_edit", payload),
  forkHistory: () => call<"studio_fork", ForkHistoryResult>("studio_fork", { request: { action: "history" } }),
  forkCapture: (input: ForkCapture) =>
    call<"studio_fork", {project_id: string; checkpoint_id: string}>(
      "studio_fork", {request: {...input, action: "capture"}}),
  forkTrain: (input: ForkAction) =>
    call<"studio_fork", {project_id: string; run_id: string; checkpoint_id: string; first_restored_step: number}>(
      "studio_fork", {request: {...input, action: "train"}}),
  forkServe: (input: ForkAction) =>
    call<"studio_fork", {project_id: string; status: string; serving_checkpoint_id: string}>(
      "studio_fork", {request: {...input, action: "serve"}}),
  forkBranch: (input: ForkBranchRequest) =>
    call<"studio_fork", { branch_name: string; draft_checkpoint_id: string; fencing_token: number }>(
      "studio_fork", { request: { ...input, action: "branch" } },
    ),
  studioRunsList: () => call<"studio_runs_list", { runs: StudioRun[] }>("studio_runs_list", undefined),
  studioRunCancel: (runId: string) => call<"studio_run_cancel", StudioRunCancelResult>("studio_run_cancel", { runId }),
  hfModelTree: (payload: CommandPayloads["hf_model_tree"]) =>
    call<"hf_model_tree", StudioHfTreeResult>("hf_model_tree", payload),
  localRuntimeControl: (action: "status" | "start" | "stop") =>
    call<"local_runtime_control", LocalRuntimeStatus>("local_runtime_control", { action }),
  modelStoreGetConfig: () =>
    call<"model_store_get_config", ModelStoreConfig>("model_store_get_config", {}),
  modelStoreSetDir: (directory: string | null) =>
    call<"model_store_set_dir", ModelStoreConfig>("model_store_set_dir", { directory }),
  listLocalModels: () =>
    call<"list_local_models", LocalModelList>("list_local_models", {}),
  scanExternalModels: (folders?: string[]) =>
    call<"scan_external_models", ModelScanResult>("scan_external_models", folders ? { folders } : {}),
  registerExternalModelPath: (path: string) =>
    call<"register_external_model_path", RegistrationResult>("register_external_model_path", { path }),
  unregisterExternalModelPath: (path: string) =>
    call<"unregister_external_model_path", RegistrationResult>("unregister_external_model_path", { path }),
  localServeStatus: () =>
    call<"local_serve_status", LocalServeStatusSnapshot>("local_serve_status", undefined),
  localServeLoad: (snapshotId: string, ctxTokens?: number) =>
    call<"local_serve_load", LocalServeStatusSnapshot>(
      "local_serve_load",
      ctxTokens !== undefined ? { snapshotId, ctxTokens } : { snapshotId },
    ),
  localServeUnload: () =>
    call<"local_serve_unload", LocalServeUnloadReceipt>("local_serve_unload", undefined),
  localServeChatSend: async (
    payload: { ownerEpoch: number; snapshotId: string; prompt: string; attemptId: number },
    onEvent: (event: LocalServeChatStreamEvent) => void,
  ): Promise<LocalServeChatTurnOutcome> => {
    try {
      const channel = new Channel<LocalServeChatStreamEvent>();
      channel.onmessage = onEvent;
      return await invoke<LocalServeChatTurnOutcome>("local_serve_chat_send", {
        ...payload,
        onEvent: channel,
      });
    } catch (error) {
      throw mapDesktopIpcError(error, false);
    }
  },
  localServeChatCancel: (ownerEpoch: number, attemptId: number) =>
    call<"local_serve_chat_cancel", LocalServeCancelReceipt>(
      "local_serve_chat_cancel",
      { ownerEpoch, attemptId },
    ),
  localServeHttpStart: (ownerEpoch?: number) =>
    call<"local_serve_http_start", LocalServeListenerSnapshot>(
      "local_serve_http_start",
      ownerEpoch !== undefined ? { ownerEpoch } : {},
    ),
  localServeHttpStop: (ownerEpoch: number, listenerEpoch?: number) =>
    call<"local_serve_http_stop", LocalServeHttpStopReceipt>(
      "local_serve_http_stop",
      listenerEpoch !== undefined ? { ownerEpoch, listenerEpoch } : { ownerEpoch },
    ),
  localServeCopyProfile: (ownerEpoch?: number, label?: string) =>
    call<"local_serve_copy_profile", LocalServeCopyProfileReceipt>(
      "local_serve_copy_profile",
      {
        ...(ownerEpoch !== undefined ? { ownerEpoch } : {}),
        ...(label !== undefined ? { label } : {}),
      },
    ),
  localServeRevokeProfile: (profileId?: string) =>
    call<"local_serve_revoke_profile", LocalServeRevokeProfileReceipt>(
      "local_serve_revoke_profile",
      profileId !== undefined ? { profileId } : {},
    ),
  localServeProbeTools: (ownerEpoch?: number) =>
    call<"local_serve_probe_tools", LocalServeToolProbeResult>(
      "local_serve_probe_tools",
      ownerEpoch !== undefined ? { ownerEpoch } : {},
    ),
  localServeQuit: () =>
    call<"local_serve_quit", LocalServeQuitReceipt>("local_serve_quit", undefined),
  hfImportGguf: () => call<"hf_import_gguf", { ok: true; reused: boolean } | null>("hf_import_gguf", undefined),
  hfDownloadsList: (verifyGguf?: string) => call<"hf_downloads_list", StudioHfDownloadsResult>(
    "hf_downloads_list", verifyGguf ? { verifyGguf } : undefined,
  ),
  hfDownloadCancel: (payload: CommandPayloads["hf_download_cancel"]) =>
    call<"hf_download_cancel", { ok: boolean; download: StudioHfDownload }>("hf_download_cancel", payload),
  studioHfStatus: (verify = false) =>
    call<"studio_hf_status", StudioHfStatus>("studio_hf_status", { verify }),
  studioHfAuth: (action: "set" | "clear" | "verify", token?: string) =>
    call<"studio_hf_auth", StudioHfStatus>("studio_hf_auth", {
      action,
      ...(token !== undefined ? { token } : {}),
    }),
  studioHfSearch: (payload: CommandPayloads["studio_hf_search"]) =>
    call<"studio_hf_search", StudioHfSearchResult>("studio_hf_search", payload),
  studioHfPull: (payload: CommandPayloads["studio_hf_pull"]) =>
    call<"studio_hf_pull", StudioHfPullResult>("studio_hf_pull", payload),
  studioHfPush: (payload: CommandPayloads["studio_hf_push"]) => {
    if (payload.confirmation !== "PUSH_HUGGINGFACE_HUB") {
      return Promise.reject(new DesktopIpcError({ code: "DF601", severity: "ERROR", summary: summaries.DF601 }));
    }
    return call<"studio_hf_push", StudioHfPushResult>("studio_hf_push", payload);
  },
  studioSshConfigure: (payload: CommandPayloads["studio_ssh_configure"]) =>
    call<"studio_ssh_configure", StudioColabStatus>("studio_ssh_configure", payload),
  studioSshProbe: (hostId?: string) =>
    call<"studio_ssh_probe", StudioSshProbeResult>("studio_ssh_probe", hostId ? { hostId } : {}),
  studioKaggleConfigure: (payload: CommandPayloads["studio_kaggle_configure"]) =>
    call<"studio_kaggle_configure", StudioColabStatus>("studio_kaggle_configure", payload),
  studioKaggleProbe: () =>
    call<"studio_kaggle_probe", StudioKaggleProbeResult>("studio_kaggle_probe", undefined),
  studioKagglePollRun: (runId: string) =>
    call<"studio_kaggle_poll_run", StudioKagglePollResult>("studio_kaggle_poll_run", { runId }),
  studioKaggleReattachRun: (runId: string) =>
    call<"studio_kaggle_reattach_run", Record<string, unknown>>("studio_kaggle_reattach_run", { runId }),
  labsList: () =>
    call<"sidecar_labs_pro_rpc", { count: number; modules: Array<{ id: string; name: string; name_vi: string; category: string; description: string; description_vi: string; param_hint: string; actions: string[]; mcp_tool: string; mcp_action: string; available: boolean }> }>("sidecar_labs_pro_rpc", { method: "labs.list" }),
  labsInvoke: (module: string, action = "inspect", params: Record<string, unknown> = {}) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "labs.invoke", payload: { module, action, params } }),
  proMultiworkerStatus: (workerId?: string) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "pro.multiworker.status", payload: workerId ? { worker_id: workerId } : {} }),
  proSandboxPolicyGet: () =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "pro.sandbox.policy_get" }),
  proSandboxAuditList: (limit = 20) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "pro.sandbox.audit_list", payload: { limit } }),
  proSandboxExec: (command: string, allowExec = false) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "pro.sandbox.exec", payload: { command, dry_run: !allowExec } }),
  benchmarkSettingsFinder: (payload: Record<string, unknown> = {}) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "benchmark.settings_finder", payload }),
  benchmarkQuantPlan: (payload: Record<string, unknown> = {}) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "benchmark.quant_plan", payload }),
  benchmarkMlxEval: (payload: Record<string, unknown> = {}) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "benchmark.mlx_eval", payload }),
  benchmarkMoeCacheEval: (payload: Record<string, unknown> = {}) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "benchmark.moe_cache_eval", payload }),
  benchmarkParetoEval: (payload: Record<string, unknown> = {}) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "benchmark.pareto_eval", payload }),
  benchmarkLoraMerge: (payload: Record<string, unknown> = {}) =>
    call<"sidecar_labs_pro_rpc", Record<string, unknown>>("sidecar_labs_pro_rpc", { method: "benchmark.lora_merge", payload }),
  secretsStatus: (slot?: string) =>
    call<"secrets_status", SecretsStatusResult>("secrets_status", slot ? { slot } : {}),
  secretsSet: (slot: string, value: string) =>
    call<"secrets_set", SecretsSetResult>("secrets_set", { slot, value }),
  secretsDelete: (slot: string) =>
    call<"secrets_delete", SecretsDeleteResult>("secrets_delete", { slot }),
  appUpdateCheck: () => call<"app_update_check", AppUpdateInfo>("app_update_check", undefined),
  appUpdateInstall: () => call<"app_update_install", AppUpdateInstallResult>("app_update_install", undefined),
  appRelaunch: () => call<"app_relaunch", void>("app_relaunch", undefined),
  liveIpcStatus: () => call<"live_ipc_status", LiveIpcStatus>("live_ipc_status", undefined),
  liveReportUiState: (activeRoute: string, splitRoute: string | null, autoFollow: boolean) =>
    call<"live_report_ui_state", LiveIpcStatus>("live_report_ui_state", { activeRoute, splitRoute, autoFollow }),
  liveSetAutoFollow: (enabled: boolean) =>
    call<"live_set_auto_follow", LiveIpcStatus>("live_set_auto_follow", { enabled }),
  cliInstallStatus: () => call<"cli_install_status", CliInstallStatus>("cli_install_status", undefined),
  cliInstallLink: (dir?: string) => call<"cli_install_link", CliInstallStatus>("cli_install_link", dir ? { dir } : {}),
  cliRunCommand: async (
    command: string,
    mode: "single" | "batch" = "single",
    follow = true,
  ): Promise<CliCommandRunResult> => {
    try {
      return await invoke<CliCommandRunResult>("cli_run_command", { command, mode, follow });
    } catch (error) {
      const msg =
        typeof error === "string"
          ? error
          : error instanceof Error
            ? error.message
            : typeof error === "object" && error !== null && "summary" in error
              ? String((error as { summary?: unknown }).summary ?? "CLI command failed")
              : "CLI execution requires the DataForge Desktop runtime.";
      return {
        ok: false,
        command,
        exitCode: 1,
        mode,
        method: "cli",
        durationMs: 0,
        output: msg,
        data: null,
      };
    }
  },
  shutdownBackend: () => call<"shutdown_backend", void>("shutdown_backend", undefined),
};

export type ResearchRule = "highest_score" | "complementarity" | "uniform";
export type ResearchExample = "m2n2" | "no-code";
export type ResearchQuestion = Record<"A" | "B" | "C" | "D", boolean> & {
  question: string; contributors: string[];
};
export type ResearchRun = {
  branch_id: string;
  stale: boolean;
  result: {
    rule: ResearchRule;
    selected_candidate: string | null;
    probabilities: Record<"B" | "C" | "D", number>;
    per_question: ResearchQuestion[];
  };
};
export type ResearchProjectSummary = {
  id: string;
  title: string;
  executable: boolean;
  draft_status?: string | null;
  source_type?: string | null;
  revision: number;
};
export type ResearchSkippedFile = {
  path: string;
  reason: string;
};
export type ResearchFindings = {
  math_fidelity?: string;
  pdf_extraction_status?: string;
  extractor?: string;
  extraction_hint?: string;
  raw_source_sha256?: string;
  extracted_text_sha256?: string;
  source_type?: string;
  directory_kind?: string | null;
  has_code?: boolean;
  missing_code?: boolean;
  paper_code_discrepancy?: boolean;
  unmatched_claims?: string[];
  security_flags?: string[];
  broken_links?: string[];
  missing_citations?: boolean;
  text_extracted?: boolean;
  multi_paper_detected?: boolean;
  skipped_files?: ResearchSkippedFile[];
  unreadable_files?: ResearchSkippedFile[];
  ingest_warnings?: string[];
  requires_agent_compile?: boolean;
  social_content_hint?: string;
};
export type ResearchSession = {
  session_id: string; agent_name?: string; status?: string; active?: boolean;
  project_id?: string | null; last_heartbeat?: number; stale?: boolean;
  current_action?: string | null; client_kind?: string; capabilities?: string[];
};
export type ResearchUiState = "UNVERIFIED" | "SPEC_LOCKED" | "VERIFIED" | "STALE_OR_FAILED";
export type ClaimFidelitySummary = {
  claim_id: string; ui_state: ResearchUiState; reason_code: string; sha256?: string;
};
export type SymbolBinding = {
  symbol: string; file_path: string; function_name: string; function_ast_hash?: string;
};
export type ClaimRecord = {
  claim_id: string; math_anchors?: unknown[]; symbol_bindings?: SymbolBinding[];
  hyperparameters?: unknown; assumptions?: unknown; metric_contract?: unknown;
  discrepancies?: { entries: Array<{
    id: string; topic: string; paper_claim: string; repo_behavior: string; resolution: string;
  }> };
};
export type SimulationValue = string | boolean | number;
export type SimulationWidget = {
  type: "slider" | "select" | "toggle" | "number" | "table" | "bar_chart" | "line_chart" | "symbol_table" | "prediction_card";
  id?: string; key?: string; param?: string; label?: string; min?: number; max?: number; step?: number;
  options?: string[]; default?: SimulationValue; value?: SimulationValue;
  rows?: Record<string, SimulationValue>[]; data?: number[];
};
export type SimulationSpec = {
  algorithm_id?: string;
  origin: "paper_method" | "simplified_illustration" | "user_variant";
  widgets: Array<SimulationWidget | SimulationWidget["type"] |
    (Omit<SimulationWidget, "type"> & { widget?: SimulationWidget["type"]; kind?: SimulationWidget["type"] })>;
  symbol_bindings?: SymbolBinding[];
  symbol_code_map?: Record<string, string | Partial<SymbolBinding>>;
  prediction_prompt?: string | null;
};
export type SimulationResult = {
  simulation_spec?: SimulationSpec; outputs?: Record<string, unknown>;
  tables?: Record<string, SimulationValue>[][];
  chart_series?: { labels: string[]; values: number[] }[];
  origin?: SimulationSpec["origin"]; symbol_code_map?: SimulationSpec["symbol_code_map"];
  prediction?: { prompt: string; answer: string | null; matches: boolean | null };
};
export type ResearchRevision = { revision: number; target?: string; summary?: string };
export type ResearchProject = {
  revision_log?: { revision: number; payload: { target?: string; summary?: string; note?: string } }[];
  simulation_spec?: SimulationSpec;
  revision_history?: ResearchRevision[];
  id: string;
  revision: number;
  map: {
    schema_version?: string;
    profile?: string;
    title?: string;
    executable: boolean;
    draft_status?: string | null;
    findings?: ResearchFindings;
    fidelity_refs?: ClaimFidelitySummary[];
    simulation_spec?: SimulationSpec;
    revision_history?: ResearchRevision[];
    sources: { title: string; url: string; section: string; equation: string; code_ref: string; notes: string }[];
  };
  branches: Record<string, {
    id: string; name: string; parent_branch_id: string | null; parameters: { rule?: ResearchRule };
  }>;
  runs: ResearchRun[];
};
export type ResearchBatchAttachment = {
  kind: "pdf" | "code_repo" | "appendix" | "note" | "other";
  ref: string;
  sha256?: string | null;
  status: string;
  error?: string | null;
};
export type ResearchBatchItem = {
  item_id: string;
  paper_id: string;
  source_kind: "local_file" | "local_repo" | "url" | "note";
  source_ref: string;
  display_name: string;
  title?: string | null;
  content_sha256?: string | null;
  version: number;
  attachments: ResearchBatchAttachment[];
  group_status: "standalone" | "grouped" | "needs_review";
  group_note?: string | null;
  status: "ingested" | "pending_fetch" | "unreadable" | "corrupt" | "duplicate" | "skipped" | "failed";
  duplicate_of?: string | null;
  text_extracted: boolean;
  warnings: string[];
  error?: string | null;
};
export type ResearchBatchSummaryCounts = {
  total: number;
  ingested: number;
  pending_fetch: number;
  duplicate: number;
  unreadable: number;
  corrupt: number;
  skipped: number;
  failed: number;
  needs_review: number;
};
export type ResearchBatch = {
  schema_version: string;
  project_id: string;
  dataforge_project_id?: string | null;
  revision: number;
  updated_at: string;
  items: ResearchBatchItem[];
  summary: ResearchBatchSummaryCounts;
};
export type ResearchBatchSummary = {
  project_id: string;
  dataforge_project_id?: string | null;
  revision: number;
  updated_at: string;
  summary: ResearchBatchSummaryCounts;
};
export type ResearchCompatVerdict =
  | "compatible"
  | "compatible_sequential"
  | "uncertain"
  | "incompatible"
  | "resource_exceeded"
  | "not_applicable"
  | "duplicate_method"
  | "stale";
export type ResearchCompatGroup = {
  group_id: string;
  methods: string[];
  verdict: ResearchCompatVerdict;
  recommended_order: string[];
  minimal_failing_subset: string[];
  reasons: { kind: string; members: string[]; message: string; missing_components?: string[]; region?: string; step?: string; rule?: string }[];
  uncertain_notes: { kind: string; members: string[]; message: string }[];
  sequential_hints: { region: string; order: string[]; steps: string[]; message: string }[];
  generated_rules: { rule_id: string; expr: string; region: string; step: string; members: string[]; provenance: string }[];
  resources: { vram_gb: number; ram_gb: number; disk_gb: number; estimated_minutes: number; missing_fields: string[]; measurement_status: string };
  priority_score: number;
  stale: boolean;
};
export type ResearchCompatConstraints = {
  goal_tags: string[];
  vram_budget_gb: number | null;
  ram_budget_gb: number | null;
  disk_budget_gb: number | null;
  time_budget_minutes: number | null;
  target_architecture_components: string[];
  user_rules: { expr: string; rationale?: string }[];
  max_groups: number;
  max_subset_size: number;
};
export type ResearchCompatPlan = {
  schema_version: string;
  project_id: string;
  revision: number;
  updated_at: string;
  constraints: ResearchCompatConstraints;
  methods: { method_id: string; item_id: string; paper_id: string; purpose: string; provenance: string; stale: boolean; invalidated_reason?: string | null }[];
  groups: ResearchCompatGroup[];
  not_evaluated_groups: { methods: string[]; reason: string }[];
  summary: Record<string, number>;
};
export type ResearchAutonomyPolicy = {
  schema?: string;
  policy_id?: string | null;
  mode: "manual" | "sandbox_auto";
  granted_by?: string | null;
  granted_at?: string | null;
  allow_network?: boolean;
  max_timeout_s?: number;
  max_output_bytes?: number;
  allowed_project_ids?: string[] | null;
  active?: boolean;
  signature_valid?: boolean;
  reason_code?: string;
};
export type ResearchRequest =
  | { action: "batch_list" }
  | { action: "batch_get" }
  | { action: "batch_ingest"; payload: { sources: unknown[]; dataforge_project_id?: string }; expected_revision?: number }
  | { action: "batch_retry"; item_id: string; source?: string; expected_revision?: number }
  | { action: "batch_attach"; item_id: string; attachment: { kind: string; ref: string }; expected_revision?: number }
  | { action: "research_tool" | "research_review"; payload: Record<string, unknown> }
  | { action: "compat_get" }
  | { action: "compat_analyze"; payload: { methods: unknown[]; constraints?: Partial<ResearchCompatConstraints> }; expected_revision?: number }
  | { action: "compat_constraints"; payload: Partial<ResearchCompatConstraints> | { constraints: Partial<ResearchCompatConstraints> }; expected_revision?: number }
  | { action: "sessions" }
  | { action: "session_heartbeat"; session_id: string; status?: string; current_action?: string }
  | { action: "revision_propose"; expected_revision: number; payload: { target: string; note: string } }
  | { action: "skill_export"; out_dir: string; overwrite?: boolean }
  | { action: "autonomy_get" }
  | { action: "autonomy_set"; mode: "manual" | "sandbox_auto"; actor: string; max_timeout_s?: number }
  | { action: "simulate"; algorithm_id?: string; params?: Record<string, SimulationValue> }
  | { action: "oracle_verify"; suite?: string }
  | { action: "fidelity_get"; claim_id?: string }
  | { action: "discrepancy_resolve"; claim_id: string; discrepancy_id: string; resolution: "paper_literal" | "repo_canonical"; rationale?: string }
  | { action: "upgrade_v2"; profile?: string }
  | { action: "compile_get"; artifact_id?: string }
  | { action: "approve_bundle"; artifact_id: string; bundle_sha256: string; actor: string }
  | { action: "verify_run"; artifact_id: string }
  | { action: "smoke_check"; payload: Record<string, unknown> }
  | { action: "hypothesis_add"; payload: Record<string, unknown> }
  | { action: "negative_result_add"; payload: Record<string, unknown> }
  | { action: "negative_result_list" }
  | { action: "eval_compare"; payload: Record<string, unknown> }
  | { action: "studio_handoff"; branch: string; target: "local_mps" | "local_ssh" | "colab" | "kaggle"; smoke_report: Record<string, unknown>; merge_method?: string }
  | { action: "formal_status" }
  | { action: "formal_verify"; engine: "sympy" | "z3" | "lean4"; opt_in: boolean; payload: Record<string, unknown> }
  | { action: "proof_list" }
  | { action: "list" }
  | { action: "inspect" }
  | { action: "init"; example: ResearchExample }
  | { action: "ingest"; source: string; title?: string; text?: string }
  | { action: "branch"; parent: string; id: string; name: string; rule: ResearchRule; revision: number }
  | { action: "run"; branch: string; key: string; revision: number };
