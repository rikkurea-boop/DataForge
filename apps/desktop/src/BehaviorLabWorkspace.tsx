import { useCallback, useContext, useEffect, useState } from "react";
import { BehaviorLabPanel, StudioNavigation, type BehaviorLabPanelProps } from "./BehaviorLabPanel";
import { consumeBehaviorFlag, usePendingBehaviorFlag } from "./behaviorFlagStore";
import {
  desktopIpc,
  type BehaviorCaseRecord,
  type BehaviorReplayDiff,
  type BehaviorReplayResult,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import type { WorkspaceResult } from "./desktopIpc";
import { pushToast } from "./workbenchBus";

export interface BehaviorLabWorkspaceProps {
  workspace?: WorkspaceResult;
  clearNonce?: number;
}

type Split = "train" | "holdout";
type PanelCase = BehaviorLabPanelProps["cases"][number];
type PanelDiff = NonNullable<BehaviorLabPanelProps["diffs"]>[number];

const copy = {
  en: {
    flaggedTitle: "Flagged response from Local Chat",
    flaggedTitleImpact: "Flagged regression from Forge Impact",
    flaggedTask: "Task",
    flaggedExpected: "Expected outcome",
    flaggedSha: "Model SHA-256",
    flaggedModel: "Model",
    flaggedContext: "Included prior turns",
    flaggedSave: "Save flagged failure",
    flaggedDismiss: "Dismiss",
    flaggedSplit: "Target split",
    train: "Training",
    holdout: "Holdout",
    exported: "Dataset exported",
    imported: "Transcript imported",
    handoffReady: "Approved set sent to Studio",
    handoffFailed: "Could not hand off dataset to Studio.",
    importFailed: "Could not import transcript.",
    importTooLarge: "Transcript file exceeds the 64 MiB limit.",
    noDevCases: "Add at least one training/dev case before running replay.",
    importEmpty: "No valid user/assistant pairs found in the selected file.",
  },
  vi: {
    flaggedTitle: "Phản hồi được gắn cờ từ Chat trên máy",
    flaggedTitleImpact: "Mẫu lỗi gửi lại từ Forge Impact",
    flaggedTask: "Nhiệm vụ",
    flaggedExpected: "Kết quả mong muốn",
    flaggedSha: "Mã băm mô hình",
    flaggedModel: "Mô hình",
    flaggedContext: "Số lượt hội thoại trước đi kèm",
    flaggedSave: "Lưu mẫu lỗi đã gắn cờ",
    flaggedDismiss: "Bỏ qua",
    flaggedSplit: "Tập mục tiêu",
    train: "Huấn luyện",
    holdout: "Kiểm tra riêng",
    exported: "Đã xuất bộ dữ liệu",
    imported: "Đã nhập hội thoại",
    handoffReady: "Đã đưa bộ đã duyệt vào Studio",
    handoffFailed: "Không thể bàn giao bộ dữ liệu sang Studio.",
    importFailed: "Không thể nhập tệp hội thoại.",
    importTooLarge: "Tệp hội thoại vượt quá giới hạn 64 MiB.",
    noDevCases: "Cần ít nhất một mẫu huấn luyện/dev trước khi chạy thử lại.",
    importEmpty: "Không tìm thấy cặp câu hỏi/trả lời hợp lệ trong tệp đã chọn.",
  },
};

function toPanelCase(record: BehaviorCaseRecord): PanelCase {
  return {
    case_id: record.case_id,
    prompt: record.prompt,
    bad_output: record.bad_output,
    split: record.split,
    status: record.status,
    corrected_output: record.corrected_output ?? null,
    redaction_count: record.redaction_count ?? 0,
    has_expected_rule: Boolean(record.expected_rule),
  };
}

function toPanelDiff(diff: BehaviorReplayDiff): PanelDiff {
  return {
    case_id: diff.case_id,
    ...(diff.split ? { split: diff.split } : {}),
    outcome: diff.outcome,
    ...(diff.rubric_source ? { rubric_source: diff.rubric_source } : {}),
    ...(diff.ai_improvement_verified !== undefined
      ? { ai_improvement_verified: diff.ai_improvement_verified }
      : {}),
    baseline: {
      output: diff.baseline?.output ?? "",
      ...(diff.baseline?.status ? { status: diff.baseline.status } : {}),
    },
    candidate: {
      output: diff.candidate?.output ?? "",
      ...(diff.candidate?.status ? { status: diff.candidate.status } : {}),
    },
  };
}

const MAX_TRANSCRIPT_BYTES = 64 * 1024 * 1024;

export function BehaviorLabWorkspace({ workspace, clearNonce = 0 }: BehaviorLabWorkspaceProps) {
  const { language, t } = useI18n();
  const labels = copy[language];
  const studioNav = useContext(StudioNavigation);
  const pendingFlag = usePendingBehaviorFlag();
  const [flagTask, setFlagTask] = useState(pendingFlag?.task ?? "");
  const [flagExpected, setFlagExpected] = useState(pendingFlag?.expectedOutput ?? "");
  useEffect(() => {
    setFlagTask(pendingFlag?.task ?? "");
    setFlagExpected(pendingFlag?.expectedOutput ?? "");
  }, [pendingFlag?.id]);
  const [cases, setCases] = useState<BehaviorCaseRecord[]>([]);
  const [replay, setReplay] = useState<
    Pick<
      BehaviorLabPanelProps,
      | "diffs"
      | "recommendation"
      | "replayMode"
      | "verifiedAiFixedCount"
      | "modelVerification"
      | "warnings"
      | "holdoutSummaryCount"
    >
  >({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | undefined>();
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [flagSplit, setFlagSplit] = useState<Split>("train");

  const workspaceReady = !workspace || workspace.state === "valid";

  const refreshCases = useCallback(async () => {
    if (!workspaceReady) return;
    try {
      const res = await desktopIpc.behaviorList();
      if (res && Array.isArray(res.cases)) {
        setCases(res.cases);
        setReplay({});
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    }
  }, [workspaceReady, t]);

  useEffect(() => {
    void refreshCases();
  }, [refreshCases]);

  useEffect(() => {
    if (clearNonce > 0) {
      setReplay({});
      setError(undefined);
      setExportStatus(null);
    }
  }, [clearNonce]);

  async function savePendingFlag() {
    if (!pendingFlag || busy) return;
    setBusy(true);
    setError(undefined);
    try {
      const attestation: Record<string, unknown> = {
        ...pendingFlag.runtimeAttestation,
        ...(pendingFlag.contextTurns?.length
          ? { context_turns: pendingFlag.contextTurns }
          : {}),
      };
      await desktopIpc.behaviorCapture({
        prompt: pendingFlag.prompt,
        ...(flagTask.trim() ? { task: flagTask.trim() } : {}),
        ...(flagExpected.trim() ? { expectedOutput: flagExpected.trim() } : {}),
        badOutput: pendingFlag.badOutput,
        source: pendingFlag.origin === "forge_impact" ? "manual" : "local_chat",
        split: flagSplit,
        modelId: pendingFlag.modelId,
        modelSha256: pendingFlag.modelSha256,
        runtimeAttestation: attestation,
      });
      consumeBehaviorFlag(pendingFlag.id);
      await refreshCases();
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  async function handleCapture(item: { prompt: string; bad_output: string; split: Split }) {
    setBusy(true);
    setError(undefined);
    try {
      await desktopIpc.behaviorCapture({
        prompt: item.prompt,
        badOutput: item.bad_output,
        split: item.split,
        source: "manual",
      });
      await refreshCases();
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  async function handleImport(file: File, split: Split) {
    if (file.size > MAX_TRANSCRIPT_BYTES) {
      setError(labels.importTooLarge);
      return;
    }
    setBusy(true);
    setError(undefined);
    try {
      const transcriptText = await file.text();
      if (!transcriptText.trim()) {
        setError(labels.importEmpty);
        return;
      }
      const res = await desktopIpc.behaviorImport({
        transcriptText,
        fileName: file.name,
        split,
      });
      if (!res?.ok) {
        setError(res?.error || labels.importFailed);
        return;
      }
      await refreshCases();
      pushToast({
        kind: "success",
        title: labels.imported,
        detail: `${res.count ?? 0}`,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  async function handleReview(
    id: string,
    status: BehaviorCaseRecord["status"],
    correction?: string,
  ) {
    setBusy(true);
    setError(undefined);
    try {
      if (status === "approved") {
        await desktopIpc.behaviorApprove({
          caseId: id,
          ...(correction !== undefined ? { correctedOutput: correction } : {}),
        });
      } else {
        const res = await desktopIpc.behaviorReview({
          caseId: id,
          status,
          ...(correction !== undefined ? { correctedOutput: correction } : {}),
        });
        if (!res?.ok) {
          setError("error" in res && typeof res.error === "string" ? res.error : t("common.error.action"));
          return;
        }
      }
      await refreshCases();
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  async function handleReplay(candidateConfig: Record<string, unknown>, baselineConfig: Record<string, unknown> = {}) {
    setReplay({});
    const devCases = cases.filter((c) => c.split === "train");
    if (devCases.length === 0) {
      setError(labels.noDevCases);
      return;
    }
    setBusy(true);
    setError(undefined);
    try {
      const candidateOutputs: Record<string, string> = {};
      for (const c of devCases) {
        candidateOutputs[c.case_id] = c.corrected_output?.trim() ? c.corrected_output : c.bad_output;
      }
      // Never substitute a group-wide fallback rubric (such as min_length >= 1).
      // Missing per-case rubrics stay explicitly "not_scored" in replay.py.
      const res: BehaviorReplayResult = await desktopIpc.behaviorReplay({
        candidateOutputs,
        baselineConfig,
        candidateConfig,
      });
      const replayMode = res?.replay_mode === "model_rerun" ? "model_rerun" : "saved_answer_diff";
      const sameModelVerified = Boolean(res?.model_verification?.same_model_verified);
      const verifiedAiFixedCount =
        replayMode === "model_rerun" && sameModelVerified && typeof res?.verified_ai_fixed_count === "number"
          ? res.verified_ai_fixed_count
          : 0;
      const holdoutTotal =
        res?.holdout_summary && typeof res.holdout_summary.total === "number"
          ? res.holdout_summary.total
          : undefined;
      setReplay({
        diffs: Array.isArray(res?.cases) ? res.cases.map(toPanelDiff) : [],
        recommendation: res?.recommendation,
        replayMode,
        verifiedAiFixedCount,
        modelVerification: res?.model_verification,
        warnings: Array.isArray(res?.warnings) ? res.warnings : [],
        ...(holdoutTotal !== undefined ? { holdoutSummaryCount: holdoutTotal } : {}),
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  async function handleBuildDataset(format: "sft" | "preference") {
    setBusy(true);
    setError(undefined);
    setExportStatus(null);
    try {
      const res = await desktopIpc.behaviorExport({ format });
      const msg = `${labels.exported} (${res.count} · ${res.format}): ${res.path}`;
      setExportStatus(msg);
      pushToast({ kind: "success", title: labels.exported, detail: res.path });
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  async function handleSendToStudio(payload: { format: "sft" | "preference"; objective: "sft" | "dpo" | "orpo" }) {
    setBusy(true);
    setError(undefined);
    setExportStatus(null);
    try {
      const res = await desktopIpc.behaviorHandoff({
        format: payload.format,
        objective: payload.objective,
      });
      if (!res?.ok) {
        setError(res?.error || labels.handoffFailed);
        return;
      }
      const targetId = res.manifest_artifact_id || res.dataset_id || "";
      const objective = res.objective ?? payload.objective;
      const msg = `${labels.handoffReady} (${res.accepted_count ?? res.dataset_count ?? 0} · ${objective.toUpperCase()} · ${labels.holdout}: ${res.holdout_count ?? 0}): ${targetId}`;
      setExportStatus(msg);
      pushToast({ kind: "success", title: labels.handoffReady, detail: targetId });
      studioNav?.({
        ...(res.manifest_artifact_id ? { manifestArtifactId: res.manifest_artifact_id } : {}),
        objective,
        ...(res.preference_source ? { preferenceSource: res.preference_source } : {}),
        ...(res.pair_trait_filter ? { pairTraitFilter: res.pair_trait_filter } : {}),
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : t("common.error.action"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="studio-stack" data-testid="behavior-lab-workspace">
      {pendingFlag && (
        <section
          className="d5-panel studio-stack"
          aria-label={pendingFlag.origin === "forge_impact" ? labels.flaggedTitleImpact : labels.flaggedTitle}
        >
          <div className="d5-toolbar">
            <h3>{pendingFlag.origin === "forge_impact" ? labels.flaggedTitleImpact : labels.flaggedTitle}</h3>
            <button
              type="button"
              className="secondary-action"
              onClick={() => consumeBehaviorFlag(pendingFlag.id)}
              disabled={busy}
            >
              {labels.flaggedDismiss}
            </button>
          </div>
          <p>
            <strong>{labels.flaggedModel}:</strong> <code>{pendingFlag.modelId}</code>
          </p>
          <p>
            <strong>{labels.flaggedSha}:</strong> <code>{pendingFlag.modelSha256}</code>
          </p>
          <label>
            {labels.flaggedTask}
            <input value={flagTask}
              onChange={(e) => setFlagTask(e.currentTarget.value)} />
          </label>
          <label>
            {labels.flaggedExpected}
            <textarea value={flagExpected}
              onChange={(e) => setFlagExpected(e.currentTarget.value)} />
          </label>
          <p style={{ whiteSpace: "pre-wrap" }}>{pendingFlag.prompt}</p>
          <p style={{ whiteSpace: "pre-wrap" }}>{pendingFlag.badOutput}</p>
          {pendingFlag.contextTurns && pendingFlag.contextTurns.length > 0 && (
            <p className="d5-subcopy">
              {labels.flaggedContext}: {pendingFlag.contextTurns.length}
            </p>
          )}
          <label className="studio-field">
            <span>{labels.flaggedSplit}</span>
            <select
              value={flagSplit}
              onChange={(e) => setFlagSplit(e.currentTarget.value as Split)}
              disabled={busy}
            >
              <option value="train">{labels.train}</option>
              <option value="holdout">{labels.holdout}</option>
            </select>
          </label>
          <div className="d5-actions">
            <button
              type="button"
              className="primary-action"
              onClick={() => void savePendingFlag()}
              disabled={busy}
            >
              {labels.flaggedSave}
            </button>
          </div>
        </section>
      )}
      {exportStatus && (
        <p role="status" className="d5-subcopy">
          <code>{exportStatus}</code>
        </p>
      )}
      <BehaviorLabPanel
        language={language}
        cases={cases.map(toPanelCase)}
        {...replay}
        busy={busy}
        error={error}
        onCapture={(item) => void handleCapture(item)}
        onImport={(file, split) => void handleImport(file, split)}
        onReview={(id, status, correction) => void handleReview(id, status, correction)}
        onConfigChange={() => setReplay({})}
        onReplay={handleReplay}
        onBuildDataset={(format) => void handleBuildDataset(format)}
        onSendToStudio={(payload) => void handleSendToStudio(payload)}
      />
    </div>
  );
}
