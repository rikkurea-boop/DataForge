import { ForkTree } from "./ForkTree";
import { buildForkComparison } from "./forkCompare";
import { useEffect, useMemo, useRef, useState } from "react";
import type { StudioRun } from "../desktopIpc";
import { getForkHistoryCopy, type ForkHistoryLocale } from "./forkHistoryCopy";

export interface ForkMilestone {
  checkpoint_id: string;
  runOnly?: boolean;
  canCapture?: boolean;
  name: string;
  branch_name: string;
  parent_checkpoint_id: string | null;
  forked_from_checkpoint_id?: string | null;
  is_serving?: boolean;
  is_draft?: boolean;
  created_at: string;
  run_id?: string | null;
  note?: string;
  source_label: string;
  dataset_sha256?: string | null;
  delta_summary: string;
  eval_summary?: string | null;
  evidence_present?: boolean;
  config_summary?: Record<string, unknown>;
}

export interface ForkHistoryActionResult {
  ok: boolean;
  message?: string;
  branchName?: string;
  draftId?: string;
  servingModelChanged?: boolean;
}

export interface ForkHistoryDrawerProps {
  open: boolean;
  onClose: () => void;
  onSetup?: (stage: "dataset_audit" | "train") => void;
  onContinue?: (item: ForkMilestone) => Promise<ForkHistoryActionResult>;
  locale?: ForkHistoryLocale;
  projectName?: string | null;
  milestones: ForkMilestone[];
  initialSelectedId?: string | null;
  onRevertAndFork?: (args: {
    checkpointId: string;
    newBranchName: string;
    milestone: ForkMilestone;
  }) => Promise<ForkHistoryActionResult | void> | ForkHistoryActionResult | void;
  onRequestServe?: (args: {
    checkpointId: string;
    confirmed: boolean;
    evidencePresent: boolean;
    milestone: ForkMilestone;
  }) => Promise<ForkHistoryActionResult | void> | ForkHistoryActionResult | void;
}

function slugifyBranchSuffix(name: string): string {
  const slug = name
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .replace(/đ/g, "d")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 28);
  return slug || "milestone";
}

export function studioRunsToMilestones(runs: StudioRun[]): ForkMilestone[] {
  return runs.map((run) => {
    const cfg = run.config_summary ?? {};
    const branch = typeof cfg.branch_name === "string" && cfg.branch_name.trim()
      ? cfg.branch_name.trim()
      : "main";
    const sourceRunId = typeof cfg.source_run_id === "string" && cfg.source_run_id.trim()
      ? cfg.source_run_id.trim()
      : null;
    const datasetRef = String(
      cfg.manifest_artifact_id || run.artifacts.sft_jsonl_path || cfg.dataset_digest || run.base_model || "local",
    );
    const trainLoss = cfg.train_loss !== undefined && cfg.train_loss !== null
      ? `loss=${String(cfg.train_loss)}`
      : null;
    const label = typeof cfg.milestone_name === "string" && cfg.milestone_name.trim()
      ? cfg.milestone_name.trim()
      : run.run_id;
    const hasEvalEvidence = Boolean(
      cfg.eval_verified === true
      || cfg.evidence_present === true
      || (typeof cfg.eval_score === "number" && Number.isFinite(cfg.eval_score)),
    );
    const deltaParts: string[] = [];
    if (cfg.epochs !== undefined) deltaParts.push(`epochs=${String(cfg.epochs)}`);
    if (cfg.lora_r !== undefined) deltaParts.push(`lora_r=${String(cfg.lora_r)}`);
    if (cfg.learning_rate !== undefined) deltaParts.push(`lr=${String(cfg.learning_rate)}`);
    if (trainLoss) deltaParts.push(trainLoss);
    return {
      checkpoint_id: run.run_id,
      runOnly: true,
      canCapture: run.kind === "finetune" && run.execution_mode === "local" &&
        ["completed", "failed", "cancelled", "paused"].includes(run.status) &&
        cfg.training_objective === "sft" && !cfg.vaccine_vector_id &&
        /^[0-9a-f]{40}$/.test(String(cfg.model_revision)) && !!run.artifacts.latest_checkpoint_id,
      dataset_sha256: typeof cfg.dataset_digest === "string" ? cfg.dataset_digest.replace(/^sha256:/, "") : null,
      name: label,
      branch_name: branch,
      parent_checkpoint_id: sourceRunId,
      is_serving: cfg.is_serving === true,
      is_draft: false,
      created_at: run.created_at,
      run_id: run.run_id,
      note: typeof cfg.note === "string" ? cfg.note : "",
      source_label: `${datasetRef} · ${run.base_model || "unknown"}`,
      delta_summary: deltaParts.length > 0 ? deltaParts.join(", ") : `${run.kind} (${run.status})`,
      eval_summary: trainLoss,
      evidence_present: hasEvalEvidence,
      config_summary: cfg,
    };
  });
}

export function ForkHistoryDrawer({
  open,
  onClose, onSetup, onContinue,
  locale = "en",
  projectName,
  milestones,
  initialSelectedId = null,
  onRevertAndFork,
  onRequestServe,
}: ForkHistoryDrawerProps) {
  const vi = locale === "vi";
  const [trainingId, setTrainingId] = useState<string | null>(null);
  const copy = getForkHistoryCopy(locale);
  const searchRef = useRef<HTMLInputElement | null>(null);

  const [query, setQuery] = useState("");
  const [branchFilter, setBranchFilter] = useState<string>("__all__");
  const [selectedId, setSelectedId] = useState<string | null>(
    initialSelectedId ?? milestones[0]?.checkpoint_id ?? null,
  );
  const [branchInput, setBranchInput] = useState("");
  const [confirmingServe, setConfirmingServe] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState<{
    tone: "success" | "warning" | "error" | "neutral";
    text: string;
  } | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(Boolean(onSetup));
  const [compareMode, setCompareMode] = useState(false);
  const [compareAId, setCompareAId] = useState<string | null>(null);
  const [compareBId, setCompareBId] = useState<string | null>(null);

  const opened = useRef(false);
  useEffect(() => {
    if (open && (!opened.current || !milestones.some(m => m.checkpoint_id === selectedId))) {
      setTrainingId(null);
      setQuery("");
      setBranchFilter("__all__");
      const chosen = milestones.find(m => m.checkpoint_id === initialSelectedId) ?? milestones[0];
      setSelectedId(chosen?.checkpoint_id ?? null);
      setConfirmingServe(false);
      setFeedback(null);
      setBranchInput(chosen ? `exp/from-${slugifyBranchSuffix(chosen.name)}` : "");
      setCompareAId(chosen?.checkpoint_id ?? null);
      const other = milestones.find((m) => m.checkpoint_id !== chosen?.checkpoint_id) ?? null;
      setCompareBId(other?.checkpoint_id ?? null);
      searchRef.current?.focus();
    }
    opened.current = open;
  }, [open, initialSelectedId, milestones, selectedId]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  const branches = useMemo(() => {
    const unique = new Set<string>();
    for (const item of milestones) {
      if (item.branch_name) unique.add(item.branch_name);
    }
    return Array.from(unique).sort((a, b) => a.localeCompare(b));
  }, [milestones]);

  const filtered = useMemo(() => {
    const norm = query.trim().toLowerCase();
    return milestones.filter((item) => {
      if (branchFilter !== "__all__" && item.branch_name !== branchFilter) return false;
      if (!norm) return true;
      return [
        item.checkpoint_id,
        item.name,
        item.branch_name,
        item.note ?? "",
        item.run_id ?? "",
        item.source_label,
        item.delta_summary,
      ]
        .join(" ")
        .toLowerCase()
        .includes(norm);
    });
  }, [milestones, branchFilter, query]);

  const selected = useMemo(
    () =>
      filtered.find((m) => m.checkpoint_id === selectedId)
      ?? (selectedId === null ? filtered[0] : null)
      ?? null,
    [filtered, selectedId],
  );

  if (!open) return null;

  const handleSelect = (item: ForkMilestone) => {
    if (submitting) return;
    setTrainingId(null);
    setSelectedId(item.checkpoint_id);
    setConfirmingServe(false);
    setFeedback(null);
    setBranchInput(`exp/from-${slugifyBranchSuffix(item.name)}`);
    if (compareMode) {
      if (!compareAId) {
        setCompareAId(item.checkpoint_id);
      } else if (item.checkpoint_id !== compareAId) {
        setCompareBId(item.checkpoint_id);
      }
    }
  };

  const handleToggleCompare = () => {
    setCompareMode((prev) => {
      const next = !prev;
      if (next) {
        const aId = selected?.checkpoint_id ?? milestones[0]?.checkpoint_id ?? null;
        const bId =
          milestones.find((m) => m.checkpoint_id !== aId)?.checkpoint_id
          ?? compareBId
          ?? aId;
        setCompareAId(compareAId ?? aId);
        setCompareBId(compareBId && compareBId !== (compareAId ?? aId) ? compareBId : bId);
      }
      return next;
    });
  };

  const compareA = milestones.find((m) => m.checkpoint_id === compareAId) ?? null;
  const compareB = milestones.find((m) => m.checkpoint_id === compareBId) ?? null;
  const unknown = locale === "vi" ? "Chưa đủ dữ liệu để so sánh" : "Insufficient data to compare";
  const comparison = compareA && compareB && compareA !== compareB ? buildForkComparison(compareA, compareB) : null;

  const continueTraining = async () => {
    if (!selected || !onContinue || submitting) return;
    if (!selected.runOnly && trainingId !== selected.checkpoint_id) {
      setConfirmingServe(false);
      setTrainingId(selected.checkpoint_id);
      return;
    }
    setTrainingId(null);
    setSubmitting(true);
    setFeedback({tone: "neutral", text: selected.runOnly
      ? (vi ? "Đang kiểm tra mốc…" : "Checking checkpoint…")
      : (vi ? "Đang khôi phục và huấn luyện trên máy…" : "Restoring and training locally…")});
    try {
      const result = await onContinue(selected);
      if (!result.ok || !result.draftId) throw new Error(result.message || copy.actionFailed);
      setSelectedId(result.draftId);
      setBranchInput("");
      setQuery("");
      setBranchFilter("__all__");
      setFeedback({tone: "success", text: result.message || result.draftId});
    } catch (error) {
      setFeedback({tone: "error", text: error instanceof Error ? error.message : copy.actionFailed});
    } finally {
      setSubmitting(false);
    }
  };

  const handleRevertAndFork = async () => {
    if (!selected) return;
    const cleanBranch = branchInput.trim();
    if (!cleanBranch) {
      setFeedback({ tone: "error", text: copy.branchRequiredError });
      return;
    }
    setSubmitting(true);
    setFeedback(null);
    try {
      if (onRevertAndFork) {
        const result = await onRevertAndFork({
          checkpointId: selected.checkpoint_id,
          newBranchName: cleanBranch,
          milestone: selected,
        });
        if (result && result.ok === false) {
          setFeedback({ tone: "error", text: result.message || copy.actionFailed });
          return;
        }
        setFeedback({
          tone: "success",
          text: result?.message || copy.revertSuccess(result?.branchName || cleanBranch),
        });
        if (result?.draftId) {
          setSelectedId(result.draftId);
          setBranchInput("");
          setQuery("");
        }
      }
      setBranchFilter("__all__");
    } catch (err) {
      setFeedback({
        tone: "error",
        text: err instanceof Error && err.message ? err.message : copy.actionFailed,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleConfirmServe = async () => {
    if (!selected) return;
    if (!selected.evidence_present) {
      setFeedback({ tone: "error", text: copy.serveBlockedNoEvidence });
      return;
    }
    setSubmitting(true);
    setFeedback(null);
    try {
      if (onRequestServe) {
        const result = await onRequestServe({
          checkpointId: selected.checkpoint_id,
          confirmed: true,
          evidencePresent: Boolean(selected.evidence_present),
          milestone: selected,
        });
        if (result && result.ok === false) {
          setFeedback({ tone: "error", text: result.message || copy.actionFailed });
          return;
        }
        setFeedback({
          tone: "success",
          text: result?.message || copy.serveSuccess(selected.name),
        });
        setConfirmingServe(false);
      }
    } catch (err) {
      setFeedback({
        tone: "error",
        text: err instanceof Error && err.message ? err.message : copy.actionFailed,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancelServe = () => {
    setConfirmingServe(false);
    setFeedback({ tone: "neutral", text: copy.serveCancelledNotice });
  };

  const toneColor =
    feedback?.tone === "success"
      ? "var(--success-strong)"
      : feedback?.tone === "error"
        ? "var(--danger-strong)"
        : feedback?.tone === "warning"
          ? "var(--warning-strong)"
          : "var(--text-secondary)";

  const wrapWord: React.CSSProperties = {
    overflowWrap: "anywhere",
    wordBreak: "break-word",
    minWidth: 0,
  };

  return (
    <div
      data-testid="fork-history-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 80,
        display: "flex",
        justifyContent: "flex-end",
        background: "var(--overlay-bg)",
        boxSizing: "border-box",
        maxWidth: "100vw",
        overflow: "hidden",
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={copy.drawerTitle}
        data-fullscreen={isFullscreen ? "true" : "false"}
        style={{
          width: isFullscreen ? "100vw" : "min(980px, 100%)",
          maxWidth: "100%",
          height: isFullscreen ? "100vh" : "100%",
          display: "grid",
          gridTemplateColumns: "minmax(0, 1fr)",
          alignContent: "start",
          background: "var(--surface)",
          color: "var(--text-primary)",
          borderLeft: isFullscreen ? "none" : "1px solid var(--line)",
          boxSizing: "border-box",
          overflowX: "hidden",
          overflowY: "auto",
          padding: isFullscreen ? "16px 20px" : 16,
          gap: 12,
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-start",
            flexWrap: "wrap",
            gap: 8,
            borderBottom: "1px solid var(--line-soft)",
            paddingBottom: 10,
            minWidth: 0,
          }}
        >
          <div style={{ minWidth: 0, flex: "1 1 220px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700, ...wrapWord }}>
                {copy.drawerTitle}
              </h2>
              {projectName && (
                <span className="d5-badge" style={{ ...wrapWord }}>{projectName}</span>
              )}
              <span className="d5-badge" style={{ ...wrapWord }}>
                {copy.countSummary(filtered.length, milestones.length)}
              </span>
            </div>
            <p style={{ margin: "4px 0 0", fontSize: 12, color: "var(--text-secondary)", ...wrapWord }}>
              {copy.drawerSubtitle}
            </p>
          </div>
          <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 6, flexShrink: 0 }}>
            <button
              type="button"
              className="secondary-action"
              data-testid="fork-compare-toggle"
              aria-pressed={compareMode}
              onClick={handleToggleCompare}
              style={{
                background: compareMode ? "var(--accent-soft)" : undefined,
                borderColor: compareMode ? "var(--accent-border)" : undefined,
                color: compareMode ? "var(--accent-strong)" : undefined,
              }}
            >
              {compareMode ? copy.compareExit : copy.compareToggle}
            </button>
            <button
              type="button"
              className="secondary-action"
              data-testid="fork-fullscreen-toggle"
              aria-pressed={isFullscreen}
              onClick={() => setIsFullscreen((prev) => !prev)}
            >
              {isFullscreen ? copy.fullscreenExit : copy.fullscreenEnter}
            </button>
            <button type="button" className="secondary-action" onClick={onClose}>
              {copy.closeLabel}
            </button>
          </div>
        </div>

        {onSetup && <div className="d5-actions">
          <button type="button" className="secondary-action" disabled={submitting}
            onClick={() => { onClose(); onSetup("dataset_audit"); }}>{vi ? "Nhập dữ liệu" : "Import data"}</button>
          <button type="button" className="secondary-action" disabled={submitting}
            onClick={() => { onClose(); onSetup("train"); }}>{vi ? "Cấu hình lần chạy mới" : "Configure new run"}</button>
        </div>}
        {!onRevertAndFork && !onRequestServe && (
          <div
            style={{
              fontSize: 11,
              color: "var(--text-tertiary)",
              background: "var(--surface-subtle)",
              border: "1px solid var(--line-soft)",
              borderRadius: 6,
              padding: "6px 10px",
              boxSizing: "border-box",
              ...wrapWord,
            }}
          >
            {copy.localPreviewNote}
          </div>
        )}

        <div style={{ display: "flex", flexDirection: "column", gap: 8, minWidth: 0 }}>
          <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, minWidth: 0 }}>
            <span>{copy.searchLabel}</span>
            <input
              ref={searchRef}
              type="search"
              value={query}
              placeholder={copy.searchPlaceholder}
              onChange={(event) => setQuery(event.currentTarget.value)}
              style={{
                width: "100%",
                maxWidth: "100%",
                boxSizing: "border-box",
                padding: "7px 10px",
                fontSize: 13,
              }}
            />
          </label>
          <div
            role="group"
            aria-label={copy.branchLabel}
            style={{ display: "flex", flexWrap: "wrap", gap: 6, minWidth: 0 }}
          >
            <button
              type="button"
              className="secondary-action"
              aria-pressed={branchFilter === "__all__"}
              onClick={() => setBranchFilter("__all__")}
              style={{
                background: branchFilter === "__all__" ? "var(--accent-soft)" : undefined,
                borderColor: branchFilter === "__all__" ? "var(--accent-border)" : undefined,
                color: branchFilter === "__all__" ? "var(--accent-strong)" : undefined,
              }}
            >
              {copy.allBranches}
            </button>
            {branches.map((branch) => {
              const active = branchFilter === branch;
              return (
                <button
                  key={branch}
                  type="button"
                  className="secondary-action"
                  aria-pressed={active}
                  onClick={() => setBranchFilter(branch)}
                  style={{
                    background: active ? "var(--accent-soft)" : undefined,
                    borderColor: active ? "var(--accent-border)" : undefined,
                    color: active ? "var(--accent-strong)" : undefined,
                    ...wrapWord,
                  }}
                >
                  {branch}
                </button>
              );
            })}
          </div>
        </div>

        <ForkTree
          items={filtered}
          selected={selected?.checkpoint_id}
          locale={locale}
          onSelect={handleSelect}
          fullscreen={isFullscreen}
          compareMode={compareMode}
          compareIds={compareMode ? [compareAId, compareBId] : undefined}
        />

        {compareMode && (
          <section
            data-testid="fork-compare-panel"
            aria-label={copy.compareTitle}
            style={{
              border: "1px solid var(--line)",
              borderRadius: 10,
              background: "var(--surface-elevated)",
              padding: 12,
              display: "flex",
              flexDirection: "column",
              gap: 10,
              boxSizing: "border-box",
              minWidth: 0,
              maxWidth: "100%",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
              <div>
                <h3 style={{ margin: 0, fontSize: 13, fontWeight: 700 }}>{copy.compareTitle}</h3>
                <p style={{ margin: "2px 0 0", fontSize: 11, color: "var(--text-secondary)" }}>
                  {copy.comparePickHint}
                </p>
              </div>
              <button
                type="button"
                className="secondary-action"
                data-testid="fork-compare-swap"
                onClick={() => {
                  setCompareAId(compareBId);
                  setCompareBId(compareAId);
                }}
              >
                {copy.compareSwap}
              </button>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 220px), 1fr))", gap: 8 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, minWidth: 0 }}>
                <span style={{ fontWeight: 700, color: "var(--accent-strong)" }}>A · {copy.compareSlotA}</span>
                <select
                  data-testid="fork-compare-select-a"
                  value={compareAId ?? ""}
                  onChange={(e) => setCompareAId(e.currentTarget.value || null)}
                  style={{ padding: "6px 8px", fontSize: 12, minWidth: 0 }}
                >
                  {milestones.map((item) => (
                    <option disabled={item.checkpoint_id === compareBId} key={item.checkpoint_id} value={item.checkpoint_id}>
                      {item.name} ({item.branch_name})
                    </option>
                  ))}
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, minWidth: 0 }}>
                <span style={{ fontWeight: 700, color: "var(--warning-strong)" }}>B · {copy.compareSlotB}</span>
                <select
                  data-testid="fork-compare-select-b"
                  value={compareBId ?? ""}
                  onChange={(e) => setCompareBId(e.currentTarget.value || null)}
                  style={{ padding: "6px 8px", fontSize: 12, minWidth: 0 }}
                >
                  {milestones.map((item) => (
                    <option disabled={item.checkpoint_id === compareAId} key={item.checkpoint_id} value={item.checkpoint_id}>
                      {item.name} ({item.branch_name})
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {comparison && (
              <div style={{ display: "grid", gap: 8, fontSize: 12, minWidth: 0 }}>
                <div style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 8 }}>
                  <strong>{copy.compareSectionLineage}</strong>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 220px), 1fr))", gap: 8, marginTop: 4 }}>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--accent-border)", background: "var(--surface)", ...wrapWord }}>
                      <div><strong>A:</strong> {comparison.a.name} <code>{comparison.a.checkpoint_id}</code></div>
                      <div>{copy.branchLabel}: <strong>{comparison.a.branch_name}</strong> · {copy.parentLabel}: <code>{comparison.parentA ?? copy.rootParent}</code></div>
                      <div>{comparison.a.is_serving ? `● ${copy.servingBadge}` : "—"}</div>
                    </div>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--warning-strong)", background: "var(--surface)", ...wrapWord }}>
                      <div><strong>B:</strong> {comparison.b.name} <code>{comparison.b.checkpoint_id}</code></div>
                      <div>{copy.branchLabel}: <strong>{comparison.b.branch_name}</strong> · {copy.parentLabel}: <code>{comparison.parentB ?? copy.rootParent}</code></div>
                      <div>{comparison.b.is_serving ? `● ${copy.servingBadge}` : "—"}</div>
                    </div>
                  </div>
                </div>

                <div style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <strong>{copy.compareSectionDataset}</strong>
                    <span className="d5-badge">{comparison.sameDataset === null ? unknown : comparison.sameDataset ? copy.compareSameBadge : copy.compareDiffBadge}</span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 220px), 1fr))", gap: 8, marginTop: 4 }}>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--line-soft)", background: "var(--surface)", ...wrapWord }}>
                      <strong>A:</strong> {comparison.a.source_label}
                    </div>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--line-soft)", background: "var(--surface)", ...wrapWord }}>
                      <strong>B:</strong> {comparison.b.source_label}
                    </div>
                  </div>
                </div>

                <div style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <strong>{copy.compareSectionConfig}</strong>
                    <span className="d5-badge">
                      {!comparison.configRows.length ? unknown : comparison.changedConfigCount > 0 ? `${comparison.changedConfigCount} ${copy.compareDiffBadge.toLowerCase()}` : copy.compareSameBadge}
                    </span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 220px), 1fr))", gap: 8, marginTop: 4 }}>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--line-soft)", background: "var(--surface)", ...wrapWord }}>
                      <strong>A:</strong> {comparison.a.delta_summary}
                    </div>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--line-soft)", background: "var(--surface)", ...wrapWord }}>
                      <strong>B:</strong> {comparison.b.delta_summary}
                    </div>
                  </div>
                  {comparison.configRows.length === 0 ? (
                    <p style={{ margin: "6px 0 0", fontSize: 11, color: "var(--text-tertiary)" }}>{copy.compareNoConfigKeys}</p>
                  ) : (
                    <div style={{ overflowX: "auto", marginTop: 6 }}>
                      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
                        <thead>
                          <tr style={{ textAlign: "left", borderBottom: "1px solid var(--line-soft)" }}>
                            <th style={{ padding: "4px 6px" }}>Key</th>
                            <th style={{ padding: "4px 6px", color: "var(--accent-strong)" }}>A</th>
                            <th style={{ padding: "4px 6px", color: "var(--warning-strong)" }}>B</th>
                          </tr>
                        </thead>
                        <tbody>
                          {comparison.configRows.map((row) => (
                            <tr
                              key={row.key}
                              data-changed={row.changed ? "true" : "false"}
                              style={{
                                borderBottom: "1px solid var(--line-soft)",
                                background: row.changed ? "var(--colab-amber-soft)" : undefined,
                              }}
                            >
                              <td style={{ padding: "4px 6px", fontFamily: "var(--font-mono)" }}>{row.key}</td>
                              <td style={{ padding: "4px 6px", fontFamily: "var(--font-mono)", ...wrapWord }}>{row.valueA}</td>
                              <td style={{ padding: "4px 6px", fontFamily: "var(--font-mono)", ...wrapWord }}>{row.valueB}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                <div style={{ borderTop: "1px solid var(--line-soft)", paddingTop: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <strong>{copy.compareSectionResults}</strong>
                    <span className="d5-badge">{comparison.sameEval === null ? unknown : comparison.sameEval ? copy.compareSameBadge : copy.compareDiffBadge}</span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 220px), 1fr))", gap: 8, marginTop: 4 }}>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--line-soft)", background: "var(--surface)", ...wrapWord }}>
                      <div><strong>A:</strong> {comparison.a.eval_summary || copy.noEval}</div>
                      <div style={{ color: "var(--text-secondary)" }}>
                        {comparison.a.evidence_present ? copy.evidenceReady : copy.evidenceMissing}
                      </div>
                      <div style={{ color: "var(--text-secondary)" }}>{copy.noteLabel}: {comparison.a.note || copy.noNote}</div>
                    </div>
                    <div style={{ padding: 8, borderRadius: 6, border: "1px solid var(--line-soft)", background: "var(--surface)", ...wrapWord }}>
                      <div><strong>B:</strong> {comparison.b.eval_summary || copy.noEval}</div>
                      <div style={{ color: "var(--text-secondary)" }}>
                        {comparison.b.evidence_present ? copy.evidenceReady : copy.evidenceMissing}
                      </div>
                      <div style={{ color: "var(--text-secondary)" }}>{copy.noteLabel}: {comparison.b.note || copy.noNote}</div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}

        {feedback && (
          <div
            role="status"
            aria-live="polite"
            style={{
              padding: "8px 10px",
              borderRadius: 6,
              border: `1px solid ${toneColor}`,
              background: "var(--surface-subtle)",
              color: toneColor,
              fontSize: 12,
              fontWeight: 600,
              boxSizing: "border-box",
              ...wrapWord,
            }}
          >
            {feedback.text}
          </div>
        )}

        <section
          aria-label={copy.previewTitle}
          style={{
            border: "1px solid var(--line)",
            borderRadius: 8,
            background: "var(--surface-elevated)",
            padding: 12,
            display: "flex",
            flexDirection: "column",
            gap: 10,
            boxSizing: "border-box",
            minWidth: 0,
            maxWidth: "100%",
          }}
        >
          <h3 style={{ margin: 0, fontSize: 13, fontWeight: 700 }}>{copy.previewTitle}</h3>
          {!selected ? (
            <p style={{ margin: 0, fontSize: 12, color: "var(--text-tertiary)" }}>{copy.selectPrompt}</p>
          ) : (
            <>
              <div style={{ display: "grid", gap: 4, fontSize: 12, minWidth: 0 }}>
                <div style={wrapWord}>
                  <strong>{selected.name}</strong>{" "}
                  <code style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>{selected.checkpoint_id}</code>
                </div>
                <div style={wrapWord}>
                  <strong>{copy.branchLabel}:</strong> {selected.branch_name} ·{" "}
                  <strong>{copy.parentLabel}:</strong>{" "}
                  <code style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    {selected.parent_checkpoint_id || selected.forked_from_checkpoint_id || (selected.runOnly ? "—" : copy.rootParent)}
                  </code>
                </div>
                <div style={wrapWord}>
                  <strong>{copy.sourceLabel}:</strong> {selected.source_label}
                </div>
                <div style={wrapWord}>
                  <strong>{copy.deltaLabel}:</strong> {selected.delta_summary}
                </div>
                <div style={wrapWord}>
                  <strong>{copy.noteLabel}:</strong> {selected.note || copy.noNote}
                </div>
                <div style={wrapWord}>
                  <strong>{copy.evalLabel}:</strong> {selected.eval_summary || copy.noEval}{" "}
                  <span
                    style={{
                      fontWeight: 600,
                      color: selected.evidence_present ? "var(--success-strong)" : "var(--warning-strong)",
                    }}
                  >
                    ({selected.evidence_present ? copy.evidenceReady : copy.evidenceMissing})
                  </span>
                </div>
              </div>

              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  gap: 10,
                  width: "100%",
                  boxSizing: "border-box",
                  minWidth: 0,
                }}
              >
                {onContinue && <div style={{flex: "1 1 220px", padding: 10, border: "1px solid var(--line)", borderRadius: 8}}>
                  <strong>{vi ? "Huấn luyện trên máy" : "Local training"}</strong>
                  <p>{selected.runOnly
                    ? (vi ? "Cần lần chạy SFT cục bộ đã dừng, có mã phiên bản và đủ tệp khôi phục." : "Capture a local SFT run with complete recovery files.")
                    : (vi ? "Tiếp tục từ mốc đầu nhánh. Nếu đang xem mốc cũ, hãy tạo nhánh thử trước." : "Resume from the branch head. Fork older milestones first.")}</p>
                  <button type="button" className="primary-action" disabled={submitting || (selected.runOnly && !selected.canCapture)} onClick={() => void continueTraining()}>
                    {selected.runOnly ? (vi ? "Lưu mốc" : "Save checkpoint")
                      : trainingId === selected.checkpoint_id ? (vi ? "Xác nhận chạy trên máy" : "Confirm local training")
                      : (vi ? "Huấn luyện tiếp" : "Resume training")}
                  </button>
                  {trainingId && <button type="button" className="secondary-action" onClick={() => setTrainingId(null)}>
                    {copy.serveCancelButton}</button>}
                </div>}
                {/* Action 1: Revert & Branch (safe — never changes served model) */}
                <div
                  data-testid="revert-fork-card"
                  style={{
                    flex: "1 1 260px",
                    minWidth: 0,
                    maxWidth: "100%",
                    boxSizing: "border-box",
                    border: "1px solid var(--accent-border)",
                    borderRadius: 8,
                    padding: 10,
                    background: "var(--accent-soft)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 13, fontWeight: 700, color: "var(--accent-strong)", ...wrapWord }}>
                      {copy.revertCardTitle}
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-secondary)", ...wrapWord }}>
                      {copy.revertCardHint}
                    </div>
                  </div>
                  {selected.runOnly && <small>{locale === "vi" ? "Lần chạy này chưa có mốc đã lưu để tạo nhánh." : "This run has no saved checkpoint to fork."}</small>}
                  <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11, minWidth: 0 }}>
                    <span>{copy.branchInputLabel}</span>
                    <input
                      type="text"
                      value={branchInput}
                      placeholder={copy.branchInputPlaceholder}
                      onChange={(event) => setBranchInput(event.currentTarget.value)}
                      style={{
                        width: "100%",
                        maxWidth: "100%",
                        boxSizing: "border-box",
                        padding: "6px 8px",
                        fontSize: 12,
                      }}
                    />
                  </label>
                  <button
                    type="button"
                    className="secondary-action"
                    disabled={submitting || !onRevertAndFork || selected.runOnly || !branchInput.trim()}
                    onClick={() => void handleRevertAndFork()}
                    style={{
                      alignSelf: "flex-start",
                      maxWidth: "100%",
                      whiteSpace: "normal",
                      borderColor: "var(--accent-border)",
                      color: "var(--accent-strong)",
                      fontWeight: 600,
                    }}
                  >
                    {copy.revertButton}
                  </button>
                </div>

                {/* Action 2: Use This Model (changes served model — explicit confirmation + evidence) */}
                <div
                  data-testid="serve-model-card"
                  style={{
                    flex: "1 1 260px",
                    minWidth: 0,
                    maxWidth: "100%",
                    boxSizing: "border-box",
                    border: "1px solid var(--warning-strong)",
                    borderRadius: 8,
                    padding: 10,
                    background: "var(--colab-amber-soft)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 13, fontWeight: 700, color: "var(--warning-strong)", ...wrapWord }}>
                      {copy.serveCardTitle}
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-secondary)", ...wrapWord }}>
                      {copy.serveCardHint}
                    </div>
                  </div>

                  {!confirmingServe ? (
                    <button
                      type="button"
                      className="secondary-action"
                      disabled={submitting || selected.is_serving || (selected.runOnly && !!onRequestServe)}
                      onClick={() => {
                        setFeedback(null);
                        setTrainingId(null);
                        setConfirmingServe(true);
                      }}
                      style={{
                        alignSelf: "flex-start",
                        maxWidth: "100%",
                        whiteSpace: "normal",
                        borderColor: "var(--warning-strong)",
                        color: "var(--warning-strong)",
                        fontWeight: 600,
                      }}
                    >
                      {copy.serveButton}
                    </button>
                  ) : (
                    <div
                      data-testid="serve-confirm-panel"
                      style={{
                        border: "1px solid var(--warning-strong)",
                        borderRadius: 6,
                        padding: 8,
                        background: "var(--surface)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 8,
                        minWidth: 0,
                      }}
                    >
                      <div style={{ fontSize: 12, fontWeight: 700, ...wrapWord }}>
                        {copy.serveConfirmTitle}
                      </div>
                      <div style={{ fontSize: 11, color: "var(--text-secondary)", ...wrapWord }}>
                        {copy.serveConfirmBody(selected.name)}
                      </div>
                      {!onRequestServe && <small>{locale === "vi" ? "Chưa kết nối dịch vụ đổi mô hình." : "Model switching is unavailable."}</small>}
                      {!selected.evidence_present && (
                        <div style={{ fontSize: 11, fontWeight: 600, color: "var(--danger-strong)", ...wrapWord }}>
                          {copy.serveBlockedNoEvidence}
                        </div>
                      )}
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                        <button
                          type="button"
                          className="secondary-action"
                          disabled={submitting || !onRequestServe || !selected.evidence_present}
                          onClick={() => void handleConfirmServe()}
                          style={{
                            borderColor: "var(--warning-strong)",
                            color: "var(--warning-strong)",
                            fontWeight: 600,
                          }}
                        >
                          {copy.serveConfirmButton}
                        </button>
                        <button
                          type="button"
                          className="secondary-action"
                          disabled={submitting}
                          onClick={handleCancelServe}
                        >
                          {copy.serveCancelButton}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
