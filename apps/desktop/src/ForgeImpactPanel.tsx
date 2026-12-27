import { useEffect, useId, useState, type FormEvent, type ReactNode } from "react";
import { flagBehaviorResponse, type NewBehaviorFlagDraft } from "./behaviorFlagStore";
import {
  desktopIpc,
  type ImpactArtifactKind,
  type ImpactBootstrapInterval,
  type ImpactComparison,
  type ImpactEvalRun,
  type ImpactGateResult,
  type ImpactInventory,
  type ImpactModelFamily,
  type ImpactPairedMetrics,
  type ImpactReportResult,
  type ImpactScoreSource,
  type ImpactSplit,
  type ImpactSweepResult,
  type ImpactTrainer,
  type ImpactXrayInspection,
  type ImpactXrayResult,
} from "./desktopIpc";
import { useI18n } from "./i18n";
import { impactStrings, type ImpactCopy } from "./impactStrings";
import { formatStudioError } from "./studio/NotebookWidgets";

const artifactKinds: ImpactArtifactKind[] = ["hf_checkpoint", "peft_lora_adapter", "gguf_export", "hf_merged_export"];
const families: ImpactModelFamily[] = ["text_llm", "vlm", "whisper_asr"];
const trainers: [ImpactTrainer, string][] = [
  ["unsloth", "Unsloth"], ["axolotl", "Axolotl"], ["llama_factory", "LLaMA-Factory"],
  ["trl", "TRL"], ["peft", "PEFT"], ["dataforge", "DataForge"],
];
const emptyInventory: ImpactInventory = { artifacts: [], eval_runs: [], comparisons: [] };
const gateExitCodes = { PASS: 0, FAIL: 1, INCONCLUSIVE: 2 } as const;

function field(data: FormData, name: string): string {
  return String(data.get(name) ?? "").trim();
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="studio-field"><span>{label}</span>{children}</label>;
}

function ImpactTable({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="eval-batch-table-wrap d5-table-wrap" tabIndex={0} role="region" aria-label={label}>
      <table className="eval-batch-table" aria-label={label}>{children}</table>
    </div>
  );
}

interface ImpactEvidence {
  ppl_delta?: number;
  kl_divergence?: number;
  collateral_status?: "PASS" | "COLLATERAL_DAMAGE_EXCEEDED";
  provenance_status?: "COMPARABLE" | "NOT_COMPARABLE";
  comparable?: boolean;
  mismatched_fields?: string[];
  target_gain?: number;
  collateral_cost?: number;
  pareto_status?: string;
  underpowered?: boolean;
}

function CollateralGate({ copy, language, gate, comparison, metrics }: {
  copy: ImpactCopy;
  language: "en" | "vi";
  gate: (ImpactGateResult & { metrics?: ImpactEvidence }) | null;
  comparison: ImpactInventory["comparisons"][number] | ImpactComparison;
  metrics: ImpactPairedMetrics | null;
}) {
  // Saved comparisons carry metrics separately. A newer gate takes precedence.
  const data = { ...metrics, ...comparison, ...gate?.metrics, ...gate } as ImpactEvidence;
  const fields = Array.isArray(data.mismatched_fields)
    ? data.mismatched_fields.filter((field) => typeof field === "string") : [];
  const mismatch = fields.length > 0 || data.comparable === false || data.provenance_status === "NOT_COMPARABLE";
  const provenance = mismatch ? "NOT_COMPARABLE"
    : data.comparable === true || data.provenance_status === "COMPARABLE" ? "COMPARABLE" : null;
  const exceeded = data.collateral_status === "COLLATERAL_DAMAGE_EXCEEDED"
    || gate?.reasons.some((reason) => reason.startsWith("COLLATERAL_DAMAGE_EXCEEDED"));
  const threshold = exceeded ? "COLLATERAL_DAMAGE_EXCEEDED" : data.collateral_status === "PASS" ? "PASS" : null;
  const decimal = new Intl.NumberFormat(language, { maximumSignificantDigits: 5 });
  const { ppl_delta: ppl, kl_divergence: kl, collateral_cost: cost } = data;
  const hasCost = cost != null && Number.isFinite(cost);
  const costs = [
    ppl != null && Number.isFinite(ppl) && `${copy.pplDelta} ${decimal.format(ppl)}`,
    kl != null && Number.isFinite(kl) && `${copy.klDivergence} ${decimal.format(kl)}`,
  ].filter(Boolean).join(" · ");
  if (!threshold && !costs && !provenance && !Array.isArray(data.mismatched_fields)) return null;

  const gain = data.target_gain ?? metrics?.pass_rate_delta;
  const underpowered = data.underpowered || data.pareto_status === "UNDERPOWERED"
    || metrics?.insufficient_discordant || metrics?.n_paired === 0
    || [...(metrics?.status_reasons ?? []), ...(gate?.reasons ?? [])].some((reason) => reason.startsWith("UNDERPOWERED"));
  return (
    <section className="wvi-kpi-card impact-collateral" aria-label={copy.collateralGate}>
      <h4>{copy.collateralGate}</h4>
      {(threshold || costs) && <div>
        <strong>{copy.collateralProbe}</strong>{" "}
        {threshold && <span className={exceeded ? "action-error" : "wvi-success"}>{copy[threshold]}</span>}
        {hasCost && costs && <div>{costs}</div>}
      </div>}
      {(provenance || data.mismatched_fields) && <div>
        <strong>{copy.provenanceLock}</strong>{" "}
        <span className={mismatch ? "action-error" : "d5-badge"}>{provenance ? copy[provenance] : copy.unavailable}</span>
        {fields.length > 0 && <div>{copy.mismatchedFields} — {fields.join(", ")}</div>}
      </div>}
      {(threshold || costs || hasCost) && <>
        <h5>{copy.pareto}</h5>
        <dl className="wvi-kpi-row impact-grid-2">
          <div><dt>{copy.targetGain}</dt><dd>{gain != null && Number.isFinite(gain) ? decimal.format(gain) : copy.unavailable}</dd></div>
          <div><dt>{copy.collateralCost}</dt><dd>{hasCost
            ? decimal.format(cost) : costs || copy.unavailable}</dd></div>
        </dl>
      </>}
      {underpowered && <p className="wvi-notice">{copy.underpowered}</p>}
    </section>
  );
}

function PairedMetrics({ copy, metrics, language, noiseBand }: {
  noiseBand?: number | null;
  copy: ImpactCopy; metrics: ImpactPairedMetrics; language: "en" | "vi";
}) {
  const percent = new Intl.NumberFormat(language, { style: "percent", maximumFractionDigits: 2 });
  const decimal = new Intl.NumberFormat(language, { maximumSignificantDigits: 5 });
  function interval(estimate: ImpactBootstrapInterval, format: Intl.NumberFormat) {
    if (estimate.ci_low == null || estimate.ci_high == null) return copy.unavailable;
    return `[${format.format(estimate.ci_low)}, ${format.format(estimate.ci_high)}]`;
  }
  function confidence(label: string, estimate: ImpactBootstrapInterval) {
    return label.replace("{confidence}", decimal.format((1 - estimate.alpha) * 100));
  }
  const { matrix, bootstrap_pass_rate, bootstrap_score } = metrics;
  return (
    <>
      <dl className="wvi-kpi-row impact-grid-2">
        {([
          ["pass_to_fail", metrics.regression_sample_ids],
          ["fail_to_pass", metrics.improvement_sample_ids],
        ] as const).map(([direction, ids]) => (
          <div className="wvi-kpi-card" key={direction}>
            <dt><strong className={direction === "pass_to_fail" ? "impact-warning" : "impact-success"}>{copy[direction]} {matrix[direction]}</strong></dt>
            <dd>
              {ids?.length ? ids.join(", ") : matrix[direction] ? copy.unavailable : "—"}
              {ids?.length > 0 && ids.length < matrix[direction] && " …"}
            </dd>
          </div>
        ))}
      </dl>
      <ImpactTable label={copy.pairedMatrix}>
        <thead><tr>
          <th scope="col">{copy.baseline} / {copy.candidate}</th>
          <th scope="col">{copy.pass}</th><th scope="col">{copy.fail}</th>
        </tr></thead>
        <tbody>
          <tr><th scope="row">{copy.pass}</th>
            <td aria-label={`${copy.pass_to_pass} ${matrix.pass_to_pass}`}>{matrix.pass_to_pass}</td>
            <td className="impact-warning" aria-label={`${copy.pass_to_fail} ${matrix.pass_to_fail}`}>{matrix.pass_to_fail}</td>
          </tr>
          <tr><th scope="row">{copy.fail}</th>
            <td className="impact-success" aria-label={`${copy.fail_to_pass} ${matrix.fail_to_pass}`}>{matrix.fail_to_pass}</td>
            <td aria-label={`${copy.fail_to_fail} ${matrix.fail_to_fail}`}>{matrix.fail_to_fail}</td>
          </tr>
        </tbody>
      </ImpactTable>
      <dl className="wvi-kpi-row impact-grid-4">
        <div className="wvi-kpi-card"><dt>{copy.pairedSamples}</dt><dd>{metrics.n_paired}</dd></div>
        {metrics.n_clusters != null && <div className="wvi-kpi-card"><dt>{copy.sources}</dt><dd>{metrics.n_clusters}</dd></div>}
        {metrics.coverage_ratio != null && <div className="wvi-kpi-card"><dt>{copy.coverage}</dt><dd>{percent.format(metrics.coverage_ratio)}</dd></div>}
        {noiseBand != null && <div className="wvi-kpi-card"><dt>{copy.noiseBand}</dt><dd>{percent.format(noiseBand)}</dd></div>}
        <div className="wvi-kpi-card"><dt>{copy.mcnemar}</dt><dd>{decimal.format(metrics.mcnemar.p_value)}</dd></div>
        <div className="wvi-kpi-card">
          <dt>{confidence(copy.bootstrapPassRate, bootstrap_pass_rate)}</dt>
          <dd>{interval(bootstrap_pass_rate, percent)}</dd>
        </div>
        <div className="wvi-kpi-card">
          <dt>{confidence(copy.bootstrapScore, bootstrap_score)}</dt>
          <dd>{interval(bootstrap_score, decimal)}</dd>
        </div>
      </dl>
    </>
  );
}

function XrayMetrics({ copy, result, inspections }: {
  copy: ImpactCopy;
  result: ImpactXrayResult;
  inspections: Partial<Record<"baseline" | "candidate", ImpactXrayInspection>>;
}) {
  const diff = "baseline_digest" in result ? result : null;
  const checkpoints = "source_digest" in result ? { candidate: result } : inspections;
  const compatibility = diff?.adapter_compatibility;
  const tensors = diff?.top_changed_tensors ?? [];
  return (
    <>
      {diff && <dl className="wvi-kpi-row impact-grid-3">
        <div className="wvi-kpi-card"><dt>{copy.changedTensors}</dt><dd>{diff.changed_tensor_count}</dd></div>
        <div className="wvi-kpi-card"><dt>{copy.maxRelativeDelta}</dt><dd>{diff.max_relative_delta ?? copy.unavailable}</dd></div>
        <div className="wvi-kpi-card"><dt>{copy.meanRelativeDelta}</dt><dd>{diff.mean_relative_delta ?? copy.unavailable}</dd></div>
      </dl>}
      <ImpactTable label={copy.tensorCount}>
        <thead><tr>
          <th scope="col">{copy.tensorName}</th><th scope="col">{copy.tensorCount}</th>
          <th scope="col">{copy.nanTensors}</th><th scope="col">{copy.infTensors}</th>
        </tr></thead>
        <tbody>
          {(diff ? ["baseline", "candidate"] as const : ["candidate"] as const).map((side) => (
            <tr key={side}>
              <th scope="row">{copy[side]}</th>
              <td>{checkpoints[side]?.tensor_count ?? copy.unavailable}</td>
              <td>{checkpoints[side]?.nan_tensor_count ?? copy.unavailable}</td>
              <td>{checkpoints[side]?.inf_tensor_count ?? copy.unavailable}</td>
            </tr>
          ))}
        </tbody>
      </ImpactTable>
      {Object.values(checkpoints).some((checkpoint) => checkpoint.nan_tensor_count > 0 || checkpoint.inf_tensor_count > 0)
        && <p className="wvi-notice" role="alert">{copy.invalidTensorValues}</p>}
      {tensors.length > 0 && <ImpactTable label={copy.topTensors}>
        <thead><tr>
          <th scope="col">{copy.tensorName}</th><th scope="col">{copy.relativeDelta}</th>
          <th scope="col">{copy.maxAbsDelta}</th><th scope="col">{copy.cosine}</th>
        </tr></thead>
        <tbody>{tensors.map((tensor) => <tr key={tensor.name}>
          <th scope="row"><code>{tensor.name}</code></th>
          <td>{tensor.relative_delta ?? copy.unavailable}</td>
          <td>{tensor.max_abs_delta ?? copy.unavailable}</td>
          <td>{tensor.cosine_similarity ?? copy.unavailable}</td>
        </tr>)}</tbody>
      </ImpactTable>}
      {compatibility && <div className="wvi-notice">
        <strong>{copy.adapterCompatibility}</strong>{" "}
        <span className="d5-badge">{compatibility.compatible ? copy.compatible : copy.incompatible}</span>
        <ul>
          <li>{copy.missingModules} ({compatibility.missing_modules.length})</li>
          <li>{copy.dimensionMismatches} ({compatibility.dimension_mismatches.length})</li>
          <li>{copy.unpairedModules} ({compatibility.unpaired_modules.length})</li>
        </ul>
      </div>}
    </>
  );
}

function ImpactStep({ number, title, hasArtifacts, forceOpen, prerequisite, children }: {
  number: number;
  title: string;
  hasArtifacts: boolean;
  forceOpen: boolean;
  prerequisite: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(forceOpen || hasArtifacts);
  useEffect(() => { setOpen(forceOpen || hasArtifacts); }, [forceOpen, hasArtifacts]);

  return (
    <details className="d5-panel impact-step" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="impact-tui-legend">
        {number}. {title}
        {!hasArtifacts && <span className="impact-prerequisite">{prerequisite}</span>}
      </summary>
      <div className="studio-stack impact-step-body">{children}</div>
    </details>
  );
}

type DecisionBucket = "fixed" | "regressed" | "unchecked";

function tierToScoreSource(evalRun?: ImpactEvalRun): ImpactScoreSource | null {
  if (!evalRun) return null;
  if (evalRun.verification_tier === "REPORT_ONLY_UNVERIFIED") return "user_imported";
  const raw = evalRun.metadata?.score_source;
  if (raw === "live_eval" || raw === "machine_run" || raw === "user_imported") return raw;
  if (evalRun.verification_tier === "VERIFIED_LOCAL") return "live_eval";
  if (evalRun.verification_tier === "VERIFIED_HARNESS") return "machine_run";
  return "user_imported";
}

function resolveScoreSource(
  metrics: ImpactPairedMetrics | null,
  gate: ImpactGateResult | null,
  baselineEval?: ImpactEvalRun,
  candidateEval?: ImpactEvalRun,
): ImpactScoreSource {
  const baseSrc = tierToScoreSource(baselineEval);
  const candSrc = tierToScoreSource(candidateEval);
  if (baseSrc === "user_imported" || candSrc === "user_imported") return "user_imported";
  const explicit = metrics?.score_source ?? metrics?.score_provenance?.effective ?? gate?.score_source;
  if (explicit === "live_eval" || explicit === "machine_run" || explicit === "user_imported") return explicit;
  if (baseSrc === "machine_run" || candSrc === "machine_run") return "machine_run";
  if (baseSrc === "live_eval" && candSrc === "live_eval") return "live_eval";
  return "user_imported";
}

function DecisionCounters({
  copy,
  metrics,
  scoreSource,
  activeBucket,
  onSelectBucket,
}: {
  copy: ImpactCopy;
  metrics: ImpactPairedMetrics;
  scoreSource: ImpactScoreSource;
  activeBucket: DecisionBucket | null;
  onSelectBucket: (bucket: DecisionBucket) => void;
}) {
  const fixedCount = metrics.summary_counts?.fixed ?? metrics.matrix.fail_to_pass;
  const regressedCount = metrics.summary_counts?.regressed ?? metrics.matrix.pass_to_fail;
  const uncheckedCount =
    metrics.summary_counts?.unchecked
    ?? ((metrics.unmatched_baseline_count ?? 0) + (metrics.unmatched_candidate_count ?? 0));
  const buttons: { id: DecisionBucket; label: string; count: number; tone: string }[] = [
    { id: "fixed", label: copy.fixedCount, count: fixedCount, tone: "impact-success" },
    { id: "regressed", label: copy.regressedCount, count: regressedCount, tone: "impact-warning" },
    { id: "unchecked", label: copy.uncheckedCount, count: uncheckedCount, tone: "" },
  ];
  return (
    <div className="impact-counters-bar" role="group" aria-label={copy.impactCountersLabel}>
      {buttons.map((item) => (
        <button
          key={item.id}
          type="button"
          className={`secondary-action impact-counter-btn ${item.tone}`.trim()}
          aria-pressed={activeBucket === item.id}
          data-bucket={item.id}
          onClick={() => onSelectBucket(item.id)}
        >
          <span>{item.label}</span>{" "}
          <strong>{item.count}</strong>
        </button>
      ))}
      <span
        className={`d5-badge impact-provenance-badge${scoreSource === "user_imported" ? " impact-warning" : " impact-success"}`}
        data-score-source={scoreSource}
      >
        {copy.scoreSourceLabel}: {copy[`scoreSource_${scoreSource}`]} (<code>{scoreSource}</code>)
      </span>
    </div>
  );
}

function CaseDrilldown({
  copy,
  bucket,
  metrics,
  onClose,
  onSendCase,
}: {
  copy: ImpactCopy;
  bucket: DecisionBucket;
  metrics: ImpactPairedMetrics;
  onClose: () => void;
  onSendCase: (sampleId: string, bucket: DecisionBucket) => void;
}) {
  const sampleIds =
    bucket === "fixed"
      ? (metrics.improvement_sample_ids ?? [])
      : bucket === "regressed"
        ? (metrics.regression_sample_ids ?? [])
        : (metrics.unchecked_sample_ids ?? []);
  const bucketLabel =
    bucket === "fixed" ? copy.fixedCount : bucket === "regressed" ? copy.regressedCount : copy.uncheckedCount;
  const allowSend = bucket === "regressed" || bucket === "unchecked";
  return (
    <section className="wvi-kpi-card impact-drilldown" aria-label={copy.drilldownTitle}>
      <div className="d5-toolbar">
        <h4>{copy.drilldownTitle} — {bucketLabel} ({sampleIds.length})</h4>
        <button type="button" className="secondary-action" onClick={onClose}>{copy.closeDrilldown}</button>
      </div>
      {sampleIds.length === 0 ? (
        <p className="d5-subcopy">{copy.drilldownEmpty}</p>
      ) : (
        <ImpactTable label={copy.drilldownTitle}>
          <thead><tr>
            <th scope="col">{copy.caseIdCol}</th>
            <th scope="col">{copy.promptCol}</th>
            <th scope="col">{copy.outcomeCol}</th>
            {allowSend && <th scope="col">{copy.sendToBehaviorLab}</th>}
          </tr></thead>
          <tbody>
            {sampleIds.map((sampleId) => {
              const detail = metrics.sample_details?.[sampleId];
              const promptText = detail?.prompt?.trim() || copy.noPromptRecorded;
              const outcomeText =
                bucket === "unchecked"
                  ? (detail?.missing_side === "baseline" ? copy.missingBaseline : copy.missingCandidate)
                  : bucket === "regressed"
                    ? copy.pass_to_fail
                    : copy.fail_to_pass;
              return (
                <tr key={sampleId}>
                  <th scope="row"><code>{sampleId}</code></th>
                  <td>{promptText}</td>
                  <td>{outcomeText}</td>
                  {allowSend && (
                    <td>
                      <button
                        type="button"
                        className="secondary-action"
                        onClick={() => onSendCase(sampleId, bucket)}
                      >
                        {copy.sendToBehaviorLab}
                      </button>
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </ImpactTable>
      )}
    </section>
  );
}

export function ForgeImpactPanel({
  clearNonce = 0,
  onSendToBehaviorLab,
}: {
  clearNonce?: number;
  onSendToBehaviorLab?: (draft: NewBehaviorFlagDraft) => void;
}) {
  const { language, t } = useI18n();
  const copy = impactStrings(language);
  const artifactTargets = useId();
  const [inventory, setInventory] = useState(emptyInventory);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<{ cause: unknown } | null>(null);
  const [inputError, setInputError] = useState<"invalidScales" | "invalidGate" | "xraySourceChanged" | null>(null);
  const [xray, setXray] = useState<ImpactXrayResult | null>(null);
  const [inspections, setInspections] = useState<Partial<Record<"baseline" | "candidate", ImpactXrayInspection>>>({});
  const [sampleCount, setSampleCount] = useState<number | null>(null);
  const [latestComparison, setLatestComparison] = useState<ImpactComparison | null>(null);
  const [band, setBand] = useState("");
  const [coverage, setCoverage] = useState("");
  const [significance, setSignificance] = useState(false);
  const evidence = {
    aaNoiseBand: band === "" ? undefined : Number(band),
    minCoverageRatio: coverage === "" ? undefined : Number(coverage),
  };
  const [comparisonId, setComparisonId] = useState("");
  const [releaseArtifactId, setReleaseArtifactId] = useState("");
  const [gate, setGate] = useState<ImpactGateResult | null>(null);
  const [sweepEnabled, setSweepEnabled] = useState(true);
  const [sweep, setSweep] = useState<ImpactSweepResult["sweep"] | null>(null);
  const [report, setReport] = useState<ImpactReportResult | null>(null);
  const [activeBucket, setActiveBucket] = useState<DecisionBucket | null>(null);
  const [activeStep, setActiveStep] = useState<"all" | "import" | "xray" | "regression" | "sweep" | "report">("all");

  useEffect(() => {
    let active = true;
    void desktopIpc.impactListArtifacts()
      .then((data) => { if (active) setInventory(data); })
      .catch((cause: unknown) => { if (active) setError({ cause }); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    setXray(null);
    setInspections({});
    setSampleCount(null);
    setComparisonId("");
    setGate(null);
    setSweep(null);
    setReport(null);
    setActiveBucket(null);
    setError(null);
    setInputError(null);
  }, [clearNonce]);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError(null);
    setInputError(null);
    try { await action(); }
    catch (cause) { setError({ cause }); }
    finally { setBusy(false); }
  }

  function submit(event: FormEvent<HTMLFormElement>, action: (data: FormData) => Promise<void>) {
    event.preventDefault();
    if (busy) return;
    const data = new FormData(event.currentTarget);
    void run(() => action(data));
  }

  async function refresh() {
    setGate(null);
    setReport(null);
    setInventory(await desktopIpc.impactListArtifacts());
  }

  async function importArtifact(data: FormData) {
    const { artifact } = await desktopIpc.impactImportArtifact({
      path: field(data, "path"),
      kind: (field(data, "kind") || undefined) as ImpactArtifactKind | undefined,
      family: (field(data, "family") || undefined) as ImpactModelFamily | undefined,
      trainer: (field(data, "trainer") || undefined) as ImpactTrainer | undefined,
      baseId: field(data, "base") || undefined,
      strictPin: data.has("strictPin"),
    });
    setInventory((prev) => ({
      ...prev, artifacts: [artifact, ...prev.artifacts.filter((item) => item.artifact_id !== artifact.artifact_id)],
    }));
  }

  async function runXray(data: FormData) {
    setXray(null);
    setInspections({});
    const target = field(data, "target");
    const baseline = field(data, "baseline");
    const result = await desktopIpc.impactXray({ target, baseline: baseline || undefined });
    setXray(result);
    if (!baseline || !("baseline_digest" in result)) return;

    // The diff does not include NaN/Inf counts. Check both matching snapshots separately.
    const baselineInfo = await desktopIpc.impactXray({ target: baseline });
    const candidateInfo = target === baseline ? baselineInfo : await desktopIpc.impactXray({ target });
    if (!("source_digest" in baselineInfo) || !("source_digest" in candidateInfo)
      || baselineInfo.source_digest !== result.baseline_digest || candidateInfo.source_digest !== result.candidate_digest) {
      setInputError("xraySourceChanged");
      return;
    }
    setInspections({ baseline: baselineInfo, candidate: candidateInfo });
  }

  async function ingestEvaluation(data: FormData) {
    setSampleCount(null);
    const threshold = field(data, "threshold");
    const result = await desktopIpc.impactIngestEval({
      artifactId: field(data, "artifact"),
      reportPath: field(data, "reportPath"),
      platform: field(data, "platform") || undefined,
      split: (field(data, "split") || undefined) as ImpactSplit | undefined,
      metric: field(data, "metric") || undefined,
      threshold: threshold ? Number(threshold) : undefined,
      trainDigests: field(data, "trainDigests") || undefined,
    });
    setInventory((prev) => ({
      ...prev, eval_runs: [result.eval_run, ...prev.eval_runs.filter((item) => item.eval_id !== result.eval_run.eval_id)],
    }));
    setSampleCount(result.sample_count);
  }

  function chooseComparison(id: string) {
    setComparisonId(id);
    setGate(null);
    setReport(null);
    setActiveBucket(null);
  }

  async function compare(data: FormData) {
    chooseComparison("");
    const result = await desktopIpc.impactCompare({
      ...evidence,
      baselineEvalId: field(data, "baselineEval"),
      candidateEvalId: field(data, "candidateEval"),
      releaseArtifactId: releaseArtifactId || undefined,
    });
    setLatestComparison(result);
    chooseComparison(result.comparison_id);
    await refresh();
  }

  async function runGate() {
    setGate(null);
    const result = await desktopIpc.impactGate({
      comparisonId, releaseArtifactId: releaseArtifactId || undefined, ...evidence,
      requireStatSigImprovement: significance || undefined,
    });
    if (result?.schema !== "dataforge.impact.gate.v1"
      || !Object.hasOwn(gateExitCodes, result.verdict)
      || result.exit_code !== gateExitCodes[result.verdict]
      || result.comparison_id !== comparisonId
      || typeof result.release_artifact_verified !== "boolean"
      || !Array.isArray(result.reasons) || result.reasons.some((reason) => typeof reason !== "string")) {
      setInputError("invalidGate");
      return;
    }
    setGate(result);
  }

  async function runSweep(data: FormData) {
    setSweep(null);
    const scales = field(data, "scales").split(",").map((item) => item.trim());
    if (scales.length > 32 || scales.some((scale) => !/^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(scale)
      || !Number.isFinite(Number(scale)))) {
      setInputError("invalidScales");
      return;
    }
    const artifactId = field(data, "artifact");
    const enabled = data.has("enabled");
    const previous = inventory.artifacts.find((artifact) => artifact.artifact_id === artifactId);
    setGate(null);
    setReport(null);
    const result = await desktopIpc.impactLoraSweep({ artifactId, scales: scales.join(","), disabled: !enabled });
    setSweep(result.sweep);
    const changed = previous && (previous.adapter_enabled !== enabled
      || scales.some((scale) => Number(scale) !== previous.lora_scale));
    setInventory((prev) => ({
      ...prev,
      artifacts: prev.artifacts.map((item) => item.artifact_id === artifactId ? result.artifact : item),
      eval_runs: prev.eval_runs.map((item) => changed && item.artifact_id === artifactId ? { ...item, stale: true } : item),
    }));
    await refresh();
  }

  async function exportReport(data: FormData) {
    setReport(null);
    setReport(await desktopIpc.impactExportReport({
      comparisonId,
      releaseArtifactId: releaseArtifactId || undefined,
      outputDir: field(data, "outputDir") || undefined,
      stem: field(data, "stem") || undefined,
    }));
  }

  const { artifacts, eval_runs: evals, comparisons } = inventory;
  const stepPrerequisites = { hasArtifacts: artifacts.length > 0, prerequisite: copy.artifactPrerequisite };
  const recent = latestComparison?.comparison_id === comparisonId ? latestComparison : null;
  const selected = recent ?? comparisons.find((item) => item.comparison_id === comparisonId);
  const isStale = selected && evals.some((item) =>
    item.stale && (item.eval_id === selected.baseline_eval_id || item.eval_id === selected.candidate_eval_id));
  const status = isStale && selected.status !== "NOT_COMPARABLE" ? "STALE" : selected?.status;
  const metrics = recent ?? (selected && "metrics" in selected ? selected.metrics : null);
  const baselineEval = selected ? evals.find((item) => item.eval_id === selected.baseline_eval_id) : undefined;
  const candidateEval = selected ? evals.find((item) => item.eval_id === selected.candidate_eval_id) : undefined;
  const candidateArtifact = candidateEval ? artifacts.find((item) => item.artifact_id === candidateEval.artifact_id) : undefined;
  const scoreSource = resolveScoreSource(metrics, gate, baselineEval, candidateEval);

  function toggleBucket(bucket: DecisionBucket) {
    setActiveBucket((prev) => (prev === bucket ? null : bucket));
  }

  function handleSendCaseToBehaviorLab(sampleId: string, bucket: DecisionBucket) {
    if (!selected || !metrics) return;
    const detail = metrics.sample_details?.[sampleId];
    const promptText = detail?.prompt?.trim() || sampleId;
    const badOutput =
      detail?.candidate_output?.trim()
      || (bucket === "unchecked"
        ? (detail?.missing_side === "baseline" ? copy.missingBaseline : copy.missingCandidate)
        : copy.pass_to_fail);
    const modelId = candidateArtifact?.artifact_id ?? candidateEval?.artifact_id ?? "unknown-candidate";
    const metaDigest = candidateEval?.metadata?.artifact_digest;
    const modelSha256 =
      candidateArtifact?.content_digest
      ?? (typeof metaDigest === "string" && metaDigest ? metaDigest : "unknown");
    const draft: NewBehaviorFlagDraft = {
      origin: "forge_impact",
      prompt: promptText,
      badOutput,
      task: sampleId,
      modelId,
      modelSha256,
      runtimeAttestation: {
        origin: "forge_impact",
        comparison_id: selected.comparison_id,
        baseline_eval_id: selected.baseline_eval_id,
        candidate_eval_id: selected.candidate_eval_id,
        score_source: scoreSource,
        bucket,
        sample_id: sampleId,
      },
    };
    if (onSendToBehaviorLab) {
      onSendToBehaviorLab(draft);
    } else {
      flagBehaviorResponse(draft);
    }
  }
  const artifactOptions = artifacts.map((item) => <option key={item.artifact_id} value={item.artifact_id}>{item.artifact_id}</option>);
  const evalOptions = evals.map((item) => (
    <option key={item.eval_id} value={item.eval_id}>{item.eval_id} · {item.artifact_id}{item.stale ? ` (${copy.STALE})` : ""}</option>
  ));
  const staleArtifacts = new Set(evals.filter((item) => item.stale).map((item) => item.artifact_id));

  const showStep = (step: "import" | "xray" | "regression" | "sweep" | "report") => activeStep === "all" || activeStep === step;
  const stepTabs: { id: typeof activeStep; label: string }[] = language === "vi"
    ? [
      { id: "all", label: "Tất cả (5 bước)" },
      { id: "import", label: "1. Tạo phẩm" },
      { id: "xray", label: "2. X-Ray" },
      { id: "regression", label: "3. So sánh & CI Gate" },
      { id: "sweep", label: "4. Quét LoRA" },
      { id: "report", label: "5. Xuất báo cáo" },
    ]
    : [
      { id: "all", label: "All (5 steps)" },
      { id: "import", label: "1. Artifacts" },
      { id: "xray", label: "2. X-Ray" },
      { id: "regression", label: "3. Regression & Gate" },
      { id: "sweep", label: "4. LoRA Sweep" },
      { id: "report", label: "5. Export Report" },
    ];

  return (
    <div className="impact-page ft-layout">
      <header className="impact-header">
        <div className="df-subtabs" role="tablist" aria-label={copy.tabLabel}>
          {stepTabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeStep === tab.id}
              className={`df-subtab${activeStep === tab.id ? " active" : ""}`}
              onClick={() => setActiveStep(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </header>
      {busy && <p className="d5-subcopy" role="status">{copy.busy}</p>}
      {(inputError || error) && <p className="action-error" role="alert">
        {inputError ? copy[inputError] : formatStudioError(error?.cause, t)}
      </p>}

      {showStep("import") && <section className="d5-panel">
        <h2 className="impact-tui-legend"><span aria-hidden="true">1. </span>{copy.importTitle}</h2>
        <form className="studio-stack impact-form" onSubmit={(event) => submit(event, importArtifact)}>
          <div className="studio-form-grid impact-grid-3">
            <Field label={copy.artifactPath}><input name="path" placeholder="runs/my_adapter" required /></Field>
            <Field label={copy.kind}><select name="kind"><option value="">{copy.auto}</option>
              {artifactKinds.map((kind) => <option key={kind} value={kind}>{copy[kind]}</option>)}
            </select></Field>
            <Field label={copy.family}><select name="family" defaultValue="text_llm">
              {families.map((family) => <option key={family} value={family}>{copy[family]}</option>)}
            </select></Field>
            <Field label={copy.trainer}><select name="trainer" defaultValue="unknown">
              {trainers.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              <option value="generic_hf">{copy.generic_hf}</option>
              <option value="unknown">{copy.unknown}</option>
            </select></Field>
            <Field label={copy.baseArtifact}><select name="base"><option value="">{copy.choose}</option>{artifactOptions}</select></Field>
            <label className="studio-checkbox"><input type="checkbox" name="strictPin" />{copy.strictPin}</label>
          </div>
          <div className="d5-actions">
            <button className="primary-action" disabled={busy}>{copy.importArtifact}</button>
            <button className="secondary-action" type="button" disabled={busy} onClick={() => void run(refresh)}>{copy.refresh}</button>
          </div>
        </form>
        {artifacts.length === 0 ? (!busy && <p className="d5-subcopy">{copy.noArtifacts}</p>) : (
          <ImpactTable label={copy.artifactList}>
            <thead><tr>
              <th scope="col">{copy.artifactId}</th><th scope="col">{copy.digest}</th>
              <th scope="col">{copy.baseArtifact}</th><th scope="col">{copy.loraScale}</th><th scope="col">{copy.state}</th>
            </tr></thead>
            <tbody>{artifacts.map((item) => <tr key={item.artifact_id}>
              <th scope="row"><code title={item.source_path}>{item.artifact_id}</code></th>
              <td><code>{item.content_digest}</code></td>
              <td><code>{item.base_artifact_id ?? item.base_model_name_or_path ?? copy.unavailable}</code></td>
              <td>{item.artifact_kind === "peft_lora_adapter"
                ? <>{item.lora_scale} <span className="d5-badge">{item.adapter_enabled ? copy.enabled : copy.disabled}</span></>
                : copy.unavailable}</td>
              <td><span className="d5-badge">{staleArtifacts.has(item.artifact_id) ? copy.hasStaleEvals : copy.active}</span></td>
            </tr>)}</tbody>
          </ImpactTable>
        )}
      </section>}

      {showStep("xray") && <ImpactStep forceOpen={activeStep !== "all"} number={2} title={copy.xrayTitle} {...stepPrerequisites}>
        <p className="d5-subcopy">{copy.xrayHelp}</p>
        <form className="studio-stack impact-form" onSubmit={(event) => submit(event, runXray)}>
          <datalist id={artifactTargets}>{artifactOptions}</datalist>
          <div className="studio-form-grid impact-grid-2">
            <Field label={copy.xrayBaseline}><input name="baseline" list={artifactTargets} /></Field>
            <Field label={copy.xrayTarget}><input name="target" list={artifactTargets} required /></Field>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy}>{copy.runXray}</button></div>
        </form>
        {xray && <XrayMetrics copy={copy} result={xray} inspections={inspections} />}
      </ImpactStep>}

      {showStep("regression") && <ImpactStep forceOpen={activeStep !== "all"} number={3} title={copy.regressionTitle} {...stepPrerequisites}>
        <form className="studio-stack impact-form" onSubmit={(event) => submit(event, ingestEvaluation)}>
          <h3 className="impact-subhead">3A · {copy.ingestTitle}</h3>
          <div className="studio-form-grid impact-grid-4">
            <Field label={copy.artifactId}><select name="artifact" required><option value="">{copy.choose}</option>{artifactOptions}</select></Field>
            <Field label={copy.reportPath}><input name="reportPath" placeholder="evals/viqa_report.json" required /></Field>
            <Field label={copy.platform}><input name="platform" placeholder="local-mlx" /></Field>
            <Field label={copy.split}><select name="split"><option value="">{copy.unknown}</option>
              <option value="held_out">{copy.held_out}</option><option value="dev">{copy.dev}</option>
            </select></Field>
            <Field label={copy.metric}><input name="metric" placeholder="exact_match" /></Field>
            <Field label={copy.threshold}><input name="threshold" placeholder="0.5" type="number" step="any" min="0" /></Field>
            <Field label={copy.trainDigests}><input name="trainDigests" placeholder="data/train_digests.json" /></Field>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy || artifacts.length === 0}>{copy.ingestEval}</button></div>
        </form>
        {sampleCount !== null && <p className="d5-subcopy" role="status">{copy.sampleCount} ({sampleCount})</p>}

        <form className="studio-stack impact-form impact-divider" onSubmit={(event) => submit(event, compare)}>
          <h3 className="impact-subhead">3B · {language === "vi" ? "So sánh đánh giá" : "Compare evaluations"}</h3>
          <div className="studio-form-grid impact-grid-5">
            <Field label={language === "vi" ? "Biên nhiễu A/A (tùy chọn)" : "A/A noise band (optional)"}>
              <input type="number" min="0" step="any" value={band} disabled={busy}
                onChange={(event) => { setBand(event.target.value); setGate(null); }} />
            </Field>
            <Field label={language === "vi" ? "Tỷ lệ bao phủ tối thiểu (0–1)" : "Minimum coverage ratio (0–1)"}>
              <input type="number" min="0" max="1" step="any" value={coverage} disabled={busy}
                onChange={(event) => { setCoverage(event.target.value); setGate(null); }} />
            </Field>
            <Field label={copy.evalBaseline}><select name="baselineEval" required><option value="">{copy.choose}</option>{evalOptions}</select></Field>
            <Field label={copy.evalCandidate}><select name="candidateEval" required><option value="">{copy.choose}</option>{evalOptions}</select></Field>
            <Field label={copy.releaseArtifact}><select value={releaseArtifactId} onChange={(event) => {
              setReleaseArtifactId(event.target.value);
              setGate(null);
              setReport(null);
            }} disabled={busy}><option value="">{copy.choose}</option>{artifactOptions}</select></Field>
          </div>
          <div className="d5-actions impact-comparison">
            <button className="primary-action" disabled={busy || evals.length < 2}>{copy.compare}</button>
            <Field label={copy.savedComparison}><select value={comparisonId} disabled={busy} onChange={(event) => chooseComparison(event.target.value)}>
              <option value="">{copy.choose}</option>
              {latestComparison && !comparisons.some((item) => item.comparison_id === latestComparison.comparison_id)
                && <option value={latestComparison.comparison_id}>{latestComparison.comparison_id}</option>}
              {comparisons.map((item) => <option key={item.comparison_id} value={item.comparison_id}>{item.comparison_id}</option>)}
            </select></Field>
            {status && <div role="status"><span className="d5-badge">{copy[status]}</span></div>}
          </div>
        </form>
        {metrics && <>
          <DecisionCounters
            copy={copy}
            metrics={metrics}
            scoreSource={scoreSource}
            activeBucket={activeBucket}
            onSelectBucket={toggleBucket}
          />
          {scoreSource === "user_imported" && (
            <p className="d5-subcopy" role="note">{copy.scoreSourceNoteImported}</p>
          )}
          {activeBucket && (
            <CaseDrilldown
              copy={copy}
              bucket={activeBucket}
              metrics={metrics}
              onClose={() => setActiveBucket(null)}
              onSendCase={handleSendCaseToBehaviorLab}
            />
          )}
          {metrics.status_reasons.length > 0 && <ul className="d5-subcopy">
            {metrics.status_reasons.map((reason, index) => <li key={index}>{reason}</li>)}
          </ul>}
          {metrics.aggregation_mode === "all_trials_mean" && <p>{copy.allTrials}</p>}
          <PairedMetrics copy={copy} metrics={metrics} language={language}
            noiseBand={gate?.policy?.aa_noise_band ?? metrics.aa_noise_band} />
        </>}

        {selected && <CollateralGate copy={copy} language={language} gate={gate} comparison={selected} metrics={metrics} />}
        <h3 className="impact-subhead impact-divider">{language === "vi" ? "Cổng kiểm tra CI" : "CI Gate"}</h3>
        <div className="d5-actions impact-gate-actions">
          <label className="studio-checkbox"><input type="checkbox" checked={significance} disabled={busy}
            onChange={(event) => { setSignificance(event.target.checked); setGate(null); }} />
            {language === "vi" ? "Yêu cầu cải thiện có ý nghĩa thống kê" : "Require statistically significant improvement"}
          </label>
          <button className="primary-action" type="button" onClick={() => void run(runGate)} disabled={busy || !selected || Number(band) < 0 || Number(coverage) < 0 || Number(coverage) > 1}>{copy.runGate}</button>
        </div>
        {gate && <div className={`impact-verdict impact-verdict-${gate.verdict === "INCONCLUSIVE" ? "warn" : gate.verdict.toLowerCase()}`} role="status">
          <strong>{copy.gateTitle}</strong> <span className="d5-badge">{copy[gate.verdict]}</span>
          {" "}
          <span
            className={`d5-badge impact-provenance-badge${scoreSource === "user_imported" ? " impact-warning" : " impact-success"}`}
            data-score-source={scoreSource}
          >
            {copy.scoreSourceLabel}: {copy[`scoreSource_${scoreSource}`]} (<code>{scoreSource}</code>)
          </span>
          <div>{gate.release_artifact_verified ? copy.releaseVerified : copy.releaseUnverified}</div>
          {gate.reasons.length > 0 && <ul>{gate.reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul>}
        </div>}
      </ImpactStep>}

      {showStep("sweep") && <ImpactStep forceOpen={activeStep !== "all"} number={4} title={copy.sweepTitle} {...stepPrerequisites}>
        <p className="d5-subcopy impact-warning">{copy.sweepNotice}</p>
        <form className="studio-stack impact-form" onSubmit={(event) => submit(event, runSweep)}>
          <div className="studio-form-grid impact-grid-3">
            <Field label={copy.sweepArtifact}><select name="artifact" required onChange={(event) => {
              const adapter = artifacts.find((item) => item.artifact_id === event.target.value);
              setSweepEnabled(adapter?.adapter_enabled ?? true);
            }}><option value="">{copy.choose}</option>
              {artifacts.filter((item) => item.artifact_kind === "peft_lora_adapter").map((item) =>
                <option key={item.artifact_id} value={item.artifact_id}>{item.artifact_id}</option>)}
            </select></Field>
            <Field label={copy.sweepScales}><input name="scales" defaultValue="0, 0.5, 1" required /></Field>
            <label className="studio-checkbox"><input type="checkbox" name="enabled" checked={sweepEnabled} onChange={(event) => setSweepEnabled(event.target.checked)} />{copy.sweepEnabled}</label>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy || !artifacts.some((item) => item.artifact_kind === "peft_lora_adapter")}>{copy.runSweep}</button></div>
        </form>
        {sweep && <ImpactTable label={copy.sweepPoints}>
          <thead><tr><th scope="col">{copy.loraScale}</th><th scope="col">{copy.effectiveScale}</th></tr></thead>
          <tbody>{sweep.points.map((point, index) => <tr key={index}>
            <th scope="row">{point.scale}</th><td>{point.effective_scale}</td>
          </tr>)}</tbody>
        </ImpactTable>}
      </ImpactStep>}

      {showStep("report") && <ImpactStep forceOpen={activeStep !== "all"} number={5} title={copy.reportTitle} {...stepPrerequisites}>
        <form className="studio-stack impact-form" onSubmit={(event) => submit(event, exportReport)}>
          <div className="studio-form-grid impact-grid-2">
            <Field label={copy.reportOutputDir}><input name="outputDir" /></Field>
            <Field label={copy.reportStem}><input name="stem" /></Field>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy || !selected}>{copy.exportReport}</button></div>
        </form>
        {report && <div className="impact-output" role="status">
          <div>{copy.jsonPath} <code>{report.json_path}</code></div>
          <div>{copy.htmlPath} <code>{report.html_path}</code></div>
        </div>}
      </ImpactStep>}
    </div>
  );
}
