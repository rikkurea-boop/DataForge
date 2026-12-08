import { useEffect, useId, useState, type FormEvent, type ReactNode } from "react";
import {
  desktopIpc,
  type ImpactArtifactKind,
  type ImpactBootstrapInterval,
  type ImpactComparison,
  type ImpactGateResult,
  type ImpactInventory,
  type ImpactModelFamily,
  type ImpactPairedMetrics,
  type ImpactReportResult,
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

function PairedMetrics({ copy, metrics, language }: {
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
      <ImpactTable label={copy.pairedMatrix}>
        <thead><tr>
          <th scope="col">{copy.baseline} / {copy.candidate}</th>
          <th scope="col">{copy.pass}</th><th scope="col">{copy.fail}</th>
        </tr></thead>
        <tbody>
          <tr><th scope="row">{copy.pass}</th>
            <td aria-label={`${copy.pass_to_pass} ${matrix.pass_to_pass}`}>{matrix.pass_to_pass}</td>
            <td aria-label={`${copy.pass_to_fail} ${matrix.pass_to_fail}`}>{matrix.pass_to_fail}</td>
          </tr>
          <tr><th scope="row">{copy.fail}</th>
            <td aria-label={`${copy.fail_to_pass} ${matrix.fail_to_pass}`}>{matrix.fail_to_pass}</td>
            <td aria-label={`${copy.fail_to_fail} ${matrix.fail_to_fail}`}>{matrix.fail_to_fail}</td>
          </tr>
        </tbody>
      </ImpactTable>
      <dl className="wvi-kpi-row">
        <div className="wvi-kpi-card"><dt>{copy.pairedSamples}</dt><dd>{metrics.n_paired}</dd></div>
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
      {diff && <dl className="wvi-kpi-row">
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

function ImpactStep({ number, title, hasArtifacts, prerequisite, children }: {
  number: number;
  title: string;
  hasArtifacts: boolean;
  prerequisite: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(hasArtifacts);
  useEffect(() => { setOpen(hasArtifacts); }, [hasArtifacts]);

  return (
    <details className="d5-panel impact-step" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>
        {number}. {title}
        {!hasArtifacts && <span className="impact-prerequisite">{prerequisite}</span>}
      </summary>
      <div className="impact-step-body">{children}</div>
    </details>
  );
}

export function ForgeImpactPanel({ clearNonce = 0 }: { clearNonce?: number }) {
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
  const [comparisonId, setComparisonId] = useState("");
  const [releaseArtifactId, setReleaseArtifactId] = useState("");
  const [gate, setGate] = useState<ImpactGateResult | null>(null);
  const [sweepEnabled, setSweepEnabled] = useState(true);
  const [sweep, setSweep] = useState<ImpactSweepResult["sweep"] | null>(null);
  const [report, setReport] = useState<ImpactReportResult | null>(null);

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
  }

  async function compare(data: FormData) {
    chooseComparison("");
    const result = await desktopIpc.impactCompare({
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
    const result = await desktopIpc.impactGate({ comparisonId, releaseArtifactId: releaseArtifactId || undefined });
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
  const artifactOptions = artifacts.map((item) => <option key={item.artifact_id} value={item.artifact_id}>{item.artifact_id}</option>);
  const evalOptions = evals.map((item) => (
    <option key={item.eval_id} value={item.eval_id}>{item.eval_id} · {item.artifact_id}{item.stale ? ` (${copy.STALE})` : ""}</option>
  ));
  const staleArtifacts = new Set(evals.filter((item) => item.stale).map((item) => item.artifact_id));

  return (
    <div className="studio-stack">
      {busy && <p className="d5-subcopy" role="status">{copy.busy}</p>}
      {(inputError || error) && <p className="action-error" role="alert">
        {inputError ? copy[inputError] : formatStudioError(error?.cause, t)}
      </p>}

      <section className="d5-panel">
        <h2><span aria-hidden="true">1. </span>{copy.importTitle}</h2>
        <form className="studio-stack" onSubmit={(event) => submit(event, importArtifact)}>
          <div className="studio-form-grid">
            <Field label={copy.artifactPath}><input name="path" required /></Field>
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
      </section>

      <ImpactStep number={2} title={copy.xrayTitle} {...stepPrerequisites}>
        <p className="d5-subcopy">{copy.xrayHelp}</p>
        <form className="studio-stack" onSubmit={(event) => submit(event, runXray)}>
          <datalist id={artifactTargets}>{artifactOptions}</datalist>
          <div className="studio-form-grid">
            <Field label={copy.xrayBaseline}><input name="baseline" list={artifactTargets} /></Field>
            <Field label={copy.xrayTarget}><input name="target" list={artifactTargets} required /></Field>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy}>{copy.runXray}</button></div>
        </form>
        {xray && <XrayMetrics copy={copy} result={xray} inspections={inspections} />}
      </ImpactStep>

      <ImpactStep number={3} title={copy.regressionTitle} {...stepPrerequisites}>
        <form className="studio-stack" onSubmit={(event) => submit(event, ingestEvaluation)}>
          <h3>{copy.ingestTitle}</h3>
          <div className="studio-form-grid">
            <Field label={copy.artifactId}><select name="artifact" required><option value="">{copy.choose}</option>{artifactOptions}</select></Field>
            <Field label={copy.reportPath}><input name="reportPath" required /></Field>
            <Field label={copy.platform}><input name="platform" /></Field>
            <Field label={copy.split}><select name="split"><option value="">{copy.unknown}</option>
              <option value="held_out">{copy.held_out}</option><option value="dev">{copy.dev}</option>
            </select></Field>
            <Field label={copy.metric}><input name="metric" /></Field>
            <Field label={copy.threshold}><input name="threshold" type="number" step="any" min="0" /></Field>
            <Field label={copy.trainDigests}><input name="trainDigests" /></Field>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy || artifacts.length === 0}>{copy.ingestEval}</button></div>
        </form>
        {sampleCount !== null && <p className="d5-subcopy" role="status">{copy.sampleCount} ({sampleCount})</p>}

        <form className="studio-stack" onSubmit={(event) => submit(event, compare)}>
          <div className="studio-form-grid">
            <Field label={copy.evalBaseline}><select name="baselineEval" required><option value="">{copy.choose}</option>{evalOptions}</select></Field>
            <Field label={copy.evalCandidate}><select name="candidateEval" required><option value="">{copy.choose}</option>{evalOptions}</select></Field>
            <Field label={copy.releaseArtifact}><select value={releaseArtifactId} onChange={(event) => {
              setReleaseArtifactId(event.target.value);
              setGate(null);
              setReport(null);
            }} disabled={busy}><option value="">{copy.choose}</option>{artifactOptions}</select></Field>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy || evals.length < 2}>{copy.compare}</button></div>
        </form>

        <Field label={copy.savedComparison}><select value={comparisonId} disabled={busy} onChange={(event) => chooseComparison(event.target.value)}>
          <option value="">{copy.choose}</option>
          {latestComparison && !comparisons.some((item) => item.comparison_id === latestComparison.comparison_id)
            && <option value={latestComparison.comparison_id}>{latestComparison.comparison_id}</option>}
          {comparisons.map((item) => <option key={item.comparison_id} value={item.comparison_id}>{item.comparison_id}</option>)}
        </select></Field>
        {status && <div role="status"><span className="d5-badge">{copy[status]}</span></div>}
        {metrics && <>
          {metrics.status_reasons.length > 0 && <ul className="d5-subcopy">
            {metrics.status_reasons.map((reason, index) => <li key={index}>{reason}</li>)}
          </ul>}
          <PairedMetrics copy={copy} metrics={metrics} language={language} />
        </>}

        <h3>{copy.gateTitle}</h3>
        <div className="d5-actions">
          <button className="secondary-action" type="button" onClick={() => void run(runGate)} disabled={busy || !selected}>{copy.runGate}</button>
        </div>
        {gate && <div className={gate.verdict === "PASS" ? "wvi-success" : gate.verdict === "FAIL" ? "action-error" : "wvi-notice"} role="status">
          <strong>{copy.gateTitle}</strong> <span className="d5-badge">{copy[gate.verdict]}</span>
          <div>{gate.release_artifact_verified ? copy.releaseVerified : copy.releaseUnverified}</div>
          {gate.reasons.length > 0 && <ul>{gate.reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul>}
        </div>}
      </ImpactStep>

      <ImpactStep number={4} title={copy.sweepTitle} {...stepPrerequisites}>
        <p className="d5-subcopy">{copy.sweepNotice}</p>
        <form className="studio-stack" onSubmit={(event) => submit(event, runSweep)}>
          <div className="studio-form-grid">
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
      </ImpactStep>

      <ImpactStep number={5} title={copy.reportTitle} {...stepPrerequisites}>
        <form className="studio-stack" onSubmit={(event) => submit(event, exportReport)}>
          <div className="studio-form-grid">
            <Field label={copy.reportOutputDir}><input name="outputDir" /></Field>
            <Field label={copy.reportStem}><input name="stem" /></Field>
          </div>
          <div className="d5-actions"><button className="primary-action" disabled={busy || !selected}>{copy.exportReport}</button></div>
        </form>
        {report && <div className="eval-export-hint" role="status">
          <div>{copy.jsonPath} <code>{report.json_path}</code></div>
          <div>{copy.htmlPath} <code>{report.html_path}</code></div>
        </div>}
      </ImpactStep>
    </div>
  );
}
