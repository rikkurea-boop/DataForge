import { memo, useEffect, useRef, useState } from "react";
import { ConfirmActionButton } from "./ConfirmActionButton";
import { DesktopIpcError, desktopIpc } from "./desktopIpc";
import type { EvalRubricRule, EvalRubricSpec, EvalSampleScore, EvalSuiteResult, ExperimentDiffResult, StudioRun } from "./desktopIpc";
import { evalV4Strings, type EvalV4StringKey } from "./evalV4Strings";
import { useI18n, type Language, type TranslationKey } from "./i18n";

export interface EvalLabV4PanelProps {
  runs: StudioRun[];
  busy?: boolean;
  initialRunIds?: string[];
  onEvalCompleted?: (result: EvalSuiteResult) => void;
  evalHistoryNonce?: number;
  clearNonce?: number;
}

type Copy = ReturnType<typeof evalV4Strings>;
type RunControls = { runs: StudioRun[]; busy?: boolean; copy: Copy; clearNonce?: number };

function useMounted() {
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  return mounted;
}

function diagnosticDetail(error: unknown) {
  if (!(error instanceof DesktopIpcError)) return "";
  const { code, message } = error.diagnostic;
  return message ? ` (${code}) ${message}` : ` (${code})`;
}

function displayValue(value: unknown, language: Language): string {
  if (value == null) return "—";
  if (typeof value === "number") return value.toLocaleString(language, { maximumFractionDigits: 2 });
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

const directionClass = {
  improved: "good",
  regressed: "warn",
  unchanged: "",
  unknown: "severity-warning",
};

function formatRunStatus(status: string, t: ReturnType<typeof useI18n>["t"]): string {
  return t(`studio.runStatus.${status.toLowerCase()}` as TranslationKey) ?? status;
}

function ExperimentDiff({ runs, busy, copy, initialRunIds, clearNonce }: RunControls & { initialRunIds?: string[] }) {
  const { t } = useI18n();
  const [selection, setSelection] = useState(() => [...new Set(initialRunIds)]);
  const [comparison, setComparison] = useState<{
    key: string;
    result?: ExperimentDiffResult;
    error?: string;
  }>();
  const mounted = useMounted();
  const requestSequence = useRef(0);
  useEffect(() => {
    requestSequence.current += 1;
    setComparison(undefined);
  }, [clearNonce]);
  const runIds = selection.filter((id) => runs.some((run) => run.run_id === id));
  const key = JSON.stringify(runIds);
  const current = comparison?.key === key ? comparison : undefined;
  const comparing = comparison !== undefined && comparison.result === undefined && comparison.error === undefined;

  async function compare() {
    if (busy || comparing || runIds.length < 2) return;
    const sequence = ++requestSequence.current;
    setComparison({ key });
    try {
      const result = await desktopIpc.studioEvalDiffRuns({ runIds });
      if (mounted.current && sequence === requestSequence.current) setComparison({ key, result });
    } catch (error) {
      if (mounted.current && sequence === requestSequence.current) setComparison({ key, error: diagnosticDetail(error) });
    }
  }

  if (runs.length === 0) return <p className="d5-empty">{copy.noRuns}</p>;

  return <section className="d5-panel">
    <h2>{copy.diffTitle}</h2>
    <p className="d5-subcopy">{copy.selectRuns}</p>
    <ul className="studio-run-list">
      {runs.map((run) => <li className="studio-run-item" key={run.run_id}>
        <label className="studio-checkbox">
          <input type="checkbox" checked={runIds.includes(run.run_id)} disabled={busy || comparing}
            onChange={(event) => {
              const checked = event.currentTarget.checked;
              setSelection(checked ? [...runIds, run.run_id] : runIds.filter((id) => id !== run.run_id));
              setComparison(undefined);
            }} />
          <span><code>{run.run_id}</code> · {run.base_model} · {run.runtime_spec || "—"} · {formatRunStatus(run.status, t)}</span>
          {runIds[0] === run.run_id && <span className="d5-badge">{copy.baseline}</span>}
        </label>
      </li>)}
    </ul>
    <div className="action-buttons">
      <button type="button" className="primary-action" disabled={busy || comparing || runIds.length < 2}
        onClick={() => void compare()}>{comparing ? copy.comparing : copy.compareRuns}</button>
    </div>
    {current?.error !== undefined && <div role="alert" className="action-error">{copy.diffError}{current.error}</div>}
    {current?.result && <DiffTable result={current.result} copy={copy} />}
  </section>;
}

function DiffTable({ result, copy }: { result: ExperimentDiffResult; copy: Copy }) {
  const { language, t } = useI18n();
  const candidates = result.run_ids.slice(1);
  const comparisons = result.summary?.comparisons;
  const groups = comparisons ?? [{ candidate_run_id: candidates[0], deltas: result.deltas }];
  const objectiveMismatch = result.summary?.objective_mismatch ?? groups.some(({ deltas }) =>
    deltas.some(({ metric, baseline_value, candidate_value }) => metric === "training_objective"
      && typeof baseline_value === "string" && typeof candidate_value === "string" && baseline_value !== candidate_value));
  const headings = [
    ...(comparisons ? [copy.candidateRun] : []), copy.metric, copy.baseline, copy.candidate,
    copy.delta, copy.percentDelta, copy.direction,
  ];
  function metricValue(metric: string, value: unknown) {
    if (metric === "status" && typeof value === "string") {
      return formatRunStatus(value, t);
    }
    return displayValue(value, language);
  }

  return <>
    <p className="d5-subcopy">
      {copy.baseline} <code>{result.baseline_run_id}</code> · {candidates.length === 1 ? copy.candidate : copy.candidates} {" "}
      <code>{candidates.join(", ")}</code>
    </p>
    {result.summary?.eval_comparable === false && <p className="wvi-notice">{copy.evalNotComparable}</p>}
    {objectiveMismatch && <p className="wvi-notice">{copy.objectiveMismatch}</p>}
    {!groups.some(({ deltas }) => deltas.length) ? <p className="d5-empty">{copy.noDeltas}</p> :
      <div className="eval-batch-table-wrap d5-table-wrap" tabIndex={0}>
        <table className="eval-batch-table" aria-label={copy.diffTitle}>
          <thead><tr>
            {headings.map((heading) => <th scope="col" key={heading}>{heading}</th>)}
          </tr></thead>
          <tbody>{groups.flatMap(({ candidate_run_id, deltas }) => deltas.map((delta, index) =>
            <tr className="d5-row" key={`${candidate_run_id}-${delta.metric}-${index}`}>
              {comparisons && <td><code>{candidate_run_id}</code></td>}
              <th scope="row">{delta.metric}</th>
              <td>{metricValue(delta.metric, delta.baseline_value)}</td>
              <td>{metricValue(delta.metric, delta.candidate_value)}</td>
              <td>{displayValue(delta.delta, language)}</td>
              <td>{delta.pct_delta == null ? "—" : `${displayValue(delta.pct_delta, language)}%`}</td>
              <td><span className={`d5-state ${directionClass[delta.direction]}`}>{copy[delta.direction]}</span></td>
            </tr>))}</tbody>
        </table>
      </div>}
  </>;
}

const ruleKinds = ["exact_match", "contains", "not_contains", "regex", "json_valid", "json_schema",
  "min_length", "max_length", "token_overlap", "word_count", "max_wer", "max_cer"] as const satisfies readonly EvalRubricRule["kind"][];
const normalizationProfiles = ["legacy_v1", "strict_unicode_v1", "vi_asr_v1"] as const;
const presets = {
  jsonSchemaPreset: { kind: "json_schema", schema: '{"type":"object","required":["status"],"properties":{"status":{"type":"string"}}}' },
  keywordPreset: { kind: "contains", target: "approved" },
  overlapPreset: { kind: "token_overlap", threshold: "0.5" },
} as const;
type Preset = keyof typeof presets;

type RuleDraft = {
  key: number;
  rule_id: string;
  kind: EvalRubricRule["kind"];
  weight: string;
  target: string;
  threshold: string;
  min_words: string;
  max_words: string;
  normalization_profile: NonNullable<EvalRubricRule["normalization_profile"]>;
  case_sensitive: boolean;
  schema: string;
};

function makeRule(key: number, defaults: Partial<RuleDraft> = {}): RuleDraft {
  return { key, rule_id: `rule-${key}`, kind: "contains", weight: "1", target: "", threshold: "",
    min_words: "0", max_words: "100", normalization_profile: "legacy_v1",
    case_sensitive: false, schema: "{}", ...defaults };
}

function hasTarget(kind: RuleDraft["kind"]) {
  return kind === "exact_match" || kind === "contains" || kind === "not_contains" || kind === "regex" || kind === "token_overlap";
}

function hasThreshold(kind: RuleDraft["kind"]) {
  return kind === "min_length" || kind === "max_length" || kind === "token_overlap" || isSpeechRule(kind);
}

function isSpeechRule(kind: RuleDraft["kind"]) {
  return kind === "max_wer" || kind === "max_cer";
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseSamples(text: string): Record<string, unknown>[] | "tooManySamples" {
  const input = text.trim();
  if (!input) return [];

  let items: unknown;
  try {
    const json: unknown = JSON.parse(input);
    items = Array.isArray(json) ? json : [json];
  } catch {
    items = input.split(/\r?\n/).filter((line) => line.trim()).map((line) => JSON.parse(line) as unknown);
  }
  if (Array.isArray(items) && items.length > 500) return "tooManySamples";
  if (!Array.isArray(items) || !items.every((item: unknown) => isObject(item)
    && typeof item.prompt === "string" && item.prompt.trim()
    && typeof item.output === "string"
    && (!("reference" in item) || typeof item.reference === "string")
    && (!("sample_id" in item) || (typeof item.sample_id === "string" && item.sample_id.trim())))) {
    throw new Error("Invalid samples");
  }
  return items;
}

function buildRubric(drafts: RuleDraft[], passThreshold: string, name: string):
  Omit<EvalRubricSpec, "rubric_id"> | EvalV4StringKey {
  if (drafts.length > 50) return "tooManyRules";
  const ids = drafts.map((rule) => rule.rule_id.trim());
  if (!ids.length || ids.some((id) => !id) || new Set(ids).size !== ids.length) return "invalidRuleIds";
  const score = passThreshold.trim();
  const pass_threshold = Number(score);
  if (!score || !Number.isFinite(pass_threshold) || pass_threshold < 0 || pass_threshold > 100) {
    return "invalidNumbers";
  }
  const rules: EvalRubricRule[] = [];
  for (const { rule_id, kind, weight, target, threshold, case_sensitive, schema, min_words, max_words,
    normalization_profile } of drafts) {
    const numericWeight = Number(weight || "1");
    const numericThreshold = hasThreshold(kind) && threshold.trim() ? Number(threshold) : undefined;
    if ((kind === "min_length" || kind === "max_length") &&
      (numericThreshold === undefined || !Number.isFinite(numericThreshold) || numericThreshold < 0)) {
      return "missingLengthThreshold";
    }
    if (isSpeechRule(kind) &&
      (numericThreshold === undefined || !Number.isFinite(numericThreshold) || numericThreshold < 0 || numericThreshold > 2)) {
      return "invalidSpeechThreshold";
    }
    if ((kind === "regex" || kind === "contains" || kind === "not_contains") && !target.trim()) {
      return "missingRuleTarget";
    }
    if (!Number.isFinite(numericWeight) || numericWeight < 0
      || (numericThreshold !== undefined && (!Number.isFinite(numericThreshold) || numericThreshold < 0))) {
      return "invalidNumbers";
    }
    const rule: EvalRubricRule = { rule_id: rule_id.trim(), kind, weight: numericWeight };
    if (hasTarget(kind)) {
      if (target) rule.target = target;
      rule.case_sensitive = case_sensitive;
    }
    if (kind === "word_count") {
      const minimum = Number(min_words);
      const maximum = Number(max_words);
      if (!/^[0-9]+$/.test(min_words) || !/^[0-9]+$/.test(max_words) || minimum > maximum || maximum > 65_536) {
        return "invalidWordCount";
      }
      rule.target = `${minimum}..${maximum}`;
    }
    if (isSpeechRule(kind)) rule.normalization_profile = normalization_profile;
    if (numericThreshold !== undefined) rule.threshold = numericThreshold;
    if (kind === "json_schema") {
      try {
        const object: unknown = JSON.parse(schema);
        if (!isObject(object)) return "invalidSchema";
        rule.schema = object;
      } catch {
        return "invalidSchema";
      }
    }
    rules.push(rule);
  }
  return { name, rules, pass_threshold };
}

function RubricEval({ runs, busy, copy, language, onComplete, clearNonce }: RunControls & {
  language: Language;
  onComplete: (result: EvalSuiteResult) => void;
}) {
  const [preset, setPreset] = useState<Preset>("jsonSchemaPreset");
  const [rules, setRules] = useState(() => [makeRule(1, presets.jsonSchemaPreset)]);
  const nextRuleKey = useRef(2);
  const [editRevision, setEditRevision] = useState(0);
  const [suiteName, setSuiteName] = useState<string>();
  const [passThreshold, setPassThreshold] = useState("70");
  const [selectedRun, setSelectedRun] = useState("");
  const [adapterPath, setAdapterPath] = useState("");
  const [samplesText, setSamplesText] = useState("");
  const [bundleId, setBundleId] = useState("");
  const [loadingHeldOut, setLoadingHeldOut] = useState(false);
  const [loadedHeldOut, setLoadedHeldOut] = useState(false);
  const [result, setResult] = useState<EvalSuiteResult>();
  const [error, setError] = useState<{ key: EvalV4StringKey; detail?: string }>();
  const [running, setRunning] = useState(false);
  const mounted = useMounted();
  const runId = runs.some((run) => run.run_id === selectedRun) ? selectedRun : "";
  const locked = busy || running || loadingHeldOut;
  const prepared = useRef<Parameters<typeof desktopIpc.studioEvalRunRubric>[0] | undefined>(undefined);
  const outputRevision = useRef(0);
  useEffect(() => {
    outputRevision.current += 1;
    prepared.current = undefined;
    setResult(undefined);
    setError(undefined);
    setEditRevision((revision) => revision + 1);
  }, [clearNonce]);
  useEffect(() => {
    if (selectedRun && !runId) {
      prepared.current = undefined;
      setSelectedRun("");
      setEditRevision((revision) => revision + 1);
    }
  }, [selectedRun, runId]);

  function recordEdit() {
    prepared.current = undefined;
    setEditRevision((revision) => revision + 1);
    setError(undefined);
  }

  function updateRule(key: number, update: Partial<RuleDraft>) {
    setRules((current) => current.map((rule) => rule.key === key ? { ...rule, ...update } : rule));
  }

  function loadSampleTemplate() {
    recordEdit();
    setLoadedHeldOut(false);
    const output = preset === "jsonSchemaPreset" ? '{"status":"approved"}' : "approved";
    setSamplesText(JSON.stringify([
      { prompt: copy.samplePrompt, output, reference: output },
      { prompt: copy.samplePrompt, output: "denied", reference: output },
    ], null, 2));
  }

  async function loadHeldOut() {
    if (locked || !bundleId.trim()) return;
    recordEdit();
    const revision = outputRevision.current;
    setLoadingHeldOut(true);
    try {
      const { bundle, held_out_samples } = await desktopIpc.studioBundlesGet({
        bundleId: bundleId.trim(), includeHeldOutSamples: true,
      });
      if (!mounted.current || revision !== outputRevision.current) return;
      if (!held_out_samples?.length) {
        setError({ key: "noHeldOut" });
        return;
      }
      const mediaPrompt = bundle.modality === "audio_stt" ? copy.audioPrompt : copy.imagePrompt;
      setSamplesText(JSON.stringify(held_out_samples.map(({ sample_id, prompt, reference }) => ({
        sample_id, prompt: prompt || mediaPrompt, reference,
      })), null, 2));
      setLoadedHeldOut(true);
    } catch (error) {
      if (mounted.current && revision === outputRevision.current) {
        setError({ key: "heldOutError", detail: diagnosticDetail(error) });
      }
    } finally {
      if (mounted.current) setLoadingHeldOut(false);
    }
  }

  function prepareEvaluation() {
    setError(undefined);
    const rubric = buildRubric(rules, passThreshold, suiteName?.trim() || copy.suiteName);
    if (typeof rubric === "string") {
      setError({ key: rubric });
      return false;
    }
    let samples: ReturnType<typeof parseSamples>;
    try {
      samples = parseSamples(samplesText);
    } catch {
      setError({ key: "invalidSamples" });
      return false;
    }
    if (samples === "tooManySamples") {
      setError({ key: samples });
      return false;
    }
    const path = adapterPath.trim();
    if (!samples.length && !runId && !path) {
      setError({ key: "missingTarget" });
      return false;
    }
    const payload = { rubric, samples, ...(runId ? { runId } : path ? { adapterPath: path } : {}) };
    try {
      if (new TextEncoder().encode(JSON.stringify(payload)).length > 512 * 1024) {
        setError({ key: "payloadTooLarge" });
        return false;
      }
    } catch {
      setError({ key: "invalidSamples" });
      return false;
    }
    prepared.current = payload;
    return true;
  }

  async function runEvaluation() {
    const payload = prepared.current;
    if (locked || !payload) return;
    prepared.current = undefined;
    const revision = outputRevision.current;
    setRunning(true);
    try {
      const evaluated = await desktopIpc.studioEvalRunRubric(payload);
      if (mounted.current) {
        if (revision === outputRevision.current) setResult(evaluated);
        onComplete(evaluated);
      }
    } catch (error) {
      if (mounted.current && revision === outputRevision.current) {
        setError({ key: "evalError", detail: diagnosticDetail(error) });
      }
    } finally {
      if (mounted.current) setRunning(false);
    }
  }

  return <section className="d5-panel" onChangeCapture={recordEdit}>
    <h2>{copy.rubricTitle}</h2>
    <div className="studio-form-grid">
      <label className="studio-field">{copy.preset}
        <select value="" disabled={locked} onChange={(event) => {
          const choice = event.currentTarget.value as Preset;
          if (!choice) return;
          setPreset(choice);
          setRules([makeRule(nextRuleKey.current++, presets[choice])]);
        }}>
          <option value="" disabled>{copy.choosePreset}</option>
          {(Object.keys(presets) as Preset[]).map((key) => <option key={key} value={key}>{copy[key]}</option>)}
        </select>
      </label>
      <label className="studio-field">{copy.suiteNameLabel}
        <input value={suiteName ?? copy.suiteName} maxLength={256} disabled={locked}
          onChange={(event) => setSuiteName(event.currentTarget.value)} />
      </label>
      <label className="studio-field">{copy.passThreshold}
        <input type="number" min="0" max="100" step="any" value={passThreshold} disabled={locked}
          onChange={(event) => setPassThreshold(event.currentTarget.value)} />
      </label>
    </div>
    {rules.map((rule, index) => <div className="eval-card" key={rule.key} role="group" aria-label={`${copy.rule} ${index + 1}`}>
      <div className="studio-form-grid">
        <label className="studio-field">{copy.ruleId}
          <input value={rule.rule_id} maxLength={128} disabled={locked}
            onChange={(event) => updateRule(rule.key, { rule_id: event.currentTarget.value })} />
        </label>
        <label className="studio-field">{copy.ruleKind}
          <select value={rule.kind} disabled={locked}
            onChange={(event) => updateRule(rule.key, { kind: event.currentTarget.value as RuleDraft["kind"] })}>
            {ruleKinds.map((kind) => <option key={kind} value={kind}>{copy[kind]}</option>)}
          </select>
        </label>
        <label className="studio-field">{copy.weight}
          <input type="number" min="0" step="any" value={rule.weight} disabled={locked}
            onChange={(event) => updateRule(rule.key, { weight: event.currentTarget.value })} />
        </label>
        {hasTarget(rule.kind) && <label className="studio-field">{copy.target}
          <input value={rule.target} disabled={locked} onChange={(event) => updateRule(rule.key, { target: event.currentTarget.value })} />
        </label>}
        {hasThreshold(rule.kind) && <label className="studio-field">{isSpeechRule(rule.kind) ? copy.speechThreshold : copy.threshold}
          <input type="number" min="0" max={isSpeechRule(rule.kind) ? 2 : undefined} step="any" value={rule.threshold} disabled={locked}
            onChange={(event) => updateRule(rule.key, { threshold: event.currentTarget.value })} />
        </label>}
        {rule.kind === "word_count" && <>
          <label className="studio-field">{copy.minWords}
            <input type="number" min="0" max="65536" step="1" value={rule.min_words} disabled={locked}
              onChange={(event) => updateRule(rule.key, { min_words: event.currentTarget.value })} />
          </label>
          <label className="studio-field">{copy.maxWords}
            <input type="number" min="0" max="65536" step="1" value={rule.max_words} disabled={locked}
              onChange={(event) => updateRule(rule.key, { max_words: event.currentTarget.value })} />
          </label>
        </>}
        {isSpeechRule(rule.kind) && <label className="studio-field">{copy.normalizationProfile}
          <select value={rule.normalization_profile} disabled={locked}
            onChange={(event) => updateRule(rule.key, {
              normalization_profile: event.currentTarget.value as RuleDraft["normalization_profile"],
            })}>
            {normalizationProfiles.map((profile) => <option key={profile} value={profile}>{profile}</option>)}
          </select>
        </label>}
        {hasTarget(rule.kind) && <label className="studio-checkbox">
          <input type="checkbox" checked={rule.case_sensitive} disabled={locked}
            onChange={(event) => updateRule(rule.key, { case_sensitive: event.currentTarget.checked })} />{copy.caseSensitive}
        </label>}
        {rule.kind === "json_schema" && <label className="studio-field studio-span-full">{copy.schema}
          <textarea rows={2} value={rule.schema} disabled={locked}
            onChange={(event) => updateRule(rule.key, { schema: event.currentTarget.value })} />
        </label>}
      </div>
      <div className="welcome-actions-row">
        <button type="button" className="secondary-action" disabled={locked}
          onClick={() => {
            recordEdit();
            setRules((current) => current.filter((draft) => draft.key !== rule.key));
          }}>{copy.removeRule}</button>
      </div>
    </div>)}
    <div className="action-buttons">
      <button type="button" className="secondary-action" disabled={locked} onClick={() => {
        recordEdit();
        const rule = makeRule(nextRuleKey.current++);
        setRules((current) => [...current, rule]);
      }}>{copy.addRule}</button>
    </div>
    <div className="studio-form-grid">
      <label className="studio-field">{copy.runId}
        <select value={runId} disabled={locked} onChange={(event) => {
          const id = event.currentTarget.value;
          setSelectedRun(id);
          if (id) setAdapterPath("");
        }}>
          <option value="">{copy.noRun}</option>
          {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id} · {run.base_model}</option>)}
        </select>
      </label>
      <label className="studio-field">{copy.adapterPath}
        <input value={adapterPath} disabled={locked} onChange={(event) => {
          const path = event.currentTarget.value;
          setAdapterPath(path);
          if (path.trim()) setSelectedRun("");
        }} />
      </label>
    </div>
    <label className="studio-field">{copy.samples}
      <textarea rows={6} value={samplesText} disabled={locked} onChange={(event) => setSamplesText(event.currentTarget.value)} />
    </label>
    <p className="d5-subcopy">{copy.samplesHint}</p>
    {loadedHeldOut && <p role="status" className="d5-subcopy">{copy.heldOutOutputHint}</p>}
    <label className="studio-field">{copy.bundleId}
      <input value={bundleId} maxLength={128} disabled={locked} onChange={(event) => setBundleId(event.currentTarget.value)} />
    </label>
    <div className="action-buttons">
      <button type="button" className="secondary-action" disabled={locked} onClick={loadSampleTemplate}>{copy.loadTemplate}</button>
      <button type="button" className="secondary-action" disabled={locked || !bundleId.trim()}
        onClick={() => void loadHeldOut()}>{loadingHeldOut ? copy.loadingHeldOut : copy.loadHeldOut}</button>
    </div>
    <ConfirmActionButton
      identity={`${editRevision}:${busy}`}
      label={running ? copy.runningEval : copy.runEval} description={copy.confirmEval}
      className="primary-action" disabled={locked} onRequest={prepareEvaluation} onConfirm={() => void runEvaluation()}
    />
    {error && <div role="alert" className="action-error">{copy[error.key]}{error.detail}</div>}
    {result && <ScoreBreakdown key={result.eval_id} result={result} copy={copy} language={language} />}
  </section>;
}

const ScoreBreakdown = memo(function ScoreBreakdown({ result, copy, language }: {
  result: EvalSuiteResult; copy: Copy; language: Language;
}) {
  const rate = result.pass_rate.toLocaleString(language, { style: "percent", maximumFractionDigits: 2 });
  return <div className="studio-stack">
    <div className="wvi-kpi-row">
      <div className="wvi-kpi-card">{copy.overallScore}<strong>{displayValue(result.overall_score, language)} / 100</strong></div>
      <div className="wvi-kpi-card">{copy.passRate}<strong>{rate}</strong></div>
      <div className="wvi-kpi-card">{copy.passedCount}<strong>{result.passed_count} / {result.sample_count}</strong></div>
    </div>
    {result.samples_truncated && <p className="wvi-notice">{copy.samplesTruncated}</p>}
    {result.samples.length === 0 && <p className="d5-empty">{copy.noSamples}</p>}
    {result.samples.map((sample, index) =>
      <SampleBreakdown key={`${sample.sample_id}-${index}`} sample={sample} copy={copy} language={language} />)}
  </div>;
});

function SampleBreakdown({ sample, copy, language }: { sample: EvalSampleScore; copy: Copy; language: Language }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="studio-telemetry-details" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="d5-sample-head">
        {sample.sample_id} · {displayValue(sample.score, language)} / 100 {" "}
        <span className={`d5-state ${sample.passed ? "good" : "warn"}`}>{sample.passed ? copy.passed : copy.failed}</span>
      </summary>
      {open && <div className="d5-result">
        <dl>
          <dt>{copy.prompt}</dt><dd><pre className="eval-pre">{sample.prompt}</pre></dd>
          <dt>{copy.output}</dt><dd><pre className="eval-pre">{sample.output || "—"}</pre></dd>
          <dt>{copy.reference}</dt><dd><pre className="eval-pre">{sample.reference || "—"}</pre></dd>
        </dl>
        {sample.rule_scores.length === 0 ? <p className="d5-subcopy">{copy.noRuleScores}</p> :
          <div className="eval-batch-table-wrap d5-table-wrap" tabIndex={0}>
            <table className="eval-batch-table" aria-label={copy.ruleScores}>
              <thead><tr><th scope="col">{copy.rule}</th><th scope="col">{copy.score}</th></tr></thead>
              <tbody>{sample.rule_scores.map(({ rule_id, score, passed, ...details }, ruleIndex) => <tr className="d5-row" key={ruleIndex}>
                <th scope="row">{displayValue(rule_id ?? ruleIndex + 1, language)}</th>
                <td>{displayValue(score, language)} {typeof passed === "boolean" &&
                  <span className={`d5-state ${passed ? "good" : "warn"}`}>{passed ? copy.passed : copy.failed}</span>}
                  {Object.keys(details).length > 0 && <pre className="eval-pre">{JSON.stringify(details, null, 2)}</pre>}
                </td>
              </tr>)}</tbody>
            </table>
          </div>}
      </div>}
    </details>
  );
}

function EvalHistory({ copy, language, revision, busy, evalHistoryNonce }: {
  copy: Copy; language: Language; revision: number; busy?: boolean; evalHistoryNonce?: number;
}) {
  const [refresh, setRefresh] = useState(0);
  const [results, setResults] = useState<EvalSuiteResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();
  const [selectedId, setSelectedId] = useState<string>();

  useEffect(() => {
    let current = true;
    setLoading(true);
    setError(undefined);
    void (async () => {
      try {
        const saved = await desktopIpc.studioEvalResultsList({ limit: 20 });
        if (!Array.isArray(saved?.results)) throw new Error("Invalid evaluation history response");
        if (current) setResults(saved.results);
      } catch (error) {
        if (current) setError(diagnosticDetail(error));
      } finally {
        if (current) setLoading(false);
      }
    })();
    return () => { current = false; };
  }, [refresh, revision, evalHistoryNonce]);

  return <section className="d5-panel">
    <h2>{copy.historyTitle}</h2>
    <div className="action-buttons">
      <button type="button" className="secondary-action" disabled={busy}
        onClick={() => setRefresh((count) => count + 1)}>{copy.refresh}</button>
    </div>
    {loading && <p role="status" className="d5-subcopy">{copy.loading}</p>}
    {error !== undefined && <div role="alert" className="action-error">{copy.historyError}{error}</div>}
    {!loading && error === undefined && results.length === 0 && <p className="d5-empty">{copy.noHistory}</p>}
    {results.length > 0 && <ul className="studio-run-list">
      {results.map((entry) => <li className="d5-result" key={entry.eval_id}>
        <div className="studio-run-head">
          <button type="button" className="secondary-action" aria-expanded={entry.eval_id === selectedId}
            onClick={() => setSelectedId(entry.eval_id === selectedId ? undefined : entry.eval_id)}>
            {entry.suite_name} · {displayValue(entry.overall_score, language)} / 100
          </button>
          <time className="d5-subcopy" dateTime={entry.created_at}>{new Date(entry.created_at).toLocaleString(language)}</time>
        </div>
        {entry.eval_id === selectedId && <ScoreBreakdown result={entry} copy={copy} language={language} />}
      </li>)}
    </ul>}
  </section>;
}

function ActiveEvalLab({
  runs, busy, initialRunIds, onEvalCompleted, evalHistoryNonce, clearNonce, language, copy,
}: EvalLabV4PanelProps & {
  language: Language;
  copy: Copy;
}) {
  const [historyRevision, setHistoryRevision] = useState(0);
  return <div className="studio-stack">
    <ExperimentDiff runs={runs} busy={busy} copy={copy} initialRunIds={initialRunIds} clearNonce={clearNonce} />
    <RubricEval runs={runs} busy={busy} copy={copy} language={language} clearNonce={clearNonce} onComplete={(result) => {
      setHistoryRevision((revision) => revision + 1);
      onEvalCompleted?.(result);
    }} />
    <EvalHistory busy={busy} copy={copy} language={language} revision={historyRevision} evalHistoryNonce={evalHistoryNonce} />
  </div>;
}

export const EvalLabV4Panel = memo(function EvalLabV4Panel(props: EvalLabV4PanelProps) {
  const { language } = useI18n();
  const copy = evalV4Strings(language);
  return <ActiveEvalLab {...props} copy={copy} language={language} />;
});
