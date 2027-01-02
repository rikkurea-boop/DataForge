import {
  type ProTrainingConfig,
  type TrainingTargetFamily,
  type VramEstimateResult,
} from "../desktopIpc";
import { useI18n } from "../i18n";
import {
  PRO_NUMBER_FIELDS,
  PRO_SELECT_FIELDS,
  TARGET_MODULE_PRESETS,
} from "./modelStudioConstants";

export interface ProTrainingCardProps {
  proOpen: boolean;
  setProOpen: (updater: (open: boolean) => boolean) => void;
  proPanelId: string;
  vramEstimatorId: string;
  proOverrides: ProTrainingConfig;
  busy: boolean;
  workingOnPreset: boolean;
  setProValue: <K extends keyof ProTrainingConfig>(key: K, value: ProTrainingConfig[K]) => void;
  targetModules: string;
  changeTargetModules: (value: string) => void;
  estimatorContextLength: string;
  setEstimatorContextLength: (value: string) => void;
  availableVram: string;
  setAvailableVram: (value: string) => void;
  canEstimate: boolean;
  estimatingVram: boolean;
  estimateVram: () => Promise<void>;
  supported: boolean;
  estimate: VramEstimateResult | undefined;
  effectiveTrainingObjective: TrainingTargetFamily | "sft" | "dpo" | "orpo";
  exportProTrainingPreset: () => Promise<void>;
  proPresetDraft: string | null;
  setProPresetDraft: (updater: string | null | ((draft: string | null) => string | null)) => void;
  setProPresetError: (err: string | null) => void;
  proPresetError: string | null;
  importProTrainingPreset: () => Promise<void>;
  resumeFromCheckpoint: string;
  setResumeFromCheckpoint: (value: string) => void;
  mlxTraining: boolean;
  lisaLayers: string;
  setLisaLayers: (value: string) => void;
  vaccineVectorId: string;
  setVaccineVectorId: (value: string) => void;
  vectors: Array<{ vector_id: string; trait: string }>;
  targetFamily?: TrainingTargetFamily;
  unslothAvailable?: boolean;
}

export function ProTrainingCard({
  proOpen,
  setProOpen,
  proPanelId,
  vramEstimatorId,
  proOverrides,
  busy,
  workingOnPreset,
  setProValue,
  targetModules,
  changeTargetModules,
  estimatorContextLength,
  setEstimatorContextLength,
  availableVram,
  setAvailableVram,
  canEstimate,
  estimatingVram,
  estimateVram,
  supported,
  estimate,
  effectiveTrainingObjective,
  exportProTrainingPreset,
  proPresetDraft,
  setProPresetDraft,
  setProPresetError,
  proPresetError,
  importProTrainingPreset,
  resumeFromCheckpoint,
  setResumeFromCheckpoint,
  mlxTraining,
  lisaLayers,
  setLisaLayers,
  vaccineVectorId,
  setVaccineVectorId,
  vectors,
  targetFamily,
  unslothAvailable = true,
}: ProTrainingCardProps) {
  const { t, language } = useI18n();
  const isMlx = mlxTraining || targetFamily === "text_mlx";
  const isVlm = targetFamily === "vlm";
  const isSeqOrWhisper = targetFamily === "text_seq2seq" || targetFamily === "whisper";
  const packingAllowed = (!targetFamily || targetFamily === "text_causal") && effectiveTrainingObjective === "sft" && !isMlx;
  const unslothAllowed = !isMlx && !isSeqOrWhisper && unslothAvailable;
  const needsEvalForEarlyStop =
    (proOverrides.early_stopping_patience !== undefined || proOverrides.load_best_model_at_end === true) &&
    ((proOverrides.eval_split_ratio ?? 0) < 0.05 || (proOverrides.eval_steps ?? 0) < 1);
  return (
    <section className="ft-card ft-advanced-card">
      <h3 className="ft-card-head">{t("studio.ft.cardAdvanced")}</h3>
      <div className="ft-pro-row">
        <div>
          <strong>{t("studio.pro.advanced")}</strong>
          <p className="d5-subcopy">{t("studio.ft.proDesc")}</p>
        </div>
        <button type="button" className={`ft-pro-toggle-btn${proOpen ? " is-open" : ""}`}
          aria-expanded={proOpen} aria-controls={proPanelId} onClick={() => setProOpen((open) => !open)}>
          {t("studio.pro.advanced")}
        </button>
      </div>
      <section id={proPanelId} hidden={!proOpen}>
        {proOpen && <div className="ft-pro-drawer studio-stack">
          <div className="studio-form-grid studio-advanced-grid">
            {(Object.keys(PRO_SELECT_FIELDS) as Array<keyof typeof PRO_SELECT_FIELDS>).map((key) => (
              <label className="studio-field" key={key}>
                <span>{t(`studio.pro.${key}`)}</span>
                <select value={proOverrides[key] ?? ""} disabled={busy || workingOnPreset || (isMlx && key === "quantization_mode")}
                  onChange={(e) => setProValue(key, (e.currentTarget.value || undefined) as ProTrainingConfig[typeof key])}>
                  <option value="">{t("studio.pro.runtimeDefault")}</option>
                  {PRO_SELECT_FIELDS[key].map((choice) => {
                    const disabledChoice =
                      (key === "quantization_mode" && isMlx && (choice === "4bit" || choice === "8bit")) ||
                      (key === "gradient_checkpointing" && choice === "unsloth" && !unslothAllowed);
                    return (
                      <option key={choice} value={choice} disabled={disabledChoice}>
                        {choice}{disabledChoice ? " (DF618)" : ""}
                      </option>
                    );
                  })}
                </select>
              </label>
            ))}
            {PRO_NUMBER_FIELDS.filter(({ key }) => key !== "lora_alpha").map(({ key, ...bounds }) => (
              <label className="studio-field" key={key}>
                <span>{t(`studio.pro.${key}`)}</span>
                <input type="number" {...bounds} value={proOverrides[key] ?? ""} disabled={busy || workingOnPreset}
                  placeholder={t("studio.pro.runtimeDefault")}
                  onChange={(e) => setProValue(key, e.currentTarget.value ? e.currentTarget.valueAsNumber : undefined)} />
              </label>
            ))}
            <label className="studio-field">
              <span>{t("studio.pro.target_modules")}</span>
              <input value={targetModules} disabled={busy || workingOnPreset} placeholder="q_proj, v_proj"
                onChange={(e) => changeTargetModules(e.currentTarget.value)} />
              <small className="d5-subcopy">{t("studio.pro.targetModulesHint", { presets: TARGET_MODULE_PRESETS.join(", ") })}</small>
            </label>
            <label className="studio-field">
              <span>{t("studio.pro.packing")}</span>
              <select value={proOverrides.packing === undefined ? "" : String(proOverrides.packing)} disabled={busy || workingOnPreset || !packingAllowed}
                onChange={(e) => setProValue("packing", e.currentTarget.value ? e.currentTarget.value === "true" : undefined)}>
                <option value="">{t("studio.pro.runtimeDefault")}</option>
                <option value="true" disabled={!packingAllowed}>{t("studio.pro.enabled")}</option>
                <option value="false">{t("studio.pro.disabled")}</option>
              </select>
              {!packingAllowed && (
                <small className="df618-hint">
                  {language === "vi"
                    ? "DF618: Packing chỉ hỗ trợ text_causal + SFT."
                    : "DF618: Packing requires text_causal + SFT."}
                </small>
              )}
            </label>
          </div>
          {needsEvalForEarlyStop && (
            <div className="df618-banner" role="alert">
              <span>
                {language === "vi"
                  ? "DF618: Early Stopping / Best Model yêu cầu eval_split_ratio ≥ 0.05 và eval_steps ≥ 1."
                  : "DF618: Early Stopping / Best Model requires eval_split_ratio ≥ 0.05 and eval_steps ≥ 1."}
              </span>
              <button
                type="button"
                className="secondary-action"
                disabled={busy || workingOnPreset}
                onClick={() => {
                  setProValue("eval_split_ratio", 0.05);
                  setProValue("eval_steps", 1);
                }}
              >
                {language === "vi" ? "Áp dụng tối thiểu" : "Apply minimum"}
              </button>
            </div>
          )}
          {(isMlx || isVlm) && (
            <div className="df618-hint">
              {isMlx
                ? (language === "vi"
                    ? "DF618 (Apple MLX): Chỉ SFT; đã khóa quantization 4bit/8bit, Unsloth checkpointing và packing."
                    : "DF618 (Apple MLX): SFT only; 4bit/8bit quantization, Unsloth checkpointing, and packing are locked.")
                : (language === "vi"
                    ? "DF618 (VLM): Chỉ SFT; đã tắt DPO/ORPO và packing."
                    : "DF618 (VLM): SFT only; DPO/ORPO and packing are disabled.")}
            </div>
          )}
          <div className="studio-stack" role="group" aria-labelledby={vramEstimatorId}>
            <strong id={vramEstimatorId}>{t("studio.pro.vramEstimator")}</strong>
            <div className="studio-form-grid">
              <label className="studio-field">
                <span>{t("studio.pro.estimatorContextLength")}</span>
                <input type="number" min={1} step={1} value={estimatorContextLength}
                  onChange={(e) => setEstimatorContextLength(e.currentTarget.value)} />
              </label>
              <label className="studio-field">
                <span>{t("studio.pro.availableVram")}</span>
                <input type="number" min={0} step="any" value={availableVram} onChange={(e) => setAvailableVram(e.currentTarget.value)} />
              </label>
            </div>
            <div className="d5-actions">
              <button type="button" className="secondary-action" disabled={!canEstimate || estimatingVram}
                onClick={() => void estimateVram()}>
                {estimatingVram ? t("common.loading") : t("studio.pro.estimateVram")}
              </button>
              <span className="d5-badge" role="status">
                {supported
                  ? t("studio.pro.vramStatus", { status: t(`studio.pro.vram.${estimate?.status ?? "unknown"}`) })
                  : t("studio.pro.vramUnavailable", { objective: effectiveTrainingObjective.toUpperCase() })}
                {estimate?.min_gb != null && estimate.max_gb != null && ` · ${estimate.min_gb}–${estimate.max_gb} GiB`}
              </span>
            </div>
            {supported && <small className="d5-subcopy">{t("studio.pro.vramHint")}</small>}
          </div>
          <div className="d5-actions">
            <button type="button" className="secondary-action" disabled={busy || workingOnPreset}
              onClick={() => void exportProTrainingPreset()}>{t("studio.pro.exportPreset")}</button>
            <button type="button" className="secondary-action" disabled={busy || workingOnPreset}
              aria-expanded={proPresetDraft !== null}
              onClick={() => { setProPresetDraft((draft) => draft === null ? "" : null); setProPresetError(null); }}>
              {t("studio.pro.importPreset")}
            </button>
          </div>
          {proPresetError && <div className="action-error" role="alert">{proPresetError}</div>}
          {proPresetDraft !== null && (
            <div className="colab-preset-import">
              <textarea rows={5} aria-label={t("studio.pro.presetJson")} value={proPresetDraft}
                disabled={busy || workingOnPreset} onChange={(e) => setProPresetDraft(e.currentTarget.value)} />
              <div className="d5-actions">
                <button type="button" className="primary-action" disabled={busy || workingOnPreset || !proPresetDraft.trim()}
                  onClick={() => void importProTrainingPreset()}>{t("studio.applyPreset")}</button>
              </div>
            </div>
          )}
        </div>}
      </section>
      <details className="d5-advanced ft-basic-advanced">
        <summary>{t("studio.advancedOptions")}</summary>
        <div className="studio-form-grid studio-advanced-grid">
          <label className="studio-field">
            <span>{t("studio.resumeFromCheckpoint")}</span>
            <input value={resumeFromCheckpoint} maxLength={1024} disabled={busy || (mlxTraining && !resumeFromCheckpoint)}
              onChange={(e) => setResumeFromCheckpoint(e.currentTarget.value)} />
          </label>
          <label className="studio-field">
            <span>{t("studio.ft.outputName")}</span>
            <input value={t("studio.ft.outputNameDefault")} readOnly />
          </label>
          <label className="studio-field">
            <span>{t("studio.lisaLayers")}</span>
            <select value={lisaLayers} onChange={(e) => setLisaLayers(e.currentTarget.value)} disabled={busy}>
              {["0", "1", "2", "4", "8", "16"].map((k) => (
                <option key={k} value={k}>
                  {k === "0" ? t("studio.noneOption") : `${k} layers`}
                </option>
              ))}
            </select>
            <small className="d5-subcopy">{t("studio.lisaLayersHint")}</small>
          </label>
          <label className="studio-field">
            <span>{t("studio.vaccineVector")}</span>
            <select value={vaccineVectorId} onChange={(e) => setVaccineVectorId(e.currentTarget.value)} disabled={busy}>
              <option value="">{t("studio.noneOption")}</option>
              {vectors.map((v) => (
                <option key={v.vector_id} value={v.vector_id}>{v.trait} ({v.vector_id})</option>
              ))}
            </select>
          </label>
        </div>
      </details>
    </section>
  );
}
