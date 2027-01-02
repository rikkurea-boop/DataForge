import { useCallback, useEffect, useState } from "react";
import {
  DesktopIpcError,
  desktopIpc,
  type PluginInspection,
  type PluginManagerResult,
  type PluginView,
} from "../desktopIpc";
import { useI18n } from "../i18n";
import type { TranslationKey } from "../i18n";

export function usePluginInstallation() {
  const [busy, setBusy] = useState(false);
  const [installOperationId, setOperationId] = useState<string | null>(null);
  const [installState, setInstallState] = useState("PREPARING");
  const [completed, setCompleted] = useState<Awaited<ReturnType<typeof desktopIpc.pluginInstallStatus>> | null>(null);
  const [failed, setFailed] = useState(false);
  const setInstallOperationId = useCallback((id: string | null) => {
    setCompleted(null);
    setFailed(false);
    setOperationId(id);
  }, []);
  useEffect(() => {
    if (!installOperationId) return;
    let active = true;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const operation = await desktopIpc.pluginInstallStatus(installOperationId);
        if (!active) return;
        setInstallState(operation.state);
        if (operation.state === "READY" || operation.state === "FAILED") {
          setCompleted(operation);
          setOperationId(null);
        } else timer = window.setTimeout(poll, 500);
      } catch {
        if (active) { setOperationId(null); setFailed(true); }
      }
    };
    void poll();
    return () => { active = false; window.clearTimeout(timer); };
  }, [installOperationId]);
  return { busy, setBusy, installOperationId, setInstallOperationId, installState, setInstallState, completed, failed };
}

export function PluginManagerSection({ installation }: { installation: ReturnType<typeof usePluginInstallation> }) {
  const { t } = useI18n();
  const [manager, setManager] = useState<PluginManagerResult | null>(null);
  const [repositoryUrl, setRepositoryUrl] = useState("");
  const [inspection, setInspection] = useState<PluginInspection | null>(null);
  const [installConfirmed, setInstallConfirmed] = useState(false);
  const { busy, setBusy, installOperationId, setInstallOperationId, installState, setInstallState, completed, failed } = installation;
  const [capabilityWarning, setCapabilityWarning] = useState<"documents" | "asr" | null>(null);
  const [capabilityInstallConfirmed, setCapabilityInstallConfirmed] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [technicalDetail, setTechnicalDetail] = useState<string | null>(null);
  const [developerWarning, setDeveloperWarning] = useState(false);
  const [developerConfirmed, setDeveloperConfirmed] = useState(false);
  const [trustingPlugin, setTrustingPlugin] = useState<string | null>(null);
  const [trustConfirmed, setTrustConfirmed] = useState(false);
  const [removingPlugin, setRemovingPlugin] = useState<string | null>(null);
  const [removeConfirmed, setRemoveConfirmed] = useState(false);

  const refresh = useCallback(async () => {
    setTrustingPlugin(null);
    setTrustConfirmed(false);
    setRemovingPlugin(null);
    setRemoveConfirmed(false);
    try {
      setManager(await desktopIpc.listPlugins());
      setMessage(null);
      setTechnicalDetail(null);
    } catch {
      setMessage(t("plugins.loadFailed"));
    }
  }, [t]);

  useEffect(() => { void refresh(); }, [refresh]);

  useEffect(() => {
    if (failed) { setMessage(t("plugins.actionFailed")); return; }
    if (!completed) return;
    void refresh().then(() => {
      setMessage(completed.state === "READY"
        ? completed.capability
          ? t("plugins.capabilityInstallDone", { capability: t(`plugins.${completed.capability}` as TranslationKey) })
          : t("plugins.installedBlocked")
        : t("plugins.installFailed", { code: completed.error_code ?? "DF910" }));
      setTechnicalDetail(completed.state === "FAILED" ? completed.technical_detail ?? null : null);
    });
  }, [completed, failed, refresh, t]);

  const run = async (action: () => Promise<unknown>, success: string) => {
    setBusy(true);
    setMessage(null);
    try {
      await action();
      await refresh();
      setMessage(success);
    } catch {
      setMessage(t("plugins.actionFailed"));
    } finally {
      setBusy(false);
    }
  };

  const runE4Diagnostic = async (pluginId: string) => {
    setBusy(true);
    setMessage(null);
    setTechnicalDetail(null);
    try {
      const result = await desktopIpc.invokePlugin(pluginId, { text: "hello" });
      setMessage(t("plugins.e4DiagnosticResult", { result: JSON.stringify(result) }));
    } catch (reason) {
      setMessage(reason instanceof DesktopIpcError
        ? `${t("common.error.operation")} (${reason.diagnostic.code})`
        : t("common.error.operation"));
    } finally {
      setBusy(false);
    }
  };

  const inspect = async () => {
    setBusy(true);
    setMessage(null);
    setInspection(null);
    setInstallConfirmed(false);
    try {
      const result = await desktopIpc.inspectPluginRepository(repositoryUrl.trim());
      setInspection(result);
      setMessage(result.status === "ADAPTER_REQUIRED" ? t("plugins.adapterRequired") : null);
    } catch {
      setMessage(t("plugins.inspectFailed"));
    } finally {
      setBusy(false);
    }
  };

  const recentCapabilityFailure = manager?.recent_capability_failure;
  const recentPluginFailure = manager?.recent_plugin_failure;
  const plugins = manager?.plugins ?? [];
  const e4Fixture = manager?.developer_mode
    ? plugins.find((plugin) => plugin.id === "dataforge-e4-fixture"
      && plugin.repository_url === "https://github.com/rikkurea-boop/dataforge-plugin-fixture-e4"
      && plugin.revision === "26034880e4d2359e0c2406ef40754f4ca28e82c4"
      && plugin.trusted_revision === plugin.revision
      && plugin.runtime_type === "python"
      && plugin.capabilities.includes("transform"))
    : undefined;
  const capabilities = [
    { id: "documents" as const, title: t("plugins.documents"), detail: t("plugins.documentsDetail"), statusId: "documents" },
    { id: "media" as const, title: t("plugins.media"), detail: t("plugins.mediaDetail"), statusId: "media" },
    { id: "asr" as const, title: t("plugins.asr"), detail: t("plugins.asrDetail"), statusId: "asr" },
  ];

  return (
    <article className="settings-card plugin-manager-card" aria-labelledby="plugins-title">
      <div className="settings-section-heading">
        <div><div className="eyebrow">{t("plugins.eyebrow")}</div><h2 id="plugins-title">{t("plugins.title")}</h2></div>
        <button className="secondary-action" type="button" onClick={() => void refresh()} disabled={busy || Boolean(installOperationId)}>{t("plugins.refresh")}</button>
      </div>
      <p className="settings-intro">{t("plugins.intro")}</p>
      {recentCapabilityFailure && <section className="d5-capability-install-failure" role="status">
        <strong>{t("diagnostics.recentCapabilityFailure")}</strong>
        <p>{t(recentCapabilityFailure.capability === "documents" ? "plugins.documents" : "plugins.asr")} — {t("plugins.installFailed", { code: recentCapabilityFailure.error_code || "DF910" })}</p>
        {recentCapabilityFailure.technical_detail && <details>
          <summary>{t("diagnostics.technicalDetails")}</summary>
          <pre>{recentCapabilityFailure.technical_detail}</pre>
        </details>}
      </section>}
      {recentPluginFailure && <section className="d5-capability-install-failure" role="status">
        <strong>{t("diagnostics.recentPluginFailure")}</strong>
        <p><code>{recentPluginFailure.diagnostic_code}</code> · {recentPluginFailure.phase}</p>
      </section>}
      {message && <p className="plugin-message" role="status">{message}</p>}
      {technicalDetail && <details className="plugin-technical-details">
        <summary>{t("plugins.technicalDetails")}</summary>
        <pre>{technicalDetail}</pre>
      </details>}
      {installOperationId && <div className="plugin-install-progress" role="status" aria-live="polite">
        <strong>{t(`plugins.phase.${installState.toLowerCase()}` as TranslationKey)}</strong>
        <ol>{(["preparing", "downloading", "installing", "verifying"] as const).map((phase) => <li key={phase} className={phase === installState.toLowerCase() ? "current" : ""}>{t(`plugins.phase.${phase}` as TranslationKey)}</li>)}</ol>
      </div>}

      <section className="plugin-section" aria-labelledby="installed-plugins-title">
        <h3 id="installed-plugins-title">{t("plugins.installed")}</h3>
        {manager === null ? <p>{t("plugins.loading")}</p> : plugins.length === 0 ? <p>{t("plugins.none")}</p> : (
          <div className="plugin-list">
            {plugins.map((plugin) => <PluginCard
              key={pluginIdentity(plugin)}
              plugin={plugin}
              developerMode={manager.developer_mode}
              busy={busy}
              trusting={trustingPlugin === pluginIdentity(plugin)}
              trustConfirmed={trustConfirmed}
              removing={removingPlugin === pluginIdentity(plugin)}
              removeConfirmed={removeConfirmed}
              onTrust={() => { setTrustingPlugin(pluginIdentity(plugin)); setTrustConfirmed(false); }}
              onTrustCancel={() => setTrustingPlugin(null)}
              onTrustConfirm={() => void run(async () => {
                if (!trustConfirmed || trustingPlugin !== pluginIdentity(plugin) || !plugin.repository_url) throw new Error("missing confirmed repository identity");
                return desktopIpc.trustPluginRevision(plugin.id, plugin.repository_url, plugin.revision);
              }, t("plugins.trusted")).then(() => setTrustingPlugin(null))}
              onTrustCheck={setTrustConfirmed}
              onToggle={() => void run(() => desktopIpc.setPluginEnabled(plugin.id, !plugin.enabled), plugin.enabled ? t("plugins.disabled") : t("plugins.enabled"))}
              onRemove={() => { setRemovingPlugin(pluginIdentity(plugin)); setRemoveConfirmed(false); }}
              onRemoveCancel={() => setRemovingPlugin(null)}
              onRemoveConfirm={() => {
                if (!removeConfirmed || removingPlugin !== pluginIdentity(plugin)) return;
                void run(() => desktopIpc.removePlugin(plugin.id), t("plugins.removed")).then(() => setRemovingPlugin(null));
              }}
              onRemoveCheck={setRemoveConfirmed}
              t={t}
            />)}
          </div>
        )}
        {e4Fixture && <button className="secondary-action" type="button" disabled={busy} onClick={() => void runE4Diagnostic(e4Fixture.id)}>{t("plugins.e4Diagnostic")}</button>}
      </section>

      <section className="plugin-section" aria-labelledby="capabilities-title">
        <h3 id="capabilities-title">{t("plugins.availableCapabilities")}</h3>
        <div className="plugin-capability-list">
          {capabilities.map((capability) => {
            const status = manager?.capabilities.find((item) => item.id === capability.statusId);
            return <div className="plugin-capability" key={capability.id}>
              <div><strong>{capability.title}</strong><p>{capability.detail}</p></div>
              <div className="plugin-capability-actions">
                <span className={`plugin-state-badge${status?.state === "READY" ? " is-ready" : ""}`}>{t(`plugins.capabilityState.${(status?.state ?? "NOT_INSTALLED").toLowerCase()}` as TranslationKey)}</span>
                {capability.id === "documents" && status?.state === "NOT_INSTALLED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => { setCapabilityWarning("documents"); setCapabilityInstallConfirmed(false); }}>{t("plugins.installDocuments")}</button>}
                {capability.id === "documents" && status?.state === "ASSETS_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => void desktopIpc.selectCapabilityPath("docling_artifacts").then(() => refresh()).catch(() => setMessage(t("plugins.assetSetupFailed")))}>{t("plugins.chooseDocumentAssets")}</button>}
                {capability.id === "media" && status?.state === "RUNTIME_REQUIRED" && <span className="plugin-inline-help">{t("plugins.ffmpegRequired")}</span>}
                {capability.id === "asr" && status?.state === "RUNTIME_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => { setCapabilityWarning("asr"); setCapabilityInstallConfirmed(false); }}>{t("plugins.installAsr")}</button>}
                {capability.id === "asr" && status?.state === "MODEL_REQUIRED" && <button className="secondary-action" type="button" disabled={busy || Boolean(installOperationId)} onClick={() => void desktopIpc.selectCapabilityPath("asr_model").then(() => refresh()).catch(() => setMessage(t("plugins.assetSetupFailed")))}>{t("plugins.chooseAsrModel")}</button>}
              </div>
            </div>;
          })}
        </div>
        {capabilityWarning && <div className="plugin-warning" role="group" aria-label={t("plugins.capabilityInstallWarningTitle")}>
          <strong>{t("plugins.capabilityInstallWarningTitle")}</strong>
          <p>{t(capabilityWarning === "documents" ? "plugins.documentInstallNotice" : "plugins.asrInstallNotice")}</p>
          <label className="plugin-confirm"><input type="checkbox" checked={capabilityInstallConfirmed} onChange={(event) => setCapabilityInstallConfirmed(event.target.checked)} />{t("plugins.capabilityInstallConfirm")}</label>
          <button className="primary-action" type="button" disabled={busy || Boolean(installOperationId) || !capabilityInstallConfirmed} onClick={() => {
            const capability = capabilityWarning;
            setBusy(true);
            void desktopIpc.installCapability(capability, true).then((operation) => {
              setTechnicalDetail(null);
              setInstallOperationId(operation.install_id);
              setInstallState(operation.state);
              setCapabilityWarning(null);
              setCapabilityInstallConfirmed(false);
            }).catch(() => setMessage(t("plugins.actionFailed"))).finally(() => setBusy(false));
          }}>{t("plugins.installConfirmed")}</button>
          <button className="secondary-action" type="button" onClick={() => setCapabilityWarning(null)}>{t("plugins.cancel")}</button>
        </div>}
      </section>

      <section className="plugin-section" aria-labelledby="repository-title">
        <h3 id="repository-title">{t("plugins.installFromRepository")}</h3>
        <label className="plugin-field-label" htmlFor="plugin-repository-url">{t("plugins.repositoryUrl")}</label>
        <div className="plugin-repository-form">
          <input id="plugin-repository-url" type="url" value={repositoryUrl} onChange={(event) => { setRepositoryUrl(event.target.value); setInspection(null); }} placeholder="https://github.com/owner/plugin" autoComplete="url" />
          <button className="secondary-action" type="button" onClick={() => void inspect()} disabled={busy || Boolean(installOperationId) || !repositoryUrl.trim()}>{busy ? t("plugins.working") : t("plugins.inspect")}</button>
        </div>
        {inspection?.status === "READY_TO_REVIEW" && inspection.manifest && (
          <div className="plugin-review" aria-label={t("plugins.reviewSummary")}>
            <strong>{inspection.manifest.name} · {inspection.manifest.plugin_id}</strong>
            <span>{t("plugins.exactRevision")}: <code>{inspection.revision}</code></span>
            <span>{t("plugins.versionApi", { version: inspection.manifest.version, api: inspection.manifest.plugin_api })}</span>
            <span>{t("plugins.runtimeType")}: {inspection.manifest.runtime_type}</span>
            <span>{t("plugins.requestedPermissions")}: {inspection.manifest.permissions.join(", ") || t("plugins.noneDeclared")}</span>
            <span>{t("plugins.dependencies")}: {inspection.manifest.dependencies.join(", ") || t("plugins.noneDeclared")}</span>
            <span>{t("plugins.permissionDiff", {
              added: inspection.permission_diff?.added.join(", ") || t("plugins.none"),
              removed: inspection.permission_diff?.removed.join(", ") || t("plugins.none"),
            })}</span>
            <span>{t("plugins.codeHashes")}: <code>{inspection.manifest_sha256}</code> · <code>{inspection.tree_sha256}</code></span>
            <p>{t("plugins.repositoryInstallDetails")}</p>
            {inspection.existing_plugin ? <p>{t("plugins.updateReviewOnly")}</p> : <>
              <label className="plugin-confirm"><input type="checkbox" checked={installConfirmed} onChange={(event) => setInstallConfirmed(event.target.checked)} />{t("plugins.confirmInstall")}</label>
              <button className="primary-action" type="button" disabled={busy || Boolean(installOperationId) || !installConfirmed} onClick={() => {
                setBusy(true);
                void desktopIpc.installPluginRepository(inspection).then((operation) => {
                  setInstallOperationId(operation.install_id);
                  setInstallState(operation.state);
                  setInstallConfirmed(false);
                  setMessage(null);
                }).catch(() => setMessage(t("plugins.actionFailed"))).finally(() => setBusy(false));
              }}>{t("plugins.installPinned")}</button>
            </>}
          </div>
        )}
      </section>

      <section className="plugin-section plugin-advanced" aria-labelledby="developer-mode-title">
        <h3 id="developer-mode-title">{t("plugins.advanced")}</h3>
        <div className="plugin-developer-mode">
          <div><strong>{t("plugins.developerMode")}</strong><p>{t("plugins.developerModeHelp")}</p></div>
          <span className={manager?.developer_mode ? "plugin-warning-badge" : "plugin-state-badge"}>{manager?.developer_mode ? t("plugins.on") : t("plugins.off")}</span>
        </div>
        {manager?.developer_mode && <p className="plugin-warning" role="alert">{t("plugins.persistentWarning")}</p>}
        {developerWarning ? <div className="plugin-warning" role="group" aria-label={t("plugins.developerWarningTitle")}>
          <strong>{t("plugins.developerWarningTitle")}</strong>
          <p>{t("plugins.developerWarningBody")}</p>
          <label className="plugin-confirm"><input type="checkbox" checked={developerConfirmed} onChange={(event) => setDeveloperConfirmed(event.target.checked)} />{t("plugins.developerWarningConfirm")}</label>
          <button className="primary-action" type="button" disabled={busy || !developerConfirmed} onClick={() => void run(async () => {
            await desktopIpc.setDeveloperMode(true);
            setDeveloperWarning(false);
            setDeveloperConfirmed(false);
          }, t("plugins.developerModeEnabled"))}>{t("plugins.enableDeveloperMode")}</button>
          <button className="secondary-action" type="button" onClick={() => setDeveloperWarning(false)}>{t("plugins.cancel")}</button>
        </div> : <button className="secondary-action" type="button" disabled={busy || manager === null} onClick={() => manager?.developer_mode ? void run(() => desktopIpc.setDeveloperMode(false), t("plugins.developerModeDisabled")) : (setDeveloperWarning(true), setDeveloperConfirmed(false))}>{manager?.developer_mode ? t("plugins.turnOffDeveloperMode") : t("plugins.turnOnDeveloperMode")}</button>}
      </section>
    </article>
  );
}

function pluginIdentity(plugin: PluginView): string {
  return JSON.stringify([plugin.id, plugin.repository_url, plugin.revision]);
}

function PluginCard({ plugin, developerMode, busy, trusting, trustConfirmed, removing, removeConfirmed, onTrust, onTrustCancel, onTrustConfirm, onTrustCheck, onToggle, onRemove, onRemoveCancel, onRemoveConfirm, onRemoveCheck, t }: {
  plugin: PluginView; developerMode: boolean; busy: boolean; trusting: boolean; trustConfirmed: boolean; removing: boolean; removeConfirmed: boolean;
  onTrust: () => void; onTrustCancel: () => void; onTrustConfirm: () => void; onTrustCheck: (value: boolean) => void;
  onToggle: () => void; onRemove: () => void; onRemoveCancel: () => void; onRemoveConfirm: () => void; onRemoveCheck: (value: boolean) => void;
  t: ReturnType<typeof useI18n>["t"];
}) {
  const verified = plugin.trust_class === "DATAFORGE_VERIFIED";
  const trustedExactRevision = developerMode && plugin.trusted_revision === plugin.revision;
  return <article className="plugin-card" aria-label={`${plugin.name} · ${plugin.id}`}>
    <div className="plugin-card-heading"><div><h4>{plugin.name}</h4><code>{plugin.id}</code></div><span className="plugin-state-badge">{t(`plugins.trust.${plugin.trust_class}` as TranslationKey)}</span></div>
    <div className="plugin-facts">
      <span>{t("plugins.version")}: {plugin.version}</span><span>{t("plugins.revision")}: <code>{plugin.revision}</code></span>
      <span>{t("plugins.source")}: {plugin.source}{plugin.repository_url ? ` · ${plugin.repository_url}` : ""}</span>
      <span>{t("plugins.runtimeType")}: {plugin.runtime_type}</span><span>{t("plugins.state")}: {plugin.state}</span>
      <span>{t("plugins.health")}: {plugin.health}</span><span>{t("plugins.enabledState")}: {plugin.enabled ? t("plugins.on") : t("plugins.off")}</span>
      <span>{t("plugins.capabilities")}: {plugin.capabilities.join(", ") || t("plugins.none")}</span>
      <span>{t("plugins.declaredPermissions")}: {plugin.permissions.join(", ") || t("plugins.noneDeclared")}</span>
    </div>
    <p className="plugin-boundary-note">{t(plugin.permission_semantics === "DECLARED_NOT_OS_ENFORCED" ? "plugins.permissionsInformative" : "plugins.permissionsMediated")} {t("plugins.processNotSandboxed")}</p>
    {!verified && plugin.trust_class === "COMMUNITY" && <p className="plugin-boundary-note">{t("plugins.communityNotAudited")}</p>}
    <div className="plugin-actions">
      {plugin.state === "BLOCKED_BY_TRUST" && developerMode && <button className="primary-action" type="button" disabled={busy} onClick={onTrust}>{t("plugins.reviewTrust")}</button>}
      {plugin.state === "DISABLED" && (verified || trustedExactRevision) && <button className="secondary-action" type="button" disabled={busy} onClick={onToggle}>{t("plugins.enable")}</button>}
      {plugin.enabled && <button className="secondary-action" type="button" disabled={busy} onClick={onToggle}>{t("plugins.disable")}</button>}
      {!verified && <button className="secondary-action" type="button" disabled={busy} onClick={onRemove}>{t("plugins.removeRuntime")}</button>}
    </div>
    {trusting && <div className="plugin-warning" role="group" aria-label={t("plugins.trustWarningTitle")}>
      <strong>{t("plugins.trustWarningTitle")}</strong><p>{t("plugins.trustWarningBody", { revision: plugin.revision })}</p>
      <label className="plugin-confirm"><input type="checkbox" checked={trustConfirmed} onChange={(event) => onTrustCheck(event.target.checked)} />{t("plugins.trustWarningConfirm")}</label>
      <button className="primary-action" type="button" disabled={busy || !trustConfirmed || !plugin.repository_url} onClick={onTrustConfirm}>{t("plugins.trustRevision")}</button>
      <button className="secondary-action" type="button" onClick={onTrustCancel}>{t("plugins.cancel")}</button>
    </div>}
    {removing && <div className="plugin-warning" role="group" aria-label={t("plugins.removeWarningTitle")}>
      <strong>{t("plugins.removeWarningTitle")}</strong><p>{t("plugins.removeWarningBody")}</p>
      <label className="plugin-confirm"><input type="checkbox" checked={removeConfirmed} onChange={(event) => onRemoveCheck(event.target.checked)} />{t("plugins.removeWarningConfirm")}</label>
      <button className="primary-action" type="button" disabled={busy || !removeConfirmed} onClick={onRemoveConfirm}>{t("plugins.removeRuntime")}</button>
      <button className="secondary-action" type="button" onClick={onRemoveCancel}>{t("plugins.cancel")}</button>
    </div>}
  </article>;
}
