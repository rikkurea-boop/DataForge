import { useEffect, useId, useRef, useState } from "react";
import { useI18n } from "./i18n";
import type { TranslationKey } from "./i18n";

export function InfoPopover({ label, text }: { label: string; text: string }) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLSpanElement>(null);
  const popId = useId();

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (ev: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(ev.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <span className="info-popover-wrap" ref={wrapRef}>
      <button
        type="button"
        className="info-popover-trigger"
        aria-label={label}
        aria-expanded={open}
        aria-describedby={open ? popId : undefined}
        onClick={() => setOpen((prev) => !prev)}
      >
        ?
      </button>
      {open && (
        <span id={popId} role="tooltip" className="info-popover-card">
          {text}
        </span>
      )}
    </span>
  );
}

export type HelpRoute = "overview" | "data" | "import" | "jobs" | "datasets" | "review" | "search" | "export" | "studio" | "eval" | "diagnostics" | "settings";

type HelpContent = { title: TranslationKey; purpose: TranslationKey; before: TranslationKey; steps: TranslationKey[]; result: TranslationKey; common: TranslationKey; next: TranslationKey };

const importHelp: HelpContent = { title: "help.import.title", purpose: "help.import.purpose", before: "help.import.before", steps: ["help.import.step1", "help.import.step2", "help.import.step3", "help.import.step4"], result: "help.import.result", common: "help.import.common", next: "help.import.next" };

const guideKeys: Record<HelpRoute, HelpContent> = {
  overview: { title: "help.overview.title", purpose: "help.overview.purpose", before: "help.overview.before", steps: ["help.overview.step1", "help.overview.step2", "help.overview.step3", "help.overview.step4", "help.overview.step5", "help.overview.step6"], result: "help.overview.result", common: "help.overview.common", next: "help.overview.next" },
  data: importHelp,
  import: importHelp,
  jobs: { title: "help.jobs.title", purpose: "help.jobs.purpose", before: "help.jobs.before", steps: ["help.jobs.step1", "help.jobs.step2", "help.jobs.step3"], result: "help.jobs.result", common: "help.jobs.common", next: "help.jobs.next" },
  datasets: { title: "help.datasets.title", purpose: "help.datasets.purpose", before: "help.datasets.before", steps: ["help.datasets.step1", "help.datasets.step2", "help.datasets.step3"], result: "help.datasets.result", common: "help.datasets.common", next: "help.datasets.next" },
  review: { title: "help.review.title", purpose: "help.review.purpose", before: "help.review.before", steps: ["help.review.step1", "help.review.step2", "help.review.step3"], result: "help.review.result", common: "help.review.common", next: "help.review.next" },
  search: { title: "help.search.title", purpose: "help.search.purpose", before: "help.search.before", steps: ["help.search.step1", "help.search.step2", "help.search.step3"], result: "help.search.result", common: "help.search.common", next: "help.search.next" },
  export: { title: "help.export.title", purpose: "help.export.purpose", before: "help.export.before", steps: ["help.export.step1", "help.export.step2", "help.export.step3"], result: "help.export.result", common: "help.export.common", next: "help.export.next" },
  studio: { title: "help.studio.title", purpose: "help.studio.purpose", before: "help.studio.before", steps: ["help.studio.step1", "help.studio.step2", "help.studio.step3"], result: "help.studio.result", common: "help.studio.common", next: "help.studio.next" },
  eval: { title: "help.eval.title", purpose: "help.eval.purpose", before: "help.eval.before", steps: ["help.eval.step1", "help.eval.step2", "help.eval.step3"], result: "help.eval.result", common: "help.eval.common", next: "help.eval.next" },
  diagnostics: { title: "help.diagnostics.title", purpose: "help.diagnostics.purpose", before: "help.diagnostics.before", steps: ["help.diagnostics.step1", "help.diagnostics.step2", "help.diagnostics.step3"], result: "help.diagnostics.result", common: "help.diagnostics.common", next: "help.diagnostics.next" },
  settings: { title: "help.settings.title", purpose: "help.settings.purpose", before: "help.settings.before", steps: ["help.settings.step1", "help.settings.step2"], result: "help.settings.result", common: "help.settings.common", next: "help.settings.next" },
};

export function ContextHelpDialog({ route, open, onClose }: { route: HelpRoute; open: boolean; onClose: () => void }) {
  const { t } = useI18n();
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const keys = guideKeys[route];

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.preventDefault(); onClose(); return; }
      if (event.key !== "Tab" || !dialogRef.current) return;
      const controls = [...dialogRef.current.querySelectorAll<HTMLElement>('button:not([disabled]), a[href], [tabindex="0"]')];
      if (!controls.length) return;
      const first = controls[0];
      const last = controls[controls.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => { document.removeEventListener("keydown", onKeyDown); previous?.focus(); };
  }, [open, onClose]);

  if (!open) return null;
  return <div className="help-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <section className="help-dialog" role="dialog" aria-modal="true" aria-labelledby="context-help-title" ref={dialogRef}>
      <header className="help-dialog-header"><div><span className="eyebrow">{t("help.purpose")}</span><h2 id="context-help-title">{t(keys.title)}</h2></div><button ref={closeRef} type="button" className="secondary-action help-close" onClick={onClose} aria-label={t("help.close")}>×</button></header>
      <div className="help-dialog-content">
        <section><h3>{t("help.purpose")}</h3><p>{t(keys.purpose)}</p></section>
        <section><h3>{t("help.before")}</h3><p>{t(keys.before)}</p></section>
        <section><h3>{t("help.steps")}</h3><ol>{keys.steps.map((key) => <li key={key}>{t(key)}</li>)}</ol></section>
        <section><h3>{t("help.result")}</h3><p>{t(keys.result)}</p></section>
        <section><h3>{t("help.common")}</h3><p>{t(keys.common)}</p></section>
        <section><h3>{t("help.next")}</h3><p>{t(keys.next)}</p></section>
      </div>
    </section>
  </div>;
}
