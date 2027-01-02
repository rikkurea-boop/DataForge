import { useState } from "react";
import { HuggingFaceHubSearchPullPanel } from "./HuggingFaceHubPanel";
import { useI18n } from "./i18n";

export interface ModelsHubPageProps {
  ready: boolean;
  onSelectModel?: (modelId: string) => void;
  onOpenLocalAi?: (modelPath: string) => void;
}

/**
 * Standalone Kho model (Model Hub) route matching `dataforge_ui_prototype.html`.
 * Reuses `HuggingFaceHubSearchPullPanel` (real Hub search, filters, hardware fit,
 * SHA-pinned downloads) inside the clean v3 light shell, alongside a dedicated
 * Fork Tree tab rendered on the light dot-grid surface.
 */
export function ModelsHubPage({
  ready,
  onSelectModel,
}: ModelsHubPageProps) {
  const { language } = useI18n();
  const isVi = language === "vi";
  const [tab, setTab] = useState<"hub" | "fork">("hub");

  return (
    <div className="mh3-page">
      <div className="mh3-toolbar">
        <div className="mh3-tabs" role="tablist" aria-label={isVi ? "Chế độ Kho model" : "Model Hub view"}>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "hub"}
            className={`mh3-tab${tab === "hub" ? " is-active" : ""}`}
            onClick={() => setTab("hub")}
          >
            {isVi ? "Khám phá & Thư viện" : "Discover & Library"}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "fork"}
            className={`mh3-tab${tab === "fork" ? " is-active" : ""}`}
            onClick={() => setTab("fork")}
          >
            {isVi ? "Cây nhánh Fork" : "Fork Tree"}
          </button>
        </div>
      </div>

      <div className="mh3-body">
        {tab === "hub" ? (
          <HuggingFaceHubSearchPullPanel
            ready={ready}
            onSelectBaseModel={(modelId: string) => onSelectModel?.(modelId)}
          />
        ) : (
          <div className="mh3-fork-surface" data-testid="models-fork-surface">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 14 }}>
              <strong style={{ fontSize: 14, color: "var(--df-text)" }}>
                {isVi ? "Cây nhánh phiên bản model (Fork Tree)" : "Model Lineage (Fork Tree)"}
              </strong>
              <span className="af3-pill is-accent">
                {isVi ? "Nền lưới chấm · SVG" : "Dot-grid · SVG"}
              </span>
            </div>
            <svg viewBox="0 0 640 160" style={{ width: "100%", maxWidth: 640, height: 160, display: "block" }} aria-hidden="true">
              <path d="M 110 80 C 175 80, 175 40, 240 40" fill="none" stroke="#4f46e5" strokeWidth="2.5" />
              <path d="M 110 80 C 175 80, 175 120, 240 120" fill="none" stroke="#d5d7e8" strokeWidth="2" />
              <path d="M 410 40 C 460 40, 460 40, 500 40" fill="none" stroke="#4f46e5" strokeWidth="2.5" />
              <rect x="20" y="54" width="110" height="52" rx="10" fill="#ffffff" stroke="#4f46e5" strokeWidth="2" />
              <text x="75" y="76" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111322">main</text>
              <text x="75" y="94" textAnchor="middle" fontSize="10" fill="#5a5f7a">base model</text>
              <rect x="240" y="14" width="170" height="52" rx="10" fill="#ebe9fe" stroke="#4f46e5" strokeWidth="2" />
              <text x="325" y="36" textAnchor="middle" fontSize="12" fontWeight="700" fill="#4338ca">fork/sft-v1</text>
              <text x="325" y="54" textAnchor="middle" fontSize="10" fill="#4338ca">AutoForge candidate</text>
              <rect x="240" y="94" width="170" height="52" rx="10" fill="#ffffff" stroke="#e6e7f0" strokeWidth="1.5" />
              <text x="325" y="116" textAnchor="middle" fontSize="12" fontWeight="600" fill="#2b2f45">fork/dpo-exp</text>
              <text x="325" y="134" textAnchor="middle" fontSize="10" fill="#5a5f7a">saved checkpoint</text>
              <rect x="500" y="14" width="120" height="52" rx="10" fill="#ecfdf3" stroke="#15803d" strokeWidth="1.5" />
              <text x="560" y="36" textAnchor="middle" fontSize="12" fontWeight="700" fill="#15803d">eval-pass</text>
              <text x="560" y="54" textAnchor="middle" fontSize="10" fill="#15803d">GGUF ready</text>
            </svg>
          </div>
        )}
      </div>
    </div>
  );
}
