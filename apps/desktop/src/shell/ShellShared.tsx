import type { ReactNode } from "react";
import { type WorkspaceResult } from "../desktopIpc";
import type { TranslationKey } from "../i18n";

export type Theme = "system" | "light" | "dark" | "amber";
export type UiMode = "simple" | "pro";
export type OnboardingStep = "welcome" | "workspace" | "readiness" | null;
export type RouteId =
  | "home"
  | "data"
  | "models"
  | "studio"
  | "eval"
  | "research"
  | "pro-labs"
  | "impact"
  | "local-ai"
  | "diagnostics"
  | "settings";

export type LegacyRouteId = "sources" | "jobs" | "datasets" | "review" | "search" | "export";
export type AnyRouteTarget = RouteId | LegacyRouteId;

export type Route = {
  id: RouteId;
  label: string;
  icon: string;
};

export const routeKeys: Record<RouteId, { label: TranslationKey; description: TranslationKey; emptyTitle: TranslationKey; emptyBody: TranslationKey }> = {
  home: { label: "nav.overview", description: "route.overview.description", emptyTitle: "empty.overview.title", emptyBody: "empty.overview.body" },
  data: { label: "nav.dataHub", description: "route.data.description", emptyTitle: "empty.data.title", emptyBody: "empty.data.body" },
  models: { label: "nav.modelHub", description: "route.studio.description", emptyTitle: "nav.modelHub", emptyBody: "route.studio.description" },
  studio: { label: "nav.studio", description: "route.studio.description", emptyTitle: "empty.studio.title", emptyBody: "empty.studio.body" },
  eval: { label: "nav.eval", description: "route.eval.description", emptyTitle: "empty.eval.title", emptyBody: "empty.eval.body" },
  "local-ai": { label: "nav.localAi", description: "help.local-ai.purpose", emptyTitle: "ai.empty", emptyBody: "help.local-ai.before" },
  research: { label: "nav.research", description: "research.purpose", emptyTitle: "nav.research", emptyBody: "research.before" },
  "pro-labs": { label: "nav.proLabs", description: "route.proLabs.description", emptyTitle: "nav.proLabs", emptyBody: "route.proLabs.description" },
  impact: { label: "nav.impact", description: "route.impact.description", emptyTitle: "empty.impact.title", emptyBody: "empty.impact.body" },
  diagnostics: { label: "nav.diagnostics", description: "route.diagnostics.description", emptyTitle: "empty.diagnostics.title", emptyBody: "empty.diagnostics.body" },
  settings: { label: "nav.settings", description: "route.settings.description", emptyTitle: "empty.settings.title", emptyBody: "empty.settings.body" },
};

export function workspaceStateLabel(state: WorkspaceResult["state"], t: (key: TranslationKey) => string): string {
  return t(({ not_selected: "status.workspaceNotSelected", missing: "status.workspaceMissing", valid: "status.workspaceReady", invalid: "status.workspaceInvalid", version_mismatch: "status.versionMismatch" } as const)[state]);
}

export function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  const paths: Record<string, ReactNode> = {
    home: <><path d="m3 10 9-7 9 7" /><path d="M5 9v11h14V9" /><path d="M9 20v-6h6v6" /></>,
    source: <><path d="M12 16V4" /><path d="m7 9 5-5 5 5" /><path d="M4 16v4h16v-4" /></>,
    jobs: <><rect x="3" y="4" width="18" height="16" rx="3" /><path d="M8 9h8M8 13h5" /></>,
    datasets: <><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5" /><path d="M4 12v7c0 1.7 3.6 3 8 3 2 0 3.9-.3 5.3-.9" /></>,
    review: <><path d="M8 4h12v16H8z" /><path d="M4 8H3v12h12v-1" /><path d="m11 12 2 2 4-4" /></>,
    search: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 5 5" /></>,
    export: <><path d="M12 15V3" /><path d="m7 8 5-5 5 5" /><path d="M4 14v6h16v-6" /></>,
    chat: <path d="M4 4h16v13H9l-5 4zM8 9h8M8 13h5" />,
    research: <path d="M9 3h6m-5 0v7L4 20q0 1 1 1h14q1 0 1-1l-6-10V3M8 14h8" />,
    impact: <><circle cx="12" cy="12" r="9" /><circle cx="12" cy="12" r="5" /><path d="m12 12 7-7" /></>,
    diagnostics: <><path d="M4 12h3l2-6 4 12 2-6h5" /><circle cx="12" cy="12" r="9" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.1 1.8-1.7 2.9-2.1-.5a8 8 0 0 1-1.7 1l-.4 2.2h-3.4l-.4-2.2a8 8 0 0 1-1.7-1l-2.1.5-1.7-2.9 1.1-1.8A8 8 0 0 1 6 13l-2-1 1-3.3 2.2-.2a8 8 0 0 1 1-1.7l-.6-2.1 3-1.7 1.7 1.3a8 8 0 0 1 2 0l1.7-1.3 3 1.7-.6 2.1a8 8 0 0 1 1 1.7l2.2.2 1 3.3-2 1a8 8 0 0 1-.3 2Z" transform="translate(-1 -1) scale(.92)" /></>,
    chevron: <path d="m9 18 6-6-6-6" />,
    close: <path d="M6 6l12 12M18 6 6 18" />,
    plus: <path d="M12 5v14M5 12h14" />,
    folder: <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" />,
    brand: <path d="M2.5 8.5 H8 V7 H21.5 V9.5 H18 C16.5 11.5 16.5 14.5 17.8 16.5 H19.5 V18.5 H5.5 V16.5 H7.2 C8.5 14.5 8.5 12.5 7.4 11.2 C4.8 11 3.1 9.9 2.5 8.5 Z" />,
    sidebar: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M9 4v16" /></>,
    split: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M12 4v16" /></>,
    panel: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M3 14h18" /></>,
    spark: <><path d="m12 3 1.6 6.4L20 11l-6.4 1.6L12 19l-1.6-6.4L4 11l6.4-1.6L12 3Z" /><path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z" /></>,
  };

  return <svg {...common}>{paths[name] ?? paths.spark}</svg>;
}
