import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider, languageKey, useI18n } from "./i18n";
import { EvalLabPage } from "./studio/EvalLabPage";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));
vi.mock("./WeightVectorInspector", () => ({
  WeightInspectorSection: () => <div data-testid="mock-weight-inspector" />,
  VectorInspectorSection: () => <div data-testid="mock-vector-inspector" />,
}));
vi.mock("./BehaviorLabWorkspace", () => ({
  BehaviorLabWorkspace: () => <div data-testid="mock-behavior-lab" />,
}));
vi.mock("./EvalLabV4Panel", () => ({
  EvalLabV4Panel: () => <div data-testid="mock-eval-v4" />,
}));
vi.mock("./HuggingFaceHubPanel", () => ({
  HuggingFaceHubPushPanel: () => <div data-testid="mock-hf-push" />,
}));

function LanguageToggle() {
  const { language, setLanguage } = useI18n();
  return (
    <button
      type="button"
      data-testid="toggle-lang"
      onClick={() => setLanguage(language === "en" ? "vi" : "en")}
    >
      toggle-lang
    </button>
  );
}

function renderEvalLab(initialLang: "en" | "vi" = "en") {
  window.localStorage.setItem(languageKey, initialLang);
  return render(
    <LanguageProvider>
      <LanguageToggle />
      <EvalLabPage
        ready
        workspace={{
          workspaceId: "ws-merge-stack-test",
          state: "ready",
          name: "Test Workspace",
          path: "/workspace",
        } as never}
      />
    </LanguageProvider>,
  );
}

beforeEach(() => {
  const storage = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  });
  invokeMock.mockReset();
  invokeMock.mockImplementation(async (command: string) => {
    if (command === "studio_overview") {
      return {
        vectors: [],
        runs: [],
        counts: { runs: 0, vectors: 0, manifests: 0 },
        colab: { execution_mode: "notebook_fallback" },
      };
    }
    if (command === "studio_runs_list") return { runs: [] };
    return {};
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("DF-116 MergeStackPanel wired into EvalLabPage", () => {
  it("mounts MergeStackPanel on the surgery view in EN and VI and keeps default Export GGUF fail-closed", async () => {
    renderEvalLab("en");

    // Not mounted on default adapters tab
    expect(screen.queryByTestId("merge-stack-panel")).not.toBeInTheDocument();

    // Switch to Weight Surgery tab
    fireEvent.click(screen.getByRole("tab", { name: "Weight Surgery" }));
    const panel = await screen.findByTestId("merge-stack-panel");
    expect(panel).toBeInTheDocument();
    expect(screen.getByText("Weight Surgery & Merge Stack")).toBeInTheDocument();

    // Fail-closed MISSING verdict, disabled Export GGUF button, no fabricated PASS
    const verdictBadge = screen.getByTestId("merge-stack-verdict-badge");
    expect(verdictBadge).toHaveTextContent("MISSING");
    expect(verdictBadge).not.toHaveTextContent("PASS");
    const exportBtnEn = screen.getByTestId("merge-stack-export-gguf");
    expect(exportBtnEn).toHaveTextContent("Export GGUF");
    expect(exportBtnEn).toBeDisabled();

    // Trigger honest IPC-pending inline note in EN
    fireEvent.click(screen.getByTestId("merge-stack-preview-btn"));
    const noticeEn = screen.getByTestId("merge-stack-ipc-notice");
    expect(noticeEn).toHaveTextContent("dforge surgery merge-stack-preview");
    expect(noticeEn).toHaveTextContent("pending backend adapter selection");

    // Switch language to VI and verify panel + notice update cleanly
    fireEvent.click(screen.getByTestId("toggle-lang"));
    expect(screen.getByText("Phẫu Thuật Trọng Số & Merge Stack")).toBeInTheDocument();
    const exportBtnVi = screen.getByTestId("merge-stack-export-gguf");
    expect(exportBtnVi).toHaveTextContent("Xuất GGUF");
    expect(exportBtnVi).toBeDisabled();
    expect(screen.getByTestId("merge-stack-ipc-notice")).toHaveTextContent("đang chờ chọn adapter backend");
    expect(screen.getByTestId("merge-stack-ipc-notice")).toHaveTextContent("dforge surgery merge-stack-preview");
  });

  it("supports adding and toggling a merge step in EvalLabPage surgery view without errors", async () => {
    renderEvalLab("en");

    fireEvent.click(screen.getByRole("tab", { name: "Weight Surgery" }));
    await screen.findByTestId("merge-stack-panel");

    expect(screen.getByTestId("merge-stack-empty")).toBeInTheDocument();

    fireEvent.change(screen.getByTestId("merge-stack-add-method"), { target: { value: "ties" } });
    fireEvent.click(screen.getByTestId("merge-stack-add-step"));

    expect(screen.getByTestId("merge-stack-step-step-1-ties")).toBeInTheDocument();

    const toggleBtn = screen.getByTestId("merge-stack-toggle-step-1-ties");
    expect(toggleBtn).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-pressed", "false");

    // Export stays disabled after step edits (no fake PASS or digest)
    expect(screen.getByTestId("merge-stack-export-gguf")).toBeDisabled();
    expect(screen.getByTestId("merge-stack-verdict-badge")).toHaveTextContent("MISSING");
  });
});
