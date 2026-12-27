import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { StudioNavigation } from "./BehaviorLabPanel";
import { BehaviorLabWorkspace } from "./BehaviorLabWorkspace";
import { LanguageProvider, useI18n } from "./i18n";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const baseCases = [
  {
    case_id: "c1",
    prompt: "Capital of Vietnam?",
    bad_output: "Wrong",
    corrected_output: "Hanoi",
    split: "train" as const,
    status: "approved" as const,
    redaction_count: 1,
    expected_rule: null,
  },
  {
    case_id: "h1",
    prompt: "Holdout question",
    bad_output: "Wrong holdout",
    corrected_output: null,
    split: "holdout" as const,
    status: "pending" as const,
    redaction_count: 0,
    expected_rule: null,
  },
];

beforeEach(() => {
  try { window.localStorage?.clear?.(); } catch {}
  invokeMock.mockReset();
});

afterEach(() => {
  cleanup();
});

function renderWorkspace(
  language: "en" | "vi",
  onOpenStudio = vi.fn(),
) {
  function LanguageSwitch() {
    const { setLanguage } = useI18n();
    return <button onClick={() => setLanguage(language)}>SwitchLang</button>;
  }
  const view = render(
    <LanguageProvider>
      <StudioNavigation.Provider value={onOpenStudio}>
        <LanguageSwitch />
        <BehaviorLabWorkspace />
      </StudioNavigation.Provider>
    </LanguageProvider>,
  );
  fireEvent.click(screen.getByText("SwitchLang"));
  return { ...view, onOpenStudio };
}

describe("DF-102 BehaviorLabWorkspace", () => {
  it("imports transcripts in ONE behavior_import call and surfaces exact line errors", async () => {
    let cases = [...baseCases];
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "behavior_list") return { ok: true, cases, count: cases.length };
      if (cmd === "behavior_import") {
        return { ok: false, error: "Malformed JSONL at line 3: Expecting value" };
      }
      return { ok: true };
    });
    renderWorkspace("en");

    const fileInput = await screen.findByLabelText("Transcript (JSON or JSONL)");
    const badContent = '{"prompt":"a","bad_output":"1"}\n{"prompt":"b","bad_output":"2"}\n{broken\n';
    const badFile = new File([badContent], "batch.jsonl");
    Object.defineProperty(badFile, "text", { value: async () => badContent });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    fireEvent.click(screen.getByRole("button", { name: "Import and redact" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("line 3");
    const importCalls = invokeMock.mock.calls.filter(([cmd]) => cmd === "behavior_import");
    const captureCalls = invokeMock.mock.calls.filter(([cmd]) => cmd === "behavior_capture");
    expect(importCalls).toHaveLength(1);
    expect(captureCalls).toHaveLength(0);

    // Oversized file is blocked before invoking IPC or reading text.
    const oversized = new File(["x"], "huge.jsonl");
    Object.defineProperty(oversized, "size", { value: 64 * 1024 * 1024 + 1 });
    fireEvent.change(fileInput, { target: { files: [oversized] } });
    fireEvent.click(screen.getByRole("button", { name: "Import and redact" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("64 MiB");
    expect(invokeMock.mock.calls.filter(([cmd]) => cmd === "behavior_import")).toHaveLength(1);
  });

  it("persists revocation via behavior_review and refreshes list", async () => {
    let currentCases: Array<{
      case_id: string;
      prompt: string;
      bad_output: string;
      corrected_output: string | null;
      split: "train" | "holdout";
      status: "pending" | "approved" | "rejected";
      redaction_count: number;
      expected_rule: null;
    }> = [...baseCases];
    invokeMock.mockImplementation(async (cmd: string, args?: Record<string, unknown>) => {
      if (cmd === "behavior_list") return { ok: true, cases: currentCases, count: currentCases.length };
      if (cmd === "behavior_review") {
        currentCases = currentCases.map((item) =>
          item.case_id === args?.caseId ? { ...item, status: "pending" as const } : item,
        );
        return { ok: true, ...currentCases[0] };
      }
      return { ok: true };
    });

    renderWorkspace("en");
    fireEvent.click(await screen.findByText(/Approved · Capital of Vietnam/));
    fireEvent.click(screen.getByRole("button", { name: "Revoke approval" }));

    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith("behavior_review", {
        caseId: "c1",
        status: "pending",
      }),
    );
    expect(await screen.findByText(/Pending · Capital of Vietnam/)).toBeInTheDocument();
  });

  it.each([
    ["en", "SFT", "sft", "Send approved set to Studio", "Dataset format", "Training objective"],
    ["vi", "preference", "orpo", "Đưa bộ đã duyệt vào Studio", "Định dạng dữ liệu", "Mục tiêu huấn luyện"],
  ] as const)(
    "hands off approved dataset to Studio (%s / %s)",
    async (language, _label, objective, btnLabel, formatLabel, objectiveLabel) => {
      const format = objective === "sft" ? "sft" : "preference";
      invokeMock.mockImplementation(async (cmd: string) => {
        if (cmd === "behavior_list") return { ok: true, cases: baseCases, count: baseCases.length };
        if (cmd === "behavior_handoff") {
          return format === "sft"
            ? {
                ok: true,
                status: "ready",
                format: "sft",
                objective: "sft",
                dataset_count: 1,
                accepted_count: 1,
                holdout_count: 1,
                manifest_artifact_id: "manifest-behavior-1",
                dataset_id: "ds-behavior-1",
              }
            : {
                ok: true,
                status: "ready",
                format: "preference",
                objective,
                dataset_count: 1,
                accepted_count: 1,
                holdout_count: 1,
                manifest_artifact_id: "",
                dataset_id: "behavior_lab_abc123",
                preference_source: "pairs",
                pair_trait_filter: "behavior_lab_abc123",
              };
        }
        return { ok: true };
      });

      const { onOpenStudio } = renderWorkspace(language);
      await screen.findByText(language === "vi" ? /Đã duyệt · Capital of Vietnam/ : /Approved · Capital of Vietnam/);
      if (format === "preference") {
        fireEvent.change(screen.getByLabelText(formatLabel), { target: { value: "preference" } });
        fireEvent.change(screen.getByLabelText(objectiveLabel), { target: { value: objective } });
      }
      fireEvent.click(screen.getByRole("button", { name: btnLabel }));

      await waitFor(() =>
        expect(invokeMock).toHaveBeenCalledWith("behavior_handoff", {
          format,
          objective,
        }),
      );
      await waitFor(() => expect(onOpenStudio).toHaveBeenCalledTimes(1));
      if (format === "sft") {
        expect(onOpenStudio).toHaveBeenCalledWith({
          manifestArtifactId: "manifest-behavior-1",
          objective: "sft",
        });
      } else {
        expect(onOpenStudio).toHaveBeenCalledWith({
          objective,
          preferenceSource: "pairs",
          pairTraitFilter: "behavior_lab_abc123",
        });
      }
    },
  );
});
