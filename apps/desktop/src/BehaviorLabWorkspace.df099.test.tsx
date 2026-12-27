import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BehaviorLabWorkspace } from "./BehaviorLabWorkspace";
import { LanguageProvider, useI18n } from "./i18n";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const sampleCases = [
  {
    case_id: "j0",
    prompt: "JSON 0",
    bad_output: "bad 0",
    corrected_output: '{"ok":0}',
    split: "train",
    status: "approved",
    redaction_count: 0,
    expected_rule: { kind: "json_valid" },
  },
  {
    case_id: "j1",
    prompt: "JSON 1",
    bad_output: "bad 1",
    corrected_output: '{"ok":1}',
    split: "train",
    status: "approved",
    redaction_count: 0,
    expected_rule: { kind: "json_valid" },
  },
  {
    case_id: "j2",
    prompt: "JSON 2",
    bad_output: "bad 2",
    corrected_output: '{"ok":2}',
    split: "train",
    status: "approved",
    redaction_count: 0,
    expected_rule: { kind: "json_valid" },
  },
  {
    case_id: "m0",
    prompt: "Missing rule prompt",
    bad_output: "not json",
    corrected_output: null,
    split: "train",
    status: "pending",
    redaction_count: 0,
    expected_rule: null,
  },
  {
    case_id: "h0",
    prompt: "Holdout prompt",
    bad_output: "holdout bad",
    corrected_output: null,
    split: "holdout",
    status: "pending",
    redaction_count: 0,
    expected_rule: { kind: "json_valid" },
  },
];

beforeEach(() => {
  try { window.localStorage?.clear?.(); } catch {}
  invokeMock.mockReset();
});

afterEach(() => {
  cleanup();
});

describe("DF-099 BehaviorLabWorkspace", () => {
  it.each([
    [
      "en",
      "Compare saved answers",
      "Confirmed AI improvements: 0",
      "Not scored",
      "Pass (saved answer)",
      "Holdout kept separate: 1",
      /No training suggested/,
    ],
    [
      "vi",
      "So đáp án lưu sẵn",
      "Số câu xác nhận AI tiến bộ: 0",
      "Chưa chấm",
      "Đạt (đáp án lưu sẵn)",
      "Tập kiểm tra riêng (tách biệt): 1",
      /Không cần huấn luyện/,
    ],
  ] as const)(
    "omits group fallback rubric, isolates holdout/not_scored, and reports 0 AI fixes in %s",
    async (
      language,
      replayBtnLabel,
      aiFixesText,
      notScoredText,
      savedPassText,
      holdoutText,
      forbiddenClaim,
    ) => {
      function LanguageSwitch() {
        const { setLanguage } = useI18n();
        return <button onClick={() => setLanguage(language)}>SwitchLang</button>;
      }

      invokeMock.mockImplementation(async (cmd: string) => {
        if (cmd === "behavior_list") return { ok: true, cases: sampleCases, count: sampleCases.length };
        if (cmd === "behavior_replay") {
          return {
            ok: true,
            replay_mode: "saved_answer_diff",
            verified_ai_fixed_count: 0,
            warnings: ["ignored_group_rubric_override"],
            model_verification: {
              baseline_model_id: null,
              candidate_model_id: null,
              same_model_verified: false,
            },
            recommendation: {
              action: "saved_diff_only",
              suggest_training: false,
              recommend_keep_config: false,
              verified_ai_fixed_count: 0,
              reason: "saved only",
            },
            cases: [
              {
                case_id: "j0",
                split: "train",
                outcome: "fixed",
                rubric_source: "case",
                ai_improvement_verified: false,
                baseline: { output: "bad 0", passed: false, status: "failed" },
                candidate: { output: '{"ok":0}', passed: true, status: "passed" },
              },
              {
                case_id: "m0",
                split: "train",
                outcome: "not_scored",
                rubric_source: "missing",
                ai_improvement_verified: false,
                baseline: { output: "not json", passed: null, status: "not_scored" },
                candidate: { output: "not json", passed: null, status: "not_scored" },
              },
            ],
            summary: { fixed: 1, not_scored: 1, total: 2, scored_total: 1 },
          };
        }
        return { ok: true };
      });

      render(
        <LanguageProvider>
          <LanguageSwitch />
          <BehaviorLabWorkspace />
        </LanguageProvider>,
      );
      fireEvent.click(screen.getByText("SwitchLang"));

      const btn = screen.getByRole("button", { name: replayBtnLabel });
      await waitFor(() => expect(btn).toBeEnabled());
      fireEvent.click(btn);

      await waitFor(() => expect(invokeMock).toHaveBeenCalledWith("behavior_replay", expect.anything()));
      const callArgs = invokeMock.mock.calls.find(([cmd]) => cmd === "behavior_replay")?.[1];
      expect(callArgs).not.toHaveProperty("rubric");
      expect(callArgs.candidateOutputs).not.toHaveProperty("h0");
      expect(callArgs.candidateConfig).not.toHaveProperty("system_prompt");

      expect(await screen.findByText(aiFixesText)).toBeInTheDocument();
      expect(screen.getByRole("cell", { name: notScoredText })).toBeInTheDocument();
      expect(screen.getByRole("cell", { name: savedPassText })).toBeInTheDocument();
      expect(screen.getAllByText(holdoutText).length).toBeGreaterThanOrEqual(1);
      expect(screen.queryByText(forbiddenClaim)).not.toBeInTheDocument();
    },
  );
});
