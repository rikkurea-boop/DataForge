import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearBehaviorFlag,
  getPendingBehaviorFlag,
  setBehaviorFlagNavigator,
} from "./behaviorFlagStore";
import { LocalChatShell, type Attempt, type ChatEvent, type ChatLease } from "./LocalChatShell";
import { EvalLabPage } from "./studio/EvalLabPage";
import { BehaviorLabWorkspace } from "./BehaviorLabWorkspace";
import { LanguageProvider, useI18n } from "./i18n";

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: invokeMock }));

const pick = { model: "df-" + "d".repeat(64), snapshotId: "c".repeat(64) };
const ids = { bindingId: "a".repeat(32), turnId: "1".repeat(32) };

function makeSettledChat() {
  const epoch = {};
  let attempt: object;
  const turns: Array<(packet: ChatEvent) => void> = [];
  const session: ChatLease = {
    ...pick,
    epoch,
    contextTokens: 2048,
    residentBytes: 123456,
    vramBytes: null,
    canCancel: true,
    canRetry: true,
    canUnload: true,
    isCurrent: () => true,
    watchLoss: () => () => {},
    runtimeTelemetry: {
      backendRequested: "metal",
      backendActual: "metal",
      kvCacheDtypeRequested: "f16",
      kvCacheDtypeActual: "f16",
      gpuLayersRequested: null,
      gpuLayersActual: null,
      contextRequested: 2048,
      contextActual: 2048,
      chatTemplateSource: "gguf",
      ttftMs: 42,
      prefillTokPerS: null,
      decodeTokPerS: 18,
      peakRssMb: null,
      peakVramMb: null,
      freeVramMb: null,
      memoryStatus: "measured",
      backendFallbackDetected: false,
      kvCacheFallbackDetected: false,
      fallbackReason: null,
    },
    reserve: (): Attempt => ({
      epoch,
      attempt,
      dispatch: (_prompt, receive) => {
        turns.push((packet) => receive(packet));
      },
    }),
  };

  function completeTurn(prompt: string, replyText: string) {
    attempt = {};
    fireEvent.change(screen.getByRole("textbox", { name: "Message" }), {
      target: { value: prompt },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    const emit = turns[turns.length - 1];
    act(() => {
      emit({ type: "bound", epoch, attempt, ...ids, model: pick.model });
      emit({
        type: "snapshot",
        epoch,
        attempt,
        ...ids,
        ui_state: "receiving",
        view: { receipt: 1, kind: "delta", last_delta: replyText },
      });
      emit({
        type: "snapshot",
        epoch,
        attempt,
        ...ids,
        ui_state: "receiving",
        view: { receipt: 2, kind: "stop", last_delta: replyText },
      });
      emit({
        type: "snapshot",
        epoch,
        attempt,
        ...ids,
        ui_state: "wire_ended",
        view: { receipt: 3, kind: "end", last_delta: replyText },
      });
      emit({
        type: "owner",
        epoch,
        attempt,
        reason: "stop",
        workerDone: true,
        drained: true,
      });
    });
  }

  return { session, completeTurn };
}

beforeEach(() => {
  try { window.localStorage?.clear?.(); } catch {}
  clearBehaviorFlag();
  setBehaviorFlagNavigator(null);
  invokeMock.mockReset();
  invokeMock.mockImplementation(async (cmd: string) => {
    if (cmd === "studio_overview") {
      return { runs: [], vectors: [], colab: { execution_mode: "notebook_fallback" } };
    }
    if (cmd === "behavior_list") {
      return { ok: true, cases: [], count: 0 };
    }
    return { ok: true };
  });
});

afterEach(() => {
  cleanup();
  try { window.localStorage?.clear?.(); } catch {}
  clearBehaviorFlag();
  setBehaviorFlagNavigator(null);
});

describe("DF-035 config replay", () => {
  it.each([
    ["en", "Check config before training", "System prompt", "Chat template", "Context", "Tool config",
      "Compare saved answers", "0 confirmed AI improvements"],
    ["vi", "Kiểm tra cấu hình trước khi huấn luyện", "Chỉ dẫn hệ thống", "Mẫu hội thoại", "Ngữ cảnh",
      "Cấu hình công cụ", "So đáp án lưu sẵn", "0 trường hợp xác nhận AI tiến bộ"],
  ])("compares configs honestly in saved-answer mode in %s", async (
    language, heading, system, template, context, tools, replay, message,
  ) => {
    function LanguageSwitch() {
      const { setLanguage } = useI18n();
      return <button onClick={() => setLanguage(language === "vi" ? "vi" : "en")}>Switch</button>;
    }
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "behavior_list") return { ok: true, cases: [{
        case_id: "one", prompt: "Status?", bad_output: "Here: {}", corrected_output: "{}",
        split: "train", status: "approved", redaction_count: 0, expected_rule: { kind: "json_valid" },
      }] };
      if (cmd === "behavior_replay") return {
        ok: true,
        replay_mode: "saved_answer_diff",
        verified_ai_fixed_count: 0,
        cases: [],
        recommendation: { action: "saved_diff_only", suggest_training: false, recommend_keep_config: false, reason: "saved" },
      };
      return { ok: true };
    });
    render(<LanguageProvider><LanguageSwitch /><BehaviorLabWorkspace /></LanguageProvider>);
    fireEvent.click(screen.getByText("Switch"));
    const group = within(screen.getByRole("group", { name: heading }));
    for (const label of [system, template, context, tools]) {
      expect(group.getAllByText(label)).toHaveLength(2);
    }
    const inputs = group.getAllByRole("textbox");
    fireEvent.change(inputs[0], { target: { value: "Explain" } });
    fireEvent.change(inputs[4], { target: { value: "JSON only" } });
    const button = screen.getByRole("button", { name: replay });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    expect((await screen.findByText(new RegExp(message))).closest('[role="status"]')).toBeInTheDocument();
    expect(invokeMock).toHaveBeenCalledWith("behavior_replay", expect.objectContaining({
      baselineConfig: { system_prompt: "Explain" },
      candidateConfig: expect.objectContaining({ system_prompt: "JSON only" }),
    }));
    fireEvent.change(inputs[4], { target: { value: "Explain first" } });
    expect(screen.queryByText(new RegExp(message))).toBeNull();
  });
});

describe("Flag response -> Behavior Lab flow", () => {
  it("defaults strictly to 1 active pair + model/runtime metadata and never auto-includes prior turns", () => {
    const navigateSpy = vi.fn();
    setBehaviorFlagNavigator(navigateSpy);
    const { session, completeTurn } = makeSettledChat();

    render(
      <LocalChatShell
        language="en"
        selection={pick}
        session={session}
        priorTurns={[
          { prompt: "Earlier turn 1", answer: "Reply 1" },
          { prompt: "Earlier turn 2", answer: "Reply 2" },
          { prompt: "Earlier turn 3", answer: "Reply 3" },
        ]}
      />,
    );

    completeTurn("Active failing prompt", "Wrong answer");
    fireEvent.click(screen.getByRole("button", { name: "Flag response" }));

    const dialog = screen.getByRole("dialog", { name: "Flag response for Behavior Lab" });
    const checkbox = within(dialog).getByRole("checkbox", { name: /Include prior turns/ });
    expect(checkbox).not.toBeChecked();

    fireEvent.click(within(dialog).getByRole("button", { name: "Send to Behavior Lab" }));

    const draft = getPendingBehaviorFlag();
    expect(draft).not.toBeNull();
    expect(draft?.prompt).toBe("Active failing prompt");
    expect(draft?.badOutput).toBe("Wrong answer");
    expect(draft?.modelId).toBe(pick.model);
    expect(draft?.modelSha256).toBe("d".repeat(64));
    expect(draft?.runtimeAttestation).toMatchObject({
      snapshot_id: pick.snapshotId,
      context_tokens: 2048,
    });
    expect(draft?.contextTurns).toBeUndefined();
    expect(navigateSpy).toHaveBeenCalledTimes(1);
  });

  it("flags only Turn 2 from a multi-turn canvas by default", () => {
    const { session, completeTurn } = makeSettledChat();
    let message = "";
    render(
      <LocalChatShell language="en" selection={pick} session={session}
        renderCanvas={({ send, actions, turns }) => (
          <>
            {turns.map((turn) => <p key={turn.prompt}>{turn.prompt}</p>)}
            <input aria-label="Message" onChange={(e) => { message = e.currentTarget.value; }} />
            <button onClick={() => send(message)}>Send</button>
            {actions}
          </>
        )}
      />,
    );
    completeTurn("Turn 1", "First reply");
    completeTurn("Turn 2", "Second reply");
    expect(screen.getByText("Turn 1")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Flag response" }));
    expect(screen.getByRole("checkbox", { name: /Include prior turns/ })).not.toBeChecked();
    fireEvent.change(screen.getByLabelText("Task (optional)"), { target: { value: " JSON " } });
    fireEvent.change(screen.getByLabelText("Expected outcome (optional)"), { target: { value: " {} " } });
    fireEvent.click(screen.getByRole("button", { name: "Send to Behavior Lab" }));

    const draft = getPendingBehaviorFlag();
    expect(draft).toMatchObject({
      prompt: "Turn 2", badOutput: "Second reply", task: "JSON", expectedOutput: "{}",
      modelId: pick.model, modelSha256: "d".repeat(64),
      runtimeAttestation: { snapshot_id: pick.snapshotId, context_tokens: 2048 },
    });
    expect(draft?.contextTurns).toBeUndefined();
    expect(JSON.stringify(draft)).not.toMatch(/Turn 1|First reply/);
  });

  it("includes only the explicitly opted-in k prior turns when checkbox is enabled", () => {
    const { session, completeTurn } = makeSettledChat();

    render(
      <LocalChatShell
        language="en"
        selection={pick}
        session={session}
        priorTurns={[
          { prompt: "Unselected turn 1", answer: "Unselected reply 1" },
          { prompt: "Unselected turn 2", answer: "Unselected reply 2" },
          { prompt: "Selected turn 3", answer: "Selected reply 3" },
        ]}
      />,
    );

    completeTurn("Active prompt", "Bad output");
    fireEvent.click(screen.getByRole("button", { name: "Flag response" }));

    const dialog = screen.getByRole("dialog", { name: "Flag response for Behavior Lab" });
    fireEvent.click(within(dialog).getByRole("checkbox", { name: /Include prior turns/ }));
    fireEvent.change(within(dialog).getByLabelText("Prior turns to include"), {
      target: { value: "1" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Send to Behavior Lab" }));

    const draft = getPendingBehaviorFlag();
    expect(draft?.contextTurns).toEqual([
      { role: "user", content: "Selected turn 3" },
      { role: "assistant", content: "Selected reply 3" },
    ]);
  });

  it("mounts Behavior Lab as the first sub-tab in EvalLabPage and consumes flagged drafts", async () => {
    const { session, completeTurn } = makeSettledChat();
    const chat = render(
      <LocalChatShell language="en" selection={pick} session={session} />,
    );
    completeTurn("Test prompt", "Bad reply");
    fireEvent.click(screen.getByRole("button", { name: "Flag response" }));
    fireEvent.change(screen.getByLabelText("Task (optional)"), { target: { value: "Translate" } });
    fireEvent.change(screen.getByLabelText("Expected outcome (optional)"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send to Behavior Lab" }));
    chat.unmount();

    render(
      <LanguageProvider>
        <EvalLabPage ready />
      </LanguageProvider>,
    );

    const tabs = screen.getAllByRole("tab");
    expect(tabs[0]).toHaveTextContent("Behavior Lab");
    expect(tabs[0]).toHaveAttribute("aria-selected", "true");

    await waitFor(() =>
      expect(screen.getByRole("region", { name: "Flagged response from Local Chat" })).toBeVisible(),
    );
    expect(screen.getByText("Test prompt")).toBeVisible();
    expect(screen.getByText("Bad reply")).toBeVisible();
    expect(screen.getByText("d".repeat(64))).toBeVisible();
    const task = screen.getByLabelText("Task");
    const expected = screen.getByLabelText("Expected outcome");
    expect(task).toHaveValue("Translate");
    expect(expected).toHaveValue("Hello");
    fireEvent.change(task, { target: { value: " Translate VI " } });
    fireEvent.change(expected, { target: { value: " Xin chào " } });

    fireEvent.click(screen.getByRole("button", { name: "Save flagged failure" }));
    await waitFor(() =>
      expect(invokeMock).toHaveBeenCalledWith(
        "behavior_capture",
        expect.objectContaining({
          prompt: "Test prompt",
          badOutput: "Bad reply",
          task: "Translate VI",
          expectedOutput: "Xin chào",
          source: "local_chat",
          split: "train",
          modelId: pick.model,
          modelSha256: "d".repeat(64),
        }),
      ),
    );
  });
});
