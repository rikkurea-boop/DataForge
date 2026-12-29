import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LocalServePanel, type LocalServeOwner } from "./LocalServePanel";

const selection = { model: "df-" + "d".repeat(64), snapshotId: "5".repeat(64) };
const copy = {
  chat: "Chat here", close: "Close chat", start: "Serve locally", stop: "Stop serving", quit: "Quit Desktop",
  idle: "Not serving", starting: "Starting local serving…", serving: "Serving locally",
  stopping: "Waiting for listener closure…", stopped: "Local serving stopped",
  quitting: "Waiting for Desktop shutdown…", quitConfirmed: "Desktop shutdown confirmed",
  unconfirmed: "Local serving state unconfirmed", unavailable: "No verified local model session",
};
const chat = <div>Verified chat view fixture</div>;
function deferred() {
  let resolve!: (value: never) => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<never>((yes, no) => { resolve = yes; reject = no; });
  const ticket = {};
  return { request: { ticket, confirmation: promise }, resolve: (value: object) => resolve(value as never), reject };
}
function fixture() {
  const ownerEpoch = {}, epoch = {};
  let notifyLoss = () => {};
  const isSourceCurrent = vi.fn(() => true);
  let reportListenerLoss = () => {};
  const unwatchListener = vi.fn();
  const watchListenerLoss = vi.fn((lost: () => void) => { reportListenerLoss = lost; return unwatchListener; });
  const listener = { ...selection, ownerEpoch, epoch, port: 49152, isListening: vi.fn(() => true),
    watchLoss: watchListenerLoss };
  const start = deferred(), stop = deferred(), quit = deferred();
  const startServing = vi.fn(() => start.request);
  const stopServing = vi.fn<LocalServeOwner["stopServing"]>(() => stop.request);
  const quitDesktop = vi.fn<LocalServeOwner["quitDesktop"]>(() => quit.request);
  const unwatch = vi.fn();
  const watchSourceLoss = vi.fn((lost: () => void) => { notifyLoss = lost; return unwatch; });
  const owner: LocalServeOwner = {
    ...selection, epoch: ownerEpoch, isSourceCurrent, watchSourceLoss, observeListener: () => ({ kind: "idle" }),
    startServing, stopServing, quitDesktop,
  };
  const stopProof = () => ({ ownerEpoch, ticket: stop.request.ticket, listenerEpoch: epoch,
    listenerClosed: true, portReleased: true });
  const quitProof = () => ({ ...stopProof(), ticket: quit.request.ticket, workerExited: true, ownerRetired: true });
  return {
    owner, listener, start, stop, quit, startServing, stopServing, quitDesktop, unwatch, watchSourceLoss,
    watchListenerLoss, unwatchListener,
    loseListener: () => act(() => { listener.isListening.mockReturnValue(false); reportListenerLoss(); }),
    lose: () => act(() => { isSourceCurrent.mockReturnValue(false); notifyLoss(); }),
    opened: async (next = listener) => act(async () => start.resolve({
      ownerEpoch, ticket: start.request.ticket, listener: next,
    })),
    stopProof, quitProof,
  };
}

const panel = (owner?: LocalServeOwner | null, language: "en" | "vi" = "en") =>
  <LocalServePanel owner={owner} language={language} selection={selection} chatView={chat} />;
const button = (name: string) => screen.getByRole("button", { name });
const click = (name: string) => fireEvent.click(button(name));
const status = (expected: string) => expect(screen.getByRole("status")).toHaveTextContent(expected);
const port = () => screen.queryByText("49152");
afterEach(cleanup);

describe("LocalServePanel lifecycle", () => {
  it("defaults off and rejects an Owner for a different selection without observing it", () => {
    const f = fixture();
    const view = render(panel());
    status(copy.unavailable);
    for (const action of [copy.chat, copy.start, copy.stop, copy.quit]) {
      expect(button(action)).toBeDisabled();
      click(action);
    }
    expect(port()).not.toBeInTheDocument();
    view.rerender(panel({ ...f.owner, snapshotId: "6".repeat(64) }));
    status(copy.unavailable);
    expect(f.watchSourceLoss).not.toHaveBeenCalled();
    expect(f.startServing).not.toHaveBeenCalled();
    expect(f.stopServing).not.toHaveBeenCalled();
    expect(f.quitDesktop).not.toHaveBeenCalled();
  });

  it("detaches Chat here without an authority operation, including while serving", async () => {
    const f = fixture();
    render(panel(f.owner));
    status(copy.idle);
    click(copy.chat);
    expect(screen.getByText("Verified chat view fixture")).toBeVisible();
    click(copy.close);
    expect(screen.queryByText("Verified chat view fixture")).not.toBeInTheDocument();
    expect(f.startServing).not.toHaveBeenCalled();
    click(copy.chat);

    const start = button(copy.start);
    act(() => { fireEvent.click(start); fireEvent.click(start); });
    expect(f.startServing).toHaveBeenCalledTimes(1);
    status(copy.starting);
    expect(port()).not.toBeInTheDocument();
    await f.opened();
    status(copy.serving);
    expect(port()).toBeVisible();
    expect(screen.getByText(selection.model)).toBeVisible();
    click(copy.close);
    expect(screen.queryByText("Verified chat view fixture")).not.toBeInTheDocument();
    status(copy.serving);
    expect(port()).toBeVisible();
    expect(f.startServing).toHaveBeenCalledTimes(1);
    expect(f.stopServing).not.toHaveBeenCalled();
    expect(f.quitDesktop).not.toHaveBeenCalled();
  });

  it("keeps a pending Serve request when Chat here closes and the language changes", async () => {
    const f = fixture();
    const view = render(panel(f.owner));
    click(copy.chat);
    click(copy.start);
    status(copy.starting);
    expect(screen.getByText("Verified chat view fixture")).toBeVisible();
    click(copy.close);
    expect(screen.queryByText("Verified chat view fixture")).not.toBeInTheDocument();
    status(copy.starting);
    expect(port()).not.toBeInTheDocument();

    view.rerender(panel(f.owner, "vi"));
    status("Đang mở phục vụ trên máy…");
    expect(button("Phục vụ trên máy")).toBeDisabled();
    expect(button("Chat tại đây")).toBeDisabled();
    await f.opened();
    status("Đang phục vụ trên máy");
    expect(port()).toBeVisible();
    expect(screen.getByText(selection.model)).toBeVisible();
    expect(screen.queryByText("Verified chat view fixture")).not.toBeInTheDocument();
    expect(button("Chat tại đây")).toBeEnabled();
    expect(f.startServing).toHaveBeenCalledTimes(1);
    expect(f.watchSourceLoss).toHaveBeenCalledTimes(1);
    expect(f.stopServing).not.toHaveBeenCalled();
    expect(f.quitDesktop).not.toHaveBeenCalled();
  });

  it("hides the port on Stop but settles only on this listener's closure and release proof", async () => {
    const f = fixture();
    const view = render(panel(f.owner));
    click(copy.start);
    await f.opened();
    click(copy.chat);
    const stop = button(copy.stop);
    act(() => { fireEvent.click(stop); fireEvent.click(stop); });
    expect(f.stopServing).toHaveBeenCalledExactlyOnceWith(f.listener);
    expect(button(copy.quit)).toBeDisabled();
    status(copy.stopping);
    expect(port()).not.toBeInTheDocument();
    expect(screen.queryByText(copy.stopped)).not.toBeInTheDocument();
    expect(screen.getByText("Verified chat view fixture")).toBeVisible();

    view.rerender(panel(f.owner, "vi"));
    status("Đang chờ xác nhận đóng cổng…");
    f.loseListener();
    status("Đang chờ xác nhận đóng cổng…");
    expect(screen.queryByText("Đã dừng phục vụ trên máy")).not.toBeInTheDocument();
    await act(async () => f.stop.resolve(f.stopProof()));
    status("Đã dừng phục vụ trên máy");
    expect(port()).not.toBeInTheDocument();
    expect(button("Phục vụ trên máy")).toBeEnabled();
    expect(screen.getByText("Verified chat view fixture")).toBeVisible();
    expect(f.quitDesktop).not.toHaveBeenCalled();
  });

  it.each(["wrong listener", "wrong ticket", "unreleased port", "rejected"] as const)(
    "does not confirm Stop with %s", async (bad) => {
      const f = fixture();
      render(panel(f.owner));
      click(copy.start);
      await f.opened();
      click(copy.stop);
      const proof = f.stopProof();
      await act(async () => {
        if (bad === "rejected") f.stop.reject(new Error("fixture-private-error"));
        else f.stop.resolve({
          ...proof,
          listenerEpoch: bad === "wrong listener" ? {} : proof.listenerEpoch,
          ticket: bad === "wrong ticket" ? {} : proof.ticket,
          portReleased: bad !== "unreleased port",
        });
      });
      status(copy.unconfirmed);
      expect(port()).not.toBeInTheDocument();
      expect(screen.queryByText("fixture-private-error")).not.toBeInTheDocument();
      expect(button(copy.stop)).toBeDisabled();
      expect(button(copy.start)).toBeDisabled();
      expect(f.quitDesktop).not.toHaveBeenCalled();
    },
  );

  it.each(["after serving", "at attachment"] as const)(
    "hides an unverified listener without claiming closure while the Owner remains live (%s)", async when => {
      const f = fixture();
      if (when === "at attachment") f.watchListenerLoss.mockImplementationOnce(lost => {
        lost(); return f.unwatchListener;
      });
      render(panel(f.owner));
      click(copy.start);
      await f.opened();
      if (when === "after serving") {
        status(copy.serving);
        expect(port()).toBeVisible();
        f.loseListener();
      }
      status(copy.unconfirmed);
      expect(port()).not.toBeInTheDocument();
      expect(f.owner.isSourceCurrent()).toBe(true);
      expect(screen.queryByText(copy.stopped)).not.toBeInTheDocument();
      expect(button(copy.stop)).toBeDisabled();
      expect(f.unwatchListener).toHaveBeenCalledTimes(1);
      expect(f.stopServing).not.toHaveBeenCalled();
      expect(f.quitDesktop).not.toHaveBeenCalled();
    },
  );

  it("does not let late closure overwrite a replacement listener with the same model and port", async () => {
    const a = fixture(), b = fixture();
    const view = render(panel(a.owner));
    click(copy.start);
    await a.opened();
    click(copy.stop);
    a.lose();
    status(copy.unconfirmed);
    expect(port()).not.toBeInTheDocument();
    view.rerender(panel(b.owner));
    click(copy.start);
    await b.opened();
    await act(async () => a.stop.resolve(a.stopProof()));
    status(copy.serving);
    expect(port()).toBeVisible();
    expect(a.unwatch).toHaveBeenCalledTimes(1);
    click(copy.stop);
    expect(b.stopServing).toHaveBeenCalledExactlyOnceWith(b.listener);
    await act(async () => b.stop.resolve({ ...b.stopProof(), listenerEpoch: a.listener.epoch }));
    status(copy.unconfirmed);
  });

  it("treats Quit as a separate proof of listener closure and worker exit; the retired Owner cannot reopen", async () => {
    const f = fixture();
    const view = render(panel(f.owner));
    click(copy.start);
    await f.opened();
    click(copy.chat);
    click(copy.quit);
    expect(f.quitDesktop).toHaveBeenCalledExactlyOnceWith(f.listener);
    expect(f.stopServing).not.toHaveBeenCalled();
    status(copy.quitting);
    expect(port()).not.toBeInTheDocument();
    expect(screen.queryByText("Verified chat view fixture")).not.toBeInTheDocument();
    await act(async () => f.quit.resolve(f.quitProof()));
    status(copy.quitConfirmed);
    expect(button(copy.start)).toBeDisabled();
    view.rerender(panel({ ...f.owner }));
    status(copy.unavailable);
    expect(button(copy.start)).toBeDisabled();
  });

  it.each(["listener proof only", "source loss"] as const)("does not confirm Quit with %s", async (bad) => {
    const f = fixture();
    render(panel(f.owner));
    click(copy.start);
    await f.opened();
    click(copy.quit);
    if (bad === "source loss") f.lose();
    await act(async () => f.quit.resolve({ ...f.quitProof(), workerExited: bad === "source loss" }));
    status(copy.unconfirmed);
    expect(screen.queryByText(copy.quitConfirmed)).not.toBeInTheDocument();
    expect(button(copy.quit)).toBeDisabled();
  });

  it("fails closed if source loss fires synchronously at watcher enrollment", () => {
    const f = fixture(), observed = vi.fn(f.owner.observeListener);
    f.watchSourceLoss.mockImplementationOnce(lost => { lost(); return f.unwatch; });
    render(panel({ ...f.owner, observeListener: observed }));
    status(copy.unconfirmed);
    expect(observed).not.toHaveBeenCalled();
    expect(button(copy.start)).toBeDisabled();
    expect(port()).not.toBeInTheDocument();
  });
});

describe("LocalServePanel public connection details", () => {
  const enName = "Copy endpoint and model";
  const enNote = "Copy is unavailable. Only the endpoint and model ID would be copied.";
  const viName = "Sao chép địa chỉ và mã mô hình";
  const viNote = "Chưa thể sao chép. Nội dung chỉ gồm địa chỉ và mã mô hình.";

  it("makes the disabled public-only Copy reason accessible in both languages", () => {
    const view = render(panel());
    expect(button(enName)).toBeDisabled();
    expect(button(enName)).toHaveAccessibleDescription(enNote);
    view.rerender(panel(null, "vi"));
    expect(button(viName)).toBeDisabled();
    expect(button(viName)).toHaveAccessibleDescription(viNote);
    expect(screen.queryByRole("button", { name: enName })).not.toBeInTheDocument();
  });

  it("hides stale connection details until the newly selected model is confirmed", async () => {
    const a = fixture(), b = fixture();
    const next = { model: "df-" + "e".repeat(64), snapshotId: "6".repeat(64) };
    const nextPanel = (owner: LocalServeOwner) =>
      <LocalServePanel owner={owner} language="en" selection={next} chatView={chat} />;
    const listener = { ...b.listener, ...next, port: 49153 };
    const hidden = () => {
      for (const value of [selection.model, next.model, "49152", "49153"]) {
        expect(screen.queryByText(value)).not.toBeInTheDocument();
      }
      expect(button(enName)).toBeDisabled();
    };
    const showingB = () => {
      status(copy.serving);
      expect(screen.getByText(next.model)).toBeVisible();
      expect(screen.getByText("49153")).toBeVisible();
      expect(screen.queryByText(selection.model)).not.toBeInTheDocument();
      expect(port()).not.toBeInTheDocument();
      expect(button(enName)).toBeDisabled();
    };

    const view = render(panel(a.owner));
    click(copy.start);
    await a.opened();
    expect(screen.getByText(selection.model)).toBeVisible();
    expect(port()).toBeVisible();
    click(copy.stop);
    status(copy.stopping);
    expect(a.stopServing).toHaveBeenCalledExactlyOnceWith(a.listener);

    view.rerender(nextPanel(a.owner));
    status(copy.unavailable);
    hidden();
    view.rerender(nextPanel({ ...b.owner, ...next, observeListener: () => ({ kind: "unconfirmed" }) }));
    status(copy.unconfirmed);
    hidden();
    view.rerender(nextPanel({ ...b.owner, ...next, observeListener: () => ({ kind: "serving", listener }) }));
    showingB();
    await act(async () => a.stop.resolve(a.stopProof()));
    showingB();
    expect(b.startServing).not.toHaveBeenCalled();
    expect(b.stopServing).not.toHaveBeenCalled();
  });

  it("keeps the static preview inert while serving, closing chat, or losing the listener", async () => {
    const f = fixture();
    render(panel(f.owner));
    expect(button(enName)).toBeDisabled();
    click(copy.start);
    expect(button(enName)).toBeDisabled();
    await f.opened();
    status(copy.serving);
    expect(port()).toBeVisible();
    expect(button(enName)).toBeDisabled();
    click(enName);
    click(copy.chat);
    click(copy.close);
    status(copy.serving);
    expect(button(enName)).toHaveAccessibleDescription(enNote);
    f.loseListener();
    status(copy.unconfirmed);
    expect(port()).not.toBeInTheDocument();
    expect(button(enName)).toBeDisabled();
    click(enName);
    expect(f.startServing).toHaveBeenCalledTimes(1);
    expect(f.stopServing).not.toHaveBeenCalled();
    expect(f.quitDesktop).not.toHaveBeenCalled();
  });
});

it("previews placeholder-only snippets and verifies tools only after a successful probe", async () => {
  const f = fixture();
  const privateSecret = `sk-secret-${crypto.randomUUID()}`;
  const probeTools = vi.fn().mockResolvedValueOnce({ supported: false, toolCallsCount: 0, toolNames: [] })
    .mockResolvedValueOnce({ supported: true, toolCallsCount: 1, toolNames: ["get_local_time"] });
  const copyProfile = vi.fn().mockResolvedValue({ copied: true, profileId: privateSecret, label: "cli", baseUrl: "http://127.0.0.1:49152/v1", model: selection.model, listenerEpoch: 1 });
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  try {
    render(panel({ ...f.owner, copyProfile, probeTools }));
    click(copy.start);
    await f.opened();
    click("Copy endpoint and model");
    expect(await screen.findByText("Connection profile copied to clipboard.")).toBeVisible();
    expect(screen.getByText("Chat / Streaming: Ready")).toBeVisible();
    expect(screen.getByText("Tool Probe: Not run")).toBeVisible();
    for (const tab of screen.getAllByRole("tab")) {
      fireEvent.click(tab);
      const preview = screen.getByRole("tabpanel");
      expect(preview).toHaveTextContent("http://127.0.0.1:49152/v1");
      expect(preview).toHaveTextContent("${DATAFORGE_LOCAL_API_KEY}");
      if (tab.textContent?.includes("Hermes")) {
        expect(preview).toHaveTextContent("fallback_providers: []");
        expect(preview).toHaveTextContent("api_mode: chat_completions");
        expect(preview).toHaveTextContent(`default: "${selection.model}"`);
      }
      if (tab.textContent === "curl") {
        expect(preview).toHaveTextContent("http://127.0.0.1:49152/v1/models");
        expect(preview).toHaveTextContent("http://127.0.0.1:49152/v1/chat/completions");
        expect(preview).toHaveTextContent("Authorization: Bearer ${DATAFORGE_LOCAL_API_KEY}");
        expect(preview).toHaveTextContent(`"model":"${selection.model}"`);
      }
      click("Copy snippet");
      expect(await screen.findByText("Snippet copied.")).toBeVisible();
      expect(writeText).toHaveBeenLastCalledWith(preview.textContent);
    }
    expect(writeText).toHaveBeenCalledTimes(4);
    expect(screen.getByText(/placeholder only/i)).toBeVisible();
    click("Probe tools");
    expect(await screen.findByText("Tool Probe: Unverified")).toBeVisible();
    click("Probe tools");
    expect(await screen.findByText("Tool Probe: Verified")).toBeVisible();
    expect(screen.getByText(/Tool calling supported.*get_local_time/)).toBeVisible();
    expect(document.body.innerHTML).not.toContain(privateSecret);
    f.loseListener();
    expect(screen.queryByText(/Tool calling supported/)).toBeNull();
    expect(screen.queryByRole("tabpanel")).toBeNull();
  } finally {
    vi.unstubAllGlobals();
  }
});

it("shows the current gate and rolls back only to the supplied digest", () => {
  const rollback = vi.fn();
  const digest = "sha256:" + "a".repeat(64);
  const props = { language: "en", selection, onRollbackDigest: rollback } as const;
  const { rerender } = render(<LocalServePanel {...props} gateStatus={null} rollbackDigest={null} />);
  const action = screen.getByRole("button", { name: "Rollback" });
  expect(action).toBeDisabled();
  for (const gateStatus of ["PASS", "UNDERPOWERED", "NOT_COMPARABLE", "FAIL"] as const) {
    rerender(<LocalServePanel {...props} gateStatus={gateStatus} rollbackDigest={digest} />);
    expect(screen.getByRole("group", { name: "Gate & Rollback Digest" })).toHaveTextContent(gateStatus);
  }
  expect(screen.getByText(digest)).toBeVisible();
  fireEvent.click(action);
  expect(rollback.mock.calls).toEqual([[digest]]);
});

it("renders curl and Hermes snippets in Vietnamese without leaking API keys", async () => {
  const f = fixture();
  const privateSecret = `sk-secret-${crypto.randomUUID()}`;
  const copyProfile = vi.fn().mockResolvedValue({
    copied: true,
    profileId: privateSecret,
    label: "vi-cli",
    baseUrl: "http://127.0.0.1:49152/v1",
    model: selection.model,
  });
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  try {
    render(panel({ ...f.owner, copyProfile }, "vi"));
    click("Phục vụ trên máy");
    await f.opened();
    expect(screen.getByText("Kết nối ứng dụng cục bộ")).toBeVisible();
    expect(screen.getByText(/không dán khóa thật/i)).toBeVisible();

    fireEvent.click(screen.getByRole("tab", { name: "Hermes (config.yaml)" }));
    const hermesPanel = screen.getByRole("tabpanel", { name: "Hermes (config.yaml)" });
    expect(hermesPanel).toHaveTextContent(`base_url: "http://127.0.0.1:49152/v1"`);
    expect(hermesPanel).toHaveTextContent(`api_key: "\${DATAFORGE_LOCAL_API_KEY}"`);
    expect(hermesPanel).toHaveTextContent("fallback_providers: []");

    fireEvent.click(screen.getByRole("tab", { name: "curl" }));
    const curlPanel = screen.getByRole("tabpanel", { name: "curl" });
    expect(curlPanel).toHaveTextContent("http://127.0.0.1:49152/v1/chat/completions");
    expect(curlPanel).toHaveTextContent("Authorization: Bearer ${DATAFORGE_LOCAL_API_KEY}");

    click("Sao chép đoạn mã");
    expect(await screen.findByText("Đã sao chép đoạn mã.")).toBeVisible();
    expect(writeText).toHaveBeenLastCalledWith(curlPanel.textContent);
    expect(document.body.innerHTML).not.toContain(privateSecret);
  } finally {
    vi.unstubAllGlobals();
  }
});
