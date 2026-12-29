import { createPortal } from "react-dom";
import { translationCatalogs } from "./i18n";
import { useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Selection } from "./LocalChatShell";

type Token = object;
type Reply = Readonly<{ ownerEpoch: Token; ticket: Token }>;
type Request<T extends object> = Readonly<{ ticket: Token; confirmation: Promise<Reply & T> }>;
type Listener = Selection & Readonly<{
  ownerEpoch: Token;
  epoch: Token;
  port: number;
  isListening: () => boolean;
  watchLoss: (lost: () => void) => () => void;
}>;
type Observed = Readonly<{ kind: "idle" } | { kind: "serving"; listener: Listener } | { kind: "unconfirmed" }>;

// Trusted parent adapter, not an IPC payload or a launch grant. Only an already verified
// Owner for this exact selection may supply it. Never reconstruct identities from strings.
// Source liveness refers to the authority delivering evidence, not whether its worker has
// already exited; a normal shutdown can report proof while that authority remains live.
export type LocalServeOwner = Selection & Readonly<{
  epoch: Token;
  isSourceCurrent: () => boolean;
  watchSourceLoss: (lost: () => void) => () => void;
  // "idle" requires affirmative knowledge there is no active or unresolved HTTP listener.
  observeListener: () => Observed;
  // All actions run on this Owner. Starting a listener must not create/load another model.
  // The adapter bounds confirmations; elapsed time is never proof of cleanup.
  startServing: () => Request<{ listener: Listener }> | null;
  stopServing: (listener: Listener) => Request<{
    listenerEpoch: Token; listenerClosed: true; portReleased: true;
  }> | null;
  quitDesktop: (listener: Listener | null) => Request<{
    listenerEpoch: Token | null; listenerClosed: true; portReleased: true;
    workerExited: true; ownerRetired: true;
  }> | null;
  copyProfile?: () => Promise<{
    copied: boolean; profileId: string; label: string | null; baseUrl: string; model: string;
  }>;
  revokeProfile?: (profileId?: string) => Promise<{ revokedCount: number; activeProfiles: number }>;
  probeTools?: () => Promise<{
    supported: boolean; toolCallsCount: number; toolNames: string[]; finishReason: string | null;
  }>;
}>;

type Phase = "idle" | "starting" | "serving" | "stopping" | "stopped" | "quitting" |
  "quitConfirmed" | "unconfirmed" | "unavailable";
type Action = "start" | "stop" | "quit";
type History = Selection & {
  retired: boolean;
  usedTickets: WeakSet<Token>;
  observedListeners: WeakSet<Token>;
  retiredListeners: WeakSet<Token>;
};
type View = Readonly<{ owner: LocalServeOwner; phase: Phase; port: number | null; chatOpen: boolean }>;
type Props = Readonly<{
  language: "en" | "vi";
  selection: Selection;
  owner?: LocalServeOwner | null;
  // A local view slot; closing it must not send Stop or Quit to the host.
  chatView?: ReactNode;
  toolbar?: HTMLElement | null;
  modelName?: string;
  gateStatus?: "PASS" | "FAIL" | "UNDERPOWERED" | "NOT_COMPARABLE" | null;
  /** Previous verified alias target supplied by the host. */
  rollbackDigest?: string | null;
  onRollbackDigest?: (digest: string) => void;
}>;

const en = {
  title: "Local model", idle: "Not serving", starting: "Starting local serving…",
  serving: "Serving locally", stopping: "Waiting for listener closure…", stopped: "Local serving stopped",
  quitting: "Waiting for Desktop shutdown…", quitConfirmed: "Desktop shutdown confirmed",
  unconfirmed: "Local serving state unconfirmed", unavailable: "No verified local model session",
  chat: "Chat here", closeChat: "Close chat", serve: "Serve locally", stop: "Stop serving", quit: "Quit Desktop",
  port: "Loopback port", model: "Model",
  copyPublic: "Copy endpoint and model",
  copyUnavailable: "Copy is unavailable. Only the endpoint and model ID would be copied.",
  copyReady: "Copies base URL, model ID, and a revocable local API key to clipboard.",
  copyDone: "Connection profile copied to clipboard.",
  copyError: "Could not copy connection profile to clipboard.",
  revokeProfiles: "Revoke keys",
  revokeDone: "Revoked active local API keys.",
  probeTools: "Probe tools",
  connect: "Connect Local Client", ready: "Chat / Streaming: Ready", probe: "Tool Probe",
  notRun: "Not run", checking: "Checking…", snippet: "Copy snippet", copied: "Snippet copied.",
  failed: "Could not copy snippet.", probeSupported: "Verified",
  probeUnsupported: "Unverified",
  probeSupportedMsg: "Tool calling supported.",
  probeUnsupportedMsg: "No valid get_local_time call received.",
  probeError: "Tool probe failed.",
  snippetPlaceholderNote: "Snippets use the ${DATAFORGE_LOCAL_API_KEY} placeholder only—never paste real keys into shared configs or logs.",
  note: "Closing chat leaves local serving running. Stop closes the listener only. Quit also stops the local worker.",
};
const vi: Record<keyof typeof en, string> = {
  title: "Mô hình trên máy", idle: "Chưa phục vụ", starting: "Đang mở phục vụ trên máy…",
  serving: "Đang phục vụ trên máy", stopping: "Đang chờ xác nhận đóng cổng…", stopped: "Đã dừng phục vụ trên máy",
  quitting: "Đang chờ xác nhận thoát Desktop…", quitConfirmed: "Đã xác nhận thoát Desktop",
  unconfirmed: "Chưa xác nhận trạng thái phục vụ", unavailable: "Chưa có phiên mô hình trên máy được xác minh",
  chat: "Chat tại đây", closeChat: "Đóng chat", serve: "Phục vụ trên máy", stop: "Dừng phục vụ", quit: "Thoát Desktop",
  port: "Cổng nội bộ", model: "Mô hình",
  copyPublic: "Sao chép địa chỉ và mã mô hình",
  copyUnavailable: "Chưa thể sao chép. Nội dung chỉ gồm địa chỉ và mã mô hình.",
  copyReady: "Sao chép địa chỉ, mã mô hình và khóa API nội bộ có thể thu hồi vào clipboard.",
  copyDone: "Đã sao chép cấu hình kết nối vào clipboard.",
  copyError: "Không thể sao chép cấu hình kết nối vào clipboard.",
  revokeProfiles: "Thu hồi khóa",
  revokeDone: "Đã thu hồi toàn bộ khóa API nội bộ đang hoạt động.",
  probeTools: "Kiểm tra gọi hàm",
  connect: "Kết nối ứng dụng cục bộ", ready: "Trò chuyện / Truyền dòng: Sẵn sàng", probe: "Kiểm tra gọi hàm",
  notRun: "Chưa chạy", checking: "Đang kiểm tra…", snippet: "Sao chép đoạn mã", copied: "Đã sao chép đoạn mã.",
  failed: "Không thể sao chép đoạn mã.", probeSupported: "Đã xác minh",
  probeUnsupported: "Chưa xác minh",
  probeSupportedMsg: "Mô hình hỗ trợ gọi hàm (tool calling).",
  probeUnsupportedMsg: "Chưa nhận được lệnh get_local_time hợp lệ.",
  probeError: "Kiểm tra gọi hàm thất bại.",
  snippetPlaceholderNote: "Đoạn mã chỉ dùng chỗ giữ ${DATAFORGE_LOCAL_API_KEY} — không dán khóa thật vào cấu hình chia sẻ hoặc nhật ký.",
  note: "Đóng chat không dừng phục vụ. Nút Dừng chỉ đóng cổng. Thoát Desktop cũng dừng tiến trình mô hình.",
};

const token = (x: unknown): x is Token => x !== null && typeof x === "object";
const same = (a: Selection, b: Selection) => a.model === b.model && a.snapshotId === b.snapshotId;
function admitted(owner: LocalServeOwner | null, selected: Selection): owner is LocalServeOwner {
  return !!owner && token(owner.epoch) && same(owner, selected) &&
    owner.model.length === 67 && owner.snapshotId.length === 64 &&
    /^df-(?!0{64}$)[a-f0-9]{64}$/.test(owner.model) && /^[a-f0-9]{64}$/.test(owner.snapshotId);
}
const canStart = (phase: Phase) => phase === "idle" || phase === "stopped";
const canQuit = (phase: Phase) => canStart(phase) || phase === "serving";

function controller(owner: LocalServeOwner, history: History, publish: (next: View) => void) {
  let phase: Phase = "unavailable";
  let listener: Listener | null = null;
  let listenerWatch: { retired: boolean; off?: () => void } | null = null;
  let chatOpen = false;
  let pending: Token | null = null;
  let disposed = false;
  let unwatch: (() => void) | undefined;
  function show(next: Phase) {
    phase = next;
    if (!disposed) publish({ owner, phase, port: phase === "serving" ? listener?.port ?? null : null, chatOpen });
  }
  function unlisten(off: (() => void) | undefined) {
    try { off?.(); } catch { /* Former watchers cannot change this view. */ }
  }
  function forgetListener() {
    const off = listenerWatch?.off;
    listenerWatch = null;
    listener = null;
    unlisten(off);
  }
  function lose() {
    if (disposed || history.retired) return;
    history.retired = true;
    if (listener) history.retiredListeners.add(listener.epoch);
    pending = null;
    forgetListener();
    chatOpen = false;
    show("unconfirmed");
  }
  function live() {
    if (disposed || history.retired) return false;
    try {
      if (owner.isSourceCurrent() !== true) lose();
    } catch {
      lose();
    }
    return !disposed && !history.retired;
  }
  function current(next: Listener | null): next is Listener {
    if (!next || !token(next.epoch) || next.ownerEpoch !== owner.epoch || !same(next, owner) ||
        !Number.isInteger(next.port) || next.port < 1 || next.port > 65535 ||
        history.retiredListeners.has(next.epoch)) return false;
    try { return next.isListening() === true && live(); } catch { return false; }
  }
  function watchListener(next: Listener) {
    if (!current(next)) return false;
    const watch: NonNullable<typeof listenerWatch> = { retired: false };
    listener = next;
    listenerWatch = watch;
    const off = next.watchLoss(() => {
      if (disposed || listenerWatch !== watch || watch.retired) return;
      watch.retired = true;
      // Listener loss closes display permission, but is not a Stop/Quit receipt.
      // The still-current Owner proof channel may deliver exact closure during cleanup.
      if (phase !== "stopping" && phase !== "quitting") undecided();
    });
    if (typeof off !== "function") return false;
    if (listenerWatch !== watch) { unlisten(off); return false; }
    watch.off = off;
    return current(next) && listenerWatch === watch && !watch.retired;
  }
  function undecided() {
    if (listener) history.retiredListeners.add(listener.epoch);
    pending = null;
    forgetListener();
    chatOpen = false;
    show("unconfirmed");
  }
  function attach() {
    if (!live()) return;
    try {
      unwatch = owner.watchSourceLoss(lose);
      if (typeof unwatch !== "function") { lose(); return; }
      if (!live()) return;
      const observed = owner.observeListener();
      if (!live()) return;
      if (observed.kind === "idle") show("idle");
      else if (observed.kind === "serving" && watchListener(observed.listener)) {
        history.observedListeners.add(observed.listener.epoch);
        show("serving");
      } else if (!history.retired) undecided();
    } catch {
      lose();
    }
  }
  async function act(kind: Action) {
    const initial = phase;
    if (pending || (kind === "start" ? !canStart(initial) :
      kind === "stop" ? initial !== "serving" : !canQuit(initial))) return;

    // Reserve synchronously before calling the adapter; reentrant or repeated clicks cannot
    // run a second operation before React paints the disabled controls.
    const op = {};
    pending = op;
    const previous = listener;
    if (!live() || pending !== op) return;
    if (initial === "serving" && !current(previous)) { if (!history.retired) undecided(); return; }
    if (pending !== op || !live()) return;
    if (kind === "quit") chatOpen = false;
    show(kind === "start" ? "starting" : kind === "stop" ? "stopping" : "quitting");
    try {
      const request = kind === "start" ? owner.startServing() :
        kind === "stop" && previous ? owner.stopServing(previous) :
        kind === "quit" ? owner.quitDesktop(previous) : null;
      if (!request || !token(request.ticket) || history.usedTickets.has(request.ticket)) {
        // A rejected duplicate may still carry a live promise from the adapter.
        if (request) void Promise.resolve(request.confirmation).catch(() => undefined);
        if (pending === op && live()) undecided();
        return;
      }
      history.usedTickets.add(request.ticket);
      const proof = await request.confirmation;
      if (pending !== op || !live()) return;
      if (!proof || proof.ownerEpoch !== owner.epoch || proof.ticket !== request.ticket) {
        undecided();
        return;
      }
      if (kind === "start") {
        if (!("listener" in proof) || !proof.listener ||
            history.observedListeners.has(proof.listener.epoch) || !watchListener(proof.listener)) {
          if (!history.retired) undecided();
          return;
        }
        history.observedListeners.add(proof.listener.epoch);
        pending = null;
        show("serving");
        return;
      }
      if (!("listenerEpoch" in proof) || proof.listenerEpoch !== (previous?.epoch ?? null) ||
          proof.listenerClosed !== true || proof.portReleased !== true ||
          (kind === "quit" && (!("workerExited" in proof) || proof.workerExited !== true || proof.ownerRetired !== true))) {
        undecided();
        return;
      }
      if (previous) history.retiredListeners.add(previous.epoch);
      forgetListener();
      if (pending !== op || !live()) return;
      pending = null;
      if (kind === "quit") history.retired = true;
      show(kind === "stop" ? "stopped" : "quitConfirmed");
    } catch {
      if (pending === op && live()) undecided();
    }
  }
  function toggleChat(open: boolean) {
    if (open && (!canQuit(phase) || !live())) return;
    chatOpen = open;
    show(phase);
  }
  return {
    attach, act, toggleChat,
    dispose() {
      disposed = true;
      pending = null;
      forgetListener();
      unlisten(unwatch);
    },
  };
}

export function LocalServePanel({ language, selection, owner = null, chatView, toolbar, modelName,
  gateStatus, rollbackDigest, onRollbackDigest }: Props) {
  const digest = rollbackDigest?.trim();
  const labels = language === "vi" ? vi : en;
  const title = useId();
  const copyDescription = useId();
  const [display, setDisplay] = useState<View | null>(null);
  const [auxStatus, setAuxStatus] = useState<string | null>(null);
  const [auxBusy, setAuxBusy] = useState(false);
  const histories = useRef(new WeakMap<Token, History>());
  const previous = useRef<History | null>(null);
  const control = useRef<ReturnType<typeof controller> | null>(null);
  const { model, snapshotId } = selection;
  const allowed = admitted(owner, { model, snapshotId });
  useLayoutEffect(() => {
    const next = allowed && owner ? histories.current.get(owner.epoch) : null;
    if (previous.current !== next && previous.current) previous.current.retired = true;
    setDisplay(null);
    setAuxStatus(null);
    setAuxBusy(false);
    if (!allowed || !owner) { previous.current = null; return; }
    const history = next ?? {
      model, snapshotId, retired: false, usedTickets: new WeakSet<Token>(),
      observedListeners: new WeakSet<Token>(), retiredListeners: new WeakSet<Token>(),
    };
    histories.current.set(owner.epoch, history);
    previous.current = history;
    if (history.retired || !same(history, { model, snapshotId })) return;
    const ctl = controller(owner, history, setDisplay);
    control.current = ctl;
    ctl.attach();
    return () => {
      control.current = null;
      ctl.dispose();
    };
  }, [allowed, owner, model, snapshotId]);

  const view = allowed && display?.owner === owner ? display : null;
  const phase = view?.phase ?? "unavailable";
  const chatOpen = view?.chatOpen === true;
  const hasCopyBridge = typeof owner?.copyProfile === "function";
  const canCopyProfile = phase === "serving" && hasCopyBridge && !auxBusy;

  async function handleCopyProfile() {
    if (!owner?.copyProfile || phase !== "serving" || auxBusy) return;
    setAuxBusy(true);
    try {
      const receipt = await owner.copyProfile();
      setAuxStatus(receipt.copied ? labels.copyDone : labels.copyError);
    } catch {
      setAuxStatus(labels.copyError);
    } finally {
      setAuxBusy(false);
    }
  }

  async function handleRevokeProfiles() {
    if (!owner?.revokeProfile || phase !== "serving" || auxBusy) return;
    setAuxBusy(true);
    try {
      const receipt = await owner.revokeProfile();
      setAuxStatus(`${labels.revokeDone} (${receipt.revokedCount})`);
    } catch {
      setAuxStatus(labels.copyError);
    } finally {
      setAuxBusy(false);
    }
  }

  return (
    <section aria-labelledby={title} className="hf-stack">
      {toolbar && createPortal(view?.port != null ? <>
        <strong title={model}>{modelName ?? model} · 127.0.0.1:{view.port}</strong>
        <button type="button" disabled={phase !== "serving"} onClick={() => void control.current?.act("stop")}>
          {labels.stop}
        </button>
        <small>{language === "vi" ? "Rời trò chuyện vẫn chạy API. Thoát ứng dụng sẽ dừng API."
          : "Leaving chat keeps the API running. Quitting the app stops it."}</small>
      </> : <button type="button" disabled={!canStart(phase)} onClick={() => void control.current?.act("start")}>
        {language === "vi" ? "Phục vụ API cục bộ" : labels.serve}
      </button>, toolbar)}
      <h3 id={title}>{labels.title}</h3>
      <div role="status">{labels[phase]}</div>
      {(gateStatus !== undefined || rollbackDigest !== undefined || onRollbackDigest) &&
        <div className="d5-actions" role="group" aria-label={language === "vi" ? "Kiểm định và khôi phục" : "Gate & Rollback Digest"}>
          <span aria-live="polite">Impact Gate · {gateStatus ?? (language === "vi" ? "Chưa rõ" : "Unknown")}</span>
          <code style={{ overflowWrap: "anywhere" }}>{digest || "—"}</code>
          <button type="button" disabled={!digest || !onRollbackDigest}
            onClick={() => digest && onRollbackDigest?.(digest)}>
            {language === "vi" ? "Khôi phục" : "Rollback"}
          </button>
        </div>}
      {view && phase !== "unavailable" && phase !== "unconfirmed" && <p>{labels.model}: <code style={{ overflowWrap: "anywhere" }}>{model}</code></p>}
      {view?.port != null && <p>{labels.port}: <code>{view.port}</code></p>}
      <p>{labels.note}</p>
      <div className="d5-actions">
        {chatView != null && <button type="button" disabled={!canQuit(phase) || chatOpen}
          onClick={() => control.current?.toggleChat(true)}>{labels.chat}</button>}
        <button type="button" disabled={!canStart(phase)} onClick={() => void control.current?.act("start")}>{labels.serve}</button>
        <button type="button" disabled={phase !== "serving"} onClick={() => void control.current?.act("stop")}>{labels.stop}</button>
        <button type="button" disabled={!canQuit(phase)} onClick={() => void control.current?.act("quit")}>{labels.quit}</button>
        <button
          type="button"
          disabled={!canCopyProfile}
          aria-describedby={copyDescription}
          onClick={() => void handleCopyProfile()}
        >
          {labels.copyPublic}
        </button>
        {phase === "serving" && typeof owner?.revokeProfile === "function" && (
          <button type="button" disabled={auxBusy} onClick={() => void handleRevokeProfiles()}>
            {labels.revokeProfiles}
          </button>
        )}
      </div>
      <p id={copyDescription}>{hasCopyBridge ? labels.copyReady : labels.copyUnavailable}</p>
      {auxStatus && <p className="d5-subcopy" aria-live="polite">{auxStatus}</p>}
      {phase === "serving" && view?.port != null && owner &&
        <ClientCard language={language} model={model} port={view.port} owner={owner} busy={auxBusy} />}
      {chatOpen && chatView != null &&
        <div>
          {chatView}
          <button type="button" onClick={() => control.current?.toggleChat(false)}>{labels.closeChat}</button>
        </div>}
    </section>
  );
}

function ClientCard({ language, model, port, owner, busy }: {
  language: Props["language"]; model: string; port: number; owner: LocalServeOwner; busy: boolean;
}) {
  const labels = language === "vi" ? vi : en;
  const [tab, setTab] = useState(0);
  const [feedback, setFeedback] = useState<"copied" | "failed" | null>(null);
  const [probe, setProbe] = useState<"notRun" | "checking" | "probeSupported" | "probeUnsupported" | "probeError">("notRun");
  const base = `http://127.0.0.1:${port}/v1`;
  const key = "${DATAFORGE_LOCAL_API_KEY}";
  const strings = translationCatalogs()[language];
  const curl = `curl "${base}/chat/completions" -H "Authorization: Bearer ${key}" -H "Content-Type: application/json" -d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`;
  const tabs = ["OpenAI SDK / .env", "Continue / Cline / OpenCode", "Hermes (config.yaml)", "curl"];
  const snippets = [
    `# .env
OPENAI_BASE_URL=${base}
OPENAI_API_KEY=${key}

# Python
import os, openai
client = openai.OpenAI(base_url="${base}", api_key=os.environ["DATAFORGE_LOCAL_API_KEY"])
model = "${model}"`,
    JSON.stringify({ provider: "openai", baseURL: base, apiKey: key, model }, null, 2),
    `model:
  provider: custom
  default: "${model}"
  base_url: "${base}"
  api_mode: chat_completions
  api_key: "${key}"
  streaming: false
fallback_providers: []`,
    `# List served model
curl -sS "${base}/models" \\
  -H "Authorization: Bearer ${key}"

# Chat completion
curl -sS "${base}/chat/completions" \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}],"stream":false}'`,
  ];

  async function copySnippet(text = snippets[tab]) {
    try {
      await navigator.clipboard.writeText(text);
      setFeedback("copied");
    } catch {
      setFeedback("failed");
    }
  }

  async function checkTools() {
    if (!owner.probeTools) return;
    setProbe("checking");
    try {
      const result = await owner.probeTools();
      const verified = result.supported && result.toolCallsCount === 1 && result.toolNames[0] === "get_local_time";
      setProbe(verified ? "probeSupported" : "probeUnsupported");
    } catch {
      setProbe("probeError");
    }
  }

  return <section className="studio-stack" style={{ minWidth: 0, maxWidth: "100%" }} aria-label={labels.connect}>
    <h4>{labels.connect}</h4>
    <div className="d5-actions">
      <code>{base}</code>
      <button type="button" onClick={() => void copySnippet(base)}>{strings["ai.endpoint"]}</button>
      <button type="button" onClick={() => void copySnippet(curl)}>{strings["ai.curl"]}</button>
    </div>
    <div className="d5-actions">
      <span className="d5-badge">{labels.ready}</span>
      <span className="d5-badge" aria-live="polite">{labels.probe}: {labels[probe]}</span>
      {owner.probeTools && <button type="button" disabled={busy || probe === "checking"}
        onClick={() => void checkTools()}>{labels.probeTools}</button>}
    </div>
    {probe === "probeSupported" && <small>{labels.probeSupportedMsg} (get_local_time)</small>}
    {probe === "probeUnsupported" && <small>{labels.probeUnsupportedMsg}</small>}
    <small>{language === "vi"
      ? "Chat không đảm bảo gọi được công cụ. Chỉ coi là đã kiểm chứng sau khi thử đúng mô hình, mẫu chat và runtime. Ứng dụng khách xử lý lệnh."
      : "Chat does not verify client-side tool calling. Probe each model, chat template and runtime. Only the client handles calls."}</small>
    <div className="d5-actions" role="tablist" aria-label={labels.connect}>
      {tabs.map((title, index) => <button type="button" role="tab" key={title} aria-selected={tab === index}
        onClick={() => { setTab(index); setFeedback(null); }}>{title}</button>)}
    </div>
    <pre role="tabpanel" aria-label={tabs[tab]} style={{ overflowX: "auto", minWidth: 0, maxWidth: "100%" }}>{snippets[tab]}</pre>
    <small>{labels.snippetPlaceholderNote}</small>
    <div className="d5-actions">
      <button type="button" onClick={() => void copySnippet()}>{labels.snippet}</button>
      <span aria-live="polite">{feedback && labels[feedback]}</span>
    </div>
  </section>;
}
