import { useSyncExternalStore } from "react";

export interface BehaviorContextTurn {
  role: "user" | "assistant" | "system";
  content: string;
}

export interface BehaviorFlagDraft {
  id: string;
  origin?: "local_chat" | "forge_impact";
  prompt: string;
  badOutput: string;
  task?: string;
  expectedOutput?: string;
  modelId: string;
  modelSha256: string;
  runtimeAttestation: Record<string, unknown>;
  contextTurns?: BehaviorContextTurn[];
}

export type NewBehaviorFlagDraft = Omit<BehaviorFlagDraft, "id">;

let pendingDraft: BehaviorFlagDraft | null = null;
let nextSeq = 0;
let navigatorFn: (() => void) | null = null;
const listeners = new Set<() => void>();

function notify() {
  for (const listener of [...listeners]) {
    try {
      listener();
    } catch {
      // Ignore subscriber errors during store broadcast.
    }
  }
}

export function setBehaviorFlagNavigator(fn: (() => void) | null): void {
  navigatorFn = fn;
}

export function getPendingBehaviorFlag(): BehaviorFlagDraft | null {
  return pendingDraft;
}

export function subscribeBehaviorFlag(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function usePendingBehaviorFlag(): BehaviorFlagDraft | null {
  return useSyncExternalStore(
    subscribeBehaviorFlag,
    getPendingBehaviorFlag,
    getPendingBehaviorFlag,
  );
}

export function flagBehaviorResponse(draft: NewBehaviorFlagDraft): BehaviorFlagDraft {
  const contextTurns =
    draft.contextTurns && draft.contextTurns.length > 0
      ? draft.contextTurns.map((turn) => ({ role: turn.role, content: turn.content }))
      : undefined;

  const entry: BehaviorFlagDraft = {
    id: `flag-${++nextSeq}`,
    ...(draft.origin ? { origin: draft.origin } : {}),
    prompt: draft.prompt,
    badOutput: draft.badOutput,
    ...(draft.task?.trim() ? { task: draft.task.trim() } : {}),
    ...(draft.expectedOutput?.trim() ? { expectedOutput: draft.expectedOutput.trim() } : {}),
    modelId: draft.modelId,
    modelSha256: draft.modelSha256,
    runtimeAttestation: { ...draft.runtimeAttestation },
    ...(contextTurns ? { contextTurns } : {}),
  };
  pendingDraft = entry;
  notify();

  if (navigatorFn) {
    navigatorFn();
  } else if (typeof window !== "undefined") {
    window.location.hash = "#/eval?tab=behavior";
  }
  return entry;
}

export function consumeBehaviorFlag(id: string): void {
  if (pendingDraft?.id === id) {
    pendingDraft = null;
    notify();
  }
}

export function clearBehaviorFlag(): void {
  if (pendingDraft !== null) {
    pendingDraft = null;
    notify();
  }
}
