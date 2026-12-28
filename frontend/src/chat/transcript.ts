// Folds run events (live deltas, or saved history) into the items the chat shows.
// Pure functions, so they're tested without a browser (transcript.test.ts).

import type { RunEvent, RunStatus } from "../types";

export type ToolItem = {
  kind: "tool";
  id: string;
  tool: string;
  args: Record<string, unknown>;
  result?: { status: string; content: string };
  approval?: "pending" | "approved" | "denied";
};

export type Item =
  | { kind: "user"; text: string }
  | { kind: "thinking"; text: string }
  | { kind: "text"; text: string }
  | ToolItem
  | { kind: "error"; code: string; message: string; retryable: boolean }
  | { kind: "notice"; text: string };

export type Transcript = {
  items: Item[];
  status: RunStatus;
  model?: string;
  /** Index in items where the current run's output starts. */
  runStart: number;
  usage?: Record<string, unknown>;
};

export const empty: Transcript = { items: [], status: "idle", runStart: 0 };

function withTool(items: Item[], id: string, change: (tool: ToolItem) => ToolItem): Item[] | null {
  const at = items.findIndex((item) => item.kind === "tool" && item.id === id);
  if (at < 0) return null;
  const next = items.slice();
  next[at] = change(items[at] as ToolItem);
  return next;
}

/** Append text to the last item if it's of this kind, else start a new one. */
function append(items: Item[], kind: "thinking" | "text", text: string): Item[] {
  const last = items[items.length - 1];
  if (last && last.kind === kind) return [...items.slice(0, -1), { kind, text: last.text + text }];
  return [...items, { kind, text }];
}

function toolCall(items: Item[], data: Record<string, any>): Item[] {
  const id = String(data.tool_call_id);
  if (items.some((item) => item.kind === "tool" && item.id === id)) return items;
  return [...items, { kind: "tool", id, tool: String(data.tool), args: data.args ?? {} }];
}

function toolResult(items: Item[], data: Record<string, any>): Item[] {
  const result = { status: String(data.status), content: String(data.content ?? "") };
  return (
    withTool(items, String(data.tool_call_id), (tool) => ({ ...tool, result })) ?? [
      ...items,
      { kind: "tool", id: String(data.tool_call_id), tool: String(data.tool), args: {}, result },
    ]
  );
}

function approvalRequired(items: Item[], data: Record<string, any>): Item[] {
  const id = String(data.tool_call_id);
  const marked = (list: Item[]) => withTool(list, id, (tool) => ({ ...tool, approval: "pending" }))!;
  return marked(toolCall(items, data));
}

/** One event of a live run. */
export function apply(state: Transcript, event: RunEvent): Transcript {
  const { data } = event;
  switch (event.type) {
    case "run_started":
      return { ...state, status: "running", model: data.model ?? state.model, runStart: state.items.length };
    case "thinking_delta":
      return { ...state, items: append(state.items, "thinking", String(data.text ?? "")) };
    case "text_delta":
      return { ...state, items: append(state.items, "text", String(data.text ?? "")) };
    case "tool_call":
      return { ...state, items: toolCall(state.items, data) };
    case "tool_result":
      return { ...state, items: toolResult(state.items, data) };
    case "approval_required":
      return { ...state, items: approvalRequired(state.items, data) };
    case "error":
      return {
        ...state,
        status: "idle",
        items: [
          ...state.items,
          {
            kind: "error",
            code: String(data.code ?? "internal"),
            message: String(data.message ?? "the run failed"),
            retryable: Boolean(data.retryable),
          },
        ],
      };
    case "done": {
      let items = state.items;
      // A provider that doesn't stream still sends its reply here.
      const replied = items.slice(state.runStart).some((item) => item.kind === "text");
      if (!replied && data.reply) items = [...items, { kind: "text", text: String(data.reply) }];
      return {
        ...state,
        items,
        status: data.status === "paused" ? "paused" : "idle",
        model: data.model ?? state.model,
        usage: data.usage,
      };
    }
    case "resync":
      return {
        ...state,
        items: [...state.items, { kind: "notice", text: "Some live output was missed. It will show when the run ends." }],
      };
    default:
      return state; // an event type this client doesn't know yet
  }
}

/** Items from saved history events (GET /sessions/{id}/messages). */
export function fromHistory(events: RunEvent[]): Item[] {
  let items: Item[] = [];
  for (const { type, data } of events) {
    if (type === "user_message") items = [...items, { kind: "user", text: String(data.text ?? "") }];
    else if (type === "thinking") items = [...items, { kind: "thinking", text: String(data.text ?? "") }];
    else if (type === "text") items = [...items, { kind: "text", text: String(data.text ?? "") }];
    else if (type === "tool_call") items = toolCall(items, data);
    else if (type === "tool_result") items = toolResult(items, data);
    else if (type === "approval_required") items = approvalRequired(items, data);
  }
  return items;
}

/** The user answered an approval: show it before the run's events arrive. */
export function answer(state: Transcript, approved: boolean): Transcript {
  const items = state.items.map((item) =>
    item.kind === "tool" && item.approval === "pending"
      ? { ...item, approval: approved ? ("approved" as const) : ("denied" as const) }
      : item,
  );
  return { ...state, items, status: "running" };
}

/** Approvals still waiting for an answer, oldest first. */
export function pendingApprovals(state: Transcript): ToolItem[] {
  return state.items.filter((item): item is ToolItem => item.kind === "tool" && item.approval === "pending");
}
