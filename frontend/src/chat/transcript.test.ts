import { describe, expect, it } from "vitest";
import type { RunEvent } from "../types";
import { answer, apply, empty, fromHistory, pendingApprovals, type Transcript } from "./transcript";

const run = (events: [string, Record<string, unknown>][], start: Transcript = empty) =>
  events.map(([type, data]): RunEvent => ({ type, data })).reduce(apply, start);

describe("live events", () => {
  it("joins deltas into thinking and text, and pairs tool calls with results", () => {
    const state = run([
      ["run_started", { session_id: "s", model: "openai/gpt" }],
      ["thinking_delta", { text: "Let me " }],
      ["thinking_delta", { text: "look." }],
      ["tool_call", { tool_call_id: "c1", tool: "github.get_issue", args: { n: 1 } }],
      ["tool_result", { tool_call_id: "c1", tool: "github.get_issue", status: "success", content: "{}" }],
      ["text_delta", { text: "It's " }],
      ["text_delta", { text: "fixed." }],
      ["done", { status: "completed", reply: "It's fixed.", usage: {}, model: "openai/gpt" }],
    ]);
    expect(state.status).toBe("idle");
    expect(state.model).toBe("openai/gpt");
    expect(state.items).toEqual([
      { kind: "thinking", text: "Let me look." },
      { kind: "tool", id: "c1", tool: "github.get_issue", args: { n: 1 }, result: { status: "success", content: "{}" } },
      { kind: "text", text: "It's fixed." },
    ]);
  });

  it("uses done's reply when nothing was streamed", () => {
    const state = run([
      ["run_started", { model: "m" }],
      ["done", { status: "completed", reply: "Hello", model: "m" }],
    ]);
    expect(state.items).toEqual([{ kind: "text", text: "Hello" }]);
  });

  it("doesn't count text from an earlier run as this run's reply", () => {
    const before = run([
      ["run_started", {}],
      ["text_delta", { text: "first" }],
      ["done", { status: "completed", reply: "first" }],
    ]);
    const state = run(
      [
        ["run_started", {}],
        ["done", { status: "completed", reply: "second" }],
      ],
      before,
    );
    expect(state.items.map((i) => (i.kind === "text" ? i.text : i.kind))).toEqual(["first", "second"]);
  });

  it("pauses on an approval, and the answer marks the tool", () => {
    let state = run([
      ["run_started", {}],
      ["tool_call", { tool_call_id: "c1", tool: "github.merge_pull_request", args: {} }],
      ["approval_required", { tool_call_id: "c1", tool: "github.merge_pull_request", args: {} }],
      ["done", { status: "paused", reply: "" }],
    ]);
    expect(state.status).toBe("paused");
    expect(pendingApprovals(state).map((t) => t.id)).toEqual(["c1"]);
    expect(state.items).toHaveLength(1); // the approval doesn't add a second card

    state = answer(state, false);
    expect(state.status).toBe("running");
    expect(pendingApprovals(state)).toEqual([]);
    state = run(
      [
        ["run_started", {}],
        ["tool_result", { tool_call_id: "c1", tool: "github.merge_pull_request", status: "error", content: "denied" }],
        ["done", { status: "completed", reply: "Okay, I won't." }],
      ],
      state,
    );
    expect(state.items[0]).toMatchObject({ approval: "denied", result: { status: "error" } });
  });

  it("ends on an error with its code", () => {
    const state = run([
      ["run_started", {}],
      ["text_delta", { text: "part" }],
      ["error", { code: "rate_limited", message: "slow down", retryable: true }],
    ]);
    expect(state.status).toBe("idle");
    expect(state.items.at(-1)).toEqual({ kind: "error", code: "rate_limited", message: "slow down", retryable: true });
  });

  it("ignores event types it doesn't know", () => {
    expect(run([["something_new", {}]])).toEqual(empty);
  });
});

describe("history", () => {
  it("rebuilds the same items as the live run", () => {
    const items = fromHistory([
      { type: "user_message", data: { text: "Fix it" } },
      { type: "thinking", data: { text: "Hmm" } },
      { type: "tool_call", data: { tool_call_id: "c1", tool: "local.echo", args: { x: 1 } } },
      { type: "tool_result", data: { tool_call_id: "c1", tool: "local.echo", status: "success", content: "1" } },
      { type: "text", data: { text: "Done" } },
      { type: "tool_call", data: { tool_call_id: "c2", tool: "github.merge", args: {} } },
      { type: "approval_required", data: { tool_call_id: "c2", tool: "github.merge", args: {} } },
    ]);
    expect(items.map((i) => i.kind)).toEqual(["user", "thinking", "tool", "text", "tool"]);
    expect(items[2]).toMatchObject({ result: { content: "1" } });
    expect(items[4]).toMatchObject({ id: "c2", approval: "pending" });
  });
});
