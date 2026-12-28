import { memo, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Item, ToolItem } from "./transcript";

const ERROR_HINTS: Record<string, string> = {
  provider_auth: "Check your API key in Settings → API keys.",
  rate_limited: "Wait a moment and send again.",
  provider_unavailable: "The provider is having trouble. Try again shortly.",
  step_limit: "Send a message to let it continue.",
  missing_api_key: "Add a key for this provider in Settings → API keys.",
};

function pretty(value: unknown): string {
  if (typeof value === "string") {
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch {
      return value;
    }
  }
  return JSON.stringify(value, null, 2);
}

const MAX_RESULT = 4000;

function ToolCard({
  item,
  onAnswer,
  canAnswer,
}: {
  item: ToolItem;
  onAnswer: (approved: boolean) => void;
  canAnswer: boolean;
}) {
  const [full, setFull] = useState(false);
  const state = item.result
    ? item.result.status === "success"
      ? "ok"
      : "failed"
    : item.approval === "pending"
      ? "waiting"
      : item.approval === "denied"
        ? "denied"
        : "running";
  const content = item.result ? pretty(item.result.content) : "";
  const shown = full ? content : content.slice(0, MAX_RESULT);
  const args = Object.keys(item.args).length ? pretty(item.args) : "";
  return (
    <div className={`tool tool-${state}`}>
      <div className="tool-head">
        <span className="tool-name">{item.tool}</span>
        <span className={`badge badge-${state}`}>
          {{ ok: "done", failed: "error", waiting: "needs approval", denied: "denied", running: "running…" }[state]}
        </span>
      </div>
      {args && (
        <details open={item.approval === "pending"}>
          <summary>Arguments</summary>
          <pre>{args}</pre>
        </details>
      )}
      {item.approval === "pending" && (
        <div className="approval">
          <span>Run this tool?</span>
          <button type="button" className="primary" disabled={!canAnswer} onClick={() => onAnswer(true)}>
            Approve
          </button>
          <button type="button" disabled={!canAnswer} onClick={() => onAnswer(false)}>
            Deny
          </button>
        </div>
      )}
      {item.result && (
        <details open={item.result.status !== "success"}>
          <summary>Result</summary>
          <pre>{shown}</pre>
          {content.length > MAX_RESULT && !full && (
            <button type="button" className="link" onClick={() => setFull(true)}>
              Show all {content.length.toLocaleString()} characters
            </button>
          )}
        </details>
      )}
    </div>
  );
}

export const ItemView = memo(function ItemView({
  item,
  live,
  onAnswer,
  canAnswer,
}: {
  item: Item;
  live: boolean;
  onAnswer: (approved: boolean) => void;
  canAnswer: boolean;
}) {
  switch (item.kind) {
    case "user":
      return <div className="msg msg-user">{item.text}</div>;
    case "thinking":
      return (
        <details className="thinking" open={live}>
          <summary>{live ? "Thinking…" : "Thought"}</summary>
          <div className="thinking-text">{item.text}</div>
        </details>
      );
    case "text":
      return (
        <div className="msg msg-agent markdown">
          <Markdown remarkPlugins={[remarkGfm]}>{item.text}</Markdown>
        </div>
      );
    case "tool":
      return <ToolCard item={item} onAnswer={onAnswer} canAnswer={canAnswer} />;
    case "error":
      return (
        <div className="run-error" role="alert">
          <strong>{item.code === "cancelled" ? "Stopped" : "The run failed"}</strong>
          <span>{item.message}</span>
          {ERROR_HINTS[item.code] && <span className="hint">{ERROR_HINTS[item.code]}</span>}
          {item.retryable && !ERROR_HINTS[item.code] && <span className="hint">You can try again.</span>}
        </div>
      );
    case "notice":
      return <div className="notice">{item.text}</div>;
  }
});
