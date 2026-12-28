import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { api, enc } from "../api";
import { go } from "../route";
import type { Models, Session } from "../types";
import { Action, ErrorText, ModelList, modelSuggestions } from "../ui";
import { ItemView } from "./ItemView";
import { sendWhenOpened, useChat } from "./useChat";

type Props = {
  session: Session | undefined;
  sessionId: string | undefined;
  models: Models | undefined;
  defaultModel: string | null | undefined;
  onSessionsChanged: () => void;
};

export function Chat({ session, sessionId, models, defaultModel, onSessionsChanged }: Props) {
  const chat = useChat(sessionId);
  const { state } = chat;
  const [draft, setDraft] = useState("");
  const [modelError, setModelError] = useState<unknown>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (stick.current) bottom.current?.scrollIntoView({ block: "end" });
  }, [state.items]);

  const running = state.status === "running";
  const paused = state.status === "paused";

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    const text = draft.trim();
    if (!text || running || paused) return;
    setDraft("");
    stick.current = true;
    if (!sessionId) {
      const created = await api<Session>("/sessions", { body: { title: text.slice(0, 80) } });
      sendWhenOpened(created.id, text);
      onSessionsChanged();
      go(`/c/${created.id}`);
      return;
    }
    if (session && !session.title) {
      void api(`/sessions/${enc(sessionId)}`, { method: "PATCH", body: { title: text.slice(0, 80) } }).then(
        onSessionsChanged,
      );
    }
    await chat.send(sessionId, text);
  }

  function onKey(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void submit();
    }
  }

  async function changeModel(value: string) {
    if (!sessionId) return;
    try {
      await api(`/sessions/${enc(sessionId)}`, { method: "PATCH", body: { model: value || null } });
      setModelError(null);
      onSessionsChanged();
    } catch (e) {
      setModelError(e);
    }
  }

  const suggestions = modelSuggestions(models);
  const lastIndex = state.items.length - 1;

  return (
    <main className="chat">
      <header className="chat-head">
        <h1>{session?.title || (sessionId ? "Untitled chat" : "New chat")}</h1>
        {sessionId && (
          <label className="model-pick">
            <span>Model</span>
            <input
              key={`${sessionId}:${session?.model ?? ""}`}
              list="chat-models"
              defaultValue={session?.model ?? ""}
              placeholder={defaultModel ?? models?.default ?? "default"}
              onBlur={(e) => e.target.value !== (session?.model ?? "") && void changeModel(e.target.value.trim())}
              onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
            />
            <ModelList id="chat-models" models={suggestions} />
          </label>
        )}
      </header>
      <ErrorText error={modelError} />

      <div
        className="transcript"
        ref={list}
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}
      >
        {chat.before && (
          <div className="older">
            <Action run={chat.loadOlder} className="link">
              Show earlier messages
            </Action>
          </div>
        )}
        {chat.loading && <p className="muted center">Loading…</p>}
        <ErrorText error={chat.error} />
        {!sessionId && state.items.length === 0 && (
          <div className="welcome">
            <h2>What should we work on?</h2>
            <p className="muted">Tools that change things ask for your approval first.</p>
          </div>
        )}
        {state.items.map((item, i) => (
          <ItemView
            key={i}
            item={item}
            live={running && i === lastIndex}
            canAnswer={paused}
            onAnswer={(approved) => void chat.approve(approved)}
          />
        ))}
        {running && <div className="working" aria-live="polite">Working…</div>}
        <div ref={bottom} />
      </div>

      <form className="composer" onSubmit={submit}>
        <textarea
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKey}
          placeholder={paused ? "Answer the approval above first" : "Message the agent (Shift+Enter for a new line)"}
          rows={Math.min(8, Math.max(2, draft.split("\n").length))}
          disabled={paused}
          autoFocus
        />
        {running ? (
          <Action run={chat.cancel} className="danger">
            Stop
          </Action>
        ) : (
          <button type="submit" className="primary" disabled={!draft.trim() || paused}>
            Send
          </button>
        )}
      </form>
      {state.model && <p className="foot muted">Answered by {state.model}</p>}
    </main>
  );
}
