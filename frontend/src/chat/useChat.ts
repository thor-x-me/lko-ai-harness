// One session's conversation: loads history, sends messages and approvals as
// streams, reconnects to a run that is still going, and cancels.
//
// Reconnecting: each event's id (`<run id>:<seq>`) is kept in localStorage while a
// run streams. After a reload, GET /events with that id as Last-Event-ID sends only
// what came after it, so it's appended to the saved history. If the id is from
// another run (or there is none: another browser), the server replays the run from
// its start, which overlaps the saved history; then the events aren't shown, and
// the history is loaded again when the run ends.

import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { api, ApiError, enc, stream } from "../api";
import type { History, RunEvent } from "../types";
import { answer, apply, empty, fromHistory, type Item, type Transcript } from "./transcript";

const PAGE_TURNS = 20;

type Action =
  | { type: "event"; event: RunEvent }
  | { type: "load"; items: Item[]; status: Transcript["status"] }
  | { type: "older"; items: Item[] }
  | { type: "user"; text: string }
  | { type: "answer"; approved: boolean }
  | { type: "running" }
  | { type: "failed"; error: ApiError | Error };

function reducer(state: Transcript, action: Action): Transcript {
  switch (action.type) {
    case "event":
      return apply(state, action.event);
    case "load":
      return { ...empty, items: action.items, status: action.status, runStart: action.items.length };
    case "older":
      return { ...state, items: [...action.items, ...state.items], runStart: state.runStart + action.items.length };
    case "user":
      return { ...state, status: "running", items: [...state.items, { kind: "user", text: action.text }] };
    case "answer":
      return answer(state, action.approved);
    case "running":
      return { ...state, status: "running" };
    case "failed": {
      const e = action.error;
      const item: Item = {
        kind: "error",
        code: e instanceof ApiError ? (e.code ?? `http_${e.status}`) : "network",
        message: e.message,
        retryable: e instanceof ApiError ? e.retryable : true,
      };
      return { ...state, status: state.status === "running" ? "idle" : state.status, items: [...state.items, item] };
    }
  }
}

// A new chat creates its session, then opens it: the first message waits here.
let firstMessage: { sessionId: string; text: string } | null = null;

export function sendWhenOpened(sessionId: string, text: string): void {
  firstMessage = { sessionId, text };
}

function takeFirstMessage(sessionId: string): string | undefined {
  if (firstMessage?.sessionId !== sessionId) return undefined;
  const { text } = firstMessage;
  firstMessage = null;
  return text;
}

const lastKey = (sessionId: string) => `harness.last.${sessionId}`;
const runOf = (id: string | undefined) => id?.split(":")[0];

export function useChat(sessionId: string | undefined) {
  const [state, dispatch] = useReducer(reducer, empty);
  const [before, setBefore] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const abort = useRef<AbortController | null>(null);
  const reconnectRef = useRef<(id: string) => Promise<void>>(async () => {});

  const loadHistory = useCallback(async (id: string) => {
    const page = await api<History>(`/sessions/${enc(id)}/messages?turns=${PAGE_TURNS}`);
    dispatch({ type: "load", items: fromHistory(page.items), status: page.status });
    setBefore(page.before);
    return page;
  }, []);

  /** Follow a stream into the transcript. quiet: don't show its events. */
  const follow = useCallback(
    async (
      id: string,
      path: string,
      options: { method?: string; body?: unknown; headers?: Record<string, string> },
      quiet = false,
    ) => {
      abort.current?.abort();
      const controller = new AbortController();
      abort.current = controller;
      let resynced = false;
      let ended = false;
      try {
        const followed = await stream(path, { ...options, signal: controller.signal }, (event) => {
          if (event.id) localStorage.setItem(lastKey(id), event.id);
          if (event.type === "resync") resynced = true;
          if (event.type === "done" || event.type === "error") ended = true;
          if (!quiet || event.type === "error") dispatch({ type: "event", event });
        });
        localStorage.removeItem(lastKey(id));
        if (!followed || quiet || resynced) await loadHistory(id);
        else if (!ended) await loadHistory(id); // the stream broke off without an end
      } catch (e) {
        if (controller.signal.aborted) return; // we left the session; the run goes on
        if (e instanceof ApiError) {
          dispatch({ type: "failed", error: e });
          return;
        }
        // The connection dropped mid-run: pick it up again.
        await new Promise((resolve) => setTimeout(resolve, 1000));
        if (!controller.signal.aborted) await reconnectRef.current(id);
      } finally {
        if (abort.current === controller) abort.current = null;
      }
    },
    [loadHistory],
  );

  const send = useCallback(
    async (id: string, text: string) => {
      dispatch({ type: "user", text });
      await follow(id, `/sessions/${enc(id)}/messages/stream`, { method: "POST", body: { text } });
    },
    [follow],
  );

  const reconnect = useCallback(
    async (id: string) => {
      const last = localStorage.getItem(lastKey(id)) ?? undefined;
      dispatch({ type: "running" });
      // Decide quiet vs live from the first event's run id: same run as `last` means
      // the server sends only what we haven't seen.
      let quiet: boolean | undefined;
      const headers: Record<string, string> = last ? { "Last-Event-ID": last } : {};
      abort.current?.abort();
      const controller = new AbortController();
      abort.current = controller;
      try {
        const followed = await stream(`/sessions/${enc(id)}/events`, { headers, signal: controller.signal }, (event) => {
          if (quiet === undefined && event.id) quiet = !last || runOf(event.id) !== runOf(last);
          if (event.id) localStorage.setItem(lastKey(id), event.id);
          if (quiet === false && event.type !== "resync") dispatch({ type: "event", event });
        });
        localStorage.removeItem(lastKey(id));
        if (!controller.signal.aborted) await loadHistory(id);
        if (!followed) return;
      } catch (e) {
        if (controller.signal.aborted) return;
        if (e instanceof ApiError && e.status === 409) {
          setError(e); // the run is on another worker
          return;
        }
        dispatch({ type: "failed", error: e as Error });
      } finally {
        if (abort.current === controller) abort.current = null;
      }
    },
    [loadHistory],
  );
  reconnectRef.current = reconnect;

  useEffect(() => {
    abort.current?.abort();
    dispatch({ type: "load", items: [], status: "idle" });
    setBefore(null);
    setError(null);
    if (!sessionId) return;
    let stale = false;
    setLoading(true);
    loadHistory(sessionId)
      .then((page) => {
        if (stale) return;
        const first = takeFirstMessage(sessionId);
        if (first !== undefined) void send(sessionId, first);
        else if (page.status === "running") void reconnect(sessionId);
      })
      .catch((e) => !stale && setError(e))
      .finally(() => !stale && setLoading(false));
    return () => {
      stale = true;
      abort.current?.abort();
    };
  }, [sessionId, loadHistory, reconnect, send]);

  const approve = useCallback(
    async (approved: boolean) => {
      if (!sessionId) return;
      dispatch({ type: "answer", approved });
      await follow(sessionId, `/sessions/${enc(sessionId)}/approval/stream`, { method: "POST", body: { approved } });
    },
    [sessionId, follow],
  );

  const cancel = useCallback(async () => {
    if (!sessionId) return;
    await api(`/sessions/${enc(sessionId)}/cancel`, { method: "POST" });
  }, [sessionId]);

  const loadOlder = useCallback(async () => {
    if (!sessionId || !before) return;
    const page = await api<History>(`/sessions/${enc(sessionId)}/messages?turns=${PAGE_TURNS}&before=${enc(before)}`);
    dispatch({ type: "older", items: fromHistory(page.items) });
    setBefore(page.before);
  }, [sessionId, before]);

  return { state, before, loading, error, send, approve, cancel, loadOlder };
}
