// The harness API client: bearer token, JSON, errors as ApiError, and SSE streams.

import { readSse } from "./sse";
import type { RunEvent } from "./types";

const TOKEN_KEY = "harness.token";

let token: string | null = localStorage.getItem(TOKEN_KEY);
let onSignedOut: () => void = () => {};

export function setToken(value: string | null): void {
  token = value;
  if (value) localStorage.setItem(TOKEN_KEY, value);
  else localStorage.removeItem(TOKEN_KEY);
}

export function hasToken(): boolean {
  return token !== null;
}

/** Called when the server rejects the token (expired or revoked). */
export function whenSignedOut(callback: () => void): void {
  onSignedOut = callback;
}

/** An HTTP error from the API. `code` and `retryable` are set for run and key errors. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly code?: string,
    readonly retryable = false,
    readonly retryAfter?: number,
  ) {
    super(message);
  }
}

type Options = { method?: string; body?: unknown; signal?: AbortSignal; headers?: Record<string, string> };

async function send(path: string, options: Options = {}): Promise<Response> {
  const headers: Record<string, string> = { ...options.headers };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: options.method ?? (options.body === undefined ? "GET" : "POST"),
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    signal: options.signal,
  });
  if (response.ok) return response;
  throw await toError(response);
}

async function toError(response: Response): Promise<ApiError> {
  let detail: unknown = response.statusText;
  let code: string | undefined;
  let retryable = false;
  try {
    const body = await response.json();
    detail = body.detail ?? detail;
    code = body.code;
    retryable = Boolean(body.retryable);
  } catch {
    // not JSON: keep the status text
  }
  if (Array.isArray(detail)) {
    // FastAPI validation errors: [{loc, msg}, ...]
    detail = detail.map((d) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ");
  }
  if (response.status === 401 && token) {
    setToken(null);
    onSignedOut();
  }
  const retryAfter = Number(response.headers.get("Retry-After")) || undefined;
  return new ApiError(response.status, String(detail), code, retryable, retryAfter);
}

/** JSON in, JSON out. Resolves to undefined for 202/204. */
export async function api<T = unknown>(path: string, options: Options = {}): Promise<T> {
  const response = await send(path, options);
  if (response.status === 204 || response.status === 202) return undefined as T;
  return (await response.json()) as T;
}

/**
 * Follow a run's event stream: POST /messages/stream, /approval/stream, or GET /events.
 * Resolves when the stream ends; false if there was nothing to follow (204).
 */
export async function stream(
  path: string,
  options: Options,
  onEvent: (event: RunEvent) => void,
): Promise<boolean> {
  const response = await send(path, { ...options, headers: { Accept: "text/event-stream", ...options.headers } });
  if (response.status === 204 || !response.body) return false;
  await readSse(response.body, (message) => {
    let data: Record<string, any> = {};
    try {
      data = JSON.parse(message.data);
    } catch {
      data = { text: message.data };
    }
    onEvent({ type: message.event, data, id: message.id });
  });
  return true;
}

export const enc = encodeURIComponent;
