// Small shared pieces.

import { useCallback, useEffect, useState, type ReactNode } from "react";
import { ApiError } from "./api";

export function message(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 429 && error.retryAfter) {
      return `${error.message} (try again in ${Math.ceil(error.retryAfter / 60)} min)`;
    }
    return error.message;
  }
  return error instanceof Error ? error.message : String(error);
}

export function ErrorText({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <p className="error-text" role="alert">
      {message(error)}
    </p>
  );
}

/** Load data, with reload(); error holds the last failure. */
export function useLoad<T>(load: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | undefined>();
  const [error, setError] = useState<unknown>(null);
  const reload = useCallback(async () => {
    try {
      setData(await load());
      setError(null);
    } catch (e) {
      setError(e);
    }
  }, deps);
  useEffect(() => {
    void reload();
  }, [reload]);
  return { data, error, reload, setData };
}

/** A button that runs an async action, disabled while it runs, showing its error. */
export function Action({
  run,
  children,
  className,
  disabled,
  title,
}: {
  run: () => Promise<unknown>;
  children: ReactNode;
  className?: string;
  disabled?: boolean;
  title?: string;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  return (
    <span className="action">
      <button
        type="button"
        className={className}
        disabled={busy || disabled}
        title={title}
        onClick={async () => {
          setBusy(true);
          setError(null);
          try {
            await run();
          } catch (e) {
            setError(e);
          } finally {
            setBusy(false);
          }
        }}
      >
        {children}
      </button>
      <ErrorText error={error} />
    </span>
  );
}

/** Model ids to suggest: the default, then allowed ids that aren't globs. */
export function modelSuggestions(models: { default: string; allowed: string[] } | undefined): string[] {
  if (!models) return [];
  const exact = models.allowed.filter((m) => !/[*?[]/.test(m));
  return [models.default, ...exact.filter((m) => m !== models.default)];
}

export function ModelList({ id, models }: { id: string; models: string[] }) {
  return (
    <datalist id={id}>
      {models.map((m) => (
        <option key={m} value={m} />
      ))}
    </datalist>
  );
}
