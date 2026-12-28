import { useState, type FormEvent } from "react";
import { api, setToken } from "./api";
import type { Providers } from "./types";
import { ErrorText } from "./ui";

const GOOGLE_ERRORS: Record<string, string> = {
  not_allowed: "That Google account has no access here. Ask an admin to add your email.",
  access_denied: "Google sign-in was cancelled.",
  email_unverified: "Your Google email isn't verified.",
  invalid_state: "That sign-in link expired. Try again.",
};

export function Login({
  providers,
  googleError,
  onSignedIn,
}: {
  providers: Providers;
  googleError?: { code: string; message?: string };
  onSignedIn: () => void;
}) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const { access_token } = await api<{ access_token: string }>("/auth/login", { body: { username, password } });
      setToken(access_token);
      onSignedIn();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login">
      <div className="login-card">
        <h1>Sign in</h1>
        {googleError && (
          <p className="error-text" role="alert">
            {GOOGLE_ERRORS[googleError.code] ?? googleError.message ?? "Google sign-in failed."}
          </p>
        )}
        {providers.google && (
          <>
            <a className="button google" href="/auth/google/start">
              Sign in with Google
            </a>
            {providers.password && <div className="or">or</div>}
          </>
        )}
        {providers.password && (
          <form onSubmit={submit}>
            <label>
              Username
              <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required />
            </label>
            <label>
              Password
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete="current-password"
                required
              />
            </label>
            <ErrorText error={error} />
            <button className="primary wide" disabled={busy}>
              {busy ? "Signing in…" : "Sign in"}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
