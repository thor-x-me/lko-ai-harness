import { useCallback, useEffect, useState } from "react";
import { api, hasToken, setToken, whenSignedOut } from "./api";
import { Chat } from "./chat/Chat";
import { Login } from "./Login";
import { takeLoginResult, useRoute } from "./route";
import { Settings } from "./settings/Settings";
import { Sidebar } from "./Sidebar";
import type { Me, Models, Providers, Session } from "./types";
import { ErrorText } from "./ui";

// Read once at load: the code is single use, and effects may run twice in dev.
const loginResult = takeLoginResult();
let loginCode = loginResult.code;

type Auth = { state: "loading" } | { state: "signed-out"; googleError?: { code: string; message?: string } } | { state: "in"; me: Me };

export function App() {
  const route = useRoute();
  const [providers, setProviders] = useState<Providers>();
  const [auth, setAuth] = useState<Auth>({ state: "loading" });
  const [sessions, setSessions] = useState<Session[]>([]);
  const [models, setModels] = useState<Models>();
  const [error, setError] = useState<unknown>(null);

  const loadMe = useCallback(async () => {
    try {
      const me = await api<Me>("/me");
      setAuth({ state: "in", me });
      const [list, m] = await Promise.all([api<Session[]>("/sessions"), api<Models>("/models")]);
      setSessions(list);
      setModels(m);
    } catch (e) {
      if (!hasToken()) setAuth({ state: "signed-out" });
      else setError(e);
    }
  }, []);

  useEffect(() => {
    whenSignedOut(() => setAuth({ state: "signed-out" }));
    (async () => {
      try {
        const p = await api<Providers>("/auth/providers");
        setProviders(p);
        if (loginCode) {
          const code = loginCode;
          loginCode = undefined;
          const { access_token } = await api<{ access_token: string }>("/auth/google/exchange", {
            body: { code },
          });
          setToken(access_token);
        }
        if (loginResult.error) {
          setAuth({ state: "signed-out", googleError: { code: loginResult.error, message: loginResult.message } });
          return;
        }
        if (p.multi_user && !hasToken()) setAuth({ state: "signed-out" });
        else await loadMe();
      } catch (e) {
        setError(e);
      }
    })();
  }, [loadMe]);

  const reloadSessions = useCallback(async () => {
    setSessions(await api<Session[]>("/sessions"));
  }, []);

  if (error && auth.state !== "in") {
    return (
      <div className="login">
        <div className="login-card">
          <h1>Can't reach the harness</h1>
          <ErrorText error={error} />
          <button type="button" onClick={() => window.location.reload()}>
            Retry
          </button>
        </div>
      </div>
    );
  }
  if (auth.state === "loading" || !providers) return <div className="login muted">Loading…</div>;
  if (auth.state === "signed-out") {
    return <Login providers={providers} googleError={auth.googleError} onSignedIn={loadMe} />;
  }

  const sessionId = route.name === "chat" ? route.id : undefined;
  return (
    <div className="layout">
      <Sidebar
        me={auth.me}
        sessions={sessions}
        route={route}
        canSignOut={providers.multi_user}
        onSignOut={async () => {
          await api("/auth/logout", { method: "POST" }).catch(() => {});
          setToken(null);
          setAuth({ state: "signed-out" });
        }}
      />
      {route.name === "settings" ? (
        <Settings
          tab={route.tab}
          query={route.query}
          me={auth.me}
          models={models}
          onMeChanged={loadMe}
        />
      ) : (
        <Chat
          session={sessions.find((s) => s.id === sessionId)}
          sessionId={sessionId}
          models={models}
          defaultModel={auth.me.effective_model}
          onSessionsChanged={() => void reloadSessions()}
        />
      )}
    </div>
  );
}
