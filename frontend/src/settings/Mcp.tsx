import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, enc } from "../api";
import type { CatalogEntry, McpTools, Me, OwnServer } from "../types";
import { Action, ErrorText, useLoad } from "../ui";

/** OAuth approval happens in another tab; refresh when the user comes back. */
function useOnFocus(callback: () => void) {
  useEffect(() => {
    window.addEventListener("focus", callback);
    return () => window.removeEventListener("focus", callback);
  }, [callback]);
}

function openApproval(url: string | null | undefined) {
  if (url) window.open(url, "_blank", "noopener");
}

function Tools({ result }: { result: McpTools | null }) {
  if (!result) return null;
  if (result.authorization_url) return <p className="muted small">Approve access in the tab that opened, then come back here.</p>;
  return (
    <p className="ok-text small">
      Connected: {result.tools.length} tool{result.tools.length === 1 ? "" : "s"}
      {result.tools.length > 0 && ` (${result.tools.slice(0, 6).join(", ")}${result.tools.length > 6 ? ", …" : ""})`}
    </p>
  );
}

function CatalogCard({ entry, onChanged }: { entry: CatalogEntry; onChanged: () => void }) {
  const [values, setValues] = useState<Record<string, string>>({});
  const [result, setResult] = useState<McpTools | null>(null);
  const personal = entry.oauth || entry.credentials.length > 0;
  return (
    <li className="card">
      <div className="card-head">
        <strong>{entry.title}</strong>
        <code className="small">{entry.key}</code>
        <span className={`badge ${entry.connected ? "badge-ok" : ""}`}>{entry.connected ? "connected" : "not connected"}</span>
      </div>
      {entry.description && <p className="muted">{entry.description}</p>}
      {entry.uses_shared_credentials && (
        <p className="warn-text small">
          Connected through a shared account: its tools act as that account, not as you. Connect your own to change that.
        </p>
      )}
      {!personal && <p className="muted small">Shared by everyone; nothing to connect.</p>}
      {entry.credentials.length > 0 && (
        <div className="row wrap">
          {entry.credentials.map((name) => (
            <input
              key={name}
              type="password"
              placeholder={name}
              aria-label={name}
              autoComplete="off"
              value={values[name] ?? ""}
              onChange={(e) => setValues({ ...values, [name]: e.target.value })}
            />
          ))}
          <Action
            className="primary"
            disabled={entry.credentials.some((name) => !values[name]?.trim())}
            run={async () => {
              const out = await api<McpTools>(`/mcp/catalog/${enc(entry.key)}/credentials`, {
                method: "PUT",
                body: { values },
              });
              setValues({});
              setResult(out);
              openApproval(out.authorization_url);
              onChanged();
            }}
          >
            {entry.connected ? "Replace" : "Connect"}
          </Action>
        </div>
      )}
      <div className="row">
        {entry.oauth && entry.credentials.length === 0 && (
          <Action
            className={entry.connected ? undefined : "primary"}
            run={async () => {
              const out = await api<{ authorization_url: string }>(`/mcp/catalog/${enc(entry.key)}/oauth`, { method: "POST" });
              openApproval(out.authorization_url);
              setResult({ server: entry.key, tools: [], authorization_url: out.authorization_url });
            }}
          >
            {entry.connected ? "Reconnect" : "Connect with OAuth"}
          </Action>
        )}
        {entry.connected && personal && !entry.uses_shared_credentials && (
          <Action
            run={async () => {
              await api(`/mcp/catalog/${enc(entry.key)}/credentials`, { method: "DELETE" });
              setResult(null);
              onChanged();
            }}
          >
            Disconnect
          </Action>
        )}
      </div>
      <Tools result={result} />
    </li>
  );
}

function parseHeaders(text: string): Record<string, string> {
  const headers: Record<string, string> = {};
  for (const line of text.split("\n")) {
    const at = line.indexOf(":");
    if (at > 0) headers[line.slice(0, at).trim()] = line.slice(at + 1).trim();
  }
  return headers;
}

function AddServer({ onAdded }: { onAdded: () => void }) {
  const [name, setName] = useState("");
  const [url, setUrl] = useState("");
  const [transport, setTransport] = useState("streamable_http");
  const [auth, setAuth] = useState("headers");
  const [headers, setHeaders] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<McpTools | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const out = await api<McpTools>("/mcp/servers", {
        body: { name: name.trim(), url: url.trim(), transport, auth, headers: auth === "headers" ? parseHeaders(headers) : {} },
      });
      setResult(out);
      openApproval(out.authorization_url);
      setName("");
      setUrl("");
      setHeaders("");
      onAdded();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="card form" onSubmit={submit}>
      <h3>Add a server</h3>
      <div className="row wrap">
        <label>
          Name
          <input value={name} onChange={(e) => setName(e.target.value)} pattern="[a-z][a-z0-9\-]{0,39}" placeholder="my-server" required />
        </label>
        <label className="grow">
          URL
          <input value={url} onChange={(e) => setUrl(e.target.value)} type="url" placeholder="https://example.com/mcp" required />
        </label>
        <label>
          Transport
          <select value={transport} onChange={(e) => setTransport(e.target.value)}>
            <option value="streamable_http">Streamable HTTP</option>
            <option value="sse">SSE</option>
          </select>
        </label>
        <label>
          Sign-in
          <select value={auth} onChange={(e) => setAuth(e.target.value)}>
            <option value="headers">Headers</option>
            <option value="oauth">OAuth</option>
          </select>
        </label>
      </div>
      {auth === "headers" && (
        <label>
          Headers, one per line (values are stored encrypted)
          <textarea value={headers} onChange={(e) => setHeaders(e.target.value)} rows={2} placeholder="Authorization: Bearer …" />
        </label>
      )}
      <ErrorText error={error} />
      <button className="primary" disabled={busy}>
        {busy ? "Connecting…" : "Add"}
      </button>
      <Tools result={result} />
    </form>
  );
}

function OwnServerCard({ server, onChanged }: { server: OwnServer; onChanged: () => void }) {
  const path = `/mcp/servers/${enc(server.name)}`;
  return (
    <li className="card">
      <div className="card-head">
        <strong>{server.name}</strong>
        <code className="small">{server.url}</code>
        {!server.enabled && <span className="badge">off</span>}
        {server.oauth_connected === false && <span className="badge badge-waiting">needs approval</span>}
      </div>
      {server.header_names.length > 0 && <p className="muted small">Headers: {server.header_names.join(", ")}</p>}
      {server.last_error && <p className="error-text small">Last error: {server.last_error}</p>}
      <div className="row">
        {server.auth === "oauth" && (
          <Action
            className={server.oauth_connected ? undefined : "primary"}
            run={async () => openApproval((await api<{ authorization_url: string }>(`${path}/oauth`, { method: "POST" })).authorization_url)}
          >
            {server.oauth_connected ? "Reconnect" : "Connect with OAuth"}
          </Action>
        )}
        <Action
          run={async () => {
            await api(path, { method: "PATCH", body: { enabled: !server.enabled } });
            onChanged();
          }}
        >
          {server.enabled ? "Turn off" : "Turn on"}
        </Action>
        <Action
          className="danger"
          run={async () => {
            if (!confirm(`Remove ${server.name}?`)) return;
            await api(path, { method: "DELETE" });
            onChanged();
          }}
        >
          Remove
        </Action>
      </div>
    </li>
  );
}

export function Mcp({ me, query }: { me: Me; query: URLSearchParams }) {
  const catalog = useLoad(() => api<CatalogEntry[]>("/mcp/catalog"), []);
  const own = useLoad(() => api<OwnServer[]>("/mcp/servers"), []);
  const reload = catalog.reload;
  const reloadOwn = own.reload;
  const refresh = useCallback(() => {
    void reload();
    void reloadOwn();
  }, [reload, reloadOwn]);
  useOnFocus(refresh);
  // Set when mcp_oauth.return_url sends the browser back here.
  const returned = query.get("server");
  return (
    <section>
      {returned && (
        <p className={query.get("status") === "connected" ? "ok-text" : "error-text"}>
          {query.get("status") === "connected" ? `${returned} is connected.` : `${returned}: ${query.get("message") ?? "could not connect"}`}
        </p>
      )}
      <h2>Catalog</h2>
      <p className="muted">Servers your admin set up. Some need your own account.</p>
      <ErrorText error={catalog.error} />
      <ul className="cards">
        {catalog.data?.map((entry) => <CatalogCard key={entry.key} entry={entry} onChanged={() => void reload()} />)}
        {catalog.data?.length === 0 && <li className="muted">The catalog is empty.</li>}
      </ul>

      <h2>Your servers</h2>
      {!me.may_add_mcp_servers && <p className="muted">You can't add your own servers here. Ask an admin.</p>}
      <ErrorText error={own.error} />
      <ul className="cards">
        {own.data?.map((server) => <OwnServerCard key={server.name} server={server} onChanged={() => void reloadOwn()} />)}
      </ul>
      {me.may_add_mcp_servers && <AddServer onAdded={() => void reloadOwn()} />}
    </section>
  );
}
