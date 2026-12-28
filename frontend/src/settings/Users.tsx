import { useState, type FormEvent } from "react";
import { api, enc } from "../api";
import type { AdminUser, Me } from "../types";
import { Action, ErrorText, useLoad } from "../ui";

function AddUser({ onAdded }: { onAdded: () => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [email, setEmail] = useState("");
  const [isAdmin, setIsAdmin] = useState(false);
  const [error, setError] = useState<unknown>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    try {
      await api("/admin/users", {
        body: { username: username.trim(), password: password || null, email: email.trim() || null, is_admin: isAdmin },
      });
      setUsername("");
      setPassword("");
      setEmail("");
      setIsAdmin(false);
      onAdded();
    } catch (e) {
      setError(e);
    }
  }

  return (
    <form className="card form" onSubmit={submit}>
      <h3>Add a user</h3>
      <p className="muted small">Give a password, or an email they can sign in with Google with, or both.</p>
      <div className="row wrap">
        <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Username" required />
        <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password" autoComplete="new-password" />
        <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Google email" />
        <label className="check">
          <input type="checkbox" checked={isAdmin} onChange={(e) => setIsAdmin(e.target.checked)} /> Admin
        </label>
        <button className="primary" disabled={!username.trim() || (!password && !email.trim())}>
          Add
        </button>
      </div>
      <ErrorText error={error} />
    </form>
  );
}

function UserRow({ user, me, onChanged }: { user: AdminUser; me: Me; onChanged: () => void }) {
  const [email, setEmail] = useState(user.email ?? "");
  const patch = async (body: Record<string, unknown>) => {
    await api(`/admin/users/${enc(user.id)}`, { method: "PATCH", body });
    onChanged();
  };
  return (
    <tr>
      <td>
        {user.username}
        {user.id === me.id && <span className="muted small"> (you)</span>}
      </td>
      <td>
        <div className="row">
          <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="none" aria-label="Google email" />
          {email.trim().toLowerCase() !== (user.email ?? "") && (
            <Action run={() => patch({ email: email.trim().toLowerCase() })}>Save</Action>
          )}
        </div>
        {user.google_linked && <span className="muted small">linked to Google</span>}
      </td>
      <td>
        <input
          type="checkbox"
          checked={user.is_admin}
          disabled={user.id === me.id}
          onChange={(e) => void patch({ is_admin: e.target.checked })}
          aria-label="Admin"
        />
      </td>
      <td>
        <input
          type="checkbox"
          checked={user.can_add_mcp_servers}
          onChange={(e) => void patch({ can_add_mcp_servers: e.target.checked })}
          aria-label="May add MCP servers"
        />
      </td>
    </tr>
  );
}

export function Users({ me }: { me: Me }) {
  const { data, error, reload } = useLoad(() => api<AdminUser[]>("/admin/users"), []);
  return (
    <section>
      <h2>Users</h2>
      <ErrorText error={error} />
      <table className="table">
        <thead>
          <tr>
            <th>Username</th>
            <th>Google email</th>
            <th>Admin</th>
            <th>Own MCP servers</th>
          </tr>
        </thead>
        <tbody>
          {data?.map((user) => <UserRow key={user.id} user={user} me={me} onChanged={() => void reload()} />)}
        </tbody>
      </table>
      <AddUser onAdded={() => void reload()} />
    </section>
  );
}
