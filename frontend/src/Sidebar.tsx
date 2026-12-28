import { go, type Route } from "./route";
import type { Me, Session } from "./types";

export function Sidebar({
  me,
  sessions,
  route,
  canSignOut,
  onSignOut,
}: {
  me: Me;
  sessions: Session[];
  route: Route;
  canSignOut: boolean;
  onSignOut: () => void;
}) {
  const current = route.name === "chat" ? route.id : undefined;
  return (
    <nav className="sidebar">
      <button type="button" className="primary wide" onClick={() => go("/")}>
        New chat
      </button>
      <ul className="sessions">
        {sessions.map((s) => (
          <li key={s.id}>
            <a href={`#/c/${s.id}`} className={s.id === current ? "active" : undefined} title={s.title ?? undefined}>
              {s.title || "Untitled chat"}
            </a>
          </li>
        ))}
        {sessions.length === 0 && <li className="muted small">No chats yet</li>}
      </ul>
      <div className="sidebar-foot">
        <a href="#/settings/account" className={route.name === "settings" ? "active" : undefined}>
          Settings
        </a>
        <span className="who" title={me.username}>
          {me.username}
          {me.is_admin && <span className="badge">admin</span>}
        </span>
        {canSignOut && (
          <button type="button" className="link" onClick={onSignOut}>
            Sign out
          </button>
        )}
      </div>
    </nav>
  );
}
