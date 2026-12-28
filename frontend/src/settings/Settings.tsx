import type { Me, Models } from "../types";
import { Account } from "./Account";
import { Keys } from "./Keys";
import { Mcp } from "./Mcp";
import { Skills } from "./Skills";
import { Users } from "./Users";

const TABS = [
  { id: "account", title: "Account" },
  { id: "keys", title: "API keys" },
  { id: "mcp", title: "MCP servers" },
  { id: "skills", title: "Skills" },
  { id: "users", title: "Users", admin: true },
];

export function Settings({
  tab,
  query,
  me,
  models,
  onMeChanged,
}: {
  tab: string;
  query: URLSearchParams;
  me: Me;
  models: Models | undefined;
  onMeChanged: () => void;
}) {
  const tabs = TABS.filter((t) => !t.admin || me.is_admin);
  const current = tabs.find((t) => t.id === tab)?.id ?? "account";
  return (
    <main className="settings">
      <header className="chat-head">
        <h1>Settings</h1>
      </header>
      <div className="tabs" role="tablist">
        {tabs.map((t) => (
          <a key={t.id} href={`#/settings/${t.id}`} role="tab" aria-selected={t.id === current} className={t.id === current ? "active" : undefined}>
            {t.title}
          </a>
        ))}
      </div>
      <div className="panel">
        {current === "account" && <Account me={me} models={models} onChanged={onMeChanged} />}
        {current === "keys" && <Keys models={models} />}
        {current === "mcp" && <Mcp me={me} query={query} />}
        {current === "skills" && <Skills />}
        {current === "users" && <Users me={me} />}
      </div>
    </main>
  );
}
