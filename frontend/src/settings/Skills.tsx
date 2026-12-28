import { useState } from "react";
import { api, enc } from "../api";
import type { Skill, SkillDetail } from "../types";
import { Action, ErrorText, useLoad } from "../ui";

const TEMPLATE = `---
name: my-skill
description: When to use this skill, in one sentence.
---

Instructions for the agent.
`;

function Editor({ initial, onSave, onClose }: { initial: string; onSave: (content: string) => Promise<void>; onClose: () => void }) {
  const [content, setContent] = useState(initial);
  return (
    <div className="card form">
      <textarea className="mono" value={content} onChange={(e) => setContent(e.target.value)} rows={14} spellCheck={false} />
      <div className="row">
        <Action className="primary" run={() => onSave(content)}>
          Save
        </Action>
        <button type="button" onClick={onClose}>
          Cancel
        </button>
      </div>
    </div>
  );
}

export function Skills() {
  const { data, error, reload } = useLoad(() => api<Skill[]>("/skills"), []);
  const [editing, setEditing] = useState<{ name?: string; content: string } | null>(null);
  const [viewing, setViewing] = useState<SkillDetail | null>(null);

  async function open(name: string, edit: boolean) {
    const detail = await api<SkillDetail>(`/skills/${enc(name)}`);
    if (edit) setEditing({ name, content: detail.content });
    else setViewing(detail);
  }

  return (
    <section>
      <h2>Skills</h2>
      <p className="muted">
        A skill is a SKILL.md: a name and description the agent sees, and instructions it loads when the description fits.
      </p>
      <ErrorText error={error} />
      {editing ? (
        <Editor
          initial={editing.content}
          onClose={() => setEditing(null)}
          onSave={async (content) => {
            if (editing.name) await api(`/skills/${enc(editing.name)}`, { method: "PUT", body: { content } });
            else await api("/skills", { body: { content } });
            setEditing(null);
            await reload();
          }}
        />
      ) : (
        <button type="button" className="primary" onClick={() => setEditing({ content: TEMPLATE })}>
          New skill
        </button>
      )}
      <ul className="cards">
        {data?.map((skill) => (
          <li key={skill.name} className="card">
            <div className="card-head">
              <strong>{skill.name}</strong>
              <span className="badge">{skill.source}</span>
              {!skill.enabled && <span className="badge">off</span>}
            </div>
            <p className="muted">{skill.description}</p>
            <div className="row">
              <Action run={() => open(skill.name, false)}>View</Action>
              <Action
                run={async () => {
                  await api(`/skills/${enc(skill.name)}`, { method: "PATCH", body: { enabled: !skill.enabled } });
                  await reload();
                }}
              >
                {skill.enabled ? "Turn off" : "Turn on"}
              </Action>
              {skill.source === "own" && (
                <>
                  <Action run={() => open(skill.name, true)}>Edit</Action>
                  <Action
                    className="danger"
                    run={async () => {
                      if (!confirm(`Delete ${skill.name}?`)) return;
                      await api(`/skills/${enc(skill.name)}`, { method: "DELETE" });
                      await reload();
                    }}
                  >
                    Delete
                  </Action>
                </>
              )}
            </div>
            {viewing?.name === skill.name && (
              <>
                <pre className="mono">{viewing.content}</pre>
                <button type="button" className="link" onClick={() => setViewing(null)}>
                  Hide
                </button>
              </>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
