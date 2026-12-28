import { useState } from "react";
import { api } from "../api";
import type { Me, Models } from "../types";
import { Action, ModelList, modelSuggestions } from "../ui";

export function Account({ me, models, onChanged }: { me: Me; models: Models | undefined; onChanged: () => void }) {
  const [model, setModel] = useState(me.model ?? "");
  return (
    <section>
      <h2>Account</h2>
      <p>
        Signed in as <strong>{me.username}</strong>
        {me.is_admin && " (admin)"}.
      </p>
      <h3>Default model</h3>
      <p className="muted">
        New chats use this. Each chat can pick its own. Leave it empty to use the server's default
        {models ? ` (${models.default})` : ""}.
      </p>
      <div className="row">
        <input list="account-models" value={model} onChange={(e) => setModel(e.target.value)} placeholder={models?.default} />
        <ModelList id="account-models" models={modelSuggestions(models)} />
        <Action
          className="primary"
          run={async () => {
            await api("/me/model", { method: "PUT", body: { model: model.trim() || null } });
            onChanged();
          }}
        >
          Save
        </Action>
      </div>
      {me.effective_model && <p className="muted small">Now using {me.effective_model}.</p>}
      {models && models.allowed.length > 0 && (
        <p className="muted small">Allowed: {models.allowed.join(", ")}</p>
      )}
    </section>
  );
}
