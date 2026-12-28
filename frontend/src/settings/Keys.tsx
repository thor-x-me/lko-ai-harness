import { useState } from "react";
import { api, enc } from "../api";
import type { ApiKey, ApiKeyCheck, Models } from "../types";
import { Action, ErrorText, ModelList, modelSuggestions, useLoad } from "../ui";

function KeyRow({ entry, models, onChanged }: { entry: ApiKey; models: string[]; onChanged: () => void }) {
  const ofProvider = models.filter((m) => m.startsWith(`${entry.provider}/`));
  const [key, setKey] = useState("");
  const [model, setModel] = useState(ofProvider[0] ?? `${entry.provider}/`);
  const [checked, setChecked] = useState<ApiKeyCheck | null>(null);
  return (
    <li className="card">
      <div className="card-head">
        <strong>{entry.provider}</strong>
        <span className={`badge ${entry.has_key ? "badge-ok" : ""}`}>{entry.has_key ? "your key" : "no key"}</span>
        {entry.byok === "required" && <span className="badge badge-waiting">key required</span>}
      </div>
      <p className="muted small">
        Saving makes one small test call to the model you pick, billed to this key. The key is saved only if it works.
      </p>
      <div className="row">
        <input
          type="password"
          value={key}
          onChange={(e) => setKey(e.target.value)}
          placeholder={entry.has_key ? "Paste a new key to replace it" : "Paste your API key"}
          autoComplete="off"
        />
        <input list={`models-${entry.provider}`} value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model to test with" />
        <ModelList id={`models-${entry.provider}`} models={ofProvider} />
        <Action
          className="primary"
          disabled={!key.trim() || !model.includes("/")}
          run={async () => {
            setChecked(null);
            const result = await api<ApiKeyCheck>(`/me/keys/${enc(entry.provider)}`, {
              method: "PUT",
              body: { api_key: key.trim(), model: model.trim() },
            });
            setKey("");
            setChecked(result);
            onChanged();
          }}
        >
          Test and save
        </Action>
        {entry.has_key && (
          <Action
            run={async () => {
              await api(`/me/keys/${enc(entry.provider)}`, { method: "DELETE" });
              onChanged();
            }}
          >
            Remove
          </Action>
        )}
      </div>
      {checked && (
        <p className="ok-text">
          Works: {checked.model} answered ({checked.input_tokens + checked.output_tokens} tokens).
        </p>
      )}
    </li>
  );
}

export function Keys({ models }: { models: Models | undefined }) {
  const { data, error, reload } = useLoad(() => api<ApiKey[]>("/me/keys"), []);
  return (
    <section>
      <h2>API keys</h2>
      <p className="muted">Use your own key with providers that allow it. Keys are stored encrypted and never shown again.</p>
      <ErrorText error={error} />
      {data && data.length === 0 && <p className="muted">No provider here takes your own key.</p>}
      <ul className="cards">
        {data?.map((entry) => (
          <KeyRow key={entry.provider} entry={entry} models={modelSuggestions(models)} onChanged={() => void reload()} />
        ))}
      </ul>
    </section>
  );
}
