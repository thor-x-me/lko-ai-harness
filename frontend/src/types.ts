// Shapes of the harness API (src/harness/api/schemas.py and agent/events.py).

export type Providers = { multi_user: boolean; password: boolean; google: boolean };

export type Me = {
  id: string;
  username: string;
  is_admin: boolean;
  may_add_mcp_servers: boolean;
  model: string | null;
  effective_model: string | null;
};

export type Session = { id: string; title: string | null; model: string | null };

export type Models = { default: string; allowed: string[] };

export type RunStatus = "idle" | "running" | "paused";

/** One event of a run's stream, or of a saved history (whole instead of deltas). */
export type RunEvent = { type: string; data: Record<string, any>; id?: string };

export type History = {
  session_id: string;
  title: string | null;
  status: RunStatus;
  pending_approval: Record<string, any>[];
  items: RunEvent[];
  before: string | null;
};

export type ApiKey = { provider: string; byok: "optional" | "required"; has_key: boolean };

export type ApiKeyCheck = {
  provider: string;
  model: string;
  input_tokens: number;
  output_tokens: number;
};

export type CatalogEntry = {
  key: string;
  title: string;
  description: string;
  credentials: string[];
  connected: boolean;
  oauth: boolean;
  uses_shared_credentials: boolean;
};

export type McpTools = { server: string; tools: string[]; authorization_url: string | null };

export type OwnServer = {
  name: string;
  transport: string;
  url: string;
  header_names: string[];
  auth: string;
  oauth_connected: boolean | null;
  enabled: boolean;
  last_error: string | null;
};

export type Skill = {
  name: string;
  description: string;
  source: "shared" | "own";
  enabled: boolean;
};

export type SkillDetail = Skill & { content: string };

export type AdminUser = {
  id: string;
  username: string;
  is_admin: boolean;
  can_add_mcp_servers: boolean;
  email: string | null;
  google_linked: boolean;
};
