// Hash routes: #/ (new chat), #/c/<session id>, #/settings/<tab>?<query>.
// The hash is also where a Google sign-in returns: #login_code=... or #login_error=...

import { useEffect, useState } from "react";

export type Route =
  | { name: "chat"; id?: string }
  | { name: "settings"; tab: string; query: URLSearchParams };

export function parse(hash: string): Route {
  const [path, query = ""] = hash.replace(/^#/, "").split("?", 2);
  const parts = path.split("/").filter(Boolean);
  if (parts[0] === "c" && parts[1]) return { name: "chat", id: parts[1] };
  if (parts[0] === "settings") return { name: "settings", tab: parts[1] ?? "account", query: new URLSearchParams(query) };
  return { name: "chat" };
}

export function go(path: string): void {
  window.location.hash = path;
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parse(window.location.hash));
  useEffect(() => {
    const changed = () => setRoute(parse(window.location.hash));
    window.addEventListener("hashchange", changed);
    return () => window.removeEventListener("hashchange", changed);
  }, []);
  return route;
}

/** Take a Google sign-in result out of the URL, so it can't be reused or bookmarked. */
export function takeLoginResult(): { code?: string; error?: string; message?: string } {
  const hash = window.location.hash.replace(/^#/, "");
  if (!hash.startsWith("login_")) return {};
  const params = new URLSearchParams(hash);
  history.replaceState(null, "", window.location.pathname + window.location.search);
  return {
    code: params.get("login_code") ?? undefined,
    error: params.get("login_error") ?? undefined,
    message: params.get("message") ?? undefined,
  };
}
