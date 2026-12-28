import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API runs on :8000 (uv run uvicorn harness.api.app:app). In dev, Vite serves the
// app on :5173 and forwards these paths there, so the browser sees one origin.
const API = process.env.HARNESS_API ?? "http://127.0.0.1:8000";
const proxied = ["/auth", "/me", "/models", "/sessions", "/mcp", "/skills", "/tools", "/admin", "/health", "/oauth"];

export default defineConfig({
  base: "/app/",
  plugins: [react()],
  server: {
    port: 5173,
    proxy: Object.fromEntries(proxied.map((path) => [path, { target: API, changeOrigin: false }])),
  },
  test: { environment: "node" },
});
