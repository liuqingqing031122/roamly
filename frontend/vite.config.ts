import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The Roamly API (`uv run roamly-web`). It only listens on 127.0.0.1.
const API_TARGET = "http://127.0.0.1:8000";

// `/api` requests are forwarded to the API, so the browser only talks to this origin
// and the backend needs no CORS. `changeOrigin` stays false: the browser's own Host
// (`127.0.0.1:5173` or `localhost:5173`) reaches the backend, whose Host allowlist
// accepts local names on any port and still refuses requests made under another name.
const proxy = {
  "/api": { target: API_TARGET, changeOrigin: false },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { host: "127.0.0.1", port: 5173, strictPort: true, proxy },
  preview: { host: "127.0.0.1", port: 4173, strictPort: true, proxy },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    restoreMocks: true,
  },
});
