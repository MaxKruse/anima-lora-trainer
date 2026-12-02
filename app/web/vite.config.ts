import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev server runs on the native dev band; /api proxies to the backend.
// Production: the backend serves dist/ same-origin (no proxy needed).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 10110,
    proxy: { "/api": "http://127.0.0.1:10200" },
  },
});
