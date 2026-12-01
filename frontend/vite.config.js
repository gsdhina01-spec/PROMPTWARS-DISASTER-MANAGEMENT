import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const keyPath = path.resolve(__dirname, "../certs/key.pem");
const certPath = path.resolve(__dirname, "../certs/cert.pem");
const httpsConfig =
  fs.existsSync(keyPath) && fs.existsSync(certPath)
    ? {
        key: fs.readFileSync(keyPath),
        cert: fs.readFileSync(certPath),
      }
    : undefined;

export default defineConfig({
  plugins: [react()],
  server: {
    https: httpsConfig,
    host: "127.0.0.1",
    port: 5173,
    allowedHosts: [".trycloudflare.com", "localhost", "127.0.0.1"],
    cors: true,
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: "./src/setupTests.js",
  },
});
