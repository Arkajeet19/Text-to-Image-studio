import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, forward API + image requests to the FastAPI server so no CORS setup is needed.
const API = process.env.VITE_API_URL || "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": API,
      "/outputs": API,
    },
  },
});
