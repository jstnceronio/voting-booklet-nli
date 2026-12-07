import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { fileURLToPath } from "node:url";
import { cpSync, readdirSync } from "node:fs";

// PDF.js loads decoders and fonts by filename at runtime.
for (const directory of ["wasm", "standard_fonts"]) {
  const source = new URL(`./${directory}/`, import.meta.resolve("pdfjs-dist/package.json"));
  cpSync(source, new URL(`./public/pdfjs/${directory}/`, import.meta.url), { recursive: true });
}

const booklets = new URL("../data/booklets/", import.meta.url);
for (const filename of readdirSync(booklets)) {
  if (/^\d{4}_\d{2}_\d{2}_(de|fr|it|en)\.pdf$/.test(filename)) {
    cpSync(new URL(filename, booklets), new URL(`./public/booklet/${filename}`, import.meta.url));
  }
}

export default defineConfig({
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  build: {
    outDir: "dist/client",
  },
  optimizeDeps: {
    include: ["react", "react-dom/client"],
  },
  server: {
    host: "0.0.0.0",
    allowedHosts: ["terminal.local"],
    proxy: {
      "/api": { target: "http://127.0.0.1:8765", changeOrigin: true },
    },
    warmup: {
      clientFiles: ["./src/main.jsx"],
    },
  },
  plugins: [react(), tailwindcss()],
});
