import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

/**
 * The demo consumes the library's TypeScript source directly: no build step for
 * `../src`, no copied files, no changes to the root package. `@ds/...` maps onto
 * `../src/...`, so `import { ArrayList } from "@ds/lists/index.ts"` resolves to
 * `../src/lists/index.ts` and Vite/esbuild transpiles it on the fly.
 */
const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "..");

export default defineConfig({
  // Relative asset URLs so `dist/` can be served from any sub-path.
  base: "./",
  resolve: {
    alias: [
      {
        find: /^@ds\//,
        replacement: `${resolve(repoRoot, "src")}/`,
      },
    ],
  },
  server: {
    port: 5173,
    strictPort: false,
    fs: {
      // Dev mode must be allowed to read the library source outside demo/.
      allow: [repoRoot],
    },
  },
  build: {
    outDir: "dist",
    target: "es2022",
    sourcemap: true,
    emptyOutDir: true,
  },
});
