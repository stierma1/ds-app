// Builds the publishable package into dist/:
//   dist/<module>/index.js  minified ESM, one entry per subpath export,
//                           with shared code split into dist/chunks/
//   dist/types/             .d.ts declarations emitted by tsc
import { build } from "esbuild";
import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, rmSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "src");
const dist = join(root, "dist");

const isModuleDir = (dir) =>
  statSync(dir).isDirectory() && readdirSync(dir).includes("index.ts");

const modules = readdirSync(src)
  .filter((name) => name !== "applications")
  .filter((name) => isModuleDir(join(src, name)));

const applications = join(src, "applications");
if (existsSync(applications)) {
  modules.push(
    ...readdirSync(applications)
      .filter((name) => isModuleDir(join(applications, name)))
      .map((name) => `applications/${name}`),
  );
}

rmSync(dist, { recursive: true, force: true });

await build({
  absWorkingDir: root,
  entryPoints: [
    { in: "src/index.ts", out: "index" },
    ...modules.map((name) => ({ in: `src/${name}/index.ts`, out: `${name}/index` })),
  ],
  outdir: "dist",
  bundle: true,
  splitting: true,
  chunkNames: "chunks/[hash]",
  format: "esm",
  platform: "neutral",
  target: "es2022",
  minify: true,
  legalComments: "none",
  logLevel: "info",
});

const tsc = createRequire(import.meta.url).resolve("typescript/bin/tsc");
execFileSync(process.execPath, [tsc, "-p", "tsconfig.build.json"], { cwd: root, stdio: "inherit" });
console.log(`Built ${modules.length} subpath modules plus the root barrel into dist/.`);
