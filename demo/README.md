# ds-app visualizer

An interactive playground for the [`ds-app`](../README.md) data-structure library: browse every
structure in phases 1–5, run its public methods against a live instance, and watch an SVG/DOM
visualization update after each operation.

- **Separate package.** `demo/` has its own `package.json` and `node_modules`; the library's
  `src/`, tests and root package are untouched.
- **Read-only consumption.** Vite aliases `@ds/*` to `../src/*`, so the demo imports the library's
  TypeScript source directly — no copy, no build step for the library.
- **Zero runtime dependencies.** Vanilla TypeScript + CSS; the only devDependencies are Vite,
  TypeScript and `@types/node`.

## Quick start

```bash
cd demo
npm install
npm run dev          # http://localhost:5173
```

Open the URL, pick a structure in the sidebar, and press **Run** on any operation.

## Screenshots

Full-page captures of the running demo; the files live in
[docs/screenshots](docs/screenshots/) and are not part of the build.

**ArrayList** — array-backed list with its live state panel, the operation grid and the complexity
table.
<img src="docs/screenshots/array-list.png" alt="ArrayList page: live state, operations and complexity table" width="720">

**AdjacencyMatrix** — weighted graph visualization above the derived matrix state panel.
<img src="docs/screenshots/graph.png" alt="AdjacencyMatrix page with a weighted graph drawing" width="720">

**BTree** — freshly built tree with its node drawing and order/height state.
<img src="docs/screenshots/btree.png" alt="BTree page showing the single-node tree drawing" width="720">

**HuffmanCode** — prefix-code tree with the per-symbol code table and the built-in code trace.
<img src="docs/screenshots/huffman.png" alt="HuffmanCode page with a prefix-code tree drawing" width="720">

## Scripts

| Command | What it does |
| --- | --- |
| `npm run dev` | Vite dev server with HMR for demo code |
| `npm run build` | `tsc --noEmit` then `vite build` → `dist/` |
| `npm run preview` | serve the built `dist/` |
| `npm run typecheck` | strict TypeScript check for demo + imported library source |
| `npm run smoke` | Node harness with 21 assertions over the `ArrayList` adapter through the real registry pipeline |

`npm run smoke` uses Node's native TypeScript type stripping, so it needs **Node ≥ 22.18**
(the library's own engine requirement is ≥ 22.18).

## What is implemented

Phases 1–5 are complete: **100 / 100 structures registered across 17 modules**. Every module in
the sidebar is fully populated with adapters, covering each public structure plus the algorithm
functions (for example, the 27 graph algorithms).

| Module | Structures |
| --- | ---: |
| lists | 16 |
| trees | 4 |
| graphs | 4 (+27 algorithm functions) |
| hash-tables | 13 |
| sets | 12 |
| heaps | 11 |
| leftist-trees | 3 |
| skew-heaps | 2 |
| depq | 7 |
| mwpl-trees | 4 |
| balanced-trees | 3 |
| splay-trees | 2 |
| randomized | 4 |
| finger-search-trees | 2 |
| b-trees | 4 |
| tries | 6 |
| suffix | 3 |
| **total** | **100** |

Phase 6 (`spatial`: R-trees, k-d trees, …) is intentionally out of scope for this demo.

Verified: `npx tsc --noEmit` is clean, `npm run build` succeeds, and `npm run smoke` passes its
21 checks. The demo is a **separate package**: it consumes the library source read-only
(`@ds/*` → `../src/*`) and never modifies it. See [DESIGN.md](DESIGN.md) for the adapter contract.

## Adding a structure

Read [DESIGN.md](DESIGN.md) and copy `src/structures/lists/array-list.ts`. In short: one adapter
file plus one entry in your module's `index.ts` — no shell edits.

```bash
npm run typecheck && npm run smoke && npm run build
```

## Troubleshooting

- **`npm install` fails with `EPERM` on `~/.npm/_cacache`** (a root-owned npm cache on some
  machines): use a local cache instead:
  ```bash
  npm install --cache .npm-cache
  ```
  `.npm-cache/` is git-ignored.
- **Port in use:** `npm run dev -- --port 5174` (or `npx vite --port 5174`).
- **Blank page in dev:** check the browser console. The most common cause is a registry error
  (duplicate structure id, wrong module/phase) — the app surfaces it in `#main`.
- **`node --import` smoke failure:** confirm `node --version` is ≥ 22.18; the smoke script relies
  on native type stripping and the `@ds` resolve hook in `scripts/`.
