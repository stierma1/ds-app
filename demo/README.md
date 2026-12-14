# ds-app visualizer

An interactive playground for the [`ds-app`](../README.md) data-structure library: browse every
structure in phases 1–7, run its public methods against a live instance, and watch an SVG/DOM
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

Phase 6 (geometry and multi-dimensional indexes):

**BSPTree** — recursive subdivision with the front/back shading of each split plane.
<img src="docs/screenshots/bsp-tree.png" alt="BSPTree page showing a recursive 2-D subdivision with front/back shaded cells" width="720">

**RTree** — the MBR hierarchy with a query box and the highlighted hits.
<img src="docs/screenshots/r-tree.png" alt="RTree page after a box query: minimum bounding rectangles and highlighted hits" width="720">

**AugmentedIntervalTree** — after a stabbing query, the matching intervals are highlighted.
<img src="docs/screenshots/interval-tree.png" alt="AugmentedIntervalTree page after a stabbing query with matching intervals highlighted" width="720">

**PointQuadtree** — the recursive quadrant splits of the point set.
<img src="docs/screenshots/quadtree.png" alt="PointQuadtree page showing recursive quadrant subdivision" width="720">

Phase 7 (advanced and specialised structures):

**KineticHeap** — the real heap at `t = 0`, its certificate timeline and the next-event marker, with
the time slider below the drawing.
<img src="docs/screenshots/kinetic-heap.png" alt="KineticHeap page with the max-heap tree, certificate timeline and time slider" width="720">

**PersistentMap** — the update chain v0…v7: the selected version, the shared nodes and the newly
copied path after two `set` operations.
<img src="docs/screenshots/persistent-map.png" alt="PersistentMap page with the version timeline and shared-versus-new node table" width="720">

**PersistentMap, reading v0** — `v0` clicked in the version timeline: the state panel reads "selected map
v0 of v3", every node in the seeded root is new, and the v0 entry grid still shows the values the tip
map has overwritten or deleted.
<img src="docs/screenshots/persistent-map-v0.png" alt="PersistentMap page with the v0 version box selected, the seeded map root and its retained old values" width="720">

**FMIndex** — `count("issi")`: the BWT rows, the C[] table and the backward-search trace narrowing
[lo, hi) one character at a time.
<img src="docs/screenshots/fm-index.png" alt="FMIndex page with the BWT table and the backward-search trace for issi" width="720">

**LinkCutTree** — after `evert(6)` and `pathAggregate(3, 6)`: solid preferred-path edges, dashed
path-parent pointers and the auxiliary decomposition table.
<img src="docs/screenshots/link-cut-tree.png" alt="LinkCutTree page showing solid preferred paths and dashed non-preferred edges" width="720">

**TPRTree** — after `searchAt({min:[2,2], max:[6,6]}, 4)`: the motion boxes at `t = 4`, the dashed
`[t, t+horizon]` envelopes that make them conservative, and the two hits drawn green at the slice.
<img src="docs/screenshots/tpr-tree.png" alt="TPRTree page after a searchAt query showing motion boxes, horizon envelopes and two query hits" width="720">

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

All seven phases are complete: **198 / 198 structures registered across 38 modules**, every module
at its target, so the sidebar shows `n/n` for each one. The counts below are the ones
`registryStats()` reports at runtime; the demo derives its coverage badges from that function
rather than from hand-maintained numbers.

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
| mwpl-trees | 5 |
| balanced-trees | 3 |
| splay-trees | 2 |
| randomized | 4 |
| finger-search-trees | 2 |
| b-trees | 4 |
| tries | 6 |
| suffix | 4 |
| spatial | 7 |
| pslg | 2 |
| interval-trees | 10 |
| quadtrees | 4 |
| bsp | 1 |
| r-trees | 6 |
| approximate | 4 |
| cache-oblivious | 5 |
| cuttings | 3 |
| distance-oracles | 2 |
| dynamic-graphs | 7 |
| dynamic-trees | 3 |
| external-memory | 5 |
| integer-keys | 5 |
| kinetic | 4 |
| online-dictionaries | 2 |
| persistent | 6 |
| pq-trees | 2 |
| spatiotemporal | 4 |
| string-search | 8 |
| succinct | 6 |
| **total** | **198 registered / 198 expected** |

Every module in the sidebar is fully populated with adapters, covering each public structure plus
the algorithm functions (for example, the 27 graph algorithms). Phase 6 adds the geometry and
multi-dimensional indexes: `spatial` point indexes (kd-tree, range tree, vantage-point, metric,
ball, cover, spatial hash) drawn as 2-D SVG with scatter, partition planes, query box or radius
circle and the returned points; `pslg` planar subdivisions and the trapezoidal map; the 1-D
`interval-trees`; `quadtrees` (point, PR/bucket, linear/Morton-coded, octree); `bsp` with
front/back shading; `r-trees` with their MBR hierarchy; and the `approximate` ANN indexes
(kd/ball/BBd/annulus trees and the ε-kernel).

Phase 7 adds the advanced and specialised structures: cache-oblivious layouts and priority
queues, cuttings and distance oracles, dynamic graphs and dynamic trees, external-memory indexes,
integer-key dictionaries, kinetic heaps, online dictionaries, persistent sequences and maps,
PQ-trees, spatiotemporal indexes, string-search automata and succinct/bitvector structures. It
also adds the fourth `suffix` structure, the FM-index.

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
