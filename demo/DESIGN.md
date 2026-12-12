# ds-app demo — architecture & builder contract

The demo is a **separate, private package** (`demo/`) that consumes the library's TypeScript
source read-only through a Vite alias. The library itself (`src/`, root `package.json`,
root `tsconfig.json`, `tests/`) is never modified, and the demo adds **no runtime
dependencies**.

- Scope: README phases **1–7**. All seven phases are complete: every module is at its expected
  count (197 structures across 38 modules), including the Phase 6 geometry indexes in `spatial`,
  `pslg`, `interval-trees`, `quadtrees`, `bsp`, `r-trees` and `approximate`, and the fourteen
  Phase 7 modules from `cache-oblivious` to `succinct` plus the `suffix` FM-index.
- UI: vanilla TypeScript + CSS. No framework.
- Canonical interfaces: [`src/registry/types.ts`](src/registry/types.ts). This document explains
  how to use them; if the two disagree, the TypeScript file wins.

---

## 1. Commands

```bash
cd demo
npm install          # once; creates demo/node_modules only
npm run dev          # http://localhost:5173
npm run typecheck    # tsc --noEmit -p tsconfig.json
npm run smoke        # Node harness: drives ArrayList through the registry contract
npm run build        # typecheck + vite build -> demo/dist
npm run preview      # serve dist
```

`npm run build` fails if the typecheck fails. Run `npm run typecheck` while iterating.

---

## 2. How it fits together

```
src/structures/<module>/<structure-id>.ts   adapter: meta + factory + methods + statics + visualizer
                    │
src/structures/<module>/index.ts            group: { module, phase, title, blurb, owner, structures[] }
                    │
src/structures/index.ts                     aggregates the 38 groups (shell boundary; DO NOT EDIT)
                    │
src/app.ts                                  sidebar, hash router, operation forms, state panel
```

One operation flows through the shell like this:

```
input box → parseParam(descriptor, raw) → method.invoke(instance, args)
          → formatResult(value, instance, hint) → result box
          → visualizer.render(host, instance, ctx) → state panel
```

- The **factory runs once** per structure id per browser session. Navigation preserves the
  live instance; **Reset state** calls `factory.reset` (or `create` again).
- Errors from `invoke` are caught and shown in the result box. The page never breaks.
- Any method with `returnsInstance: true` gets a **Use as live instance** button after it runs.

---

## 3. File map

```
demo/
  index.html                     shell markup (sidebar / topbar / main)
  vite.config.ts                 @ds alias -> ../src, fs.allow repo root, base "./"
  tsconfig.json                  strict, Bundler resolution, DOM lib
  package.json                   scripts + devDeps (vite, typescript, @types/node)
  scripts/
    smoke.ts                     Node smoke test for the reference adapter
    register.mjs, ds-hooks.mjs   maps @ds/* for Node's native type stripping
  src/
    main.ts                      imports styles, starts the app
    app.ts                       routing, sidebar, forms, results, state, API reference
    styles/index.css             all app + visualization CSS, dark theme, responsive
    registry/
      types.ts                   THE CONTRACT (interfaces + arg helpers)
      modules.ts                 phase/module catalog, expected counts, workstreams
    structures/
      index.ts                   group aggregation + duplicate-id guard (DO NOT EDIT)
      lists/ trees/ graphs/ ...  38 group directories (each has index.ts)
    ui/
      dom.ts                     byId, badge, panel, hashString, debounce
      format.ts                  parseParam + type-aware formatResult/preview
    viz/
      theme.ts                   colors/fonts (SVG); keep CSS --viz-* in sync
      svg.ts                     SVG/DOM element helpers, markers, empty states
      animate.ts                 previous-position cache + rAF interpolation
      tree.ts                    SVG tree layout + extractors (binary/general/heap/ordered)
      graph.ts                   SVG force/layered/circle graph + Graph-contract extractor
      sequence.ts                cell strip + pointers (arrays, lists, deques, stacks)
      bars.ts                    vertical bars (heaps, histograms)
      grid.ts                    table/grid (buckets, bitsets, matrices, suffix arrays)
      linked.ts                  node-and-arrow chain (linked lists)
      text.ts                    monospace panel (serialized output, search hits)
      legend.ts                  legend row
      index.ts                   public re-exports
```

---

## 4. Ownership map

| Stream | Modules (files owned) | Target | To build |
| --- | --- | --- | --- |
| **W0** (done) | `registry/`, `viz/`, `ui/`, `styles/`, `app.ts`, `main.ts`, `structures/index.ts`, `structures/lists/array-list.ts` | 1 | 0 |
| **W1** (done) | `lists/` (15 remaining; keep `array-list.ts`), `trees/` (4), `graphs/` (4) | 23 | 0 |
| **W2** (done) | `hash-tables/` (13), `sets/` (12) | 25 | 0 |
| **W3** (done) | `heaps/` (11), `leftist-trees/` (3), `skew-heaps/` (2) | 16 | 0 |
| **W4** (done) | `depq/` (7), `mwpl-trees/` (4) | 11 | 0 |
| **W5** (done) | `balanced-trees/` (3), `splay-trees/` (2), `randomized/` (4), `finger-search-trees/` (2) | 11 | 0 |
| **W6** (done) | `b-trees/` (4), `tries/` (6), `suffix/` (3) | 13 | 0 |
| **W7** (done) | `spatial/` (7: kd-tree, range-tree, vantage-point, metric, ball, cover, spatial hash) | 7 | 0 |
| **W8** (done) | `pslg/` (2), `interval-trees/` (10), `quadtrees/` (4), `bsp/` (1), `r-trees/` (6), `approximate/` (4) | 27 | 0 |
| **W9** (done) | `cache-oblivious/` (5), `cuttings/` (3), `distance-oracles/` (2), `dynamic-graphs/` (7), `dynamic-trees/` (3), `external-memory/` (5), `integer-keys/` (5), `kinetic/` (4), `online-dictionaries/` (2), `persistent/` (6), `pq-trees/` (2), `spatiotemporal/` (4), `string-search/` (8), `succinct/` (6), plus the fourth `suffix/` structure (`fm-index`) | 63 | 0 |
| **Total** | 38 modules | **197** | **0** |

W9 is the largest batch (the 14 Phase 7 modules plus the FM-index). W1 carried all of Phase 1
alongside the reference adapter. Targets sum to 197: W0's reference is counted once, inside W1's
23 remaining, and W9's 63 includes the +1 for `suffix`'s FM-index (14 modules × their targets = 62,
plus 1).

**Each adapter is one file + one registry line.** Do not edit another workstream's directory,
the shell, the registry contract, or shared `viz/`. If a renderer is genuinely missing
something, compose existing primitives inside your own module directory or raise it with the
manager.

---

## 5. The adapter contract

A `StructureDefinition<I>` (see `registry/types.ts`) has:

| Field | Required | Purpose |
| --- | --- | --- |
| `meta` | yes | id, name, module, phase, family, summary, useCases, complexity, caveats, tags, state mode |
| `factory` | yes | `create(ctx) => I`, optional `reset(instance, ctx)`, `initialState` line |
| `methods` | yes | every public instance method the UI can invoke |
| `statics` | no | `build` / `from` / `deserialize` style entry points |
| `visualizer` | yes | `render(host, instance, ctx)`, optional `view`, `note`, `dispose` |
| `deriveState` | no | extra label/value rows for the State panel (height, load factor, bucket count…) |

### 5.1 Metadata rules

- `id`: lowercase kebab-case, globally unique, stable (it is the URL slug). The registry throws
  on duplicates, bad slugs, or `meta.module` mismatches.
- `summary`: 1–2 sentences, what it is.
- `useCases`: **3–6 real sentences** about when/why to choose it, including the trade-off with
  its nearest alternative. Not a rehash of `summary`.
- `complexity`: per-operation rows where meaningful (`{ operation, bound, note? }`).
- `caveats`: sharp edges, rendered as a warning callout.
- `state`: `"auto"` (default) shows `size/isEmpty/toArray/serialize/validate` when present;
  `"plain"` hides that block for non-containers; `"index"` is for immutable indexes.

### 5.2 Factory rules

- Deterministic. Randomized structures must receive `{ rng: ctx.seed }` (an integer seed) so
  every reload produces the same demo.
- No module-level mutable state shared between structures.
- `initialState` should tell the user what they are looking at.
- Do not build an instance that is already consumed or invalid.

### 5.3 Method rules

- One descriptor per **public instance method**. Include `[Symbol.iterator]()` if it is part of
  the public surface; use that exact display name.
- `invoke(instance, args)` receives **positional** args in `params` order. Optional inputs left
  blank arrive as `undefined`. Use `arg(args, i, "name")` / `optArg(args, i)`.
- Params must mirror the real signature, including rest params. For `splice(start, deleteCount,
  ...items)`, use three inputs and spread the parsed JSON array in `invoke`.
- Set `mutates: true` for mutations, `returnsInstance: true` when the return value is a fresh
  structure ("Use as live instance" button), `resultKind` for formatting.
- Mark async or callback-only methods `runnable: false` plus a `note` — never wrap them in a
  fake synchronous result.
- All errors are allowed to propagate: the shell displays `Name: message`.

```ts
{
  name: "push",
  signature: "push(value: T): void",
  doc: "Append a value at the back in amortized O(1).",
  params: [{ name: "value", type: "T", required: true, kind: "value" }],
  invoke: (list, args) => list.push(arg(args, 0, "value")),
  resultKind: "void",
  mutates: true,
}
```

### 5.4 Parameter kinds

| kind | UI | Parsing |
| --- | --- | --- |
| `string` | text | raw string, may be empty |
| `number` | text (`inputmode=numeric`) | `Number`, finite |
| `integer` | text | `Number`, integer |
| `boolean` | checkbox | `true` / omitted |
| `json` | text | `JSON.parse`; invalid JSON is an error |
| `value` | text | `JSON.parse`, falling back to the raw string (generic `T`) |
| `enum` | select | choice `value` string → optional `parse(raw)` |

Use `default` and `placeholder` for hints (`default: "0"` is display-only), and `description`
for the tooltip / focus hint. Set `parse` for enum choices that map to numbers, comparators,
booleans, etc.

### 5.5 Result kinds

`auto` inspects the value; `void`, `scalar`, `string`, `number`, `boolean`, `list`, `map`,
`set`, `entries`, `json`, `iterator`, `this`, `custom` force a presentation. Iterators are
drained up to 60 items. Returned containers display as `<structure name> [values]`.

### 5.6 Visualization rules

- `render` must draw the **current** state and be idempotent. The shell calls it after every
  operation, on selection, and after reset.
- Handle empty state (renderers do this for you).
- If the structure exposes no nodes, **say so** in `visualizer.note` and use an ordered/logical
  view. Never present an invented shape as the real one.
- `view` is a short label ("Array strip", "Logical tree view").
- Use the shared renderers; they handle sizing, scrolling, animation and empty states.
- `dispose` is optional (the shell calls it on navigation).

### 5.7 Derived state

Use `deriveState(instance)` for metrics that are not part of the generic Container block:
tree `height`, bucket count / load factor, probe counts, codeword lengths, finger position.
Return `{ label, value, hint? }` with string values.

---

## 6. Add a structure — checklist

1. **Read the class** in `../src/<module>/` (constructor, public methods, docs, complexity).
2. **Copy the shape** of [`src/structures/lists/array-list.ts`](src/structures/lists/array-list.ts).
3. Fill `meta`: unique kebab id, correct module/phase, real use-case paragraph, complexity rows,
   caveats, tags.
4. Write the `factory` with deterministic seed and an `initialState` line.
5. Register **every public instance method** with exact params, `invoke`, `resultKind`, and
   `mutates`/`returnsInstance` flags. Add `statics` for build/from/deserialize APIs.
6. Write the `visualizer.render` using the toolkit; set `view`, `note` (if logical), optionally
   `dispose`.
7. Add `deriveState` for non-obvious metrics.
8. **Register**: import the definition in your module's `index.ts` and add it to `structures`
   (one line). Keep the group's module/phase/title/blurb/owner unchanged.
9. `npm run typecheck && npm run smoke && npm run build`.
10. Open the page, run a few operations, check empty state + reset + a second structure.

Snippet for the group index:

```ts
import { group as existing } from ...
import { myStructure } from "./my-structure.ts";

export const group: StructureGroup = {
  module: "trees",
  phase: 1,
  title: "Trees",
  blurb: "...",
  owner: "W1",
  structures: [/* existing, */ myStructure],
};
```

---

## 7. Visualization guide

| Structures | Renderer | Extraction |
| --- | --- | --- |
| Arrays, lists, deques, queues, stacks | `renderSequence` | `toArray()` → `cellsFromValues` |
| Linked lists | `renderLinked` | walk `head`/`next` if exposed, else ordered entries + note |
| Binary trees / BSTs / threaded trees | `renderTree` | `treeFromBinaryRoot(tree.root)` |
| General trees | `renderTree` | `treeFromGeneralRoot(tree.root, n => tree.children(n))` |
| Binary heaps (array-backed) | `renderTree` / `renderBars` | `treeFromHeapArray(heap.toArray())` |
| No-node ordered maps/trees | `renderTree` | `treeFromOrdered(entries)` + note |
| Graphs | `renderGraph` | `graphFromGraphLike(graph)`; highlight from algorithm results |
| Hash buckets, bitsets, matrices, suffix arrays, code tables | `renderGrid` | build rows of strings/numbers |
| Histograms, d-ary heaps | `renderBars` | values + labels |
| Serialized output, search hits, mixed text | `renderText` | your own formatting |

Guidelines:

- Highlight through the spec flags (`highlight`, `tone`, `badge`); do not restyle internals.
- `renderTree` supports `{ value, children }` specs with `key` for stable movement. Extractor
  results give you `{ spec, count, truncated }` — mention truncation in a caption or note.
- Graph layouts: `"force"` (default, seeded and stable across renders), `"layered"` for DAGs,
  `"circle"` for dense/complete graphs. Pass `directed` when the graph is directed.
- Sequence pointers: `pointers: [{ index, label: "head" }]`; tone `accent|hot|good`.
- Cap large views (`maxCells`, `maxNodes`, `maxRows`) and say what is hidden.
- CSS classes and `--viz-*` tokens live in `src/styles/index.css`.
- `legend.ts` is available when colors/shapes need explaining.

---

## 8. Traps (verified in source — read before writing adapters)

1. **`PerfectHashing` has a private constructor.** Use `PerfectHashing.build(entries, options)`
   in the factory (and expose a static if the options matter).
2. **`CSR` has no public constructor and is immutable.** Use `CSR.from(graph)`; `addVertex` /
   `addEdge` throw.
3. **Bloom/cuckoo filters are not Containers.** `BloomFilter`, `PartitionedBloomFilter`,
   `CountingBloomFilter`, `ScalableBloomFilter`, `CuckooFilter` have no `toArray()` and no
   iterator; show membership probes, `size`, false-positive rate, and bit/counter state only if
   the class exposes it.
4. **Meldable structures consume their argument.** `merge()` on heaps/trees, plus `join()` /
   `split()` on leftist trees, transfer ownership; the consumed object throws `ConsumedError`
   afterwards. Never reuse a merged-away instance in the UI; rebuild it or swap the live instance.
   `ArrayList.merge` is the opposite: it copies.
5. **Most structures expose no nodes.** Only `BinaryTree`, `BinarySearchTree`, `GeneralTree`,
   `ThreadedBinaryTree` (`root`), `SplayTree` (raw `root: unknown`) and `SkipList` (`level`)
   expose structure. AVL/RB/weight-balanced/Treap/RandomizedBST/B-trees/tries/finger trees expose
   only ordered content, `height`, `serialize()`. Use the logical views and label them.
6. **Constructor shapes differ.** Ordered maps take `(compare)` first; randomized structures take
   `{ rng: integerSeed }` second; B-trees accept either a comparator or `{ order, compare }`.
7. **Container contract:** `size`, `isEmpty()`, `clear()`, `toArray()`, `[Symbol.iterator]()`,
   `validate()`, `serialize()`, usually static `deserialize`.
8. **Heap surface:** `push/pop/peek/merge/build/height`. `FibonacciHeap.push` and
   `PairingHeap.push` return a `HeapHandle` required by `decreaseKey` — keep handles in a
   module-level map keyed by instance.
9. **DEPQ surface:** `push/popMin/popMax/peekMin/peekMax/getMin/getMax` — not `peek`/`pop`.
10. **Trie surface:** `set/get/has/delete/keys(prefix)/values(prefix)/entries(prefix)/`
    `longestPrefix/startsWith`. `AhoCorasick` is separate: `add(pattern, value)` → `build()` →
    `search(text) => {start,end,value}[]`.
11. **Suffix structures are built from one immutable text:** `SuffixArray(text, options)`,
    `SuffixTree(text, options)`, `LCPArray(text, options)`. Empty patterns throw `RangeError` —
    let it surface in the result panel.
12. **`undefined` is reserved.** `ArrayList.push(undefined)`, `set`, `insert` throw TypeError.
13. **Iterators are snapshots** and throw `ConcurrentModificationError` if the container is
    mutated mid-iteration.
14. **Graph edges are shared by reference** in undirected representations; `edges()` dedupes.
    `CSR` is read-only. Algorithms take `(graph, options)` and return plain results.
15. **Async B-trees** (`AsyncBTree`, `PromiseBTree`) return promises: mark methods
    `runnable: false`.
16. **Do not rely on `constructor.name`.** Production builds minify class names. The shell labels
    returned instances from `meta.name`.
17. **Phases 6 and 7 are in scope and fully built.** The registry accepts the `spatial`, `pslg`,
    `interval-trees`, `quadtrees`, `bsp`, `r-trees` and `approximate` modules plus the fourteen
    Phase 7 modules, and their manifests are at target. Geometry adapters fix `dimensions: 2` so
    the SVG view is meaningful, read the live private `root`/`_root` for the real partition, and
    use the shared helpers in `structures/spatial/spatial-viz.ts` and
    `structures/spatial/shared.ts` rather than duplicating point parsing or drawing code.

---

## 9. Acceptance criteria (per structure)

- [ ] `meta.id` unique, kebab-case, correct `module`/`phase`; summary 1–2 sentences.
- [ ] `meta.useCases` is a real 3–6 sentence paragraph, not a description restatement.
- [ ] `complexity` covers the meaningful operations; `caveats` list sharp edges.
- [ ] **Every public instance method** is registered (including iterator if public).
- [ ] Params match the signature; optional params are marked; rest params are spread.
- [ ] Each method runs against the seeded instance and returns a sensible, formatted result.
- [ ] Static/factory-only APIs are exposed in `statics`.
- [ ] Visualization draws the seeded state, handles empty state, and updates after every op.
- [ ] `visualizer.note` states it when the drawing is reconstructed from ordered entries.
- [ ] `deriveState` includes non-obvious metrics (height, load factor, probes, …).
- [ ] Reset recreates a clean instance.
- [ ] `npm run typecheck`, `npm run smoke`, `npm run build` pass.
- [ ] Only files under your workstream's owned paths changed.

## 10. Module definition of done

- `structures.length === expected` (sidebar shows `n/n`, no "queued").
- Every structure page loads, runs its methods, resets, and shows a live visualization.
- Spot-check in `npm run dev` at desktop and ≤980px widths.
- No console errors; no broken layout with long values/keys.

---

## 11. Shell behavior worth knowing

- URL format: `#/<module>/<structure-id>` (e.g. `#/lists/array-list`). `#/<module>` opens its
  first structure, or the "not built yet" page when the module is empty.
- Instances persist per structure id for the session. A destructive operation can leave one
  consumed; **Reset state** is always available.
- Empty required numeric/JSON/value inputs show `name is required`; empty optional inputs become
  `undefined`; empty `string` inputs are allowed.
- `value` params try JSON and fall back to a plain string; `json` params are strict.
- Large results are truncated with a "truncated" badge; state previews are capped separately.
