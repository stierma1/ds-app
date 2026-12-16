# applications/web-graph — the web as a dynamic directed graph

A stateful dynamic web-graph solver. Pages are keyed by URL strings or numeric IDs, links are
directed hyperlinks, and the graph maintains compressed adjacency plus an uncompressed update
delta. It answers adjacency queries, reachability, SCC/bow-tie decompositions, PageRank, and HITS,
and delegates dynamic connectivity to `dynamic-graphs`.

```js
import { WebGraph, pageRank, hits, CrawlFrontier } from 'ds-app/applications/web-graph';

const graph = WebGraph.fromEdgeList(
  [
    ['https://a.example', 'https://b.example'],
    ['https://b.example', 'https://a.example'],
    ['https://b.example', 'https://c.example'],
  ],
  { order: 'url' },
);
graph.bitsPerEdge();                    // compressed base bits per link
const ranks = pageRank(graph, { damping: 0.85, tolerance: 1e-9 });
graph.addEdge('https://c.example', 'https://a.example'); // buffered in the delta
const ranks2 = pageRank(graph, { warmStart: ranks });
graph.reachable('https://c.example', 'https://a.example'); // true
graph.flush();                          // merge delta into the Elias-Fano base
```

## Contract

`WebGraph` implements `Container<PageId>` where the stored elements are **pages**:

```ts
type PageId = string | number; // non-empty string or safe integer

interface WebGraphOptions {
  order?: 'insertion' | 'url' | 'sorted'; // dense numbering, default 'insertion'
  pages?: Iterable<PageId>;               // isolated pages
  deltaLimit?: number;                    // auto-merge threshold, default 4096
  autoMerge?: boolean;                    // default true
}

type WebGraphEdgeInput =
  | readonly [PageId, PageId]
  | { readonly from: PageId; readonly to: PageId };
```

| Member | Semantics |
|--------|-----------|
| `size`, `pageCount`, `order` | Page count, page count, and the dense-numbering policy (`order` is the option name; `pageCount` is the count). |
| `edgeCount` | Logical directed link count including pending delta updates. |
| `addPage(page)` / `addVertex(page)` | Registers a page; returns whether it was new. |
| `hasPage`, `hasVertex`, `indexOf`, `pageAt` | Membership and dense-number access (`pageAt` returns `undefined` outside range). |
| `addEdge(from, to)` / `deleteEdge(from, to)` / `removeEdge` | Buffers a link insertion/deletion; endpoints are auto-created on insertion. Returns whether the logical graph changed. |
| `hasEdge(from, to)` | Membership across base and delta, O(log(n/deg)) expected. |
| `successors(page)` / `neighbors(page)` | Sorted snapshot iterator of outgoing pages. |
| `outDegree(page)` | Logical out-degree. |
| `edges()` | Snapshot iterator of `[from, to]` pairs in dense order. |
| `pages()` / `toArray()` / `[Symbol.iterator]()` | Pages in dense order; iteration is fail-fast. |
| `bitsPerEdge()`, `baseBitSize`, `deltaSize` | Compression ratio, raw Elias-Fano bits, and pending delta entries. |
| `flush()` / `compact()` | Merge the delta into a fresh compressed base. |
| `stronglyConnectedComponents()` | Iterative Tarjan SCC, reverse-topological order. |
| `reachable(from, to)` | SCC condensation + topological-interval labeling with bounded fallback search. |
| `bfs(start)` / `dfs(start)` | Iterative traversals directly over compressed successor streams. |
| `bowTie()` / `bowTie(graph)` | Core, IN, OUT, tubes, and tendrils decomposition. |
| `pageRank(options?)` / `pageRank(graph, options?)` | Power iteration with dangling redistribution and warm starts. |
| `hits(options?)` / `hits(graph, options?)` | HITS hub/authority iteration; optional seed-focused subgraph. |
| `connected(a, b)`, `componentCount`, `componentSize(page)` | Undirected connectivity delegated to Part 29 `DynamicConnectivity`. |
| `crawl(options?)` | Creates a `CrawlFrontier` using `BloomFilter` + `BinaryHeap`. |
| `validate()`, `serialize()`, `WebGraph.deserialize(json, options?)` | Common container surface. Serialization writes the current logical graph and preserves dense page order unless overridden. |

`WebGraphSolver` and `DynamicWebGraphSolver` are aliases for `WebGraph`.
`pageRank` / `hits` / `bowTie` are standalone wrappers around the solver methods.

## Numbering, base, and delta

Pages get dense internal numbers in `0..n-1`. `order: "url"` sorts URL strings lexicographically
before numbering so nearby URLs have nearby dense numbers; pages added later are appended.
`"sorted"` orders numbers first and strings lexicographically; `"insertion"` keeps first-seen order.

The **compressed base** stores each page's sorted successor list as a Part 26
`EliasFanoSequence` over the dense page universe. Per sequence, space is about
`2 + log(n/deg)` bits per successor plus a constant per-list directory/word rounding overhead;
`bitsPerEdge()` reports the real measured ratio including that overhead. Random access within a list
is O(1), membership probes via `lowerBound` are O(log(n/deg)), and streaming a row is O(deg).

The **delta** holds buffered changes in two directed Part 3 `AdjacencyList`s (additions and
deletions). Adding or deleting a link updates the delta in O(1) expected after the base probe, and
`deltaSize` counts entries. `flush()` rebuilds every Elias-Fano row from the merged stream in
O(n + m + d); with `autoMerge: true` it runs automatically once `deltaSize >= deltaLimit`.
Reads transparently merge sorted base rows with sorted delta rows, skipping deleted base targets.

Deleting a base edge and re-adding it removes the pending deletion instead of creating a duplicate,
and deleting a pending addition cancels it. The container's live iterators throw
`ConcurrentModificationError` after any mutation.

## Solver performance

`n` pages, `m` links, `d` pending delta entries, `C` SCCs, `E_c` condensation edges, `q` queued
crawl pages, `s` active HITS pages, `m_s` links in the active HITS subgraph.

| Operation | Time | Space / notes |
|-----------|------|---------------|
| `addEdge` / `deleteEdge` | O(log(n/deg)) expected base probe + O(1) delta write + O(log n) dynamic-connectivity update | May trigger an amortized O(n + m + d) `flush()` |
| `hasEdge` | O(log(n/deg)) expected | Checks delta before base |
| `successors` / successor stream | O(deg + d_v log d_v) | O(1) memory in the streaming callback path; sorted output |
| `outDegree` | O(1) | Base sequence length ± delta rows |
| `flush` | O(n + m + d) | Rebuilds base sequences and clears delta |
| `bitsPerEdge` | O(1) | Compressed base bits / base links |
| `bfs` / `dfs` | O(V_reached + E_reached) | Iterative; no recursion stack overflow |
| SCC / condensation | O(n + m) first call, cached; O(n) to map pages on later calls | Cache invalidated in O(1) by any mutation |
| `reachable` | O(1) for same SCC, topological rejection, or DFS-interval containment; bounded BFS O(C + E_c) worst case | First call also builds the cached condensation |
| `bowTie` | O(n + m) | Includes condensation build if not cached |
| PageRank | O(n + m) per iteration, O(n) dense vectors | Cold start usually 50–100 iterations; warm start after small updates needs fewer |
| HITS | O(s + m_s) per iteration, O(n) result vectors | Cold-start active subgraph or seeds + in/out neighbors |
| `connected` | O(log n) amortized | Delegated to `DynamicConnectivity` over the underlying undirected links |
| `componentSize` | O(log n) amortized | Same delegated forest |
| `validate` | O(n + m + d) | Checks base, delta, counts, and delegated connectivity |

Derived caches (`Condensation`, `ReachabilityIndex`, latest PageRank/HITS results) are cleared on
every page/link mutation. `flush()` does not invalidate them because it does not change the logical
graph. The dynamic connectivity structure is updated incrementally on every accepted add/delete;
self-loops are ignored there because they do not affect undirected connectivity.

## Algorithms

- **SCC and reachability.** Iterative Tarjan runs directly over the compressed successor iterators.
  Components are emitted sink-first; the condensation's topological rank and DFS intervals make
  most reachability queries O(1) (same SCC, impossible direction, or nested DFS interval). Ambiguous
  pairs run a BFS restricted to the topological slice between the endpoints using a reused mark
  array.
- **BFS/DFS.** Iterative directed traversals over the compressed streams; the delta is folded into
  the row iterator.
- **PageRank.** `r ← (1 − α)/n + α·Mᵀr` with damping `α`, dangling mass redistributed uniformly, and
  an L1 residual stopping test. Each iteration streams successors into two dense vectors. Warm
  starts accept a previous `PageRankResult`, an array of ranks, or a `Map<PageId, number>`.
- **HITS.** Alternates `a = Aᵀh`, `h = Aa`, normalizing each vector in L2 and testing the L1 change
  of both. With `seeds`, the active subgraph is the seeds plus their out-neighbors and in-neighbors
  (disable with `expand: false`); default is the whole graph.
- **Bow tie.** The largest SCC is the core; condensation reachability classifies IN (reaches core),
  OUT (reachable from core), tubes (reachable from IN and can reach OUT without traversing the core),
  and tendrils (everything else, including disconnected components).
- **Crawl.** `CrawlFrontier` records visited page tokens in a Bloom filter (`markVisited`,
  `isVisited`) and keeps queued pages in a min-heap over inverted rank keys (`enqueue`, `peek`,
  `next`, `expand`). The heap pops the highest-ranked page, ties by insertion order. Scores default
  to the graph's latest PageRank result or a fresh solve, or a supplied result/`Map`. Because the
  Bloom filter is approximate, a false positive can skip a URL; false negatives cannot occur.

## Validation

`validate()` verifies page numbering and index agreement, every Elias-Fano sequence, base/delta
disjointness (no pending addition duplicates a base edge, every pending deletion is a base edge),
logical edge counts, and the delegated connectivity invariants. Malformed serialized payloads throw
`TypeError`; invalid options or page IDs throw `TypeError` / `RangeError`.

## Testing and benchmarks

- `tests/unit/web-graph.test.ts` differential-tests compressed adjacency against a reference model
  through hundreds of add/delete/flush steps, checks PageRank and HITS against dense reference
  implementations, checks reachability/SCC/BFS/DFS/traversals against naive searches, exercises
  bow-tie categories, delegated connectivity, the crawl frontier, serialization round trips, and
  invalid input.
- `npm run benchmark:web-graph` builds a clustered 12,000-page graph by default and reports bits per
  edge, successor-scan throughput, SCC/bow-tie/reachability timings, PageRank iterations, HITS time,
  delta update throughput, and merge time. Pass `pages linksPerPage` to resize.
