# Part 29 — Dynamic Graphs

**Module:** `ds-app/dynamic-graphs` · **Source:** `src/dynamic-graphs/` · **Status:** done

## Scope

Undirected multigraphs whose edge set changes while connectivity, minimum
spanning forest, and shortest-path queries stay available. Incremental
(insert-only), decremental (delete-only), and fully dynamic variants are
provided; they build on the Part 3 graph vocabulary, the Part 24 union-find,
and the Part 25 Euler-tour and link-cut forests.

## Common API

```ts
import type { Edge, Vertex } from 'ds-app/graphs';

export interface DynamicGraph {
  readonly order: number;
  readonly size: number;
  addVertex(vertex: Vertex): boolean;
  hasVertex(vertex: Vertex): boolean;
  addEdge(from: Vertex, to: Vertex, weight?: number): boolean;
  removeEdge(from: Vertex, to: Vertex): boolean;
  hasEdge(from: Vertex, to: Vertex): boolean;
  vertices(): IterableIterator<Vertex>;
  edges(): IterableIterator<Edge>;
  validate(): true | string;
}

export interface DynamicConnectivity extends DynamicGraph {
  readonly componentCount: number;
  connected(u: Vertex, v: Vertex): boolean;
  componentSize(v: Vertex): number;
}

export interface DynamicMSF extends DynamicGraph {
  readonly weight: number;
  forestEdges(): IterableIterator<Edge>;
  inForest(u: Vertex, v: Vertex): boolean;
}

export interface DynamicShortestPaths extends DynamicGraph {
  distance(u: Vertex, v: Vertex): number;
  path(u: Vertex, v: Vertex): Vertex[];
}

export interface DynamicGraphSeed {
  vertices?: Iterable<Vertex>;
  edges?: Iterable<
    readonly [Vertex, Vertex] | readonly [Vertex, Vertex, number]
  >;
}
```

Dynamic graphs are not `Container`s; like Part 3 they expose `order`, `size`,
`vertices()`, `edges()`, and `validate()` directly. Every constructor accepts
an optional `DynamicGraphSeed`.

### Semantics

- Graphs in this part are undirected multigraphs. `addEdge` creates missing
  endpoints, ignores self-loops, and keeps parallel edges. `removeEdge`
  removes the most recently inserted live edge between its endpoints.
- `addVertex`/`addEdge` return `true` only when the graph changed;
  `removeEdge` returns `false` when no live edge matches.
- Incremental structures throw `UnsupportedError` on `removeEdge`.
  `DecrementalForestConnectivity` accepts edges while it is being built; the
  first `removeEdge` (or an explicit `seal()`) permanently switches it to
  delete-only mode, after which `addEdge` throws `UnsupportedError`.
- Shortest-path structures require non-negative finite weights and throw
  `TypeError` for a negative one. `distance` returns `Infinity` for unreachable
  pairs; `path(v, v)` is `[v]` and an unreachable pair has the empty path.
- `validate()` recomputes connectivity, the MSF weight, or all distances from
  scratch and returns `true` or a describing string without mutating state.

## Implementations and complexity

Definitions: `n` vertices, `m` edges, `alpha` inverse Ackermann, `s` the
smaller side of a cut, `e_s` its incident edges, and `delta` the number of
distances improved by one insertion. Dynamic-forest bounds are amortized.

| Structure | Model | `addEdge` | `removeEdge` | Query | Space |
|-----------|-------|-----------|--------------|-------|-------|
| `IncrementalConnectivity` | union-find (Part 24) | O(alpha(n)) | — | O(alpha(n)) | O(n) |
| `DecrementalForestConnectivity` | Euler-tour spanning forest (Part 25) | build only | O(log n + s + e_s) | O(log n) | O(n) |
| `DynamicConnectivity` | spanning Euler-tour forest | O(log n) | O(log n + s + e_s) | O(log n) | O(n) |
| `DynamicMSF` | link-cut forest with edge nodes | O(log n) + path max | O(log n + s + e_s) | `weight` O(1), `inForest` O(deg) | O(n) |
| `FredericksonMSF` | same link-cut core | O(log n) + path max | O(log n + s + e_s) | `weight` O(1), `inForest` O(deg) | O(n) |
| `IncrementalSSSP` | Ramalingam-Reps row relaxation | O(n + delta log delta) | — | O(1) | O(n²) |
| `DynamicAPSP` | deferred Dijkstra rebuild | O(1) invalidation | O(1) invalidation | O(1) after rebuild | O(n²) |

### Notes

- **Incremental connectivity:** a disjoint-set forest unions the endpoints of
  every insertion, so component count and sizes are maintained with path
  compression and union by rank.
- **Decremental and fully dynamic connectivity:** a spanning forest is stored
  in an Euler-tour tree. Insertions that join components become forest edges;
  deleting a non-forest edge changes nothing. Deleting a forest edge cuts the
  tour and scans the smaller resulting side for a crossing edge. A crossing
  edge becomes the replacement forest edge; if none exists the component
  splits. The complementary side is sized through the tree aggregate, so the
  scan is bounded by the smaller side rather than the whole component.
- **Dynamic MSF:** every forest edge is represented by an auxiliary link-cut
  node valued with its weight. A path aggregate gives the heaviest edge, so an
  insertion that closes a cycle replaces a heavier edge. A tree-edge deletion
  scans the smaller side for the lightest crossing edge. A second Euler-tour
  tree keeps component sizes separate from the weight aggregate.
- **Incremental SSSP:** the all-pairs table is relaxed only where distances
  drop. Each source row uses a decrease-only heap, and path reconstruction
  follows stored predecessors.
- **Dynamic APSP:** deletions can raise distances, so updates invalidate the
  table and the next query rebuilds every row by Dijkstra. Query-heavy
  workloads amortize the rebuild across all retired updates.
- The Part 3 static algorithms remain the reference for differential tests.

## Example

```js
import {
  DynamicAPSP,
  DynamicConnectivity,
  DynamicMSF,
} from 'ds-app/dynamic-graphs';

const g = new DynamicConnectivity();
g.addEdge('a', 'b');
g.addEdge('b', 'c');
g.addEdge('a', 'c');
g.removeEdge('a', 'b');
g.connected('a', 'b');   // true, via c
g.removeEdge('b', 'c');
g.connected('a', 'b');   // false
g.validate();            // true

const msf = new DynamicMSF();
msf.addEdge(0, 1, 4);
msf.addEdge(1, 2, 1);
msf.addEdge(0, 2, 2);
msf.weight;              // 3
msf.inForest(0, 2);      // true

const paths = new DynamicAPSP();
paths.addEdge('s', 'a', 2);
paths.addEdge('a', 't', 3);
paths.addEdge('s', 't', 9);
paths.distance('s', 't'); // 5
paths.path('s', 't');     // ['s', 'a', 't']
paths.removeEdge('a', 't');
paths.distance('s', 't'); // 9
```

## Conformance checklist

- Connectivity, component sizes, MSF weight, and all-pairs distances are
  differential-tested against rebuilt reference models after every update on
  randomized graphs, including parallel edges and disconnected components.
- Decremental runs delete every edge in randomized order, checks every step,
  and verifies that insertion is rejected after sealing.
- Replacement-edge search is exercised on graphs with many parallel paths.
- Shortest-path tests cover zero and positive weights, unreachable pairs, path
  reconstruction, and rejection of negative weights.
- `validate()` checks the base incidence registry, forest acyclicity and
  spanning, the maintained MSF weight against Kruskal, and every distance
  against a rebuild.
