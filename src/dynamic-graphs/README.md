# dynamic-graphs — fully dynamic connectivity, MSF, and shortest paths

Dynamic undirected graphs from Part 29. Edges are inserted and deleted while
connectivity, a minimum spanning forest, and shortest-path distances stay
available without rebuilding the whole graph. The structures build on the
Part 24 union-find and the Part 25 Euler-tour/link-cut forests. The module
ships:

- `IncrementalConnectivity` — union-find connectivity for insert-only graphs.
- `DecrementalForestConnectivity` — delete-only connectivity over a spanning
  Euler-tour forest.
- `DynamicConnectivity` — fully dynamic connectivity over the same forest.
- `DynamicMSF` — fully dynamic minimum spanning forest over a link-cut forest.
- `FredericksonMSF` — the alternate MSF surface; it shares the link-cut core.
- `IncrementalSSSP` — insert-only all-pairs shortest paths.
- `DynamicAPSP` — fully dynamic all-pairs shortest paths with a deferred
  rebuild.

Dynamic graphs are not `Container`s: like Part 3 they expose `order`, `size`,
`vertices()`, `edges()`, and `validate()` directly. Every graph is an
undirected multigraph. `addEdge` creates missing endpoints, ignores
self-loops, and keeps parallel edges; `removeEdge` removes the most recently
inserted live edge between its endpoints.

## Contract

```ts
import type { Edge, Vertex } from 'ds-app/graphs';

interface DynamicGraph {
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

interface DynamicConnectivity extends DynamicGraph {
  readonly componentCount: number;
  connected(u: Vertex, v: Vertex): boolean;
  componentSize(v: Vertex): number;
}

interface DynamicMSF extends DynamicGraph {
  readonly weight: number;
  forestEdges(): IterableIterator<Edge>;
  inForest(u: Vertex, v: Vertex): boolean;
}

interface DynamicShortestPaths extends DynamicGraph {
  distance(u: Vertex, v: Vertex): number;
  path(u: Vertex, v: Vertex): Vertex[];
}

interface DynamicGraphSeed {
  vertices?: Iterable<Vertex>;
  edges?: Iterable<
    readonly [Vertex, Vertex] | readonly [Vertex, Vertex, number]
  >;
}
```

Every constructor accepts an optional `DynamicGraphSeed`; the two connectivity
structures bulked from a seed behave exactly like one built with `addEdge` and
`addVertex` calls. `weight` defaults to `1` and must be a finite number.

```js
new DynamicConnectivity();
new DynamicConnectivity({ vertices: ['a', 'b'], edges: [['a', 'b', 3]] });
new DynamicMSF({ edges: [[0, 1, 4], [1, 2, 1], [0, 2, 2]] });
new IncrementalSSSP();
```

### Semantics

- `addVertex` returns `true` only when the vertex was absent. `addEdge` returns
  `true` for every accepted edge, including a parallel edge, and `false` for a
  self-loop. `removeEdge` returns `false` when no live edge matches.
- `IncrementalConnectivity` and `IncrementalSSSP` throw `UnsupportedError` on
  `removeEdge`.
- `DecrementalForestConnectivity` accepts `addEdge` while the graph is being
  built; the first `removeEdge` (or an explicit `seal()`) permanently switches
  it to delete-only mode, after which `addEdge` throws `UnsupportedError`.
  `sealed` reports the phase.
- `connected`, `componentSize`, `distance`, and `path` throw `RangeError` for
  an unknown endpoint. `distance` is `Infinity` for unreachable pairs;
  `path(v, v)` is `[v]` and an unreachable pair has the empty path.
- Shortest-path structures require non-negative weights and throw `TypeError`
  for a negative one. Zero-weight edges are allowed.
- `forestEdges()` and `edges()` return eager snapshots; `forestEdges()` is
  sorted by edge insertion id.
- `validate()` is read-only. It never repairs state; it returns `true` or a
  describing string.

## Implementations and complexity

Definitions: `n` vertices, `m` live edges, `alpha` inverse Ackermann, `s` the
smaller side of a cut, `e_s` its incident edges, and `delta` the number of
improved distances during one shortest-path insertion. Dynamic tree operations
are amortized because the Part 25 forests use splay-based preferred paths.

| Structure | Add edge | Remove edge | Query | Space |
|-----------|----------|-------------|-------|-------|
| `IncrementalConnectivity` | O(alpha(n)) | — | O(alpha(n)) | O(n) |
| `DecrementalForestConnectivity` | build only | O(log n + s + e_s) | `connected`/`componentSize` O(log n) | O(n) |
| `DynamicConnectivity` | O(log n) | O(log n + s + e_s) | `connected`/`componentSize` O(log n) | O(n) |
| `DynamicMSF` / `FredericksonMSF` | O(log n) plus path maximum | O(log n + s + e_s) | `weight`/`inForest` O(1)/O(deg) | O(n) |
| `IncrementalSSSP` | O(n + delta log delta) | — | O(1) after propagation | O(n^2) |
| `DynamicAPSP` | O(1) invalidation | O(1) invalidation | O(1) after rebuild; first query O(n(m+n) log n) | O(n^2) |

Notes:

- **Connectivity:** the maintained spanning forest is stored in an Euler-tour
  tree. An insertion that joins two components becomes a forest edge. Deleting
  a non-forest edge is O(1) expected. Deleting a forest edge cuts the Euler-tour tree
  and scans the smaller resulting side for a crossing edge; if one exists it
  becomes the replacement forest edge, otherwise the component splits.
- **MSF:** each forest edge is represented by an auxiliary link-cut node whose
  value is its weight. A path aggregate returns the heaviest edge, so an
  insertion that closes a cycle replaces the heaviest edge when the new edge is
  lighter. A tree-edge deletion scans the smaller side for the lightest crossing
  edge. A second Euler-tour tree tracks component sizes without mixing them
  into the weight aggregate.
- **Incremental SSSP:** distances start from a Dijkstra table built by the
  first query. An insertion only lowers distances, so the affected rows are
  re-relaxed from the inserted endpoints with a decrease-only heap; cost is
  proportional to the vertices whose distance changes (and their incident
  edges), not to the whole graph. A new endpoint extends the table in O(n)
  instead of retiring it.
- **Dynamic APSP:** a deletion can raise distances, so updates retire the
  table and the next query rebuilds every row by Dijkstra. Query-heavy
  workloads amortize the rebuild across all updates since the last query.
- The `FredericksonMSF` name is the Part 29 alternate MSF surface; this
  implementation shares the link-cut forest and therefore the row above rather
  than a topology-tree bound.

## Validation details

`validate()` checks the base multigraph first: vertex, incidence, and
endpoint-pair registries, live-edge symmetries, active counts, and stale
incidence or pair entries. Then each structure checks its own invariants:

- `IncrementalConnectivity` rebuilds a union-find and compares the component
  count and every component size.
- `DecrementalForestConnectivity` and `DynamicConnectivity` run the Euler-tour
  forest's own validation, verify that the maintained edges are live and are
  exactly the edges of the Euler-tour forest, check the forest edge count
  `n - componentCount`, and compare every component membership and size with
  a from-scratch union-find.
- `DynamicMSF` validates the link-cut forest and the auxiliary size forest,
  checks that forest edges are live, acyclic, linked in both forests with
  current edge-node values, and span every component of the graph, and
  compares the maintained weight with a from-scratch Kruskal reference.
  Weights are summed exactly (a floating-point expansion), so `weight` never
  drifts across insert/delete cycles and the comparisons are bit-exact.
- `IncrementalSSSP` and `DynamicAPSP` rebuild all rows (without caching the
  rebuild, so a retired table stays retired) and compare every
  distance, then verify that every reconstructed path has the correct
  endpoints and achieves its distance.

## Example

```js
import {
  DynamicConnectivity,
  DynamicMSF,
  DynamicAPSP,
} from 'ds-app/dynamic-graphs';

const graph = new DynamicConnectivity();
graph.addEdge('a', 'b');
graph.addEdge('b', 'c');
graph.addEdge('a', 'c');
graph.removeEdge('a', 'b');
graph.connected('a', 'b');   // true, via c
graph.removeEdge('b', 'c');
graph.connected('a', 'b');   // false
graph.validate();            // true

const msf = new DynamicMSF();
msf.addEdge(0, 1, 4);
msf.addEdge(1, 2, 1);
msf.addEdge(0, 2, 2);
msf.weight;                  // 3
msf.inForest(0, 2);          // true
msf.inForest(0, 1);          // false

const paths = new DynamicAPSP();
paths.addEdge('s', 'a', 2);
paths.addEdge('a', 't', 3);
paths.addEdge('s', 't', 9);
paths.distance('s', 't');    // 5
paths.path('s', 't');        // ['s', 'a', 't']
paths.removeEdge('a', 't');
paths.distance('s', 't');    // 9
paths.validate();            // true
```

## Testing and benchmarks

`tests/unit/dynamic-graphs.test.ts` differential-tests connectivity, component
sizes, MSF weight, and all-pairs distances against rebuilt reference models
after every update on randomized graphs, including parallel edges, zero
weights, disconnected components, replacement-edge searches, and the
delete-only sealing rule. It also checks the documented exceptions and the
validation surface.

Run `npm run benchmark:phase7-dynamic-graphs` for insert, delete, query,
forest, shortest-path, validation, and deferred-rebuild measurements.
