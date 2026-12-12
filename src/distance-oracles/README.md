# distance-oracles — approximate distances and spanners

Compact structures that answer distance queries on weighted undirected graphs
with bounded multiplicative error after subquadratic preprocessing. The module
ships:

- `ThorupZwickOracle` — nested random center samples and per-vertex bunches;
  `O(k)` expected query time and `2k - 1` stretch.
- `LandmarkOracle` / `landmarkOracle` — triangle-inequality upper bounds from a
  few exact SSSP runs (no stretch guarantee).
- `buildSpanner` — greedy and Baswana-Sen `(2k - 1)`-spanners returned as edge
  lists.

An oracle is **not** a `Container`: it stores preprocessed center data, not a
collection. Every builder reads `graph.vertices()` and `graph.edges()` once and
never mutates the input.

## Contract

```ts
import type { Graph, Vertex, Edge } from 'ds-app/graphs';
import type { RandomSource } from 'ds-app/randomized';

export interface OracleOptions {
  k: number;                       // stretch parameter; stretch = 2k - 1
  rng?: RandomSource | number;
}

export interface DistanceOracle {
  readonly stretch: number;
  readonly order: number;
  readonly spaceEstimate: number;  // stored (vertex, center) pairs
  distance(u: Vertex, v: Vertex): number;
  path(u: Vertex, v: Vertex): Vertex[];
  validate(): true | string;
}

export interface SpannerOptions {
  algorithm?: 'greedy' | 'baswana-sen'; // default 'greedy'
  rng?: RandomSource | number;
}

export function buildSpanner(g: Graph, k: number, options?: SpannerOptions): Edge[];
export function landmarkOracle(g: Graph, landmarks: Vertex[]): DistanceOracle;
```

- The input graph must be undirected with finite non-negative weights; otherwise
  the constructor or builder throws `RangeError`.
- `k` must be a positive integer. `k = 1` makes `ThorupZwickOracle` exact with
  `O(n²)` space, and both spanner builders return every edge.
- Unreachable pairs return `Infinity` and an empty `path`.
- Construction is randomized (center or cluster sampling). An integer seed or a
  `RandomSource` makes it reproducible.
- `distance` returns `d'` with `d ≤ d' ≤ stretch · d`; `path` returns a walk
  whose total weight equals `d'`. For a spanner, run Part 3 Dijkstra on the
  returned edge list.
- `validate()` checks bunch bounds and, on graphs with at most 250 vertices,
  recomputes every level's nearest centers and every cluster, reporting
  missing, extra, or wrong bunch entries.
- Floating point: path sums that overflow to `Infinity` are treated as
  unreachable (as in exact Dijkstra). With weights near `Number.MAX_VALUE` a
  Thorup-Zwick estimate routed through a far center may overflow even when the
  exact distance is finite. The greedy spanner always keeps an edge whose
  endpoints are still disconnected, so overflow never drops a bridge.
- Landmarks are deduplicated; an empty landmark set answers every distinct pair
  with `Infinity`.

## Implementations and complexity

`n` vertices, `m` edges, `k` stretch parameter, `L` landmarks.

| Structure | Build | Space | `distance` | `path` | Stretch |
|-----------|-------|-------|------------|--------|---------|
| `ThorupZwickOracle` | `O(k m n^{1/k})` expected | `O(k n^{1+1/k})` expected | `O(k)` | `O(k + path length)` after a one-off Dijkstra | `2k − 1` |
| `LandmarkOracle` | `O(L (m + n log n))` | `O(L n)` | `O(L)` | one Dijkstra | upper bound only |
| `buildSpanner` (greedy) | `O(m)` Dijkstra runs | optimal-size edge list | — | — | `2k − 1` |
| `buildSpanner` (Baswana-Sen) | `O(k m)` expected | `O(k n^{1+1/k})` edges expected | — | — | `2k − 1` |

## Notes

- **Thorup-Zwick:** samples nested center sets `A_0 = V ⊇ A_1 ⊇ … ⊇ A_{k-1}`,
  with each vertex of `A_{i-1}` kept with probability `n^{-1/k}`. For every
  vertex it stores a bunch of centers that are closer than the next level's
  nearest center, plus the nearest center and distance at each level. A query
  starts at `p_0(u) = u` and walks up the levels, swapping endpoints, until the
  current center lies in the other endpoint's bunch. One center per connected
  component is forced at every level, so same-component queries always meet and
  disconnected queries return `Infinity`.
- **Bunch construction:** for every center `w ∈ A_i \ A_{i+1}` the cluster
  `C(w) = { v : d(w, v) < d(A_{i+1}, v) }` is grown with a pruned Dijkstra that
  never relaxes a vertex outside the cluster (clusters are closed under
  shortest-path prefixes, so distances stay exact), and `w` is recorded in the
  bunch of each member. State is sparse, so the build does no per-center
  `O(n)` work; total cost is the summed cluster sizes, `O(k m n^{1/k} log n)`
  expected. With `k = 1` every cluster is a whole component, i.e. all-pairs
  distances.
- **Path reconstruction:** the query also returns its witness center; `path`
  runs one Dijkstra from that center and concatenates shortest paths to both
  endpoints. The result may repeat vertices, and its weight is the estimate.
- **Greedy spanner:** processes edges by non-decreasing weight and keeps an edge
  when the current spanner distance between its endpoints exceeds
  `(2k − 1)` times its weight. It produces very small spanners but is the slower
  builder.
- **Baswana-Sen:** runs `k − 1` raising rounds. Each round samples clusters with
  probability `n^{-1/k}`, attaches every other vertex to its least-weight
  sampled neighboring cluster, removes the edges that are now covered, and keeps
  one center per connected component. The final vertex-cluster joining round
  adds the least-weight edge from each vertex to each adjacent cluster.
- **Landmarks:** `distance` is the smallest `d(u, l) + d(l, v)` over the
  landmarks. Triangle inequality makes it an upper bound; it is exact whenever
  a landmark lies on a shortest path, which is why ALT preprocessors pick
  extreme or well-spread landmarks.
- Self-loops are ignored: they never change a shortest path or a spanner.

## Example

```js
import { AdjacencyList } from 'ds-app/graphs';
import {
  buildSpanner,
  landmarkOracle,
  ThorupZwickOracle,
} from 'ds-app/distance-oracles';

const g = new AdjacencyList();
g.addEdge('a', 'b', 1);
g.addEdge('b', 'c', 1);
g.addEdge('a', 'c', 3);

const oracle = new ThorupZwickOracle(g, { k: 2, rng: 7 });
oracle.stretch;              // 3
oracle.distance('a', 'c');   // between 2 and 6
oracle.path('a', 'c');       // walk of that weight
oracle.validate();           // true

const bounds = landmarkOracle(g, ['a']);
bounds.distance('b', 'c');   // 2 (exact: a is on a shortest path)

const spanner = buildSpanner(g, 2, { algorithm: 'baswana-sen', rng: 7 });
// pass `spanner` to dijkstra() from ds-app/graphs
```

## Tests and benchmarks

`tests/unit/distance-oracles.test.ts` differential-tests Thorup-Zwick against
Part 3 Dijkstra on random graphs, paths, grids, trees, and disconnected graphs
for `k = 1..4`, checks the `2k − 1` two-sided stretch bound, verifies that
`path` is a walk of the returned weight, checks `k = 1` exactness and the
`n²` space signature, exercises seeded reproducibility and corruption
detection, and covers landmark upper bounds, empty and duplicate landmarks, both
spanner algorithms on all pairs, and the documented errors. Run
`npm run benchmark:phase7-distance-oracles` for oracle build, query, and space
measurements at several `k`, greedy versus Baswana-Sen spanner builds, and
landmark bounds at several landmark counts.
