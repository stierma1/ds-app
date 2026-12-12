# spatiotemporal — moving objects, versions, and trajectories

Indexes for data with both a spatial and a temporal extent. The module ships:

- `TPRTree` — a time-parameterized R-tree whose boxes carry position and
  velocity bounds, queried by linear extrapolation.
- `TPRStarTree` — the TPR*-tree variant that chooses insertion paths and splits
  by overlap as well as area.
- `HistoricalRTree` — a persistent R-tree that snapshots every `advance` and
  shares unchanged subtrees between versions.
- `ThreeDRTree` — an R-tree over trajectory segments as boxes in `(x, y, t)`.

All four are handle-based indexes, not `Container`s: operations are keyed by an
explicit integer object id, and `size` counts live objects or trajectories.

```js
import { TPRTree } from 'ds-app/spatiotemporal';

const index = new TPRTree({ dimensions: 2, horizon: 60 });
index.insert(1, 'car', [0, 0], [1, 0]);   // moves +1 per unit time in x
index.insert(2, 'bike', [10, 10], [0, 0]);

index.searchAt({ min: [4, -1], max: [6, 1] }, 5);   // ['car']
index.nearestAt([10, 9], 0, 1);                      // [{ value: 'bike', distance: 1 }]
index.validate();                                    // true
```

## Contract

```ts
import type { Bounds, NearestResult, Point } from 'ds-app/core';

interface Sample {
  time: number;
  position: Point;
}

interface MovingObjectIndex<T> {
  readonly size: number;
  readonly now: number;
  readonly dimensions: number;
  readonly horizon: number;
  insert(id: number, value: T, position: Point, velocity: Point, time?: number): void;
  update(id: number, position: Point, velocity: Point, time?: number): boolean;
  delete(id: number): boolean;
  searchAt(bounds: Bounds, time: number): T[];
  searchDuring(bounds: Bounds, from: number, to: number): T[];
  nearestAt(point: Point, time: number, k?: number): NearestResult<T>[];
  advance(time: number): void;
  validate(): true | string;
}

interface TrajectoryIndex<T> {
  readonly size: number;
  readonly dimensions: number;
  insert(id: number, value: T, samples: Sample[]): void;
  delete(id: number): boolean;
  searchAt(bounds: Bounds, time: number): T[];
  searchDuring(bounds: Bounds, from: number, to: number): T[];
  trajectory(id: number): Sample[] | undefined;
  validate(): true | string;
}
```

`TPRTree`, `TPRStarTree`, and `HistoricalRTree` implement
`MovingObjectIndex<T>`; `ThreeDRTree` implements `TrajectoryIndex<T>`. Spatial
types come from the common contract; query boxes are closed in space and time
intervals are closed.

## Semantics

- **Linear motion.** Each moving object has a position and a constant velocity.
  `insert` and `update` take the position at `time` (default `now`) and require
  `time >= now`; the tree stores the equivalent motion at its reference time.
  Nonlinear motion is approximated by frequent updates.
- **Reference time.** `now` starts at zero and only moves forward. `advance(t)`
  sets the reference time to `t` and tightens every box. It throws `RangeError`
  when `t < now`.
- **Future queries.** `searchAt`, `searchDuring`, and `nearestAt` on a TPR-tree
  extrapolate to any `time >= now`; a query earlier than `now` throws
  `RangeError`. `searchDuring(bounds, from, to)` reports an object when its
  linear path is inside the box at some time in `[from, to]`.
- **Horizon.** `horizon` is the future span the split and insertion heuristics
  optimize; queries beyond it still work but degrade toward a scan. The default
  is zero.
- **Versions.** `HistoricalRTree` records the current root at every `advance`.
  Nodes are immutable and updates path-copy only the visited branches, so
  unchanged subtrees are shared. A query at time `t` uses the newest version
  whose time is at most `t`; past queries are therefore allowed. A query before
  the first version throws `RangeError`.
- **Trajectories.** A trajectory is a non-empty polyline. Samples are copied
  and sorted by time; positions between samples are interpolated linearly, and
  no position exists outside `[first.time, last.time]`. `searchAt` is exact at
  the requested time. `searchDuring` reports trajectories whose segment box in
  `(space, time)` intersects the query box.
- **Ordering and errors.** Results follow insertion order (equivalently, object
  id creation order). Unknown ids make `update`/`delete` return `false`;
  duplicate inserts and malformed points, velocities, samples, times, or bounds
  throw `TypeError`/`RangeError`. `value` must not be `undefined`.

## Implementations and complexity

`n` objects or trajectories, `k` reported results, `s` samples per trajectory,
`u` updates across versions, and `B` the node capacity (default 8). Query costs
are average-case, as for every R-tree; moving bounding boxes grow with time, so
cost degrades toward the horizon.

| Structure | Insert / update | Delete | Search | Nearest | Space |
|-----------|-----------------|--------|--------|---------|-------|
| `TPRTree` | O(log n) avg, O(n) worst | O(log n) avg | O(log n + k) avg, O(n) worst | O(log n) avg | O(n) |
| `TPRStarTree` | O(log n) avg, higher constant | O(log n) avg | O(log n + k) avg, O(n) worst | O(log n) avg | O(n) |
| `HistoricalRTree` | O(log n) avg per version | O(log n) avg | O(log n + k) avg at any version | O(log n) avg | O(n + u log n) |
| `ThreeDRTree` | O(s log n) avg | O(s log n) avg | O(log n + k) avg, O(n) worst | — | O(n s) |

## Notes

- **TPR boxes.** A node stores `min`, `max`, `minVelocity`, and `maxVelocity`
  per axis. At time `t` relative to `now`, its lower side is
  `min + minVelocity·t` and its upper side is `max + maxVelocity·t`. Leaves are
  exact points; internal boxes take the componentwise union of their children.
- **TPR heuristics.** Insertion descends by the smallest integral of area
  enlargement over `[now, now + horizon]`. Splits sort entries by centre at the
  reference time, by centre at the horizon, and by centre velocity on every
  axis, then choose the cut minimizing the integral of area (ties by margin).
- **TPR\* heuristics.** `TPRStarTree` adds an overlap penalty to the split
  objective and chooses insertion paths by overlap enlargement, with area as
  the tie-breaker. Both variants recompute every ancestor box exactly after an
  update, which actively tightens rectangles.
- **Advance.** `TPRTree.advance` translates every stored position to the new
  reference time, then recomputes all boxes bottom-up. This keeps future
  containment exact and makes bounding boxes no looser than necessary.
- **Historical versions.** `HistoricalRTree` represents motion at absolute time
  zero, so a shared node remains valid in every version and at every query time.
  `insert`, `update`, and `delete` rebuild only the root-to-leaf path of the
  current version; `advance` appends that root as a new version without copying
  it. `update` is a persistent delete followed by a persistent insert with the
  same sequence number, so result order is stable.
- **Historical queries.** `searchDuring` walks every version whose time range
  overlaps the query, tests each stored motion against the box over the
  overlapping interval, and merges duplicate ids by first insertion sequence.
  The exact position at the end time is checked against the version selected for
  that time, covering version boundaries.
- **Trajectory indexing.** `ThreeDRTree` turns each consecutive sample pair into
  a closed box in `(space, time)` and inserts it into a Part 20 `RTree`. A
  trajectory with one sample becomes a point in space-time. `searchAt` filters
  the segment-box candidates by the interpolated position, and `searchDuring`
  returns the segment-box intersection scan directly.
- **Validation.** `validate()` checks the registry and id/sequence consistency,
  node occupancy and equal leaf depth, tight parent boxes and containment over
  the horizon (TPR), every version root and version-time chain (HR), and every
  stored trajectory segment box against a fresh recomputation (3D). It returns
  a human-readable defect string instead of throwing.

## Tests and benchmarks

`tests/unit/spatiotemporal.test.ts` differential-tests `TPRTree` and
`TPRStarTree` against a brute-force linear scan after randomized inserts,
updates, deletes, and advances, covering `searchAt`, `searchDuring`,
`nearestAt`, leave-and-reenter windows, and validation after every operation.
It checks historical past-version queries after updates and deletions, subtree
sharing across snapshots, trajectory interpolation and segment-box scans,
defensive copies, duplicate ids, argument errors, and corruption detection for
each structure.

Run `npm run benchmark:phase7-spatiotemporal` for TPR insertion, range,
interval, nearest, advance, and validation timings; TPR* insertion and queries;
historical build, advance/update, past-query, and validation timings; and 3D
trajectory build, query, and validation timings.
