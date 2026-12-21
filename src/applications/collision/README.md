# applications/collision — collision detection solver

A stateful collision solver for the A8 application. It owns rigid bodies, runs a pluggable
broad phase each frame, returns exact contacts from a narrow phase (analytic primitives plus
GJK/EPA for convex shapes and per-mesh BVHs for concave triangles), and supports continuous
time-of-impact queries and Part 31 kinetic endpoint sweeps.

```js
import { CollisionWorld } from 'ds-app/applications/collision';

const world = new CollisionWorld({ broadPhase: 'sweep-and-prune' });
const a = world.add({ shape: { type: 'sphere', radius: 1 }, position: [0, 0, 0], velocity: [1, 0, 0] });
const b = world.add({ shape: { type: 'box', halfExtents: [1, 1, 1] }, position: [3, 0, 0] });

world.timeOfImpact(a, b);           // ~1.0
world.continuousContacts(1.2);      // first touch ~1.0 without tunneling
world.step(1 / 60);                 // integrate + broad phase + narrow phase
world.contacts();                   // cached contacts, normal points from a to b
world.candidatePairs();             // broad-phase pairs [earlier, later]
world.validate();                   // true

// Other broad phases:
new CollisionWorld({ broadPhase: 'bvh' });
new CollisionWorld({ broadPhase: 'spatial-hash', cellSize: 4 });
new CollisionWorld({ broadPhase: 'octree', octreeMaxDepth: 12 });
new CollisionWorld({ broadPhase: 'brute' }); // reference oracle
```

`CollisionWorld` and `CollisionSolver` are the same class; `CollisionSolver` is the canonical
name and `CollisionWorld` matches the A8 write-up example.

## Contract

### Geometry and shapes

`Vec3` is `[x, y, z]`, `Quat` is `[x, y, z, w]`, and `Aabb` is a closed `{ min, max }` box.
`quatFromAxisAngle`, `quatFromEuler`, `multiplyQuat`, `rotateVec3`, `inverseRotateVec3`, and
`integrateQuat` are exported helpers.

```ts
interface BodyInput {
  id?: string;
  shape: CollisionShape;
  position?: Vec3;        // default [0, 0, 0]
  velocity?: Vec3;        // default [0, 0, 0]
  rotation?: Quat;        // default identity
  angularVelocity?: Vec3; // default [0, 0, 0]
  isStatic?: boolean;     // default false
}

type CollisionShape =
  | { type: 'sphere'; radius: number }
  | { type: 'box'; halfExtents: Vec3 }                 // oriented by the body quaternion
  | { type: 'capsule'; radius: number; halfHeight: number } // segment along local Y
  | { type: 'convex'; vertices: readonly Vec3[] }      // hull of local vertices
  | { type: 'triangle'; vertices: readonly Vec3[] }    // exactly three local vertices
  | { type: 'mesh'; vertices: readonly Vec3[]; triangles: readonly [number, number, number][] };

interface CollisionBody {
  id: string; shape: CollisionShape;
  position: Vec3; velocity: Vec3; rotation: Quat; angularVelocity: Vec3;
  isStatic: boolean; aabb: Aabb;       // conservative world AABB
}

interface Contact {
  a: string; b: string;
  normal: Vec3;   // unit, from a to b
  point: Vec3;    // representative world contact point
  depth: number;  // non-negative penetration depth
}

interface ContinuousHit { time: number; normal: Vec3; point: Vec3; depth: number }
interface ContinuousContact extends ContinuousHit { a: string; b: string }
```

`normalizeShape` validates and copies any shape; `shapeWorldAabb`, `localShapeBounds`,
`supportWorld`, and `shapeBoundingRadius` expose the same conservative bounds and support mapping
the solver uses. Invalid radii/extents, non-finite coordinates, malformed vertices, out-of-range
mesh indices, and unknown shape types throw `TypeError` / `RangeError`.

### Narrow-phase helpers

- `collideShapes(shapeA, posA, rotA, shapeB, posB, rotB, tolerance?)` — exact contact or `null`.
  Dedicated fast paths handle sphere–sphere, sphere–box, oriented box–box SAT, capsule–sphere,
  capsule–capsule, and triangle–triangle SAT; other convex pairs use GJK/EPA. Meshes decompose into
  triangles (linear scan in this standalone helper; the solver uses a BVH).
- `gjkDistance(shapeA, posA, rotA, shapeB, posB, rotB, tolerance?)` — `{ intersects, distance,
  pointA, pointB, normal }` separating distance for convex shapes.
- `convexPenetration(shapeA, posA, rotA, shapeB, posB, rotB, tolerance?)` — EPA `{ normal, depth,
  point, pointA, pointB }` for overlapping convex shapes, or `null` when separated.
- `triangleTriangleContact(triA, triB, tolerance?, centerA?, centerB?)` — SAT over the two face
  normals and nine edge cross products.
- `collideConvexShapes` — the convex-only dispatch used by the solver and `MeshIndex`.

### Broad-phase structures

Every broad phase implements `BroadPhase`: `kind`, `update(entries)`, `clear()`, and `validate()`.
`entries` are `{ id, seq, aabb }`; `update` returns deterministic `[earlier, later]` pairs sorted by
`seq`, matching an all-pairs AABB scan.

| Class | Structure | Update cost |
|-------|-----------|-------------|
| `SweepAndPruneBroadPhase` | Part 1 `ArrayList` endpoint lists, insertion-sorted | O(n + swaps + axis overlaps); O(n log n) on entry/exit |
| `BvhBroadPhase` | Part 20 `BVH` (`refit` + `selfOverlaps`) | O(n) refit or O(n log n) rebuild + O(n + p log p) pairs |
| `SpatialHashBroadPhase` | Part 15 `SpatialHash` at box centres | O(n + candidate cells/pairs) expected; rebuilds when max extent grows |
| `OctreeBroadPhase` | Part 18 `Octree` at box centres | O(n + cells + pairs) expected; universe grows to fit |
| `BruteBroadPhase` | all-pairs scan | O(n²) |

The hash/octree use the largest box extent as the loose cell/query margin so an overlapping box has
a centre within one cell; `SpatialHashBroadPhase` defaults its cell edge to the largest current box
extent. `BvhBroadPhase` refits each frame, rebuilds when bodies enter/leave, after
`rebuildInterval` refits (default 8), or when pair count exceeds `rebuildPairFactor * n` (default
8), a cheap proxy for degraded SAH quality.

### `MeshIndex`

Per-mesh triangle `BVH` used by the narrow phase. `sync(position, rotation, revision)` builds the
world triangle BVH in O(T log T) on first use and refits boxes in O(T) when the body moves; a
revision match is a no-op. `contactWithConvex(...)` prunes triangles with one BVH box search and
`contactWithMesh(other)` uses `BVH.overlaps` for candidate triangle pairs. `validate()` checks the
tree.

### `KineticSweep`

Wraps three Part 31 `KineticSortedList`s (one per axis) over moving AABB endpoints, with linear
trajectories. `insert({ id, aabb, velocity })` is O(n) array insertion, `delete(id)` is O(n),
`advance(t)` processes exact endpoint crossing events in O(events · log n), and `pairs()` scans the
maintained endpoint orders in O(n + axis overlaps + p log p). `size`, `now`, `pendingEvents`,
`processedEvents`, `candidatePairs`, `clear`, and `validate` complete the surface. Bodies inserted
after `advance(t)` have coordinates interpreted at the current time.

### `CollisionSolver` / `CollisionWorld`

Implements `Container<CollisionBody>` over bodies in insertion order (fail-fast snapshot
iterators, `size`, `isEmpty`, `clear`, `toArray`, `validate`, `serialize`/`deserialize`). All
pair-query methods accept either a string id or a `CollisionBody` snapshot.

```ts
interface CollisionSolverOptions {
  broadPhase?: 'sweep-and-prune' | 'bvh' | 'spatial-hash' | 'octree' | 'brute'; // default sweep-and-prune
  cellSize?: number;                    // spatial hash cell edge; default largest extent
  bvhBuild?: 'sah' | 'median' | 'lbvh'; // default 'sah'
  bvhLeafSize?: number;                 // default 4
  bvhRebuildInterval?: number;          // default 8 refits
  bvhRebuildPairFactor?: number;        // default 8
  octreeBounds?: Aabb;                  // fixed universe; default derived from bodies
  octreeMaxDepth?: number;              // default 12
  octreeLeafCapacity?: number;          // default 8
  tolerance?: number;                   // default 1e-9
  continuousIterations?: number;        // default 96
}
```

| Member | Semantics |
|--------|-----------|
| `add(input)` / `addBody` | Validates, computes the AABB, inserts a body; returns its immutable snapshot. Duplicate ids throw `RangeError`. |
| `remove(ref)` / `delete` / `removeBody` | Removes a body; invalidates caches lazily. |
| `get(id)` / `has(id)` | O(1) snapshot lookup / membership. |
| `update(ref, patch)` | Applies shape/position/velocity/rotation/angularVelocity/isStatic changes; geometry edits bump the mesh revision. |
| `setPosition(ref, position, rotation?)`, `setVelocity`, `setRotation`, `setAngularVelocity`, `setStatic` | O(1) convenience edits over `update`. |
| `step(dt, { detectOnly? })` | Integrates non-static bodies (`p += v·dt`, quaternion exponential for angular velocity), refreshes broad/narrow phases, advances `time`/`frame` (not time with `detectOnly`), returns contacts. |
| `candidatePairs()` / `broadPhasePairs()` | Lazy broad-phase pair list, sorted `[earlier, later]` by insertion order. |
| `detect()` / `contacts()` | Lazy narrow-phase pass; returns cached contacts with normals from `a` to `b`. |
| `narrowPhase(a, b)` / `test(a, b)` | Exact contact in argument order (mesh pairs use the per-mesh BVH). |
| `distance(a, b)` | GJK separating distance; mesh pairs fall back to triangle loops. |
| `timeOfImpact(a, b, maxTime?)` | Conservative advancement on the GJK distance; returns first touch time in `[0, maxTime]`, `0` if already overlapping, `null` if never. Mesh pairs use a swept-AABB slab bound. |
| `sweepPair(a, b, maxTime?)` | TOI plus normal/point/depth at first touch. |
| `continuousContacts(dt)` | Swept-AABB broad phase + TOI for all pairs during `dt`, sorted by time then insertion order. |
| `createKineticSweep()` / `kineticPairs(dt?)` | Builds a `KineticSweep` from current AABBs/velocities, or returns kinetic overlap pairs at future time `dt`. |
| `query(bounds)` | Closed-AABB body query in insertion order (linear O(n)). |
| `time`, `frame`, `broadPhaseKind`, `candidateCount`, `lastContactCount`, `tolerance` | Diagnostics. |
| `validate()` | Checks body ids/sequences/finite transforms/shapes, recomputed AABBs, mesh BVHs, broad-phase structure, and non-stale pairs/contacts. |
| `serialize()` / `CollisionSolver.deserialize(json)` | Preserves options, time/frame, and bodies in insertion order; caches rebuild lazily. |

## Solver performance

`n` bodies, `p` candidate pairs, `c` contacts, `T` triangles in a mesh, `i` GJK/EPA iterations,
`e` kinetic events, `k` exact narrow-phase candidates.

| Operation | Time | Notes |
|-----------|------|-------|
| `add` / `remove` / geometry `update` | O(1) + O(V) shape validation; mesh marks O(T) BVH refit | Caches invalidated lazily |
| `setVelocity` / `setStatic` | O(1) | Does not move bodies |
| `step(dt)` | O(n) integration + broad phase + O(p·i) narrow phase | Sweep-and-prune O(n + swaps); BVH O(n) refit; hash/octree O(n + cells + pairs) |
| `candidatePairs` | Broad-phase update cost; O(1) when cached | Recomputed only after edits or a step |
| `contacts` / `detect` | O(p·i) convex, O(log T + k·i) per mesh pair | Cached until dirty |
| `narrowPhase` / `test` | O(1) primitives, O(i) GJK/EPA, O(log T + k + k·i) mesh | Mesh queries use the per-mesh BVH |
| `distance` | O(i) convex; O(T²) brute for meshes | Separating GJK distance |
| `timeOfImpact` / `sweepPair` | O(steps·i), `steps ≤ continuousIterations` | Conservative advancement; no tunneling |
| `continuousContacts(dt)` | O(n + swept pairs·steps·i) | Temporary sweep-and-prune over swept AABBs |
| `createKineticSweep` / `kineticPairs` | O(n log n) build; O(e log n) advance; O(n + overlaps) pairs | Part 31 endpoint orders |
| `query` | O(n) | Linear AABB filter |
| `validate` | O(n + T + built structures) | Only checks caches when not dirty |
| `serialize` / `deserialize` | O(n + shape vertices) | Caches and BVHs rebuild lazily |
| Space | O(n + p + mesh triangles) | One mesh BVH per mesh body |

Caching: bodies are authoritative. Edits and `step` mark the broad phase and contact cache dirty;
`candidatePairs`, `contacts`, and `detect` recompute lazily. The configured broad-phase structure
keeps its topology across frames (BVH refits, sweep-and-prune insertion-sorts, hash/octree move only
changed centres), and per-mesh BVHs refit in O(T) after transform edits.

## Validation and benchmarks

- `tests/unit/collision.test.ts` differential-tests all five broad phases against an all-pairs AABB
  reference across motion, removals, and insertions; checks analytic sphere, box (including rotated
  SAT), capsule, and triangle contacts; GJK distance and EPA penetration; mesh BVH vs brute mesh
  tests; continuous TOI/no-tunneling for fast thin objects; kinetic sweep pairs; solver caching,
  queries, integration, serialization, validation, fail-fast iterators, and error handling.
- `npm run benchmark:collision [particleCount]` (default 10,000 particles) reports build and
  per-frame step times for sweep-and-prune, BVH, spatial hash, octree, and brute force, narrow-phase
  stack cost, GJK/EPA throughput, continuous projectile sweeps, kinetic endpoint events, and
  analytic primitive throughput.
