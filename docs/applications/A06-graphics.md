# A6 — Computer Graphics

**Module:** `ds-app/applications/graphics` · **Status:** implemented in
`src/applications/graphics/` · **Builds on:** Part 19 (BSP), Part 20 (BVH), Part 15 (kd-tree,
spatial hash), Part 16 (`PlanarGraph`), Part 2 (`GeneralTree`), Part 6 (`BinaryHeap`)

## Use case

Rendering a scene means organizing geometry so that the renderer touches only
what matters: the objects inside the view frustum, the surfaces visible from
the camera, the triangles a ray can hit. The same hierarchies drive scene
editing, level-of-detail selection, and picking. This module provides the
scene graph and the acceleration structures for rasterization and ray
tracing.

## Problem

Given a scene of meshes with transforms, support: hierarchical transform
composition and instancing; frustum culling; back-to-front or front-to-back
ordering of static geometry for a moving viewer; ray-scene intersection for
millions of rays against millions of triangles; and neighbor queries for
particles and dynamic objects.

## How it is solved

1. **Scene graph.** A directed acyclic graph of transform, group, and
   geometry nodes (Part 2 general trees with shared subtrees for instancing).
   A traversal composes transforms top-down and caches world-space bounding
   volumes bottom-up, so frustum culling rejects whole subtrees by testing
   one bounding box against six planes. Render order is produced by sorting
   visible leaves by material state to minimize pipeline changes.
2. **BSP visibility.** Static world geometry is compiled once into a Part 19
   BSP tree with a best-splitter heuristic. For a viewer position, an
   in-order traversal that visits the far side first yields the painter's
   order for back-to-front compositing without a depth buffer; the opposite
   order gives front-to-back rendering with early depth rejection. Convex
   cells of the tree define portals for precomputed potentially-visible sets.
3. **Ray tracing acceleration.** Triangles are stored in a Part 20 BVH built
   with the surface-area heuristic over binned centroids; a ray traverses the
   tree with an explicit stack, visiting the nearer child first and skipping
   any box farther than the closest hit found so far. Triangle intersection
   uses the Möller-Trumbore test. A Part 15 kd-tree with SAH splits is the
   alternative for static scenes where its tighter spatial cuts beat the BVH;
   the BVH wins for animation because it can be refit without a rebuild.
   Shadow rays use any-hit traversal that stops at the first intersection.
4. **Spatial hashing for dynamics.** Particles, sprites, and other objects of
   similar size are placed in a Part 15 spatial hash with cell size equal to
   the object diameter; neighbor queries check 27 cells. The hash is rebuilt
   every frame in `O(n)`.
5. **Mesh processing.** Meshes are kept as Part 16 half-edge structures when
   topology matters: computing vertex normals, edge collapse for decimation
   (with a Part 6 priority queue ordered by quadric error), and Loop
   subdivision.

## Structures used

| Part | Structure | Role |
|------|-----------|------|
| 2 | `GeneralTree` | Scene graph |
| 19 | `BSPTree` | Visibility ordering of static geometry |
| 20 | `BVH` | Ray-triangle acceleration, refit for animation |
| 15 | `KdTree`, `SpatialHash` | Static ray acceleration, particle neighbors |
| 16 | `PlanarGraph` (half-edge) | Mesh topology |
| 6 | `BinaryHeap` | Decimation queue |

## Complexity summary

| Operation | Cost |
|-----------|------|
| Scene traversal with culling | O(visible nodes) after O(n) bound update |
| BSP build / traversal | O(n log n) typical build; O(n) traversal |
| BVH build (SAH) / refit | O(n log n) / O(n) |
| Ray cast | O(log n + hits) average |
| Spatial hash rebuild / neighbor query | O(n) / O(1 + neighbors) |
| Edge collapse decimation | O(n log n) |

## Example

```js
import {
  GraphicsSolver,
  boxMesh,
  parseObj,
  cameraRay,
} from 'ds-app/applications/graphics';

const solver = new GraphicsSolver({ accelerator: 'bvh', build: 'sah' });
const bunnyMesh = parseObj(objText, { id: 'bunny' });
const bunny = solver.addMesh(bunnyMesh, { materialId: 'stone' });
solver.instance(bunny, { transform: { translate: [1, 0, 0] } });

const camera = { position: [0, 0, 5], target: [0, 0, 0], fovY: Math.PI / 3 };
solver.cull(camera).length;                 // visible render leaves
solver.trace(cameraRay(camera, 0, 0))?.t;   // distance to the first triangle
solver.occluded({ origin: [0, 0, 5], direction: [0, 0, -1] });
solver.visibility([0, 0, 5], 'back-to-front'); // BSP painter order
solver.validate();                           // true
```

## Implementation

The module is split into composable pieces, all re-exported from
`ds-app/applications/graphics`:

- **`Scene`** — Part 2 `GeneralTree` hierarchy of groups, mesh nodes, and instances sharing
  meshes. World matrices compose top-down and AABBs union bottom-up in one O(n) pass cached by
  scene version. Frustum culling uses the positive-vertex AABB test to reject whole subtrees.
  `renderOrder` groups culled leaves by material pipeline key and orders near-to-far within a
  group. `worldTriangles` transforms shared mesh vertices once per instance and caches the result.
- **`BSPVisibility`** — Part 19 `BSPTree` compiled with the `"best"` splitter (configurable).
  `order(viewer, 'back-to-front')` is painter's order and `'front-to-back'` is its reverse;
  split fragments are collapsed to the first occurrence by default or retained with
  `{ includeFragments: true }`.
- **`RayTracer`** — Part 20 `BVH` (`sah`, `median`, `lbvh`) over triangle AABBs with
  Möller–Trumbore triangle tests, collector-based kd-tree traversal over a static binned-SAH
  triangle kd-tree, and a linear `brute` reference. `refit()` updates BVH bounds in O(T) for
  transform animation when triangle count is unchanged. Shadow queries use any-hit traversal.
  Hits report `t`, point, face-oriented normal, barycentric coordinates, node/mesh/material ids.
- **`ParticleField`** — Part 15 `SpatialHash` in 3-D with the cell size equal to the object
  diameter, so a diameter-radius query scans at most 27 cells. `step` integrates and rebuilds in
  O(P); `move` reindexes one cell incrementally.
- **`EditableMesh`** — indexed triangle mesh with area-weighted vertex normals, Loop subdivision
  (interior and boundary rules), quadric-error edge-collapse decimation driven by a Part 6
  `BinaryHeap` with link-condition and face-flip/duplicate checks, and `toPlanarGraph()` to Part
  16's `PlanarGraph` for planar 2-D meshes.
- **`GraphicsSolver`** — stateful facade implementing `Container<SceneNode>` over the scene.
  It owns the scene, lazy tracer/BSP, particle field, and mesh operations, outlines its
  per-method complexity in JSDoc, synchronizes derived structures against the scene version on
  demand (BVH refit vs rebuild), and serializes authoritative state for lazy reconstruction.

## Validation and benchmark data

- `tests/unit/graphics.test.ts` differential-tests random ray casts against a brute-force
  triangle loop for BVH (all three builds), kd-tree, and brute accelerators; checks shadow rays,
  backface culling, instancing transforms, BVH refit under animation, BSP painter order and its
  reverse, particle neighbor queries against brute force, mesh normals/subdivision/decimation,
  solver caching and invalidation, serialization, and container invariants.
- `npm run benchmark:graphics` builds an instance-heavy box scene (300 instances, 3600
  triangles, 3000 rays by default; pass instance and ray counts to resize) and reports scene
  extraction/cull/render-order times, BVH/kd-tree build times, primary and shadow rays per second
  versus brute force, BVH refit cost per animation frame, BSP build/order times, particle
  rebuild/query/step times, and Loop subdivision/decimation times. The Stanford bunny and Sponza
  assets are not bundled; synthetic instanced box geometry and a height-field mesh stand in.
