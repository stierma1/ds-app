# applications/graphics — scene graphs and rendering accelerators

A stateful computer-graphics solver for the A6 application. It owns a hierarchical scene graph with
shared meshes and instancing, frustum culling and material-grouped render ordering, a BSP painter-
order compiler, BVH/kd-tree/brute ray tracing with shadow rays and animation refit, a dynamic
particle spatial hash, and indexed-mesh processing (vertex normals, Loop subdivision, quadric-error
edge-collapse decimation, and planar-graph projection).

```js
import {
  GraphicsSolver,
  boxMesh,
  cameraRay,
} from 'ds-app/applications/graphics';

const solver = new GraphicsSolver({ accelerator: 'bvh', build: 'sah' });
const bunny = solver.addMesh(boxMesh({ id: 'unit', size: 2 }), {
  id: 'hero',
  materialId: 'stone',
});
solver.instance(bunny, { id: 'hero-copy', transform: { translate: [4, 0, 0] } });

const camera = {
  position: [0, 0, 10],
  target: [0, 0, 0],
  fovY: Math.PI / 3,
  aspect: 16 / 9,
};
solver.cull(camera).length;                       // visible renderable leaves
solver.renderOrder(camera, { order: 'material' }); // pipeline-grouped render list

const hit = solver.trace(cameraRay(camera, 0, 0));
hit?.t;                                           // Euclidean distance to first triangle
hit?.nodeId;                                      // 'hero' or 'hero-copy'
solver.occluded({ origin: [0, 0, 10], direction: [0, 0, -1] }); // shadow ray

solver.visibility([0, 0, 10], 'back-to-front');   // BSP painter order
solver.validate();                                // true

// Animate a transform and keep the BVH topology:
solver.setTransform('hero-copy', { translate: [5, 0, 0] });
solver.refitAccelerator();                        // O(T) BVH refit

// Dynamic particles:
solver.addParticle({ id: 'spark', position: [0, 0, 0], velocity: [1, 0, 0] });
solver.stepParticles(1 / 60);                     // integrate + O(P) hash rebuild
solver.particleNeighbors('spark', 2);             // expected O(1 + neighbors)

// Mesh processing (operations replace the registered mesh in the scene):
solver.subdivideMesh('unit');                     // one Loop iteration
solver.decimateMesh('unit', { targetTriangles: 6 }); // quadric edge collapses
```

The standalone pieces are exported too: `Scene`, `RayTracer`, `BSPVisibility`, `ParticleField`,
`EditableMesh`, `boxMesh`, `quadMesh`, `parseObj`, `meshFromTriangles`, and the math/ray helpers.

## Contract

### Geometry and transforms

`Vec3` is `[x, y, z]`. `Mat4` is a row-major 16-number affine matrix. A transform is either a
`Mat4` or a TRS descriptor `{ translate?, rotate?, scale? }`; `rotate` is Euler XYZ radians applied
in X, then Y, then Z order, and the composed matrix is `T · Rz · Ry · Rx · S`.

```ts
interface Aabb { min: Vec3; max: Vec3 }
interface Camera {
  position: Vec3;
  target?: Vec3; forward?: Vec3; up?: Vec3;
  fovY?: number;   // radians, default PI / 3
  aspect?: number; // default 1
  near?: number;   // default 0.1
  far?: number;    // default 1000
}
interface Plane3 { normal: Vec3; d: number } // inside: dot(normal, p) + d >= 0
interface Frustum { planes: readonly Plane3[] }
interface Ray { origin: Vec3; direction: Vec3 } // direction normalized by tracer
```

Helpers: `resolveTransform`, `transformPoint`, `transformDirection`, `mat4Multiply`,
`mat4Translation`, `mat4Scale`, `mat4RotationX/Y/Z`, `aabbFromPoints`, `aabbFromTriangle`,
`unionAabb`, `aabbIntersects`, `transformAabb`, `rayAabbInterval`, `rayTriangleIntersection`
(Möller–Trumbore), `resolveCamera`, `resolveFrustum`, `aabbIntersectsFrustum`, `cameraRay`,
`triangleNormal`. `resolveCamera` builds an orthonormal basis and six inward planes; culling uses
the positive-vertex AABB test.

### Meshes (`MeshInput` / `Mesh`)

```ts
interface MeshInput {
  id?: string;
  vertices: readonly Vec3[];
  triangles: readonly (readonly [number, number, number])[];
  materialId?: string; // default 'default'
}
```

`materializeMesh` validates finite vertices and integer in-range triangle indices; degenerate
triangles are allowed for ray/BSP consumers (they are skipped) but rejected by `EditableMesh`.
Primitives/utilities: `boxMesh({ size?, center?, materialId? })` (8 shared vertices, 12 outward
triangles), `quadMesh({ width?, depth?, center?, materialId? })` (XZ quad), `meshFromTriangles`,
`parseObj(text, options?)` (`v`, `f` with polygon fan triangulation and negative indices,
`usemtl`), `cloneMesh`, `boundsOfVertices`.

### `Scene`

`Scene` implements `Container<SceneNode>` over user nodes (the internal `"root"` group is excluded
from `size`, iteration, and serialization). It is backed by Part 2 `GeneralTree` and supports shared
meshes, instancing, groups, visibility, and material overrides.

```ts
interface SceneNode {
  readonly id: string;
  readonly kind: 'group' | 'mesh' | 'instance';
  readonly name?: string;
  readonly meshId?: string;
  readonly materialId: string;
  readonly parentId: string | null;
  readonly localTransform: Mat4;
  readonly visible: boolean;
}
interface AddNodeOptions {
  id?: string; name?: string; parent?: SceneNode | string;
  transform?: TransformInput; visible?: boolean; materialId?: string;
}
interface Material {
  readonly id: string;
  readonly pipeline?: string | number;
  readonly color?: Vec3;
  readonly opacity?: number;
  readonly doubleSided?: boolean;
}
interface RenderItem {
  nodeId: string; meshId: string; materialId: string;
  bounds: Aabb; worldMatrix: Mat4; depthSquared: number;
}
```

| Member | Semantics |
|--------|-----------|
| `addMesh(input, options?)` | Registers a mesh and adds a `mesh` node under `parent` (default root). |
| `addGroup(options?)`, `instance(source, options?)` | Group node or an `instance` node sharing a mesh id / source node's mesh geometry. |
| `setTransform(node, transform)`, `setVisible`, `setMaterial` | Edit a node in O(1); bump the scene version. |
| `remove(node)` / `delete`, `children`, `parent` | Subtree removal and tree navigation. |
| `addMaterial`, `getMaterial`, `materials`, `getMesh`, `meshes`, `replaceMesh`, `removeMesh` | Registries; replacing a mesh or any edit invalidates derived caches. |
| `worldBounds(node?)`, `updateWorldBounds()` | O(n) top-down world matrices + bottom-up AABB union, cached per version. |
| `cull(cameraOrFrustum)` | Frustum culls renderable leaves; groups outside the frustum skip their subtree. |
| `renderOrder(camera, { order? })` | `'material'` (default) sorts by pipeline key then near-to-far; also `'front-to-back'`, `'back-to-front'`. |
| `worldTriangles(includeHidden?)` | O(V + F) transformed triangle extraction cached per version; shared mesh vertices are transformed once per instance. |
| `size`, `isEmpty`, `clear`, `toArray`, `[Symbol.iterator]`, `validate`, `serialize`, `Scene.deserialize` | Common container surface, invariant checks, and full graph/registry round trip. |

Hidden nodes hide their entire subtree. `RenderItem.bounds` is the world AABB; material ordering
uses `material.pipeline ?? material.id` so leaves with the same pipeline state stay contiguous.

### `BSPVisibility`

Wraps Part 19 `BSPTree` over world-space triangles (default splitter `"best"`).

```ts
const bsp = new BSPVisibility({ splitter: 'best', epsilon: 1e-9, rng: 7 });
bsp.build(scene.worldTriangles());        // or bsp.buildFromScene(scene)
bsp.order([0, 0, 5], 'back-to-front');    // painter order, fragments collapsed by triangle index
bsp.order([0, 0, 5], 'front-to-back', { includeFragments: true });
bsp.size; bsp.height; bsp.splitCount; bsp.splitter; bsp.validate();
```

`back-to-front` is the BSP's painter order; `front-to-back` is its exact reverse. A split triangle
appears once per fragment in the underlying tree; `order` deduplicates by the world triangle index
and keeps the first fragment's position unless `includeFragments: true`.

### `RayTracer`

```ts
interface RayTracerOptions {
  accelerator?: 'bvh' | 'kd' | 'brute'; // default 'bvh'
  build?: 'sah' | 'median' | 'lbvh';    // BVH strategy, default 'sah'
  leafSize?: number;                     // BVH leaf, default 4
  kdLeafSize?: number;                   // kd leaf, default 4
  cullBackfaces?: boolean;               // default false
}
interface RayHit {
  t: number; point: Vec3; normal: Vec3; u: number; v: number;
  frontFace: boolean;
  triangle: WorldTriangle; triangleIndex: number;
  meshId: string; nodeId: string; materialId: string;
}
```

`new RayTracer(scene, options)` builds immediately; `rebuild()` re-extracts and rebuilds; `refit()`
updates BVH boxes in O(T) when the triangle count is unchanged (and falls back to rebuild when
topology changed or for `kd`/`brute`); `isCurrent` reports whether the build matches the scene
version. `trace(ray, options?)` returns the nearest hit; options are `maxDistance`, `anyHit`,
`cullBackfaces`, `ignoreNodeId`, and `ignoreMeshId`. `traceShadow` is an any-hit query and
`occluded` returns its boolean. Directions are normalized, so `t` is Euclidean distance. `normal`
is the unit geometric face normal oriented against the ray; `frontFace` reports winding-side hits.

- `bvh`: Part 20 `BVH` over triangle AABBs. Candidates come from `BVH.raycast` (sorted by box entry
  `tMin`) and are tested with Möller–Trumbore; traversal stops once the box entry exceeds the best
  triangle hit.
- `kd`: an internal static triangle kd-tree with binned SAH splits and a median fallback. It visits
  the nearer child first and prunes boxes beyond `maxDistance` or the best hit.
- `brute`: linear triangle scan, the differential oracle.

`validate()` checks the current build for the scene version and validates the BVH or kd-tree
structure.

### `ParticleField`

Backed by Part 15 `SpatialHash` in 3-D; the hash cell defaults to the object diameter, so a
diameter-radius query touches at most 27 cells.

```ts
interface Particle {
  readonly id: string; readonly position: Vec3; readonly velocity: Vec3;
  readonly radius: number; readonly data?: unknown;
}
const field = new ParticleField({ diameter: 2 });
field.add({ id: 'p1', position: [0, 0, 0], velocity: [1, 0, 0] });
field.move('p1', [1, 0, 0]);            // O(1) expected cell re-index
field.step(1 / 60);                     // O(n): integrate + rebuild hash
field.within([0, 0, 0], 2);             // O(1 + neighbors) expected, sorted by distance
field.neighbors('p1', 2);               // excludes self unless { includeSelf: true }
field.nearest([0, 0, 0], 3);            // linear scan (documented by SpatialHash)
field.query({ min: [-1,-1,-1], max: [1,1,1] }); // closed AABB search
field.validate(); field.serialize(); ParticleField.deserialize(json);
```

`size`, `isEmpty`, `clear`, `toArray`, iteration, `get`, `has`, `remove`, `setVelocity` complete the
`Container<Particle>` surface. Duplicate ids throw `RangeError`.

### `EditableMesh`

```ts
interface DecimateOptions {
  targetTriangles?: number;
  targetVertices?: number;
  maxCollapses?: number;
  maxError?: number; // rejects candidate collapses with cost above this value
}
interface DecimateResult {
  mesh: EditableMesh;
  collapses: number;
  removedTriangles: number;
  maxError: number;          // largest accepted edge error
  vertexMap: number[];       // original vertex -> compact index, or -1 when collapsed
}
```

| Member | Semantics |
|--------|-----------|
| `vertices`, `triangles`, `vertexCount`, `triangleCount`, `bounds` | Indexed mesh state; construction validates indices and rejects degenerate faces. |
| `vertexNormals()` | Area-weighted unit vertex normals in O(V + F). |
| `toData()`, `toMeshInput(options?)`, `EditableMesh.fromMesh(mesh)` | Snapshots / conversion to a scene mesh. |
| `toPlanarGraph()` | Part 16 `PlanarGraph` from an `z = 0` mesh; non-planar vertices or crossing projected edges throw. |
| `loopSubdivide()` | One Loop iteration in O(V + F): interior edge midpoint `3/8(a+b) + 1/8(c+d)`, boundary midpoint `(a+b)/2`, standard `beta` vertex weights, boundary `3/4 v + 1/8` neighbors. |
| `decimate(options?)` | Quadric-error edge collapses over Part 6 `BinaryHeap`, O(F log F) typical. Rejects collapses that fail the link condition, duplicate a face, or flip/degenerate a face. |
| `validate()` | Checks finite vertices, in-range distinct indices, and positive-area triangles. |

## Solver (`GraphicsSolver`) performance

`n` scene nodes, `T` world triangles, `V + F` mesh vertices/faces in a mesh operation, `P`
particles, `q` reported neighbors, `r` rays, `v` visible renderable leaves, `m` meshes.

| Operation | Time | Space / notes |
|-----------|------|---------------|
| `addMesh` / `addGroup` / `instance` | O(depth + degree) plus O(V + F) mesh validation on `addMesh` | Part 2 `GeneralTree.addChild` walks the parent's child chain |
| `setTransform` / `setVisible` / `setMaterial` | O(1) | Only bumps the scene version; caches rebuild lazily |
| `remove` | O(subtree + depth + degree) | Detaches the subtree intact |
| `worldBounds` / `cull` | O(n) for the first derived pass after an edit; O(visited nodes) per later cull | Hidden subtrees skipped; one AABB/frustum test per group |
| `renderOrder` | O(v log v) after cull | Material-pipeline grouping, then depth order |
| `worldTriangles` | O(V + F) first call per scene version; O(T) copy cached | Shared meshes transformed once per instance |
| `buildAccelerator` / `rebuildAccelerator` | O(T log T) typical | BVH `sah`/`median`/`lbvh`, static SAH kd-tree, or O(T) brute |
| `refitAccelerator` | O(T) for BVH with unchanged triangle count | Keeps BVH topology; kd-tree/brute rebuild |
| `trace` / `cast` | O(log T + hits) average, O(T) worst | Brute is O(T) |
| `traceShadow` / `occluded` | O(log T) average to first hit | Any-hit traversal |
| `buildBSP` / `visibility` | O(T log T) typical build; O(nodes + fragments) traversal | Rebuilt lazily after scene edits |
| `addParticle` / `removeParticle` / `moveParticle` | O(1) expected | Delegated to `SpatialHash` |
| `stepParticles` | O(P) | Integrate + one hash rebuild |
| `particleNeighbors` / `particlesWithin` | O(1 + q) expected | 27-cell neighborhood at the default radius |
| `nearestParticles` | O(P) | `SpatialHash.nearest` scans linearly in 3-D |
| `subdivideMesh(meshId)` | O(V + F) | One Loop iteration + mesh replacement |
| `decimateMesh(meshId, options)` | O(F log F) typical | Stale heap entries skipped with per-vertex version counters |
| `validate` | O(n + T + P + built caches) | Synchronizes a stale tracer/BSP before checking |
| `serialize` / `deserialize` | O(n + meshes + P) | Derived accelerators/BSP are rebuilt lazily |
| Space | O(n + meshes + T + P) | One stored copy per mesh plus cached world triangles |

**Caching.** The scene and particle field are authoritative. Scene edits only bump a version;
the next bounds/triangle query pays O(n)/O(V + F), and the next ray query refits a BVH in O(T)
when only transforms changed (triangle count unchanged) or rebuilds otherwise. BSP visibility is
recompiled on the next order query after an edit. `GraphicsSolver` also implements
`Container<SceneNode>` over the scene's user nodes with fail-fast snapshot iterators.

## Validation and benchmarks

- `tests/unit/graphics.test.ts` differential-tests random rays against a brute triangle loop for
  BVH (`sah`, `median`, `lbvh`), kd-tree, and brute tracers, checks shadow/any-hit behavior,
  backface culling, instancing transforms, BVH refit under transform animation, BSP painter order
  and its reverse, spatial-hash neighbor queries against brute force, particle stepping, Loop
  subdivision, planar-graph conversion, edge-collapse decimation invariants, solver caching,
  serialization, and container fail-fast behavior.
- `npm run benchmark:graphics` (default 300 box instances = 3600 triangles, 3000 rays) reports
  scene extraction/cull/render-order timings, BVH/kd build times, primary and shadow rays per
  second versus brute force, BVH refit cost per animation frame, BSP build/order time, particle
  rebuild/query/step timings, and Loop subdivision/decimation timings. Pass instance and ray counts
  as arguments to resize.
