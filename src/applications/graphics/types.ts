import type { RandomSource } from "../../core/index.ts";
import type { EditableMesh } from "./mesh.ts";

/** A 3-D vector. */
export type Vec3 = readonly [number, number, number];

/** A row-major 4x4 affine matrix (16 finite numbers). */
export type Mat4 = readonly number[];

/** Declarative local transform: `T * Rz * Ry * Rx * S`. */
export interface TransformDescriptor {
  /** Translation in world/parent units. */
  translate?: Vec3;
  /** Euler rotation in radians (x, y, z), applied in X, then Y, then Z order. */
  rotate?: Vec3;
  /** Uniform or per-axis scale. */
  scale?: Vec3 | number;
}

/** A transform accepted by scene and node APIs: a 4x4 matrix or a TRS descriptor. */
export type TransformInput = Mat4 | TransformDescriptor;

/** Closed axis-aligned bounding box. */
export interface Aabb {
  min: Vec3;
  max: Vec3;
}

/** Oriented plane `dot(normal, point) + d = 0`; the frustum interior has `>= 0`. */
export interface Plane3 {
  normal: Vec3;
  d: number;
}

/** A view frustum as six inward-facing planes (near, far, left, right, bottom, top). */
export interface Frustum {
  planes: readonly Plane3[];
}

/** A perspective camera used for culling and ray generation. */
export interface Camera {
  position: Vec3;
  /** Look-at point; ignored when `forward` is supplied. */
  target?: Vec3;
  /** Explicit view direction; wins over `target`. */
  forward?: Vec3;
  /** Up hint; defaults to `[0, 1, 0]`. */
  up?: Vec3;
  /** Vertical field of view in radians; defaults to `PI / 3`. */
  fovY?: number;
  /** Width divided by height; defaults to `1`. */
  aspect?: number;
  /** Near clip distance; defaults to `0.1`. */
  near?: number;
  /** Far clip distance; defaults to `1000`. */
  far?: number;
}

/** Scene node kinds. Groups have children, meshes and instances reference shared geometry. */
export type SceneNodeKind = "group" | "mesh" | "instance";

/** Read-only description of one node in a {@link Scene}. */
export interface SceneNode {
  readonly id: string;
  readonly kind: SceneNodeKind;
  readonly name?: string;
  readonly meshId?: string;
  readonly materialId: string;
  readonly parentId: string | null;
  readonly localTransform: Mat4;
  readonly visible: boolean;
}

/** Options shared by scene node creation methods. */
export interface AddNodeOptions {
  /** Explicit node id; defaults to a generated id. */
  id?: string;
  /** Optional human-readable name. */
  name?: string;
  /** Parent node or id; defaults to the scene root group. */
  parent?: SceneNode | string;
  /** Local transform; defaults to identity. */
  transform?: TransformInput;
  /** Initial visibility; defaults to `true`. */
  visible?: boolean;
  /** Material override id; defaults to the mesh material or `"default"`. */
  materialId?: string;
}

/** Material state used for hit reporting and pipeline-change-minimizing render order. */
export interface Material {
  readonly id: string;
  /** Renderer pipeline/state key; defaults to the material id. */
  readonly pipeline?: string | number;
  /** Optional linear RGB color. */
  readonly color?: Vec3;
  /** Optional opacity in `[0, 1]`. */
  readonly opacity?: number;
  /** Whether the renderer treats both sides as visible. */
  readonly doubleSided?: boolean;
}

/** Input for a triangle mesh; vertices are local-space and triangles are index triples. */
export interface MeshInput {
  /** Mesh id; defaults to a generated id. */
  id?: string;
  vertices: readonly Vec3[];
  triangles: readonly (readonly [number, number, number])[];
  /** Default material id; defaults to `"default"`. */
  materialId?: string;
}

/** Validated immutable triangle mesh with cached local bounds. */
export interface Mesh {
  readonly id: string;
  readonly vertices: readonly Vec3[];
  readonly triangles: readonly (readonly [number, number, number])[];
  readonly materialId: string;
  readonly bounds: Aabb;
}

/** One world-space triangle ready for BSP compilation and ray tracing. */
export interface WorldTriangle {
  /** Zero-based position in the scene's world triangle list. */
  readonly index: number;
  readonly a: Vec3;
  readonly b: Vec3;
  readonly c: Vec3;
  readonly normal: Vec3;
  readonly bounds: Aabb;
  readonly meshId: string;
  readonly nodeId: string;
  readonly materialId: string;
  /** Index into the source mesh's triangle array. */
  readonly triangleIndex: number;
}

/** A visible renderable leaf produced by frustum culling. */
export interface RenderItem {
  nodeId: string;
  meshId: string;
  materialId: string;
  bounds: Aabb;
  worldMatrix: Mat4;
  /** Squared distance from the camera position to the bounds center. */
  depthSquared: number;
}

/** Ordering policy for {@link Scene.renderOrder}. */
export type RenderOrderMode = "material" | "front-to-back" | "back-to-front";

/** Ray origin and direction. Directions are normalized by the tracer. */
export interface Ray {
  origin: Vec3;
  direction: Vec3;
}

/** Nearest ray-triangle hit. `t` is Euclidean distance because directions are normalized. */
export interface RayHit {
  t: number;
  point: Vec3;
  /** Unit geometric normal oriented against the ray. */
  normal: Vec3;
  /** Barycentric coordinate of vertex `b`. */
  u: number;
  /** Barycentric coordinate of vertex `c`. */
  v: number;
  /** True when the ray hit the triangle's front (winding-normal) side. */
  frontFace: boolean;
  triangle: WorldTriangle;
  triangleIndex: number;
  meshId: string;
  nodeId: string;
  materialId: string;
}

/** Per-query ray tracing controls. */
export interface RayTraceOptions {
  maxDistance?: number;
  /** Stop at the first hit instead of finding the nearest one (shadow rays). */
  anyHit?: boolean;
  cullBackfaces?: boolean;
  ignoreNodeId?: string;
  ignoreMeshId?: string;
}

/** Available ray acceleration structures. */
export type GraphicsAccelerator = "bvh" | "kd" | "brute";

/** BVH build strategy names mirrored from Part 20. */
export type GraphicsBVHBuild = "sah" | "median" | "lbvh";

/** Construction options for {@link RayTracer}. */
export interface RayTracerOptions {
  accelerator?: GraphicsAccelerator;
  build?: GraphicsBVHBuild;
  leafSize?: number;
  cullBackfaces?: boolean;
  /** Maximum triangles per kd-tree leaf; defaults to 4. */
  kdLeafSize?: number;
}

/** BSP visibility ordering options. */
export interface BSPVisibilityOptions {
  splitter?: "first" | "random" | "best" | "longest";
  epsilon?: number;
  rng?: RandomSource | number;
}

/** Particle stored by the dynamic spatial hash. */
export interface Particle {
  readonly id: string;
  readonly position: Vec3;
  readonly velocity: Vec3;
  readonly radius: number;
  readonly data?: unknown;
}

/** Accepted particle input. */
export interface ParticleInput {
  id?: string;
  position: Vec3;
  velocity?: Vec3;
  radius?: number;
  data?: unknown;
}

/** Construction options for the particle field. */
export interface ParticleFieldOptions {
  /** Cell edge length; defaults to the particle diameter or `1`. */
  cellSize?: number;
  /** Object diameter; sets the cell size when supplied. */
  diameter?: number;
  /** Default particle radius; defaults to half the diameter. */
  radius?: number;
}

/** One neighbor returned by a particle radius query. */
export interface ParticleNeighbor {
  particle: Particle;
  distance: number;
}

/** Connected triangle mesh used by mesh processing operations. */
export interface EditableMeshData {
  vertices: Vec3[];
  triangles: [number, number, number][];
}

/** Edge-collapse decimation controls. */
export interface DecimateOptions {
  /** Stop once the active triangle count reaches this value. */
  targetTriangles?: number;
  /** Stop once the active vertex count reaches this value. */
  targetVertices?: number;
  /** Maximum accepted collapses; defaults to unlimited. */
  maxCollapses?: number;
  /** Reject collapses whose quadric error exceeds this value. */
  maxError?: number;
}

/** Result of {@link EditableMesh.decimate}. */
export interface DecimateResult {
  mesh: EditableMesh;
  collapses: number;
  removedTriangles: number;
  maxError: number;
  /** Original vertex index -> surviving vertex index (or `-1` when collapsed). */
  vertexMap: number[];
}

/** Construction options for {@link GraphicsSolver}. */
export interface GraphicsSolverOptions {
  accelerator?: GraphicsAccelerator;
  build?: GraphicsBVHBuild;
  leafSize?: number;
  kdLeafSize?: number;
  cullBackfaces?: boolean;
  bsp?: BSPVisibilityOptions;
  particles?: ParticleFieldOptions;
  /** Optional initial scene; the solver takes ownership of it. */
  scene?: SceneContract;
}

/** Structural scene surface consumed by the solver without a circular type import. */
export interface SceneContract {
  readonly version: number;
  readonly size: number;
  worldTriangles(includeHidden?: boolean): WorldTriangle[];
}
