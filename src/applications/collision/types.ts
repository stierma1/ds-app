/** A 3-D vector `[x, y, z]`. */
export type Vec3 = readonly [number, number, number];

/** Unit quaternion `[x, y, z, w]` describing an orientation. */
export type Quat = readonly [number, number, number, number];

/** Closed axis-aligned bounding box. */
export interface Aabb {
  readonly min: Vec3;
  readonly max: Vec3;
}

/** Sphere of radius `radius` centred on the body origin. */
export interface SphereShape {
  readonly type: "sphere";
  readonly radius: number;
}

/** Oriented box with half-extents `halfExtents` in the body's local frame. */
export interface BoxShape {
  readonly type: "box";
  readonly halfExtents: Vec3;
}

/** Capsule: a line segment of length `2 * halfHeight` along local Y, swept by `radius`. */
export interface CapsuleShape {
  readonly type: "capsule";
  readonly radius: number;
  readonly halfHeight: number;
}

/** Convex hull of `vertices` in the body's local frame (no triangulation required). */
export interface ConvexShape {
  readonly type: "convex";
  readonly vertices: readonly Vec3[];
}

/** One triangle of three local-space vertices. */
export interface TriangleShape {
  readonly type: "triangle";
  readonly vertices: readonly Vec3[];
}

/** Concave triangle mesh; triangles index `vertices` and are tested through a per-mesh BVH. */
export interface MeshShape {
  readonly type: "mesh";
  readonly vertices: readonly Vec3[];
  readonly triangles: readonly (readonly [number, number, number])[];
}

/** Every primitive understood by the narrow phase. */
export type CollisionShape =
  | SphereShape
  | BoxShape
  | CapsuleShape
  | ConvexShape
  | TriangleShape
  | MeshShape;

/** Shape types as a string union. */
export type CollisionShapeType = CollisionShape["type"];

/** Body description accepted by `CollisionSolver.add`. */
export interface BodyInput {
  /** Explicit unique id; generated when omitted. */
  readonly id?: string;
  readonly shape: CollisionShape;
  /** World-space position of the shape origin; defaults to `[0, 0, 0]`. */
  readonly position?: Vec3;
  /** Linear velocity in world units per second; defaults to `[0, 0, 0]`. */
  readonly velocity?: Vec3;
  /** World-space orientation quaternion; defaults to identity. */
  readonly rotation?: Quat;
  /** Angular velocity in radians per second (axis * angle); defaults to zero. */
  readonly angularVelocity?: Vec3;
  /** Static bodies are not integrated by `step`; defaults to `false`. */
  readonly isStatic?: boolean;
}

/** Partial update accepted by `CollisionSolver.update`. */
export interface BodyPatch {
  readonly shape?: CollisionShape;
  readonly position?: Vec3;
  readonly velocity?: Vec3;
  readonly rotation?: Quat;
  readonly angularVelocity?: Vec3;
  readonly isStatic?: boolean;
}

/** Immutable snapshot of a body held by the solver. */
export interface CollisionBody {
  readonly id: string;
  readonly shape: CollisionShape;
  readonly position: Vec3;
  readonly velocity: Vec3;
  readonly rotation: Quat;
  readonly angularVelocity: Vec3;
  readonly isStatic: boolean;
  /** Current world-space AABB (conservative for convex hulls and meshes). */
  readonly aabb: Aabb;
}

/** A body id or a body snapshot returned by the solver. */
export type BodyRef = string | CollisionBody;

/** One overlapping pair reported by the narrow phase. `normal` is unit length from `a` to `b`. */
export interface Contact {
  readonly a: string;
  readonly b: string;
  /** Unit contact normal pointing from `a` toward `b`. */
  readonly normal: Vec3;
  /** Representative point in world space, midway between the support witnesses. */
  readonly point: Vec3;
  /** Non-negative penetration depth along `normal`. */
  readonly depth: number;
}

/** Geometry-only contact between two shapes, in the convention of {@link Contact}. */
export interface ShapeContact {
  /** Unit normal from the first shape to the second. */
  readonly normal: Vec3;
  readonly point: Vec3;
  readonly depth: number;
}

/** Result of a continuous (swept) pair query at the time of first touch. */
export interface ContinuousHit {
  /** Earliest time in `[0, maxTime]` at which the shapes touch. */
  readonly time: number;
  readonly normal: Vec3;
  readonly point: Vec3;
  readonly depth: number;
}

/** Continuous hit annotated with the pair ids, sorted by time by `continuousContacts`. */
export interface ContinuousContact extends ContinuousHit {
  readonly a: string;
  readonly b: string;
}

/** Separating distance between two convex shapes (zero when they overlap or touch). */
export interface GjkResult {
  readonly intersects: boolean;
  readonly distance: number;
  /** Closest point on shape A. */
  readonly pointA: Vec3;
  /** Closest point on shape B. */
  readonly pointB: Vec3;
  /** Unit vector from A to B along the closest points. */
  readonly normal: Vec3;
}

/** Penetration reported by EPA for two overlapping convex shapes. */
export interface PenetrationResult {
  /** Unit normal from A to B. */
  readonly normal: Vec3;
  readonly depth: number;
  readonly point: Vec3;
  readonly pointA: Vec3;
  readonly pointB: Vec3;
}

/** Broad-phase algorithms available to the solver. */
export type BroadPhaseKind =
  | "sweep-and-prune"
  | "bvh"
  | "spatial-hash"
  | "octree"
  | "brute";

/** BVH build strategy for the `bvh` broad phase. */
export type BvhBuildKind = "sah" | "median" | "lbvh";

/** Construction options for `CollisionSolver`. */
export interface CollisionSolverOptions {
  /** Broad-phase structure; defaults to `"sweep-and-prune"`. */
  readonly broadPhase?: BroadPhaseKind;
  /** Spatial-hash cell size; defaults to the largest current box extent. */
  readonly cellSize?: number;
  /** BVH build strategy; defaults to `"sah"`. */
  readonly bvhBuild?: BvhBuildKind;
  /** BVH leaf capacity; defaults to 4. */
  readonly bvhLeafSize?: number;
  /** Refit frames before the BVH broad phase is rebuilt; defaults to 8. */
  readonly bvhRebuildInterval?: number;
  /** Pair-count factor (`pairs > factor * n`) that flags a stale BVH for rebuild; defaults to 8. */
  readonly bvhRebuildPairFactor?: number;
  /** Fixed octree universe; derived from the bodies when omitted. */
  readonly octreeBounds?: Aabb;
  /** Octree maximum subdivision depth; defaults to 12. */
  readonly octreeMaxDepth?: number;
  /** Octree leaf capacity; defaults to 8. */
  readonly octreeLeafCapacity?: number;
  /** Geometric tolerance used by touching tests; defaults to `1e-9`. */
  readonly tolerance?: number;
  /** Maximum conservative-advancement iterations for one TOI query; defaults to 96. */
  readonly continuousIterations?: number;
}

/** Per-step options. */
export interface StepOptions {
  /** Skip integrating positions and only refresh the collision state. */
  readonly detectOnly?: boolean;
}

/** Options for `KineticSweep`. */
export interface KineticSweepOptions {
  /** Relative tolerance forwarded to each Part 31 `KineticSortedList`; defaults to `1e-9`. */
  readonly epsilon?: number;
}

/** Entry supplied to `KineticSweep.insert`. */
export interface KineticSweepEntry {
  readonly id: string;
  readonly aabb: Aabb;
  readonly velocity: Vec3;
}

/** Normalized input for the standalone convex tests. */
export interface ShapeTransform {
  readonly position: Vec3;
  readonly rotation: Quat;
}
