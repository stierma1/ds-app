import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import {
  BvhBroadPhase,
  BruteBroadPhase,
  OctreeBroadPhase,
  SpatialHashBroadPhase,
  SweepAndPruneBroadPhase,
} from "./broad-phase.ts";
import type { BroadPhase, BroadPhaseEntry } from "./broad-phase.ts";
import { KineticSweep } from "./kinetic-sweep.ts";
import {
  aabbIntersects,
  integrateQuat,
  lengthVec3,
  readAabb,
  readQuat,
  readVec3,
  subVec3,
  unionAabb,
} from "./math.ts";
import { MeshIndex } from "./mesh-index.ts";
import {
  collideConvexShapes,
  gjkDistance,
} from "./narrow-phase.ts";
import {
  normalizeShape,
  shapeBoundingRadius,
  shapeWorldAabb,
} from "./shapes.ts";
import type {
  Aabb,
  BodyInput,
  BodyPatch,
  BodyRef,
  BroadPhaseKind,
  BvhBuildKind,
  CollisionBody,
  CollisionShape,
  CollisionSolverOptions,
  Contact,
  ContinuousContact,
  ContinuousHit,
  Quat,
  ShapeContact,
  StepOptions,
  Vec3,
} from "./types.ts";

interface ResolvedOptions {
  readonly broadPhase: BroadPhaseKind;
  readonly cellSize?: number;
  readonly bvhBuild: BvhBuildKind;
  readonly bvhLeafSize: number;
  readonly bvhRebuildInterval: number;
  readonly bvhRebuildPairFactor: number;
  readonly octreeBounds?: Aabb;
  readonly octreeMaxDepth: number;
  readonly octreeLeafCapacity: number;
  readonly tolerance: number;
  readonly continuousIterations: number;
}

interface BodyRecord {
  body: CollisionBody;
  readonly seq: number;
  revision: number;
  meshIndex: MeshIndex | null;
}

const BROAD_PHASES: readonly BroadPhaseKind[] = [
  "sweep-and-prune",
  "bvh",
  "spatial-hash",
  "octree",
  "brute",
];
const BVH_BUILDS: readonly BvhBuildKind[] = ["sah", "median", "lbvh"];
const IDENTITY: Quat = [0, 0, 0, 1];
const ZERO: Vec3 = [0, 0, 0];

function assertObject<T extends object>(value: T, name: string): T {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value;
}

function resolveOptions(options: CollisionSolverOptions): ResolvedOptions {
  assertObject(options, "CollisionSolver options");
  const broadPhase = options.broadPhase ?? "sweep-and-prune";
  if (!BROAD_PHASES.includes(broadPhase)) {
    throw new TypeError(`unknown broad phase ${String(broadPhase)}`);
  }
  const bvhBuild = options.bvhBuild ?? "sah";
  if (!BVH_BUILDS.includes(bvhBuild)) {
    throw new TypeError(`unknown BVH build ${String(bvhBuild)}`);
  }
  const cellSize = options.cellSize;
  if (
    cellSize !== undefined &&
    (typeof cellSize !== "number" || !Number.isFinite(cellSize))
  ) {
    throw new TypeError("cellSize must be a finite number");
  }
  if (cellSize !== undefined && cellSize <= 0) {
    throw new RangeError("cellSize must be positive");
  }
  const integerField = (
    value: number | undefined,
    name: string,
    fallback: number,
    minimum: number,
  ): number => {
    if (value === undefined) return fallback;
    if (typeof value !== "number" || !Number.isInteger(value)) {
      throw new TypeError(`${name} must be an integer`);
    }
    if (value < minimum) {
      throw new RangeError(`${name} must be at least ${minimum}`);
    }
    return value;
  };
  const bvhLeafSize = integerField(options.bvhLeafSize, "bvhLeafSize", 4, 1);
  const bvhRebuildInterval = integerField(
    options.bvhRebuildInterval,
    "bvhRebuildInterval",
    8,
    1,
  );
  const bvhRebuildPairFactor = options.bvhRebuildPairFactor ?? 8;
  if (
    typeof bvhRebuildPairFactor !== "number" ||
    !Number.isFinite(bvhRebuildPairFactor) ||
    bvhRebuildPairFactor <= 0
  ) {
    throw new RangeError("bvhRebuildPairFactor must be positive and finite");
  }
  const octreeBounds = options.octreeBounds === undefined
    ? undefined
    : readAabb(options.octreeBounds, "octreeBounds");
  const octreeMaxDepth = integerField(
    options.octreeMaxDepth,
    "octreeMaxDepth",
    12,
    0,
  );
  if (octreeMaxDepth > 30) {
    throw new RangeError("octreeMaxDepth must not exceed 30");
  }
  const octreeLeafCapacity = integerField(
    options.octreeLeafCapacity,
    "octreeLeafCapacity",
    8,
    1,
  );
  const tolerance = options.tolerance ?? 1e-9;
  if (typeof tolerance !== "number" || !Number.isFinite(tolerance)) {
    throw new TypeError("tolerance must be a finite number");
  }
  if (tolerance < 0) {
    throw new RangeError("tolerance must be non-negative");
  }
  const continuousIterations = integerField(
    options.continuousIterations,
    "continuousIterations",
    96,
    1,
  );
  return {
    broadPhase,
    ...(cellSize === undefined ? {} : { cellSize }),
    bvhBuild,
    bvhLeafSize,
    bvhRebuildInterval,
    bvhRebuildPairFactor,
    ...(octreeBounds === undefined ? {} : { octreeBounds }),
    octreeMaxDepth,
    octreeLeafCapacity,
    tolerance,
    continuousIterations,
  };
}

function parseBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

type MutableSolverOptions = {
  -readonly [K in keyof CollisionSolverOptions]: CollisionSolverOptions[K];
};

function parseSolverOptions(raw: Record<string, unknown>): CollisionSolverOptions {
  const options: MutableSolverOptions = {};
  if (raw.broadPhase !== undefined) {
    if (
      typeof raw.broadPhase !== "string" ||
      !BROAD_PHASES.includes(raw.broadPhase as BroadPhaseKind)
    ) {
      throw new TypeError(`unknown broad phase ${String(raw.broadPhase)}`);
    }
    options.broadPhase = raw.broadPhase as BroadPhaseKind;
  }
  if (raw.bvhBuild !== undefined) {
    if (
      typeof raw.bvhBuild !== "string" ||
      !BVH_BUILDS.includes(raw.bvhBuild as BvhBuildKind)
    ) {
      throw new TypeError(`unknown BVH build ${String(raw.bvhBuild)}`);
    }
    options.bvhBuild = raw.bvhBuild as BvhBuildKind;
  }
  if (raw.cellSize !== undefined) {
    const cellSize = readNumber(raw, "cellSize");
    if (cellSize <= 0) {
      throw new RangeError("cellSize must be positive");
    }
    options.cellSize = cellSize;
  }
  for (const key of [
    "bvhLeafSize",
    "bvhRebuildInterval",
    "octreeMaxDepth",
    "octreeLeafCapacity",
    "continuousIterations",
  ] as const) {
    if (raw[key] !== undefined) {
      const value = readNumber(raw, key);
      if (!Number.isInteger(value)) {
        throw new TypeError(`${key} must be an integer`);
      }
      options[key] = value;
    }
  }
  if (raw.bvhRebuildPairFactor !== undefined) {
    options.bvhRebuildPairFactor = readNumber(raw, "bvhRebuildPairFactor");
  }
  if (raw.tolerance !== undefined) {
    options.tolerance = readNumber(raw, "tolerance");
  }
  if (raw.octreeBounds !== undefined && raw.octreeBounds !== null) {
    options.octreeBounds = readAabb(raw.octreeBounds, "octreeBounds");
  }
  return options;
}

function parseBodyInput(input: BodyInput, fallbackId?: string): {
  id: string;
  shape: CollisionShape;
  position: Vec3;
  velocity: Vec3;
  rotation: Quat;
  angularVelocity: Vec3;
  isStatic: boolean;
} {
  assertObject(input, "body input");
  const rawId = input.id ?? fallbackId;
  if (typeof rawId !== "string" || rawId.length === 0) {
    throw new TypeError("body id must be a non-empty string");
  }
  const shape = normalizeShape(input.shape);
  const position = input.position === undefined ? ZERO : readVec3(input.position, "position");
  const velocity = input.velocity === undefined ? ZERO : readVec3(input.velocity, "velocity");
  const rotation = input.rotation === undefined ? IDENTITY : readQuat(input.rotation, "rotation");
  const angularVelocity = input.angularVelocity === undefined
    ? ZERO
    : readVec3(input.angularVelocity, "angularVelocity");
  const isStatic = input.isStatic === undefined
    ? false
    : parseBoolean(input.isStatic, "isStatic");
  return { id: rawId, shape, position, velocity, rotation, angularVelocity, isStatic };
}

function makeBody(
  id: string,
  shape: CollisionShape,
  position: Vec3,
  velocity: Vec3,
  rotation: Quat,
  angularVelocity: Vec3,
  isStatic: boolean,
): CollisionBody {
  return {
    id,
    shape,
    position,
    velocity,
    rotation,
    angularVelocity,
    isStatic,
    aabb: shapeWorldAabb(shape, position, rotation),
  };
}

function bodyAtTime(
  body: CollisionBody,
  time: number,
): { position: Vec3; rotation: Quat } {
  return {
    position: [
      body.position[0] + body.velocity[0] * time,
      body.position[1] + body.velocity[1] * time,
      body.position[2] + body.velocity[2] * time,
    ],
    rotation: integrateQuat(body.rotation, body.angularVelocity, time),
  };
}

/**
 * Stateful A8 collision solver.
 *
 * The solver owns an insertion-ordered set of rigid bodies with shapes, transforms, and linear
 * and angular velocities. It composes the repository's structures rather than reimplementing them:
 *
 * - Broad phase: Part 1 `ArrayList` insertion-sorted endpoint lists (sweep and prune), Part 20
 *   `BVH` with refit/rebuild, Part 15 `SpatialHash` (uniform grid), Part 18 `Octree` (loose world
 *   geometry), or a brute-force reference. All return the same deterministic pair list.
 * - Narrow phase: analytic sphere-sphere, sphere-box, oriented box-box SAT, capsule tests,
 *   triangle-triangle SAT, and GJK/EPA for arbitrary convex shapes. Concave meshes keep a lazy
 *   per-mesh Part 20 `BVH` over world triangles (refit in O(T) after a transform edit) so mesh
 *   queries visit only candidate triangles.
 * - Continuous collision: linear/angular motion is swept by conservative advancement on the GJK
 *   distance; exact analytic TOI for the sphere/box example falls out of one advancement step.
 *   `createKineticSweep()` builds three Part 31 `KineticSortedList` endpoint orders for exact
 *   trajectories between events.
 *
 * **State and caching.** Bodies are authoritative. Geometry edits mark the broad phase and contact
 * cache dirty; they are recomputed lazily by `candidatePairs()`/`contacts()` or eagerly by
 * `detect()`/`step()`. A static broad-phase structure keeps its topology across frames: BVH refits
 * in O(n) and rebuilds only when bodies enter/leave, after a refit interval, or when pair count
 * exceeds a quality factor.
 *
 * **Performance summary** (`n` bodies, `p` candidate pairs, `c` contacts, `k` exact candidates, `T`
 * triangles in a mesh, `i` GJK/EPA iterations, `e` kinetic events):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `add` / `remove` / `setPosition` / `setRotation` | O(1) plus O(V) shape validation; mesh edit marks its BVH for O(T) refit | Invalidates caches lazily |
 * | `setVelocity` / `setStatic` | O(1) | Does not move bodies |
 * | `step(dt)` | O(n) integration + one broad phase + O(p·i) narrow phase | Sweep-and-prune O(n + swaps); BVH O(n) refit + self-overlap; hash/octree O(n + cells + pairs) |
 * | `candidatePairs` | O(n + swaps) / O(n) refit / O(n log n) rebuild depending on broad phase | Cached until the next edit or step |
 * | `contacts` / `detect` | O(p·i + mesh queries) | Cached; `contacts()` recomputes only when dirty |
 * | `narrowPhase` / `test` | O(1) primitives, O(i) GJK/EPA, O(log T + k + k·i) mesh | Mesh queries use the per-mesh BVH |
 * | `distance` | O(i) convex; O(T²) brute for meshes | GJK separating distance |
 * | `timeOfImpact` | O(steps·i) convex conservative advancement; O(1) analytic sphere/box | `steps ≤ continuousIterations` |
 * | `sweepPair` / `continuousContacts(dt)` | O(steps·i) per swept candidate | Swept AABB broad phase + TOI |
 * | `createKineticSweep` | O(n log n) build; O(e log n) to advance; O(n + overlaps) pairs | Part 31 kinetic endpoint lists |
 * | `query` | O(n) | Linear AABB filter |
 * | `validate` | O(n + T + built structures) | Checks bodies, AABBs, mesh BVHs, cached pairs/contacts |
 * | `serialize` / `deserialize` | O(n + shape vertices) | Caches and BVHs rebuild lazily |
 * | Space | O(n + p + mesh triangles) | One mesh BVH per mesh body |
 */
export class CollisionSolver extends ContainerBase<CollisionBody> {
  private readonly options: ResolvedOptions;
  private readonly records = new Map<string, BodyRecord>();
  private readonly broadPhaseImpl: BroadPhase;
  private candidates: Array<[string, string]> = [];
  private cachedContacts: Contact[] = [];
  private broadDirty = true;
  private contactsDirty = true;
  private nextSeq = 0;
  private nextBodyNumber = 1;
  private _time = 0;
  private _frame = 0;

  /** O(1): validates options and creates the configured broad-phase structure. */
  constructor(options: CollisionSolverOptions = {}) {
    super();
    this.options = resolveOptions(options);
    this.broadPhaseImpl = this.createBroadPhase(this.options, this.options.tolerance);
  }

  private createBroadPhase(
    options: ResolvedOptions,
    tolerance: number,
  ): BroadPhase {
    switch (options.broadPhase) {
      case "sweep-and-prune":
        return new SweepAndPruneBroadPhase(tolerance);
      case "bvh":
        return new BvhBroadPhase({
          tolerance,
          build: options.bvhBuild,
          leafSize: options.bvhLeafSize,
          rebuildInterval: options.bvhRebuildInterval,
          rebuildPairFactor: options.bvhRebuildPairFactor,
        });
      case "spatial-hash":
        return new SpatialHashBroadPhase({
          tolerance,
          ...(options.cellSize === undefined ? {} : { cellSize: options.cellSize }),
        });
      case "octree":
        return new OctreeBroadPhase({
          tolerance,
          ...(options.octreeBounds === undefined ? {} : { octreeBounds: options.octreeBounds }),
          octreeMaxDepth: options.octreeMaxDepth,
          octreeLeafCapacity: options.octreeLeafCapacity,
        });
      case "brute":
        return new BruteBroadPhase(tolerance);
    }
  }

  /** O(1): configured broad-phase algorithm. */
  get broadPhase(): BroadPhaseKind {
    return this.options.broadPhase;
  }

  /** O(1): alias for {@link broadPhase}. */
  get broadPhaseKind(): BroadPhaseKind {
    return this.options.broadPhase;
  }

  /** O(1): alias for {@link broadPhaseKind}. */
  get broadPhaseName(): BroadPhaseKind {
    return this.options.broadPhase;
  }

  /** O(1): accumulated simulation time advanced by `step`. */
  get time(): number {
    return this._time;
  }

  /** O(1): number of `step` calls so far. */
  get frame(): number {
    return this._frame;
  }

  /** O(1): number of cached candidate pairs from the last broad-phase pass. */
  get candidateCount(): number {
    return this.candidates.length;
  }

  /** O(1): number of cached contacts from the last narrow-phase pass. */
  get lastContactCount(): number {
    return this.cachedContacts.length;
  }

  /** O(1): tolerance used for touching tests. */
  get tolerance(): number {
    return this.options.tolerance;
  }

  /** O(1): returns the immutable body snapshot, or `undefined` when absent. */
  get(id: string): CollisionBody | undefined {
    return this.records.get(id)?.body;
  }

  /** O(1): membership test. */
  has(id: string): boolean {
    return this.records.has(id);
  }

  /**
   * O(1) plus O(V) shape validation and AABB computation: adds a body and returns its snapshot.
   * Throws RangeError for duplicate ids and TypeError/RangeError for malformed inputs.
   */
  add(input: BodyInput): CollisionBody {
    let id: string | undefined = input?.id;
    if (id === undefined) {
      do {
        id = `body-${this.nextBodyNumber++}`;
      } while (this.records.has(id));
    } else if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("body id must be a non-empty string");
    }
    if (this.records.has(id)) {
      throw new RangeError(`body ${id} already exists`);
    }
    const parsed = parseBodyInput(input, id);
    if (this.records.has(parsed.id)) {
      throw new RangeError(`body ${parsed.id} already exists`);
    }
    const body = makeBody(
      parsed.id,
      parsed.shape,
      parsed.position,
      parsed.velocity,
      parsed.rotation,
      parsed.angularVelocity,
      parsed.isStatic,
    );
    const record: BodyRecord = {
      body,
      seq: this.nextSeq++,
      revision: 0,
      meshIndex: parsed.shape.type === "mesh" ? new MeshIndex(parsed.shape) : null,
    };
    this.records.set(parsed.id, record);
    this._size++;
    this.markDirty();
    this.touch();
    return body;
  }

  /** Alias for {@link add}. */
  addBody(input: BodyInput): CollisionBody {
    return this.add(input);
  }

  /** O(1): removes a body by id or snapshot; returns false when it does not exist. */
  remove(ref: BodyRef): boolean {
    const id = this.resolveId(ref);
    if (!this.records.has(id)) {
      return false;
    }
    this.records.delete(id);
    this._size--;
    this.markDirty();
    this.touch();
    return true;
  }

  /** Alias for {@link remove}. */
  delete(ref: BodyRef): boolean {
    return this.remove(ref);
  }

  /** Alias for {@link remove}. */
  removeBody(ref: BodyRef): boolean {
    return this.remove(ref);
  }

  /**
   * O(1) plus O(V) validation: applies a partial update and returns the new snapshot, or
   * `undefined` when the body is unknown. Geometry changes bump the record revision so a mesh BVH
   * refits on the next query.
   */
  update(ref: BodyRef, patch: BodyPatch): CollisionBody | undefined {
    const id = this.resolveId(ref);
    const record = this.records.get(id);
    if (record === undefined) {
      return undefined;
    }
    assertObject(patch, "body patch");
    const previous = record.body;
    const shape = patch.shape === undefined
      ? previous.shape
      : normalizeShape(patch.shape);
    const position = patch.position === undefined
      ? previous.position
      : readVec3(patch.position, "position");
    const velocity = patch.velocity === undefined
      ? previous.velocity
      : readVec3(patch.velocity, "velocity");
    const rotation = patch.rotation === undefined
      ? previous.rotation
      : readQuat(patch.rotation, "rotation");
    const angularVelocity = patch.angularVelocity === undefined
      ? previous.angularVelocity
      : readVec3(patch.angularVelocity, "angularVelocity");
    const isStatic = patch.isStatic === undefined
      ? previous.isStatic
      : parseBoolean(patch.isStatic, "isStatic");
    const geometryChanged =
      patch.shape !== undefined ||
      patch.position !== undefined ||
      patch.rotation !== undefined;
    const body = makeBody(id, shape, position, velocity, rotation, angularVelocity, isStatic);
    record.body = body;
    if (patch.shape !== undefined && shape.type === "mesh") {
      record.meshIndex = new MeshIndex(shape);
    } else if (shape.type !== "mesh") {
      record.meshIndex = null;
    }
    if (geometryChanged) {
      record.revision++;
      this.markDirty();
    }
    this.touch();
    return body;
  }

  /** O(1) plus validation: moves a body to `position` (optionally setting `rotation`). */
  setPosition(ref: BodyRef, position: Vec3, rotation?: Quat): CollisionBody | undefined {
    return this.update(ref, rotation === undefined
      ? { position: readVec3(position, "position") }
      : { position: readVec3(position, "position"), rotation: readQuat(rotation, "rotation") });
  }

  /** O(1): changes linear velocity. */
  setVelocity(ref: BodyRef, velocity: Vec3): CollisionBody | undefined {
    return this.update(ref, { velocity: readVec3(velocity, "velocity") });
  }

  /** O(1): changes orientation. */
  setRotation(ref: BodyRef, rotation: Quat): CollisionBody | undefined {
    return this.update(ref, { rotation: readQuat(rotation, "rotation") });
  }

  /** O(1): changes angular velocity. */
  setAngularVelocity(ref: BodyRef, angularVelocity: Vec3): CollisionBody | undefined {
    return this.update(ref, { angularVelocity: readVec3(angularVelocity, "angularVelocity") });
  }

  /** O(1): toggles static state. */
  setStatic(ref: BodyRef, isStatic: boolean): CollisionBody | undefined {
    return this.update(ref, { isStatic: parseBoolean(isStatic, "isStatic") });
  }

  /** O(n): body snapshots in insertion order. */
  override toArray(): CollisionBody[] {
    const result: CollisionBody[] = [];
    for (const record of this.records.values()) {
      result.push(record.body);
    }
    return result;
  }

  /** O(n) snapshot iterator; mutations throw ConcurrentModificationError. */
  override [Symbol.iterator](): IterableIterator<CollisionBody> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): closest candidate pair list is refreshed lazily; see {@link candidatePairs}. */
  private markDirty(): void {
    this.broadDirty = true;
    this.contactsDirty = true;
  }

  private resolveId(ref: BodyRef): string {
    if (typeof ref === "string") {
      return ref;
    }
    if (ref === null || typeof ref !== "object" || typeof ref.id !== "string") {
      throw new TypeError("body reference must be an id or a body snapshot");
    }
    return ref.id;
  }

  private requireRecord(ref: BodyRef): BodyRecord {
    const id = this.resolveId(ref);
    const record = this.records.get(id);
    if (record === undefined) {
      throw new RangeError(`unknown body ${id}`);
    }
    return record;
  }

  private entries(): BroadPhaseEntry[] {
    const entries: BroadPhaseEntry[] = [];
    for (const [id, record] of this.records) {
      entries.push({ id, seq: record.seq, aabb: record.body.aabb });
    }
    return entries;
  }

  private updateBroadPhase(): void {
    if (!this.broadDirty) {
      return;
    }
    this.candidates = this.broadPhaseImpl.update(this.entries());
    this.broadDirty = false;
    // Candidates may have changed even if no geometry did (rare), so contacts follow.
    this.contactsDirty = true;
  }

  /**
   * O(n + broad-phase cost): refreshes the broad phase and returns the sorted candidate pairs
   * `[earlier, later]` by insertion order.
   */
  candidatePairs(): Array<[string, string]> {
    this.updateBroadPhase();
    return this.candidates.map(([a, b]) => [a, b]);
  }

  /** Alias for {@link candidatePairs}. */
  broadPhasePairs(): Array<[string, string]> {
    return this.candidatePairs();
  }

  /** Alias for {@link candidatePairs}. */
  pairs(): Array<[string, string]> {
    return this.candidatePairs();
  }

  private ensureMesh(record: BodyRecord): MeshIndex | null {
    if (record.meshIndex === null) {
      return null;
    }
    record.meshIndex.sync(
      record.body.position,
      record.body.rotation,
      record.revision,
    );
    return record.meshIndex;
  }

  private contactRecords(
    recordA: BodyRecord,
    recordB: BodyRecord,
    tolerance: number,
  ): ShapeContact | null {
    const bodyA = recordA.body;
    const bodyB = recordB.body;
    const shapeA = bodyA.shape;
    const shapeB = bodyB.shape;
    if (shapeA.type !== "mesh" && shapeB.type !== "mesh") {
      return collideConvexShapes(
        shapeA,
        bodyA.position,
        bodyA.rotation,
        shapeB,
        bodyB.position,
        bodyB.rotation,
        tolerance,
      );
    }
    if (shapeA.type === "mesh" && shapeB.type === "mesh") {
      const indexA = this.ensureMesh(recordA) as MeshIndex;
      const indexB = this.ensureMesh(recordB) as MeshIndex;
      return indexA.contactWithMesh(indexB, tolerance);
    }
    if (shapeA.type === "mesh") {
      const indexA = this.ensureMesh(recordA) as MeshIndex;
      return indexA.contactWithConvex(
        shapeB,
        bodyB.position,
        bodyB.rotation,
        bodyB.aabb,
        tolerance,
      );
    }
    const indexB = this.ensureMesh(recordB) as MeshIndex;
    const result = indexB.contactWithConvex(
      shapeA,
      bodyA.position,
      bodyA.rotation,
      bodyA.aabb,
      tolerance,
    );
    if (result === null) {
      return null;
    }
    return {
      normal: [-result.normal[0], -result.normal[1], -result.normal[2]],
      depth: result.depth,
      point: result.point,
    };
  }

  /**
   * O(1) primitives, O(i) GJK/EPA, O(log T + k·i) mesh: narrow-phase test between two bodies in
   * argument order. Returns `null` when separated or when either body is unknown? Unknown bodies
   * throw RangeError.
   */
  narrowPhase(a: BodyRef, b: BodyRef): Contact | null {
    const recordA = this.requireRecord(a);
    const recordB = this.requireRecord(b);
    if (recordA.body.id === recordB.body.id) {
      return null;
    }
    const contact = this.contactRecords(recordA, recordB, this.options.tolerance);
    if (contact === null) {
      return null;
    }
    return {
      a: recordA.body.id,
      b: recordB.body.id,
      normal: contact.normal,
      point: contact.point,
      depth: contact.depth,
    };
  }

  /** O(1) / O(i) / O(log T + k·i): boolean narrow-phase overlap test. */
  test(a: BodyRef, b: BodyRef): boolean {
    return this.narrowPhase(a, b) !== null;
  }

  /**
   * O(n + p·i): refreshes the candidate set and narrow phase, returning contacts sorted by the
   * broad-phase pair order (earlier insertion-order body first, normal from `a` to `b`).
   */
  detect(): Contact[] {
    this.updateBroadPhase();
    if (this.contactsDirty) {
      const contacts: Contact[] = [];
      for (const [idA, idB] of this.candidates) {
        const recordA = this.records.get(idA);
        const recordB = this.records.get(idB);
        if (recordA === undefined || recordB === undefined) continue;
        const contact = this.contactRecords(recordA, recordB, this.options.tolerance);
        if (contact !== null) {
          contacts.push({
            a: idA,
            b: idB,
            normal: contact.normal,
            point: contact.point,
            depth: contact.depth,
          });
        }
      }
      this.cachedContacts = contacts;
      this.contactsDirty = false;
    }
    return this.cachedContacts.map((contact) => ({ ...contact }));
  }

  /**
   * O(1) when cached, O(n + p·i) when dirty: current contacts. Calls {@link detect} lazily after
   * edits; `step` also refreshes the cache.
   */
  contacts(): Contact[] {
    return this.detect();
  }

  /** Alias for {@link contacts}. */
  collisions(): Contact[] {
    return this.contacts();
  }

  /**
   * O(n) integration + cached broad/narrow refresh: advances non-static bodies by `dt`, updates
   * AABBs/mesh revisions, and returns the contacts for the new state. With `detectOnly`, positions
   * stay fixed and only the collision state refreshes.
   */
  step(dt: number, options: StepOptions = {}): Contact[] {
    if (typeof dt !== "number" || !Number.isFinite(dt)) {
      throw new TypeError("dt must be a finite number");
    }
    if (dt < 0) {
      throw new RangeError("dt must be non-negative");
    }
    assertObject(options, "step options");
    const detectOnly = options.detectOnly === undefined
      ? false
      : parseBoolean(options.detectOnly, "detectOnly");
    let moved = false;
    if (!detectOnly) {
      for (const record of this.records.values()) {
        const body = record.body;
        if (body.isStatic) {
          continue;
        }
        if (
          body.velocity[0] === 0 &&
          body.velocity[1] === 0 &&
          body.velocity[2] === 0 &&
          body.angularVelocity[0] === 0 &&
          body.angularVelocity[1] === 0 &&
          body.angularVelocity[2] === 0
        ) {
          continue;
        }
        const position: Vec3 = [
          body.position[0] + body.velocity[0] * dt,
          body.position[1] + body.velocity[1] * dt,
          body.position[2] + body.velocity[2] * dt,
        ];
        const rotation = integrateQuat(body.rotation, body.angularVelocity, dt);
        record.body = makeBody(
          body.id,
          body.shape,
          position,
          body.velocity,
          rotation,
          body.angularVelocity,
          body.isStatic,
        );
        record.revision++;
        moved = true;
      }
      this._time += dt;
    }
    this._frame++;
    if (moved) {
      this.markDirty();
    } else {
      this.broadDirty = true;
      this.contactsDirty = true;
    }
    this.touch();
    return this.detect();
  }

  /**
   * O(n): body snapshots whose AABB intersects the closed query box, in insertion order.
   */
  query(bounds: Aabb): CollisionBody[] {
    const query = readAabb(bounds);
    const result: CollisionBody[] = [];
    for (const record of this.records.values()) {
      if (aabbIntersects(record.body.aabb, query, this.options.tolerance)) {
        result.push(record.body);
      }
    }
    return result;
  }

  /**
   * O(i) convex / O(T²) mesh brute: Euclidean separating distance between two bodies (zero when
   * they touch or overlap). Uses GJK for convex shapes; meshes fall back to triangle loops.
   */
  distance(a: BodyRef, b: BodyRef): number {
    const recordA = this.requireRecord(a);
    const recordB = this.requireRecord(b);
    const bodyA = recordA.body;
    const bodyB = recordB.body;
    if (bodyA.shape.type !== "mesh" && bodyB.shape.type !== "mesh") {
      return gjkDistance(
        bodyA.shape,
        bodyA.position,
        bodyA.rotation,
        bodyB.shape,
        bodyB.position,
        bodyB.rotation,
        this.options.tolerance,
      ).distance;
    }
    if (this.contactRecords(recordA, recordB, this.options.tolerance) !== null) {
      return 0;
    }
    let best = Number.POSITIVE_INFINITY;
    if (bodyA.shape.type === "mesh" && bodyB.shape.type === "mesh") {
      const indexA = this.ensureMesh(recordA) as MeshIndex;
      const indexB = this.ensureMesh(recordB) as MeshIndex;
      for (const triA of indexA.triangles) {
        const shapeA: CollisionShape = { type: "triangle", vertices: [...triA] };
        for (const triB of indexB.triangles) {
          const shapeB: CollisionShape = { type: "triangle", vertices: [...triB] };
          const result = gjkDistance(shapeA, ZERO, IDENTITY, shapeB, ZERO, IDENTITY, this.options.tolerance);
          if (result.distance < best) best = result.distance;
        }
      }
    } else if (bodyA.shape.type === "mesh") {
      const indexA = this.ensureMesh(recordA) as MeshIndex;
      for (const tri of indexA.triangles) {
        const shapeA: CollisionShape = { type: "triangle", vertices: [...tri] };
        const result = gjkDistance(
          shapeA,
          ZERO,
          IDENTITY,
          bodyB.shape,
          bodyB.position,
          bodyB.rotation,
          this.options.tolerance,
        );
        if (result.distance < best) best = result.distance;
      }
    } else {
      const indexB = this.ensureMesh(recordB) as MeshIndex;
      for (const tri of indexB.triangles) {
        const shapeB: CollisionShape = { type: "triangle", vertices: [...tri] };
        const result = gjkDistance(
          bodyA.shape,
          bodyA.position,
          bodyA.rotation,
          shapeB,
          ZERO,
          IDENTITY,
          this.options.tolerance,
        );
        if (result.distance < best) best = result.distance;
      }
    }
    return best === Number.POSITIVE_INFINITY ? Number.POSITIVE_INFINITY : best;
  }

  private convexDistanceAt(
    bodyA: CollisionBody,
    bodyB: CollisionBody,
    time: number,
  ): { intersects: boolean; distance: number; pointA: Vec3; pointB: Vec3; normal: Vec3 } {
    const stateA = bodyAtTime(bodyA, time);
    const stateB = bodyAtTime(bodyB, time);
    const result = gjkDistance(
      bodyA.shape,
      stateA.position,
      stateA.rotation,
      bodyB.shape,
      stateB.position,
      stateB.rotation,
      Math.max(this.options.tolerance, 1e-10),
    );
    return result;
  }

  private aabbTimeOfImpact(
    recordA: BodyRecord,
    recordB: BodyRecord,
    maxTime: number,
  ): number | null {
    const bodyA = recordA.body;
    const bodyB = recordB.body;
    if (aabbIntersects(bodyA.aabb, bodyB.aabb, this.options.tolerance)) {
      return 0;
    }
    let tEnter = 0;
    let tExit = maxTime;
    for (let axis = 0; axis < 3; axis++) {
      const minA = bodyA.aabb.min[axis] as number;
      const maxA = bodyA.aabb.max[axis] as number;
      const minB = bodyB.aabb.min[axis] as number;
      const maxB = bodyB.aabb.max[axis] as number;
      const velocityA = bodyA.velocity[axis] as number;
      const velocityB = bodyB.velocity[axis] as number;
      const speed = velocityA - velocityB;
      if (Math.abs(speed) <= 1e-15) {
        if (maxA < minB - this.options.tolerance || maxB < minA - this.options.tolerance) {
          return null;
        }
        continue;
      }
      const t1 = (minB - maxA) / speed;
      const t2 = (maxB - minA) / speed;
      const tNear = Math.min(t1, t2);
      const tFar = Math.max(t1, t2);
      if (tNear > tEnter) tEnter = tNear;
      if (tFar < tExit) tExit = tFar;
      if (tEnter > tExit) return null;
    }
    if (tEnter < 0) tEnter = 0;
    return tEnter <= maxTime ? tEnter : null;
  }

  /**
   * O(steps · i) for convex shapes via conservative advancement on the GJK distance; mesh pairs use
   * a swept-AABB slab bound. Returns the earliest time in `[0, maxTime]` at which the bodies touch,
   * or `null` when they stay separated. An initially overlapping pair returns 0.
   */
  timeOfImpact(a: BodyRef, b: BodyRef, maxTime = Number.POSITIVE_INFINITY): number | null {
    if (typeof maxTime !== "number" || Number.isNaN(maxTime)) {
      throw new TypeError("maxTime must be a number");
    }
    if (maxTime < 0) {
      throw new RangeError("maxTime must be non-negative");
    }
    const recordA = this.requireRecord(a);
    const recordB = this.requireRecord(b);
    const bodyA = recordA.body;
    const bodyB = recordB.body;
    if (bodyA.shape.type === "mesh" || bodyB.shape.type === "mesh") {
      return this.aabbTimeOfImpact(recordA, recordB, maxTime);
    }
    const tolerance = Math.max(this.options.tolerance, 1e-9);
    const initial = this.convexDistanceAt(bodyA, bodyB, 0);
    if (initial.intersects || initial.distance <= tolerance) {
      return 0;
    }
    const relativeSpeed = lengthVec3(subVec3(bodyB.velocity, bodyA.velocity));
    const angularBound =
      lengthVec3(bodyA.angularVelocity) * shapeBoundingRadius(bodyA.shape) +
      lengthVec3(bodyB.angularVelocity) * shapeBoundingRadius(bodyB.shape);
    const speedBound = relativeSpeed + angularBound;
    if (!(speedBound > 1e-15)) {
      return null;
    }
    let time = 0;
    for (let iteration = 0; iteration < this.options.continuousIterations; iteration++) {
      const result = this.convexDistanceAt(bodyA, bodyB, time);
      if (result.intersects || result.distance <= tolerance) {
        return time;
      }
      const step = Math.max(result.distance - tolerance, 0) / speedBound;
      if (!(step > 1e-15)) {
        // Within floating-point noise of touching at the current time.
        return time;
      }
      const next = time + step;
      if (next > maxTime) {
        return null;
      }
      if (next === time) {
        return time;
      }
      time = next;
    }
    const finalResult = this.convexDistanceAt(bodyA, bodyB, time);
    return finalResult.intersects || finalResult.distance <= tolerance ? time : null;
  }

  /**
   * O(steps · i): TOI plus the contact normal/point/depth at the first touch, or `null` when the
   * pair never touches within `maxTime`.
   */
  sweepPair(a: BodyRef, b: BodyRef, maxTime = Number.POSITIVE_INFINITY): ContinuousHit | null {
    const recordA = this.requireRecord(a);
    const recordB = this.requireRecord(b);
    const time = this.timeOfImpact(a, b, maxTime);
    if (time === null) {
      return null;
    }
    return this.hitAtTime(recordA, recordB, time);
  }

  private hitAtTime(
    recordA: BodyRecord,
    recordB: BodyRecord,
    time: number,
  ): ContinuousHit {
    const bodyA = recordA.body;
    const bodyB = recordB.body;
    if (bodyA.shape.type !== "mesh" && bodyB.shape.type !== "mesh") {
      const stateA = bodyAtTime(bodyA, time);
      const stateB = bodyAtTime(bodyB, time);
      const contact = collideConvexShapes(
        bodyA.shape,
        stateA.position,
        stateA.rotation,
        bodyB.shape,
        stateB.position,
        stateB.rotation,
        Math.max(this.options.tolerance, 1e-9),
      );
      if (contact !== null) {
        return {
          time,
          normal: contact.normal,
          point: contact.point,
          depth: contact.depth,
        };
      }
      const distanceResult = gjkDistance(
        bodyA.shape,
        stateA.position,
        stateA.rotation,
        bodyB.shape,
        stateB.position,
        stateB.rotation,
        Math.max(this.options.tolerance, 1e-9),
      );
      return {
        time,
        normal: distanceResult.normal,
        point: [
          (distanceResult.pointA[0] + distanceResult.pointB[0]) * 0.5,
          (distanceResult.pointA[1] + distanceResult.pointB[1]) * 0.5,
          (distanceResult.pointA[2] + distanceResult.pointB[2]) * 0.5,
        ],
        depth: 0,
      };
    }
    const stateA = bodyAtTime(bodyA, time);
    const stateB = bodyAtTime(bodyB, time);
    const aabbA = shapeWorldAabb(bodyA.shape, stateA.position, stateA.rotation);
    const aabbB = shapeWorldAabb(bodyB.shape, stateB.position, stateB.rotation);
    return {
      time,
      normal: normalizeCenterDirection(
        bodyA.aabb,
        bodyB.aabb,
        subVec3(bodyB.position, bodyA.position),
      ),
      point: [
        (aabbA.min[0] + aabbA.max[0] + aabbB.min[0] + aabbB.max[0]) * 0.25,
        (aabbA.min[1] + aabbA.max[1] + aabbB.min[1] + aabbB.max[1]) * 0.25,
        (aabbA.min[2] + aabbA.max[2] + aabbB.min[2] + aabbB.max[2]) * 0.25,
      ],
      depth: 0,
    };
  }

  /**
   * O(n + swept-candidate·steps·i): every pair whose swept AABBs meet during `dt` and whose exact
   * TOI lies in `[0, dt]`, sorted by time then insertion order. Uses a temporary sweep-and-prune
   * over union-of-endpoint AABBs so the solver's discrete broad-phase state is untouched.
   */
  continuousContacts(dt: number): ContinuousContact[] {
    if (typeof dt !== "number" || !Number.isFinite(dt)) {
      throw new TypeError("dt must be a finite number");
    }
    if (dt < 0) {
      throw new RangeError("dt must be non-negative");
    }
    const sweptEntries: BroadPhaseEntry[] = [];
    for (const [id, record] of this.records) {
      const body = record.body;
      const stateEnd = bodyAtTime(body, dt);
      const aabbEnd = shapeWorldAabb(body.shape, stateEnd.position, stateEnd.rotation);
      sweptEntries.push({
        id,
        seq: record.seq,
        aabb: unionAabb(body.aabb, aabbEnd),
      });
    }
    const broadPhase = new SweepAndPruneBroadPhase(this.options.tolerance);
    const pairs = broadPhase.update(sweptEntries);
    const result: ContinuousContact[] = [];
    for (const [idA, idB] of pairs) {
      const recordA = this.records.get(idA);
      const recordB = this.records.get(idB);
      if (recordA === undefined || recordB === undefined) continue;
      const time = this.timeOfImpact(recordA.body, recordB.body, dt);
      if (time === null) continue;
      const hit = this.hitAtTime(recordA, recordB, time);
      result.push({
        a: idA,
        b: idB,
        time: hit.time,
        normal: hit.normal,
        point: hit.point,
        depth: hit.depth,
      });
    }
    result.sort((x, y) => x.time - y.time || (this.records.get(x.a)?.seq ?? 0) - (this.records.get(y.a)?.seq ?? 0));
    return result;
  }

  /**
   * O(n log n) build: returns a fresh Part 31 `KineticSweep` over the current AABBs and linear
   * velocities, for exact endpoint-order maintenance over future events.
   */
  createKineticSweep(): KineticSweep {
    const sweep = new KineticSweep();
    for (const record of this.records.values()) {
      const body = record.body;
      sweep.insert({
        id: body.id,
        aabb: body.aabb,
        velocity: body.isStatic ? ZERO : body.velocity,
      });
    }
    return sweep;
  }

  /**
   * O(n + events log n): kinetic endpoint overlaps after advancing the exact sweep by `dt` from the
   * current state. Equivalent to `candidatePairs()` at the future position for linear motion.
   */
  kineticPairs(dt = 0): Array<[string, string]> {
    if (typeof dt !== "number" || !Number.isFinite(dt)) {
      throw new TypeError("dt must be a finite number");
    }
    if (dt < 0) {
      throw new RangeError("dt must be non-negative");
    }
    const sweep = this.createKineticSweep();
    if (dt > 0) {
      sweep.advance(dt);
    }
    return sweep.pairs();
  }

  /** O(n + broad-phase): clears bodies, caches, and simulation time. */
  override clear(): void {
    this.records.clear();
    this.broadPhaseImpl.clear();
    this.candidates = [];
    this.cachedContacts = [];
    this.broadDirty = true;
    this.contactsDirty = true;
    this._size = 0;
    this.nextSeq = 0;
    this.nextBodyNumber = 1;
    this._time = 0;
    this._frame = 0;
    this.touch();
  }

  /** O(n + mesh triangles + built broad phase): validates bodies, AABBs, BVHs, pairs, and contacts. */
  override validate(): true | string {
    if (this.records.size !== this._size) {
      return `solver size is ${this._size} but ${this.records.size} bodies are stored`;
    }
    const seqs = new Set<number>();
    for (const [id, record] of this.records) {
      const body = record.body;
      if (body.id !== id) {
        return `body map key ${id} does not match body id ${body.id}`;
      }
      if (seqs.has(record.seq)) {
        return `body ${id} reuses sequence ${record.seq}`;
      }
      seqs.add(record.seq);
      for (const [label, vector] of [
        ["position", body.position],
        ["velocity", body.velocity],
        ["angularVelocity", body.angularVelocity],
        ["rotation", body.rotation],
      ] as const) {
        if (vector.some((component) => !Number.isFinite(component))) {
          return `body ${id} has non-finite ${label}`;
        }
      }
      try {
        normalizeShape(body.shape);
      } catch (error) {
        return `body ${id} has an invalid shape: ${error instanceof Error ? error.message : String(error)}`;
      }
      const expected = shapeWorldAabb(body.shape, body.position, body.rotation);
      for (let axis = 0; axis < 3; axis++) {
        if (
          Math.abs(expected.min[axis] - body.aabb.min[axis]) > 1e-9 ||
          Math.abs(expected.max[axis] - body.aabb.max[axis]) > 1e-9
        ) {
          return `body ${id} has a stale AABB`;
        }
      }
      if (record.meshIndex !== null) {
        const meshCheck = record.meshIndex.validate();
        if (meshCheck !== true) {
          return `body ${id} mesh index: ${meshCheck}`;
        }
      }
    }
    const broadCheck = this.broadPhaseImpl.validate();
    if (broadCheck !== true) {
      return `broad phase: ${broadCheck}`;
    }
    if (!this.broadDirty) {
      for (const [idA, idB] of this.candidates) {
        if (!this.records.has(idA) || !this.records.has(idB)) {
          return `candidate pair ${idA}/${idB} references a missing body`;
        }
      }
    }
    if (!this.contactsDirty) {
      for (const contact of this.cachedContacts) {
        if (!this.records.has(contact.a) || !this.records.has(contact.b)) {
          return `contact ${contact.a}/${contact.b} references a missing body`;
        }
        if (
          !Number.isFinite(contact.depth) ||
          contact.depth < -1e-9 ||
          contact.normal.some((component) => !Number.isFinite(component)) ||
          contact.point.some((component) => !Number.isFinite(component))
        ) {
          return `contact ${contact.a}/${contact.b} has invalid geometry`;
        }
      }
    }
    return true;
  }

  /** O(n + shape vertices): serializes options, time/frame, and bodies in insertion order. */
  override serialize(): string {
    const bodies = [];
    for (const record of this.records.values()) {
      const body = record.body;
      bodies.push({
        id: body.id,
        shape: body.shape,
        position: body.position,
        velocity: body.velocity,
        rotation: body.rotation,
        angularVelocity: body.angularVelocity,
        isStatic: body.isStatic,
      });
    }
    return serializeRecord("CollisionSolver", {
      options: {
        broadPhase: this.options.broadPhase,
        bvhBuild: this.options.bvhBuild,
        bvhLeafSize: this.options.bvhLeafSize,
        bvhRebuildInterval: this.options.bvhRebuildInterval,
        bvhRebuildPairFactor: this.options.bvhRebuildPairFactor,
        octreeMaxDepth: this.options.octreeMaxDepth,
        octreeLeafCapacity: this.options.octreeLeafCapacity,
        tolerance: this.options.tolerance,
        continuousIterations: this.options.continuousIterations,
        ...(this.options.cellSize === undefined ? {} : { cellSize: this.options.cellSize }),
        ...(this.options.octreeBounds === undefined ? {} : { octreeBounds: this.options.octreeBounds }),
      },
      time: this._time,
      frame: this._frame,
      bodies,
    });
  }

  /** O(n + shape vertices): restores a solver from {@link serialize}; caches rebuild lazily. */
  static deserialize(json: unknown): CollisionSolver {
    const record = parseSerialized(json, "CollisionSolver");
    const rawOptions = readObject(record.options, "options");
    const options = parseSolverOptions(rawOptions);
    const solver = new CollisionSolver(options);
    const rawBodies = readArray(record, "bodies");
    for (let index = 0; index < rawBodies.length; index++) {
      const item = readObject(rawBodies[index], `bodies[${index}]`);
      const id = readString(item, "id");
      const input: BodyInput = {
        id,
        shape: normalizeShape(item.shape as CollisionShape),
        position: readVec3(item.position, `bodies[${index}].position`),
        velocity: readVec3(item.velocity, `bodies[${index}].velocity`),
        rotation: readQuat(item.rotation, `bodies[${index}].rotation`),
        angularVelocity: readVec3(item.angularVelocity, `bodies[${index}].angularVelocity`),
        isStatic: parseBoolean(item.isStatic, `bodies[${index}].isStatic`),
      };
      solver.add(input);
    }
    const time = record.time === undefined ? 0 : readNumber(record, "time");
    const frame = record.frame === undefined ? 0 : readNumber(record, "frame");
    if (time < 0 || !Number.isFinite(time)) {
      throw new RangeError("time must be a non-negative finite number");
    }
    if (!Number.isInteger(frame) || frame < 0) {
      throw new RangeError("frame must be a non-negative integer");
    }
    solver._time = time;
    solver._frame = frame;
    solver.markDirty();
    solver.touch();
    return solver;
  }
}

function normalizeCenterDirection(
  a: Aabb,
  b: Aabb,
  fallback: Vec3,
): Vec3 {
  const ax = (a.min[0] + a.max[0]) * 0.5;
  const ay = (a.min[1] + a.max[1]) * 0.5;
  const az = (a.min[2] + a.max[2]) * 0.5;
  const bx = (b.min[0] + b.max[0]) * 0.5;
  const by = (b.min[1] + b.max[1]) * 0.5;
  const bz = (b.min[2] + b.max[2]) * 0.5;
  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const length = Math.hypot(dx, dy, dz);
  if (length > 1e-12) {
    return [dx / length, dy / length, dz / length];
  }
  const fallbackLength = lengthVec3(fallback);
  if (fallbackLength > 1e-12) {
    return [
      fallback[0] / fallbackLength,
      fallback[1] / fallbackLength,
      fallback[2] / fallbackLength,
    ];
  }
  return [1, 0, 0];
}

/** Alias matching the documentation example: `new CollisionWorld(...)`. */
export const CollisionWorld = CollisionSolver;
export type CollisionWorld = CollisionSolver;
