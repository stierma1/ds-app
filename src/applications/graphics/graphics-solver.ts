import {
  ContainerBase,
  parseSerialized,
  readNumber,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { BSPVisibility } from "./bsp-visibility.ts";
import {
  EditableMesh,
} from "./mesh.ts";
import { ParticleField } from "./particles.ts";
import { RayTracer } from "./ray-tracer.ts";
import { Scene } from "./scene.ts";
import type {
  Aabb,
  AddNodeOptions,
  BSPVisibilityOptions,
  Camera,
  DecimateOptions,
  DecimateResult,
  Frustum,
  GraphicsAccelerator,
  GraphicsBVHBuild,
  GraphicsSolverOptions,
  Material,
  Mesh,
  MeshInput,
  Particle,
  ParticleFieldOptions,
  ParticleInput,
  ParticleNeighbor,
  Ray,
  RayHit,
  RayTraceOptions,
  RayTracerOptions,
  RenderItem,
  RenderOrderMode,
  SceneNode,
  TransformInput,
  Vec3,
  WorldTriangle,
} from "./types.ts";

const ACCELERATORS: readonly GraphicsAccelerator[] = ["bvh", "kd", "brute"];
const BUILDS: readonly GraphicsBVHBuild[] = ["sah", "median", "lbvh"];

/**
 * Stateful A6 graphics solver.
 *
 * The solver owns a Part 2 tree-backed {@link Scene} (meshes, transforms, instancing, visibility,
 * materials), a lazy Part 20 {@link RayTracer} (BVH, static kd-tree, or brute reference), a lazy
 * Part 19 {@link BSPVisibility} painter-order compiler, a Part 15 {@link ParticleField} spatial
 * hash for dynamic objects, and mesh-processing operations built on Part 6's heap and Part 16's
 * planar graph. All derived structures synchronize with the scene version on demand, while the
 * solver itself implements `Container<SceneNode>` over the scene's user nodes.
 *
 * Performance summary (`n` scene nodes, `T` world triangles, `V + F` mesh vertices/faces,
 * `P` particles, `q` queried neighbors, `r` rays, `v` visible render leaves):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `addMesh` / `addGroup` / `instance` | O(depth + degree) + O(mesh validation) | Part 2 `GeneralTree.addChild` appends to a singly linked child chain |
 * | `setTransform` / `setVisible` / `setMaterial` | O(1) apply | Invalidates derived bounds/triangles in O(1); next query pays the rebuild cost below |
 * | `remove` | O(subtree + depth + degree) | Detaches the subtree with `GeneralTree.remove` |
 * | `worldBounds` / `cull` | O(n) for the first derived pass after an edit; O(nodes visited) for later culls | One AABB/frustum test rejects a whole subtree; hidden subtrees are skipped |
 * | `renderOrder` | O(v log v) after cull | Material-pipeline grouping, then near-to-far within a group |
 * | `worldTriangles` | O(V + F) first call per scene version; O(T) copy cached | Shared meshes are transformed once per instance |
 * | `buildAccelerator` / `rebuildAccelerator` | O(T log T) typical | BVH SAH/median/LBVH, static SAH kd-tree, or O(T) brute |
 * | `refitAccelerator` | O(T) for BVH with unchanged triangle count | Keeps BVH topology for transform animation; kd-tree/brute rebuild |
 * | `trace` / `cast` | O(log T + hits) average, O(T) worst | BVH or kd-tree; brute is the differential reference |
 * | `traceShadow` / `occluded` | O(log T) average to first hit | Any-hit traversal stops at the first blocking triangle |
 * | `buildBSP` / `visibility` | O(T log T) typical BSP build; O(nodes + fragments) traversal | Default `"best"` splitter; derived tree rebuilt after scene edits |
 * | `addParticle` / `removeParticle` / `moveParticle` | O(1) expected | Delegated to Part 15 `SpatialHash` |
 * | `stepParticles` | O(P) | Integrates velocities and rebuilds the hash once per tick |
 * | `particleNeighbors` / `neighborsOf` | O(1 + q) expected | One-diameter radius defaults to at most 27 cells in 3-D |
 * | `subdivideMesh(meshId)` | O(V + F) | One Loop subdivision iteration, then scene mesh replacement |
 * | `decimateMesh(meshId, options)` | O(F log F) typical | Quadric-error edge collapses over a Part 6 `BinaryHeap` |
 * | `validate` | O(n + T + P + cached structures) | Validates scene, particles, and any built derived structure |
 * | `serialize` / `GraphicsSolver.deserialize` | O(n + meshes + P) | Derived accelerators, BSP, and caches are rebuilt lazily |
 * | Space | O(n + meshes + T + P) | One shared mesh copy per mesh, one cached world-triangle list |
 *
 * **Caching model.** The authoritative state is the scene plus particle field. `Scene` bumps a
 * version on every edit; world matrices/bounds and world triangles are cached against that version
 * in O(n) and O(V + F) respectively. The ray tracer records the version it was built from: the
 * next trace refits a BVH in O(T) when only transforms changed (triangle count unchanged) and
 * rebuilds otherwise; the kd-tree rebuilds on any version change. The BSP visibility tree is
 * rebuilt lazily on the next ordering query after an edit. No edit walks the triangle or particle
 * arrays eagerly, so interactive scene edits are O(1) plus the tree's structural insert cost.
 */
export class GraphicsSolver extends ContainerBase<SceneNode> {
  scene: Scene;
  particles: ParticleField;
  private tracer: RayTracer | null = null;
  private bsp: BSPVisibility | null = null;
  private bspSceneVersion = -1;
  private tracerOptions: RayTracerOptions;
  private bspOptions: BSPVisibilityOptions;
  private readonly particleOptions: ParticleFieldOptions;

  constructor(options: GraphicsSolverOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("GraphicsSolver options must be an object");
    }
    const accelerator = options.accelerator ?? "bvh";
    if (!ACCELERATORS.includes(accelerator)) {
      throw new RangeError(`unknown accelerator ${String(accelerator)}`);
    }
    const build = options.build ?? "sah";
    if (!BUILDS.includes(build)) {
      throw new RangeError(`unknown BVH build ${String(build)}`);
    }
    if (options.scene !== undefined) {
      if (!(options.scene instanceof Scene)) {
        throw new TypeError("GraphicsSolver scene option must be a Scene");
      }
      this.scene = options.scene;
    } else {
      this.scene = new Scene();
    }
    this.tracerOptions = {
      accelerator,
      build,
      ...(options.leafSize === undefined ? {} : { leafSize: options.leafSize }),
      ...(options.kdLeafSize === undefined ? {} : { kdLeafSize: options.kdLeafSize }),
      ...(options.cullBackfaces === undefined ? {} : { cullBackfaces: options.cullBackfaces }),
    };
    this.bspOptions = { ...(options.bsp ?? {}) };
    this.particleOptions = { ...(options.particles ?? {}) };
    this.particles = new ParticleField(this.particleOptions);
    this._size = this.scene.size;
    this._version = 1;
  }

  /** O(1): node count delegated to the scene. */
  override get size(): number {
    return this.scene.size;
  }

  /** O(1): true when the scene has no user nodes. */
  override isEmpty(): boolean {
    return this.scene.isEmpty();
  }

  /** O(n): scene nodes in preorder. */
  override toArray(): SceneNode[] {
    return this.scene.toArray();
  }

  /** O(n): fail-fast snapshot iterator; solver mutations invalidate it. */
  override [Symbol.iterator](): IterableIterator<SceneNode> {
    return this.snapshotIterator(this.toArray());
  }

  private markSceneMutated(): void {
    this._size = this.scene.size;
    this.touch();
  }

  /** O(n): snapshot of all nodes. */
  nodes(): SceneNode[] {
    return this.scene.toArray();
  }

  /** O(1): live node by id. */
  getNode(id: string): SceneNode | undefined {
    return this.scene.getNode(id);
  }

  /** O(1): membership test. */
  hasNode(id: string): boolean {
    return this.scene.hasNode(id);
  }

  /** O(n): direct children of a node or `"root"`. */
  children(nodeOrId: SceneNode | string): SceneNode[] {
    return this.scene.children(nodeOrId);
  }

  /** O(n): parent of a node. */
  parent(nodeOrId: SceneNode | string): SceneNode | undefined {
    return this.scene.parent(nodeOrId);
  }

  /** O(V + F): registers a mesh and adds a mesh node. */
  addMesh(input: MeshInput, options: AddNodeOptions = {}): SceneNode {
    const node = this.scene.addMesh(input, options);
    this.markSceneMutated();
    return node;
  }

  /** O(depth + degree): adds a group node. */
  addGroup(options: AddNodeOptions = {}): SceneNode {
    const node = this.scene.addGroup(options);
    this.markSceneMutated();
    return node;
  }

  /** O(depth + degree): adds an instance of shared mesh geometry. */
  instance(source: SceneNode | string, options: AddNodeOptions = {}): SceneNode {
    const node = this.scene.instance(source, options);
    this.markSceneMutated();
    return node;
  }

  /** O(1): replaces a node's local transform. */
  setTransform(nodeOrId: SceneNode | string, transform: TransformInput): this {
    this.scene.setTransform(nodeOrId, transform);
    this.markSceneMutated();
    return this;
  }

  /** O(1): toggles node visibility. */
  setVisible(nodeOrId: SceneNode | string, visible: boolean): this {
    this.scene.setVisible(nodeOrId, visible);
    this.markSceneMutated();
    return this;
  }

  /** O(1): overrides a node material. */
  setMaterial(nodeOrId: SceneNode | string, materialId: string): this {
    this.scene.setMaterial(nodeOrId, materialId);
    this.markSceneMutated();
    return this;
  }

  /** O(subtree): removes a node and its subtree. */
  remove(nodeOrId: SceneNode | string): boolean {
    const removed = this.scene.remove(nodeOrId);
    if (removed) {
      this.markSceneMutated();
    }
    return removed;
  }

  /** O(1): removes a node by id. */
  delete(nodeOrId: SceneNode | string): boolean {
    return this.remove(nodeOrId);
  }

  /** O(V + F): replaces a registered mesh, invalidating all derived caches. */
  replaceMesh(meshId: string, input: MeshInput): this {
    this.scene.replaceMesh(meshId, input);
    this.markSceneMutated();
    return this;
  }

  /** O(n): removes an unreferenced mesh. */
  removeMesh(meshId: string): boolean {
    const removed = this.scene.removeMesh(meshId);
    if (removed) {
      this.markSceneMutated();
    }
    return removed;
  }

  /** O(1): mesh snapshot. */
  mesh(meshId: string): Mesh | undefined {
    return this.scene.getMesh(meshId);
  }

  /** O(m): all mesh snapshots. */
  meshes(): Mesh[] {
    return this.scene.meshes();
  }

  /** O(1): registers a material. */
  addMaterial(material: Material): this {
    this.scene.addMaterial(material);
    this.markSceneMutated();
    return this;
  }

  /** O(1): material snapshot. */
  material(materialId: string): Material | undefined {
    return this.scene.getMaterial(materialId);
  }

  /** O(n): root or node world-space bounds. */
  worldBounds(nodeOrId?: SceneNode | string): Aabb {
    return this.scene.worldBounds(nodeOrId);
  }

  /** O(n) first call after an edit: frustum culling of renderable leaves. */
  cull(cameraOrFrustum: Camera | Frustum | readonly { normal: Vec3; d: number }[]): RenderItem[] {
    return this.scene.cull(cameraOrFrustum);
  }

  /** O(v log v) after cull: material-grouped or depth-sorted render order. */
  renderOrder(camera: Camera, options: { order?: RenderOrderMode } = {}): RenderItem[] {
    return this.scene.renderOrder(camera, options);
  }

  /** O(V + F) first call per scene version: cached world-space triangles. */
  worldTriangles(includeHidden = false): WorldTriangle[] {
    return this.scene.worldTriangles(includeHidden);
  }

  /** O(1) lookup or lazy O(T log T) construction, refitting a stale tracer as needed. */
  private ensureTracer(): RayTracer {
    if (this.tracer === null) {
      this.tracer = new RayTracer(this.scene, this.tracerOptions);
      return this.tracer;
    }
    if (!this.tracer.isCurrent) {
      this.tracer.refit();
    }
    return this.tracer;
  }

  /** O(1): lazily built ray tracer (rebuilt/refit against the current scene version). */
  get rayTracer(): RayTracer {
    return this.ensureTracer();
  }

  /** O(1): ray tracer options snapshot. */
  getRayTracerOptions(): RayTracerOptions {
    return { ...this.tracerOptions };
  }

  /** O(T log T) typical: forces a fresh ray-tracer rebuild with optional option overrides. */
  buildAccelerator(options: RayTracerOptions = {}): this {
    const merged: RayTracerOptions = { ...this.tracerOptions, ...options };
    this.tracer = new RayTracer(this.scene, merged);
    this.tracerOptions = merged;
    return this;
  }

  /** Alias for {@link buildAccelerator} with no overrides. */
  rebuildAccelerator(): this {
    this.tracer = new RayTracer(this.scene, this.tracerOptions);
    return this;
  }

  /** O(T): refits the BVH after transform animation, or rebuilds when topology changed. */
  refitAccelerator(): this {
    this.tracer = this.ensureTracer();
    this.tracer.refit();
    return this;
  }

  /** O(log T + hits) average: nearest or any-hit ray intersection. */
  trace(ray: Ray, options?: RayTraceOptions): RayHit | undefined {
    return this.ensureTracer().trace(ray, options);
  }

  /** Alias for {@link trace}. */
  cast(ray: Ray, options?: RayTraceOptions): RayHit | undefined {
    return this.trace(ray, options);
  }

  /** O(log T) average to first hit: shadow ray intersection. */
  traceShadow(ray: Ray, maxDistance = Number.POSITIVE_INFINITY): RayHit | undefined {
    return this.ensureTracer().traceShadow(ray, maxDistance);
  }

  /** O(log T) average: true when geometry blocks the ray. */
  occluded(ray: Ray, maxDistance = Number.POSITIVE_INFINITY): boolean {
    return this.ensureTracer().occluded(ray, maxDistance);
  }

  private ensureBSP(): BSPVisibility {
    if (this.bsp === null) {
      this.bsp = new BSPVisibility(this.bspOptions);
      this.bsp.buildFromScene(this.scene);
      this.bspSceneVersion = this.scene.version;
      return this.bsp;
    }
    if (this.bspSceneVersion !== this.scene.version) {
      this.bsp.buildFromScene(this.scene);
      this.bspSceneVersion = this.scene.version;
    }
    return this.bsp;
  }

  /** O(T log T) typical: compiles (or recompiles) the BSP visibility tree. */
  buildBSP(options: BSPVisibilityOptions = {}): this {
    this.bspOptions = { ...this.bspOptions, ...options };
    this.bsp = new BSPVisibility(this.bspOptions);
    this.bsp.buildFromScene(this.scene);
    this.bspSceneVersion = this.scene.version;
    return this;
  }

  /** O(T log T) lazy build after an edit; O(nodes + fragments) traversal. */
  visibility(
    viewer: Vec3,
    order: "front-to-back" | "back-to-front" = "back-to-front",
    options: { includeFragments?: boolean } = {},
  ): WorldTriangle[] {
    return this.ensureBSP().order(viewer, order, options);
  }

  /** Alias for {@link visibility}. */
  bspOrder(
    viewer: Vec3,
    order: "front-to-back" | "back-to-front" = "back-to-front",
    options: { includeFragments?: boolean } = {},
  ): WorldTriangle[] {
    return this.visibility(viewer, order, options);
  }

  /** O(1): BSP diagnostics once built; lazily compiles when `build` is true. */
  bspInfo(build = false): { size: number; height: number; splitCount: number } | null {
    if (this.bsp === null) {
      if (!build) {
        return null;
      }
      this.ensureBSP();
    }
    const bsp = this.ensureBSP();
    return { size: bsp.size, height: bsp.height, splitCount: bsp.splitCount };
  }

  /** O(1) expected: adds a dynamic particle. */
  addParticle(input: ParticleInput): Particle {
    const particle = this.particles.add(input);
    this.touch();
    return particle;
  }

  /** O(1) expected: removes a particle. */
  removeParticle(id: string): boolean {
    const removed = this.particles.remove(id);
    if (removed) {
      this.touch();
    }
    return removed;
  }

  /** O(1) expected: moves a particle and reindexes its hash cell. */
  moveParticle(id: string, position: Vec3): this {
    this.particles.move(id, position);
    this.touch();
    return this;
  }

  /** O(P): integrates all particles and rebuilds the hash. */
  stepParticles(dt: number): this {
    this.particles.step(dt);
    this.touch();
    return this;
  }

  /** O(1 + q) expected: neighbors of a particle id or raw position. */
  particleNeighbors(
    idOrPosition: string | Vec3,
    radius?: number,
    options?: { includeSelf?: boolean },
  ): ParticleNeighbor[] {
    return this.particles.neighbors(idOrPosition, radius, options);
  }

  /** O(1 + q) expected: particles within a radius of a position. */
  particlesWithin(position: Vec3, radius?: number): ParticleNeighbor[] {
    return this.particles.within(position, radius);
  }

  /** O(P): linear nearest particle query. */
  nearestParticles(position: Vec3, k = 1): ParticleNeighbor[] {
    return this.particles.nearest(position, k);
  }

  /** O(V + F): returns an editable copy of a registered mesh. */
  editableMesh(meshId: string): EditableMesh {
    const mesh = this.scene.getMesh(meshId);
    if (mesh === undefined) {
      throw new RangeError(`mesh ${meshId} does not exist`);
    }
    return new EditableMesh(mesh);
  }

  /** O(V + F): Loop-subdivides a registered mesh in place and invalidates derived caches. */
  subdivideMesh(meshId: string): EditableMesh {
    const mesh = this.scene.getMesh(meshId);
    if (mesh === undefined) {
      throw new RangeError(`mesh ${meshId} does not exist`);
    }
    const subdivided = new EditableMesh(mesh).loopSubdivide();
    this.scene.replaceMesh(
      meshId,
      subdivided.toMeshInput({ materialId: mesh.materialId }),
    );
    this.markSceneMutated();
    return subdivided;
  }

  /** O(F log F) typical: decimates a registered mesh in place and invalidates derived caches. */
  decimateMesh(meshId: string, options: DecimateOptions = {}): DecimateResult {
    const mesh = this.scene.getMesh(meshId);
    if (mesh === undefined) {
      throw new RangeError(`mesh ${meshId} does not exist`);
    }
    const result = new EditableMesh(mesh).decimate(options);
    this.scene.replaceMesh(
      meshId,
      result.mesh.toMeshInput({ materialId: mesh.materialId }),
    );
    this.markSceneMutated();
    return result;
  }

  /** O(n + P): drops all scene nodes, meshes, materials, particles, and derived structures. */
  override clear(): void {
    this.scene.clear();
    this.particles.clear();
    this.tracer = null;
    this.bsp = null;
    this.bspSceneVersion = -1;
    this._size = 0;
    this.touch();
  }

  /**
   * O(n + T + P + caches): validates the scene, particle field, any built tracer (synchronizing it
   * first so a transform edit between queries does not report a false stale error), and any built
   * BSP visibility tree (recompiling if stale).
   */
  override validate(): true | string {
    const sceneCheck = this.scene.validate();
    if (sceneCheck !== true) {
      return `scene: ${sceneCheck}`;
    }
    const particleCheck = this.particles.validate();
    if (particleCheck !== true) {
      return `particles: ${particleCheck}`;
    }
    if (this.tracer !== null) {
      if (!this.tracer.isCurrent) {
        this.ensureTracer();
      }
      const tracerCheck = this.tracer.validate();
      if (tracerCheck !== true) {
        return `ray tracer: ${tracerCheck}`;
      }
    }
    if (this.bsp !== null) {
      this.ensureBSP();
      const bspCheck = this.bsp.validate();
      if (bspCheck !== true) {
        return `bsp: ${bspCheck}`;
      }
    }
    return true;
  }

  /** O(n + meshes + P): serializes authoritative state; derived structures rebuild lazily. */
  override serialize(): string {
    const sceneRecord = JSON.parse(this.scene.serialize()) as Record<string, unknown>;
    const particleRecord = JSON.parse(this.particles.serialize()) as Record<string, unknown>;
    return serializeRecord("GraphicsSolver", {
      accelerator: this.tracerOptions.accelerator ?? "bvh",
      build: this.tracerOptions.build ?? "sah",
      leafSize: this.tracerOptions.leafSize ?? 4,
      kdLeafSize: this.tracerOptions.kdLeafSize ?? 4,
      cullBackfaces: this.tracerOptions.cullBackfaces ?? false,
      bsp: {
        splitter: this.bspOptions.splitter ?? "best",
        epsilon: this.bspOptions.epsilon ?? 1e-9,
        ...(typeof this.bspOptions.rng === "number" ? { rng: this.bspOptions.rng } : {}),
      },
      particles: this.particleOptions,
      scene: sceneRecord,
      particleState: particleRecord,
    });
  }

  /** O(n + meshes + P): restores a solver from {@link serialize}. */
  static deserialize(json: unknown): GraphicsSolver {
    const record = parseSerialized(json, "GraphicsSolver");
    const accelerator = readString(record, "accelerator");
    if (!ACCELERATORS.includes(accelerator as GraphicsAccelerator)) {
      throw new TypeError(`unknown accelerator ${accelerator}`);
    }
    const build = readString(record, "build");
    if (!BUILDS.includes(build as GraphicsBVHBuild)) {
      throw new TypeError(`unknown BVH build ${build}`);
    }
    const leafSize = readNumber(record, "leafSize");
    const kdLeafSize = readNumber(record, "kdLeafSize");
    const cullBackfaces = record.cullBackfaces;
    if (typeof cullBackfaces !== "boolean") {
      throw new TypeError("cullBackfaces must be a boolean");
    }
    const bspRaw = readObject(record.bsp, "bsp");
    const splitter = readString(bspRaw, "splitter");
    if (
      splitter !== "first" &&
      splitter !== "random" &&
      splitter !== "best" &&
      splitter !== "longest"
    ) {
      throw new TypeError(`unknown BSP splitter ${splitter}`);
    }
    const bspOptions: BSPVisibilityOptions = {
      splitter,
      epsilon: readNumber(bspRaw, "epsilon"),
      ...(bspRaw.rng === undefined ? {} : { rng: readNumber(bspRaw, "rng") }),
    };
    const particleOptionsRaw = readObject(record.particles, "particles");
    const particleOptions: ParticleFieldOptions = {
      ...(particleOptionsRaw.cellSize === undefined ? {} : { cellSize: readNumber(particleOptionsRaw, "cellSize") }),
      ...(particleOptionsRaw.diameter === undefined ? {} : { diameter: readNumber(particleOptionsRaw, "diameter") }),
      ...(particleOptionsRaw.radius === undefined ? {} : { radius: readNumber(particleOptionsRaw, "radius") }),
    };
    const sceneRecord = readObject(record.scene, "scene");
    if (sceneRecord.type !== "GraphicsScene") {
      throw new TypeError("scene payload is not a GraphicsScene");
    }
    const scene = Scene.deserialize(sceneRecord);
    const particleRecord = readObject(record.particleState, "particleState");
    if (particleRecord.type !== "ParticleField") {
      throw new TypeError("particleState payload is not a ParticleField");
    }
    const particleState = ParticleField.deserialize(particleRecord);
    const solver = new GraphicsSolver({
      accelerator: accelerator as GraphicsAccelerator,
      build: build as GraphicsBVHBuild,
      leafSize,
      kdLeafSize,
      cullBackfaces,
      bsp: bspOptions,
      particles: particleOptions,
      scene,
    });
    // Replace the freshly constructed particle field with the serialized one.
    (solver as { particles: ParticleField }).particles = particleState;
    solver._size = scene.size;
    solver.touch();
    return solver;
  }
}
