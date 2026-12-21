import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { GeneralTree } from "../../trees/index.ts";
import type { TreeNode } from "../../trees/index.ts";
import type {
  Aabb,
  AddNodeOptions,
  Camera,
  Frustum,
  Material,
  Mat4,
  Mesh,
  MeshInput,
  RenderItem,
  RenderOrderMode,
  SceneNode,
  SceneNodeKind,
  TransformInput,
  Vec3,
  WorldTriangle,
} from "./types.ts";
import {
  IDENTITY_MAT4,
  aabbCenter,
  aabbFromPoints,
  aabbFromTriangle,
  aabbIntersectsFrustum,
  cloneAabb,
  emptyAabb,
  mat4Multiply,
  readMat4,
  readVec3,
  resolveCamera,
  resolveFrustum,
  resolveTransform,
  transformAabb,
  transformPoint,
  triangleNormal,
} from "./math.ts";
import { cloneMesh, materializeMesh } from "./mesh-utils.ts";

interface NodeState {
  id: string;
  kind: SceneNodeKind;
  name?: string;
  meshId?: string;
  materialId: string;
  parentId: string | null;
  localTransform: Mat4;
  visible: boolean;
}

interface RenderableEntry {
  state: NodeState;
  treeNode: TreeNode<NodeState>;
  worldMatrix: Mat4;
  bounds: Aabb;
  effectiveVisible: boolean;
}

const ROOT_ID = "root";

function isCamera(value: unknown): value is Camera {
  return (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    !("planes" in value) &&
    "position" in value
  );
}

/**
 * Hierarchical scene graph backed by Part 2's {@link GeneralTree}.
 *
 * Nodes are groups, mesh nodes, or instances of shared meshes. World matrices are composed
 * top-down and world-space bounding boxes bottom-up in one O(n) pass whenever the scene version
 * changes; culling then rejects whole subtrees with one AABB/frustum test per visited node.
 * World-space triangle extraction is cached for a version, so ray tracing and BSP compilation do
 * not re-transform geometry until the graph or a mesh changes.
 */
export class Scene extends ContainerBase<SceneNode> {
  private tree = new GeneralTree<NodeState>();
  private readonly rootState: NodeState;
  private rootTreeNode: TreeNode<NodeState>;
  private readonly nodeMap = new Map<string, TreeNode<NodeState>>();
  private readonly meshMap = new Map<string, Mesh>();
  private readonly materialMap = new Map<string, Material>();
  private nextNode = 1;
  private nextMesh = 1;
  private cachedVersion = -1;
  private worldMatrices = new Map<string, Mat4>();
  private worldBoundsMap = new Map<string, Aabb>();
  private effectiveVisibility = new Map<string, boolean>();
  private renderables: RenderableEntry[] = [];
  private triangleCache: WorldTriangle[] | null = null;
  private triangleCacheVersion = -1;

  constructor() {
    super();
    this.rootState = {
      id: ROOT_ID,
      kind: "group",
      name: "root",
      materialId: "default",
      parentId: null,
      localTransform: IDENTITY_MAT4,
      visible: true,
    };
    this.rootTreeNode = this.tree.addChild(null, this.rootState);
    this.materialMap.set("default", { id: "default" });
    this._version = 1;
  }

  /** O(1): bounded determinism helper for tests and tooling. */
  get rootId(): string {
    return ROOT_ID;
  }

  /** O(n): snapshot of all user nodes in preorder (root excluded). */
  override toArray(): SceneNode[] {
    const nodes: SceneNode[] = [];
    const stack: TreeNode<NodeState>[] = [];
    const rootChildren = [...this.tree.children(this.rootTreeNode)];
    for (let index = rootChildren.length - 1; index >= 0; index--) {
      stack.push(rootChildren[index] as TreeNode<NodeState>);
    }
    while (stack.length > 0) {
      const node = stack.pop() as TreeNode<NodeState>;
      nodes.push(node.value);
      const children = [...this.tree.children(node)];
      for (let index = children.length - 1; index >= 0; index--) {
        stack.push(children[index] as TreeNode<NodeState>);
      }
    }
    return nodes;
  }

  /** O(n): fail-fast snapshot iterator; any scene mutation invalidates it. */
  override [Symbol.iterator](): IterableIterator<SceneNode> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): true when a user node (not the internal root) has this id. */
  hasNode(id: string): boolean {
    return this.nodeMap.has(id);
  }

  /** O(1): live node snapshot by id, or `undefined`. */
  getNode(id: string): SceneNode | undefined {
    return this.nodeMap.get(id)?.value;
  }

  /** O(1): resolves a node or id, throwing RangeError when it is missing. */
  private resolveNode(nodeOrId: SceneNode | string, name = "node"): NodeState {
    const id = typeof nodeOrId === "string" ? nodeOrId : nodeOrId.id;
    const treeNode = this.nodeMap.get(id);
    if (treeNode === undefined) {
      throw new RangeError(`${name} ${id} does not exist`);
    }
    return treeNode.value;
  }

  private resolveParent(parent: SceneNode | string | undefined): TreeNode<NodeState> {
    if (parent === undefined) {
      return this.rootTreeNode;
    }
    const id = typeof parent === "string" ? parent : parent.id;
    if (id === ROOT_ID) {
      return this.rootTreeNode;
    }
    const treeNode = this.nodeMap.get(id);
    if (treeNode === undefined) {
      throw new RangeError(`parent node ${id} does not exist`);
    }
    return treeNode;
  }

  private generateNodeId(): string {
    while (true) {
      const id = `node-${this.nextNode++}`;
      if (!this.nodeMap.has(id)) {
        return id;
      }
    }
  }

  private generateMeshId(): string {
    while (true) {
      const id = `mesh-${this.nextMesh++}`;
      if (!this.meshMap.has(id)) {
        return id;
      }
    }
  }

  private ensureMaterial(id: string): Material {
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("materialId must be a non-empty string");
    }
    let material = this.materialMap.get(id);
    if (material === undefined) {
      material = { id };
      this.materialMap.set(id, material);
    }
    return material;
  }

  /** O(n): registers a mesh and adds a mesh node under `parent` (default root). */
  addMesh(input: MeshInput, options: AddNodeOptions = {}): SceneNode {
    const fallbackId = this.generateMeshId();
    const mesh = materializeMesh(input, fallbackId);
    if (this.meshMap.has(mesh.id)) {
      throw new RangeError(`mesh ${mesh.id} already exists`);
    }
    const parentNode = this.resolveParent(options.parent);
    const nodeId = options.id ?? this.generateNodeId();
    if (nodeId === ROOT_ID || this.nodeMap.has(nodeId)) {
      throw new RangeError(`node id ${nodeId} already exists`);
    }
    const materialId = options.materialId ?? mesh.materialId;
    this.ensureMaterial(materialId);
    this.meshMap.set(mesh.id, mesh);
    const state: NodeState = {
      id: nodeId,
      kind: "mesh",
      name: options.name,
      meshId: mesh.id,
      materialId,
      parentId: parentNode.value.id,
      localTransform: resolveTransform(options.transform),
      visible: options.visible ?? true,
    };
    const treeNode = this.tree.addChild(parentNode, state);
    this.nodeMap.set(nodeId, treeNode);
    this._size++;
    this.touch();
    return state;
  }

  /** O(depth + children): adds an empty group node. */
  addGroup(options: AddNodeOptions = {}): SceneNode {
    const parentNode = this.resolveParent(options.parent);
    const nodeId = options.id ?? this.generateNodeId();
    if (nodeId === ROOT_ID || this.nodeMap.has(nodeId)) {
      throw new RangeError(`node id ${nodeId} already exists`);
    }
    const materialId = options.materialId ?? "default";
    this.ensureMaterial(materialId);
    const state: NodeState = {
      id: nodeId,
      kind: "group",
      name: options.name,
      materialId,
      parentId: parentNode.value.id,
      localTransform: resolveTransform(options.transform),
      visible: options.visible ?? true,
    };
    const treeNode = this.tree.addChild(parentNode, state);
    this.nodeMap.set(nodeId, treeNode);
    this._size++;
    this.touch();
    return state;
  }

  /**
   * O(depth + children): adds an instance of shared mesh geometry. `source` may be a mesh id or a
   * mesh/instance node; the geometry is shared, only the local transform differs.
   */
  instance(source: SceneNode | string, options: AddNodeOptions = {}): SceneNode {
    let meshId: string;
    let defaultMaterial: string;
    if (typeof source === "string" && this.meshMap.has(source)) {
      const mesh = this.meshMap.get(source) as Mesh;
      meshId = mesh.id;
      defaultMaterial = mesh.materialId;
    } else {
      const state = this.resolveNode(source, "source");
      if (state.meshId === undefined) {
        throw new RangeError(`node ${state.id} has no mesh to instance`);
      }
      meshId = state.meshId;
      defaultMaterial = state.materialId;
    }
    if (!this.meshMap.has(meshId)) {
      throw new RangeError(`mesh ${meshId} does not exist`);
    }
    const parentNode = this.resolveParent(options.parent);
    const nodeId = options.id ?? this.generateNodeId();
    if (nodeId === ROOT_ID || this.nodeMap.has(nodeId)) {
      throw new RangeError(`node id ${nodeId} already exists`);
    }
    const materialId = options.materialId ?? defaultMaterial;
    this.ensureMaterial(materialId);
    const state: NodeState = {
      id: nodeId,
      kind: "instance",
      name: options.name,
      meshId,
      materialId,
      parentId: parentNode.value.id,
      localTransform: resolveTransform(options.transform),
      visible: options.visible ?? true,
    };
    const treeNode = this.tree.addChild(parentNode, state);
    this.nodeMap.set(nodeId, treeNode);
    this._size++;
    this.touch();
    return state;
  }

  /** O(1) transform validation: replaces a node's local transform. */
  setTransform(nodeOrId: SceneNode | string, transform: TransformInput): this {
    const state = this.resolveNode(nodeOrId);
    state.localTransform = resolveTransform(transform);
    this.touch();
    return this;
  }

  /** Alias for {@link setTransform}. */
  setLocalTransform(nodeOrId: SceneNode | string, transform: TransformInput): this {
    return this.setTransform(nodeOrId, transform);
  }

  /** O(1): toggles a node's local visibility (hidden groups hide their subtree). */
  setVisible(nodeOrId: SceneNode | string, visible: boolean): this {
    if (typeof visible !== "boolean") {
      throw new TypeError("visible must be a boolean");
    }
    const state = this.resolveNode(nodeOrId);
    state.visible = visible;
    this.touch();
    return this;
  }

  /** O(1): overrides a node's material id (auto-registering a plain material). */
  setMaterial(nodeOrId: SceneNode | string, materialId: string): this {
    if (typeof materialId !== "string" || materialId.length === 0) {
      throw new TypeError("materialId must be a non-empty string");
    }
    const state = this.resolveNode(nodeOrId);
    this.ensureMaterial(materialId);
    state.materialId = materialId;
    this.touch();
    return this;
  }

  /** O(subtree): removes a node and its subtree; returns whether it existed. */
  remove(nodeOrId: SceneNode | string): boolean {
    const id = typeof nodeOrId === "string" ? nodeOrId : nodeOrId.id;
    const treeNode = this.nodeMap.get(id);
    if (treeNode === undefined) {
      return false;
    }
    const stack: TreeNode<NodeState>[] = [treeNode];
    const ids: string[] = [];
    while (stack.length > 0) {
      const current = stack.pop() as TreeNode<NodeState>;
      ids.push(current.value.id);
      for (const child of this.tree.children(current)) {
        stack.push(child);
      }
    }
    this.tree.remove(treeNode);
    for (const removedId of ids) {
      this.nodeMap.delete(removedId);
    }
    this._size -= ids.length;
    this.touch();
    return true;
  }

  /** O(1): removes a node by id. */
  delete(nodeOrId: SceneNode | string): boolean {
    return this.remove(nodeOrId);
  }

  /** O(n): direct children of a node in insertion order. */
  children(nodeOrId: SceneNode | string): SceneNode[] {
    const treeNode =
      typeof nodeOrId === "string"
        ? this.nodeMap.get(nodeOrId)
        : this.nodeMap.get(nodeOrId.id);
    if (treeNode === undefined) {
      if (typeof nodeOrId === "string" && nodeOrId === ROOT_ID) {
        return [...this.tree.children(this.rootTreeNode)].map((node) => node.value);
      }
      throw new RangeError(`node ${typeof nodeOrId === "string" ? nodeOrId : nodeOrId.id} does not exist`);
    }
    return [...this.tree.children(treeNode)].map((node) => node.value);
  }

  /** O(n): parent snapshot, or `undefined` for a top-level node or the root. */
  parent(nodeOrId: SceneNode | string): SceneNode | undefined {
    const state = this.resolveNode(nodeOrId);
    if (state.parentId === null || state.parentId === ROOT_ID) {
      return undefined;
    }
    return this.nodeMap.get(state.parentId)?.value;
  }

  /** O(V + F): replaces a registered mesh's geometry in place. */
  replaceMesh(meshId: string, input: MeshInput): this {
    if (!this.meshMap.has(meshId)) {
      throw new RangeError(`mesh ${meshId} does not exist`);
    }
    if (input.id !== undefined && input.id !== meshId) {
      throw new RangeError("replacement mesh id must match the existing id");
    }
    const mesh = materializeMesh({ ...input, id: meshId }, meshId);
    this.meshMap.set(meshId, mesh);
    this.ensureMaterial(mesh.materialId);
    this.touch();
    return this;
  }

  /** O(n): removes a mesh when no node references it. */
  removeMesh(meshId: string): boolean {
    if (!this.meshMap.has(meshId)) {
      return false;
    }
    for (const treeNode of this.nodeMap.values()) {
      if (treeNode.value.meshId === meshId) {
        throw new RangeError(`mesh ${meshId} is still referenced by node ${treeNode.value.id}`);
      }
    }
    this.meshMap.delete(meshId);
    this.touch();
    return true;
  }

  /** O(1): a defensive mesh copy, or `undefined`. */
  getMesh(meshId: string): Mesh | undefined {
    const mesh = this.meshMap.get(meshId);
    return mesh === undefined ? undefined : cloneMesh(mesh);
  }

  /** O(m): mesh snapshots in registration order. */
  meshes(): Mesh[] {
    return [...this.meshMap.values()].map(cloneMesh);
  }

  /** O(1): registers a material; duplicate ids throw RangeError. */
  addMaterial(material: Material): this {
    if (material === null || typeof material !== "object" || Array.isArray(material)) {
      throw new TypeError("material must be an object");
    }
    if (typeof material.id !== "string" || material.id.length === 0) {
      throw new TypeError("material.id must be a non-empty string");
    }
    if (this.materialMap.has(material.id)) {
      throw new RangeError(`material ${material.id} already exists`);
    }
    if (material.color !== undefined) {
      readVec3(material.color, "material.color");
    }
    if (material.opacity !== undefined) {
      if (
        typeof material.opacity !== "number" ||
        !Number.isFinite(material.opacity) ||
        material.opacity < 0 ||
        material.opacity > 1
      ) {
        throw new RangeError("material.opacity must be in [0, 1]");
      }
    }
    if (material.doubleSided !== undefined && typeof material.doubleSided !== "boolean") {
      throw new TypeError("material.doubleSided must be a boolean");
    }
    this.materialMap.set(material.id, { ...material });
    this.touch();
    return this;
  }

  /** O(1): material snapshot, or `undefined`. */
  getMaterial(materialId: string): Material | undefined {
    const material = this.materialMap.get(materialId);
    return material === undefined ? undefined : { ...material };
  }

  /** O(m): material snapshots in registration order. */
  materials(): Material[] {
    return [...this.materialMap.values()].map((material) => ({ ...material }));
  }

  /** O(n): invalidates cached bounds and returns the root world-space bounding box. */
  updateWorldBounds(): Aabb {
    this.ensureDerived();
    return cloneAabb(this.worldBoundsMap.get(ROOT_ID) as Aabb);
  }

  /** O(n) first call after an edit; O(1) cached: world bounding box. */
  worldBounds(nodeOrId?: SceneNode | string): Aabb {
    this.ensureDerived();
    if (nodeOrId === undefined) {
      return cloneAabb(this.worldBoundsMap.get(ROOT_ID) as Aabb);
    }
    const state = this.resolveNode(nodeOrId);
    return cloneAabb(this.worldBoundsMap.get(state.id) as Aabb);
  }

  /** O(n): full traversal bounds update plus world matrices (cached until the next edit). */
  private ensureDerived(): void {
    if (this.cachedVersion === this._version) {
      return;
    }
    const worldMatrices = new Map<string, Mat4>();
    const worldBoundsMap = new Map<string, Aabb>();
    const effectiveVisibility = new Map<string, boolean>();
    const renderables: RenderableEntry[] = [];
    const ordered: Array<{
      treeNode: TreeNode<NodeState>;
      state: NodeState;
      worldMatrix: Mat4;
      effectiveVisible: boolean;
    }> = [];
    const stack: Array<{
      treeNode: TreeNode<NodeState>;
      parentWorld: Mat4;
      ancestorVisible: boolean;
      isRoot: boolean;
    }> = [
      {
        treeNode: this.rootTreeNode,
        parentWorld: IDENTITY_MAT4,
        ancestorVisible: true,
        isRoot: true,
      },
    ];
    while (stack.length > 0) {
      const frame = stack.pop() as {
        treeNode: TreeNode<NodeState>;
        parentWorld: Mat4;
        ancestorVisible: boolean;
        isRoot: boolean;
      };
      const state = frame.treeNode.value;
      const worldMatrix = frame.isRoot
        ? IDENTITY_MAT4
        : mat4Multiply(frame.parentWorld, state.localTransform);
      const effectiveVisible = frame.ancestorVisible && state.visible;
      worldMatrices.set(state.id, worldMatrix);
      effectiveVisibility.set(state.id, effectiveVisible);
      ordered.push({
        treeNode: frame.treeNode,
        state,
        worldMatrix,
        effectiveVisible,
      });
      const children = [...this.tree.children(frame.treeNode)];
      for (let index = children.length - 1; index >= 0; index--) {
        stack.push({
          treeNode: children[index] as TreeNode<NodeState>,
          parentWorld: worldMatrix,
          ancestorVisible: effectiveVisible,
          isRoot: false,
        });
      }
    }
    for (let index = ordered.length - 1; index >= 0; index--) {
      const entry = ordered[index] as (typeof ordered)[number];
      let bounds = emptyAabb();
      if (entry.state.meshId !== undefined) {
        const mesh = this.meshMap.get(entry.state.meshId);
        if (mesh !== undefined) {
          bounds = transformAabb(mesh.bounds, entry.worldMatrix);
        }
      }
      const children = [...this.tree.children(entry.treeNode)];
      for (const child of children) {
        const childBounds = worldBoundsMap.get(child.value.id);
        if (childBounds !== undefined) {
          bounds = unionBounds(bounds, childBounds);
        }
      }
      worldBoundsMap.set(entry.state.id, bounds);
    }
    for (const entry of ordered) {
      if (
        entry.state.id !== ROOT_ID &&
        entry.state.kind !== "group" &&
        entry.state.meshId !== undefined
      ) {
        renderables.push({
          state: entry.state,
          treeNode: entry.treeNode,
          worldMatrix: entry.worldMatrix,
          bounds: worldBoundsMap.get(entry.state.id) as Aabb,
          effectiveVisible: entry.effectiveVisible,
        });
      }
    }
    this.worldMatrices = worldMatrices;
    this.worldBoundsMap = worldBoundsMap;
    this.effectiveVisibility = effectiveVisibility;
    this.renderables = renderables;
    this.cachedVersion = this._version;
  }

  /**
   * O(visible nodes): frustum culls renderable leaves. A group outside the frustum skips its whole
   * subtree with one plane test; hidden nodes and subtrees are skipped before bounds tests.
   */
  cull(cameraOrFrustum: Camera | Frustum | readonly { normal: Vec3; d: number }[]): RenderItem[] {
    const cameraPosition = isCamera(cameraOrFrustum)
      ? resolveCamera(cameraOrFrustum).position
      : null;
    const planes = resolveFrustum(cameraOrFrustum);
    this.ensureDerived();
    const items: RenderItem[] = [];
    const stack: TreeNode<NodeState>[] = [];
    const rootChildren = [...this.tree.children(this.rootTreeNode)];
    for (let index = rootChildren.length - 1; index >= 0; index--) {
      stack.push(rootChildren[index] as TreeNode<NodeState>);
    }
    while (stack.length > 0) {
      const treeNode = stack.pop() as TreeNode<NodeState>;
      const state = treeNode.value;
      if (this.effectiveVisibility.get(state.id) !== true) {
        continue;
      }
      const bounds = this.worldBoundsMap.get(state.id) as Aabb;
      if (!aabbIntersectsFrustum(bounds, planes)) {
        continue;
      }
      if (state.kind === "group") {
        const children = [...this.tree.children(treeNode)];
        for (let index = children.length - 1; index >= 0; index--) {
          stack.push(children[index] as TreeNode<NodeState>);
        }
        continue;
      }
      if (state.meshId === undefined) {
        continue;
      }
      const depthSquared =
        cameraPosition === null
          ? 0
          : squaredDistance(cameraPosition, aabbCenter(bounds));
      items.push({
        nodeId: state.id,
        meshId: state.meshId,
        materialId: state.materialId,
        bounds: cloneAabb(bounds),
        worldMatrix: [...(this.worldMatrices.get(state.id) as Mat4)],
        depthSquared,
      });
    }
    return items;
  }

  /**
   * O(v log v) for v visible leaves after an O(n) bounds update: sorts culled leaves. The default
   * `"material"` mode groups leaves by material pipeline key, then orders near-to-far within a
   * group to minimize render-state changes while preserving early-depth rejection.
   */
  renderOrder(
    camera: Camera,
    options: { order?: RenderOrderMode } = {},
  ): RenderItem[] {
    const order = options.order ?? "material";
    if (
      order !== "material" &&
      order !== "front-to-back" &&
      order !== "back-to-front"
    ) {
      throw new RangeError(`unknown render order ${String(order)}`);
    }
    const items = this.cull(camera);
    const stateKey = (materialId: string): string => {
      const material = this.materialMap.get(materialId);
      const pipeline = material?.pipeline ?? materialId;
      return `${typeof pipeline === "number" ? "n" : "s"}:${String(pipeline)}:${materialId}`;
    };
    const byMaterial = (a: RenderItem, b: RenderItem): number => {
      const left = stateKey(a.materialId);
      const right = stateKey(b.materialId);
      if (left < right) return -1;
      if (left > right) return 1;
      return 0;
    };
    items.sort((a, b) => {
      if (order === "front-to-back") {
        return (
          a.depthSquared - b.depthSquared ||
          byMaterial(a, b) ||
          a.nodeId.localeCompare(b.nodeId)
        );
      }
      if (order === "back-to-front") {
        return (
          b.depthSquared - a.depthSquared ||
          byMaterial(a, b) ||
          a.nodeId.localeCompare(b.nodeId)
        );
      }
      return (
        byMaterial(a, b) ||
        a.depthSquared - b.depthSquared ||
        a.nodeId.localeCompare(b.nodeId)
      );
    });
    return items;
  }

  /**
   * O(V + F) first call per scene version, O(T) copy afterwards: transforms every visible mesh
   * instance into world-space triangles. `includeHidden` bypasses visibility and the cache.
   */
  worldTriangles(includeHidden = false): WorldTriangle[] {
    if (
      !includeHidden &&
      this.triangleCache !== null &&
      this.triangleCacheVersion === this._version
    ) {
      return this.triangleCache.slice();
    }
    this.ensureDerived();
    const triangles: WorldTriangle[] = [];
    for (const entry of this.renderables) {
      if (!includeHidden && !entry.effectiveVisible) {
        continue;
      }
      const mesh = this.meshMap.get(entry.state.meshId as string);
      if (mesh === undefined || mesh.triangles.length === 0) {
        continue;
      }
      const worldVertices: Vec3[] = mesh.vertices.map((vertex) =>
        transformPoint(entry.worldMatrix, vertex),
      );
      for (let triangleIndex = 0; triangleIndex < mesh.triangles.length; triangleIndex++) {
        const triangle = mesh.triangles[triangleIndex] as readonly [number, number, number];
        const a = worldVertices[triangle[0]] as Vec3;
        const b = worldVertices[triangle[1]] as Vec3;
        const c = worldVertices[triangle[2]] as Vec3;
        const normal = triangleNormal(a, b, c);
        if (normal === null) {
          continue;
        }
        triangles.push({
          index: triangles.length,
          a,
          b,
          c,
          normal,
          bounds: aabbFromTriangle(a, b, c),
          meshId: mesh.id,
          nodeId: entry.state.id,
          materialId: entry.state.materialId,
          triangleIndex,
        });
      }
    }
    if (!includeHidden) {
      this.triangleCache = triangles;
      this.triangleCacheVersion = this._version;
    }
    return triangles.slice();
  }

  /** O(n + meshes): deletes every node, mesh, and non-default material. */
  override clear(): void {
    this.tree = new GeneralTree<NodeState>();
    this.rootTreeNode = this.tree.addChild(null, this.rootState);
    this.nodeMap.clear();
    this.meshMap.clear();
    this.materialMap.clear();
    this.materialMap.set("default", { id: "default" });
    this.nextNode = 1;
    this.nextMesh = 1;
    this._size = 0;
    this.cachedVersion = -1;
    this.triangleCache = null;
    this.triangleCacheVersion = -1;
    this.touch();
  }

  /**
   * O(n + V + F): validates tree structure, parent ids, node kinds, material/mesh references,
   * local transform finiteness, mesh index bounds, and derived cache consistency.
   */
  override validate(): true | string {
    let counted = 0;
    const seen = new Set<string>();
    const stack: Array<{ treeNode: TreeNode<NodeState>; parentId: string | null }> = [
      { treeNode: this.rootTreeNode, parentId: null },
    ];
    while (stack.length > 0) {
      const { treeNode, parentId } = stack.pop() as {
        treeNode: TreeNode<NodeState>;
        parentId: string | null;
      };
      const state = treeNode.value;
      if (state === null || typeof state !== "object") {
        return "scene node state is missing";
      }
      if (state.id === ROOT_ID) {
        if (parentId !== null) return "root node has a parent id";
      } else {
        counted++;
        if (seen.has(state.id)) return `duplicate node id ${state.id}`;
        seen.add(state.id);
        if (this.nodeMap.get(state.id)?.value !== state) {
          return `node ${state.id} is missing from the node map`;
        }
        if (parentId !== null && state.parentId !== parentId) {
          return `node ${state.id} parent id ${String(state.parentId)} disagrees with tree`;
        }
      }
      if (state.parentId !== parentId) {
        return `node ${state.id} parent id does not match the tree`;
      }
      if (
        state.kind !== "group" &&
        state.kind !== "mesh" &&
        state.kind !== "instance"
      ) {
        return `node ${state.id} has invalid kind ${String(state.kind)}`;
      }
      if (state.kind === "group" && state.meshId !== undefined) {
        return `group ${state.id} must not reference a mesh`;
      }
      if (state.kind !== "group") {
        if (state.meshId === undefined || !this.meshMap.has(state.meshId)) {
          return `node ${state.id} references missing mesh ${String(state.meshId)}`;
        }
      }
      if (!this.materialMap.has(state.materialId)) {
        return `node ${state.id} references missing material ${state.materialId}`;
      }
      if (typeof state.visible !== "boolean") {
        return `node ${state.id} has non-boolean visibility`;
      }
      try {
        readMat4(state.localTransform, `node ${state.id} transform`);
      } catch (error) {
        return error instanceof Error ? error.message : String(error);
      }
      const children = [...this.tree.children(treeNode)];
      for (let index = children.length - 1; index >= 0; index--) {
        stack.push({ treeNode: children[index] as TreeNode<NodeState>, parentId: state.id });
      }
    }
    if (counted !== this._size || this.nodeMap.size !== this._size) {
      return `scene size ${this._size} disagrees with ${counted} nodes`;
    }
    for (const [id, treeNode] of this.nodeMap) {
      if (treeNode.value.id !== id) {
        return `node map key ${id} disagrees with node id ${treeNode.value.id}`;
      }
    }
    for (const [meshId, mesh] of this.meshMap) {
      try {
        const checked = materializeMesh({ ...mesh, id: meshId }, meshId);
        const expectedBounds =
          checked.vertices.length === 0
            ? emptyAabb()
            : aabbFromPoints(checked.vertices);
        if (
          mesh.bounds.min.some((value, axis) => !sameNumber(value, expectedBounds.min[axis] as number)) ||
          mesh.bounds.max.some((value, axis) => !sameNumber(value, expectedBounds.max[axis] as number))
        ) {
          return `mesh ${meshId} bounds are stale`;
        }
      } catch (error) {
        return error instanceof Error ? error.message : String(error);
      }
    }
    try {
      this.ensureDerived();
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    if (this.worldBoundsMap.size !== this._size + 1) {
      return "derived world bounds cache is incomplete";
    }
    return true;
  }

  /** O(n + meshes + materials): serializes the whole scene graph and shared registries. */
  override serialize(): string {
    const nodes = this.toArray().map((node) => ({
      id: node.id,
      kind: node.kind,
      ...(node.name === undefined ? {} : { name: node.name }),
      ...(node.meshId === undefined ? {} : { meshId: node.meshId }),
      materialId: node.materialId,
      parentId: node.parentId,
      transform: [...node.localTransform],
      visible: node.visible,
    }));
    return serializeRecord("GraphicsScene", {
      nodes,
      meshes: [...this.meshMap.values()].map((mesh) => ({
        id: mesh.id,
        vertices: mesh.vertices.map((vertex) => [...vertex]),
        triangles: mesh.triangles.map((triangle) => [...triangle]),
        materialId: mesh.materialId,
      })),
      materials: this.materials(),
    });
  }

  /** O(n + meshes + materials): restores a scene from {@link serialize}. */
  static deserialize(json: unknown): Scene {
    const record = parseSerialized(json, "GraphicsScene");
    const scene = new Scene();
    const rawMaterials = readArray(record, "materials");
    for (let index = 0; index < rawMaterials.length; index++) {
      const item = readObject(rawMaterials[index], `materials[${index}]`);
      const id = readString(item, "id");
      if (id === "default") {
        const existing = scene.materialMap.get("default") as Material;
        if (item.pipeline !== undefined) {
          (existing as { pipeline?: string | number }).pipeline = validatePipeline(item.pipeline, `materials[${index}].pipeline`);
        }
        if (item.color !== undefined) {
          (existing as { color?: Vec3 }).color = readVec3(item.color, `materials[${index}].color`);
        }
        if (item.opacity !== undefined) {
          const opacity = readNumber(item, "opacity");
          if (opacity < 0 || opacity > 1) {
            throw new RangeError(`materials[${index}].opacity must be in [0, 1]`);
          }
          (existing as { opacity?: number }).opacity = opacity;
        }
        if (item.doubleSided !== undefined) {
          if (typeof item.doubleSided !== "boolean") {
            throw new TypeError(`materials[${index}].doubleSided must be a boolean`);
          }
          (existing as { doubleSided?: boolean }).doubleSided = item.doubleSided;
        }
        continue;
      }
      const material: Material = {
        id,
        ...(item.pipeline === undefined ? {} : { pipeline: validatePipeline(item.pipeline, `materials[${index}].pipeline`) }),
        ...(item.color === undefined ? {} : { color: readVec3(item.color, `materials[${index}].color`) }),
        ...(item.opacity === undefined ? {} : { opacity: readNumber(item, "opacity") }),
        ...(item.doubleSided === undefined ? {} : { doubleSided: validateBoolean(item.doubleSided, `materials[${index}].doubleSided`) }),
      };
      scene.addMaterial(material);
    }
    const rawMeshes = readArray(record, "meshes");
    for (let index = 0; index < rawMeshes.length; index++) {
      const item = readObject(rawMeshes[index], `meshes[${index}]`);
      const id = readString(item, "id");
      if (scene.meshMap.has(id)) {
        throw new TypeError(`duplicate mesh id ${id}`);
      }
      const verticesRaw = readArray(item, "vertices");
      const vertices: Vec3[] = verticesRaw.map((vertex, vertexIndex) =>
        readVec3(vertex, `meshes[${index}].vertices[${vertexIndex}]`),
      );
      const trianglesRaw = readArray(item, "triangles");
      const triangles: [number, number, number][] = trianglesRaw.map(
        (triangle, triangleIndex) => {
          if (!Array.isArray(triangle) || triangle.length !== 3) {
            throw new TypeError(`meshes[${index}].triangles[${triangleIndex}] must be an index triple`);
          }
          return [
            readIntegerValue(triangle[0], `meshes[${index}].triangles[${triangleIndex}][0]`),
            readIntegerValue(triangle[1], `meshes[${index}].triangles[${triangleIndex}][1]`),
            readIntegerValue(triangle[2], `meshes[${index}].triangles[${triangleIndex}][2]`),
          ];
        },
      );
      const materialId =
        item.materialId === undefined ? "default" : readString(item, "materialId");
      scene.ensureMaterial(materialId);
      scene.meshMap.set(
        id,
        materializeMesh({ id, vertices, triangles, materialId }, id),
      );
    }
    const rawNodes = readArray(record, "nodes");
    let counted = 0;
    for (let index = 0; index < rawNodes.length; index++) {
      const item = readObject(rawNodes[index], `nodes[${index}]`);
      const id = readString(item, "id");
      if (id === ROOT_ID || scene.nodeMap.has(id)) {
        throw new TypeError(`duplicate or reserved node id ${id}`);
      }
      const kind = readString(item, "kind");
      if (kind !== "group" && kind !== "mesh" && kind !== "instance") {
        throw new TypeError(`nodes[${index}].kind is invalid`);
      }
      const materialId = readString(item, "materialId");
      if (!scene.materialMap.has(materialId)) {
        throw new TypeError(`nodes[${index}] references unknown material ${materialId}`);
      }
      const parentId = item.parentId === null ? null : readString(item, "parentId");
      let parentNode: TreeNode<NodeState>;
      if (parentId === null || parentId === ROOT_ID) {
        parentNode = scene.rootTreeNode;
      } else {
        const parent = scene.nodeMap.get(parentId);
        if (parent === undefined) {
          throw new TypeError(`nodes[${index}] references a parent that has not been defined`);
        }
        parentNode = parent;
      }
      const transformRaw = readArray(item, "transform");
      if (transformRaw.length !== 16) {
        throw new TypeError(`nodes[${index}].transform must have 16 numbers`);
      }
      const transform = readMat4(transformRaw, `nodes[${index}].transform`);
      const visible = validateBoolean(item.visible, `nodes[${index}].visible`);
      let meshId: string | undefined;
      if (kind !== "group") {
        meshId = readString(item, "meshId");
        if (!scene.meshMap.has(meshId)) {
          throw new TypeError(`nodes[${index}] references unknown mesh ${meshId}`);
        }
      } else if (item.meshId !== undefined) {
        throw new TypeError(`nodes[${index}] is a group and must not have a meshId`);
      }
      const state: NodeState = {
        id,
        kind,
        ...(item.name === undefined ? {} : { name: readString(item, "name") }),
        ...(meshId === undefined ? {} : { meshId }),
        materialId,
        parentId: parentNode.value.id,
        localTransform: transform,
        visible,
      };
      const treeNode = scene.tree.addChild(parentNode, state);
      scene.nodeMap.set(id, treeNode);
      counted++;
    }
    scene._size = counted;
    scene.touch();
    return scene;
  }

}

function unionBounds(a: Aabb, b: Aabb): Aabb {
  if (a.min[0] === Number.POSITIVE_INFINITY) {
    return b;
  }
  if (b.min[0] === Number.POSITIVE_INFINITY) {
    return a;
  }
  return {
    min: [
      Math.min(a.min[0], b.min[0]),
      Math.min(a.min[1], b.min[1]),
      Math.min(a.min[2], b.min[2]),
    ],
    max: [
      Math.max(a.max[0], b.max[0]),
      Math.max(a.max[1], b.max[1]),
      Math.max(a.max[2], b.max[2]),
    ],
  };
}

function squaredDistance(a: Vec3, b: Vec3): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

function sameNumber(a: number, b: number): boolean {
  return a === b || Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b));
}

function validatePipeline(value: unknown, name: string): string | number {
  if (typeof value !== "string" && typeof value !== "number") {
    throw new TypeError(`${name} must be a string or number`);
  }
  if (typeof value === "number" && !Number.isFinite(value)) {
    throw new TypeError(`${name} must be finite`);
  }
  return value;
}

function validateBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function readIntegerValue(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}
