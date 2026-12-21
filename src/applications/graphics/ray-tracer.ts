import { BVH } from "../../r-trees/index.ts";
import type { Bounds } from "../../core/index.ts";
import type { Scene } from "./scene.ts";
import type {
  Aabb,
  GraphicsAccelerator,
  GraphicsBVHBuild,
  Ray,
  RayHit,
  RayTraceOptions,
  RayTracerOptions,
  Vec3,
  WorldTriangle,
} from "./types.ts";
import {
  aabbIntersects,
  addVec3,
  emptyAabb,
  normalizeVec3,
  rayAabbInterval,
  rayTriangleIntersection,
  readVec3,
  scaleVec3,
  unionAabb,
} from "./math.ts";

const ACCELERATORS: readonly GraphicsAccelerator[] = ["bvh", "kd", "brute"];
const BUILDS: readonly GraphicsBVHBuild[] = ["sah", "median", "lbvh"];
const TIE_EPSILON = 1e-12;

interface KdNode {
  bounds: Aabb;
  leaf: boolean;
  indices: number[];
  left: KdNode | null;
  right: KdNode | null;
}

function toBounds(bounds: Aabb): Bounds {
  return { min: bounds.min, max: bounds.max };
}

function triangleCentroid(triangle: WorldTriangle): Vec3 {
  return [
    (triangle.bounds.min[0] + triangle.bounds.max[0]) * 0.5,
    (triangle.bounds.min[1] + triangle.bounds.max[1]) * 0.5,
    (triangle.bounds.min[2] + triangle.bounds.max[2]) * 0.5,
  ];
}

function indicesBounds(triangles: readonly WorldTriangle[], indices: readonly number[]): Aabb {
  let bounds = emptyAabb();
  for (const index of indices) {
    bounds = unionAabb(bounds, (triangles[index] as WorldTriangle).bounds);
  }
  return bounds;
}

function compareCentroid(
  triangles: readonly WorldTriangle[],
  axis: number,
  a: number,
  b: number,
): number {
  const ca = triangleCentroid(triangles[a] as WorldTriangle)[axis] as number;
  const cb = triangleCentroid(triangles[b] as WorldTriangle)[axis] as number;
  return ca - cb || a - b;
}

/** O(n) average: in-place quickselect of the index that belongs at `k`. */
function quickselectIndices(
  triangles: readonly WorldTriangle[],
  indices: number[],
  k: number,
  axis: number,
): void {
  let left = 0;
  let right = indices.length - 1;
  while (left < right) {
    const middle = (left + right) >> 1;
    // Median-of-three pivot choice.
    const a = indices[left] as number;
    const b = indices[middle] as number;
    const c = indices[right] as number;
    let pivotIndex = middle;
    if (compareCentroid(triangles, axis, a, b) < 0) {
      pivotIndex = compareCentroid(triangles, axis, b, c) < 0 ? middle : compareCentroid(triangles, axis, a, c) < 0 ? right : left;
    } else {
      pivotIndex = compareCentroid(triangles, axis, a, c) < 0 ? left : compareCentroid(triangles, axis, b, c) < 0 ? right : middle;
    }
    const pivot = indices[pivotIndex] as number;
    const pivotCoordinate = triangleCentroid(triangles[pivot] as WorldTriangle)[axis] as number;
    let i = left;
    let j = right;
    while (i <= j) {
      while ((triangleCentroid(triangles[indices[i] as number] as WorldTriangle)[axis] as number) < pivotCoordinate) i++;
      while ((triangleCentroid(triangles[indices[j] as number] as WorldTriangle)[axis] as number) > pivotCoordinate) j--;
      if (i <= j) {
        const swap = indices[i] as number;
        indices[i] = indices[j] as number;
        indices[j] = swap;
        i++;
        j--;
      }
    }
    if (k <= j) {
      right = j;
    } else if (k >= i) {
      left = i;
    } else {
      return;
    }
  }
}

/**
 * O(n log n) expected: binned SAH split selection with a median fallback. The split keeps both
 * sides at least floor(m/16) (for m > 16) so skewed data cannot produce linear depth; an optimal
 * SAH plane below that floor falls back to the median centroid split.
 */
function buildKd(
  triangles: readonly WorldTriangle[],
  indices: number[],
  leafSize: number,
): KdNode | null {
  if (indices.length === 0) {
    return null;
  }
  const bounds = indicesBounds(triangles, indices);
  if (indices.length <= leafSize) {
    return { bounds, leaf: true, indices: indices.slice(), left: null, right: null };
  }
  const centroidBounds = emptyAabb();
  for (const index of indices) {
    const c = triangleCentroid(triangles[index] as WorldTriangle);
    const min = centroidBounds.min as [number, number, number];
    const max = centroidBounds.max as [number, number, number];
    if (c[0] < min[0]) min[0] = c[0];
    if (c[1] < min[1]) min[1] = c[1];
    if (c[2] < min[2]) min[2] = c[2];
    if (c[0] > max[0]) max[0] = c[0];
    if (c[1] > max[1]) max[1] = c[1];
    if (c[2] > max[2]) max[2] = c[2];
  }
  let bestAxis = 0;
  let bestSpread = -1;
  for (let axis = 0; axis < 3; axis++) {
    const spread = (centroidBounds.max[axis] as number) - (centroidBounds.min[axis] as number);
    if (spread > bestSpread) {
      bestSpread = spread;
      bestAxis = axis;
    }
  }
  let leftIndices: number[] | null = null;
  let rightIndices: number[] | null = null;
  if (bestSpread > 0) {
    const BINS = 8;
    const minSide = indices.length > 16 ? Math.max(1, Math.floor(indices.length / 16)) : 1;
    let bestCost = Number.POSITIVE_INFINITY;
    let bestBin = -1;
    for (let axis = 0; axis < 3; axis++) {
      const minC = centroidBounds.min[axis] as number;
      const maxC = centroidBounds.max[axis] as number;
      const span = maxC - minC;
      if (span <= 0) {
        continue;
      }
      const counts = new Array<number>(BINS).fill(0);
      const binBounds: Aabb[] = Array.from({ length: BINS }, () => emptyAabb());
      const bins: number[] = [];
      for (const index of indices) {
        const c = triangleCentroid(triangles[index] as WorldTriangle)[axis] as number;
        let bin = Math.floor(((c - minC) / span) * BINS);
        if (bin >= BINS) bin = BINS - 1;
        if (bin < 0) bin = 0;
        bins.push(bin);
        counts[bin]++;
        binBounds[bin] = unionAabb(binBounds[bin] as Aabb, (triangles[index] as WorldTriangle).bounds);
      }
      const prefixCounts = new Array<number>(BINS).fill(0);
      const prefixBounds: Aabb[] = Array.from({ length: BINS }, () => emptyAabb());
      let runningCount = 0;
      let runningBounds = emptyAabb();
      for (let bin = 0; bin < BINS; bin++) {
        runningCount += counts[bin] as number;
        runningBounds = unionAabb(runningBounds, binBounds[bin] as Aabb);
        prefixCounts[bin] = runningCount;
        prefixBounds[bin] = runningBounds;
      }
      let rightCount = 0;
      let rightBounds = emptyAabb();
      for (let bin = BINS - 1; bin >= 1; bin--) {
        rightCount += counts[bin] as number;
        rightBounds = unionAabb(rightBounds, binBounds[bin] as Aabb);
        const leftCount = prefixCounts[bin - 1] as number;
        if (leftCount < minSide || rightCount < minSide) {
          continue;
        }
        const leftBounds = prefixBounds[bin - 1] as Aabb;
        const cost =
          surfaceArea(leftBounds) * leftCount + surfaceArea(rightBounds) * rightCount;
        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestBin = bin - 1;
        }
      }
    }
    if (bestBin >= 0) {
      const axis = bestAxis;
      const minC = centroidBounds.min[axis] as number;
      const maxC = centroidBounds.max[axis] as number;
      const span = maxC - minC;
      const left: number[] = [];
      const right: number[] = [];
      for (const index of indices) {
        const c = triangleCentroid(triangles[index] as WorldTriangle)[axis] as number;
        let bin = Math.floor(((c - minC) / span) * BINS);
        if (bin >= BINS) bin = BINS - 1;
        if (bin < 0) bin = 0;
        if (bin <= bestBin) {
          left.push(index);
        } else {
          right.push(index);
        }
      }
      if (left.length > 0 && right.length > 0) {
        leftIndices = left;
        rightIndices = right;
      }
    }
  }
  if (leftIndices === null || rightIndices === null) {
    const axis = bestAxis;
    const middle = indices.length >> 1;
    quickselectIndices(triangles, indices, middle, axis);
    leftIndices = indices.slice(0, middle);
    rightIndices = indices.slice(middle);
  }
  if (leftIndices.length === 0 || rightIndices.length === 0) {
    return { bounds, leaf: true, indices: indices.slice(), left: null, right: null };
  }
  const left = buildKd(triangles, leftIndices, leafSize);
  const right = buildKd(triangles, rightIndices, leafSize);
  return { bounds, leaf: false, indices: [], left, right };
}

function surfaceArea(bounds: Aabb): number {
  const dx = bounds.max[0] - bounds.min[0];
  const dy = bounds.max[1] - bounds.min[1];
  const dz = bounds.max[2] - bounds.min[2];
  return 2 * (dx * dy + dy * dz + dz * dx);
}

function validateRay(ray: Ray): { origin: Vec3; direction: Vec3 } {
  if (ray === null || typeof ray !== "object" || Array.isArray(ray)) {
    throw new TypeError("ray must be an object with origin and direction");
  }
  return {
    origin: readVec3(ray.origin, "ray.origin"),
    direction: normalizeVec3(readVec3(ray.direction, "ray.direction"), "ray.direction"),
  };
}

function resolveTraceOptions(options: RayTraceOptions | undefined): ResolvedTraceOptions {
  if (options === undefined) {
    return {};
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("ray trace options must be an object");
  }
  const maxDistance = options.maxDistance ?? Number.POSITIVE_INFINITY;
  if (typeof maxDistance !== "number" || Number.isNaN(maxDistance)) {
    throw new TypeError("maxDistance must be a number");
  }
  if (maxDistance < 0) {
    throw new RangeError("maxDistance must be non-negative");
  }
  for (const [name, value] of [
    ["anyHit", options.anyHit],
    ["cullBackfaces", options.cullBackfaces],
  ] as const) {
    if (value !== undefined && typeof value !== "boolean") {
      throw new TypeError(`${name} must be a boolean`);
    }
  }
  for (const [name, value] of [
    ["ignoreNodeId", options.ignoreNodeId],
    ["ignoreMeshId", options.ignoreMeshId],
  ] as const) {
    if (value !== undefined && typeof value !== "string") {
      throw new TypeError(`${name} must be a string`);
    }
  }
  return {
    maxDistance,
    anyHit: options.anyHit ?? false,
    ...(options.cullBackfaces === undefined ? {} : { cullBackfaces: options.cullBackfaces }),
    ...(options.ignoreNodeId === undefined ? {} : { ignoreNodeId: options.ignoreNodeId }),
    ...(options.ignoreMeshId === undefined ? {} : { ignoreMeshId: options.ignoreMeshId }),
  };
}

interface ResolvedTraceOptions {
  maxDistance?: number;
  anyHit?: boolean;
  cullBackfaces?: boolean;
  ignoreNodeId?: string;
  ignoreMeshId?: string;
}

/**
 * Stateful ray tracer over a {@link Scene}.
 *
 * The tracer compiles the scene's visible world-space triangles into one of three back ends:
 *
 * - `"bvh"` (default): Part 20 {@link BVH} with SAH, median, or LBVH build. Primary rays collect
 *   candidate boxes via `BVH.raycast`, sort by box entry, and test Möller–Trumbore intersections;
 *   shadow (`anyHit`) rays stop at the first hit. `refit()` updates boxes for transform animation
 *   in O(n) while keeping topology.
 * - `"kd"`: an internal static triangle kd-tree with binned SAH splits for scenes where spatial
 *   cuts tighten traversal. It rebuilds on scene changes; refit is not supported.
 * - `"brute"`: a linear triangle scan used as the differential reference.
 *
 * Tracing is O(log n + hits) average for built accelerators and O(n) worst/brute. The tracer
 * silently synchronizes with a changed scene version before a query: BVH refits when the triangle
 * count is unchanged and rebuilds otherwise; the kd-tree rebuilds.
 */
export class RayTracer {
  readonly accelerator: GraphicsAccelerator;
  readonly buildMethod: GraphicsBVHBuild;
  readonly leafSize: number;
  readonly kdLeafSize: number;
  readonly cullBackfaces: boolean;
  private scene: Scene;
  private triangles: WorldTriangle[] = [];
  private bvh: BVH<number> | null = null;
  private kdRoot: KdNode | null = null;
  private builtVersion = -1;

  constructor(scene: Scene, options: RayTracerOptions = {}) {
    if (scene === null || typeof scene !== "object") {
      throw new TypeError("RayTracer requires a Scene");
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("RayTracer options must be an object");
    }
    const accelerator = options.accelerator ?? "bvh";
    if (!ACCELERATORS.includes(accelerator)) {
      throw new RangeError(`unknown accelerator ${String(accelerator)}`);
    }
    const build = options.build ?? "sah";
    if (!BUILDS.includes(build)) {
      throw new RangeError(`unknown BVH build ${String(build)}`);
    }
    const leafSize = options.leafSize ?? 4;
    if (typeof leafSize !== "number" || !Number.isInteger(leafSize) || leafSize < 1) {
      throw new RangeError("leafSize must be a positive integer");
    }
    const kdLeafSize = options.kdLeafSize ?? 4;
    if (typeof kdLeafSize !== "number" || !Number.isInteger(kdLeafSize) || kdLeafSize < 1) {
      throw new RangeError("kdLeafSize must be a positive integer");
    }
    if (options.cullBackfaces !== undefined && typeof options.cullBackfaces !== "boolean") {
      throw new TypeError("cullBackfaces must be a boolean");
    }
    this.scene = scene;
    this.accelerator = accelerator;
    this.buildMethod = build;
    this.leafSize = leafSize;
    this.kdLeafSize = kdLeafSize;
    this.cullBackfaces = options.cullBackfaces ?? false;
    this.rebuild();
  }

  /** O(1): current scene reference. */
  get currentScene(): Scene {
    return this.scene;
  }

  /** O(1): number of world-space triangles in the current accelerator. */
  get triangleCount(): number {
    return this.triangles.length;
  }

  /** O(1): true when the tracer was built from the scene's current version. */
  get isCurrent(): boolean {
    return this.builtVersion === this.scene.version;
  }

  /** O(1): swaps the referenced scene and rebuilds. */
  setScene(scene: Scene): this {
    if (scene === null || typeof scene !== "object") {
      throw new TypeError("setScene requires a Scene");
    }
    this.scene = scene;
    return this.rebuild();
  }

  /** O(T log T) typical: re-extracts world triangles and rebuilds the selected accelerator. */
  rebuild(): this {
    const triangles = this.scene.worldTriangles();
    this.triangles = triangles;
    if (this.accelerator === "bvh") {
      const bvh = new BVH<number>({
        dimensions: 3,
        build: this.buildMethod,
        leafSize: this.leafSize,
      });
      bvh.build(
        triangles.map((triangle) => [toBounds(triangle.bounds), triangle.index] as const),
      );
      this.bvh = bvh;
      this.kdRoot = null;
    } else if (this.accelerator === "kd") {
      const indices = triangles.map((triangle) => triangle.index);
      this.kdRoot = buildKd(triangles, indices, this.kdLeafSize);
      this.bvh = null;
    } else {
      this.bvh = null;
      this.kdRoot = null;
    }
    this.builtVersion = this.scene.version;
    return this;
  }

  /**
   * O(T) for BVH (keeps topology and recomputes bounds) when the triangle count is unchanged;
   * otherwise falls back to a full rebuild. The kd-tree and brute paths rebuild/re-extract.
   */
  refit(): this {
    const triangles = this.scene.worldTriangles();
    if (
      this.accelerator === "bvh" &&
      this.bvh !== null &&
      triangles.length === this.triangles.length
    ) {
      const entries = triangles.map(
        (triangle) => [toBounds(triangle.bounds), triangle.index] as const,
      );
      try {
        this.bvh.refit(entries);
        this.triangles = triangles;
        this.builtVersion = this.scene.version;
        return this;
      } catch {
        return this.rebuild();
      }
    }
    return this.rebuild();
  }

  /** O(T) or O(T log T): synchronizes stale geometry before a query. */
  private sync(): void {
    if (this.builtVersion === this.scene.version) {
      return;
    }
    this.refit();
  }

  /**
   * O(log n + hits) average, O(n) worst: finds the nearest triangle hit (or any hit when
   * `anyHit` is true). Directions are normalized, so `hit.t` is Euclidean distance.
   */
  trace(ray: Ray, options: RayTraceOptions = {}): RayHit | undefined {
    const resolvedRay = validateRay(ray);
    const resolved = resolveTraceOptions(options);
    this.sync();
    const origin = resolvedRay.origin;
    const direction = resolvedRay.direction;
    const maxDistance = resolved.maxDistance ?? Number.POSITIVE_INFINITY;
    const cull = resolved.cullBackfaces ?? this.cullBackfaces;
    let best: RayHit | undefined;
    let bestT = maxDistance === Number.POSITIVE_INFINITY ? Number.POSITIVE_INFINITY : maxDistance + TIE_EPSILON;
    const consider = (triangle: WorldTriangle): RayHit | undefined => {
      if (resolved.ignoreNodeId !== undefined && triangle.nodeId === resolved.ignoreNodeId) {
        return undefined;
      }
      if (resolved.ignoreMeshId !== undefined && triangle.meshId === resolved.ignoreMeshId) {
        return undefined;
      }
      const intersection = rayTriangleIntersection(
        origin,
        direction,
        triangle.a,
        triangle.b,
        triangle.c,
        { cullBackfaces: cull },
      );
      if (intersection === null) {
        return undefined;
      }
      if (intersection.t > maxDistance + TIE_EPSILON) {
        return undefined;
      }
      const hit: RayHit = {
        t: intersection.t,
        point: addVec3(origin, scaleVec3(direction, intersection.t)),
        normal: intersection.normal,
        u: intersection.u,
        v: intersection.v,
        frontFace: intersection.frontFace,
        triangle,
        triangleIndex: triangle.index,
        meshId: triangle.meshId,
        nodeId: triangle.nodeId,
        materialId: triangle.materialId,
      };
      return hit;
    };
    if (this.accelerator === "brute") {
      for (const triangle of this.triangles) {
        const hit = consider(triangle);
        if (hit === undefined) {
          continue;
        }
        if (resolved.anyHit === true) {
          return hit;
        }
        if (
          hit.t < bestT - TIE_EPSILON ||
          (best !== undefined &&
            Math.abs(hit.t - best.t) <= TIE_EPSILON &&
            hit.triangleIndex < best.triangleIndex)
        ) {
          best = hit;
          bestT = hit.t + TIE_EPSILON;
        }
      }
      return best;
    }
    if (this.bvh !== null) {
      const candidates = this.bvh.raycast(origin, direction, maxDistance);
      for (const candidate of candidates) {
        if (candidate.tMin > bestT - TIE_EPSILON) {
          break;
        }
        const triangle = this.triangles[candidate.value];
        if (triangle === undefined) {
          continue;
        }
        const hit = consider(triangle);
        if (hit === undefined) {
          continue;
        }
        if (resolved.anyHit === true) {
          return hit;
        }
        if (
          hit.t < bestT - TIE_EPSILON ||
          (best !== undefined &&
            Math.abs(hit.t - best.t) <= TIE_EPSILON &&
            hit.triangleIndex < best.triangleIndex)
        ) {
          best = hit;
          bestT = hit.t + TIE_EPSILON;
        }
      }
      return best;
    }
    if (this.kdRoot !== null) {
      const stack: KdNode[] = [this.kdRoot];
      while (stack.length > 0) {
        const node = stack.pop() as KdNode;
        const interval = rayAabbInterval(origin, direction, node.bounds);
        if (interval === null || interval[1] < 0 || interval[0] > bestT) {
          continue;
        }
        if (node.leaf) {
          for (const index of node.indices) {
            const triangle = this.triangles[index];
            if (triangle === undefined) {
              continue;
            }
            const hit = consider(triangle);
            if (hit === undefined) {
              continue;
            }
            if (resolved.anyHit === true) {
              return hit;
            }
            if (
              hit.t < bestT - TIE_EPSILON ||
              (best !== undefined &&
                Math.abs(hit.t - best.t) <= TIE_EPSILON &&
                hit.triangleIndex < best.triangleIndex)
            ) {
              best = hit;
              bestT = hit.t + TIE_EPSILON;
            }
          }
          continue;
        }
        const left = node.left as KdNode;
        const right = node.right as KdNode;
        const leftInterval = rayAabbInterval(origin, direction, left.bounds);
        const rightInterval = rayAabbInterval(origin, direction, right.bounds);
        const leftHit =
          leftInterval !== null && leftInterval[1] >= 0 && leftInterval[0] <= bestT;
        const rightHit =
          rightInterval !== null && rightInterval[1] >= 0 && rightInterval[0] <= bestT;
        if (leftHit && rightHit) {
          if ((leftInterval as [number, number])[0] <= (rightInterval as [number, number])[0]) {
            stack.push(right, left);
          } else {
            stack.push(left, right);
          }
        } else if (leftHit) {
          stack.push(left);
        } else if (rightHit) {
          stack.push(right);
        }
      }
      return best;
    }
    return undefined;
  }

  /** Alias for {@link trace}. */
  cast(ray: Ray, options?: RayTraceOptions): RayHit | undefined {
    return this.trace(ray, options);
  }

  /** O(log n) average to the first hit: returns the first (any-hit) intersection. */
  traceShadow(ray: Ray, maxDistance = Number.POSITIVE_INFINITY): RayHit | undefined {
    return this.trace(ray, { anyHit: true, maxDistance });
  }

  /** O(log n) average: true when any geometry blocks the ray within `maxDistance`. */
  occluded(ray: Ray, maxDistance = Number.POSITIVE_INFINITY): boolean {
    return this.traceShadow(ray, maxDistance) !== undefined;
  }

  /** O(1): number of triangles in the current build. */
  get size(): number {
    return this.triangles.length;
  }

  /** O(n): validates the selected accelerator and (for BVH) its stored boxes. */
  validate(): true | string {
    if (this.builtVersion !== this.scene.version) {
      return "ray tracer is stale for the current scene version";
    }
    if (this.accelerator === "bvh") {
      if (this.bvh === null) {
        return "BVH accelerator is missing";
      }
      if (this.bvh.size !== this.triangles.length) {
        return `BVH holds ${this.bvh.size} entries for ${this.triangles.length} triangles`;
      }
      return this.bvh.validate();
    }
    if (this.accelerator === "kd") {
      const expected = this.triangles.length;
      if (expected === 0) {
        return this.kdRoot === null ? true : "empty kd-tree has a root";
      }
      if (this.kdRoot === null) {
        return "kd-tree root is missing";
      }
      const seen = new Set<number>();
      const stack: KdNode[] = [this.kdRoot];
      let leaves = 0;
      while (stack.length > 0) {
        const node = stack.pop() as KdNode;
        if (node.leaf) {
          leaves++;
          if (node.left !== null || node.right !== null) {
            return "kd-tree leaf has children";
          }
          if (node.indices.length === 0 || node.indices.length > this.kdLeafSize) {
            return "kd-tree leaf has invalid occupancy";
          }
          for (const index of node.indices) {
            if (index < 0 || index >= this.triangles.length) {
              return "kd-tree references an out-of-range triangle";
            }
            if (seen.has(index)) {
              return "kd-tree stores a triangle more than once";
            }
            seen.add(index);
          }
        } else {
          if (node.left === null || node.right === null) {
            return "kd-tree internal node is missing a child";
          }
          if (!aabbIntersects(node.bounds, node.left.bounds) || !aabbIntersects(node.bounds, node.right.bounds)) {
            return "kd-tree child bounds exceed the parent";
          }
          stack.push(node.left, node.right);
        }
      }
      if (seen.size !== this.triangles.length) {
        return `kd-tree stores ${seen.size} of ${this.triangles.length} triangles`;
      }
      return true;
    }
    return true;
  }
}
