import type { Bounds, Point } from "../../core/index.ts";
import { RTree } from "../../r-trees/index.ts";
import { UnionFind } from "../../sets/index.ts";
import { KdTree } from "../../spatial/index.ts";
import type { Metric } from "../../spatial/index.ts";
import {
  nonNegativeNumber,
  normalizePointList,
  positiveInteger,
} from "./common.ts";
import type {
  DataMiningPoint,
  DbscanBoxesOptions,
  DbscanOptions,
  DbscanResult,
} from "./types.ts";

interface ClusteringCore {
  readonly labels: number[];
  readonly core: boolean[];
  readonly clusterCount: number;
  readonly clusters: number[][];
  readonly noise: number[];
  readonly corePoints: number[];
}

/**
 * Shared DBSCAN labeling step over precomputed neighbourhood lists. Neighbour lists contain point
 * indices in ascending order. Core points are expanded in ascending point order with a FIFO queue;
 * a Part 24 `UnionFind` joins every adjacent pair of core points so cluster components are also
 * tracked explicitly. Border points keep the cluster of the first core point that reaches them.
 */
function clusterNeighbourhoods(
  neighbours: readonly (readonly number[])[],
  minPts: number,
): ClusteringCore {
  const n = neighbours.length;
  const core = new Array<boolean>(n).fill(false);
  const forest = new UnionFind<number>();
  for (let index = 0; index < n; index++) {
    if ((neighbours[index] as readonly number[]).length >= minPts) {
      core[index] = true;
      forest.makeSet(index);
    }
  }
  const labels = new Array<number>(n).fill(-1);
  let clusterCount = 0;
  const queue: number[] = [];
  for (let start = 0; start < n; start++) {
    if (!core[start] || labels[start] !== -1) {
      continue;
    }
    const clusterId = clusterCount++;
    labels[start] = clusterId;
    queue.length = 0;
    queue.push(start);
    let head = 0;
    while (head < queue.length) {
      const current = queue[head++] as number;
      for (const neighbour of neighbours[current] as readonly number[]) {
        if (core[neighbour]) {
          if (labels[neighbour] === -1) {
            labels[neighbour] = clusterId;
            queue.push(neighbour);
            forest.union(start, neighbour);
          } else {
            forest.union(current, neighbour);
          }
        } else if (labels[neighbour] === -1) {
          labels[neighbour] = clusterId;
        }
      }
    }
  }
  const clusters: number[][] = Array.from(
    { length: clusterCount },
    () => [],
  );
  const noise: number[] = [];
  const corePoints: number[] = [];
  for (let index = 0; index < n; index++) {
    const label = labels[index] as number;
    if (label === -1) {
      noise.push(index);
    } else {
      (clusters[label] as number[]).push(index);
    }
    if (core[index]) {
      corePoints.push(index);
    }
  }
  return {
    labels,
    core,
    clusterCount,
    clusters,
    noise,
    corePoints,
  };
}

function emptyResult(eps: number, minPts: number): DbscanResult {
  return {
    labels: [],
    clusters: [],
    noise: [],
    corePoints: [],
    clusterCount: 0,
    noiseCount: 0,
    eps,
    minPts,
  };
}

function makeResult(
  core: ClusteringCore,
  eps: number,
  minPts: number,
): DbscanResult {
  return {
    labels: core.labels,
    clusters: core.clusters,
    noise: core.noise,
    corePoints: core.corePoints,
    clusterCount: core.clusterCount,
    noiseCount: core.noise.length,
    eps,
    minPts,
  };
}

/**
 * Density-based spatial clustering of applications with noise (DBSCAN) over points.
 *
 * Each point's `eps`-neighbourhood is a radius query on a Part 15 `KdTree` built once over all
 * points. A point is core when its neighbourhood (including itself) has at least `minPts` points.
 * Clusters are the density-connected components of core points joined through shared
 * neighbourhoods; border points join the first core component that reaches them and remaining
 * points are noise (`labels[i] === -1`). A Part 24 `UnionFind` tracks core-point components.
 *
 * Expected cost is O(n log n + n · |neighbourhood|) for low-dimensional Euclidean data, O(n²) in
 * the worst case; a custom metric falls back to exact linear range scans inside the kd-tree.
 */
export function dbscan(
  pointsInput: Iterable<DataMiningPoint>,
  options?: DbscanOptions,
): DbscanResult {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const eps = nonNegativeNumber(options?.eps, "eps", 0.5);
  const minPts = positiveInteger(options?.minPts, "minPts", 4);
  const metric: Metric | undefined = options?.metric;
  if (metric !== undefined && typeof metric !== "function") {
    throw new TypeError("metric must be a function");
  }
  const normalized = normalizePointList(pointsInput);
  if (normalized.count === 0) {
    return emptyResult(eps, minPts);
  }
  const dimensions = normalized.dimensions;
  const points: number[][] = normalized.points;
  const tree = new KdTree<number>({
    dimensions,
    ...(metric === undefined ? {} : { metric }),
  });
  tree.build(
    points.map((point, index) => [point, index] as const),
  );
  const neighbours: number[][] = new Array(points.length);
  for (let index = 0; index < points.length; index++) {
    const found = tree.range(points[index] as number[], eps);
    const list = found.map((entry) => entry.value);
    list.sort((a, b) => a - b);
    neighbours[index] = list;
  }
  return makeResult(
    clusterNeighbourhoods(neighbours, minPts),
    eps,
    minPts,
  );
}

function readBounds(
  value: unknown,
  dimensions: number | undefined,
  name: string,
): { bounds: Bounds; dimensions: number } {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object with min and max`);
  }
  const box = value as Partial<Bounds>;
  const min = box.min;
  const max = box.max;
  if (!Array.isArray(min) || !Array.isArray(max)) {
    throw new TypeError(`${name} must have min and max arrays`);
  }
  if (dimensions === undefined) {
    if (min.length < 1) {
      throw new RangeError(`${name} must have at least one dimension`);
    }
  } else if (min.length !== dimensions || max.length !== dimensions) {
    throw new RangeError(`${name} must have ${dimensions} dimensions`);
  }
  const dimensionCount = dimensions ?? min.length;
  if (max.length !== dimensionCount || min.length !== dimensionCount) {
    throw new RangeError(`${name} min and max must have equal length`);
  }
  const minCopy = new Array<number>(dimensionCount);
  const maxCopy = new Array<number>(dimensionCount);
  for (let axis = 0; axis < dimensionCount; axis++) {
    const low = min[axis];
    const high = max[axis];
    if (
      typeof low !== "number" ||
      !Number.isFinite(low) ||
      typeof high !== "number" ||
      !Number.isFinite(high)
    ) {
      throw new TypeError(
        `${name}[${axis}] bounds must be finite numbers`,
      );
    }
    if (low > high) {
      throw new RangeError(`${name}.min must not exceed ${name}.max`);
    }
    minCopy[axis] = low;
    maxCopy[axis] = high;
  }
  return {
    bounds: { min: minCopy, max: maxCopy },
    dimensions: dimensionCount,
  };
}

function boxDistanceSquared(a: Bounds, b: Bounds): number {
  let sum = 0;
  for (let axis = 0; axis < a.min.length; axis++) {
    let gap = 0;
    const aMin = a.min[axis] as number;
    const aMax = a.max[axis] as number;
    const bMin = b.min[axis] as number;
    const bMax = b.max[axis] as number;
    if (aMax < bMin) {
      gap = bMin - aMax;
    } else if (bMax < aMin) {
      gap = aMin - bMax;
    }
    sum += gap * gap;
  }
  return sum;
}

/**
 * DBSCAN over axis-aligned boxes (extended objects). Two boxes are neighbours when the minimum
 * Euclidean distance between them is at most `eps` (default 0, touching or overlapping boxes).
 *
 * A Part 20 `RTree` over the boxes answers each neighbourhood query by searching the box expanded
 * by `eps` on every axis, then filtering candidates with the exact box-to-box distance. Core-point
 * detection, border assignment, and cluster numbering match {@link dbscan}.
 */
export function dbscanBoxes(
  boxesInput: Iterable<Bounds>,
  options?: DbscanBoxesOptions,
): DbscanResult {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const eps = nonNegativeNumber(options?.eps, "eps", 0);
  const minPts = positiveInteger(options?.minPts, "minPts", 4);
  let dimensions = options?.dimensions;
  if (dimensions !== undefined) {
    if (typeof dimensions !== "number" || !Number.isInteger(dimensions)) {
      throw new TypeError("dimensions must be an integer");
    }
    if (dimensions < 1) {
      throw new RangeError("dimensions must be at least 1");
    }
  }
  if (
    boxesInput === null ||
    typeof boxesInput !== "object" ||
    typeof (boxesInput as Iterable<unknown>)[Symbol.iterator] !== "function" ||
    typeof boxesInput === "string"
  ) {
    throw new TypeError("boxes must be an iterable of bounds");
  }
  const boxes: Bounds[] = [];
  let index = 0;
  for (const raw of boxesInput) {
    const read = readBounds(raw, dimensions, `boxes[${index}]`);
    dimensions = read.dimensions;
    boxes.push(read.bounds);
    index++;
  }
  if (boxes.length === 0) {
    return emptyResult(eps, minPts);
  }
  const dimensionCount = dimensions as number;
  const maxEntries = options?.maxEntries;
  if (maxEntries !== undefined) {
    if (typeof maxEntries !== "number" || !Number.isInteger(maxEntries)) {
      throw new TypeError("maxEntries must be an integer");
    }
    if (maxEntries < 2) {
      throw new RangeError("maxEntries must be at least 2");
    }
  }
  const tree = new RTree<number>({
    dimensions: dimensionCount,
    ...(maxEntries === undefined ? {} : { maxEntries }),
  });
  tree.bulkLoad(
    boxes.map((box, boxIndex) => [box, boxIndex] as const),
  );
  const epsSquared = eps * eps;
  const neighbours: number[][] = new Array(boxes.length);
  for (let boxIndex = 0; boxIndex < boxes.length; boxIndex++) {
    const box = boxes[boxIndex] as Bounds;
    const query: Bounds = {
      min: box.min.map((value) => value - eps),
      max: box.max.map((value) => value + eps),
    };
    const candidates = tree.search(query);
    const list: number[] = [];
    for (const candidate of candidates) {
      if (
        boxDistanceSquared(box, boxes[candidate] as Bounds) <= epsSquared
      ) {
        list.push(candidate);
      }
    }
    list.sort((a, b) => a - b);
    neighbours[boxIndex] = list;
  }
  return makeResult(
    clusterNeighbourhoods(neighbours, minPts),
    eps,
    minPts,
  );
}

/** Re-exported point type for the DBSCAN extended-object path. */
export type DbscanPoint = Point;
