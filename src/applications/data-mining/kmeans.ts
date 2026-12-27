import {
  resolveRandomSource,
  SeededRandom,
} from "../../core/index.ts";
import type { RandomSource } from "../../core/index.ts";
import {
  normalizePointList,
  nonNegativeNumber,
  positiveInteger,
} from "./common.ts";
import type {
  DataMiningPoint,
  KMeansEmptyClusterPolicy,
  KMeansOptions,
  KMeansResult,
} from "./types.ts";

interface KdNode {
  readonly boundsMin: number[];
  readonly boundsMax: number[];
  readonly sum: number[];
  readonly sumSquares: number;
  readonly count: number;
  readonly left: KdNode | null;
  readonly right: KdNode | null;
  readonly leaf: number[] | null;
  label: number;
}

interface PointTree {
  readonly root: KdNode;
  readonly points: number[][];
  readonly dimensions: number;
}

function compareAxis(
  points: readonly number[][],
  a: number,
  b: number,
  axis: number,
): number {
  const left = (points[a] as number[])[axis] as number;
  const right = (points[b] as number[])[axis] as number;
  if (left < right) {
    return -1;
  }
  if (left > right) {
    return 1;
  }
  return a - b;
}

function quickselect(
  indices: number[],
  start: number,
  end: number,
  kth: number,
  points: readonly number[][],
  axis: number,
): void {
  let left = start;
  let right = end;
  while (left < right) {
    const mid = (left + right) >> 1;
    const pivot = indices[mid] as number;
    let i = left;
    let j = right;
    while (i <= j) {
      while (compareAxis(points, indices[i] as number, pivot, axis) < 0) {
        i++;
      }
      while (compareAxis(points, indices[j] as number, pivot, axis) > 0) {
        j--;
      }
      if (i <= j) {
        const temp = indices[i] as number;
        indices[i] = indices[j] as number;
        indices[j] = temp;
        i++;
        j--;
      }
    }
    if (kth <= j) {
      right = j;
    } else if (kth >= i) {
      left = i;
    } else {
      return;
    }
  }
}

function buildPointTree(
  points: number[][],
  dimensions: number,
  leafSize: number,
): PointTree {
  const indices = new Array<number>(points.length);
  for (let index = 0; index < indices.length; index++) {
    indices[index] = index;
  }
  const build = (start: number, end: number, depth: number): KdNode => {
    const count = end - start;
    const boundsMin = new Array<number>(dimensions).fill(
      Number.POSITIVE_INFINITY,
    );
    const boundsMax = new Array<number>(dimensions).fill(
      Number.NEGATIVE_INFINITY,
    );
    const sum = new Array<number>(dimensions).fill(0);
    let sumSquares = 0;
    for (let position = start; position < end; position++) {
      const point = points[indices[position] as number] as number[];
      for (let axis = 0; axis < dimensions; axis++) {
        const value = point[axis] as number;
        if (value < (boundsMin[axis] as number)) {
          boundsMin[axis] = value;
        }
        if (value > (boundsMax[axis] as number)) {
          boundsMax[axis] = value;
        }
        sum[axis] = (sum[axis] as number) + value;
        sumSquares += value * value;
      }
    }
    if (count <= leafSize) {
      return {
        boundsMin,
        boundsMax,
        sum,
        sumSquares,
        count,
        left: null,
        right: null,
        leaf: indices.slice(start, end),
        label: -1,
      };
    }
    const axis = depth % dimensions;
    const median = start + (count >> 1);
    quickselect(indices, start, end - 1, median, points, axis);
    const left = build(start, median, depth + 1);
    const right = build(median, end, depth + 1);
    return {
      boundsMin,
      boundsMax,
      sum,
      sumSquares,
      count,
      left,
      right,
      leaf: null,
      label: -1,
    };
  };
  return { root: build(0, points.length, 0), points, dimensions };
}

function squaredDistance(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let axis = 0; axis < a.length; axis++) {
    const difference = (a[axis] as number) - (b[axis] as number);
    sum += difference * difference;
  }
  return sum;
}

function minDistanceSquaredToBox(
  center: readonly number[],
  node: KdNode,
): number {
  let sum = 0;
  for (let axis = 0; axis < center.length; axis++) {
    const value = center[axis] as number;
    const min = node.boundsMin[axis] as number;
    const max = node.boundsMax[axis] as number;
    let gap = 0;
    if (value < min) {
      gap = min - value;
    } else if (value > max) {
      gap = value - max;
    }
    sum += gap * gap;
  }
  return sum;
}

function maxDistanceSquaredToBox(
  center: readonly number[],
  node: KdNode,
): number {
  let sum = 0;
  for (let axis = 0; axis < center.length; axis++) {
    const value = center[axis] as number;
    const min = node.boundsMin[axis] as number;
    const max = node.boundsMax[axis] as number;
    const toMin = Math.abs(value - min);
    const toMax = Math.abs(value - max);
    const farthest = toMin >= toMax ? toMin : toMax;
    sum += farthest * farthest;
  }
  return sum;
}

function pruneCenters(
  node: KdNode,
  candidates: readonly number[],
  centers: readonly number[][],
): number[] {
  if (candidates.length <= 1) {
    return [...candidates];
  }
  const mins = new Array<number>(candidates.length);
  const maxs = new Array<number>(candidates.length);
  let bestMax = Number.POSITIVE_INFINITY;
  for (let index = 0; index < candidates.length; index++) {
    const center = centers[candidates[index] as number] as number[];
    const min = minDistanceSquaredToBox(center, node);
    const max = maxDistanceSquaredToBox(center, node);
    mins[index] = min;
    maxs[index] = max;
    if (max < bestMax) {
      bestMax = max;
    }
  }
  if (!Number.isFinite(bestMax)) {
    return [...candidates];
  }
  const tolerance = 1e-12 * (1 + Math.abs(bestMax));
  const survivors: number[] = [];
  for (let index = 0; index < candidates.length; index++) {
    if (!(bestMax + tolerance < (mins[index] as number))) {
      survivors.push(candidates[index] as number);
    }
  }
  return survivors.length > 0 ? survivors : [...candidates];
}

interface AssignmentResult {
  readonly sums: number[][];
  readonly counts: number[];
  readonly inertia: number;
}

function assignPoints(
  tree: PointTree,
  centers: readonly number[][],
  labels: number[],
): AssignmentResult {
  const k = centers.length;
  const dimensions = tree.dimensions;
  const sums: number[][] = new Array(k);
  for (let cluster = 0; cluster < k; cluster++) {
    sums[cluster] = new Array<number>(dimensions).fill(0);
  }
  const counts = new Array<number>(k).fill(0);
  let inertia = 0;
  const allCandidates: number[] = new Array(k);
  for (let cluster = 0; cluster < k; cluster++) {
    allCandidates[cluster] = cluster;
  }

  const wholesale = (node: KdNode, centerIndex: number): void => {
    const center = centers[centerIndex] as number[];
    const target = sums[centerIndex] as number[];
    for (let axis = 0; axis < dimensions; axis++) {
      target[axis] = (target[axis] as number) + (node.sum[axis] as number);
    }
    counts[centerIndex] = (counts[centerIndex] as number) + node.count;
    let centerNorm = 0;
    let dot = 0;
    for (let axis = 0; axis < dimensions; axis++) {
      const value = center[axis] as number;
      centerNorm += value * value;
      dot += value * (node.sum[axis] as number);
    }
    inertia +=
      node.sumSquares - 2 * dot + node.count * centerNorm;
  };

  const assignNode = (node: KdNode, candidates: readonly number[]): void => {
    if (node.count === 0) {
      return;
    }
    let survivors = candidates;
    if (survivors.length > 1) {
      survivors = pruneCenters(node, survivors, centers);
    }
    if (survivors.length === 1) {
      const winner = survivors[0] as number;
      wholesale(node, winner);
      if (node.leaf === null) {
        node.label = winner;
      } else {
        for (const pointIndex of node.leaf) {
          labels[pointIndex] = winner;
        }
      }
      return;
    }
    if (node.leaf !== null) {
      for (const pointIndex of node.leaf) {
        const point = tree.points[pointIndex] as number[];
        let bestCenter = survivors[0] as number;
        let bestDistance = squaredDistance(
          point,
          centers[bestCenter] as number[],
        );
        for (let index = 1; index < survivors.length; index++) {
          const candidate = survivors[index] as number;
          const distance = squaredDistance(
            point,
            centers[candidate] as number[],
          );
          if (distance < bestDistance) {
            bestDistance = distance;
            bestCenter = candidate;
          }
        }
        labels[pointIndex] = bestCenter;
        const target = sums[bestCenter] as number[];
        for (let axis = 0; axis < dimensions; axis++) {
          target[axis] = (target[axis] as number) + (point[axis] as number);
        }
        counts[bestCenter] = (counts[bestCenter] as number) + 1;
        inertia += bestDistance;
      }
      return;
    }
    node.label = -1;
    assignNode(node.left as KdNode, survivors);
    assignNode(node.right as KdNode, survivors);
  };

  assignNode(tree.root, allCandidates);

  // Propagate wholesale internal assignments to leaf labels.
  const propagate = (node: KdNode): void => {
    if (node.label >= 0) {
      const label = node.label;
      fillSubtree(node, label);
      return;
    }
    if (node.leaf === null) {
      propagate(node.left as KdNode);
      propagate(node.right as KdNode);
    }
  };
  const fillSubtree = (node: KdNode, label: number): void => {
    if (node.leaf !== null) {
      for (const pointIndex of node.leaf) {
        labels[pointIndex] = label;
      }
      return;
    }
    fillSubtree(node.left as KdNode, label);
    fillSubtree(node.right as KdNode, label);
  };
  propagate(tree.root);

  return { sums, counts, inertia: Math.max(0, inertia) };
}

function kmeansPlusPlus(
  points: readonly number[][],
  dimensions: number,
  k: number,
  rng: RandomSource,
): number[][] {
  const n = points.length;
  const chosen: number[] = [];
  const selected = new Array<boolean>(n).fill(false);
  const first = Math.min(n - 1, Math.max(0, Math.floor(rng.next() * n)));
  selected[first] = true;
  chosen.push(first);
  const nearest = new Array<number>(n);
  const firstPoint = points[first] as number[];
  for (let index = 0; index < n; index++) {
    nearest[index] = squaredDistance(points[index] as number[], firstPoint);
  }
  while (chosen.length < k) {
    let total = 0;
    for (let index = 0; index < n; index++) {
      total += nearest[index] as number;
    }
    let picked = -1;
    if (Number.isFinite(total) && total > 0) {
      const target = rng.next() * total;
      let cumulative = 0;
      for (let index = 0; index < n; index++) {
        cumulative += nearest[index] as number;
        if (target < cumulative) {
          picked = index;
          break;
        }
      }
      if (picked === -1) {
        // Rounding can land exactly on `total`; take the last positive-weight point.
        for (let index = n - 1; index >= 0; index--) {
          if ((nearest[index] as number) > 0) {
            picked = index;
            break;
          }
        }
      }
    }
    if (picked === -1) {
      for (let index = 0; index < n; index++) {
        if (!selected[index]) {
          picked = index;
          break;
        }
      }
    }
    if (picked === -1) {
      picked = 0;
    }
    selected[picked] = true;
    chosen.push(picked);
    const point = points[picked] as number[];
    for (let index = 0; index < n; index++) {
      const distance = squaredDistance(points[index] as number[], point);
      if (distance < (nearest[index] as number)) {
        nearest[index] = distance;
      }
    }
  }
  return chosen.map((index) => [...(points[index] as number[])]);
}

/**
 * k-means clustering with kd-tree filtering (Kanungo et al.).
 *
 * Points are indexed once in a balanced kd-tree whose nodes store bounding boxes, coordinate sums,
 * squared-norm sums, and counts. Every iteration assigns all points by descending the tree with
 * the current candidate centers: a center is discarded from a subtree when another center's maximum
 * distance to the subtree box is below that center's minimum distance to the box, and when one
 * candidate remains the entire subtree is accumulated from its cached sums in O(d). Leaves are
 * scanned directly. The result is exactly Lloyd's assignment for the same seeds and centers.
 *
 * Initial centers come from k-means++ when `centers` is not supplied. A cluster left empty is
 * re-seeded with the farthest point from its assigned center (or keeps its previous center when
 * `emptyCluster: "keep"`). Ties are broken by the lowest cluster index.
 */
export function kMeans(
  pointsInput: Iterable<DataMiningPoint>,
  options?: KMeansOptions,
): KMeansResult {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const normalized = normalizePointList(pointsInput);
  const points = normalized.points;
  const dimensions = normalized.dimensions;
  const n = normalized.count;
  const explicitCenters = options?.centers ?? options?.initialCenters;
  if (options?.centers !== undefined && options?.initialCenters !== undefined) {
    throw new TypeError("provide only one of centers and initialCenters");
  }
  if (explicitCenters !== undefined && !Array.isArray(explicitCenters)) {
    throw new TypeError("centers must be an array of points");
  }
  let k: number;
  if (options?.k !== undefined) {
    if (
      typeof options.k !== "number" ||
      !Number.isInteger(options.k) ||
      options.k < 1
    ) {
      if (typeof options.k !== "number" || !Number.isInteger(options.k)) {
        throw new TypeError("k must be an integer");
      }
      throw new RangeError("k must be at least 1");
    }
    k = options.k;
  } else if (explicitCenters !== undefined) {
    k = explicitCenters.length;
  } else if (n === 0) {
    k = 0;
  } else {
    throw new TypeError("k is required (or supply centers)");
  }
  if (explicitCenters !== undefined) {
    if (k !== explicitCenters.length) {
      throw new RangeError("k must match the number of initial centers");
    }
  }
  if (n === 0) {
    if (k > 0) {
      throw new RangeError("k must not exceed the number of points");
    }
    return {
      centers: [],
      labels: [],
      iterations: 0,
      inertia: 0,
      converged: true,
      k: 0,
      dimensions: 0,
    };
  }
  if (k < 1) {
    throw new RangeError("k must be at least 1");
  }
  if (k > n) {
    throw new RangeError("k must not exceed the number of points");
  }
  const maxIterations = positiveInteger(
    options?.maxIterations,
    "maxIterations",
    100,
  );
  const tolerance = nonNegativeNumber(options?.tolerance, "tolerance", 1e-6);
  const leafSize = positiveInteger(options?.leafSize, "leafSize", 16);
  const emptyCluster: KMeansEmptyClusterPolicy = options?.emptyCluster ?? "farthest";
  if (emptyCluster !== "farthest" && emptyCluster !== "keep") {
    throw new RangeError('emptyCluster must be "farthest" or "keep"');
  }

  let centers: number[][];
  if (explicitCenters !== undefined) {
    centers = explicitCenters.map((center, centerIndex) => {
      if (!Array.isArray(center)) {
        throw new TypeError(
          `centers[${centerIndex}] must be an array of finite numbers`,
        );
      }
      if (center.length !== dimensions) {
        throw new RangeError(
          `centers[${centerIndex}] must have ${dimensions} dimensions`,
        );
      }
      const copy = new Array<number>(dimensions);
      for (let axis = 0; axis < dimensions; axis++) {
        const value = center[axis];
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(
            `centers[${centerIndex}][${axis}] must be a finite number`,
          );
        }
        copy[axis] = value;
      }
      return copy;
    });
  } else {
    const rng = resolveRandomSource(options?.rng ?? options?.seed);
    centers = kmeansPlusPlus(points, dimensions, k, rng);
  }

  const tree = buildPointTree(points, dimensions, leafSize);
  const labels = new Array<number>(n).fill(0);
  let iterations = 0;
  let converged = false;
  const toleranceSquared = tolerance * tolerance;

  while (iterations < maxIterations) {
    const assignment = assignPoints(tree, centers, labels);
    const nextCenters: number[][] = new Array(k);
    const emptyClusters: number[] = [];
    for (let cluster = 0; cluster < k; cluster++) {
      const count = assignment.counts[cluster] as number;
      if (count > 0) {
        const sum = assignment.sums[cluster] as number[];
        const center = new Array<number>(dimensions);
        for (let axis = 0; axis < dimensions; axis++) {
          center[axis] = (sum[axis] as number) / count;
        }
        nextCenters[cluster] = center;
      } else {
        nextCenters[cluster] = [...(centers[cluster] as number[])];
        emptyClusters.push(cluster);
      }
    }
    if (emptyClusters.length > 0 && emptyCluster === "farthest") {
      const used = new Set<number>();
      for (const cluster of emptyClusters) {
        let bestPoint = -1;
        let bestDistance = -1;
        for (let index = 0; index < n; index++) {
          if (used.has(index)) {
            continue;
          }
          const assigned = labels[index] as number;
          const distance = squaredDistance(
            points[index] as number[],
            centers[assigned] as number[],
          );
          if (
            distance > bestDistance ||
            (distance === bestDistance &&
              (bestPoint === -1 || index < bestPoint))
          ) {
            bestDistance = distance;
            bestPoint = index;
          }
        }
        if (bestPoint >= 0) {
          used.add(bestPoint);
          nextCenters[cluster] = [...(points[bestPoint] as number[])];
        }
      }
    }

    let maxShiftSquared = 0;
    for (let cluster = 0; cluster < k; cluster++) {
      const oldCenter = centers[cluster] as number[];
      const newCenter = nextCenters[cluster] as number[];
      let shiftSquared = 0;
      for (let axis = 0; axis < dimensions; axis++) {
        const difference =
          (newCenter[axis] as number) - (oldCenter[axis] as number);
        shiftSquared += difference * difference;
      }
      if (shiftSquared > maxShiftSquared) {
        maxShiftSquared = shiftSquared;
      }
    }
    centers = nextCenters;
    iterations++;
    if (maxShiftSquared <= toleranceSquared) {
      converged = true;
      break;
    }
  }

  const finalAssignment = assignPoints(tree, centers, labels);
  return {
    centers,
    labels,
    iterations,
    inertia: finalAssignment.inertia,
    converged,
    k,
    dimensions,
  };
}
