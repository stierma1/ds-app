import { BinaryHeap } from "../../heaps/index.ts";
import { euclideanDistance } from "../../spatial/index.ts";
import type { Metric } from "../../spatial/index.ts";
import {
  normalizePointList,
  positiveInteger,
} from "./common.ts";
import type {
  AgglomerativeAlgorithm,
  AgglomerativeLinkage,
  AgglomerativeMerge,
  AgglomerativeOptions,
  AgglomerativeResult,
  DataMiningPoint,
} from "./types.ts";

/** Flat triangular distance table indexed by cluster ids `0..2n-2`. */
class DistanceStore {
  private readonly maxIds: number;
  private readonly values: Float64Array;

  constructor(maxIds: number) {
    this.maxIds = maxIds;
    const length = maxIds > 1 ? (maxIds * (maxIds - 1)) / 2 : 0;
    this.values = new Float64Array(length);
  }

  private index(a: number, b: number): number {
    const low = a < b ? a : b;
    const high = a < b ? b : a;
    return (
      (low * (2 * this.maxIds - low - 1)) / 2 + (high - low - 1)
    );
  }

  get(a: number, b: number): number {
    if (a === b) {
      return 0;
    }
    return this.values[this.index(a, b)] as number;
  }

  set(a: number, b: number, value: number): void {
    if (a === b) {
      return;
    }
    this.values[this.index(a, b)] = value;
  }
}

function linkageDistance(
  linkage: AgglomerativeLinkage,
  dLeftX: number,
  dRightX: number,
  dLeftRight: number,
  sizeLeft: number,
  sizeRight: number,
  sizeX: number,
): number {
  switch (linkage) {
    case "single":
      return Math.min(dLeftX, dRightX);
    case "complete":
      return Math.max(dLeftX, dRightX);
    case "average":
      return (
        (sizeLeft * dLeftX + sizeRight * dRightX) /
        (sizeLeft + sizeRight)
      );
    case "ward": {
      const numerator =
        (sizeLeft + sizeX) * dLeftX * dLeftX +
        (sizeRight + sizeX) * dRightX * dRightX -
        sizeX * dLeftRight * dLeftRight;
      const denominator = sizeLeft + sizeRight + sizeX;
      const value = numerator / denominator;
      return Math.sqrt(value > 0 ? value : 0);
    }
  }
}

interface MergeState {
  readonly n: number;
  readonly maxIds: number;
  readonly store: DistanceStore;
  readonly active: boolean[];
  readonly sizes: number[];
  readonly minLeaf: number[];
  readonly leftChild: number[];
  readonly rightChild: number[];
  nextId: number;
  activeCount: number;
}

function createState(
  points: readonly number[][],
  metric: Metric,
): MergeState {
  const n = points.length;
  const maxIds = n > 1 ? 2 * n - 1 : n;
  const store = new DistanceStore(maxIds);
  const active = new Array<boolean>(maxIds).fill(false);
  const sizes = new Array<number>(maxIds).fill(0);
  const minLeaf = new Array<number>(maxIds).fill(-1);
  const leftChild = new Array<number>(maxIds).fill(-1);
  const rightChild = new Array<number>(maxIds).fill(-1);
  for (let index = 0; index < n; index++) {
    active[index] = true;
    sizes[index] = 1;
    minLeaf[index] = index;
  }
  for (let left = 0; left < n; left++) {
    for (let right = left + 1; right < n; right++) {
      const distance = metric(
        points[left] as number[],
        points[right] as number[],
      );
      if (typeof distance !== "number" || !Number.isFinite(distance)) {
        throw new RangeError("metric must return finite distances");
      }
      if (distance < 0) {
        throw new RangeError("metric must return non-negative distances");
      }
      store.set(left, right, distance);
    }
  }
  return {
    n,
    maxIds,
    store,
    active,
    sizes,
    minLeaf,
    leftChild,
    rightChild,
    nextId: n,
    activeCount: n,
  };
}

function applyMerge(
  state: MergeState,
  a: number,
  b: number,
  distance: number,
  linkage: AgglomerativeLinkage,
  merges: AgglomerativeMerge[],
  onNewDistance?: (x: number, newId: number, value: number) => void,
): number {
  const left = a < b ? a : b;
  const right = a < b ? b : a;
  const newId = state.nextId++;
  const leftSize = state.sizes[left] as number;
  const rightSize = state.sizes[right] as number;
  state.active[left] = false;
  state.active[right] = false;
  state.active[newId] = true;
  const size = leftSize + rightSize;
  state.sizes[newId] = size;
  state.minLeaf[newId] = Math.min(
    state.minLeaf[left] as number,
    state.minLeaf[right] as number,
  );
  state.leftChild[newId] = left;
  state.rightChild[newId] = right;
  merges.push({
    id: newId,
    left,
    right,
    distance,
    size,
    leftSize,
    rightSize,
  });
  for (let other = 0; other < newId; other++) {
    if (!state.active[other]) {
      continue;
    }
    const distanceLeft = state.store.get(left, other);
    const distanceRight = state.store.get(right, other);
    const updated = linkageDistance(
      linkage,
      distanceLeft,
      distanceRight,
      distance,
      leftSize,
      rightSize,
      state.sizes[other] as number,
    );
    state.store.set(newId, other, updated);
    if (onNewDistance !== undefined) {
      onNewDistance(other, newId, updated);
    }
  }
  state.activeCount--;
  return newId;
}

function collectLeaves(
  id: number,
  n: number,
  leftChild: readonly number[],
  rightChild: readonly number[],
): number[] {
  if (id < n) {
    return [id];
  }
  const leaves: number[] = [];
  const stack: number[] = [id];
  while (stack.length > 0) {
    const current = stack.pop() as number;
    if (current < n) {
      leaves.push(current);
    } else {
      stack.push(rightChild[current] as number);
      stack.push(leftChild[current] as number);
    }
  }
  return leaves;
}

function finalizeResult(
  state: MergeState,
  activeIds: number[],
  merges: AgglomerativeMerge[],
  linkage: AgglomerativeLinkage,
  algorithm: "heap" | "nn-chain",
): AgglomerativeResult {
  const n = state.n;
  activeIds.sort(
    (a, b) => (state.minLeaf[a] as number) - (state.minLeaf[b] as number),
  );
  const labels = new Array<number>(n).fill(-1);
  const clusters: number[][] = [];
  for (let label = 0; label < activeIds.length; label++) {
    const leaves = collectLeaves(
      activeIds[label] as number,
      n,
      state.leftChild,
      state.rightChild,
    );
    leaves.sort((a, b) => a - b);
    clusters.push(leaves);
    for (const leaf of leaves) {
      labels[leaf] = label;
    }
  }
  return {
    labels,
    clusters,
    merges,
    clusterCount: activeIds.length,
    linkage,
    algorithm,
  };
}

interface HeapEntry {
  readonly distance: number;
  readonly a: number;
  readonly b: number;
}

function runHeap(
  state: MergeState,
  linkage: AgglomerativeLinkage,
  targetClusters: number,
  threshold: number,
): { activeIds: number[]; merges: AgglomerativeMerge[] } {
  const heap = new BinaryHeap<HeapEntry>((left, right) => {
    if (left.distance !== right.distance) {
      return left.distance - right.distance;
    }
    if (left.a !== right.a) {
      return left.a - right.a;
    }
    return left.b - right.b;
  });
  const n = state.n;
  for (let left = 0; left < n; left++) {
    for (let right = left + 1; right < n; right++) {
      heap.push({
        distance: state.store.get(left, right),
        a: left,
        b: right,
      });
    }
  }
  const merges: AgglomerativeMerge[] = [];
  while (state.activeCount > targetClusters && !heap.isEmpty()) {
    const entry = heap.pop() as HeapEntry;
    if (!state.active[entry.a] || !state.active[entry.b]) {
      continue;
    }
    if (entry.distance > threshold) {
      break;
    }
    applyMerge(
      state,
      entry.a,
      entry.b,
      entry.distance,
      linkage,
      merges,
      (other, newId, value) => {
        const low = other < newId ? other : newId;
        const high = other < newId ? newId : other;
        heap.push({ distance: value, a: low, b: high });
      },
    );
  }
  const activeIds: number[] = [];
  for (let id = 0; id < state.nextId; id++) {
    if (state.active[id]) {
      activeIds.push(id);
    }
  }
  return { activeIds, merges };
}

function runNearestNeighborChain(
  state: MergeState,
  linkage: AgglomerativeLinkage,
  k: number | undefined,
  threshold: number,
): { activeIds: number[]; merges: AgglomerativeMerge[] } {
  const n = state.n;
  const nearest = new Array<number>(state.maxIds).fill(-1);
  const nearestDistance = new Array<number>(state.maxIds).fill(
    Number.POSITIVE_INFINITY,
  );
  const fullMerges: AgglomerativeMerge[] = [];

  const recomputeNearest = (cluster: number): number => {
    let best = -1;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (let other = 0; other < state.nextId; other++) {
      if (other === cluster || !state.active[other]) {
        continue;
      }
      const distance = state.store.get(cluster, other);
      if (
        distance < bestDistance ||
        (distance === bestDistance && (best === -1 || other < best))
      ) {
        bestDistance = distance;
        best = other;
      }
    }
    nearest[cluster] = best;
    nearestDistance[cluster] = bestDistance;
    return best;
  };

  const getNearest = (cluster: number): number => {
    const cached = nearest[cluster] as number;
    if (cached === -1 || !state.active[cached]) {
      return recomputeNearest(cluster);
    }
    return cached;
  };

  const chain: number[] = [];
  while (state.activeCount > 1) {
    if (chain.length === 0) {
      for (let id = 0; id < state.nextId; id++) {
        if (state.active[id]) {
          chain.push(id);
          break;
        }
      }
    }
    while (
      chain.length > 0 &&
      !state.active[chain[chain.length - 1] as number]
    ) {
      chain.pop();
    }
    if (chain.length === 0) {
      continue;
    }
    const a = chain[chain.length - 1] as number;
    const b = getNearest(a);
    if (b === -1) {
      chain.pop();
      continue;
    }
    const mutual =
      chain.length >= 2 && chain[chain.length - 2] === b;
    let cycle = false;
    if (!mutual && chain.length >= 2 && chain.includes(b)) {
      // Defensive guard: deterministic tie-breaking should prevent cycles longer than two.
      cycle = true;
    }
    if (mutual || cycle) {
      const distance = state.store.get(a, b);
      const newId = applyMerge(
        state,
        a,
        b,
        distance,
        linkage,
        fullMerges,
        (other, created, value) => {
          const cached = nearest[other] as number;
          if (cached !== -1 && state.active[cached]) {
            if (
              value < (nearestDistance[other] as number) ||
              (value === (nearestDistance[other] as number) &&
                created < cached)
            ) {
              nearest[other] = created;
              nearestDistance[other] = value;
            }
          }
        },
      );
      nearest[newId] = -1;
      nearestDistance[newId] = Number.POSITIVE_INFINITY;
      chain.length -= 2;
      if (cycle) {
        chain.length = 0;
      }
    } else {
      chain.push(b);
    }
  }

  // The full merge tree has n - 1 internal nodes, ids n..2n-2 in execution order.
  const totalMerges = fullMerges.length;
  const applied = new Array<boolean>(totalMerges).fill(false);
  const maxApplies = k !== undefined ? n - k : totalMerges;
  let appliedCount = 0;
  // Apply merges in ascending distance order subject to downward closure of the merge tree;
  // this matches the heap cut for monotone, reducible linkages and stays valid otherwise.
  while (appliedCount < maxApplies) {
    let chosen = -1;
    let chosenDistance = Number.POSITIVE_INFINITY;
    for (let index = 0; index < totalMerges; index++) {
      if (applied[index]) {
        continue;
      }
      const merge = fullMerges[index] as AgglomerativeMerge;
      if (merge.distance > threshold) {
        continue;
      }
      const leftReady =
        merge.left < n || (applied[merge.left - n] as boolean);
      const rightReady =
        merge.right < n || (applied[merge.right - n] as boolean);
      if (!leftReady || !rightReady) {
        continue;
      }
      if (
        merge.distance < chosenDistance ||
        (merge.distance === chosenDistance &&
          (chosen === -1 || index < chosen))
      ) {
        chosen = index;
        chosenDistance = merge.distance;
      }
    }
    if (chosen === -1) {
      break;
    }
    applied[chosen] = true;
    appliedCount++;
  }

  const maxIds = state.maxIds;
  const live = new Array<boolean>(maxIds).fill(false);
  for (let index = 0; index < n; index++) {
    live[index] = true;
  }
  for (let index = 0; index < totalMerges; index++) {
    if (!applied[index]) {
      continue;
    }
    const merge = fullMerges[index] as AgglomerativeMerge;
    live[merge.left] = false;
    live[merge.right] = false;
    live[merge.id] = true;
  }
  const activeIds: number[] = [];
  for (let id = 0; id < state.nextId; id++) {
    if (live[id]) {
      activeIds.push(id);
    }
  }

  const compact: AgglomerativeMerge[] = [];
  const remapped = new Map<number, number>();
  let nextCompact = n;
  for (let index = 0; index < totalMerges; index++) {
    if (!applied[index]) {
      continue;
    }
    const merge = fullMerges[index] as AgglomerativeMerge;
    const left =
      merge.left < n ? merge.left : (remapped.get(merge.left) as number);
    const right =
      merge.right < n ? merge.right : (remapped.get(merge.right) as number);
    const id = nextCompact++;
    remapped.set(merge.id, id);
    compact.push({
      id,
      left,
      right,
      distance: merge.distance,
      size: merge.size,
      leftSize: merge.leftSize,
      rightSize: merge.rightSize,
    });
  }
  return { activeIds, merges: compact };
}

function normalizeLinkage(value: unknown): AgglomerativeLinkage {
  const resolved = value === undefined ? "average" : value;
  if (
    resolved !== "single" &&
    resolved !== "complete" &&
    resolved !== "average" &&
    resolved !== "ward"
  ) {
    throw new RangeError(
      'linkage must be "single", "complete", "average", or "ward"',
    );
  }
  return resolved;
}

function normalizeAlgorithm(value: unknown): AgglomerativeAlgorithm {
  const resolved = value === undefined ? "auto" : value;
  if (
    resolved !== "heap" &&
    resolved !== "nn-chain" &&
    resolved !== "nearest-neighbor-chain" &&
    resolved !== "auto"
  ) {
    throw new RangeError(
      'algorithm must be "heap", "nn-chain", "nearest-neighbor-chain", or "auto"',
    );
  }
  return resolved;
}

/**
 * Agglomerative hierarchical clustering over points.
 *
 * Initial pairwise distances come from `metric` (Euclidean by default); the single, complete,
 * average, and Ward linkages update distances through Lance-Williams formulas. The `"heap"`
 * implementation inserts every pair into a Part 6 `BinaryHeap` and lazily discards stale entries,
 * running in O(n² log n) time. The `"nn-chain"` implementation follows nearest neighbors to
 * mutual-nearest pairs and updates a pairwise distance table in O(n²) time. `"auto"` uses the heap
 * for fewer than 64 points and the nearest-neighbor chain at or above that size.
 *
 * Merging stops when `k` clusters remain and/or no merge distance is in the remaining set
 * (`distanceThreshold`). Cluster labels are renumbered by smallest member index.
 */
export function agglomerativeClustering(
  pointsInput: Iterable<DataMiningPoint>,
  options?: AgglomerativeOptions,
): AgglomerativeResult {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const linkage = normalizeLinkage(options?.linkage);
  const requestedAlgorithm = normalizeAlgorithm(options?.algorithm);
  const metric: Metric = options?.metric ?? euclideanDistance;
  if (typeof metric !== "function") {
    throw new TypeError("metric must be a function");
  }
  const normalized = normalizePointList(pointsInput);
  const points = normalized.points;
  const n = normalized.count;
  let threshold = Number.POSITIVE_INFINITY;
  if (options?.distanceThreshold !== undefined) {
    const value = options.distanceThreshold;
    if (typeof value !== "number" || Number.isNaN(value)) {
      throw new TypeError("distanceThreshold must be a number");
    }
    if (value < 0) {
      throw new RangeError("distanceThreshold must be non-negative");
    }
    threshold = value;
  }
  let k: number | undefined;
  if (options?.k !== undefined) {
    k = positiveInteger(options.k, "k", 1);
    if (k > n) {
      throw new RangeError("k must not exceed the number of points");
    }
  }
  const algorithm: "heap" | "nn-chain" =
    requestedAlgorithm === "auto"
      ? n >= 64
        ? "nn-chain"
        : "heap"
      : requestedAlgorithm === "nearest-neighbor-chain"
      ? "nn-chain"
      : requestedAlgorithm;
  if (n === 0) {
    return {
      labels: [],
      clusters: [],
      merges: [],
      clusterCount: 0,
      linkage,
      algorithm,
    };
  }
  const state = createState(points, metric);
  if (n === 1) {
    return {
      labels: [0],
      clusters: [[0]],
      merges: [],
      clusterCount: 1,
      linkage,
      algorithm,
    };
  }
  if (algorithm === "heap") {
    const target = k ?? 1;
    const { activeIds, merges } = runHeap(
      state,
      linkage,
      target,
      threshold,
    );
    return finalizeResult(state, activeIds, merges, linkage, algorithm);
  }
  const { activeIds, merges } = runNearestNeighborChain(
    state,
    linkage,
    k,
    threshold,
  );
  return finalizeResult(state, activeIds, merges, linkage, algorithm);
}
