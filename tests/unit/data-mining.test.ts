import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError, UnsupportedError } from "../../src/core/index.ts";
import {
  DataMiningSolver,
  LshIndex,
  agglomerativeClustering,
  apriori,
  dbscan,
  dbscanBoxes,
  fpGrowth,
  kMeans,
  localitySensitiveHashing,
  lshCandidatePairs,
} from "../../src/applications/data-mining/index.ts";
import type {
  AgglomerativeLinkage,
  AgglomerativeMerge,
  AgglomerativeResult,
  DbscanResult,
  FrequentItem,
  FrequentItemset,
  LshItem,
} from "../../src/applications/data-mining/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function compareItems(a: FrequentItem, b: FrequentItem): number {
  if (typeof a === "number" && typeof b === "number") {
    return a < b ? -1 : a > b ? 1 : 0;
  }
  if (typeof a === "number") return -1;
  if (typeof b === "number") return 1;
  return a < b ? -1 : a > b ? 1 : 0;
}

function sortedSet(values: Iterable<FrequentItem>): FrequentItem[] {
  return [...new Set(values)].sort(compareItems);
}

function bruteForceItemsets(
  transactions: FrequentItem[][],
  minCount: number,
  maxLength: number,
): FrequentItemset[] {
  const normalized = transactions.map((transaction) =>
    sortedSet(transaction)
  );
  const distinct = sortedSet(normalized.flat());
  const results: FrequentItemset[] = [];
  const visit = (start: number, chosen: FrequentItem[]): void => {
    if (chosen.length > 0) {
      let count = 0;
      for (const transaction of normalized) {
        if (chosen.every((item) => transaction.includes(item))) {
          count++;
        }
      }
      if (count >= minCount) {
        results.push({
          items: [...chosen],
          count,
          support: normalized.length === 0 ? 0 : count / normalized.length,
        });
      }
    }
    if (chosen.length >= maxLength) {
      return;
    }
    for (let index = start; index < distinct.length; index++) {
      chosen.push(distinct[index] as FrequentItem);
      visit(index + 1, chosen);
      chosen.pop();
    }
  };
  visit(0, []);
  results.sort((a, b) => {
    if (a.items.length !== b.items.length) {
      return a.items.length - b.items.length;
    }
    for (let index = 0; index < a.items.length; index++) {
      const order = compareItems(a.items[index] as FrequentItem, b.items[index] as FrequentItem);
      if (order !== 0) return order;
    }
    return 0;
  });
  return results;
}

function randomTransactions(
  count: number,
  maxItems: number,
  seed: number,
  mixTypes = false,
): FrequentItem[][] {
  const random = seeded(seed);
  const transactions: FrequentItem[][] = [];
  for (let index = 0; index < count; index++) {
    const size = Math.floor(random() * (maxItems + 1));
    const items: FrequentItem[] = [];
    for (let item = 0; item < size; item++) {
      const value = Math.floor(random() * maxItems);
      items.push(mixTypes && random() < 0.3 ? `i${value}` : value);
    }
    transactions.push(items);
  }
  return transactions;
}

test("apriori and fpGrowth match brute-force frequent itemsets", () => {
  const cases: Array<{
    transactions: FrequentItem[][];
    minSupport: number;
    maxLength?: number;
    minCount?: number;
  }> = [
    {
      transactions: [[1, 2, 3], [1, 2], [2, 3], [1, 3], [1, 2, 3]],
      minSupport: 0.4,
    },
    {
      transactions: [["a", "b"], ["a", "c"], ["b", "c"], ["a", "b", "c"], []],
      minSupport: 0.5,
      maxLength: 2,
    },
    {
      transactions: randomTransactions(30, 6, 0x12),
      minSupport: 0.25,
    },
    {
      transactions: randomTransactions(28, 5, 0x13, true),
      minSupport: 0.2,
      maxLength: 3,
    },
    {
      transactions: randomTransactions(20, 5, 0x14),
      minSupport: 0.1,
      minCount: 6,
    },
  ];
  for (const item of cases) {
    const n = item.transactions.length;
    const minCount = item.minCount ?? Math.max(1, Math.ceil(item.minSupport * n - 1e-9));
    const maxLength = item.maxLength ?? Number.POSITIVE_INFINITY;
    const expected = bruteForceItemsets(item.transactions, minCount, maxLength);
    const options = {
      minSupport: item.minSupport,
      ...(item.maxLength === undefined ? {} : { maxLength: item.maxLength }),
      ...(item.minCount === undefined ? {} : { minCount: item.minCount }),
    };
    assert.deepEqual(apriori(item.transactions, options), expected);
    assert.deepEqual(fpGrowth(item.transactions, options), expected);
  }
});

test("itemset miners handle edge cases and options", () => {
  assert.deepEqual(apriori([], { minSupport: 0.5 }), []);
  assert.deepEqual(fpGrowth([], { minSupport: 0.5 }), []);
  assert.deepEqual(apriori([[], []], { minSupport: 0.5 }), []);
  assert.deepEqual(fpGrowth([[], []], { minSupport: 0.5 }), []);
  const transactions = [[1, 1, 2], [2, 3]];
  assert.deepEqual(
    apriori(transactions, { minSupport: 1 }),
    [{ items: [2], count: 2, support: 1 }],
  );
  assert.deepEqual(
    fpGrowth(transactions, { minSupport: 1 }),
    [{ items: [2], count: 2, support: 1 }],
  );
  assert.deepEqual(apriori(transactions, { minCount: 3 }), []);
  assert.deepEqual(fpGrowth(transactions, { minCount: 3 }), []);
  assert.deepEqual(apriori(transactions, { minSupport: 0.5, maxLength: 1 }), [
    { items: [1], count: 1, support: 0.5 },
    { items: [2], count: 2, support: 1 },
    { items: [3], count: 1, support: 0.5 },
  ]);
  assert.throws(() => apriori(transactions, { minSupport: 0 }), RangeError);
  assert.throws(() => fpGrowth(transactions, { minSupport: 1.5 }), RangeError);
  assert.throws(() => apriori(transactions, { minCount: 0 }), RangeError);
  assert.throws(() => apriori(transactions, { maxLength: 0 }), RangeError);
  assert.throws(() => apriori(transactions, { branchFactor: 1 }), RangeError);
  assert.throws(
    () => apriori(["ab" as unknown as FrequentItem[]], { minSupport: 0.5 }),
    TypeError,
  );
  assert.deepEqual(
    fpGrowth(new Set([new Set(["x", "y"]), new Set(["x"])]) as Iterable<Iterable<FrequentItem>>, {
      minSupport: 0.5,
    }),
    [
      { items: ["x"], count: 2, support: 1 },
      { items: ["y"], count: 1, support: 0.5 },
      { items: ["x", "y"], count: 1, support: 0.5 },
    ],
  );
});

function squaredDistance(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let axis = 0; axis < a.length; axis++) {
    const difference = (a[axis] as number) - (b[axis] as number);
    sum += difference * difference;
  }
  return sum;
}

function naiveLloyd(
  points: number[][],
  initialCenters: number[][],
  maxIterations: number,
  tolerance: number,
): { centers: number[][]; labels: number[]; iterations: number; inertia: number; converged: boolean } {
  const n = points.length;
  const k = initialCenters.length;
  const dimensions = points[0]?.length ?? 0;
  let centers = initialCenters.map((center) => [...center]);
  const labels = new Array<number>(n).fill(0);
  let iterations = 0;
  let converged = false;
  const assign = (): { sums: number[][]; counts: number[]; inertia: number } => {
    const sums = Array.from({ length: k }, () => new Array<number>(dimensions).fill(0));
    const counts = new Array<number>(k).fill(0);
    let inertia = 0;
    for (let pointIndex = 0; pointIndex < n; pointIndex++) {
      const point = points[pointIndex] as number[];
      let best = 0;
      let bestDistance = squaredDistance(point, centers[0] as number[]);
      for (let centerIndex = 1; centerIndex < k; centerIndex++) {
        const distance = squaredDistance(point, centers[centerIndex] as number[]);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = centerIndex;
        }
      }
      labels[pointIndex] = best;
      counts[best] = (counts[best] as number) + 1;
      for (let axis = 0; axis < dimensions; axis++) {
        sums[best]![axis] = (sums[best]![axis] as number) + (point[axis] as number);
      }
      inertia += bestDistance;
    }
    return { sums, counts, inertia };
  };
  while (iterations < maxIterations) {
    const assignment = assign();
    const nextCenters = new Array<number[]>(k);
    for (let cluster = 0; cluster < k; cluster++) {
      const count = assignment.counts[cluster] as number;
      if (count === 0) {
        nextCenters[cluster] = [...(centers[cluster] as number[])];
      } else {
        nextCenters[cluster] = (assignment.sums[cluster] as number[]).map(
          (sum) => sum / count,
        );
      }
    }
    let maxShift = 0;
    for (let cluster = 0; cluster < k; cluster++) {
      const shift = squaredDistance(
        centers[cluster] as number[],
        nextCenters[cluster] as number[],
      );
      if (shift > maxShift) maxShift = shift;
    }
    centers = nextCenters;
    iterations++;
    if (maxShift <= tolerance * tolerance) {
      converged = true;
      break;
    }
  }
  const final = assign();
  return {
    centers,
    labels: [...labels],
    iterations,
    inertia: Math.max(0, final.inertia),
    converged,
  };
}

test("kMeans matches naive Lloyd assignment with kd-tree filtering", () => {
  const random = seeded(0x2222);
  const points: number[][] = [];
  for (let index = 0; index < 80; index++) {
    points.push([
      random() * 20 - 10,
      random() * 20 - 10,
      random() * 5 - 2.5,
    ]);
  }
  const initialCenters = [
    [-5, -5, -1],
    [5, 5, 1],
    [0, 6, -2],
    [-6, 4, 2],
  ];
  const expected = naiveLloyd(points, initialCenters, 50, 1e-8);
  const actual = kMeans(points, {
    centers: initialCenters,
    maxIterations: 50,
    tolerance: 1e-8,
  });
  assert.equal(actual.iterations, expected.iterations);
  assert.equal(actual.converged, expected.converged);
  assert.deepEqual(actual.labels, expected.labels);
  assert.ok(Math.abs(actual.inertia - expected.inertia) < 1e-8);
  for (let cluster = 0; cluster < actual.centers.length; cluster++) {
    for (let axis = 0; axis < 3; axis++) {
      assert.ok(
        Math.abs(
          (actual.centers[cluster]![axis] as number) -
            (expected.centers[cluster]![axis] as number),
        ) < 1e-8,
      );
    }
  }
});

test("kMeans handles k-means++ seeds, k=1, empty clusters, and edge cases", () => {
  const points = [[0, 0], [0, 2], [2, 0], [2, 2], [1, 1]];
  const first = kMeans(points, { k: 3, seed: 42 });
  const second = kMeans(points, { k: 3, seed: 42 });
  assert.deepEqual(first, second);
  assert.equal(first.labels.length, points.length);
  assert.equal(first.centers.length, 3);
  assert.equal(first.dimensions, 2);

  const one = kMeans([[0, 0], [2, 0], [4, 0]], { k: 1, seed: 1 });
  assert.deepEqual(one.centers, [[2, 0]]);
  assert.deepEqual(one.labels, [0, 0, 0]);
  assert.equal(one.inertia, 8);
  assert.equal(one.converged, true);

  const duplicates = [[0, 0], [0, 0], [1, 1], [1, 1]];
  for (const emptyCluster of ["farthest", "keep"] as const) {
    const result = kMeans(duplicates, {
      k: 2,
      centers: [[0, 0], [0, 0]],
      maxIterations: 20,
      emptyCluster,
    });
    assert.equal(result.labels.length, 4);
    assert.equal(result.centers.length, 2);
    assert.equal(result.k, 2);
  }

  const empty = kMeans([], {});
  assert.deepEqual(empty, {
    centers: [],
    labels: [],
    iterations: 0,
    inertia: 0,
    converged: true,
    k: 0,
    dimensions: 0,
  });
  assert.throws(() => kMeans(points), TypeError);
  assert.throws(() => kMeans(points, { k: 0 }), RangeError);
  assert.throws(() => kMeans(points, { k: 6 }), RangeError);
  assert.throws(() => kMeans(points, { k: 2, centers: [[0, 0]] }), RangeError);
  assert.throws(
    () => kMeans(points, { centers: [[0, 0, 0], [1, 1, 1]] }),
    RangeError,
  );
  assert.throws(() => kMeans(points, { k: 2, maxIterations: 0 }), RangeError);
  assert.throws(() => kMeans(points, { k: 2, leafSize: 0 }), RangeError);
  assert.throws(
    () => kMeans([[0, Number.NaN]], { k: 1 }),
    TypeError,
  );
  assert.throws(
    () => kMeans([[0, 0], [1]], { k: 1 }),
    RangeError,
  );
});

function euclideanDistanceReference(a: readonly number[], b: readonly number[]): number {
  return Math.sqrt(squaredDistance(a, b));
}

function naiveDbscan(
  points: number[][],
  eps: number,
  minPts: number,
): { labels: number[]; core: boolean[]; clusters: number[][]; noise: number[] } {
  const n = points.length;
  const neighbours: number[][] = [];
  for (let index = 0; index < n; index++) {
    const list: number[] = [];
    for (let other = 0; other < n; other++) {
      if (
        euclideanDistanceReference(points[index] as number[], points[other] as number[]) <=
        eps
      ) {
        list.push(other);
      }
    }
    neighbours.push(list);
  }
  const core = neighbours.map((list) => list.length >= minPts);
  const labels = new Array<number>(n).fill(-1);
  let clusterCount = 0;
  const queue: number[] = [];
  for (let start = 0; start < n; start++) {
    if (!core[start] || labels[start] !== -1) continue;
    const clusterId = clusterCount++;
    labels[start] = clusterId;
    queue.length = 0;
    queue.push(start);
    for (let head = 0; head < queue.length; head++) {
      const current = queue[head] as number;
      for (const neighbour of neighbours[current] as number[]) {
        if (labels[neighbour] === -1) {
          labels[neighbour] = clusterId;
          if (core[neighbour]) {
            queue.push(neighbour);
          }
        }
      }
    }
  }
  const clusters = Array.from({ length: clusterCount }, () => []);
  const noise: number[] = [];
  for (let index = 0; index < n; index++) {
    const label = labels[index] as number;
    if (label === -1) noise.push(index);
    else (clusters[label] as number[]).push(index);
  }
  return { labels, core, clusters, noise };
}

test("dbscan matches the reference algorithm on random and degenerate points", () => {
  const cases: Array<{ points: number[][]; eps: number; minPts: number }> = [
    { points: [[0, 0], [0.1, 0], [0.2, 0], [5, 5], [5.1, 5], [20, 20]], eps: 0.5, minPts: 2 },
    { points: [[0, 0], [0, 0], [1, 0], [1, 0], [3, 3]], eps: 0, minPts: 2 },
    { points: [[0, 0], [1, 0], [2, 0], [3, 0]], eps: 1, minPts: 1 },
  ];
  const random = seeded(0x3333);
  const randomPoints: number[][] = [];
  for (let index = 0; index < 60; index++) {
    randomPoints.push([random() * 8, random() * 8, random() * 2]);
  }
  cases.push({ points: randomPoints, eps: 1.2, minPts: 3 });
  for (const item of cases) {
    const expected = naiveDbscan(item.points, item.eps, item.minPts);
    const actual = dbscan(item.points, { eps: item.eps, minPts: item.minPts });
    assert.deepEqual(actual.labels, expected.labels);
    assert.deepEqual(actual.clusters, expected.clusters);
    assert.deepEqual(actual.noise, expected.noise);
    assert.deepEqual(
      actual.corePoints,
      expected.core.map((flag, index) => (flag ? index : -1)).filter((index) => index >= 0),
    );
    assert.equal(actual.clusterCount, expected.clusters.length);
    assert.equal(actual.noiseCount, expected.noise.length);
    assert.equal(actual.eps, item.eps);
    assert.equal(actual.minPts, item.minPts);
  }
  const empty = dbscan([], { eps: 0.3, minPts: 2 });
  assert.deepEqual(empty.labels, []);
  assert.equal(empty.clusterCount, 0);
  assert.throws(() => dbscan([[0, 0]], { eps: -1 }), RangeError);
  assert.throws(() => dbscan([[0, 0]], { minPts: 0 }), RangeError);
  assert.throws(() => dbscan([[0, 0], [1, 1]], { eps: 1, metric: 1 as never }), TypeError);
});

test("dbscanBoxes clusters extended objects by box distance", () => {
  const boxes = [
    { min: [0, 0], max: [1, 1] },
    { min: [1, 1], max: [2, 2] },
    { min: [5, 5], max: [6, 6] },
    { min: [6.4, 5], max: [7, 6] },
  ];
  const result = dbscanBoxes(boxes, { eps: 0.5, minPts: 2 });
  assert.deepEqual(result.clusters, [[0, 1], [2, 3]]);
  assert.deepEqual(result.noise, []);
  assert.equal(result.clusterCount, 2);

  const separated = dbscanBoxes(boxes, { eps: 0, minPts: 2 });
  assert.deepEqual(separated.clusters, [[0, 1]]);
  assert.deepEqual(separated.noise, [2, 3]);

  const single = dbscanBoxes([{ min: [0, 0, 0], max: [1, 1, 1] }], { minPts: 1 });
  assert.deepEqual(single.clusters, [[0]]);
  assert.deepEqual(dbscanBoxes([], { minPts: 2 }).clusters, []);
  assert.throws(
    () => dbscanBoxes([{ min: [2, 0], max: [1, 1] }]),
    RangeError,
  );
  assert.throws(
    () => dbscanBoxes([{ min: [0, 0], max: [1, 1] }, { min: [0], max: [1] }]),
    RangeError,
  );
  assert.throws(() => dbscanBoxes(boxes, { maxEntries: 1 }), RangeError);
});

function linkageUpdate(
  linkage: AgglomerativeLinkage,
  dLeft: number,
  dRight: number,
  dLeftRight: number,
  leftSize: number,
  rightSize: number,
  otherSize: number,
): number {
  if (linkage === "single") return Math.min(dLeft, dRight);
  if (linkage === "complete") return Math.max(dLeft, dRight);
  if (linkage === "average") {
    return (leftSize * dLeft + rightSize * dRight) / (leftSize + rightSize);
  }
  const value =
    ((leftSize + otherSize) * dLeft * dLeft +
      (rightSize + otherSize) * dRight * dRight -
      otherSize * dLeftRight * dLeftRight) /
    (leftSize + rightSize + otherSize);
  return Math.sqrt(value > 0 ? value : 0);
}

function naiveAgglomerative(
  points: number[][],
  linkage: AgglomerativeLinkage,
  k: number,
  threshold: number,
): { labels: number[]; clusters: number[][]; merges: AgglomerativeMerge[] } {
  const n = points.length;
  const active = new Set<number>();
  const members = new Map<number, number[]>();
  const sizes = new Map<number, number>();
  const distances = new Map<string, number>();
  for (let index = 0; index < n; index++) {
    active.add(index);
    members.set(index, [index]);
    sizes.set(index, 1);
  }
  const key = (a: number, b: number): string => (a < b ? `${a}:${b}` : `${b}:${a}`);
  for (let left = 0; left < n; left++) {
    for (let right = left + 1; right < n; right++) {
      distances.set(
        key(left, right),
        euclideanDistanceReference(points[left] as number[], points[right] as number[]),
      );
    }
  }
  const merges: AgglomerativeMerge[] = [];
  let nextId = n;
  while (active.size > k) {
    let bestA = -1;
    let bestB = -1;
    let bestDistance = Number.POSITIVE_INFINITY;
    const ids = [...active].sort((a, b) => a - b);
    for (let i = 0; i < ids.length; i++) {
      for (let j = i + 1; j < ids.length; j++) {
        const a = ids[i] as number;
        const b = ids[j] as number;
        const distance = distances.get(key(a, b)) as number;
        if (
          distance < bestDistance ||
          (distance === bestDistance &&
            (bestA === -1 || a < bestA || (a === bestA && b < bestB)))
        ) {
          bestDistance = distance;
          bestA = a;
          bestB = b;
        }
      }
    }
    if (bestDistance > threshold) break;
    const left = bestA;
    const right = bestB;
    const id = nextId++;
    const leftSize = sizes.get(left) as number;
    const rightSize = sizes.get(right) as number;
    active.delete(left);
    active.delete(right);
    active.add(id);
    sizes.set(id, leftSize + rightSize);
    members.set(id, [...(members.get(left) as number[]), ...(members.get(right) as number[])]);
    for (const other of active) {
      if (other === id) continue;
      const dLeft = distances.get(key(left, other)) as number;
      const dRight = distances.get(key(right, other)) as number;
      distances.set(
        key(id, other),
        linkageUpdate(
          linkage,
          dLeft,
          dRight,
          bestDistance,
          leftSize,
          rightSize,
          sizes.get(other) as number,
        ),
      );
    }
    merges.push({
      id,
      left,
      right,
      distance: bestDistance,
      size: leftSize + rightSize,
      leftSize,
      rightSize,
    });
  }
  const activeIds = [...active].sort((a, b) => {
    const minA = Math.min(...(members.get(a) as number[]));
    const minB = Math.min(...(members.get(b) as number[]));
    return minA - minB;
  });
  const labels = new Array<number>(n).fill(-1);
  const clusters = activeIds.map((id, label) => {
    const list = [...(members.get(id) as number[])].sort((a, b) => a - b);
    for (const point of list) labels[point] = label;
    return list;
  });
  return { labels, clusters, merges };
}

function canonicalClusters(clusters: number[][]): number[][] {
  return clusters
    .map((cluster) => [...cluster].sort((a, b) => a - b))
    .sort((a, b) => (a[0] as number) - (b[0] as number));
}

test("agglomerative clustering matches the reference for all linkages", () => {
  const random = seeded(0x4444);
  const points: number[][] = [];
  for (let index = 0; index < 18; index++) {
    points.push([random() * 10, random() * 10]);
  }
  for (const linkage of ["single", "complete", "average", "ward"] as const) {
    for (const k of [1, 3, 6]) {
      const expected = naiveAgglomerative(points, linkage, k, Number.POSITIVE_INFINITY);
      const actual = agglomerativeClustering(points, { linkage, k, algorithm: "heap" });
      assert.deepEqual(actual.labels, expected.labels);
      assert.deepEqual(actual.clusters, expected.clusters);
      assert.equal(actual.clusterCount, k);
      assert.equal(actual.linkage, linkage);
      assert.equal(actual.algorithm, "heap");
      assert.deepEqual(
        actual.merges.map((merge) => merge.distance),
        expected.merges.map((merge) => merge.distance),
      );
      for (let index = 0; index < actual.merges.length; index++) {
        const left = actual.merges[index] as AgglomerativeMerge;
        const right = expected.merges[index] as AgglomerativeMerge;
        assert.equal(left.id, right.id);
        assert.equal(left.left, right.left);
        assert.equal(left.right, right.right);
        assert.equal(left.size, right.size);
        assert.equal(left.leftSize, right.leftSize);
        assert.equal(left.rightSize, right.rightSize);
      }
    }
  }
});

test("nearest-neighbor chain agrees with heap and auto/handles thresholds", () => {
  const random = seeded(0x5555);
  const small: number[][] = [];
  for (let index = 0; index < 14; index++) {
    small.push([random() * 6, random() * 6]);
  }
  for (const linkage of ["single", "complete", "average", "ward"] as const) {
    for (const k of [1, 4]) {
      const heap = agglomerativeClustering(small, { linkage, k, algorithm: "heap" });
      const chain = agglomerativeClustering(small, {
        linkage,
        k,
        algorithm: "nn-chain",
      });
      assert.equal(chain.algorithm, "nn-chain");
      assert.equal(chain.clusterCount, heap.clusterCount);
      assert.deepEqual(canonicalClusters(chain.clusters), canonicalClusters(heap.clusters));
      assert.equal(chain.merges.length, heap.merges.length);
    }
  }
  const threshold = 2;
  const heapThreshold = agglomerativeClustering(small, {
    linkage: "average",
    distanceThreshold: threshold,
    algorithm: "heap",
  });
  const chainThreshold = agglomerativeClustering(small, {
    linkage: "average",
    distanceThreshold: threshold,
    algorithm: "nearest-neighbor-chain",
  });
  assert.deepEqual(
    canonicalClusters(chainThreshold.clusters),
    canonicalClusters(heapThreshold.clusters),
  );
  assert.equal(chainThreshold.algorithm, "nn-chain");

  const large: number[][] = [];
  for (let index = 0; index < 64; index++) {
    large.push([random() * 20, random() * 20]);
  }
  const auto = agglomerativeClustering(large, { linkage: "average", k: 5 });
  assert.equal(auto.algorithm, "nn-chain");
  const heapLarge = agglomerativeClustering(large, {
    linkage: "average",
    k: 5,
    algorithm: "heap",
  });
  assert.deepEqual(canonicalClusters(auto.clusters), canonicalClusters(heapLarge.clusters));
});

test("agglomerative clustering handles degenerate inputs and errors", () => {
  const empty = agglomerativeClustering([]);
  assert.deepEqual(empty.labels, []);
  assert.deepEqual(empty.clusters, []);
  assert.equal(empty.clusterCount, 0);

  const single = agglomerativeClustering([[1, 2]], { k: 1 });
  assert.deepEqual(single.labels, [0]);
  assert.deepEqual(single.clusters, [[0]]);
  assert.deepEqual(single.merges, []);

  const duplicates = agglomerativeClustering(
    [[0, 0], [0, 0], [5, 0]],
    { linkage: "single", distanceThreshold: 0, k: 2 },
  );
  assert.deepEqual(duplicates.clusters, [[0, 1], [2]]);
  assert.equal(duplicates.merges.length, 1);
  assert.equal(duplicates.merges[0]?.distance, 0);

  const noCut = agglomerativeClustering([[0, 0], [1, 0], [5, 0]], {
    linkage: "single",
    k: 3,
  });
  assert.equal(noCut.merges.length, 0);
  assert.deepEqual(noCut.clusters, [[0], [1], [2]]);

  assert.throws(() => agglomerativeClustering([[]] as never), RangeError);
  assert.throws(
    () => agglomerativeClustering([[0, 0], [1, 1]], { k: 3 }),
    RangeError,
  );
  assert.throws(
    () => agglomerativeClustering([[0, 0]], { k: 0 }),
    RangeError,
  );
  assert.throws(
    () => agglomerativeClustering([[0, 0]], { linkage: "bogus" as never }),
    RangeError,
  );
  assert.throws(
    () => agglomerativeClustering([[0, 0]], { algorithm: "bogus" as never }),
    RangeError,
  );
  assert.throws(
    () => agglomerativeClustering([[0, 0]], { distanceThreshold: -1 }),
    RangeError,
  );
  assert.throws(
    () =>
      agglomerativeClustering([[0, 0], [1, 0]], {
        metric: () => -1,
      }),
    RangeError,
  );
});

function exactCosine(a: readonly number[], b: readonly number[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let index = 0; index < a.length; index++) {
    dot += (a[index] as number) * (b[index] as number);
    normA += (a[index] as number) ** 2;
    normB += (b[index] as number) ** 2;
  }
  if (normA === 0 || normB === 0) return 0;
  return Math.max(-1, Math.min(1, dot / Math.sqrt(normA * normB)));
}

function exactJaccard(a: ReadonlySet<string>, b: ReadonlySet<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  let intersection = 0;
  for (const value of a) if (b.has(value)) intersection++;
  return intersection / (a.size + b.size - intersection);
}

test("locality-sensitive hashing finds cosine, Euclidean, and Jaccard candidates", () => {
  const cosineItems: LshItem<string>[] = [
    { key: "a", vector: [1, 0.01, 0] },
    { key: "b", vector: [1, 0.02, 0] },
    { key: "c", vector: [0, 0, 1] },
  ];
  const cosineOptions = {
    similarity: "cosine" as const,
    bands: 16,
    rows: 2,
    seed: 7,
  };
  const cosinePairs = localitySensitiveHashing(cosineItems, cosineOptions);
  assert.ok(cosinePairs.some((pair) => pair.a === "a" && pair.b === "b"));
  for (const pair of cosinePairs) {
    assert.ok(pair.bandMatches >= 1);
    const a = cosineItems.find((item) => item.key === pair.a) as LshItem<string>;
    const b = cosineItems.find((item) => item.key === pair.b) as LshItem<string>;
    assert.ok(
      Math.abs(
        (pair.similarity as number) -
          exactCosine(a.vector as number[], b.vector as number[]),
      ) < 1e-12,
    );
    assert.ok(Math.abs((pair.distance as number) - (1 - (pair.similarity as number))) < 1e-12);
  }
  assert.deepEqual(
    localitySensitiveHashing(cosineItems, cosineOptions),
    cosinePairs,
  );
  const candidates = lshCandidatePairs(cosineItems, cosineOptions);
  assert.ok(candidates.some(([a, b]) => a === "a" && b === "b"));

  const euclideanItems: LshItem<string>[] = [
    { key: "a", vector: [0, 0, 0] },
    { key: "b", vector: [0.1, 0, 0] },
    { key: "c", vector: [10, 10, 10] },
  ];
  const euclideanMany: LshItem<string>[] = [];
  for (let index = 0; index < 20; index++) {
    euclideanMany.push({ key: `e${index}`, vector: [0.01 * index, 0, 0] });
  }
  euclideanMany.push({ key: "far", vector: [100, 100, 100] });
  const euclideanOptions = {
    similarity: "euclidean" as const,
    bands: 16,
    rows: 2,
    bucketWidth: 1,
    seed: 11,
  };
  const euclideanPairs = localitySensitiveHashing(
    [...euclideanItems, ...euclideanMany],
    euclideanOptions,
  );
  assert.ok(euclideanPairs.some((pair) => pair.a === "a" && pair.b === "b"));
  for (const pair of euclideanPairs) {
    const a = [...euclideanItems, ...euclideanMany].find((item) => item.key === pair.a) as LshItem<string>;
    const b = [...euclideanItems, ...euclideanMany].find((item) => item.key === pair.b) as LshItem<string>;
    const distance = euclideanDistanceReference(
      a.vector as number[],
      b.vector as number[],
    );
    assert.ok(Math.abs((pair.distance as number) - distance) < 1e-12);
    assert.ok(
      Math.abs((pair.similarity as number) - 1 / (1 + distance)) < 1e-12,
    );
  }
  const closeOnly = localitySensitiveHashing(cosineItems, {
    ...cosineOptions,
    maxDistance: 0.01,
  });
  for (const pair of closeOnly) {
    assert.ok((pair.distance as number) <= 0.01);
  }

  const jaccardItems: LshItem<string>[] = [
    { key: "a", features: ["x", "y", "z", "w"] },
    { key: "b", set: ["x", "y", "z", "q"] },
    { key: "c", features: ["p", "r", "s", "t"] },
  ];
  const jaccardOptions = {
    similarity: "jaccard" as const,
    bands: 16,
    rows: 2,
    seed: 5,
  };
  const jaccardPairs = localitySensitiveHashing(jaccardItems, jaccardOptions);
  assert.ok(jaccardPairs.some((pair) => pair.a === "a" && pair.b === "b"));
  for (const pair of jaccardPairs) {
    const a = jaccardItems.find((item) => item.key === pair.a) as LshItem<string>;
    const b = jaccardItems.find((item) => item.key === pair.b) as LshItem<string>;
    const left = new Set((a.features ?? a.set) as string[]);
    const right = new Set((b.features ?? b.set) as string[]);
    assert.ok(
      Math.abs((pair.similarity as number) - exactJaccard(left, right)) < 1e-12,
    );
  }
  const unverified = localitySensitiveHashing(cosineItems, {
    ...cosineOptions,
    verify: false,
  });
  assert.ok(unverified.length > 0);
  assert.equal(unverified[0]?.similarity, undefined);
  assert.equal(unverified[0]?.distance, undefined);
  assert.throws(
    () =>
      localitySensitiveHashing(cosineItems, {
        ...cosineOptions,
        verify: false,
        minSimilarity: 0.5,
      }),
    RangeError,
  );
});

test("LshIndex container surface, serialization, and validation", () => {
  const index = new LshIndex<string>({
    similarity: "cosine",
    bands: 8,
    rows: 2,
    seed: 1,
    dimensions: 2,
  });
  index.insert("a", [1, 0]);
  index.insert("b", [1, 0.05]);
  index.insert("c", [0, 1]);
  assert.equal(index.size, 3);
  assert.equal(index.isEmpty(), false);
  assert.deepEqual(index.toArray(), ["a", "b", "c"]);
  assert.deepEqual([...index], ["a", "b", "c"]);
  assert.equal(index.validate(), true);
  assert.ok(index.query([1, 0.01]).includes("a"));
  assert.ok(index.matchingBands("a", "b") >= 1);
  assert.ok(Math.abs(index.exactSimilarity("a", "b") - exactCosine([1, 0], [1, 0.05])) < 1e-12);
  assert.ok(
    Math.abs(index.exactDistance("a", "b") - (1 - index.exactSimilarity("a", "b"))) < 1e-12,
  );
  assert.throws(() => index.insert("a", [1, 0]), RangeError);
  assert.throws(() => index.insert("d", [1, 0, 0]), RangeError);
  assert.throws(() => index.insert("d", [1, Number.NaN]), TypeError);
  assert.throws(() => index.exactSimilarity("a", "missing"), RangeError);

  const serialized = index.serialize();
  const restored = LshIndex.deserialize<string>(serialized);
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.toArray(), index.toArray());
  assert.deepEqual(restored.candidatePairs(), index.candidatePairs());
  assert.deepEqual(restored.query([1, 0.01]), index.query([1, 0.01]));
  assert.deepEqual(JSON.parse(serialized).type, "LshIndex");

  const jaccardIndex = new LshIndex<string>({
    similarity: "jaccard",
    bands: 8,
    rows: 2,
    seed: 3,
  });
  jaccardIndex.insertItem({ key: "a", features: ["x", "y"] });
  jaccardIndex.insertItem({ key: "b", set: ["x", "y", "z"] });
  assert.equal(jaccardIndex.validate(), true);
  assert.ok(jaccardIndex.candidatePairs().length >= 1);
  const restoredJaccard = LshIndex.deserialize<string>(jaccardIndex.serialize());
  assert.deepEqual(restoredJaccard.candidatePairs(), jaccardIndex.candidatePairs());
  assert.equal(jaccardIndex.exactSimilarity("a", "b"), 2 / 3);

  const customRng = new LshIndex<string>({
    similarity: "cosine",
    bands: 2,
    rows: 1,
    rng: { next: () => 0.42 },
  });
  customRng.insert("a", [1, 2]);
  assert.throws(() => customRng.serialize(), UnsupportedError);

  const emptyJaccard = new LshIndex<string>({ similarity: "jaccard", bands: 2, rows: 2 });
  emptyJaccard.insert("empty1", []);
  emptyJaccard.insert("empty2", []);
  assert.equal(emptyJaccard.exactSimilarity("empty1", "empty2"), 1);
  assert.equal(emptyJaccard.validate(), true);

  const cleared = LshIndex.deserialize<string>(serialized);
  cleared.clear();
  assert.equal(cleared.size, 0);
  assert.equal(cleared.isEmpty(), true);
  assert.equal(cleared.validate(), true);
  cleared.insert("d", [0, 1]);
  assert.equal(cleared.validate(), true);

  assert.throws(() => LshIndex.deserialize({ type: "Nope", version: 1 }), TypeError);
  assert.throws(() => new LshIndex({ bands: 0 }), RangeError);
  assert.throws(() => new LshIndex({ rows: 0 }), RangeError);
  assert.throws(() => new LshIndex({ bucketWidth: 0 }), RangeError);
  assert.throws(() => new LshIndex({ similarity: "bogus" as never }), RangeError);
  assert.throws(
    () => localitySensitiveHashing([{ key: "a" } as LshItem<string>], { similarity: "cosine" }),
    TypeError,
  );
});

test("DataMiningSolver caches analyses, serializes, and rejects wrong datasets", () => {
  const transactions = [[1, 2], [1, 2, 3], [2, 3], [1, 3]];
  const points = [[0, 0], [0.1, 0], [10, 10], [10.1, 10]];
  const vectors: LshItem<string>[] = [
    { key: "a", vector: [1, 0] },
    { key: "b", vector: [1, 0.05] },
    { key: "c", vector: [0, 1] },
  ];
  const solver = new DataMiningSolver();
  solver.addTransactions("baskets", transactions);
  solver.addPoints("blobs", points);
  solver.addVectors("items", vectors);
  assert.equal(solver.size, 3);
  assert.equal(solver.isEmpty(), false);
  assert.deepEqual(solver.ids(), ["baskets", "blobs", "items"]);
  assert.deepEqual(solver.get("blobs"), { id: "blobs", kind: "points", size: 4 });
  assert.equal(solver.datasetKind("baskets"), "transactions");
  assert.equal(solver.has("missing"), false);
  assert.equal(solver.get("missing"), undefined);
  assert.equal(solver.validate(), true);

  assert.deepEqual(
    solver.frequentItemsets("baskets", { minSupport: 0.5 }),
    fpGrowth(transactions, { minSupport: 0.5 }),
  );
  assert.deepEqual(
    solver.frequentItemsets("baskets", { minSupport: 0.5, algorithm: "apriori" }),
    apriori(transactions, { minSupport: 0.5 }),
  );
  assert.deepEqual(
    solver.apriori("baskets", { minSupport: 0.5 }),
    apriori(transactions, { minSupport: 0.5 }),
  );
  assert.deepEqual(
    solver.fpGrowth("baskets", { minSupport: 0.5 }),
    fpGrowth(transactions, { minSupport: 0.5 }),
  );

  const kmOptions = { k: 2, seed: 4 };
  const firstKm = solver.kMeans("blobs", kmOptions);
  assert.equal(solver.kMeans("blobs", kmOptions), firstKm);
  assert.deepEqual(firstKm, kMeans(points, kmOptions));
  assert.deepEqual(solver.dbscan("blobs", { eps: 0.2, minPts: 2 }), dbscan(points, { eps: 0.2, minPts: 2 }));
  assert.deepEqual(
    solver.agglomerative("blobs", { k: 2 }),
    agglomerativeClustering(points, { k: 2 }),
  );
  const lshOptions = { similarity: "cosine" as const, bands: 8, rows: 2, seed: 2 };
  assert.deepEqual(
    solver.similarPairs("items", lshOptions),
    localitySensitiveHashing(vectors, lshOptions),
  );
  const built = solver.buildLshIndex("items", lshOptions);
  assert.equal(built.size, 3);
  assert.equal(built.validate(), true);
  assert.deepEqual(built.candidatePairs(), new LshIndex<string>(lshOptions)
    .insertItem(vectors[0] as LshItem<string>)
    .insertItem(vectors[1] as LshItem<string>)
    .insertItem(vectors[2] as LshItem<string>)
    .candidatePairs());

  const original = solver.getPoints("blobs") as number[][];
  (original[0] as number[])[0] = 99;
  assert.deepEqual(solver.getPoints("blobs")[0], [0, 0]);
  assert.deepEqual(solver.getTransactions("baskets"), [
    [1, 2],
    [1, 2, 3],
    [2, 3],
    [1, 3],
  ]);
  assert.equal(solver.getVectors("items").length, 3);

  solver.setPoints("blobs", [[0, 0], [5, 5]]);
  assert.notEqual(solver.kMeans("blobs", kmOptions), firstKm);
  assert.deepEqual(solver.get("blobs"), { id: "blobs", kind: "points", size: 2 });
  assert.equal(solver.validate(), true);

  const copy = DataMiningSolver.deserialize(solver.serialize());
  assert.equal(copy.validate(), true);
  assert.deepEqual(copy.ids(), solver.ids());
  assert.deepEqual(
    copy.frequentItemsets("baskets", { minSupport: 0.5 }),
    solver.frequentItemsets("baskets", { minSupport: 0.5 }),
  );
  assert.deepEqual(copy.getPoints("blobs"), solver.getPoints("blobs"));
  assert.deepEqual(copy.getVectors("items"), solver.getVectors("items"));
  assert.deepEqual(
    copy.similarPairs("items", lshOptions),
    solver.similarPairs("items", lshOptions),
  );

  assert.throws(() => solver.addTransactions("baskets", transactions), RangeError);
  assert.throws(() => solver.fpGrowth("blobs"), TypeError);
  assert.throws(() => solver.kMeans("baskets", { k: 1 }), TypeError);
  assert.throws(() => solver.dbscan("missing"), RangeError);
  assert.throws(
    () => solver.frequentItemsets("baskets", { algorithm: "bogus" as never }),
    RangeError,
  );
  assert.throws(
    () => solver.addPoints("bad", [[0, 0], [1]] as never),
    RangeError,
  );
  assert.throws(
    () => solver.addVectors("bad", [{ key: undefined, vector: [1] }] as never),
    TypeError,
  );
  assert.throws(
    () => solver.addVectors("bad", [{ key: "a", vector: [1] }, { key: "a", vector: [2] }]),
    RangeError,
  );

  assert.equal(solver.delete("baskets"), true);
  assert.equal(solver.remove("baskets"), false);
  assert.equal(solver.size, 2);
  const iterator = solver[Symbol.iterator]();
  solver.delete("blobs");
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  solver.clear();
  assert.equal(solver.size, 0);
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.validate(), true);

  assert.throws(
    () => DataMiningSolver.deserialize({ type: "DataMiningSolver", version: 1, datasets: "bad" }),
    TypeError,
  );
});
