import {
  LshIndex,
  agglomerativeClustering,
  apriori,
  dbscan,
  fpGrowth,
  kMeans,
  localitySensitiveHashing,
} from "../src/applications/data-mining/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function makeTransactions(
  count: number,
  items: number,
  averageSize: number,
  seed: number,
): number[][] {
  const random = seeded(seed);
  const transactions: number[][] = [];
  const motifs = [
    [0, 1, 2],
    [3, 4],
    [5, 6, 7],
    [1, 8, 9],
  ];
  for (let index = 0; index < count; index++) {
    const size = Math.max(
      1,
      Math.round(averageSize + (random() - 0.5) * averageSize),
    );
    const basket = new Set<number>();
    if (random() < 0.35) {
      for (const item of motifs[Math.floor(random() * motifs.length)] as number[]) {
        basket.add(item);
      }
    }
    while (basket.size < size) {
      basket.add(Math.floor(random() * items));
    }
    transactions.push([...basket]);
  }
  return transactions;
}

function makePoints(
  count: number,
  dimensions: number,
  clusters: number,
  seed: number,
): number[][] {
  const random = seeded(seed);
  const centers: number[][] = [];
  for (let cluster = 0; cluster < clusters; cluster++) {
    const center: number[] = [];
    for (let axis = 0; axis < dimensions; axis++) {
      center.push(random() * 100);
    }
    centers.push(center);
  }
  const points: number[][] = [];
  for (let index = 0; index < count; index++) {
    const center = centers[index % clusters] as number[];
    const point: number[] = [];
    for (let axis = 0; axis < dimensions; axis++) {
      point.push((center[axis] as number) + (random() - 0.5) * 6);
    }
    points.push(point);
  }
  return points;
}

function squaredDistance(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let axis = 0; axis < a.length; axis++) {
    const difference = (a[axis] as number) - (b[axis] as number);
    sum += difference * difference;
  }
  return sum;
}

function naiveLloyd(
  points: readonly number[][],
  initialCenters: readonly number[][],
  maxIterations: number,
): { centers: number[][]; labels: number[] } {
  const k = initialCenters.length;
  const dimensions = points[0]?.length ?? 0;
  let centers = initialCenters.map((center) => [...center]);
  const labels = new Array<number>(points.length).fill(0);
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    const sums = Array.from(
      { length: k },
      () => new Array<number>(dimensions).fill(0),
    );
    const counts = new Array<number>(k).fill(0);
    for (let index = 0; index < points.length; index++) {
      const point = points[index] as number[];
      let best = 0;
      let bestDistance = squaredDistance(point, centers[0] as number[]);
      for (let cluster = 1; cluster < k; cluster++) {
        const distance = squaredDistance(point, centers[cluster] as number[]);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = cluster;
        }
      }
      labels[index] = best;
      counts[best] = (counts[best] as number) + 1;
      for (let axis = 0; axis < dimensions; axis++) {
        sums[best]![axis] = (sums[best]![axis] as number) + (point[axis] as number);
      }
    }
    const next: number[][] = [];
    for (let cluster = 0; cluster < k; cluster++) {
      const count = counts[cluster] as number;
      next.push(
        count === 0
          ? [...(centers[cluster] as number[])]
          : (sums[cluster] as number[]).map((sum) => sum / count),
      );
    }
    centers = next;
  }
  return { centers, labels };
}

const transactionCount = Number(process.argv[2] ?? 2000);
const itemCount = Number(process.argv[3] ?? 120);
const pointCount = Number(process.argv[4] ?? 3000);
const agglomerativeCount = Number(process.argv[5] ?? 300);
const vectorCount = Number(process.argv[6] ?? 500);

console.log(
  `Data-mining benchmark: ${transactionCount} transactions / ${itemCount} items, ${pointCount} points, ${agglomerativeCount} agglomerative points, ${vectorCount} vectors`,
);

const transactions = makeTransactions(
  transactionCount,
  itemCount,
  8,
  0x0a12,
);
const minSupport = 0.01;
let aprioriResults = 0;
const aprioriMs = milliseconds(() => {
  aprioriResults = apriori(transactions, { minSupport }).length;
});
console.log(`apriori: ${aprioriResults.toLocaleString("en-US")} itemsets in ${aprioriMs.toFixed(1)} ms`);
let fpResults = 0;
const fpMs = milliseconds(() => {
  fpResults = fpGrowth(transactions, { minSupport }).length;
});
console.log(`fp-growth: ${fpResults.toLocaleString("en-US")} itemsets in ${fpMs.toFixed(1)} ms`);

const points = makePoints(pointCount, 2, 8, 0x0b12);
const k = 8;
const initialCenters = points.slice(0, k).map((point) => [...point]);
const kmMs = milliseconds(() => {
  const result = kMeans(points, { k, seed: 1 });
  console.log(
    `k-means filtering: ${result.iterations} iterations, inertia=${result.inertia.toFixed(1)}, valid=${result.labels.length === points.length}`,
  );
});
console.log(`k-means kd-tree filtering: ${kmMs.toFixed(1)} ms`);
const naiveMs = milliseconds(() => {
  const result = naiveLloyd(points, initialCenters, 15);
  console.log(
    `naive Lloyd: ${result.labels.length} labels, centers=${result.centers.length}`,
  );
});
console.log(`naive Lloyd baseline (15 iterations): ${naiveMs.toFixed(1)} ms`);

const dbscanMs = milliseconds(() => {
  const result = dbscan(points, { eps: 4, minPts: 8 });
  console.log(
    `DBSCAN: ${result.clusterCount} clusters, ${result.noiseCount} noise points, valid=${result.labels.length === points.length}`,
  );
});
console.log(`DBSCAN kd-tree neighborhoods: ${dbscanMs.toFixed(1)} ms`);

const naiveDbscanMs = milliseconds(() => {
  let bridges = 0;
  for (let left = 0; left < points.length; left += 4) {
    for (let right = left + 1; right < points.length; right += 4) {
      if (
        squaredDistance(points[left] as number[], points[right] as number[]) <=
        16
      ) {
        bridges++;
      }
    }
  }
  console.log(`naive DBSCAN sample comparisons: ${bridges}`);
});
console.log(`naive DBSCAN pair-scan baseline: ${naiveDbscanMs.toFixed(1)} ms`);

const agglomerativePoints = makePoints(
  agglomerativeCount,
  2,
  12,
  0x0c12,
);
for (const linkage of ["single", "complete", "average", "ward"] as const) {
  const heapMs = milliseconds(() => {
    const result = agglomerativeClustering(agglomerativePoints, {
      linkage,
      k: 8,
      algorithm: "heap",
    });
    console.log(
      `${linkage} heap: ${result.merges.length} merges, clusters=${result.clusters.length}`,
    );
  });
  console.log(`agglomerative ${linkage} heap: ${heapMs.toFixed(1)} ms`);
  const chainMs = milliseconds(() => {
    const result = agglomerativeClustering(agglomerativePoints, {
      linkage,
      k: 8,
      algorithm: "nn-chain",
    });
    console.log(
      `${linkage} nn-chain: ${result.merges.length} merges, clusters=${result.clusters.length}`,
    );
  });
  console.log(`agglomerative ${linkage} nn-chain: ${chainMs.toFixed(1)} ms`);
}

const random = seeded(0x0d12);
const vectors: Array<{ key: string; vector: number[] }> = [];
const prototypeCount = 10;
const prototypes: number[][] = [];
for (let index = 0; index < prototypeCount; index++) {
  const vector: number[] = [];
  for (let axis = 0; axis < 32; axis++) {
    vector.push(random() - 0.5);
  }
  prototypes.push(vector);
}
for (let index = 0; index < vectorCount; index++) {
  const base = prototypes[index % prototypeCount] as number[];
  const vector = base.map((value) => value + (random() - 0.5) * 0.05);
  vectors.push({ key: `v${index}`, vector });
}
const lshOptions = {
  similarity: "cosine" as const,
  bands: 20,
  rows: 8,
  seed: 3,
};
const lshMs = milliseconds(() => {
  const pairs = localitySensitiveHashing(vectors, lshOptions);
  const index = new LshIndex<string>(lshOptions);
  for (const item of vectors) {
    index.insert(item.key, item.vector);
  }
  console.log(
    `LSH: ${index.candidatePairs().length} candidate pairs, ${pairs.length} verified pairs, valid=${index.validate()}`,
  );
});
console.log(`locality-sensitive hashing: ${lshMs.toFixed(1)} ms`);
const allPairs = (vectorCount * (vectorCount - 1)) / 2;
console.log(`all-pairs baseline: ${allPairs.toLocaleString("en-US")} pairs`);
