import type { SeededRandom } from "../core/index.ts";

export function squaredDistance(
  a: ArrayLike<number>,
  aOffset: number,
  b: ArrayLike<number>,
  bOffset: number,
  dimensions: number,
): number {
  let sum = 0;
  for (let index = 0; index < dimensions; index++) {
    const difference =
      (a[aOffset + index] as number) - (b[bOffset + index] as number);
    sum += difference * difference;
  }
  return sum;
}

export function kmeansFloat(
  points: Float64Array,
  count: number,
  dimensions: number,
  clusters: number,
  iterations: number,
  rng: SeededRandom,
): Float64Array {
  const centroids = new Float64Array(clusters * dimensions);
  if (clusters <= 0 || count <= 0) {
    return centroids;
  }
  const firstIndex = rng.integer(0, count);
  for (let dimension = 0; dimension < dimensions; dimension++) {
    centroids[dimension] = points[
      firstIndex * dimensions + dimension
    ] as number;
  }
  const minDistances = new Float64Array(count);
  for (let point = 0; point < count; point++) {
    minDistances[point] = squaredDistance(
      points,
      point * dimensions,
      centroids,
      0,
      dimensions,
    );
  }
  for (let cluster = 1; cluster < clusters; cluster++) {
    let total = 0;
    for (let point = 0; point < count; point++) {
      total += minDistances[point] as number;
    }
    let chosen = rng.integer(0, count);
    if (total > 0 && Number.isFinite(total)) {
      let target = rng.next() * total;
      for (let point = 0; point < count; point++) {
        target -= minDistances[point] as number;
        if (target <= 0) {
          chosen = point;
          break;
        }
      }
    }
    const clusterOffset = cluster * dimensions;
    for (let dimension = 0; dimension < dimensions; dimension++) {
      centroids[clusterOffset + dimension] = points[
        chosen * dimensions + dimension
      ] as number;
    }
    for (let point = 0; point < count; point++) {
      const distance = squaredDistance(
        points,
        point * dimensions,
        centroids,
        clusterOffset,
        dimensions,
      );
      if (distance < (minDistances[point] as number)) {
        minDistances[point] = distance;
      }
    }
  }
  const assignments = new Int32Array(count);
  assignments.fill(-1);
  const sums = new Float64Array(clusters * dimensions);
  const counts = new Int32Array(clusters);
  for (let iteration = 0; iteration < iterations; iteration++) {
    sums.fill(0);
    counts.fill(0);
    let changed = false;
    for (let point = 0; point < count; point++) {
      const pointOffset = point * dimensions;
      let bestCluster = 0;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (let cluster = 0; cluster < clusters; cluster++) {
        const distance = squaredDistance(
          points,
          pointOffset,
          centroids,
          cluster * dimensions,
          dimensions,
        );
        if (distance < bestDistance) {
          bestDistance = distance;
          bestCluster = cluster;
          if (distance === 0) {
            break;
          }
        }
      }
      if ((assignments[point] as number) !== bestCluster) {
        assignments[point] = bestCluster;
        changed = true;
      }
      counts[bestCluster] = (counts[bestCluster] as number) + 1;
      const sumOffset = bestCluster * dimensions;
      for (let dimension = 0; dimension < dimensions; dimension++) {
        sums[sumOffset + dimension] =
          (sums[sumOffset + dimension] as number) +
          (points[pointOffset + dimension] as number);
      }
    }
    for (let cluster = 0; cluster < clusters; cluster++) {
      const countInCluster = counts[cluster] as number;
      if (countInCluster === 0) {
        continue;
      }
      const offset = cluster * dimensions;
      for (let dimension = 0; dimension < dimensions; dimension++) {
        centroids[offset + dimension] =
          (sums[offset + dimension] as number) / countInCluster;
      }
    }
    if (!changed && iteration > 0) {
      break;
    }
  }
  return centroids;
}

export function kmeansBinary(
  points: Uint32Array,
  count: number,
  words: number,
  clusters: number,
  iterations: number,
  rng: SeededRandom,
): Uint32Array {
  const centroids = new Uint32Array(clusters * words);
  if (clusters <= 0 || count <= 0) {
    return centroids;
  }
  for (let cluster = 0; cluster < clusters; cluster++) {
    const chosen = rng.integer(0, count);
    for (let word = 0; word < words; word++) {
      centroids[cluster * words + word] = points[
        chosen * words + word
      ] as number;
    }
  }
  const assignments = new Int32Array(count);
  assignments.fill(-1);
  const ones = new Uint32Array(clusters * words * 32);
  const counts = new Int32Array(clusters);
  for (let iteration = 0; iteration < iterations; iteration++) {
    counts.fill(0);
    ones.fill(0);
    let changed = false;
    for (let point = 0; point < count; point++) {
      const pointOffset = point * words;
      let bestCluster = 0;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (let cluster = 0; cluster < clusters; cluster++) {
        let distance = 0;
        const clusterOffset = cluster * words;
        for (let word = 0; word < words; word++) {
          distance += hammingWordCount(
            (points[pointOffset + word] as number) ^
              (centroids[clusterOffset + word] as number),
          );
        }
        if (distance < bestDistance) {
          bestDistance = distance;
          bestCluster = cluster;
          if (distance === 0) {
            break;
          }
        }
      }
      if ((assignments[point] as number) !== bestCluster) {
        assignments[point] = bestCluster;
        changed = true;
      }
      counts[bestCluster] = (counts[bestCluster] as number) + 1;
      for (let word = 0; word < words; word++) {
        const value = points[pointOffset + word] as number;
        const base = (bestCluster * words + word) * 32;
        for (let bit = 0; bit < 32; bit++) {
          if (((value >>> bit) & 1) === 1) {
            ones[base + bit] = (ones[base + bit] as number) + 1;
          }
        }
      }
    }
    for (let cluster = 0; cluster < clusters; cluster++) {
      const countInCluster = counts[cluster] as number;
      if (countInCluster === 0) {
        continue;
      }
      for (let word = 0; word < words; word++) {
        const base = (cluster * words + word) * 32;
        const offset = cluster * words + word;
        const previous = centroids[offset] as number;
        let value = 0;
        for (let bit = 0; bit < 32; bit++) {
          const oneCount = ones[base + bit] as number;
          const doubled = oneCount * 2;
          let set = false;
          if (doubled > countInCluster) {
            set = true;
          } else if (doubled === countInCluster) {
            set = ((previous >>> bit) & 1) === 1;
          }
          if (set) {
            value |= 1 << bit;
          }
        }
        centroids[offset] = value >>> 0;
      }
    }
    if (!changed && iteration > 0) {
      break;
    }
  }
  return centroids;
}

function hammingWordCount(value: number): number {
  let word = value >>> 0;
  word -= (word >>> 1) & 0x5555_5555;
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}
