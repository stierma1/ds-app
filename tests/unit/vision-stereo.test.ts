import test from "node:test";
import assert from "node:assert/strict";
import {
  CostVolume,
  GridMaxFlow,
  GridMRF,
  HoughAccumulator,
  Raster,
} from "../../src/vision/index.ts";
import type { PairwiseModel } from "../../src/vision/index.ts";
import { AdjacencyList } from "../../src/graphs/adjacency-list.ts";
import { maxFlow } from "../../src/graphs/flow.ts";
import { UnsupportedError } from "../../src/core/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

const DIRS4: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];
const DIRS8: ReadonlyArray<readonly [number, number]> = [
  ...DIRS4,
  [1, 1],
  [-1, 1],
  [-1, -1],
  [1, -1],
];

function validRange(
  x: number,
  width: number,
  D: number,
  minDisparity: number,
): [number, number] {
  const low = Math.max(0, x - (width - 1) - minDisparity);
  const high = Math.min(D - 1, x - minDisparity);
  return [low, high];
}

const PATH_SETS: Record<4 | 8 | 16, ReadonlyArray<readonly [number, number]>> = {
  4: DIRS4,
  8: DIRS8,
  16: [
    ...DIRS8,
    [1, 2],
    [2, 1],
    [-1, 2],
    [-2, 1],
    [1, -2],
    [2, -1],
    [-1, -2],
    [-2, -1],
  ],
};

function referenceAggregate(
  volume: CostVolume,
  P1: number,
  P2: number,
  paths: 4 | 8 | 16,
  adaptive?: Raster,
): Float64Array {
  const { width, height, disparities: D, minDisparity, data } = volume;
  const N = width * height;
  const sums = new Float64Array(N * D);
  for (const [dx, dy] of PATH_SETS[paths]) {
    const L = new Float64Array(N * D);
    const ys = dy < 0
      ? Array.from({ length: height }, (_, i) => height - 1 - i)
      : Array.from({ length: height }, (_, i) => i);
    const xs = dx < 0
      ? Array.from({ length: width }, (_, i) => width - 1 - i)
      : Array.from({ length: width }, (_, i) => i);
    for (const y of ys) {
      for (const x of xs) {
        const p = y * width + x;
        const [low, high] = validRange(x, width, D, minDisparity);
        const px = x - dx;
        const py = y - dy;
        const hasPrev = px >= 0 && px < width && py >= 0 && py < height;
        const [prevLow, prevHigh] = hasPrev
          ? validRange(px, width, D, minDisparity)
          : [1, 0];
        for (let di = low; di <= high; di++) {
          const cost = data[p * D + di] as number;
          let value: number;
          if (!hasPrev || prevLow > prevHigh) {
            value = cost;
          } else {
            const prevP = py * width + px;
            let prevMin = Infinity;
            for (let k = prevLow; k <= prevHigh; k++) {
              prevMin = Math.min(prevMin, L[prevP * D + k] as number);
            }
            if (!Number.isFinite(prevMin)) {
              value = cost;
            } else {
              let penalty = P2;
              if (adaptive !== undefined) {
                penalty = Math.max(
                  P1,
                  P2 / (Math.abs(adaptive.get(x, y)) + 1),
                );
              }
              let best = prevMin + penalty;
              if (di >= prevLow && di <= prevHigh) {
                best = Math.min(best, L[prevP * D + di] as number);
              }
              if (di - 1 >= prevLow && di - 1 <= prevHigh) {
                best = Math.min(best, (L[prevP * D + di - 1] as number) + P1);
              }
              if (di + 1 >= prevLow && di + 1 <= prevHigh) {
                best = Math.min(best, (L[prevP * D + di + 1] as number) + P1);
              }
              value = cost + best - prevMin;
            }
          }
          L[p * D + di] = value;
          sums[p * D + di] += value;
        }
      }
    }
  }
  return sums;
}

test("CostVolume construction, accessors, right view, validation, and serialization", () => {
  const volume = new CostVolume({
    width: 4,
    height: 2,
    minDisparity: -1,
    disparities: 3,
    type: "uint16",
    fill: 999,
  });
  assert.equal(volume.data.length, 4 * 2 * 3);
  assert.equal(volume.get(0, 0, -1), 999);
  volume.set(2, 1, 0, 7);
  assert.equal(volume.get(2, 1, 0), 7);
  assert.equal(volume.costs(2, 1)[1], 7);
  assert.throws(() => volume.get(0, 0, 3), RangeError);
  assert.throws(() => volume.set(0, 0, 0, 1.5), RangeError);
  assert.throws(() => volume.set(0, 0, 0, Number.NaN), TypeError);
  assert.equal(volume.validate(), true);

  volume.fillFrom((x, y, d) => x * 100 + y * 10 + (d + 1));
  const restored = CostVolume.deserialize(volume.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(Array.from(restored.data), Array.from(volume.data));
  assert.equal(restored.minDisparity, -1);

  const right = volume.rightView();
  assert.equal(right.width, 4);
  assert.equal(right.height, 2);
  assert.equal(right.minDisparity, -1);
  for (let y = 0; y < 2; y++) {
    for (let x = 0; x < 4; x++) {
      for (let d = -1; d <= 1; d++) {
        const xl = x + d;
        const expected = xl >= 0 && xl < 4 ? volume.get(xl, y, d) : 999;
        assert.equal(right.get(x, y, d), expected);
      }
    }
  }

  const floatVolume = new CostVolume({ width: 2, height: 1, disparities: 2 });
  assert.equal(floatVolume.get(0, 0, 0), Number.POSITIVE_INFINITY);
  const floatRestored = CostVolume.deserialize(floatVolume.serialize());
  assert.equal(floatRestored.get(0, 0, 0), Number.POSITIVE_INFINITY);
  assert.equal(floatRestored.validate(), true);

  assert.throws(() => CostVolume.deserialize({ type: "CostVolume", version: 1 }), TypeError);
  const corrupt = new CostVolume({ width: 1, height: 1, disparities: 1, type: "float32", fill: 0 });
  (corrupt.data as Float32Array)[0] = Number.NaN;
  assert.notEqual(corrupt.validate(), true);
});

test("CostVolume.aggregate matches the direct SGM recurrence for 4, 8, and 16 paths", () => {
  for (const paths of [4, 8, 16] as const) {
    const random = seeded(100 + paths);
    const volume = new CostVolume({
      width: 5,
      height: 4,
      minDisparity: 0,
      disparities: 4,
      type: "float32",
      fill: 500,
    });
    volume.fillFrom(() => Math.floor(random() * 30));
    const gradient = new Raster({
      width: 5,
      height: 4,
      type: "float64",
      data: Array.from({ length: 20 }, () => random() * 10),
    });
    for (const adaptive of [undefined, gradient]) {
      const P1 = 3;
      const P2 = 17;
      const frozen = new CostVolume({
        width: 5,
        height: 4,
        minDisparity: 0,
        disparities: 4,
        type: "float32",
        fill: 500,
      });
      for (let i = 0; i < frozen.data.length; i++) {
        frozen.data[i] = volume.data[i] as number;
      }
      const expected = referenceAggregate(frozen, P1, P2, paths, adaptive);
      const aggregated = frozen.aggregate({ P1, P2, paths, adaptiveP2: adaptive });
      for (let y = 0; y < 4; y++) {
        for (let x = 0; x < 5; x++) {
          const [low, high] = validRange(x, 5, 4, 0);
          for (let di = 0; di < 4; di++) {
            const actual = aggregated.get(x, y, di);
            if (di < low || di > high) {
              assert.equal(actual, 500);
            } else {
              assert.ok(
                Math.abs(actual - (expected[(y * 5 + x) * 4 + di] as number)) < 1e-3,
                `paths=${paths} adaptive=${adaptive !== undefined} (${x},${y},${di})`,
              );
            }
          }
        }
      }
    }
  }
  const unit = new CostVolume({ width: 2, height: 2, disparities: 2, type: "float32", fill: 0 });
  assert.throws(() => unit.aggregate({ P1: 5, P2: 4 }), RangeError);
  assert.throws(() => unit.aggregate({ P1: 1, P2: 4, paths: 6 as never }), RangeError);
});

test("CostVolume.winnerTakesAll handles sub-pixel refinement, ties, and uniqueness", () => {
  const volume = new CostVolume({
    width: 6,
    height: 1,
    disparities: 4,
    type: "float32",
    fill: 1000,
  });
  const px = 4;
  // Pixel 4: parabola minimum at d = 2 with sub-pixel offset.
  volume.set(px, 0, 1, 10);
  volume.set(px, 0, 2, 5);
  volume.set(px, 0, 3, 9);
  volume.set(px, 0, 0, 100);
  const subpixel = volume.winnerTakesAll({ subpixel: true });
  const expected = 2 + 0.5 * (10 - 9) / (10 - 2 * 5 + 9);
  assert.ok(Math.abs(subpixel.get(px, 0) - expected) < 1e-6);
  const integer = volume.winnerTakesAll({ subpixel: false });
  assert.equal(integer.get(px, 0), 2);

  // Tie between d = 1 and d = 3; smaller disparity wins.
  volume.set(px, 0, 1, 4);
  volume.set(px, 0, 3, 4);
  volume.set(px, 0, 0, 20);
  volume.set(px, 0, 2, 20);
  assert.equal(volume.winnerTakesAll({ subpixel: false }).get(px, 0), 1);

  // Small gap fails uniqueness; large gap passes.
  volume.set(px, 0, 1, 4);
  volume.set(px, 0, 3, 5);
  volume.set(px, 0, 0, 50);
  volume.set(px, 0, 2, 50);
  assert.ok(Number.isNaN(volume.winnerTakesAll({ subpixel: false, uniqueness: 0.5 }).get(px, 0)));
  assert.equal(
    volume.winnerTakesAll({ subpixel: false, uniqueness: 0.1, invalid: -1 }).get(px, 0),
    1,
  );

  // All costs Infinity -> invalid.
  const empty = new CostVolume({ width: 1, height: 1, disparities: 2, fill: Infinity });
  assert.ok(Number.isNaN(empty.winnerTakesAll().get(0, 0)));
  assert.equal(empty.winnerTakesAll({ invalid: -99 }).get(0, 0), -99);
});

test("GridMaxFlow matches Part 3 maxFlow and validates cuts", () => {
  for (let seed = 1; seed <= 40; seed++) {
    const random = seeded(seed);
    const width = 1 + Math.floor(random() * 5);
    const height = 1 + Math.floor(random() * 5);
    const connectivity = random() < 0.5 ? 4 : 8;
    const dirs = connectivity === 4 ? DIRS4 : DIRS8;
    const grid = new GridMaxFlow(width, height, { connectivity });
    const graph = new AdjacencyList(true);
    graph.addVertex("S");
    graph.addVertex("T");
    for (let p = 0; p < width * height; p++) graph.addVertex(p);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const p = y * width + x;
        const source = Math.floor(random() * 20);
        const sink = Math.floor(random() * 20);
        grid.addTerminals(x, y, source, sink);
        if (source > 0) graph.addEdge("S", p, source);
        if (sink > 0) graph.addEdge(p, "T", sink);
      }
    }
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const p = y * width + x;
        for (let d = 0; d < connectivity; d++) {
          const [dx, dy] = dirs[d] as readonly [number, number];
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
          const capacity = Math.floor(random() * 10);
          grid.setEdge(x, y, d, capacity);
          if (capacity > 0) graph.addEdge(p, ny * width + nx, capacity);
        }
      }
    }
    const expected = maxFlow(graph, "S", "T");
    const actual = grid.maxFlow();
    assert.ok(Math.abs(actual - expected) < 1e-6, `seed ${seed}: ${actual} vs ${expected}`);
    assert.equal(grid.validate(), true);
    const labels = grid.labels();
    assert.equal(labels.length, width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        assert.equal(
          grid.segment(x, y),
          labels[y * width + x] === 1 ? "source" : "sink",
        );
      }
    }
    for (const [x, y, d] of grid.minCutEdges()) {
      assert.equal(labels[y * width + x], 1);
      const [dx, dy] = dirs[d] as readonly [number, number];
      assert.equal(labels[(y + dy) * width + x + dx], 0);
    }
  }
  const unsolved = new GridMaxFlow(2, 2);
  assert.throws(() => unsolved.labels(), UnsupportedError);
  assert.throws(() => unsolved.segment(0, 0), UnsupportedError);
  assert.throws(() => unsolved.setEdge(0, 0, 2, 1), RangeError);
  assert.throws(() => unsolved.setTerminals(0, 0, -1, 0), RangeError);
});

test("GridMaxFlow incremental re-solves match from-scratch solves", () => {
  const random = seeded(4242);
  const width = 4;
  const height = 3;
  const terminalS: number[] = [];
  const terminalT: number[] = [];
  const caps: number[] = [];
  const grid = new GridMaxFlow(width, height);
  for (let p = 0; p < width * height; p++) {
    const x = p % width;
    const y = (p - x) / width;
    const s = Math.floor(random() * 15);
    const t = Math.floor(random() * 15);
    terminalS.push(s);
    terminalT.push(t);
    grid.setTerminals(x, y, s, t);
  }
  for (let p = 0; p < width * height; p++) {
    const x = p % width;
    const y = (p - x) / width;
    for (let d = 0; d < 4; d++) {
      const [dx, dy] = DIRS4[d] as readonly [number, number];
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
        caps.push(-1);
        continue;
      }
      const capacity = Math.floor(random() * 8);
      caps.push(capacity);
      grid.setEdge(x, y, d, capacity);
    }
  }
  grid.maxFlow();
  for (let change = 0; change < 8; change++) {
    if (random() < 0.5) {
      const p = Math.floor(random() * width * height);
      const x = p % width;
      const y = (p - x) / width;
      terminalS[p] = Math.floor(random() * 15);
      terminalT[p] = Math.floor(random() * 15);
      grid.setTerminals(x, y, terminalS[p] as number, terminalT[p] as number);
    } else {
      const p = Math.floor(random() * width * height);
      const x = p % width;
      const y = (p - x) / width;
      const d = Math.floor(random() * 4);
      const [dx, dy] = DIRS4[d] as readonly [number, number];
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      caps[p * 4 + d] = Math.floor(random() * 8);
      grid.setEdge(x, y, d, caps[p * 4 + d] as number);
    }
    const reused = grid.maxFlow({ reuseTrees: true });
    assert.equal(grid.validate(), true);
    const fresh = new GridMaxFlow(width, height);
    for (let p = 0; p < width * height; p++) {
      const x = p % width;
      const y = (p - x) / width;
      fresh.setTerminals(x, y, terminalS[p] as number, terminalT[p] as number);
    }
    for (let p = 0; p < width * height; p++) {
      const x = p % width;
      const y = (p - x) / width;
      for (let d = 0; d < 4; d++) {
        const capacity = caps[p * 4 + d] as number;
        if (capacity < 0) continue;
        fresh.setEdge(x, y, d, capacity);
      }
    }
    const expected = fresh.maxFlow();
    assert.ok(Math.abs(reused - expected) < 1e-6);
  }
  const restored = GridMaxFlow.deserialize(grid.serialize());
  assert.equal(restored.validate(), true);
  assert.ok(Math.abs(restored.maxFlow() - grid.maxFlow()) < 1e-6);
});

function vSet(model: PairwiseModel, a: number, b: number): number {
  if (model.kind === "potts") return a === b ? 0 : 1;
  const diff = Math.abs(a - b);
  if (model.kind === "truncatedLinear") {
    return Math.min(diff, model.truncation);
  }
  return Math.min(diff * diff, model.truncation);
}

function referenceEnergy(
  width: number,
  height: number,
  labels: number,
  unary: Float32Array,
  model: PairwiseModel,
  labeling: ArrayLike<number>,
  edgeWeights?: Raster,
): number {
  let total = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      total += unary[p * labels + (labeling[p] as number)] as number;
      if (x + 1 < width) {
        const multiplier = edgeWeights === undefined ? 1 : edgeWeights.get(x, y, 0);
        total +=
          model.weight *
          multiplier *
          vSet(model, labeling[p] as number, labeling[p + 1] as number);
      }
      if (y + 1 < height) {
        const multiplier = edgeWeights === undefined ? 1 : edgeWeights.get(x, y, 1);
        total +=
          model.weight *
          multiplier *
          vSet(model, labeling[p] as number, labeling[p + width] as number);
      }
    }
  }
  return total;
}

test("GridMRF energy, ICM, BP, alpha expansion, validation, and serialization", () => {
  const random = seeded(77);
  const width = 3;
  const height = 3;
  const labelCount = 3;
  const unary = new Float32Array(width * height * labelCount);
  for (let i = 0; i < unary.length; i++) unary[i] = Math.floor(random() * 9);
  const edgeWeights = new Raster({
    width,
    height,
    channels: 2,
    type: "float64",
    data: Array.from({ length: width * height * 2 }, () => random() * 2 + 0.5),
  });
  const models: PairwiseModel[] = [
    { kind: "potts", weight: 1.5 },
    { kind: "truncatedLinear", weight: 1.2, truncation: 2 },
    { kind: "truncatedQuadratic", weight: 0.8, truncation: 3 },
  ];
  for (const model of models) {
    const mrf = new GridMRF({
      width,
      height,
      labels: labelCount,
      unary,
      pairwise: model,
      edgeWeights,
    });
    for (let trial = 0; trial < 5; trial++) {
      const labeling = Array.from({ length: width * height }, () =>
        Math.floor(random() * labelCount),
      );
      assert.ok(
        Math.abs(
          mrf.energy(labeling) -
            referenceEnergy(width, height, labelCount, unary, model, labeling, edgeWeights),
        ) < 1e-9,
      );
    }
    const initial = Array.from({ length: width * height }, () =>
      Math.floor(random() * labelCount),
    );
    const icm = mrf.icm(initial, { iterations: 5 });
    assert.ok(mrf.energy(icm) <= mrf.energy(initial) + 1e-9);
    const bp = mrf.beliefPropagation({ iterations: 4 });
    assert.equal(bp.length, width * height);
    for (const label of bp) assert.ok(label >= 0 && label < labelCount);
    const coarse = mrf.beliefPropagation({ iterations: 2, levels: 3 });
    assert.equal(coarse.length, width * height);
    if (model.kind === "truncatedQuadratic") {
      assert.throws(() => mrf.alphaExpansion(), RangeError);
    } else {
      const expanded = mrf.alphaExpansion({ cycles: 4, initial });
      assert.ok(mrf.energy(expanded) <= mrf.energy(initial) + 1e-7);
    }
    assert.equal(mrf.validate(), true);
    const restored = GridMRF.deserialize(mrf.serialize());
    assert.equal(restored.validate(), true);
    assert.ok(
      Math.abs(restored.energy(initial) - mrf.energy(initial)) < 1e-4,
    );
  }

  // Binary Potts alpha expansion reaches the brute-force optimum on small grids.
  const binaryUnary = new Float32Array(width * height * 2);
  for (let i = 0; i < binaryUnary.length; i++) binaryUnary[i] = Math.floor(random() * 10);
  const binary = new GridMRF({
    width,
    height,
    labels: 2,
    unary: binaryUnary,
    pairwise: { kind: "potts", weight: 2 },
  });
  let optimum = Infinity;
  for (let mask = 0; mask < 1 << (width * height); mask++) {
    const labels = Array.from({ length: width * height }, (_, p) => (mask >> p) & 1);
    optimum = Math.min(optimum, binary.energy(labels));
  }
  const expanded = binary.alphaExpansion({ cycles: 3 });
  assert.ok(binary.energy(expanded) <= optimum + 1e-6);

  assert.throws(
    () =>
      new GridMRF({
        width: 1,
        height: 1,
        labels: 2,
        unary: new Float32Array(2),
        pairwise: { kind: "truncatedLinear", weight: 1, truncation: 0 },
      }),
    RangeError,
  );
  assert.throws(() => binary.energy([0]), RangeError);
  assert.throws(() => binary.energy([0, 0, 0, 0, 0, 0, 0, 0, 2]), RangeError);
  assert.throws(
    () => GridMRF.deserialize({ type: "GridMRF", version: 1 }),
    TypeError,
  );
});

test("HoughAccumulator votes, bilinear splatting, peaks, validation, and serialization", () => {
  const accumulator = new HoughAccumulator([
    { min: 0, max: 4, bins: 4 },
    { min: -2, max: 2, bins: 4 },
  ]);
  assert.equal(accumulator.dimensions, 2);
  assert.equal(accumulator.data.length, 16);
  assert.equal(accumulator.binOf([0.5, -1.5]), 0);
  assert.equal(accumulator.binOf([1.5, 0.5]), 6);
  assert.equal(accumulator.binOf([4, 0]), undefined);
  assert.equal(accumulator.vote([4, 0], 5), false);
  assert.equal(accumulator.vote([0.5, -1.5], 2), true);
  assert.equal(accumulator.data[0], 2);
  assert.deepEqual(Array.from(accumulator.centreOf(6)), [1.5, 0.5]);

  const bilinear = new HoughAccumulator([
    { min: 0, max: 4, bins: 4 },
    { min: 0, max: 4, bins: 4 },
  ]);
  assert.equal(bilinear.voteBilinear([1.25, 2.5], 3), true);
  let total = 0;
  for (const value of bilinear.data) total += value;
  assert.ok(Math.abs(total - 3) < 1e-12);
  assert.ok(Math.abs(bilinear.data[1 * 4 + 2] - 3 * 0.75 * 0.5) < 1e-12);
  assert.equal(bilinear.voteBilinear([-1, 0], 1), false);

  const hough = new HoughAccumulator([
    { min: 0, max: 10, bins: 10 },
    { min: 0, max: 10, bins: 10 },
  ]);
  hough.vote([1.5, 1.5], 10);
  hough.vote([1.5, 8.5], 8);
  hough.vote([8.5, 1.5], 9);
  hough.vote([6.5, 1.5], 5);
  const peaks1 = hough.peaks({ k: 3, threshold: 1, suppressionRadius: 1 });
  assert.equal(peaks1.length, 3);
  assert.equal(peaks1[0]?.votes, 10);
  assert.equal(peaks1[1]?.votes, 9);
  assert.equal(peaks1[2]?.votes, 8);
  const suppressed = hough.peaks({ k: 3, threshold: 1, suppressionRadius: 3 });
  assert.equal(suppressed.length, 3);
  assert.equal(suppressed[0]?.votes, 10);
  assert.equal(suppressed[1]?.votes, 9);
  assert.equal(suppressed[2]?.votes, 8);
  const stronglySuppressed = hough.peaks({ k: 3, threshold: 1, suppressionRadius: 7 });
  assert.equal(stronglySuppressed.length, 1);
  assert.equal(stronglySuppressed[0]?.votes, 10);
  assert.deepEqual(hough.peaks({ k: 0 }), []);

  hough.clear();
  assert.equal(hough.data.some((value) => value !== 0), false);
  assert.equal(hough.vote([1.5, 1.5], 3), true);
  const restored = HoughAccumulator.deserialize(hough.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.data[11], 3);
  assert.equal(restored.data[0], 0);
  assert.throws(
    () => HoughAccumulator.deserialize({ type: "HoughAccumulator", version: 1 }),
    TypeError,
  );
  assert.throws(
    () => new HoughAccumulator([{ min: 1, max: 1, bins: 2 }]),
    RangeError,
  );
  assert.throws(
    () => new HoughAccumulator([{ min: 0, max: 1, bins: 1 }, { min: 0, max: 1, bins: 1 }]).binOf([0.5]),
    RangeError,
  );
  assert.notEqual(restored.validate(), "bad");
  (restored as unknown as { data: Float64Array }).data[0] = Number.NaN;
  assert.notEqual(restored.validate(), true);
});
