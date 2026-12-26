import test from "node:test";
import assert from "node:assert/strict";
import { BitSet } from "../../src/sets/index.ts";
import {
  BinaryImage,
  ImageSolver,
  LabelImage,
  LinearQuadtreeImage,
  RegionQuadtree,
  RunLengthImage,
  reassembleImageTiles,
  splitImageIntoTiles,
  tileRaster,
} from "../../src/applications/image/index.ts";
import type {
  Bit,
  Connectivity,
  DistanceMetric,
} from "../../src/applications/image/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomImage(
  width: number,
  height: number,
  density: number,
  seed: number,
): BinaryImage {
  const random = seeded(seed);
  const bits = new Uint8Array(width * height);
  for (let index = 0; index < bits.length; index++) {
    bits[index] = random() < density ? 1 : 0;
  }
  return new BinaryImage(width, height, bits);
}

function naiveBoolean(
  a: BinaryImage,
  b: BinaryImage,
  op: (x: boolean, y: boolean) => boolean,
): BinaryImage {
  const bits = new Uint8Array(a.width * a.height);
  for (let y = 0; y < a.height; y++) {
    for (let x = 0; x < a.width; x++) {
      bits[y * a.width + x] = op(
        a.get(x, y) as boolean,
        b.get(x, y) as boolean,
      )
        ? 1
        : 0;
    }
  }
  return new BinaryImage(a.width, a.height, bits);
}

function canonicalLabels(labels: LabelImage): number[] {
  const map = new Map<number, number>();
  const result: number[] = [];
  for (let y = 0; y < labels.height; y++) {
    for (let x = 0; x < labels.width; x++) {
      const label = labels.labelAt(x, y) as number;
      if (label === 0) {
        result.push(0);
        continue;
      }
      let mapped = map.get(label);
      if (mapped === undefined) {
        mapped = map.size + 1;
        map.set(label, mapped);
      }
      result.push(mapped);
    }
  }
  return result;
}

function naiveFlood(
  source: BinaryImage,
  seedX: number,
  seedY: number,
  value: Bit,
  connectivity: Connectivity,
): Uint8Array {
  const data = source.toBits();
  const target = (data[seedY * source.width + seedX] as number) as Bit;
  if (target === value) {
    return data;
  }
  const queue: number[] = [seedY * source.width + seedX];
  data[seedY * source.width + seedX] = value;
  let head = 0;
  while (head < queue.length) {
    const index = queue[head++] as number;
    const y = Math.floor(index / source.width);
    const x = index - y * source.width;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        if (connectivity === 4 && Math.abs(dx) + Math.abs(dy) !== 1) continue;
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || nx >= source.width || ny < 0 || ny >= source.height) {
          continue;
        }
        const neighbor = ny * source.width + nx;
        if (data[neighbor] === target) {
          data[neighbor] = value;
          queue.push(neighbor);
        }
      }
    }
  }
  return data;
}

function naiveMorphology(
  image: BinaryImage,
  kernel: { w: number; h: number; anchorX?: number; anchorY?: number; border?: Bit },
  erode: boolean,
): BinaryImage {
  const anchorX = kernel.anchorX ?? Math.floor(kernel.w / 2);
  const anchorY = kernel.anchorY ?? Math.floor(kernel.h / 2);
  const border = kernel.border ?? 0;
  const bits = new Uint8Array(image.width * image.height);
  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      let result = erode;
      for (let ky = 0; ky < kernel.h; ky++) {
        for (let kx = 0; kx < kernel.w; kx++) {
          const sx = x - (kx - anchorX);
          const sy = y - (ky - anchorY);
          const sample = sx < 0 || sx >= image.width || sy < 0 || sy >= image.height
            ? border
            : image.get(sx, sy) === true
            ? 1
            : 0;
          if (erode) {
            if (sample === 0) {
              result = false;
              break;
            }
          } else if (sample === 1) {
            result = true;
            break;
          }
        }
        if (erode && !result) break;
        if (!erode && result) break;
      }
      bits[y * image.width + x] = result ? 1 : 0;
    }
  }
  return new BinaryImage(image.width, image.height, bits);
}

function naiveDistance(
  image: BinaryImage,
  metric: DistanceMetric,
  target: "set" | "unset",
): number[] {
  const features: Array<[number, number]> = [];
  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      const bit = image.get(x, y) === true ? 1 : 0;
      if ((target === "set" && bit === 1) || (target === "unset" && bit === 0)) {
        features.push([x, y]);
      }
    }
  }
  const result: number[] = [];
  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      let best = Number.POSITIVE_INFINITY;
      for (const [fx, fy] of features) {
        const dx = Math.abs(x - fx);
        const dy = Math.abs(y - fy);
        let value: number;
        if (metric === "euclidean") {
          value = Math.hypot(dx, dy);
        } else if (metric === "manhattan") {
          value = dx + dy;
        } else {
          value = Math.max(dx, dy);
        }
        if (value < best) best = value;
      }
      result.push(best);
    }
  }
  return result;
}

test("BitSet shifts word-parallel bits and masks the universe", () => {
  const set = new BitSet(70);
  set.add(0);
  set.add(31);
  set.add(32);
  set.add(69);
  const left = set.shiftLeft(2);
  assert.deepEqual(left.toArray(), [2, 33, 34]);
  assert.equal(left.validate(), true);
  const right = set.shiftRight(1);
  assert.deepEqual(right.toArray(), [30, 31, 68]);
  assert.equal(right.validate(), true);
  assert.deepEqual(set.toArray(), [0, 31, 32, 69]);
  const zero = set.shiftLeft(0);
  assert.deepEqual(zero.toArray(), set.toArray());
  assert.deepEqual(set.shiftLeft(100).toArray(), []);
  assert.deepEqual(set.shiftRight(100).toArray(), []);
  assert.throws(() => set.shiftLeft(1.5), TypeError);
});

test("BinaryImage construction, container surface, and serialization", () => {
  const image = BinaryImage.fromRows(["#..#", ".###", "...."]);
  assert.equal(image.width, 4);
  assert.equal(image.height, 3);
  assert.equal(image.size, 12);
  assert.equal(image.count(), 5);
  assert.equal(image.ones, 5);
  assert.equal(image.count(false), 7);
  assert.equal(image.get(0, 0), true);
  assert.equal(image.get(1, 0), false);
  assert.equal(image.get(-1, 0), undefined);
  assert.equal(image.get(4, 0), undefined);
  assert.equal(image.bitAt(1, 1), 1);
  assert.throws(() => image.bitAt(4, 0), RangeError);
  assert.equal(image.validate(), true);
  assert.deepEqual(image.toRows(), ["1001", "0111", "0000"]);
  assert.deepEqual([...image], [
    true, false, false, true,
    false, true, true, true,
    false, false, false, false,
  ]);
  assert.equal(image.set(0, 0, false), true);
  assert.equal(image.set(0, 0, false), false);
  assert.equal(image.toggle(0, 0), 1);
  assert.equal(image.set(0, 0, true), false);
  const copy = image.clone();
  assert.equal(copy.equals(image), true);
  copy.set(1, 0, true);
  assert.equal(copy.equals(image), false);
  const restored = BinaryImage.deserialize(image.serialize());
  assert.equal(restored.equals(image), true);
  assert.equal(restored.validate(), true);
  assert.throws(() => new BinaryImage(0, 2), RangeError);
  assert.throws(() => new BinaryImage(2, 2, new Uint8Array(3)), RangeError);
  assert.throws(() => new BinaryImage(2, 2, [0, 2, 1, 1]), TypeError);
  const bitset = new BitSet(6);
  bitset.add(1);
  bitset.add(4);
  const fromSet = BinaryImage.fromBits(bitset, 3, 2);
  assert.deepEqual(fromSet.toRows(), ["010", "010"]);
  assert.throws(() => BinaryImage.fromBits(new BitSet(5), 3, 2), RangeError);
  image.clear();
  assert.equal(image.count(), 0);
  image.fill(1);
  assert.equal(image.count(), 12);
});

test("BinaryImage boolean algebra and geometric transforms match naive models", () => {
  const width = 17;
  const height = 11;
  const a = randomImage(width, height, 0.45, 0x2222);
  const b = randomImage(width, height, 0.45, 0x3333);
  assert.equal(a.and(b).equals(naiveBoolean(a, b, (x, y) => x && y)), true);
  assert.equal(a.or(b).equals(naiveBoolean(a, b, (x, y) => x || y)), true);
  assert.equal(a.xor(b).equals(naiveBoolean(a, b, (x, y) => x !== y)), true);
  assert.equal(
    a.difference(b).equals(naiveBoolean(a, b, (x, y) => x && !y)),
    true,
  );
  assert.equal(a.not().equals(naiveBoolean(a, b, (x) => !x)), true);
  assert.throws(() => a.and(new BinaryImage(2, 2)), RangeError);

  for (let dy = -3; dy <= 3; dy++) {
    for (let dx = -3; dx <= 3; dx++) {
      const translated = a.translate(dx, dy);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const sx = x - dx;
          const sy = y - dy;
          const expected =
            sx >= 0 && sx < width && sy >= 0 && sy < height
              ? a.get(sx, sy)
              : false;
          assert.equal(translated.get(x, y), expected);
        }
      }
    }
  }

  const clockwise = a.rotate90();
  assert.equal(clockwise.width, height);
  assert.equal(clockwise.height, width);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      assert.equal(clockwise.get(height - 1 - y, x), a.get(x, y));
    }
  }
  const counter = a.rotate90(false);
  assert.equal(counter.rotate90().equals(a), true);
  assert.equal(a.rotate180().equals(a.rotate90().rotate90()), true);
  assert.equal(a.rotate270().equals(a.rotate90(false)), true);
  assert.equal(a.flipHorizontal().flipHorizontal().equals(a), true);
  assert.equal(a.flipVertical().flipVertical().equals(a), true);
  const crop = a.crop(3, 2, 7, 5);
  assert.equal(crop.width, 7);
  assert.equal(crop.height, 5);
  for (let y = 0; y < 5; y++) {
    for (let x = 0; x < 7; x++) {
      assert.equal(crop.get(x, y), a.get(x + 3, y + 2));
    }
  }
  assert.throws(() => a.crop(-1, 0, 2, 2), RangeError);
  assert.throws(() => a.crop(0, 0, 18, 2), RangeError);
});

test("RegionQuadtree matches dense images through build, operations, and transforms", () => {
  const width = 13;
  const height = 9;
  const image = randomImage(width, height, 0.35, 0x4444);
  const tree = image.toQuadtree();
  assert.equal(tree.validate(), true);
  assert.equal(tree.width, width);
  assert.equal(tree.height, height);
  assert.equal(tree.levels, 4);
  assert.equal(tree.paddedSize, 16);
  assert.equal(tree.blackArea, image.count());
  assert.equal(tree.toBinaryImage().equals(image), true);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      assert.equal(tree.get(x, y), image.bitAt(x, y));
    }
  }
  assert.equal(tree.get(-1, 0), undefined);

  const blank = new RegionQuadtree(width, height);
  assert.equal(blank.nodeCount, 1);
  assert.equal(blank.leafCount, 1);
  assert.equal(blank.depth, 0);
  assert.equal(blank.validate(), true);
  const full = blank.not();
  assert.equal(full.blackArea, width * height);
  assert.equal(full.toBinaryImage().equals(new BinaryImage(width, height, new Uint8Array(width * height).fill(1))), true);
  assert.equal(full.not().equals(blank), true);

  const other = randomImage(width, height, 0.4, 0x5555);
  const otherTree = other.toQuadtree();
  assert.equal(tree.union(otherTree).toBinaryImage().equals(image.union(other)), true);
  assert.equal(tree.intersection(otherTree).toBinaryImage().equals(image.and(other)), true);
  assert.equal(tree.xor(otherTree).toBinaryImage().equals(image.xor(other)), true);
  assert.equal(tree.difference(otherTree).toBinaryImage().equals(image.difference(other)), true);
  assert.equal(tree.union(otherTree).validate(), true);

  for (const [dx, dy] of [[2, -1], [-4, 3], [0, 0], [20, 20]] as const) {
    assert.equal(tree.translate(dx, dy).toBinaryImage().equals(image.translate(dx, dy)), true);
  }
  assert.equal(tree.rotate90().toBinaryImage().equals(image.rotate90()), true);
  assert.equal(tree.rotate90(false).toBinaryImage().equals(image.rotate90(false)), true);
  assert.equal(tree.flipHorizontal().toBinaryImage().equals(image.flipHorizontal()), true);
  assert.equal(tree.flipVertical().toBinaryImage().equals(image.flipVertical()), true);

  const sparse = RegionQuadtree.fromBlocks(width, height, [
    { x: 0, y: 0, size: 8, value: 1 },
    { x: 8, y: 4, size: 4, value: 1 },
  ]);
  assert.equal(sparse.validate(), true);
  assert.equal(sparse.get(7, 7), 1);
  assert.equal(sparse.get(8, 4), 1);
  assert.equal(sparse.get(0, 8), 0);
  assert.equal(sparse.blackArea, 64 + 16);
  assert.equal(RegionQuadtree.deserialize(tree.serialize()).equals(tree), true);
  assert.throws(
    () => RegionQuadtree.fromBlocks(width, height, [{ x: 0, y: 0, size: 16, value: 1 }]),
    RangeError,
  );
  assert.throws(
    () => RegionQuadtree.fromBlocks(width, height, [{ x: 1, y: 0, size: 2, value: 1 }]),
    RangeError,
  );

  const dense = BinaryImage.fromRows(["#.#", ".#."]);
  const denseTree = dense.toQuadtree();
  assert.ok(denseTree.nodeCount >= 10);
  assert.equal(denseTree.toBinaryImage().equals(dense), true);
});

test("Connected-component labeling matches a reference across representations", () => {
  for (const connectivity of [4, 8] as const) {
    for (const seed of [0x10, 0x20, 0x30]) {
      const image = randomImage(19, 13, 0.38, seed);
      const dense = image.connectedComponents({ connectivity });
      assert.equal(dense.validate(), true);
      const tree = image.toQuadtree().connectedComponents({ connectivity });
      const rle = image.toRunLength().connectedComponents({ connectivity });
      assert.equal(tree.validate(), true);
      assert.equal(rle.validate(), true);
      assert.equal(tree.count, dense.count);
      assert.equal(rle.count, dense.count);
      assert.deepEqual(canonicalLabels(tree), canonicalLabels(dense));
      assert.deepEqual(canonicalLabels(rle), canonicalLabels(dense));
      let total = dense.labelAt(0, 0) === 0 ? 1 : 0;
      total = 0;
      for (let y = 0; y < image.height; y++) {
        for (let x = 0; x < image.width; x++) {
          assert.equal(dense.labelAt(x, y) === 0, image.bitAt(x, y) === 0);
          if (dense.labelAt(x, y) !== 0) total++;
        }
      }
      assert.equal(total, image.count());
      const components = dense.components();
      assert.equal(components.length, dense.count);
      let sum = 0;
      for (const component of components) {
        sum += component.size;
        assert.equal(dense.sizeOf(component.label), component.size);
        assert.deepEqual(dense.boundingBoxOf(component.label), component.bounds);
        assert.deepEqual(dense.centroidOf(component.label), component.centroid);
        const mask = dense.mask(component.label);
        assert.equal(mask.count(), component.size);
      }
      assert.equal(sum, image.count());
      assert.equal(dense.mask().equals(image), true);
      assert.equal(dense.toBinaryImage().equals(image), true);
      assert.equal(LabelImage.deserialize(dense.serialize()).equals(dense), true);
    }
  }
  const shape = BinaryImage.fromRows([
    "1.1",
    ".1.",
    "111",
  ]);
  assert.equal(shape.connectedComponents({ connectivity: 4 }).count, 3);
  assert.equal(shape.connectedComponents({ connectivity: 8 }).count, 1);
  const empty = new BinaryImage(4, 3).connectedComponents();
  assert.equal(empty.count, 0);
  assert.deepEqual(empty.toArray(), new Int32Array(12));
  assert.equal(empty.validate(), true);
  assert.throws(() => shape.connectedComponents({ connectivity: 6 as 4 }), RangeError);
});

test("RunLengthImage encoding, algebra, moments, translation, and validation", () => {
  const image = randomImage(23, 12, 0.3, 0x6666);
  const rle = image.toRunLength();
  assert.equal(rle.validate(), true);
  assert.equal(rle.toBinaryImage().equals(image), true);
  assert.equal(RunLengthImage.fromBits(image.toBits(), image.width, image.height).equals(rle), true);
  const otherImage = randomImage(23, 12, 0.3, 0x7777);
  const other = otherImage.toRunLength();
  assert.equal(rle.or(other).toBinaryImage().equals(image.or(otherImage)), true);
  assert.equal(rle.and(other).toBinaryImage().equals(image.and(otherImage)), true);
  assert.equal(rle.xor(other).toBinaryImage().equals(image.xor(otherImage)), true);
  assert.equal(rle.difference(other).toBinaryImage().equals(image.difference(otherImage)), true);
  assert.equal(rle.not().toBinaryImage().equals(image.not()), true);
  assert.equal(RunLengthImage.deserialize(rle.serialize()).equals(rle), true);

  const moments = rle.moments();
  let area = 0;
  let sumX = 0;
  let sumY = 0;
  let sumXX = 0;
  let sumYY = 0;
  let sumXY = 0;
  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      if (image.get(x, y)) {
        area++;
        sumX += x;
        sumY += y;
        sumXX += x * x;
        sumYY += y * y;
        sumXY += x * y;
      }
    }
  }
  assert.equal(moments.area, area);
  assert.equal(moments.sumX, sumX);
  assert.equal(moments.sumY, sumY);
  assert.equal(moments.sumXX, sumXX);
  assert.equal(moments.sumYY, sumYY);
  assert.equal(moments.sumXY, sumXY);
  assert.deepEqual(moments.centroid, [sumX / area, sumY / area]);
  assert.deepEqual(image.moments(), moments);
  for (const [dx, dy] of [[3, -2], [-5, 4], [0, 12]] as const) {
    assert.equal(rle.translate(dx, dy).toBinaryImage().equals(image.translate(dx, dy)), true);
  }
  const emptyMoments = new BinaryImage(5, 4).moments();
  assert.equal(emptyMoments.area, 0);
  assert.equal(emptyMoments.centroid, null);
  assert.equal(emptyMoments.bounds, null);
  const custom = RunLengthImage.fromRuns(10, 2, [
    [[0, 3, 1], [6, 10, 1]],
    [{ start: 2, end: 5, value: 1 }],
  ]);
  assert.equal(custom.validate(), true);
  assert.equal(custom.toBinaryImage().toRows().join("/"), "1110001111/0011100000");
  assert.throws(
    () => new RunLengthImage(4, 1, [[[0, 3, 1], [2, 4, 1]]]),
    RangeError,
  );
  assert.throws(() => RunLengthImage.fromRuns(4, 1, [[[0, 5, 1]]]), RangeError);
});

test("Scanline flood fill matches BFS for both connectivities and frontier types", () => {
  for (const connectivity of [4, 8] as const) {
    for (const frontier of ["stack", "queue"] as const) {
      for (const [seedX, seedY] of [[4, 5], [0, 0], [12, 8]] as const) {
        const image = randomImage(16, 11, 0.55, 0x8888 + seedX);
        const target = image.get(seedX, seedY) as boolean;
        const value: Bit = target ? 0 : 1;
        const report = image.floodFillReport(seedX, seedY, {
          value,
          connectivity,
          frontier,
        });
        const expected = naiveFlood(image, seedX, seedY, value, connectivity);
        assert.deepEqual(report.image.toBits(), expected);
        assert.equal(report.target, target ? 1 : 0);
        assert.equal(report.value, value);
        assert.ok(report.filled > 0);
        assert.ok(report.spans > 0);
        assert.equal(image.floodFill(seedX, seedY, { value, connectivity, frontier }).equals(report.image), true);
        assert.equal(image.floodFill([seedX, seedY], { value, connectivity, frontier }).equals(report.image), true);
        assert.equal(image.floodFill({ x: seedX, y: seedY }, { value, connectivity, frontier }).equals(report.image), true);
      }
    }
  }
  const image = BinaryImage.fromRows(["111", "101", "111"]);
  const same = image.floodFillReport(0, 0, { value: 1 });
  assert.equal(same.filled, 0);
  assert.equal(same.spans, 0);
  assert.equal(same.image.equals(image), true);
  const bands = BinaryImage.fromRows(["101", "101", "101"]);
  const filledBand = bands.floodFill(0, 1, { value: 0 });
  assert.equal(filledBand.get(0, 1), false);
  assert.equal(filledBand.get(2, 1), true);
  assert.equal(bands.get(0, 1), true);
  assert.throws(() => image.floodFill(3, 0), RangeError);
  assert.throws(() => image.floodFillReport("x" as never, 0), TypeError);
});

test("Distance transforms match brute force and chamfer metric weights", () => {
  for (const size of [[11, 9], [7, 12], [1, 6]] as const) {
    const [width, height] = size;
    const image = randomImage(width, height, 0.15, 0xaaaa + width);
    const exact = image.distanceTransform();
    const flat = image.distanceTransformFlat();
    const expectedSet = naiveDistance(image, "euclidean", "set");
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const value = exact[y]?.[x] as number;
        const wanted = expectedSet[y * width + x] as number;
        if (Number.isFinite(wanted)) {
          assert.ok(Math.abs(value - wanted) < 1e-9);
        } else {
          assert.equal(value, Number.POSITIVE_INFINITY);
        }
        assert.equal(flat[y * width + x], value);
      }
    }
    const unset = image.distanceTransform({ target: "unset" });
    const expectedUnset = naiveDistance(image, "euclidean", "unset");
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const value = unset[y]?.[x] as number;
        const wanted = expectedUnset[y * width + x] as number;
        if (Number.isFinite(wanted)) {
          assert.ok(Math.abs(value - wanted) < 1e-9);
        } else {
          assert.equal(value, Number.POSITIVE_INFINITY);
        }
      }
    }
    for (const metric of ["manhattan", "chessboard"] as const) {
      const actual = image.distanceTransform({ metric });
      const wanted = naiveDistance(image, metric, "set");
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          assert.equal(actual[y]?.[x], wanted[y * width + x]);
        }
      }
    }
  }
  const allZero = new BinaryImage(4, 3);
  assert.equal(allZero.distanceTransform()[0]?.[0], Number.POSITIVE_INFINITY);
  assert.equal(allZero.distanceTransform({ target: "unset" })[0]?.[0], 0);

  const spot = new BinaryImage(5, 5);
  spot.set(2, 2, true);
  const c34 = spot.distanceTransform({ metric: "chamfer34" });
  assert.equal(c34[2]?.[3], 1);
  assert.ok(Math.abs((c34[1]?.[3] as number) - 4 / 3) < 1e-9);
  assert.ok(Math.abs((c34[1]?.[1] as number) - 4 / 3) < 1e-9);
  assert.ok(Math.abs((c34[0]?.[0] as number) - 8 / 3) < 1e-9);
  const raw34 = spot.distanceTransform({ metric: "chamfer34", normalize: false });
  assert.equal(raw34[2]?.[3], 3);
  assert.equal(raw34[1]?.[3], 4);
  const c57 = spot.distanceTransform({ metric: "chamfer5711" });
  assert.equal(c57[2]?.[3], 1);
  assert.ok(Math.abs((c57[1]?.[3] as number) - 7 / 5) < 1e-9);
  assert.ok(Math.abs((c57[0]?.[3] as number) - 11 / 5) < 1e-9);
  assert.deepEqual(spot.distanceTransform({ metric: "chamfer57" }), c57);
  assert.throws(() => spot.distanceTransform({ metric: "bogus" as never }), TypeError);
  assert.throws(() => spot.distanceTransform({ target: "both" as never }), TypeError);
});

test("Bitset morphology matches per-pixel rectangular operations", () => {
  const kernels = [
    { w: 3, h: 3 },
    { w: 1, h: 1 },
    { w: 2, h: 4 },
    { w: 3, h: 3, anchorX: 0, anchorY: 2 },
    { w: 5, h: 2, border: 1 as const },
    { w: 4, h: 4, anchorX: 3, anchorY: 1, border: 1 as const },
    { w: 7, h: 1, anchorX: 2 },
  ];
  for (const kernel of kernels) {
    for (const seed of [0xbbbb, 0xcccc]) {
      const image = randomImage(14, 10, 0.45, seed);
      for (const border of [0, 1] as const) {
        const withBorder = { ...kernel, border };
        const eroded = image.erode(withBorder);
        const dilated = image.dilate(withBorder);
        assert.equal(eroded.equals(naiveMorphology(image, withBorder, true)), true);
        assert.equal(dilated.equals(naiveMorphology(image, withBorder, false)), true);
        assert.equal(
          image.opening(withBorder).equals(naiveMorphology(naiveMorphology(image, withBorder, true), withBorder, false)),
          true,
        );
        assert.equal(
          image.closing(withBorder).equals(naiveMorphology(naiveMorphology(image, withBorder, false), withBorder, true)),
          true,
        );
      }
    }
  }
  const image = randomImage(20, 20, 0.5, 0xdddd);
  assert.throws(() => image.erode({ w: 0, h: 1 }), RangeError);
  assert.throws(() => image.erode({ w: 3, h: 3, anchorX: 3 }), RangeError);
  assert.throws(() => image.dilate({ w: 3, h: 3, border: 2 as never }), TypeError);
});

test("Linear quadtree images round trip, query by Morton code, and serialize", () => {
  for (const [width, height, seed] of [
    [1, 1, 1],
    [13, 9, 0xeeee],
    [8, 16, 0xffff],
  ] as const) {
    const image = randomImage(width, height, 0.35, seed);
    const tree = image.toQuadtree();
    const linear = image.toLinearQuadtree();
    assert.equal(linear.validate(), true);
    assert.equal(linear.toRegionQuadtree().equals(tree), true);
    assert.equal(linear.toBinaryImage().equals(image), true);
    assert.equal(linear.get(-1, 0), undefined);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        assert.equal(linear.get(x, y), image.bitAt(x, y));
      }
    }
    const codes = linear.codes();
    for (let index = 1; index < codes.length; index++) {
      assert.ok((codes[index - 1] as bigint) < (codes[index] as bigint));
    }
    const restored = LinearQuadtreeImage.deserialize(linear.serialize());
    assert.equal(restored.equals(linear), true);
    assert.equal(restored.validate(), true);
  }
  const empty = new LinearQuadtreeImage(5, 4);
  assert.equal(empty.leafCount, 0);
  assert.equal(empty.validate(), true);
  assert.equal(empty.get(2, 2), 0);
  assert.equal(empty.toBinaryImage().count(), 0);
  assert.equal(empty.toRegionQuadtree().blackArea, 0);
  assert.throws(
    () => new LinearQuadtreeImage(5, 4, [{ x: 0, y: 0, size: 4, value: 1 }, { x: 2, y: 0, size: 2, value: 1 }]),
    RangeError,
  );
  assert.throws(
    () => new LinearQuadtreeImage(5, 4, [{ x: 3, y: 0, size: 4, value: 1 }]),
    RangeError,
  );
});

test("Tile ordering covers rasters and round trips slices", () => {
  for (const order of ["row-major", "morton", "hilbert"] as const) {
    const width = 37;
    const height = 22;
    const tiles = tileRaster(width, height, {
      order,
      tileWidth: 10,
      tileHeight: 7,
    });
    assert.equal(tiles.length, 4 * 4);
    let area = 0;
    for (let index = 0; index < tiles.length; index++) {
      const tile = tiles[index]!;
      assert.equal(tile.index, index);
      assert.equal(tile.order, order);
      assert.ok(tile.x >= 0 && tile.y >= 0);
      assert.ok(tile.x + tile.width <= width);
      assert.ok(tile.y + tile.height <= height);
      area += tile.width * tile.height;
    }
    assert.equal(area, width * height);
    const seen = new Set(tiles.map((tile) => `${tile.col},${tile.row}`));
    assert.equal(seen.size, tiles.length);
    const image = randomImage(width, height, 0.3, 0x1212 + indexForOrder(order));
    const slices = splitImageIntoTiles(image, {
      order,
      tileWidth: 10,
      tileHeight: 7,
    });
    assert.equal(slices.length, tiles.length);
    assert.equal(reassembleImageTiles(slices, width, height).equals(image), true);
  }
  const hilbert = tileRaster(64, 64, { order: "hilbert", tileSize: 16 });
  for (let index = 1; index < hilbert.length; index++) {
    const a = hilbert[index - 1]!;
    const b = hilbert[index]!;
    assert.equal(Math.abs(a.col - b.col) + Math.abs(a.row - b.row), 1);
  }
  const morton = tileRaster(32, 32, { order: "morton", tileSize: 16 });
  assert.equal(new Set(morton.map((tile) => tile.morton)).size, 4);
  assert.equal(new Set(morton.map((tile) => tile.hilbert)).size, 4);
  assert.throws(() => tileRaster(0, 2), RangeError);
  assert.throws(() => tileRaster(4, 4, { order: "zigzag" as never }), TypeError);
  assert.throws(() => tileRaster(4, 4, { tileSize: 0 }), RangeError);
  const single = tileRaster(5, 5, { tileSize: 8 });
  assert.equal(single.length, 1);
  assert.equal(single[0]?.width, 5);
});

function indexForOrder(order: string): number {
  return order === "row-major" ? 1 : order === "morton" ? 2 : 3;
}

test("ImageSolver manages named images, caches, operations, and serialization", () => {
  const a = randomImage(15, 11, 0.4, 0xabcd);
  const b = randomImage(15, 11, 0.4, 0xbcde);
  const solver = new ImageSolver({ tileWidth: 6, tileHeight: 4, tileOrder: "morton" });
  assert.equal(solver.tileOrder, "morton");
  assert.equal(solver.add("a", a), a);
  assert.equal(solver.add("b", b), b);
  assert.equal(solver.addBits("c", [1, 0, 0, 1], 2, 2).toRows().join("/"), "10/01");
  assert.equal(solver.size, 3);
  assert.equal(solver.has("a"), true);
  assert.equal(solver.get("a"), a);
  assert.equal(solver.get("missing"), undefined);
  assert.equal(solver.validate(), true);
  assert.deepEqual(solver.ids(), ["a", "b", "c"]);
  assert.throws(() => solver.add("a", a), RangeError);
  assert.throws(() => solver.add("", a), TypeError);
  assert.throws(() => solver.quadtree("missing"), RangeError);

  assert.equal(solver.quadtree("a").toBinaryImage().equals(a), true);
  assert.equal(solver.quadtree("a"), solver.quadtree("a"));
  assert.equal(solver.linearQuadtree("a").toBinaryImage().equals(a), true);
  assert.equal(solver.runLength("a").toBinaryImage().equals(a), true);
  assert.deepEqual(solver.moments("a"), a.moments());
  assert.deepEqual(solver.boundingBox("a"), a.boundingBox());
  assert.equal(solver.union("a", "b").equals(a.or(b)), true);
  assert.equal(solver.intersection("a", "b").equals(a.and(b)), true);
  assert.equal(solver.xor("a", "b").equals(a.xor(b)), true);
  assert.equal(solver.difference("a", "b").equals(a.difference(b)), true);
  assert.equal(solver.complement("a").equals(a.not()), true);
  assert.equal(solver.translate("a", 2, -1).equals(a.translate(2, -1)), true);
  assert.equal(solver.rotate90("a").equals(a.rotate90()), true);
  assert.equal(solver.rotate180("a").equals(a.rotate180()), true);
  assert.equal(solver.rotate270("a").equals(a.rotate270()), true);
  assert.equal(solver.flipHorizontal("a").equals(a.flipHorizontal()), true);
  assert.equal(solver.flipVertical("a").equals(a.flipVertical()), true);
  assert.equal(solver.crop("a", 2, 3, 5, 4).equals(a.crop(2, 3, 5, 4)), true);
  assert.equal(solver.erode("a", { w: 3, h: 3 }).equals(a.erode({ w: 3, h: 3 })), true);
  assert.equal(solver.dilate("a", { w: 3, h: 3 }).equals(a.dilate({ w: 3, h: 3 })), true);
  assert.equal(solver.opening("a", { w: 3, h: 3 }).equals(a.opening({ w: 3, h: 3 })), true);
  assert.equal(solver.closing("a", { w: 3, h: 3 }).equals(a.closing({ w: 3, h: 3 })), true);
  assert.deepEqual(solver.distanceTransform("a")[0], a.distanceTransform()[0]);
  assert.deepEqual(solver.distanceTransformFlat("a"), a.distanceTransformFlat());
  assert.equal(solver.floodFill("a", 0, 0, { value: 1 }).equals(a.floodFill(0, 0, { value: 1 })), true);
  assert.equal(solver.floodFill("a", [0, 0], { value: 1 }).equals(a.floodFill([0, 0], { value: 1 })), true);
  assert.equal(solver.floodFillReport("a", 0, 0).image.equals(a.floodFill(0, 0)), true);
  assert.equal(solver.connectedComponents("a").equals(a.connectedComponents()), true);
  assert.equal(solver.tiles("a").length, 3 * 3);
  assert.equal(solver.tiles("a", { order: "row-major" })[0]?.col, 0);
  assert.equal(solver.tileImages("a").length, 3 * 3);
  assert.equal(solver.validate(), true);

  a.set(0, 0, !a.get(0, 0));
  assert.equal(solver.quadtree("a").toBinaryImage().equals(a), true);
  assert.equal(solver.linearQuadtree("a").toBinaryImage().equals(a), true);
  assert.equal(solver.runLength("a").toBinaryImage().equals(a), true);
  assert.equal(solver.connectedComponents("a").equals(a.connectedComponents()), true);
  assert.equal(solver.validate(), true);
  a.set(1, 0, !a.get(1, 0));
  assert.equal(solver.validate(), true);

  const replacement = new BinaryImage(3, 2, [1, 0, 1, 0, 1, 0]);
  assert.equal(solver.set("c", replacement), replacement);
  assert.equal(solver.get("c"), replacement);
  assert.equal(solver.validate(), true);

  const serialized = solver.serialize();
  const restored = ImageSolver.deserialize(serialized);
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.ids(), solver.ids());
  for (const id of solver.ids()) {
    assert.equal(restored.get(id)?.equals(solver.get(id) as BinaryImage), true);
  }
  assert.equal(restored.tileOrder, "morton");
  assert.equal(restored.tileWidth, 6);
  assert.equal(restored.tileHeight, 4);
  const snapshot = solver.toArray();
  assert.equal(snapshot.length, 3);
  let iterated = 0;
  for (const entry of solver) {
    assert.ok(entry.id.length > 0);
    iterated++;
  }
  assert.equal(iterated, 3);
  assert.equal(solver.delete("b"), true);
  assert.equal(solver.delete("b"), false);
  assert.equal(solver.size, 2);
  assert.equal(solver.remove("a"), true);
  assert.equal(solver.size, 1);
  solver.clear();
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.validate(), true);
});
