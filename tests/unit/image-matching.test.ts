import test from "node:test";
import assert from "node:assert/strict";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  KeypointSet,
  Raster,
  SeparableKernel,
} from "../../src/vision/index.ts";
import {
  ImageMatcher,
  compareSignatures,
  extractImageSignature,
  rankSignatures,
} from "../../src/applications/image-matching/index.ts";
import type { ImageSignature } from "../../src/applications/image-matching/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function makeTexture(width: number, height: number, seed: number): Raster {
  const random = seeded(seed);
  const blobs: Array<{ x: number; y: number; s: number; a: number }> = [];
  for (let index = 0; index < 36; index++) {
    blobs.push({
      x: random() * width,
      y: random() * height,
      s: 2 + random() * 5,
      a: random() * 2 - 1,
    });
  }
  const data = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let value = 0;
      for (const blob of blobs) {
        const dx = x - blob.x;
        const dy = y - blob.y;
        value +=
          blob.a * Math.exp(-(dx * dx + dy * dy) / (2 * blob.s * blob.s));
      }
      data[y * width + x] = value * 100 + 128;
    }
  }
  return SeparableKernel.gaussian(1.2).apply(
    Raster.from(width, height, data, { type: "float32" }),
    { border: "reflect101", type: "float32" },
  );
}

function unitVector(
  random: () => number,
  dimensions: number,
): number[] {
  const values: number[] = [];
  let norm = 0;
  for (let index = 0; index < dimensions; index++) {
    const value = random() * 2 - 1;
    values.push(value);
    norm += value * value;
  }
  norm = Math.sqrt(norm) || 1;
  return values.map((value) => value / norm);
}

function makeFloatSignature(
  id: string,
  points: Array<{ x: number; y: number; scale: number; orientation: number }>,
  descriptors: number[][],
  width = 800,
  height = 600,
): ImageSignature {
  const keypoints = new KeypointSet({ capacity: points.length });
  for (const point of points) {
    keypoints.push({
      x: point.x,
      y: point.y,
      scale: point.scale,
      orientation: point.orientation,
      response: 1,
      octave: 0,
      layer: 0,
    });
  }
  const matrix = new DescriptorMatrix(descriptors[0]?.length ?? 8, {
    capacity: descriptors.length,
  });
  for (const row of descriptors) {
    matrix.push(row);
  }
  return {
    id,
    width,
    height,
    kind: "rootsift",
    keypoints,
    descriptors: matrix,
  };
}

function makeBinarySignature(
  id: string,
  seed: number,
  count: number,
): ImageSignature {
  const random = seeded(seed);
  const keypoints = new KeypointSet({ capacity: count });
  const descriptors = new BinaryDescriptorSet(64, { capacity: count });
  for (let index = 0; index < count; index++) {
    keypoints.push({
      x: 10 + index * 7,
      y: 20 + ((index * 13) % 90),
      scale: 2,
      orientation: 0.1,
      response: 1,
      octave: 0,
      layer: 0,
    });
    descriptors.push(
      new Uint32Array([
        (random() * 0xffff_ffff) >>> 0,
        (random() * 0xffff_ffff) >>> 0,
      ]),
    );
  }
  return {
    id,
    width: 160,
    height: 140,
    kind: "orb",
    keypoints,
    descriptors,
  };
}

function makeEmptySignature(id: string): ImageSignature {
  return {
    id,
    width: 64,
    height: 48,
    kind: "rootsift",
    keypoints: new KeypointSet(),
    descriptors: new DescriptorMatrix(8),
  };
}

function syntheticPair(options: {
  count?: number;
  outliers?: number;
  perspective?: boolean;
  seed?: number;
  noisy?: boolean;
}): { query: ImageSignature; target: ImageSignature } {
  const count = options.count ?? 30;
  const outliers = options.outliers ?? 0;
  const random = seeded(options.seed ?? 5);
  const dimensions = 24;
  const points: Array<{
    x: number;
    y: number;
    scale: number;
    orientation: number;
  }> = [];
  for (let index = 0; index < count; index++) {
    points.push({
      x: 50 + random() * 180,
      y: 40 + random() * 140,
      scale: 2,
      orientation: 0.2,
    });
  }
  const descriptors = points.map(() => unitVector(random, dimensions));
  const theta = 0.25;
  const scale = 1.1;
  const tx = 15;
  const ty = -8;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const map = (x: number, y: number): [number, number] => {
    if (options.perspective) {
      const w = 1 + 0.0008 * x + 0.0004 * y;
      return [
        (scale * (c * x - s * y) + tx) / w,
        (scale * (s * x + c * y) + ty) / w,
      ];
    }
    return [
      scale * (c * x - s * y) + tx,
      scale * (s * x + c * y) + ty,
    ];
  };
  const targetPoints: typeof points = [];
  const targetDescriptors: number[][] = [];
  for (let index = 0; index < outliers; index++) {
    targetPoints.push({
      x: 20 + random() * 400,
      y: 20 + random() * 300,
      scale: 2,
      orientation: random() * 6 - 3,
    });
    targetDescriptors.push(unitVector(random, dimensions));
  }
  for (let index = outliers; index < count; index++) {
    const point = points[index]!;
    const [x, y] = map(point.x, point.y);
    targetPoints.push({
      ...point,
      x,
      y,
      scale: point.scale * scale,
      orientation: point.orientation + theta,
    });
    const source = descriptors[index]!;
    if (options.noisy) {
      const noise = unitVector(random, dimensions);
      const mixed = source.map((value, i) => value + 0.02 * noise[i]!);
      const norm = Math.hypot(...mixed) || 1;
      targetDescriptors.push(mixed.map((value) => value / norm));
    } else {
      targetDescriptors.push(source.slice());
    }
  }
  return {
    query: makeFloatSignature(
      "query",
      points,
      descriptors,
      600,
      500,
    ),
    target: makeFloatSignature(
      "target",
      targetPoints,
      targetDescriptors,
      600,
      500,
    ),
  };
}

test("extractImageSignature preprocesses, describes, and is deterministic", () => {
  const image = makeTexture(96, 64, 7);
  const snapshot = image.clone();
  const first = extractImageSignature(image, {
    id: "first",
    maxKeypoints: 80,
    contrastThreshold: 0.01,
    kind: "rootsift",
    seed: 3,
  });
  const second = extractImageSignature(image, {
    id: "first",
    maxKeypoints: 80,
    contrastThreshold: 0.01,
    kind: "rootsift",
    seed: 3,
  });
  assert.equal(first.id, "first");
  assert.equal(first.width, 96);
  assert.equal(first.height, 64);
  assert.equal(first.kind, "rootsift");
  assert.ok(first.keypoints.size <= 80);
  assert.equal(first.keypoints.size, first.descriptors.size);
  assert.ok(first.descriptors instanceof DescriptorMatrix);
  assert.equal(first.descriptors.dimensions, 128);
  assert.equal(first.keypoints.serialize(), second.keypoints.serialize());
  assert.equal(first.descriptors.serialize(), second.descriptors.serialize());
  assert.equal(image.serialize(), snapshot.serialize());

  const resized = extractImageSignature(image, {
    maxDimension: 48,
    seed: 1,
  });
  assert.equal(resized.width, 48);
  assert.equal(resized.height, 32);

  const blank = extractImageSignature(
    Raster.from(32, 24, new Float32Array(32 * 24), { type: "float32" }),
    { id: "blank" },
  );
  assert.equal(blank.keypoints.size, 0);
  assert.equal(blank.descriptors.size, 0);
  const blankMatch = compareSignatures(blank, blank, { threshold: 2 });
  assert.equal(blankMatch.verified, false);
  assert.equal(blankMatch.score.quality, 0);
  assert.equal(blankMatch.score.matches, 0);

  const orb = extractImageSignature(image, { kind: "orb", seed: 2 });
  assert.ok(orb.descriptors instanceof BinaryDescriptorSet);
  assert.equal(orb.descriptors.bits, 256);
  assert.equal(orb.keypoints.size, orb.descriptors.size);
});

test("compareSignatures applies ratio, mutual, consistency, and score formula", () => {
  const { query, target } = syntheticPair({ count: 20 });
  const match = compareSignatures(query, target, {
    method: "similarity",
    threshold: 2,
    minInliers: 8,
    index: "linear",
  });
  assert.equal(match.id, "target");
  assert.equal(match.verified, true);
  assert.equal(match.model, "similarity");
  assert.ok(match.transform instanceof Float64Array);
  assert.equal(match.transform!.length, 9);
  assert.equal(match.score.matches, 20);
  assert.equal(match.score.mutualMatches, 20);
  assert.equal(match.score.ratioMatches, 20);
  assert.equal(match.score.inliers, 20);
  assert.equal(match.score.inlierRatio, 1);
  assert.equal(match.score.coverage, 1);
  assert.ok(match.score.residualRms < 1e-3);
  assert.ok(match.score.quality > 0 && match.score.quality <= 1);
  assert.equal(match.inlierPairs?.query.length, 20);
  assert.equal(match.inlierPairs?.target.length, 20);

  const noCross = compareSignatures(query, target, {
    method: "none",
    crossCheck: false,
    minInliers: 1,
    minInlierRatio: 0,
    index: "linear",
  });
  assert.equal(noCross.verified, true);
  assert.equal(noCross.transform, undefined);
  assert.equal(noCross.model, undefined);
  assert.equal(noCross.score.residualRms, 0);
  assert.equal(noCross.score.matches, 20);
  assert.equal(noCross.score.mutualMatches, 20);

  const uniformPoints = Array.from({ length: 5 }, (_, index) => ({
    x: 20 + index * 20,
    y: 30 + index * 10,
    scale: 2,
    orientation: 0.1,
  }));
  const uniformDescriptors = Array.from({ length: 5 }, (_, index) =>
    Array.from({ length: 8 }, (_, dimension) =>
      dimension === index ? 1 : 0,
    ),
  );
  const uniform = makeFloatSignature(
    "uniform",
    uniformPoints,
    uniformDescriptors,
  );
  const skewedTarget = makeFloatSignature(
    "uniform-target",
    uniformPoints.map((point, index) =>
      index === 4
        ? { ...point, scale: 5, orientation: 1.2 }
        : point,
    ),
    uniformDescriptors,
  );
  const inconsistent = compareSignatures(uniform, skewedTarget, {
    method: "none",
    consistent: true,
    maxAngleDelta: 0.1,
    maxScaleRatio: 1.5,
    minInliers: 1,
    minInlierRatio: 0,
    index: "linear",
  });
  assert.equal(inconsistent.score.ratioMatches, 5);
  assert.equal(inconsistent.score.mutualMatches, 5);
  assert.equal(inconsistent.score.matches, 4);
});

test("homography, similarity, and Hough verification recover planted transforms", () => {
  const { query, target } = syntheticPair({ count: 32, outliers: 8, noisy: true });
  const similarity = compareSignatures(query, target, {
    method: "similarity",
    threshold: 2,
    minInliers: 8,
    index: "linear",
  });
  const hough = compareSignatures(query, target, {
    method: "hough",
    threshold: 2,
    minInliers: 8,
    index: "linear",
    houghBins: [32, 32, 16, 18],
  });
  assert.equal(similarity.verified, true);
  assert.equal(hough.verified, true);
  assert.equal(similarity.score.inliers, 24);
  assert.equal(hough.score.inliers, 24);
  assert.equal(hough.model, "similarity");
  assert.ok(similarity.transform && hough.transform);
  for (let index = 0; index < 9; index++) {
    assert.ok(
      Math.abs(
        (similarity.transform![index] as number) -
          (hough.transform![index] as number),
      ) < 1e-2,
    );
  }

  const perspective = syntheticPair({ count: 24, perspective: true });
  const homography = compareSignatures(perspective.query, perspective.target, {
    method: "homography",
    threshold: 1,
    minInliers: 8,
    index: "linear",
  });
  assert.equal(homography.verified, true);
  assert.equal(homography.model, "homography");
  assert.equal(homography.score.inliers, 24);
  assert.ok(homography.score.residualRms < 1e-3);

  const degenerate = makeFloatSignature(
    "line",
    [0, 1, 2, 3].map((i) => ({
      x: 10 + i * 20,
      y: 10 + i * 20,
      scale: 2,
      orientation: 0,
    })),
    [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
  );
  const degenerateMatch = compareSignatures(degenerate, degenerate, {
    method: "homography",
    minInliers: 1,
    index: "linear",
  });
  assert.equal(degenerateMatch.verified, false);
  assert.equal(degenerateMatch.score.quality, 0);
});

test("rankSignatures ranks deterministically with tie breaks and topK rules", () => {
  const random = seeded(11);
  const count = 6;
  const points = Array.from({ length: count }, (_, index) => ({
    x: 20 + index * 25,
    y: 25 + ((index * 17) % 60),
    scale: 2,
    orientation: 0.1,
  }));
  const descriptors = points.map(() => unitVector(random, 8));
  const query = makeFloatSignature("query", points, descriptors);
  const library: ImageSignature[] = [
    makeFloatSignature("d", points, descriptors),
    makeFloatSignature("b", points, descriptors),
    makeFloatSignature("a", points, descriptors),
    makeFloatSignature("c", points, descriptors),
  ];
  const ranked = rankSignatures(query, library, {
    topK: 2,
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    index: "linear",
  });
  assert.deepEqual(
    ranked.matches.map((match) => match.id),
    ["a", "b"],
  );
  assert.equal(ranked.stats.candidatesEvaluated, 4);
  assert.equal(ranked.stats.retrieval, "exhaustive");
  assert.equal(ranked.stats.queryKeypoints, count);

  assert.deepEqual(
    rankSignatures(query, library, {
      topK: 0,
      method: "none",
      index: "linear",
    }).matches,
    [],
  );

  const unrelated = makeFloatSignature(
    "unrelated",
    points,
    points.map(() => unitVector(seeded(99), 8)),
  );
  const partial = rankSignatures(query, [...library, unrelated], {
    topK: 1,
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    index: "linear",
  });
  assert.equal(partial.matches.length, 1);
  assert.equal(partial.matches[0]!.verified, true);

  const full = rankSignatures(query, [...library, unrelated], {
    topK: 10,
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    index: "linear",
  });
  assert.equal(full.matches.length, 5);
  assert.equal(full.matches[0]!.id, "a");
  assert.equal(full.matches[4]!.id, "unrelated");
  assert.equal(full.matches[4]!.verified, false);

  const filtered = rankSignatures(query, library, {
    topK: 4,
    minQuality: 0.9,
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    index: "linear",
  });
  assert.equal(filtered.matches.length, 0);
});

test("ImageMatcher retrieves with a vocabulary, validates, and round-trips", () => {
  const random = seeded(3);
  const queryPoints = Array.from({ length: 12 }, (_, index) => ({
    x: 10 + index * 5,
    y: 10 + ((index * 7) % 40),
    scale: 2,
    orientation: 0.1,
  }));
  const queryDescriptors = queryPoints.map(() => unitVector(random, 8));
  const query = makeFloatSignature("query", queryPoints, queryDescriptors);
  const matcher = new ImageMatcher({
    seed: 4,
    vocabulary: { branching: 2, depth: 2, iterations: 2, sample: 100 },
  });
  matcher.addSignature(query);
  for (let index = 0; index < 6; index++) {
    matcher.addSignature(
      makeFloatSignature(
        `img-${index}`,
        queryPoints,
        queryPoints.map(() => unitVector(seeded(50 + index), 8)),
      ),
    );
  }
  matcher.addSignature(makeEmptySignature("empty"));
  assert.equal(matcher.size, 8);
  assert.equal(matcher.validate(), true);
  assert.equal(matcher.hasImage("query"), true);
  assert.ok(matcher.signature("query"));

  const vocabularyResult = matcher.matchById("query", {
    candidates: 3,
    retrieval: "vocabulary",
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    topK: 3,
    index: "linear",
  });
  assert.equal(vocabularyResult.stats.retrieval, "vocabulary");
  assert.equal(vocabularyResult.stats.candidatesEvaluated, 3);
  assert.equal(matcher.validate(), true);

  const exhaustive = matcher.matchById("query", {
    retrieval: "exhaustive",
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    topK: 10,
    index: "linear",
  });
  assert.equal(exhaustive.stats.retrieval, "exhaustive");
  assert.equal(exhaustive.stats.candidatesEvaluated, 7);

  const compared = matcher.compare("query", "query", {
    method: "similarity",
    minInliers: 1,
    index: "linear",
  });
  assert.equal(compared.id, "query");
  assert.equal(compared.verified, true);

  const blankImage = Raster.from(
    48,
    36,
    new Float32Array(48 * 36),
    { type: "float32" },
  );
  const imageMatcher = new ImageMatcher({ seed: 2 });
  imageMatcher.addImage("blank", blankImage);
  assert.equal(imageMatcher.validate(), true);
  const imageQuery = imageMatcher.match(blankImage, {
    method: "none",
    topK: 2,
    index: "linear",
  });
  assert.equal(imageQuery.stats.queryKeypoints, 0);
  assert.equal(imageQuery.stats.candidatesEvaluated, 1);
  assert.ok(imageQuery.stats.featureMs >= 0);

  assert.equal(matcher.removeImage("img-3"), true);
  assert.equal(matcher.removeImage("img-3"), false);
  assert.equal(matcher.validate(), true);
  matcher.rebuildVocabulary({ seed: 7 });
  assert.equal(matcher.validate(), true);

  const before = matcher.matchById("query", {
    candidates: 2,
    retrieval: "vocabulary",
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    topK: 2,
    index: "linear",
  });
  const roundTrip = ImageMatcher.deserialize(matcher.serialize());
  assert.equal(roundTrip.validate(), true);
  assert.equal(roundTrip.size, matcher.size);
  const after = roundTrip.matchById("query", {
    candidates: 2,
    retrieval: "vocabulary",
    method: "none",
    minInliers: 1,
    minInlierRatio: 0,
    topK: 2,
    index: "linear",
  });
  assert.deepEqual(
    after.matches.map((match) => match.id),
    before.matches.map((match) => match.id),
  );

  const binary = makeBinarySignature("bin", 12, 8);
  const binaryMatcher = new ImageMatcher();
  binaryMatcher.addSignature(binary);
  assert.equal(binaryMatcher.validate(), true);
  const binaryMatch = binaryMatcher.compare("bin", "bin", {
    index: "mih",
    method: "none",
  });
  assert.equal(binaryMatch.verified, true);
  assert.equal(binaryMatch.score.matches, 8);

  assert.throws(
    () => compareSignatures(query, binary),
    TypeError,
  );
  assert.throws(
    () => rankSignatures(query, [query], { topK: -1 }),
    RangeError,
  );
  assert.throws(
    () => rankSignatures(query, [query], { method: "bogus" as "none" }),
    TypeError,
  );
  assert.throws(
    () => rankSignatures(query, [query], { houghBins: [0, 1, 1, 1] }),
    RangeError,
  );
  assert.throws(
    () => extractImageSignature(blankImage, { maxDimension: 0 }),
    RangeError,
  );
  assert.throws(
    () => compareSignatures(query, query, { ratio: 0 }),
    RangeError,
  );
});
