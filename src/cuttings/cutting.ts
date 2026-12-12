import {
  resolveRandomSource,
  SeededRandom,
} from "../core/index.ts";
import type { Point, RandomSource } from "../core/index.ts";
import {
  analyzeCell,
  assertDimension,
  boundsIntersect,
  boundsOfPoints,
  centroid,
  determinant3,
  dot,
  expandBounds,
  measureOfSimplex,
  pointInSimplex,
  pointInSimplexInterior,
  readHyperplane,
  readPoint,
  simplexBounds,
  simplexContainingBounds,
  simplexMeasure,
  splitSimplex,
} from "./geometry.ts";
import type { Bounds, Vector } from "./geometry.ts";
import type { Cell, Cutting, CuttingOptions, Hyperplane } from "./types.ts";

export interface InternalCell {
  vertices: Vector[];
  crossing: number[];
  above: number[];
  below: number[];
  boundary: number[];
}

export interface CuttingData {
  cells: InternalCell[];
  region: Vector[];
  bounds: Bounds;
}

const DEFAULT_SEED = 0x37c0771;
const MIN_HALF_EXTENT = 64;
const MAX_BUILD_STEPS = 1_000_000;

function solve3(
  a: readonly number[],
  b: readonly number[],
  c: readonly number[],
  d: readonly number[],
): Vector | undefined {
  const determinant = determinant3(a, b, c);
  const scaleValue = Math.max(1, ...a.map(Math.abs), ...b.map(Math.abs), ...c.map(Math.abs));
  if (Math.abs(determinant) <= Number.EPSILON * scaleValue * scaleValue * scaleValue * 64) {
    return undefined;
  }
  const x = determinant3(d, b, c) / determinant;
  const y = determinant3(a, d, c) / determinant;
  const z = determinant3(a, b, d) / determinant;
  return [x, y, z];
}

function intersectionPoint(
  first: Hyperplane,
  second: Hyperplane,
): Vector | undefined {
  const determinant =
    first.normal[0] * second.normal[1] - first.normal[1] * second.normal[0];
  const scaleValue = Math.max(
    1,
    Math.abs(first.normal[0]),
    Math.abs(first.normal[1]),
    Math.abs(second.normal[0]),
    Math.abs(second.normal[1]),
  );
  if (Math.abs(determinant) <= Number.EPSILON * scaleValue * scaleValue * 64) {
    return undefined;
  }
  return [
    (first.offset * second.normal[1] - first.normal[1] * second.offset) /
      determinant,
    (first.normal[0] * second.offset - first.offset * second.normal[0]) /
      determinant,
  ];
}

function interestingPoints(
  hyperplanes: readonly Hyperplane[],
  dimensions: number,
): Vector[] {
  const points: Vector[] = [new Array(dimensions).fill(0)];
  for (const hyperplane of hyperplanes) {
    const squared = dot(hyperplane.normal, hyperplane.normal);
    const factor = hyperplane.offset / squared;
    points.push(hyperplane.normal.map((value) => value * factor));
  }
  if (dimensions === 2) {
    for (let i = 0; i < hyperplanes.length; i++) {
      for (let j = i + 1; j < hyperplanes.length; j++) {
        const point = intersectionPoint(hyperplanes[i], hyperplanes[j]);
        if (point !== undefined) {
          points.push(point);
        }
      }
    }
  } else {
    for (let i = 0; i < hyperplanes.length; i++) {
      for (let j = i + 1; j < hyperplanes.length; j++) {
        for (let k = j + 1; k < hyperplanes.length; k++) {
          const point = solve3(
            hyperplanes[i].normal,
            hyperplanes[j].normal,
            hyperplanes[k].normal,
            [hyperplanes[i].offset, hyperplanes[j].offset, hyperplanes[k].offset],
          );
          if (point !== undefined) {
            points.push(point);
          }
        }
      }
    }
  }
  return points;
}

/** Bounding simplex large enough to contain every finite arrangement landmark. */
export function buildRegion(
  hyperplanes: readonly Hyperplane[],
  dimensions: number,
): Vector[] {
  const points = interestingPoints(hyperplanes, dimensions);
  let bounds = boundsOfPoints(points);
  let span = 0;
  let magnitude = 0;
  for (let axis = 0; axis < dimensions; axis++) {
    span = Math.max(span, bounds.max[axis] - bounds.min[axis]);
    magnitude = Math.max(magnitude, Math.abs(bounds.min[axis]), Math.abs(bounds.max[axis]));
  }
  bounds = expandBounds(bounds, Math.max(1, span * 0.25, magnitude * 0.25));
  for (let axis = 0; axis < dimensions; axis++) {
    bounds.min[axis] = Math.min(bounds.min[axis], -MIN_HALF_EXTENT);
    bounds.max[axis] = Math.max(bounds.max[axis], MIN_HALF_EXTENT);
  }
  return simplexContainingBounds(bounds);
}

/** A bounding simplex for an explicitly supplied axis-aligned box. */
export function regionForBounds(bounds: Bounds): Vector[] {
  return simplexContainingBounds(expandBounds(bounds, Math.max(1, ...bounds.min.map(Math.abs), ...bounds.max.map(Math.abs)) * 1e-9));
}

function shuffle<T>(values: readonly T[], rng: RandomSource): T[] {
  const result = [...values];
  for (let index = result.length - 1; index > 0; index--) {
    const chosen = Math.floor(rng.next() * (index + 1));
    const temporary = result[index];
    result[index] = result[chosen];
    result[chosen] = temporary;
  }
  return result;
}

function choose<T>(values: readonly T[], rng: RandomSource): T {
  return values[Math.floor(rng.next() * values.length)] as T;
}

function analyze(
  vertices: readonly Vector[],
  hyperplanes: readonly Hyperplane[],
  indices: readonly number[],
): InternalCell {
  const analysis = analyzeCell(vertices, hyperplanes, indices);
  return {
    vertices: vertices as Vector[],
    crossing: analysis.crossing,
    above: analysis.above,
    below: analysis.below,
    boundary: analysis.boundary,
  };
}

/**
 * Shared construction used by the public cutting and the arrangement
 * hierarchy. `indices` selects the hyperplanes the cutting is built for.
 */
export function buildCuttingData(
  hyperplanes: readonly Hyperplane[],
  indices: readonly number[],
  r: number,
  dimensions: number,
  region: readonly Vector[],
  rng: RandomSource,
): CuttingData {
  const count = indices.length;
  const limit = Math.floor(count / r);
  const sampleSize = Math.max(1, 2 * r);
  const initialSample = shuffle(indices, rng).slice(
    0,
    Math.min(count, sampleSize),
  );
  const stack: { cell: InternalCell; sample: number[] }[] = [
    { cell: analyze(region, hyperplanes, indices), sample: initialSample },
  ];
  const cells: InternalCell[] = [];
  let steps = 0;

  while (stack.length > 0) {
    if (++steps > MAX_BUILD_STEPS) {
      throw new RangeError("cutting construction exceeded its cell budget");
    }
    const item = stack.pop() as { cell: InternalCell; sample: number[] };
    const cell = item.cell;
    if (cell.crossing.length <= limit) {
      cells.push(cell);
      continue;
    }
    const crossingSet = new Set(cell.crossing);
    let sample = item.sample.filter((index) => crossingSet.has(index));
    if (sample.length === 0) {
      sample = shuffle(cell.crossing, rng).slice(
        0,
        Math.min(cell.crossing.length, sampleSize),
      );
    }
    const preferred = choose(sample, rng);
    const candidates = [
      preferred,
      ...sample.filter((index) => index !== preferred),
      ...cell.crossing.filter((index) => !sample.includes(index)),
    ];
    let chosen = -1;
    let parts: Vector[][] = [];
    for (const candidate of candidates) {
      const attempt = splitSimplex(
        cell.vertices,
        hyperplanes[candidate],
        dimensions,
      );
      if (attempt.length > 0) {
        chosen = candidate;
        parts = attempt;
        break;
      }
    }
    if (chosen < 0) {
      cells.push(cell);
      continue;
    }
    for (const part of parts) {
      const child = analyze(part, hyperplanes, indices);
      const childCrossing = new Set(child.crossing);
      stack.push({
        cell: child,
        sample: sample.filter((index) => childCrossing.has(index)),
      });
    }
  }

  return {
    cells,
    region: region as Vector[],
    bounds: simplexBounds(region),
  };
}

function normalizeOptions(
  hyperplanes: readonly Hyperplane[],
  options?: CuttingOptions,
): { dimensions: number; rng: RandomSource } {
  const dimensions = options?.dimensions ?? hyperplanes[0]?.normal.length ?? 2;
  assertDimension(dimensions);
  for (const hyperplane of hyperplanes) {
    readHyperplane(hyperplane, dimensions);
  }
  const rng =
    options?.rng === undefined
      ? new SeededRandom(DEFAULT_SEED)
      : resolveRandomSource(options.rng);
  return { dimensions, rng };
}

class SimplexCutting implements Cutting {
  readonly dimensions: number;
  readonly r: number;
  readonly cells: Cell[];
  readonly boundingSimplex: Point[];
  readonly bounds: { readonly min: Point; readonly max: Point };
  readonly region: Vector[];
  private readonly hyperplanes: readonly Hyperplane[];

  constructor(
    hyperplanes: readonly Hyperplane[],
    r: number,
    dimensions: number,
    region: readonly Vector[],
    cells: readonly InternalCell[],
  ) {
    this.hyperplanes = hyperplanes.map((hyperplane) => ({
      normal: [...hyperplane.normal],
      offset: hyperplane.offset,
    }));
    this.dimensions = dimensions;
    this.r = r;
    this.region = region.map((vertex) => [...vertex]);
    this.boundingSimplex = this.region.map((vertex) => [...vertex]);
    const bounds = simplexBounds(this.region);
    this.bounds = { min: [...bounds.min], max: [...bounds.max] };
    this.cells = cells.map((cell) => ({
      vertices: cell.vertices.map((vertex) => [...vertex]),
      crossing: [...cell.crossing],
      below: cell.below.length,
    }));
  }

  locate(point: Point): Cell {
    const target = readPoint(point, this.dimensions);
    for (const cell of this.cells) {
      if (pointInSimplex(target, cell.vertices, this.dimensions)) {
        return cell;
      }
    }
    throw new RangeError("point lies outside the cutting region");
  }

  validate(): true | string {
    if (this.cells.length === 0) {
      return "cutting has no cells";
    }
    if (!Number.isInteger(this.r) || this.r < 1) {
      return "r must be a positive integer";
    }
    const hyperplaneCount = this.hyperplanes.length;
    const tolerance = Number.EPSILON * 4096;
    let totalMeasure = 0;
    for (let index = 0; index < this.cells.length; index++) {
      const cell = this.cells[index];
      if (cell.vertices.length !== this.dimensions + 1) {
        return `cell ${index} does not have ${this.dimensions + 1} vertices`;
      }
      const vertices: Vector[] = [];
      for (const vertex of cell.vertices) {
        try {
          vertices.push(readPoint(vertex, this.dimensions));
        } catch (error) {
          return `cell ${index} has an invalid vertex: ${
            error instanceof Error ? error.message : String(error)
          }`;
        }
      }
      const measure = simplexMeasure(vertices, this.dimensions);
      if (!(measure > 0)) {
        return `cell ${index} is degenerate`;
      }
      for (const vertex of vertices) {
        if (!pointInSimplex(vertex, this.region, this.dimensions)) {
          return `cell ${index} leaves the bounding simplex`;
        }
      }
      totalMeasure += measure;
      const analysis = analyzeCell(vertices, this.hyperplanes, this.hyperplanes.map((_, i) => i));
      const stored = [...cell.crossing].sort((a, b) => a - b);
      if (stored.length !== analysis.crossing.length) {
        return `cell ${index} crossing count is stale`;
      }
      for (let position = 0; position < stored.length; position++) {
        if (stored[position] !== analysis.crossing[position]) {
          return `cell ${index} crossing list is stale`;
        }
      }
      if (stored.length * this.r > hyperplaneCount) {
        return `cell ${index} exceeds the n/r crossing bound`;
      }
      if (cell.below !== analysis.below.length) {
        return `cell ${index} below count is stale`;
      }
    }
    const regionMeasure = measureOfSimplex(this.region, this.dimensions);
    if (
      Math.abs(totalMeasure - regionMeasure) >
      Math.max(tolerance, regionMeasure * 1e-7)
    ) {
      return "cells do not cover the bounding simplex exactly";
    }
    for (let i = 0; i < this.cells.length; i++) {
      const first = this.cells[i];
      const firstBounds = simplexBounds(first.vertices);
      const firstCentroid = centroid(first.vertices);
      for (let j = i + 1; j < this.cells.length; j++) {
        const second = this.cells[j];
        if (!boundsIntersect(firstBounds, simplexBounds(second.vertices), tolerance)) {
          continue;
        }
        if (
          pointInSimplexInterior(firstCentroid, second.vertices, this.dimensions) ||
          pointInSimplexInterior(centroid(second.vertices), first.vertices, this.dimensions)
        ) {
          return `cells ${i} and ${j} overlap`;
        }
      }
    }
    const regionBounds = simplexBounds(this.region);
    const samplesPerAxis = this.dimensions === 2 ? 7 : 5;
    for (let ix = 0; ix <= samplesPerAxis; ix++) {
      for (let iy = 0; iy <= samplesPerAxis; iy++) {
        const sample: Vector = [];
        sample.push(
          regionBounds.min[0] +
            ((regionBounds.max[0] - regionBounds.min[0]) * ix) / samplesPerAxis,
        );
        sample.push(
          regionBounds.min[1] +
            ((regionBounds.max[1] - regionBounds.min[1]) * iy) / samplesPerAxis,
        );
        if (this.dimensions === 3) {
          for (let iz = 0; iz <= samplesPerAxis; iz += 2) {
            const point = [
              sample[0],
              sample[1],
              regionBounds.min[2] +
                ((regionBounds.max[2] - regionBounds.min[2]) * iz) / samplesPerAxis,
            ];
            if (
              pointInSimplex(point, this.region, this.dimensions) &&
              !this.cells.some((cell) =>
                pointInSimplex(point, cell.vertices, this.dimensions))
            ) {
              return "cells leave a gap in the bounding simplex";
            }
          }
        } else if (
          pointInSimplex(sample, this.region, this.dimensions) &&
          !this.cells.some((cell) =>
            pointInSimplex(sample, cell.vertices, this.dimensions))
        ) {
          return "cells leave a gap in the bounding simplex";
        }
      }
    }
    return true;
  }
}

export function buildCutting(
  hyperplanes: readonly Hyperplane[],
  r: number,
  options?: CuttingOptions,
): Cutting {
  if (!Number.isInteger(r) || r < 1) {
    throw new RangeError("r must be a positive integer");
  }
  const normalized = normalizeOptions(hyperplanes, options);
  const hyperplanesCopy = hyperplanes.map((hyperplane) => ({
    normal: [...hyperplane.normal],
    offset: hyperplane.offset,
  }));
  const region = buildRegion(hyperplanesCopy, normalized.dimensions);
  const indices = hyperplanesCopy.map((_, index) => index);
  const data = buildCuttingData(
    hyperplanesCopy,
    indices,
    r,
    normalized.dimensions,
    region,
    normalized.rng,
  );
  return new SimplexCutting(
    hyperplanesCopy,
    r,
    normalized.dimensions,
    region,
    data.cells,
  );
}
