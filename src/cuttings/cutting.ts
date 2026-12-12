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
import {
  classifyLine,
  pick,
  PlanarLines,
  planarRegionLines,
  polygonVertices,
  splitPolygon,
} from "./planar.ts";
import type { Polygon, VertexPair } from "./planar.ts";
import type { Cell, Cutting, CuttingOptions, Hyperplane } from "./types.ts";
import { orient2d, orient3d } from "./exact.ts";
import {
  buildDeterministicPlanarCells,
  buildDeterministicSpatialCells,
} from "./deterministic.ts";
import type { DeterministicStatistics } from "./deterministic.ts";

/** A cutting cell with the full classification of the hyperplanes it was analyzed against. */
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
const MAX_BUILD_STEPS = 1_000_000;

function solve3(
  a: readonly number[],
  b: readonly number[],
  c: readonly number[],
  d: readonly number[],
): Vector | undefined {
  const determinant = determinant3(a, b, c);
  let scaleValue = 0;
  for (const value of [...a, ...b, ...c]) {
    scaleValue = Math.max(scaleValue, Math.abs(value));
  }
  if (Math.abs(determinant) <= Number.EPSILON * scaleValue * scaleValue * scaleValue * 64) {
    return undefined;
  }
  const x = determinant3(d, b, c) / determinant;
  const y = determinant3(a, d, c) / determinant;
  const z = determinant3(a, b, d) / determinant;
  return [x, y, z];
}

/** Feet of perpendiculars from the origin plus every vertex of the 3D arrangement (O(n³)). */
function spatialLandmarks(hyperplanes: readonly Hyperplane[]): Vector[] {
  const points: Vector[] = [[0, 0, 0]];
  for (const hyperplane of hyperplanes) {
    const squared = dot(hyperplane.normal, hyperplane.normal);
    const factor = hyperplane.offset / squared;
    points.push(hyperplane.normal.map((value) => value * factor));
  }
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
  return points;
}

/**
 * Bounding tetrahedron containing every vertex of a 3D arrangement, padded by a margin
 * proportional to the landmarks' extent (scale-relative; no absolute minimum size).
 */
export function buildSpatialRegion(hyperplanes: readonly Hyperplane[]): Vector[] {
  const points = spatialLandmarks(hyperplanes);
  const bounds = boundsOfPoints(points);
  let extent = 0;
  for (let axis = 0; axis < 3; axis++) {
    extent = Math.max(extent, Math.abs(bounds.min[axis]), Math.abs(bounds.max[axis]));
  }
  return simplexContainingBounds(expandBounds(bounds, extent > 0 ? extent * 0.25 : 1));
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
 * Floating-point simplicial construction (used in 3D). A heavy cell is split by one of its
 * crossing hyperplanes, preferring a random sample of `2r` hyperplanes inherited from the parent,
 * and each piece is retriangulated, until every cell meets the `n/r` bound.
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
  const initialSample = shuffle(indices, rng).slice(0, Math.min(count, sampleSize));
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
      sample = shuffle(cell.crossing, rng).slice(0, Math.min(cell.crossing.length, sampleSize));
    }
    const preferred = pick(sample, rng);
    const sampleSet = new Set(sample);
    const candidates = [
      preferred,
      ...sample.filter((index) => index !== preferred),
      ...cell.crossing.filter((index) => !sampleSet.has(index)),
    ];
    let parts: Vector[][] = [];
    for (const candidate of candidates) {
      const attempt = splitSimplex(cell.vertices, hyperplanes[candidate], dimensions);
      if (attempt.length > 0) {
        parts = attempt;
        break;
      }
    }
    if (parts.length === 0) {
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

  return { cells, region: region as Vector[], bounds: simplexBounds(region) };
}

/** A triangle of a planar cutting with symbolic (exact) vertices. */
interface PlanarCell {
  pairs: VertexPair[];
  crossing: number[];
  below: number;
}

/** Exact classification of `candidates` against a cell given by symbolic vertices. */
function classifyCandidates(
  lines: PlanarLines,
  vertices: readonly VertexPair[],
  candidates: readonly number[],
): { crossing: number[]; below: number } {
  const crossing: number[] = [];
  let below = 0;
  for (const index of candidates) {
    const result = classifyLine(lines, vertices, index);
    if (result.crossing) {
      crossing.push(index);
    } else if (result.below) {
      below++;
    }
  }
  return { crossing, below };
}

/**
 * Exact planar construction. Convex polygons (symbolic vertices) are split by random crossing
 * lines until each is crossed by at most `n/r` lines; a child is classified only against its
 * parent's crossing lines, because a line that misses the parent misses the child on the same
 * side. Each final polygon is fanned into triangles, which inherit the bound.
 */
function buildPlanarCells(
  lines: PlanarLines,
  r: number,
  rng: RandomSource,
): PlanarCell[] {
  const count = lines.inputCount;
  const limit = Math.floor(count / r);
  const all = Array.from({ length: count }, (_, index) => index);
  const root = lines.regionLines;
  const rootClass = classifyCandidates(lines, polygonVertices(root), all);
  const stack: { polygon: Polygon; crossing: number[]; below: number }[] = [
    { polygon: root, crossing: rootClass.crossing, below: rootClass.below },
  ];
  const cells: PlanarCell[] = [];
  while (stack.length > 0) {
    const item = stack.pop() as { polygon: Polygon; crossing: number[]; below: number };
    if (item.crossing.length <= limit) {
      const vertices = polygonVertices(item.polygon);
      for (let index = 1; index + 1 < vertices.length; index++) {
        const triangle = [vertices[0], vertices[index], vertices[index + 1]];
        const result = classifyCandidates(lines, triangle, item.crossing);
        cells.push({ pairs: triangle, crossing: result.crossing, below: item.below + result.below });
      }
      continue;
    }
    const line = pick(item.crossing, rng);
    for (const polygon of splitPolygon(lines, item.polygon, line)) {
      const result = classifyCandidates(lines, polygonVertices(polygon), item.crossing);
      stack.push({ polygon, crossing: result.crossing, below: item.below + result.below });
    }
  }
  return cells;
}

function normalizeOptions(
  hyperplanes: readonly Hyperplane[],
  options?: CuttingOptions,
): { dimensions: number; rng: RandomSource; method: "random" | "deterministic" } {
  if (!Array.isArray(hyperplanes)) {
    throw new TypeError("hyperplanes must be an array");
  }
  const dimensions = options?.dimensions ?? hyperplanes[0]?.normal?.length ?? 2;
  assertDimension(dimensions);
  for (const hyperplane of hyperplanes) {
    readHyperplane(hyperplane, dimensions);
  }
  const method = options?.method ?? "random";
  if (method !== "random" && method !== "deterministic") {
    throw new RangeError('method must be "random" or "deterministic"');
  }
  const rng =
    options?.rng === undefined || method === "deterministic"
      ? new SeededRandom(DEFAULT_SEED)
      : resolveRandomSource(options.rng);
  return { dimensions, rng, method };
}

/**
 * Exact strict-interior test (orientation predicates on the given doubles). Used for overlap
 * detection, so slivers whose rounded barycentric coordinates are unreliable never produce a
 * false overlap.
 */
function exactlyInsideSimplex(
  point: readonly number[],
  vertices: readonly (readonly number[])[],
  dimensions: number,
): boolean {
  if (dimensions === 2) {
    const [a, b, c] = vertices;
    const orientation = orient2d(a, b, c);
    if (orientation === 0) {
      return false;
    }
    return (
      orient2d(a, b, point) === orientation &&
      orient2d(b, c, point) === orientation &&
      orient2d(c, a, point) === orientation
    );
  }
  const [a, b, c, d] = vertices;
  const orientation = orient3d(a, b, c, d);
  if (orientation === 0) {
    return false;
  }
  return (
    orient3d(point, b, c, d) === orientation &&
    orient3d(a, point, c, d) === orientation &&
    orient3d(a, b, point, d) === orientation &&
    orient3d(a, b, c, point) === orientation
  );
}

class SimplexCutting implements Cutting {
  /** Construction method. */
  readonly method: "random" | "deterministic";
  /** Work counters of the deterministic construction (undefined for random sampling). */
  readonly statistics: Readonly<DeterministicStatistics> | undefined;
  readonly dimensions: number;
  readonly r: number;
  readonly cells: Cell[];
  readonly boundingSimplex: Point[];
  readonly bounds: { readonly min: Point; readonly max: Point };
  readonly region: Vector[];
  private readonly hyperplanes: readonly Hyperplane[];
  /** Exact symbolic data for planar cuttings, parallel to `cells`. */
  private readonly planar: { lines: PlanarLines; cells: PlanarCell[] } | undefined;

  constructor(
    hyperplanes: readonly Hyperplane[],
    r: number,
    dimensions: number,
    region: readonly Vector[],
    cells: readonly Cell[],
    planar?: { lines: PlanarLines; cells: PlanarCell[] },
    statistics?: DeterministicStatistics,
  ) {
    this.method = statistics === undefined ? "random" : "deterministic";
    this.statistics = statistics;
    this.hyperplanes = hyperplanes;
    this.dimensions = dimensions;
    this.r = r;
    this.region = region.map((vertex) => [...vertex]);
    this.boundingSimplex = this.region.map((vertex) => [...vertex]);
    const bounds = simplexBounds(this.region);
    this.bounds = { min: [...bounds.min], max: [...bounds.max] };
    this.cells = cells as Cell[];
    this.planar = planar;
  }

  /**
   * True when `point` (a rounded centroid of `own`) proves that `own` and `other` overlap. Planar
   * cells are exact and only their reported vertices are rounded, so the scale-aware float test
   * is used. 3D cells are the floating-point simplices themselves: the witness must lie strictly
   * inside both simplices by exact orientation tests, so a sliver whose rounded centroid falls
   * outside it is never reported as overlapping its neighbour.
   */
  private overlapWitness(
    point: readonly number[],
    own: readonly (readonly number[])[],
    other: readonly (readonly number[])[],
  ): boolean {
    if (this.dimensions === 2) {
      return pointInSimplexInterior(point, other, 2);
    }
    return exactlyInsideSimplex(point, own, 3) && exactlyInsideSimplex(point, other, 3);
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
    const all = this.hyperplanes.map((_, index) => index);
    if (this.planar !== undefined && this.planar.cells.length !== this.cells.length) {
      return "cell list does not match the construction";
    }
    let totalMeasure = 0;
    for (let index = 0; index < this.cells.length; index++) {
      const cell = this.cells[index];
      if (cell === null || typeof cell !== "object" || !Array.isArray(cell.vertices)) {
        return `cell ${index} is malformed`;
      }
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
      // Planar cells are exact; a sliver thinner than the rounding of its reported vertices may
      // legitimately round to zero area, so only floating-point (3D) cells must have volume.
      if (!(measure > 0) && !(this.planar !== undefined && measure === 0)) {
        return `cell ${index} is degenerate`;
      }
      for (const vertex of vertices) {
        if (!pointInSimplex(vertex, this.region, this.dimensions)) {
          return `cell ${index} leaves the bounding simplex`;
        }
      }
      totalMeasure += measure;
      let crossing: number[];
      let below: number;
      if (this.planar !== undefined) {
        const exact = this.planar.cells[index];
        const lines = this.planar.lines;
        for (let corner = 0; corner < exact.pairs.length; corner++) {
          const expected = lines.coordinates(exact.pairs[corner][0], exact.pairs[corner][1]);
          if (expected[0] !== vertices[corner][0] || expected[1] !== vertices[corner][1]) {
            return `cell ${index} vertices do not match the construction`;
          }
        }
        const result = classifyCandidates(lines, exact.pairs, all);
        crossing = result.crossing;
        below = result.below;
      } else {
        const analysis = analyzeCell(vertices, this.hyperplanes, all);
        crossing = analysis.crossing;
        below = analysis.below.length;
      }
      if (!Array.isArray(cell.crossing)) {
        return `cell ${index} crossing list is malformed`;
      }
      const stored = [...cell.crossing].sort((a, b) => a - b);
      if (stored.length !== crossing.length) {
        return `cell ${index} crossing count is stale`;
      }
      for (let position = 0; position < stored.length; position++) {
        if (stored[position] !== crossing[position]) {
          return `cell ${index} crossing list is stale`;
        }
      }
      if (stored.length * this.r > hyperplaneCount) {
        return `cell ${index} exceeds the n/r crossing bound`;
      }
      if (cell.below !== below) {
        return `cell ${index} below count is stale`;
      }
    }
    const regionMeasure = measureOfSimplex(this.region, this.dimensions);
    if (
      !(Math.abs(totalMeasure - regionMeasure) <= regionMeasure * 1e-9 * this.cells.length)
    ) {
      return "cells do not cover the bounding simplex exactly";
    }
    for (let i = 0; i < this.cells.length; i++) {
      const first = this.cells[i];
      const firstBounds = simplexBounds(first.vertices);
      const firstCentroid = centroid(first.vertices);
      for (let j = i + 1; j < this.cells.length; j++) {
        const second = this.cells[j];
        if (!boundsIntersect(firstBounds, simplexBounds(second.vertices))) {
          continue;
        }
        if (
          this.overlapWitness(firstCentroid, first.vertices, second.vertices) ||
          this.overlapWitness(centroid(second.vertices), second.vertices, first.vertices)
        ) {
          return `cells ${i} and ${j} overlap`;
        }
      }
    }
    const regionBounds = simplexBounds(this.region);
    const samplesPerAxis = this.dimensions === 2 ? 7 : 5;
    const zSteps = this.dimensions === 3 ? samplesPerAxis : 0;
    for (let ix = 0; ix <= samplesPerAxis; ix++) {
      for (let iy = 0; iy <= samplesPerAxis; iy++) {
        for (let iz = 0; iz <= zSteps; iz += 2) {
          const sample: Vector = [
            regionBounds.min[0] + ((regionBounds.max[0] - regionBounds.min[0]) * ix) / samplesPerAxis,
            regionBounds.min[1] + ((regionBounds.max[1] - regionBounds.min[1]) * iy) / samplesPerAxis,
          ];
          if (this.dimensions === 3) {
            sample.push(
              regionBounds.min[2] + ((regionBounds.max[2] - regionBounds.min[2]) * iz) / samplesPerAxis,
            );
          }
          if (
            pointInSimplex(sample, this.region, this.dimensions) &&
            !this.cells.some((cell) => pointInSimplex(sample, cell.vertices, this.dimensions))
          ) {
            return "cells leave a gap in the bounding simplex";
          }
        }
      }
    }
    return true;
  }
}

/** Builds a `(1/r)`-cutting of a bounding simplex that contains every arrangement vertex. */
export function buildCutting(
  hyperplanes: readonly Hyperplane[],
  r: number,
  options?: CuttingOptions,
): Cutting {
  if (!Number.isInteger(r) || r < 1) {
    throw new RangeError("r must be a positive integer");
  }
  const normalized = normalizeOptions(hyperplanes, options);
  const copies = hyperplanes.map((hyperplane) => ({
    normal: [...hyperplane.normal],
    offset: hyperplane.offset,
  }));
  const statistics: DeterministicStatistics | undefined =
    normalized.method === "deterministic" ? { signTests: 0, refinedCells: 0, levels: 0 } : undefined;
  if (normalized.dimensions === 2) {
    const lines = new PlanarLines(copies, planarRegionLines(copies));
    const exactCells =
      statistics === undefined
        ? buildPlanarCells(lines, r, normalized.rng)
        : buildDeterministicPlanarCells(lines, r, statistics);
    const region = polygonVertices(lines.regionLines).map(([i, j]) => [...lines.coordinates(i, j)]);
    const cells: Cell[] = exactCells.map((cell) => ({
      vertices: cell.pairs.map(([i, j]) => [...lines.coordinates(i, j)]),
      crossing: [...cell.crossing].sort((a, b) => a - b),
      below: cell.below,
    }));
    return new SimplexCutting(copies, r, 2, region, cells, { lines, cells: exactCells }, statistics);
  }
  const region = buildSpatialRegion(copies);
  if (statistics !== undefined) {
    const spatial = buildDeterministicSpatialCells(copies, r, region, statistics);
    const cells: Cell[] = spatial.map((cell) => ({
      vertices: cell.vertices.map((vertex) => [...vertex]),
      crossing: [...cell.crossing],
      below: cell.below,
    }));
    return new SimplexCutting(copies, r, 3, region, cells, undefined, statistics);
  }
  const indices = copies.map((_, index) => index);
  const data = buildCuttingData(copies, indices, r, 3, region, normalized.rng);
  const cells: Cell[] = data.cells.map((cell) => ({
    vertices: cell.vertices.map((vertex) => [...vertex]),
    crossing: [...cell.crossing].sort((a, b) => a - b),
    below: cell.below.length,
  }));
  return new SimplexCutting(copies, r, 3, region, cells);
}
