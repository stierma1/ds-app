import {
  analyzeCell,
  boundsOfPoints,
  cellPlaneTolerance,
  centroid,
  cross3,
  dot,
  planeValue,
  simplexMeasure,
  splitSimplex,
  sub,
} from "./geometry.ts";
import type { Vector } from "./geometry.ts";
import { classifyLine, PlanarLines, polygonVertices, splitPolygon } from "./planar.ts";
import type { Polygon, VertexPair } from "./planar.ts";
import { hilbertIndex, mortonIndex3, systematicSample } from "./sampling.ts";
import type { Hyperplane } from "./types.ts";

/**
 * Deterministic (derandomized) hierarchical cuttings in the style of Chazelle (1993) and
 * Matoušek (1990).
 *
 * The cutting is refined level by level. A cell crossed by `m > n/r` hyperplanes is cut by the
 * arrangement of a deterministic sample of its crossing set — `s ≈ c·q·log₂(2q)` hyperplanes for
 * the per-level ratio `q = m / max(n/r, m/ρ)` — chosen by low-discrepancy systematic sampling
 * along a space-filling curve (iterated halving; see `sampling.ts`). The pieces of the sample
 * arrangement inside the cell are kept as exact convex polygons in 2D (fanned into triangles
 * once the bound is met) and triangulated convex polytopes in 3D, and each new cell is
 * classified only against its parent's crossing set. Because each level is a constant-factor refinement of a cell by an
 * approximation of its own crossing set, the number of cells created at a level is proportional
 * to the number of sample vertices inside the parent cells, which (by the approximation) tracks
 * the arrangement vertices inside them; the per-level constant therefore does not compound and
 * the total is `O(r^d)` cells, built with `O(n r^{d−1})` hyperplane–vertex tests.
 */

/** Per-level refinement ratio `ρ` and sample-size factor `c` (measured; see the tests). */
export const DETERMINISTIC_RHO = 4;
export const DETERMINISTIC_SAMPLE_FACTOR = 0.25;

/** Work counters for the deterministic construction (used by tests and benchmarks). */
export interface DeterministicStatistics {
  /** Hyperplane–vertex sign evaluations performed while classifying cells. */
  signTests: number;
  /** Cells refined (internal nodes of the refinement hierarchy). */
  refinedCells: number;
  /** Depth of the refinement hierarchy (levels). */
  levels: number;
}

export const DETERMINISTIC_SPATIAL_RHO = 4;
export const DETERMINISTIC_SPATIAL_SAMPLE_FACTOR = 1;

function sampleSize(m: number, limit: number, rho = DETERMINISTIC_RHO, factor = DETERMINISTIC_SAMPLE_FACTOR): number {
  const target = Math.max(limit, Math.floor(m / rho), 1);
  const ratio = m / target;
  return Math.max(1, Math.min(m, Math.ceil(factor * ratio * Math.log2(2 * ratio))));
}

/** A triangle of the planar cutting with symbolic vertices. */
export interface DeterministicPlanarCell {
  pairs: VertexPair[];
  crossing: number[];
  below: number;
}

/** True when sorted `values` contains `target`. */
function sortedHas(values: readonly number[], target: number): boolean {
  let low = 0;
  let high = values.length - 1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    const value = values[middle];
    if (value === target) {
      return true;
    }
    if (value < target) {
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  return false;
}

/**
 * Chord parameters of each crossing line: the perimeter positions (in `[0, 1)`) where the line
 * enters and leaves the convex cell. Two chords cross inside the cell exactly when their
 * endpoints interleave, so nearness in chord space is the right notion of "similar lines" for
 * approximating crossing counts and vertex counts inside the cell. Floating point is enough:
 * the sample only steers the construction, and every classification is exact.
 */
function chordKeys(lines: PlanarLines, polygon: Polygon, crossing: readonly number[]): Uint32Array {
  const corners = polygonVertices(polygon).map(([i, j]) => lines.coordinates(i, j));
  const sides = corners.length;
  const keys = new Uint32Array(crossing.length);
  const values: number[] = new Array(sides);
  for (let position = 0; position < crossing.length; position++) {
    const k = crossing[position];
    for (let corner = 0; corner < sides; corner++) {
      values[corner] = lines.a[k] * corners[corner][0] + lines.b[k] * corners[corner][1] - lines.c[k];
    }
    let u = -1;
    let v = -1;
    for (let edge = 0; edge < sides; edge++) {
      const first = values[edge];
      const second = values[(edge + 1) % sides];
      if ((first < 0) !== (second < 0)) {
        const denominator = first - second;
        const t = denominator === 0 ? 0 : Math.min(1, Math.max(0, first / denominator));
        const parameter = (edge + t) / sides;
        if (u < 0) {
          u = parameter;
        } else {
          v = parameter;
        }
      }
    }
    if (u < 0) {
      u = 0;
    }
    if (v < 0) {
      v = u;
    }
    keys[position] = u <= v ? hilbertIndex(u, v) : hilbertIndex(v, u);
  }
  return keys;
}

function classify(
  lines: PlanarLines,
  vertices: readonly VertexPair[],
  candidates: readonly number[],
  statistics: DeterministicStatistics,
): { crossing: number[]; below: number } {
  const crossing: number[] = [];
  let below = 0;
  statistics.signTests += candidates.length * vertices.length;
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
 * Exact deterministic planar cutting. Cells are triangles with symbolic vertices; crossing lists
 * stay sorted (they are filtered from sorted parents), so membership tests are binary searches.
 */
export function buildDeterministicPlanarCells(
  lines: PlanarLines,
  r: number,
  statistics: DeterministicStatistics,
): DeterministicPlanarCell[] {
  const count = lines.inputCount;
  const limit = Math.floor(count / r);
  const all = Array.from({ length: count }, (_, index) => index);
  const root = lines.regionLines;
  const rootClass = classify(lines, polygonVertices(root), all, statistics);
  type Face = { polygon: Polygon; crossing: number[]; below: number };
  let level: Face[] = [{ polygon: root, crossing: rootClass.crossing, below: rootClass.below }];
  const finished: Face[] = [];
  let depth = 0;
  while (level.length > 0) {
    const next: Face[] = [];
    for (const cell of level) {
      if (cell.crossing.length <= limit) {
        finished.push(cell);
        continue;
      }
      statistics.refinedCells++;
      const size = sampleSize(cell.crossing.length, limit);
      const sample = systematicSample(cell.crossing, chordKeys(lines, cell.polygon, cell.crossing), size);
      let faces: Face[] = [cell];
      for (const line of sample) {
        const split: Face[] = [];
        for (const face of faces) {
          if (!sortedHas(face.crossing, line)) {
            split.push(face);
            continue;
          }
          for (const polygon of splitPolygon(lines, face.polygon, line)) {
            const result = classify(lines, polygonVertices(polygon), face.crossing, statistics);
            split.push({ polygon, crossing: result.crossing, below: face.below + result.below });
          }
        }
        faces = split;
      }
      next.push(...faces);
    }
    level = next;
    depth++;
  }
  statistics.levels = depth;
  // Convex faces are fanned into triangles, which inherit the crossing bound.
  const cells: DeterministicPlanarCell[] = [];
  for (const face of finished) {
    const vertices = polygonVertices(face.polygon);
    if (vertices.length === 3) {
      cells.push({ pairs: vertices, crossing: face.crossing, below: face.below });
      continue;
    }
    for (let index = 1; index + 1 < vertices.length; index++) {
      const triangle = [vertices[0], vertices[index], vertices[index + 1]];
      const result = classify(lines, triangle, face.crossing, statistics);
      cells.push({ pairs: triangle, crossing: result.crossing, below: face.below + result.below });
    }
  }
  return cells;
}

/** A tetrahedron of the 3D deterministic cutting (floating point, scale-relative tolerances). */
export interface DeterministicSpatialCell {
  vertices: Vector[];
  crossing: number[];
  below: number;
}

/**
 * Dual keys of planes crossing a tetrahedron: the unit normal (sign-normalized to the upper
 * hemisphere, octahedral map to the unit square) and the offset relative to the cell's centroid
 * and diameter, ordered along a Morton curve.
 */
function dualKeys(
  hyperplanes: readonly Hyperplane[],
  vertices: readonly Vector[],
  crossing: readonly number[],
): Uint32Array {
  const center = centroid(vertices);
  const bounds = boundsOfPoints(vertices);
  let diameter = 0;
  for (let axis = 0; axis < 3; axis++) {
    diameter = Math.max(diameter, bounds.max[axis] - bounds.min[axis]);
  }
  const keys = new Uint32Array(crossing.length);
  for (let position = 0; position < crossing.length; position++) {
    const plane = hyperplanes[crossing[position]];
    let [x, y, z] = plane.normal;
    let offset = plane.offset;
    const length = Math.abs(x) + Math.abs(y) + Math.abs(z);
    x /= length;
    y /= length;
    z /= length;
    offset /= length;
    if (z < 0 || (z === 0 && (y < 0 || (y === 0 && x < 0)))) {
      x = -x;
      y = -y;
      z = -z;
      offset = -offset;
    }
    const distance = (x * center[0] + y * center[1] + z * center[2] - offset) / (diameter || 1);
    keys[position] = mortonIndex3((x + 1) / 2, (y + 1) / 2, (distance + 1) / 2);
  }
  return keys;
}

interface SpatialPiece {
  vertices: Vector[];
  crossing: number[];
  /** Crossing planes plus planes inside the cell's tolerance band (re-tested in sub-cells). */
  candidates: number[];
  /** Planes clear of the tolerance band and entirely below the cell. */
  clearBelow: number;
  /** `clearBelow` plus band planes classified below. */
  below: number;
}

function analyzeSpatial(
  vertices: Vector[],
  hyperplanes: readonly Hyperplane[],
  candidates: readonly number[],
  clearBelow: number,
  statistics: DeterministicStatistics,
): SpatialPiece {
  statistics.signTests += candidates.length * vertices.length;
  const analysis = analyzeCell(vertices, hyperplanes, candidates);
  // Planes within the tolerance band of the cell are re-tested in its children (rounded cut
  // vertices may move them across the band); planes clear of the band stay clear in sub-cells,
  // because a sub-cell's vertices are convex combinations of the cell's.
  const band = new Set(analysis.boundary);
  for (const index of analysis.crossing) {
    band.add(index);
  }
  let clear = clearBelow;
  for (const index of analysis.below) {
    if (!band.has(index)) {
      clear++;
    }
  }
  return {
    vertices,
    crossing: analysis.crossing,
    candidates: candidates.filter((index) => band.has(index)),
    clearBelow: clear,
    below: clearBelow + analysis.below.length,
  };
}

function lexicographicLess(a: readonly number[], b: readonly number[]): boolean {
  for (let axis = 0; axis < a.length; axis++) {
    if (a[axis] !== b[axis]) {
      return a[axis] < b[axis];
    }
  }
  return false;
}

/** A convex polytope: vertex coordinates and faces as vertex-index cycles. */
interface Polytope {
  points: Vector[];
  faces: number[][];
}

/**
 * Splits a convex polytope by a plane into its closed positive and negative parts (either may be
 * undefined). Vertices within the scale-relative tolerance band are treated as on the plane;
 * the cut vertex of an edge is computed from its endpoints in a canonical order, so both parts
 * share identical coordinates along the cut.
 */
function splitPolytope(
  polytope: Polytope,
  plane: Hyperplane,
  reference: readonly Vector[],
): { positive?: Polytope; negative?: Polytope } {
  // One tolerance per refinement step (relative to the refined cell), so a vertex shared by two
  // pieces is classified identically in both.
  const tolerance = cellPlaneTolerance(plane, reference);
  const values = polytope.points.map((point) => planeValue(plane, point));
  const signs = values.map((value) => (value > tolerance ? 1 : value < -tolerance ? -1 : 0));
  const hasPositive = signs.some((sign) => sign > 0);
  const hasNegative = signs.some((sign) => sign < 0);
  if (!hasNegative) {
    return { positive: polytope };
  }
  if (!hasPositive) {
    return { negative: polytope };
  }
  const cuts = new Map<number, Vector>();
  const cutPoint = (i: number, j: number): Vector => {
    const low = Math.min(i, j);
    const high = Math.max(i, j);
    const key = low * polytope.points.length + high;
    let point = cuts.get(key);
    if (point === undefined) {
      // Interpolate from the lexicographically smaller endpoint, so pieces sharing the edge
      // compute bit-identical cut vertices regardless of their local vertex numbering.
      const swap = lexicographicLess(polytope.points[high], polytope.points[low]);
      const first = swap ? high : low;
      const second = swap ? low : high;
      const t = values[first] / (values[first] - values[second]);
      const a = polytope.points[first];
      const b = polytope.points[second];
      point = [0, 1, 2].map((axis) => a[axis] + (b[axis] - a[axis]) * Math.min(1, Math.max(0, t)));
      cuts.set(key, point);
    }
    return point;
  };
  const side = (direction: number): Polytope | undefined => {
    const points: Vector[] = [];
    const ids = new Map<string, number>();
    const onPlane: number[] = [];
    const idOf = (key: string, point: Vector, planar: boolean): number => {
      let id = ids.get(key);
      if (id === undefined) {
        id = points.length;
        ids.set(key, id);
        points.push(point);
        if (planar) {
          onPlane.push(id);
        }
      }
      return id;
    };
    const faces: number[][] = [];
    for (const face of polytope.faces) {
      const result: number[] = [];
      for (let position = 0; position < face.length; position++) {
        const current = face[position];
        const following = face[(position + 1) % face.length];
        if (signs[current] * direction >= 0) {
          result.push(idOf(`v${current}`, polytope.points[current], signs[current] === 0));
        }
        if (signs[current] * signs[following] < 0) {
          const low = Math.min(current, following);
          const high = Math.max(current, following);
          result.push(idOf(`e${low},${high}`, cutPoint(current, following), true));
        }
      }
      if (result.length >= 3) {
        faces.push(result);
      }
    }
    if (onPlane.length >= 3) {
      // Cap face: order the on-plane vertices by angle around their centroid.
      const center = centroid(onPlane.map((id) => points[id]));
      const normal = plane.normal;
      const helper = Math.abs(normal[0]) < Math.abs(normal[1]) ? [1, 0, 0] : [0, 1, 0];
      const u = cross3(normal, helper);
      const v = cross3(normal, u);
      const angle = (id: number): number => {
        const offset = sub(points[id], center);
        return Math.atan2(dot(offset, v), dot(offset, u));
      };
      faces.push([...onPlane].sort((x, y) => angle(x) - angle(y)));
    }
    return faces.length >= 4 ? { points, faces } : undefined;
  };
  return { positive: side(1), negative: side(-1) };
}

/**
 * Tetrahedra of a convex polytope. A tetrahedron is returned as is; otherwise each face is fanned
 * and coned to the vertex centroid, which keeps the pieces well shaped (coning to a polytope
 * vertex creates needles across the whole polytope whose rounded barycentric coordinates are
 * unreliable).
 */
function triangulatePolytope(polytope: Polytope): Vector[][] {
  if (polytope.points.length === 4) {
    return simplexMeasure(polytope.points, 3) > 0 ? [polytope.points] : [];
  }
  const apex = centroid(polytope.points);
  const tetrahedra: Vector[][] = [];
  for (const face of polytope.faces) {
    for (let index = 1; index + 1 < face.length; index++) {
      const tetrahedron = [
        apex,
        polytope.points[face[0]],
        polytope.points[face[index]],
        polytope.points[face[index + 1]],
      ];
      if (simplexMeasure(tetrahedron, 3) > 0) {
        tetrahedra.push(tetrahedron);
      }
    }
  }
  return tetrahedra;
}

function tetrahedronPolytope(vertices: readonly Vector[]): Polytope {
  return {
    points: vertices.map((vertex) => [...vertex]),
    faces: [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
  };
}

/**
 * Deterministic 3D cutting. A heavy tetrahedron is cut by the arrangement of a deterministic
 * sample of its crossing planes as convex polytopes (one polytope split per sample plane and
 * piece), and each final polytope is triangulated from one vertex, so the number of tetrahedra
 * is proportional to the complexity of the sample arrangement inside the cell rather than to
 * the fragmentation of sequential tetrahedral splits.
 */
export function buildDeterministicSpatialCells(
  hyperplanes: readonly Hyperplane[],
  r: number,
  region: readonly Vector[],
  statistics: DeterministicStatistics,
): DeterministicSpatialCell[] {
  const count = hyperplanes.length;
  const limit = Math.floor(count / r);
  const all = hyperplanes.map((_, index) => index);
  let level: SpatialPiece[] = [
    analyzeSpatial(region.map((vertex) => [...vertex]), hyperplanes, all, 0, statistics),
  ];
  const cells: DeterministicSpatialCell[] = [];
  let depth = 0;
  let budget = 4_000_000;
  while (level.length > 0) {
    const next: SpatialPiece[] = [];
    for (const cell of level) {
      if (cell.crossing.length <= limit) {
        cells.push({ vertices: cell.vertices, crossing: cell.crossing, below: cell.below });
        continue;
      }
      statistics.refinedCells++;
      const size = sampleSize(
        cell.crossing.length,
        limit,
        DETERMINISTIC_SPATIAL_RHO,
        DETERMINISTIC_SPATIAL_SAMPLE_FACTOR,
      );
      const sample = systematicSample(cell.crossing, dualKeys(hyperplanes, cell.vertices, cell.crossing), size);
      let pieces: Polytope[] = [tetrahedronPolytope(cell.vertices)];
      for (const plane of sample) {
        const split: Polytope[] = [];
        for (const piece of pieces) {
          if (--budget < 0) {
            throw new RangeError("cutting construction exceeded its cell budget");
          }
          statistics.signTests += piece.points.length;
          const parts = splitPolytope(piece, hyperplanes[plane], cell.vertices);
          if (parts.positive !== undefined) {
            split.push(parts.positive);
          }
          if (parts.negative !== undefined) {
            split.push(parts.negative);
          }
        }
        pieces = split;
      }
      let children: SpatialPiece[] = [];
      for (const piece of pieces) {
        for (const tetrahedron of triangulatePolytope(piece)) {
          children.push(analyzeSpatial(tetrahedron, hyperplanes, cell.candidates, cell.clearBelow, statistics));
        }
      }
      if (children.length <= 1 || children.some((child) => child.crossing.length >= cell.crossing.length)) {
        // Rounding kept the sample from making progress: fall back to a tetrahedral split by a
        // crossing plane (always strictly reduces the crossing set of each piece).
        children = [];
        for (const plane of cell.crossing) {
          const parts = splitSimplex(cell.vertices, hyperplanes[plane], 3);
          if (parts.length >= 2) {
            children = parts.map((part) =>
              analyzeSpatial(part, hyperplanes, cell.candidates, cell.clearBelow, statistics));
            break;
          }
        }
        if (children.length === 0) {
          // No plane splits the cell beyond rounding (as in the random construction, the cell
          // is kept; validate() reports any resulting bound violation).
          cells.push({ vertices: cell.vertices, crossing: cell.crossing, below: cell.below });
          continue;
        }
      }
      next.push(...children);
    }
    level = next;
    depth++;
  }
  statistics.levels = depth;
  return cells;
}
