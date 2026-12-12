import type { RandomSource } from "../core/index.ts";
import type { Vector } from "./geometry.ts";
import { approximateProducts, planeSign, signOfProducts } from "./exact.ts";
import type { Hyperplane } from "./types.ts";

/**
 * Exact planar machinery shared by the 2D cutting and the 2D arrangement hierarchy.
 *
 * A convex cell is a cyclic list of supporting-line indices; vertex `t` is the intersection of
 * lines `t` and `t + 1`. Vertices are therefore symbolic (a pair of input or region lines), and
 * the side of a third line at a vertex is the sign of a 3×3 determinant of the original
 * coefficients, evaluated exactly. Cells never accumulate rounding error, so crossing counts,
 * touching lines, and splits are exact for every coordinate scale; floating-point coordinates
 * are computed (once per vertex, by Cramer's rule) only for reporting and area checks.
 */

/** A convex polygon as a cyclic list of supporting-line indices. */
export type Polygon = number[];

/** A symbolic vertex: the intersection of two lines. */
export type VertexPair = readonly [number, number];

/** Lines `a x + b y = c`: the inputs followed by the three bounding-triangle lines. */
export class PlanarLines {
  readonly a: number[];
  readonly b: number[];
  readonly c: number[];
  /** Number of input lines; indices `inputCount .. inputCount + 2` are the region lines. */
  readonly inputCount: number;
  private readonly vertexCache = new Map<number, VertexData>();

  constructor(hyperplanes: readonly Hyperplane[], regionLines: readonly Hyperplane[]) {
    const all = [...hyperplanes, ...regionLines];
    this.a = all.map((line) => line.normal[0]);
    this.b = all.map((line) => line.normal[1]);
    this.c = all.map((line) => line.offset);
    this.inputCount = hyperplanes.length;
  }

  get regionLines(): Polygon {
    return [this.inputCount, this.inputCount + 1, this.inputCount + 2];
  }

  private vertex(i: number, j: number): VertexData {
    const low = Math.min(i, j);
    const high = Math.max(i, j);
    const key = low * this.a.length + high;
    let data = this.vertexCache.get(key);
    if (data === undefined) {
      data = makeVertex(this, low, high);
      this.vertexCache.set(key, data);
    }
    return data;
  }

  /** Floating-point coordinates of the intersection of lines `i` and `j` (cached, order-free). */
  coordinates(i: number, j: number): Vector {
    return this.vertex(i, j).point;
  }

  /** Exact sign of line `k` (`a x + b y - c`) at the intersection of lines `i` and `j`. */
  side(k: number, i: number, j: number): number {
    if (k === i || k === j) {
      return 0;
    }
    const vertex = this.vertex(i, j);
    const a = this.a[k];
    const b = this.b[k];
    const c = this.c[k];
    const value = a * vertex.dx + b * vertex.dy - c * vertex.d;
    const magnitude =
      Math.abs(a) * vertex.magnitudeX + Math.abs(b) * vertex.magnitudeY + Math.abs(c) * vertex.magnitudeD;
    let numerator: number;
    if (
      Number.isFinite(value) &&
      Number.isFinite(magnitude) &&
      magnitude > 2 ** -900 &&
      Math.abs(value) > Number.EPSILON * 8 * magnitude
    ) {
      numerator = value > 0 ? 1 : -1;
    } else {
      const ai = this.a[vertex.i];
      const bi = this.b[vertex.i];
      const ci = this.c[vertex.i];
      const aj = this.a[vertex.j];
      const bj = this.b[vertex.j];
      const cj = this.c[vertex.j];
      numerator = signOfProducts([
        [a, ci, bj], [-a, cj, bi],
        [b, ai, cj], [-b, aj, ci],
        [-c, ai, bj], [c, aj, bi],
      ]);
    }
    return numerator * vertex.sign;
  }

  /** Exact sign of line `k` at a floating-point point. */
  pointSide(k: number, point: readonly number[]): number {
    return planeSign([this.a[k], this.b[k]], this.c[k], point);
  }

  /** True when lines `i` and `j` are exactly parallel. */
  parallel(i: number, j: number): boolean {
    return signOfProducts([[this.a[i], this.b[j]], [-this.a[j], this.b[i]]]) === 0;
  }
}

interface VertexData {
  i: number;
  j: number;
  /** Cramer numerators and denominator in floating point, with their absolute magnitudes. */
  dx: number;
  dy: number;
  d: number;
  magnitudeX: number;
  magnitudeY: number;
  magnitudeD: number;
  /** Exact sign of the denominator. */
  sign: number;
  point: Vector;
}

function makeVertex(lines: PlanarLines, i: number, j: number): VertexData {
  const ai = lines.a[i];
  const bi = lines.b[i];
  const ci = lines.c[i];
  const aj = lines.a[j];
  const bj = lines.b[j];
  const cj = lines.c[j];
  const sign = signOfProducts([[ai, bj], [-aj, bi]]);
  if (sign === 0) {
    throw new Error("cutting vertex requested for parallel lines");
  }
  const dx = ci * bj - cj * bi;
  const dy = ai * cj - aj * ci;
  const d = ai * bj - aj * bi;
  let point: Vector;
  if (Number.isFinite(dx) && Number.isFinite(dy) && d !== 0 && Math.abs(d) > 2 ** -900) {
    point = [dx / d, dy / d];
  } else {
    const exactD = approximateProducts([[ai, bj], [-aj, bi]]);
    point = [
      approximateProducts([[ci, bj], [-cj, bi]]) / exactD,
      approximateProducts([[ai, cj], [-aj, ci]]) / exactD,
    ];
  }
  // Cancellation in a nearly singular denominator can ruin the float quotient; refine exactly.
  if (Math.abs(d) <= Number.EPSILON * 64 * (Math.abs(ai * bj) + Math.abs(aj * bi))) {
    const exactD = approximateProducts([[ai, bj], [-aj, bi]]);
    point = [
      approximateProducts([[ci, bj], [-cj, bi]]) / exactD,
      approximateProducts([[ai, cj], [-aj, ci]]) / exactD,
    ];
  }
  return {
    i,
    j,
    dx,
    dy,
    d,
    magnitudeX: Math.abs(ci * bj) + Math.abs(cj * bi),
    magnitudeY: Math.abs(ai * cj) + Math.abs(aj * ci),
    magnitudeD: Math.abs(ai * bj) + Math.abs(aj * bi),
    sign,
    point,
  };
}

/** Symbolic vertices of a polygon, in cyclic order. */
export function polygonVertices(polygon: Polygon): VertexPair[] {
  const vertices: VertexPair[] = [];
  for (let index = 0; index < polygon.length; index++) {
    vertices.push([polygon[index], polygon[(index + 1) % polygon.length]]);
  }
  return vertices;
}

/** Exact signs of line `k` at each symbolic vertex. */
export function vertexSigns(
  lines: PlanarLines,
  vertices: readonly VertexPair[],
  k: number,
): number[] {
  return vertices.map(([i, j]) => lines.side(k, i, j));
}

/** Classification of a line against a closed convex cell. */
export interface PlanarClass {
  /** Vertices lie strictly on both sides. */
  crossing: boolean;
  /** The line is not crossing and passes through a vertex (or an edge) of the cell. */
  touching: boolean;
  /** Not crossing and every vertex is on the closed positive side (the line is below the cell). */
  below: boolean;
}

export function classifyLine(
  lines: PlanarLines,
  vertices: readonly VertexPair[],
  k: number,
): PlanarClass {
  let positive = false;
  let negative = false;
  let zero = false;
  for (const [i, j] of vertices) {
    const side = lines.side(k, i, j);
    if (side > 0) {
      positive = true;
    } else if (side < 0) {
      negative = true;
    } else {
      zero = true;
    }
    if (positive && negative) {
      return { crossing: true, touching: false, below: false };
    }
  }
  return { crossing: false, touching: zero, below: !negative };
}

/**
 * Splits a polygon by a line that strictly crosses it. Returns the closed positive and negative
 * pieces; both have positive area because the line has vertices strictly on both sides.
 */
export function splitPolygon(
  lines: PlanarLines,
  polygon: Polygon,
  k: number,
): [Polygon, Polygon] {
  const signs = vertexSigns(lines, polygonVertices(polygon), k);
  const count = polygon.length;
  const piece = (direction: number): Polygon => {
    // Vertices strictly on the other side form one cyclic run; the piece keeps every edge that
    // has a part strictly on the requested side (edge `t`, on line polygon[t], joins vertex
    // t-1 and vertex t) and closes the gap left by the run with the splitting line.
    const removed = (vertex: number): boolean => signs[(vertex + count) % count] * direction < 0;
    const kept = (edge: number): boolean =>
      signs[(edge - 1 + count) % count] * direction > 0 || signs[edge % count] * direction > 0;
    let runStart = 0;
    while (!(removed(runStart) && !removed(runStart - 1))) {
      runStart++;
    }
    let runEnd = runStart;
    while (removed(runEnd + 1)) {
      runEnd++;
    }
    const result: Polygon = [];
    for (let offset = 1; offset <= count; offset++) {
      const edge = (runEnd + offset) % count;
      if (kept(edge)) {
        result.push(polygon[edge]);
      }
    }
    result.push(k);
    return result;
  };
  return [piece(1), piece(-1)];
}

/** Floating-point coordinates of a polygon's vertices. */
export function polygonCoordinates(lines: PlanarLines, polygon: Polygon): Vector[] {
  return polygonVertices(polygon).map(([i, j]) => lines.coordinates(i, j));
}

/**
 * Absolute area from floating-point coordinates (for coverage checks only), with a bound on the
 * error caused by rounded vertices and the shoelace sum (proportional to the absolute terms).
 */
export function polygonArea(points: readonly Vector[]): { area: number; error: number } {
  let sum = 0;
  let magnitude = 0;
  for (let index = 0; index < points.length; index++) {
    const a = points[index];
    const b = points[(index + 1) % points.length];
    sum += a[0] * b[1] - a[1] * b[0];
    magnitude += Math.abs(a[0] * b[1]) + Math.abs(a[1] * b[0]);
  }
  return {
    area: Math.abs(sum) / 2,
    error: Number.EPSILON * 64 * (points.length + 4) * magnitude,
  };
}

/**
 * The bounding triangle of an arrangement of lines, in `O(n log n)`. Every vertex `v` of lines
 * `i`, `j` (unit normals, offsets `o`) satisfies `|v| <= (|o_i| + |o_j|) / |sin θ_ij|`; the
 * smallest non-zero `|sin θ|` over all pairs is attained by two lines adjacent in the order of
 * normal angle modulo π, so sorting the angles bounds every vertex without enumerating them.
 * Returns the three region lines (left, bottom, hypotenuse) of a right triangle containing the
 * square `[-H, H]²`, where `H` covers every vertex and every foot of perpendicular from the
 * origin, with a 25% margin. `H` is capped at `1e200` to keep coordinates finite.
 */
export function planarRegionLines(hyperplanes: readonly Hyperplane[]): Hyperplane[] {
  const count = hyperplanes.length;
  let maxFoot = 0;
  const lengths: number[] = [];
  const angles: number[] = [];
  for (const line of hyperplanes) {
    const length = Math.hypot(line.normal[0], line.normal[1]);
    lengths.push(length);
    maxFoot = Math.max(maxFoot, Math.abs(line.offset) / length);
    let angle = Math.atan2(line.normal[1], line.normal[0]);
    if (angle < 0) {
      angle += Math.PI;
    }
    if (angle >= Math.PI) {
      angle -= Math.PI;
    }
    angles.push(angle);
  }
  const order = hyperplanes.map((_, index) => index).sort((x, y) => angles[x] - angles[y]);
  let minimumSine = Number.POSITIVE_INFINITY;
  for (let position = 0; position < count && count > 1; position++) {
    const i = order[position];
    const j = order[(position + 1) % count];
    if (i === j) {
      continue;
    }
    const terms = [
      [hyperplanes[i].normal[0], hyperplanes[j].normal[1]],
      [-hyperplanes[j].normal[0], hyperplanes[i].normal[1]],
    ];
    if (signOfProducts(terms) === 0) {
      continue;
    }
    const sine = Math.abs(approximateProducts(terms)) / (lengths[i] * lengths[j]);
    minimumSine = Math.min(minimumSine, sine);
  }
  const vertexBound = Number.isFinite(minimumSine) ? (2 * maxFoot) / minimumSine : 0;
  let half = Math.max(vertexBound, maxFoot) * 1.25;
  if (!(half > 0) || !Number.isFinite(half)) {
    half = half > 0 ? 1e200 : 1;
  }
  half = Math.min(half, 1e200);
  return [
    { normal: [1, 0], offset: -half },
    { normal: [0, 1], offset: -half },
    { normal: [1, 1], offset: 2 * half },
  ];
}

/** Picks a uniformly random element. */
export function pick<T>(values: readonly T[], rng: RandomSource): T {
  return values[Math.floor(rng.next() * values.length)] as T;
}
