import {
  clamp,
  crossVec3,
  dotVec3,
  lengthSquaredVec3,
  lengthVec3,
  negateVec3,
  normalizeVec3,
  readQuat,
  rotateVec3,
  subVec3,
} from "./math.ts";
import { supportWorld } from "./shapes.ts";
import type {
  CollisionShape,
  GjkResult,
  PenetrationResult,
  Quat,
  ShapeContact,
  Vec3,
} from "./types.ts";

interface SupportPair {
  /** Support point on A. */
  readonly a: Vec3;
  /** Support point on B. */
  readonly b: Vec3;
  /** Minkowski difference `a - b`. */
  readonly m: Vec3;
}

interface ClosestResult {
  readonly point: Vec3;
  readonly weights: number[];
  readonly inside: boolean;
}

interface GjkDetailed extends GjkResult {
  readonly simplex: SupportPair[];
}

const ZERO: Vec3 = [0, 0, 0];
const UNIT_X: Vec3 = [1, 0, 0];
const UNIT_Y: Vec3 = [0, 1, 0];
const UNIT_Z: Vec3 = [0, 0, 1];

function closestOnSegment(a: Vec3, b: Vec3): ClosestResult {
  const ab = subVec3(b, a);
  const denominator = lengthSquaredVec3(ab);
  if (!(denominator > 1e-24)) {
    return { point: a, weights: [1, 0], inside: false };
  }
  const t = clamp(-dotVec3(a, ab) / denominator, 0, 1);
  return {
    point: [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t],
    weights: [1 - t, t],
    inside: false,
  };
}

function closestOnTriangle(a: Vec3, b: Vec3, c: Vec3): ClosestResult {
  const ab = subVec3(b, a);
  const ac = subVec3(c, a);
  const normal = crossVec3(ab, ac);
  if (lengthSquaredVec3(normal) <= 1e-24) {
    const edges: Array<[Vec3, Vec3, number, number]> = [
      [a, b, 0, 1],
      [b, c, 1, 2],
      [c, a, 2, 0],
    ];
    let best: ClosestResult | null = null;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const [p, q, i, j] of edges) {
      const candidate = closestOnSegment(p, q);
      const distance = lengthSquaredVec3(candidate.point);
      if (distance < bestDistance) {
        bestDistance = distance;
        const weights = [0, 0, 0];
        weights[i] = candidate.weights[0] as number;
        weights[j] = candidate.weights[1] as number;
        best = { point: candidate.point, weights, inside: false };
      }
    }
    return best as ClosestResult;
  }
  const ap = negateVec3(a);
  const d1 = dotVec3(ab, ap);
  const d2 = dotVec3(ac, ap);
  if (d1 <= 0 && d2 <= 0) {
    return { point: a, weights: [1, 0, 0], inside: false };
  }
  const bp = negateVec3(b);
  const d3 = dotVec3(ab, bp);
  const d4 = dotVec3(ac, bp);
  if (d3 >= 0 && d4 <= d3) {
    return { point: b, weights: [0, 1, 0], inside: false };
  }
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    return {
      point: [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v],
      weights: [1 - v, v, 0],
      inside: false,
    };
  }
  const cp = negateVec3(c);
  const d5 = dotVec3(ab, cp);
  const d6 = dotVec3(ac, cp);
  if (d6 >= 0 && d5 <= d6) {
    return { point: c, weights: [0, 0, 1], inside: false };
  }
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    return {
      point: [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w],
      weights: [1 - w, 0, w],
      inside: false,
    };
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    const bc = subVec3(c, b);
    return {
      point: [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w],
      weights: [0, 1 - w, w],
      inside: false,
    };
  }
  const denominator = va + vb + vc;
  if (!(Math.abs(denominator) > 1e-24)) {
    return closestOnSegment(a, b);
  }
  const v = vb / denominator;
  const w = vc / denominator;
  return {
    point: [
      a[0] + ab[0] * v + ac[0] * w,
      a[1] + ab[1] * v + ac[1] * w,
      a[2] + ab[2] * v + ac[2] * w,
    ],
    weights: [1 - v - w, v, w],
    inside: false,
  };
}

interface TetraBarycentric {
  readonly weights: [number, number, number, number];
  readonly determinant: number;
}

function tetraBarycentric(
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  p3: Vec3,
): TetraBarycentric {
  const e0 = subVec3(p0, p3);
  const e1 = subVec3(p1, p3);
  const e2 = subVec3(p2, p3);
  const rhs = negateVec3(p3);
  const c12 = crossVec3(e1, e2);
  const determinant = dotVec3(e0, c12);
  if (Math.abs(determinant) <= 1e-24) {
    return { weights: [0, 0, 0, 0], determinant };
  }
  const u = dotVec3(rhs, c12) / determinant;
  const v = dotVec3(e0, crossVec3(rhs, e2)) / determinant;
  const w = dotVec3(e0, crossVec3(e1, rhs)) / determinant;
  return { weights: [u, v, w, 1 - u - v - w], determinant };
}

function closestOnTetrahedron(
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  p3: Vec3,
): ClosestResult {
  const bary = tetraBarycentric(p0, p1, p2, p3);
  if (
    Math.abs(bary.determinant) > 1e-24 &&
    bary.weights.every((weight) => weight >= -1e-9)
  ) {
    const weights = bary.weights.map((weight) => (weight < 0 ? 0 : weight));
    const sum = weights[0] + weights[1] + weights[2] + weights[3];
    const normalized = sum > 0 ? weights.map((weight) => weight / sum) : [0.25, 0.25, 0.25, 0.25];
    const point: Vec3 = [
      p0[0] * normalized[0] + p1[0] * normalized[1] + p2[0] * normalized[2] + p3[0] * normalized[3],
      p0[1] * normalized[0] + p1[1] * normalized[1] + p2[1] * normalized[2] + p3[1] * normalized[3],
      p0[2] * normalized[0] + p1[2] * normalized[1] + p2[2] * normalized[2] + p3[2] * normalized[3],
    ];
    return { point, weights: normalized as number[], inside: true };
  }
  const faces: Array<[Vec3, Vec3, Vec3, number, number, number]> = [
    [p0, p1, p2, 0, 1, 2],
    [p0, p1, p3, 0, 1, 3],
    [p0, p2, p3, 0, 2, 3],
    [p1, p2, p3, 1, 2, 3],
  ];
  let best: ClosestResult | null = null;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const [a, b, c, i, j, k] of faces) {
    const candidate = closestOnTriangle(a, b, c);
    const distance = lengthSquaredVec3(candidate.point);
    if (distance < bestDistance) {
      bestDistance = distance;
      const weights = [0, 0, 0, 0];
      weights[i] = candidate.weights[0] as number;
      weights[j] = candidate.weights[1] as number;
      weights[k] = candidate.weights[2] as number;
      best = { point: candidate.point, weights, inside: false };
    }
  }
  return best as ClosestResult;
}

function closestOnPoints(points: readonly Vec3[]): ClosestResult {
  switch (points.length) {
    case 1:
      return { point: points[0] as Vec3, weights: [1], inside: false };
    case 2:
      return closestOnSegment(points[0] as Vec3, points[1] as Vec3);
    case 3:
      return closestOnTriangle(points[0] as Vec3, points[1] as Vec3, points[2] as Vec3);
    case 4:
      return closestOnTetrahedron(
        points[0] as Vec3,
        points[1] as Vec3,
        points[2] as Vec3,
        points[3] as Vec3,
      );
    default:
      throw new Error("simplex may hold at most four points");
  }
}

function reduceSimplex(
  points: SupportPair[],
  weights: readonly number[],
): { simplex: SupportPair[]; weights: number[] } {
  let kept: SupportPair[] = [];
  let keptWeights: number[] = [];
  for (let index = 0; index < points.length; index++) {
    const weight = weights[index] as number;
    if (weight > 1e-10) {
      kept.push(points[index] as SupportPair);
      keptWeights.push(weight);
    }
  }
  if (kept.length === 0) {
    let bestIndex = 0;
    let bestWeight = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < weights.length; index++) {
      const weight = weights[index] as number;
      if (weight > bestWeight) {
        bestWeight = weight;
        bestIndex = index;
      }
    }
    kept = [points[bestIndex] as SupportPair];
    keptWeights = [1];
  } else {
    const sum = keptWeights.reduce((total, weight) => total + weight, 0);
    if (sum > 0) {
      keptWeights = keptWeights.map((weight) => weight / sum);
    }
  }
  return { simplex: kept, weights: keptWeights };
}

function witnessPoints(
  simplex: readonly SupportPair[],
  weights: readonly number[],
): { pointA: Vec3; pointB: Vec3; m: Vec3 } {
  let ax = 0;
  let ay = 0;
  let az = 0;
  let bx = 0;
  let by = 0;
  let bz = 0;
  let mx = 0;
  let my = 0;
  let mz = 0;
  for (let index = 0; index < simplex.length; index++) {
    const weight = weights[index] as number;
    const vertex = simplex[index] as SupportPair;
    ax += vertex.a[0] * weight;
    ay += vertex.a[1] * weight;
    az += vertex.a[2] * weight;
    bx += vertex.b[0] * weight;
    by += vertex.b[1] * weight;
    bz += vertex.b[2] * weight;
    mx += vertex.m[0] * weight;
    my += vertex.m[1] * weight;
    mz += vertex.m[2] * weight;
  }
  return {
    pointA: [ax, ay, az],
    pointB: [bx, by, bz],
    m: [mx, my, mz],
  };
}

function minkowskiSupport(
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
  direction: Vec3,
): SupportPair {
  const dir = lengthSquaredVec3(direction) > 1e-30
    ? normalizeVec3(direction)
    : UNIT_X;
  const a = supportWorld(shapeA, posA, rotA, dir);
  const b = supportWorld(shapeB, posB, rotB, negateVec3(dir));
  return { a, b, m: subVec3(a, b) };
}

function gjkDetailed(
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
  tolerance: number,
): GjkDetailed {
  const centerDelta = subVec3(posB, posA);
  const initialDirection = lengthSquaredVec3(centerDelta) > 1e-24
    ? normalizeVec3(centerDelta)
    : UNIT_X;
  let simplex: SupportPair[] = [
    minkowskiSupport(shapeA, posA, rotA, shapeB, posB, rotB, initialDirection),
  ];
  let closest = closestOnPoints([simplex[0].m]);
  let weights = closest.weights;
  const maxIterations = 128;
  const toleranceSquared = tolerance * tolerance;
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    const distanceSquared = lengthSquaredVec3(closest.point);
    if (distanceSquared <= toleranceSquared || closest.inside) {
      const witness = witnessPoints(simplex, weights);
      return {
        intersects: true,
        distance: 0,
        pointA: witness.pointA,
        pointB: witness.pointB,
        normal: normalizeVec3(centerDelta, UNIT_X),
        simplex,
      };
    }
    const direction = negateVec3(closest.point);
    const support = minkowskiSupport(
      shapeA,
      posA,
      rotA,
      shapeB,
      posB,
      rotB,
      direction,
    );
    const improvement = distanceSquared - dotVec3(support.m, closest.point);
    if (improvement <= 1e-13 * Math.max(1, distanceSquared)) {
      break;
    }
    const duplicate = simplex.some(
      (vertex) => lengthSquaredVec3(subVec3(vertex.m, support.m)) <= 1e-24,
    );
    if (duplicate) {
      break;
    }
    const candidate = [...simplex, support];
    const next = closestOnPoints(candidate.map((vertex) => vertex.m));
    const reduced = reduceSimplex(candidate, next.weights);
    simplex = reduced.simplex;
    weights = reduced.weights;
    closest = {
      point: witnessPoints(simplex, weights).m,
      weights,
      inside: next.inside && simplex.length === 4,
    };
    if (closest.inside) {
      const witness = witnessPoints(simplex, weights);
      return {
        intersects: true,
        distance: 0,
        pointA: witness.pointA,
        pointB: witness.pointB,
        normal: normalizeVec3(centerDelta, UNIT_X),
        simplex,
      };
    }
  }
  const distance = lengthVec3(closest.point);
  const witness = witnessPoints(simplex, weights);
  if (distance <= tolerance) {
    return {
      intersects: true,
      distance: 0,
      pointA: witness.pointA,
      pointB: witness.pointB,
      normal: normalizeVec3(centerDelta, UNIT_X),
      simplex,
    };
  }
  return {
    intersects: false,
    distance,
    pointA: witness.pointA,
    pointB: witness.pointB,
    normal: normalizeVec3(subVec3(witness.pointB, witness.pointA), normalizeVec3(centerDelta, UNIT_X)),
    simplex,
  };
}

/** O(iterations · support cost): GJK separating distance between two convex shapes. */
export function gjkDistance(
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
  tolerance = 1e-9,
): GjkResult {
  const result = gjkDetailed(shapeA, posA, rotA, shapeB, posB, rotB, tolerance);
  return {
    intersects: result.intersects,
    distance: result.distance,
    pointA: result.pointA,
    pointB: result.pointB,
    normal: result.normal,
  };
}

function findTetraContainingOrigin(
  seeds: readonly SupportPair[],
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
): SupportPair[] | null {
  const candidates: SupportPair[] = [];
  const add = (vertex: SupportPair): void => {
    if (
      !candidates.some(
        (existing) => lengthSquaredVec3(subVec3(existing.m, vertex.m)) <= 1e-24,
      )
    ) {
      candidates.push(vertex);
    }
  };
  for (const seed of seeds) {
    add(seed);
  }
  const directions: Vec3[] = [
    UNIT_X,
    negateVec3(UNIT_X),
    UNIT_Y,
    negateVec3(UNIT_Y),
    UNIT_Z,
    negateVec3(UNIT_Z),
    normalizeVec3([1, 1, 1]),
    normalizeVec3([1, 1, -1]),
    normalizeVec3([1, -1, 1]),
    normalizeVec3([-1, 1, 1]),
    normalizeVec3([-1, -1, 1]),
    normalizeVec3([-1, 1, -1]),
    normalizeVec3([1, -1, -1]),
    normalizeVec3([-1, -1, -1]),
  ];
  if (seeds.length >= 3) {
    const normal = crossVec3(
      subVec3(seeds[1].m, seeds[0].m),
      subVec3(seeds[2].m, seeds[0].m),
    );
    if (lengthSquaredVec3(normal) > 1e-24) {
      directions.push(normalizeVec3(normal), normalizeVec3(negateVec3(normal)));
    }
  }
  for (const direction of directions) {
    add(
      minkowskiSupport(shapeA, posA, rotA, shapeB, posB, rotB, direction),
    );
  }
  let best: SupportPair[] | null = null;
  let bestVolume = 0;
  const count = candidates.length;
  for (let i = 0; i < count - 3; i++) {
    for (let j = i + 1; j < count - 2; j++) {
      for (let k = j + 1; k < count - 1; k++) {
        for (let l = k + 1; l < count; l++) {
          const pi = candidates[i] as SupportPair;
          const pj = candidates[j] as SupportPair;
          const pk = candidates[k] as SupportPair;
          const pl = candidates[l] as SupportPair;
          const bary = tetraBarycentric(pi.m, pj.m, pk.m, pl.m);
          const volume = Math.abs(bary.determinant);
          if (
            volume > 1e-18 &&
            volume > bestVolume &&
            bary.weights.every((weight) => weight > 1e-6)
          ) {
            bestVolume = volume;
            best = [pi, pj, pk, pl];
          }
        }
      }
    }
  }
  return best;
}

interface EpaFace {
  readonly i0: number;
  readonly i1: number;
  readonly i2: number;
  readonly normal: Vec3;
  readonly distance: number;
}

function makeEpaFace(
  vertices: readonly SupportPair[],
  i0: number,
  i1: number,
  i2: number,
): EpaFace | null {
  const a = (vertices[i0] as SupportPair).m;
  const b = (vertices[i1] as SupportPair).m;
  const c = (vertices[i2] as SupportPair).m;
  const normal = crossVec3(subVec3(b, a), subVec3(c, a));
  const length = lengthVec3(normal);
  if (!(length > 1e-15)) {
    return null;
  }
  let unit: Vec3 = [normal[0] / length, normal[1] / length, normal[2] / length];
  let distance = dotVec3(unit, a);
  if (distance < 0) {
    unit = negateVec3(unit);
    distance = -distance;
  }
  return { i0, i1, i2, normal: unit, distance };
}

function edgeKey(a: number, b: number): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function epaPenetration(
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
  seeds: readonly SupportPair[],
  tolerance: number,
): PenetrationResult | null {
  let initial: SupportPair[] | null = null;
  if (seeds.length === 4) {
    const bary = tetraBarycentric(
      seeds[0].m,
      seeds[1].m,
      seeds[2].m,
      seeds[3].m,
    );
    if (
      Math.abs(bary.determinant) > 1e-18 &&
      bary.weights.every((weight) => weight > 1e-6)
    ) {
      initial = [...seeds];
    }
  }
  if (initial === null) {
    initial = findTetraContainingOrigin(
      seeds,
      shapeA,
      posA,
      rotA,
      shapeB,
      posB,
      rotB,
    );
  }
  if (initial === null) {
    return null;
  }
  const vertices: SupportPair[] = [...initial];
  let faces: EpaFace[] = [];
  const faceIndices: Array<[number, number, number]> = [
    [0, 1, 2],
    [0, 1, 3],
    [0, 2, 3],
    [1, 2, 3],
  ];
  for (const [i0, i1, i2] of faceIndices) {
    const face = makeEpaFace(vertices, i0, i1, i2);
    if (face !== null) {
      faces.push(face);
    }
  }
  if (faces.length < 4) {
    return null;
  }
  let bestFace = faces[0] as EpaFace;
  for (let iteration = 0; iteration < 128; iteration++) {
    bestFace = faces[0] as EpaFace;
    for (const face of faces) {
      if (face.distance < bestFace.distance) {
        bestFace = face;
      }
    }
    const support = minkowskiSupport(
      shapeA,
      posA,
      rotA,
      shapeB,
      posB,
      rotB,
      bestFace.normal,
    );
    const supportDistance = dotVec3(support.m, bestFace.normal);
    if (supportDistance - bestFace.distance <= tolerance) {
      break;
    }
    const duplicate = vertices.some(
      (vertex) => lengthSquaredVec3(subVec3(vertex.m, support.m)) <= 1e-24,
    );
    if (duplicate) {
      break;
    }
    const newIndex = vertices.length;
    vertices.push(support);
    const visible: EpaFace[] = [];
    const kept: EpaFace[] = [];
    for (const face of faces) {
      if (dotVec3(face.normal, support.m) - face.distance > 1e-12) {
        visible.push(face);
      } else {
        kept.push(face);
      }
    }
    if (visible.length === 0) {
      break;
    }
    const edgeCounts = new Map<string, { a: number; b: number; count: number }>();
    for (const face of visible) {
      for (const [a, b] of [
        [face.i0, face.i1],
        [face.i1, face.i2],
        [face.i2, face.i0],
      ] as const) {
        const key = edgeKey(a, b);
        const existing = edgeCounts.get(key);
        if (existing === undefined) {
          edgeCounts.set(key, { a, b, count: 1 });
        } else {
          existing.count++;
        }
      }
    }
    const nextFaces = kept;
    for (const edge of edgeCounts.values()) {
      if (edge.count === 1) {
        const face = makeEpaFace(vertices, edge.a, edge.b, newIndex);
        if (face !== null) {
          nextFaces.push(face);
        }
      }
    }
    if (nextFaces.length === 0) {
      break;
    }
    faces = nextFaces;
  }
  bestFace = faces[0] as EpaFace;
  for (const face of faces) {
    if (face.distance < bestFace.distance) {
      bestFace = face;
    }
  }
  const v0 = vertices[bestFace.i0] as SupportPair;
  const v1 = vertices[bestFace.i1] as SupportPair;
  const v2 = vertices[bestFace.i2] as SupportPair;
  const closest = closestOnTriangle(v0.m, v1.m, v2.m);
  const weights = closest.weights;
  const pointA: Vec3 = [
    v0.a[0] * weights[0] + v1.a[0] * weights[1] + v2.a[0] * weights[2],
    v0.a[1] * weights[0] + v1.a[1] * weights[1] + v2.a[1] * weights[2],
    v0.a[2] * weights[0] + v1.a[2] * weights[1] + v2.a[2] * weights[2],
  ];
  const pointB: Vec3 = [
    v0.b[0] * weights[0] + v1.b[0] * weights[1] + v2.b[0] * weights[2],
    v0.b[1] * weights[0] + v1.b[1] * weights[1] + v2.b[1] * weights[2],
    v0.b[2] * weights[0] + v1.b[2] * weights[1] + v2.b[2] * weights[2],
  ];
  return {
    normal: bestFace.normal,
    depth: Math.max(0, bestFace.distance),
    point: [
      (pointA[0] + pointB[0]) * 0.5,
      (pointA[1] + pointB[1]) * 0.5,
      (pointA[2] + pointB[2]) * 0.5,
    ],
    pointA,
    pointB,
  };
}

function sphereSphereContact(
  posA: Vec3,
  radiusA: number,
  posB: Vec3,
  radiusB: number,
  tolerance: number,
): ShapeContact | null {
  const delta = subVec3(posB, posA);
  const distance = lengthVec3(delta);
  if (distance > radiusA + radiusB + tolerance) {
    return null;
  }
  const normal = normalizeVec3(delta, UNIT_X);
  const depth = Math.max(0, radiusA + radiusB - distance);
  return {
    normal,
    depth,
    point: [
      posA[0] + normal[0] * (radiusA - depth * 0.5),
      posA[1] + normal[1] * (radiusA - depth * 0.5),
      posA[2] + normal[2] * (radiusA - depth * 0.5),
    ],
  };
}

function sphereBoxContact(
  sphereCenter: Vec3,
  radius: number,
  boxPosition: Vec3,
  boxRotation: Quat,
  halfExtents: Vec3,
  tolerance: number,
): ShapeContact | null {
  const local = rotateVec3(
    readQuat([-boxRotation[0], -boxRotation[1], -boxRotation[2], boxRotation[3]]),
    subVec3(sphereCenter, boxPosition),
  );
  const clamped: Vec3 = [
    clamp(local[0], -halfExtents[0], halfExtents[0]),
    clamp(local[1], -halfExtents[1], halfExtents[1]),
    clamp(local[2], -halfExtents[2], halfExtents[2]),
  ];
  const delta: Vec3 = [
    local[0] - clamped[0],
    local[1] - clamped[1],
    local[2] - clamped[2],
  ];
  const distance = lengthVec3(delta);
  if (distance > 1e-12) {
    if (distance > radius + tolerance) {
      return null;
    }
    const localNormal = [delta[0] / distance, delta[1] / distance, delta[2] / distance] as Vec3;
    const boxToSphere = rotateVec3(boxRotation, localNormal);
    const normal: Vec3 = [-boxToSphere[0], -boxToSphere[1], -boxToSphere[2]];
    const depth = Math.max(0, radius - distance);
    const boxPointLocal = clamped;
    const boxPoint = rotateVec3(boxRotation, boxPointLocal);
    const worldBoxPoint: Vec3 = [
      boxPosition[0] + boxPoint[0],
      boxPosition[1] + boxPoint[1],
      boxPosition[2] + boxPoint[2],
    ];
    const sphereSurface: Vec3 = [
      sphereCenter[0] - boxToSphere[0] * radius,
      sphereCenter[1] - boxToSphere[1] * radius,
      sphereCenter[2] - boxToSphere[2] * radius,
    ];
    return {
      normal,
      depth,
      point: [
        (worldBoxPoint[0] + sphereSurface[0]) * 0.5,
        (worldBoxPoint[1] + sphereSurface[1]) * 0.5,
        (worldBoxPoint[2] + sphereSurface[2]) * 0.5,
      ],
    };
  }
  // Sphere centre is inside the box: escape through the nearest face.
  let axis = 0;
  let faceDistance = halfExtents[0] - Math.abs(local[0]);
  for (let candidate = 1; candidate < 3; candidate++) {
    const distanceToFace = halfExtents[candidate] - Math.abs(local[candidate]);
    if (distanceToFace < faceDistance) {
      faceDistance = distanceToFace;
      axis = candidate;
    }
  }
  const side = local[axis] >= 0 ? 1 : -1;
  const outwardLocal: Vec3 = axis === 0
    ? [side, 0, 0]
    : axis === 1
      ? [0, side, 0]
      : [0, 0, side];
  const outward = rotateVec3(boxRotation, outwardLocal);
  const normal: Vec3 = [-outward[0], -outward[1], -outward[2]];
  const faceLocal: Vec3 = axis === 0
    ? [side * halfExtents[0], local[1], local[2]]
    : axis === 1
      ? [local[0], side * halfExtents[1], local[2]]
      : [local[0], local[1], side * halfExtents[2]];
  const rotatedFace = rotateVec3(boxRotation, faceLocal);
  return {
    normal,
    depth: Math.max(0, faceDistance + radius),
    point: [
      boxPosition[0] + rotatedFace[0],
      boxPosition[1] + rotatedFace[1],
      boxPosition[2] + rotatedFace[2],
    ],
  };
}

function boxAxes(rotation: Quat): [Vec3, Vec3, Vec3] {
  return [
    rotateVec3(rotation, UNIT_X),
    rotateVec3(rotation, UNIT_Y),
    rotateVec3(rotation, UNIT_Z),
  ];
}

function boxBoxContact(
  posA: Vec3,
  rotA: Quat,
  halfA: Vec3,
  posB: Vec3,
  rotB: Quat,
  halfB: Vec3,
  tolerance: number,
): ShapeContact | null {
  const axesA = boxAxes(rotA);
  const axesB = boxAxes(rotB);
  const delta = subVec3(posB, posA);
  const candidates: Vec3[] = [...axesA, ...axesB];
  for (const axisA of axesA) {
    for (const axisB of axesB) {
      const cross = crossVec3(axisA, axisB);
      const length = lengthVec3(cross);
      if (length > 1e-9) {
        candidates.push([cross[0] / length, cross[1] / length, cross[2] / length]);
      }
    }
  }
  let bestOverlap = Number.POSITIVE_INFINITY;
  let bestAxis: Vec3 = UNIT_X;
  for (const axis of candidates) {
    const extentA =
      Math.abs(dotVec3(axis, axesA[0])) * halfA[0] +
      Math.abs(dotVec3(axis, axesA[1])) * halfA[1] +
      Math.abs(dotVec3(axis, axesA[2])) * halfA[2];
    const extentB =
      Math.abs(dotVec3(axis, axesB[0])) * halfB[0] +
      Math.abs(dotVec3(axis, axesB[1])) * halfB[1] +
      Math.abs(dotVec3(axis, axesB[2])) * halfB[2];
    const signedDistance = dotVec3(delta, axis);
    const overlap = extentA + extentB - Math.abs(signedDistance);
    if (overlap < -tolerance) {
      return null;
    }
    if (overlap < bestOverlap) {
      bestOverlap = overlap;
      bestAxis = signedDistance < 0 ? negateVec3(axis) : axis;
    }
  }
  const depth = Math.max(0, bestOverlap);
  const supportA = supportWorld(
    { type: "box", halfExtents: halfA },
    posA,
    rotA,
    bestAxis,
  );
  const supportB = supportWorld(
    { type: "box", halfExtents: halfB },
    posB,
    rotB,
    negateVec3(bestAxis),
  );
  return {
    normal: bestAxis,
    depth,
    point: [
      (supportA[0] + supportB[0]) * 0.5,
      (supportA[1] + supportB[1]) * 0.5,
      (supportA[2] + supportB[2]) * 0.5,
    ],
  };
}

function capsuleSegment(
  position: Vec3,
  rotation: Quat,
  halfHeight: number,
): [Vec3, Vec3] {
  const axis = rotateVec3(rotation, [0, halfHeight, 0]);
  return [
    [position[0] - axis[0], position[1] - axis[1], position[2] - axis[2]],
    [position[0] + axis[0], position[1] + axis[1], position[2] + axis[2]],
  ];
}

function closestOnSegmentToPoint(a: Vec3, b: Vec3, point: Vec3): Vec3 {
  const ab = subVec3(b, a);
  const denominator = lengthSquaredVec3(ab);
  if (!(denominator > 1e-24)) {
    return a;
  }
  const t = clamp(dotVec3(subVec3(point, a), ab) / denominator, 0, 1);
  return [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
}

function closestBetweenSegments(
  p1: Vec3,
  q1: Vec3,
  p2: Vec3,
  q2: Vec3,
): [Vec3, Vec3] {
  const d1 = subVec3(q1, p1);
  const d2 = subVec3(q2, p2);
  const r = subVec3(p1, p2);
  const a = dotVec3(d1, d1);
  const e = dotVec3(d2, d2);
  const f = dotVec3(d2, r);
  let s = 0;
  let t = 0;
  if (a <= 1e-24 && e <= 1e-24) {
    return [p1, p2];
  }
  if (a <= 1e-24) {
    t = clamp(f / e, 0, 1);
  } else {
    const c = dotVec3(d1, r);
    if (e <= 1e-24) {
      s = clamp(-c / a, 0, 1);
    } else {
      const b = dotVec3(d1, d2);
      const denominator = a * e - b * b;
      if (denominator > 1e-24) {
        s = clamp((b * f - c * e) / denominator, 0, 1);
      } else {
        s = 0;
      }
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }
  const c1: Vec3 = [p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s];
  const c2: Vec3 = [p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t];
  return [c1, c2];
}

function capsuleSphereContact(
  capsulePos: Vec3,
  capsuleRot: Quat,
  radius: number,
  halfHeight: number,
  spherePos: Vec3,
  sphereRadius: number,
  tolerance: number,
): ShapeContact | null {
  const [a, b] = capsuleSegment(capsulePos, capsuleRot, halfHeight);
  const closest = closestOnSegmentToPoint(a, b, spherePos);
  const delta = subVec3(spherePos, closest);
  const distance = lengthVec3(delta);
  if (distance > radius + sphereRadius + tolerance) {
    return null;
  }
  const normal = normalizeVec3(delta, normalizeVec3(subVec3(spherePos, capsulePos), UNIT_X));
  const depth = Math.max(0, radius + sphereRadius - distance);
  return {
    normal,
    depth,
    point: [
      closest[0] + normal[0] * (radius - depth * 0.5),
      closest[1] + normal[1] * (radius - depth * 0.5),
      closest[2] + normal[2] * (radius - depth * 0.5),
    ],
  };
}

function capsuleCapsuleContact(
  posA: Vec3,
  rotA: Quat,
  radiusA: number,
  halfA: number,
  posB: Vec3,
  rotB: Quat,
  radiusB: number,
  halfB: number,
  tolerance: number,
): ShapeContact | null {
  const [a0, a1] = capsuleSegment(posA, rotA, halfA);
  const [b0, b1] = capsuleSegment(posB, rotB, halfB);
  const [pointA, pointB] = closestBetweenSegments(a0, a1, b0, b1);
  const delta = subVec3(pointB, pointA);
  const distance = lengthVec3(delta);
  if (distance > radiusA + radiusB + tolerance) {
    return null;
  }
  const normal = normalizeVec3(
    delta,
    normalizeVec3(subVec3(posB, posA), UNIT_X),
  );
  const depth = Math.max(0, radiusA + radiusB - distance);
  return {
    normal,
    depth,
    point: [
      pointA[0] + normal[0] * (radiusA - depth * 0.5),
      pointA[1] + normal[1] * (radiusA - depth * 0.5),
      pointA[2] + normal[2] * (radiusA - depth * 0.5),
    ],
  };
}

function segmentTriangleIntersection(
  origin: Vec3,
  target: Vec3,
  a: Vec3,
  b: Vec3,
  c: Vec3,
  tolerance: number,
): Vec3 | null {
  const direction = subVec3(target, origin);
  const edge1 = subVec3(b, a);
  const edge2 = subVec3(c, a);
  const p = crossVec3(direction, edge2);
  const determinant = dotVec3(edge1, p);
  if (Math.abs(determinant) <= tolerance) {
    return null;
  }
  const inverse = 1 / determinant;
  const tvec = subVec3(origin, a);
  const u = dotVec3(tvec, p) * inverse;
  if (u < -tolerance || u > 1 + tolerance) {
    return null;
  }
  const q = crossVec3(tvec, edge1);
  const v = dotVec3(direction, q) * inverse;
  if (v < -tolerance || u + v > 1 + tolerance) {
    return null;
  }
  const t = dotVec3(edge2, q) * inverse;
  if (t < -tolerance || t > 1 + tolerance) {
    return null;
  }
  return [
    origin[0] + direction[0] * t,
    origin[1] + direction[1] * t,
    origin[2] + direction[2] * t,
  ];
}

function pointInTriangle3D(
  point: Vec3,
  a: Vec3,
  b: Vec3,
  c: Vec3,
  tolerance: number,
): boolean {
  const normal = crossVec3(subVec3(b, a), subVec3(c, a));
  const length = lengthVec3(normal);
  if (!(length > 1e-15)) {
    return false;
  }
  const unit: Vec3 = [normal[0] / length, normal[1] / length, normal[2] / length];
  if (Math.abs(dotVec3(subVec3(point, a), unit)) > tolerance) {
    return false;
  }
  const c0 = crossVec3(subVec3(b, a), subVec3(point, a));
  const c1 = crossVec3(subVec3(c, b), subVec3(point, b));
  const c2 = crossVec3(subVec3(a, c), subVec3(point, c));
  return dotVec3(c0, unit) >= -tolerance && dotVec3(c1, unit) >= -tolerance && dotVec3(c2, unit) >= -tolerance;
}

/**
 * O(1): separating-axis test for two triangles. Tests the two face normals and the nine edge
 * cross products, returning penetration depth and a representative contact point.
 */
export function triangleTriangleContact(
  triA: readonly Vec3[],
  triB: readonly Vec3[],
  tolerance = 1e-9,
  centerA?: Vec3,
  centerB?: Vec3,
): ShapeContact | null {
  const a0 = triA[0] as Vec3;
  const a1 = triA[1] as Vec3;
  const a2 = triA[2] as Vec3;
  const b0 = triB[0] as Vec3;
  const b1 = triB[1] as Vec3;
  const b2 = triB[2] as Vec3;
  const edgesA: Vec3[] = [subVec3(a1, a0), subVec3(a2, a1), subVec3(a0, a2)];
  const edgesB: Vec3[] = [subVec3(b1, b0), subVec3(b2, b1), subVec3(b0, b2)];
  const normalA = crossVec3(edgesA[0], edgesA[1]);
  const normalB = crossVec3(edgesB[0], edgesB[1]);
  const axes: Vec3[] = [];
  if (lengthVec3(normalA) > 1e-12) axes.push(normalizeVec3(normalA));
  if (lengthVec3(normalB) > 1e-12) axes.push(normalizeVec3(normalB));
  for (const edgeA of edgesA) {
    for (const edgeB of edgesB) {
      const axis = crossVec3(edgeA, edgeB);
      if (lengthVec3(axis) > 1e-12) {
        axes.push(normalizeVec3(axis));
      }
    }
  }
  if (axes.length === 0) {
    return null;
  }
  const centroidA = centerA ?? [
    (a0[0] + a1[0] + a2[0]) / 3,
    (a0[1] + a1[1] + a2[1]) / 3,
    (a0[2] + a1[2] + a2[2]) / 3,
  ];
  const centroidB = centerB ?? [
    (b0[0] + b1[0] + b2[0]) / 3,
    (b0[1] + b1[1] + b2[1]) / 3,
    (b0[2] + b1[2] + b2[2]) / 3,
  ];
  const delta = subVec3(centroidB, centroidA);
  let bestOverlap = Number.POSITIVE_INFINITY;
  let bestAxis: Vec3 = axes[0] as Vec3;
  const project = (vertices: readonly Vec3[], axis: Vec3): [number, number] => {
    let min = dotVec3(vertices[0] as Vec3, axis);
    let max = min;
    for (let index = 1; index < vertices.length; index++) {
      const value = dotVec3(vertices[index] as Vec3, axis);
      if (value < min) min = value;
      if (value > max) max = value;
    }
    return [min, max];
  };
  for (const axis of axes) {
    const [minA, maxA] = project(triA, axis);
    const [minB, maxB] = project(triB, axis);
    const overlap = Math.min(maxA, maxB) - Math.max(minA, minB);
    if (overlap < -tolerance) {
      return null;
    }
    if (overlap < bestOverlap) {
      bestOverlap = overlap;
      const signed = dotVec3(delta, axis);
      bestAxis = signed < 0 ? negateVec3(axis) : axis;
    }
  }
  const points: Vec3[] = [];
  const edges: Array<[Vec3, Vec3]> = [
    [a0, a1],
    [a1, a2],
    [a2, a0],
  ];
  for (const [start, end] of edges) {
    const hit = segmentTriangleIntersection(start, end, b0, b1, b2, tolerance);
    if (hit !== null) points.push(hit);
  }
  const triangleEdgesB: Array<[Vec3, Vec3]> = [
    [b0, b1],
    [b1, b2],
    [b2, b0],
  ];
  for (const [start, end] of triangleEdgesB) {
    const hit = segmentTriangleIntersection(start, end, a0, a1, a2, tolerance);
    if (hit !== null) points.push(hit);
  }
  if (points.length === 0) {
    for (const vertex of triA) {
      if (pointInTriangle3D(vertex, b0, b1, b2, tolerance)) points.push(vertex);
    }
    for (const vertex of triB) {
      if (pointInTriangle3D(vertex, a0, a1, a2, tolerance)) points.push(vertex);
    }
  }
  let point: Vec3;
  if (points.length > 0) {
    let x = 0;
    let y = 0;
    let z = 0;
    for (const candidate of points) {
      x += candidate[0];
      y += candidate[1];
      z += candidate[2];
    }
    point = [x / points.length, y / points.length, z / points.length];
  } else {
    point = [
      (centroidA[0] + centroidB[0]) * 0.5,
      (centroidA[1] + centroidB[1]) * 0.5,
      (centroidA[2] + centroidB[2]) * 0.5,
    ];
  }
  return {
    normal: bestAxis,
    depth: Math.max(0, bestOverlap),
    point,
  };
}

export function collideConvexShapes(
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
  tolerance: number,
): ShapeContact | null {
  if (shapeA.type === "sphere" && shapeB.type === "sphere") {
    return sphereSphereContact(posA, shapeA.radius, posB, shapeB.radius, tolerance);
  }
  if (shapeA.type === "sphere" && shapeB.type === "box") {
    return sphereBoxContact(posA, shapeA.radius, posB, rotB, shapeB.halfExtents, tolerance);
  }
  if (shapeA.type === "box" && shapeB.type === "sphere") {
    const result = sphereBoxContact(posB, shapeB.radius, posA, rotA, shapeA.halfExtents, tolerance);
    if (result === null) return null;
    return {
      normal: negateVec3(result.normal),
      depth: result.depth,
      point: result.point,
    };
  }
  if (shapeA.type === "box" && shapeB.type === "box") {
    return boxBoxContact(posA, rotA, shapeA.halfExtents, posB, rotB, shapeB.halfExtents, tolerance);
  }
  if (shapeA.type === "capsule" && shapeB.type === "sphere") {
    return capsuleSphereContact(
      posA,
      rotA,
      shapeA.radius,
      shapeA.halfHeight,
      posB,
      shapeB.radius,
      tolerance,
    );
  }
  if (shapeA.type === "sphere" && shapeB.type === "capsule") {
    const result = capsuleSphereContact(
      posB,
      rotB,
      shapeB.radius,
      shapeB.halfHeight,
      posA,
      shapeA.radius,
      tolerance,
    );
    if (result === null) return null;
    return {
      normal: negateVec3(result.normal),
      depth: result.depth,
      point: result.point,
    };
  }
  if (shapeA.type === "capsule" && shapeB.type === "capsule") {
    return capsuleCapsuleContact(
      posA,
      rotA,
      shapeA.radius,
      shapeA.halfHeight,
      posB,
      rotB,
      shapeB.radius,
      shapeB.halfHeight,
      tolerance,
    );
  }
  if (shapeA.type === "triangle" && shapeB.type === "triangle") {
    const worldA = shapeA.vertices.map((vertex) => addRotated(posA, rotA, vertex));
    const worldB = shapeB.vertices.map((vertex) => addRotated(posB, rotB, vertex));
    return triangleTriangleContact(worldA, worldB, tolerance, posA, posB);
  }
  const gjk = gjkDetailed(shapeA, posA, rotA, shapeB, posB, rotB, Math.max(tolerance, 1e-10));
  if (!gjk.intersects) {
    return null;
  }
  const penetration = epaPenetration(
    shapeA,
    posA,
    rotA,
    shapeB,
    posB,
    rotB,
    gjk.simplex,
    Math.max(tolerance, 1e-8),
  );
  if (penetration !== null) {
    return {
      normal: penetration.normal,
      depth: penetration.depth,
      point: penetration.point,
    };
  }
  return {
    normal: normalizeVec3(subVec3(posB, posA), UNIT_X),
    depth: 0,
    point: [
      (gjk.pointA[0] + gjk.pointB[0]) * 0.5,
      (gjk.pointA[1] + gjk.pointB[1]) * 0.5,
      (gjk.pointA[2] + gjk.pointB[2]) * 0.5,
    ],
  };
}

function addRotated(position: Vec3, rotation: Quat, local: Vec3): Vec3 {
  const rotated = rotateVec3(rotation, local);
  return [position[0] + rotated[0], position[1] + rotated[1], position[2] + rotated[2]];
}

function meshWorldTriangles(
  shape: Extract<CollisionShape, { type: "mesh" }>,
  position: Vec3,
  rotation: Quat,
): Array<[Vec3, Vec3, Vec3]> {
  const vertices = shape.vertices.map((vertex) => addRotated(position, rotation, vertex));
  const triangles: Array<[Vec3, Vec3, Vec3]> = [];
  for (const [i0, i1, i2] of shape.triangles) {
    triangles.push([
      vertices[i0] as Vec3,
      vertices[i1] as Vec3,
      vertices[i2] as Vec3,
    ]);
  }
  return triangles;
}

function keepDeepest(
  best: ShapeContact | null,
  candidate: ShapeContact | null,
): ShapeContact | null {
  if (candidate === null) return best;
  if (best === null || candidate.depth > best.depth) return candidate;
  return best;
}

/**
 * O(T): brute-force mesh vs convex narrow phase. The solver uses a per-mesh BVH to prune triangles
 * instead; this helper is the differential reference and the standalone fallback.
 */
function meshConvexContact(
  mesh: Extract<CollisionShape, { type: "mesh" }>,
  meshPos: Vec3,
  meshRot: Quat,
  other: CollisionShape,
  otherPos: Vec3,
  otherRot: Quat,
  tolerance: number,
): ShapeContact | null {
  let best: ShapeContact | null = null;
  for (const [a, b, c] of meshWorldTriangles(mesh, meshPos, meshRot)) {
    const triangle: CollisionShape = { type: "triangle", vertices: [a, b, c] };
    const candidate = collideConvexShapes(
      triangle,
      ZERO,
      [0, 0, 0, 1],
      other,
      otherPos,
      otherRot,
      tolerance,
    );
    best = keepDeepest(best, candidate);
  }
  return best;
}

/**
 * O(1)–O(iterations) for convex primitives, O(T) for meshes: exact narrow-phase contact test.
 * Shapes are convex unless `type === "mesh"`; meshes decompose into triangles (through the solver's
 * per-mesh BVH, or a linear scan here). Returns `null` when separated.
 */
export function collideShapes(
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
  tolerance = 1e-9,
): ShapeContact | null {
  if (shapeA.type !== "mesh" && shapeB.type !== "mesh") {
    return collideConvexShapes(shapeA, posA, rotA, shapeB, posB, rotB, tolerance);
  }
  if (shapeA.type === "mesh" && shapeB.type === "mesh") {
    const trianglesA = meshWorldTriangles(shapeA, posA, rotA);
    const trianglesB = meshWorldTriangles(shapeB, posB, rotB);
    let best: ShapeContact | null = null;
    for (const triA of trianglesA) {
      for (const triB of trianglesB) {
        const candidate = triangleTriangleContact(triA, triB, tolerance, posA, posB);
        best = keepDeepest(best, candidate);
      }
    }
    return best;
  }
  if (shapeA.type === "mesh") {
    return meshConvexContact(shapeA, posA, rotA, shapeB, posB, rotB, tolerance);
  }
  const meshB = shapeB as Extract<CollisionShape, { type: "mesh" }>;
  const result = meshConvexContact(
    meshB,
    posB,
    rotB,
    shapeA,
    posA,
    rotA,
    tolerance,
  );
  if (result === null) return null;
  return {
    normal: negateVec3(result.normal),
    depth: result.depth,
    point: result.point,
  };
}

/** O(iterations): penetration depth and normal between two overlapping convex shapes via EPA. */
export function convexPenetration(
  shapeA: CollisionShape,
  posA: Vec3,
  rotA: Quat,
  shapeB: CollisionShape,
  posB: Vec3,
  rotB: Quat,
  tolerance = 1e-8,
): PenetrationResult | null {
  const gjk = gjkDetailed(shapeA, posA, rotA, shapeB, posB, rotB, tolerance);
  if (!gjk.intersects) {
    return null;
  }
  return epaPenetration(
    shapeA,
    posA,
    rotA,
    shapeB,
    posB,
    rotB,
    gjk.simplex,
    tolerance,
  );
}
