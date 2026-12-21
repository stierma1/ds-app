import { BinaryHeap } from "../../heaps/index.ts";
import { ArrayList } from "../../lists/index.ts";
import {
  distanceSquared3D,
  readPoints2D,
  readPoints3D,
  signedRingArea,
} from "./geometry.ts";
import { orient2dSign, orient3dSign } from "./predicates.ts";
import type {
  ConvexHull3D,
  ConvexHull3DFace,
  ConvexHullOptions,
  Point2D,
  Point3D,
} from "./types.ts";

function comparePoints(a: Point2D, b: Point2D): number {
  return a[0] - b[0] || a[1] - b[1];
}

/** O(n log n): sorts, deduplicates, and keeps the first occurrence of each coordinate. */
function sortedUniquePoints(points: readonly Point2D[]): Point2D[] {
  const sorted = points
    .map((point) => [point[0], point[1]] as Point2D)
    .sort(comparePoints);
  const unique: Point2D[] = [];
  for (const point of sorted) {
    const previous = unique[unique.length - 1];
    if (previous === undefined || previous[0] !== point[0] || previous[1] !== point[1]) {
      unique.push(point);
    }
  }
  return unique;
}

/**
 * O(n log n): Andrew's monotone chain. The lower and upper hulls are built as stacks
 * (`ArrayList`), each point pushed and popped at most once. Collinear boundary points are removed
 * with a strict turn test unless `includeCollinear` is requested.
 */
function monotoneChain(
  points: readonly Point2D[],
  includeCollinear: boolean,
): Point2D[] {
  const sorted = sortedUniquePoints(points);
  if (sorted.length <= 1) {
    return sorted;
  }
  const lower = new ArrayList<Point2D>();
  for (const point of sorted) {
    while (lower.size >= 2) {
      const c = lower.get(lower.size - 1) as Point2D;
      const b = lower.get(lower.size - 2) as Point2D;
      const turn = orient2dSign(b, c, point);
      if (includeCollinear ? turn < 0 : turn <= 0) {
        lower.remove(lower.size - 1);
      } else {
        break;
      }
    }
    lower.push(point);
  }
  const upper = new ArrayList<Point2D>();
  for (let index = sorted.length - 1; index >= 0; index--) {
    const point = sorted[index] as Point2D;
    while (upper.size >= 2) {
      const c = upper.get(upper.size - 1) as Point2D;
      const b = upper.get(upper.size - 2) as Point2D;
      const turn = orient2dSign(b, c, point);
      if (includeCollinear ? turn < 0 : turn <= 0) {
        upper.remove(upper.size - 1);
      } else {
        break;
      }
    }
    upper.push(point);
  }
  const hull: Point2D[] = [];
  for (let index = 0; index < lower.size - 1; index++) {
    hull.push(lower.get(index) as Point2D);
  }
  for (let index = 0; index < upper.size - 1; index++) {
    hull.push(upper.get(index) as Point2D);
  }
  if (!includeCollinear) {
    return hull;
  }
  // When every point is collinear, the strict lower and upper chains both contain the interior
  // points; keep the first occurrence of each coordinate.
  const seen = new Set<string>();
  const unique: Point2D[] = [];
  for (const point of hull) {
    const key = `${point[0]},${point[1]}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(point);
    }
  }
  return unique;
}

/**
 * Expected O(n log n): QuickHull for the left side of the directed line `a -> b`. Random input
 * orders discard most points in the first partition; the worst case is O(n²) on adversarial
 * inputs. Recursion is encoded with an explicit frame stack so depth is bounded by hull chain
 * length.
 */
function quickHullSide(
  candidates: readonly Point2D[],
  a: Point2D,
  b: Point2D,
  includeCollinear: boolean,
): Point2D[] {
  interface Frame {
    a: Point2D;
    b: Point2D;
    points: Point2D[];
    stage: 0 | 1 | 2;
    best: Point2D | null;
    collinear: Point2D[];
    left: Point2D[];
    right: Point2D[];
  }
  const ordered: Point2D[] = [];
  const work: Frame[] = [
    {
      a,
      b,
      points: [...candidates],
      stage: 0,
      best: null,
      collinear: [],
      left: [],
      right: [],
    },
  ];
  while (work.length > 0) {
    const frame = work[work.length - 1] as Frame;
    if (frame.stage === 0) {
      let bestPoint: Point2D | null = null;
      let bestArea = 0;
      for (const point of frame.points) {
        const turn = orient2dSign(frame.a, frame.b, point);
        if (turn > 0) {
          const area = Math.abs(
            (frame.b[0] - frame.a[0]) * (point[1] - frame.a[1]) -
              (frame.b[1] - frame.a[1]) * (point[0] - frame.a[0]),
          );
          if (area > bestArea) {
            bestArea = area;
            bestPoint = point;
          }
        } else if (turn === 0 && includeCollinear) {
          frame.collinear.push(point);
        }
      }
      frame.best = bestPoint;
      if (bestPoint === null) {
        if (includeCollinear && frame.collinear.length > 0) {
          const dx = frame.b[0] - frame.a[0];
          const dy = frame.b[1] - frame.a[1];
          const lengthSquared = dx * dx + dy * dy;
          frame.collinear.sort((p, q) => {
            const tp =
              ((p[0] - frame.a[0]) * dx + (p[1] - frame.a[1]) * dy) /
              lengthSquared;
            const tq =
              ((q[0] - frame.a[0]) * dx + (q[1] - frame.a[1]) * dy) /
              lengthSquared;
            return tp - tq;
          });
          for (const point of frame.collinear) {
            const onEndpoint =
              (point[0] === frame.a[0] && point[1] === frame.a[1]) ||
              (point[0] === frame.b[0] && point[1] === frame.b[1]);
            if (!onEndpoint) {
              ordered.push(point);
            }
          }
        }
        work.pop();
        continue;
      }
      for (const point of frame.points) {
        if (point === bestPoint) {
          continue;
        }
        if (orient2dSign(frame.a, bestPoint, point) > 0) {
          frame.left.push(point);
        } else if (orient2dSign(bestPoint, frame.b, point) > 0) {
          frame.right.push(point);
        }
      }
      frame.stage = 1;
      work.push({
        a: frame.a,
        b: bestPoint,
        points: frame.left,
        stage: 0,
        best: null,
        collinear: [],
        left: [],
        right: [],
      });
    } else if (frame.stage === 1) {
      const bestPoint = frame.best as Point2D;
      ordered.push(bestPoint);
      frame.stage = 2;
      work.push({
        a: bestPoint,
        b: frame.b,
        points: frame.right,
        stage: 0,
        best: null,
        collinear: [],
        left: [],
        right: [],
      });
    } else {
      work.pop();
    }
  }
  return ordered;
}

function canonicalHull(hull: Point2D[]): Point2D[] {
  if (hull.length <= 1) {
    return hull;
  }
  const cleaned: Point2D[] = [];
  const seen = new Set<string>();
  for (const point of hull) {
    const key = `${point[0]},${point[1]}`;
    if (!seen.has(key)) {
      seen.add(key);
      cleaned.push(point);
    }
  }
  if (
    cleaned.length > 1 &&
    cleaned[0]?.[0] === cleaned[cleaned.length - 1]?.[0] &&
    cleaned[0]?.[1] === cleaned[cleaned.length - 1]?.[1]
  ) {
    cleaned.pop();
  }
  if (signedRingArea(cleaned) < 0) {
    cleaned.reverse();
  }
  let start = 0;
  for (let index = 1; index < cleaned.length; index++) {
    if (comparePoints(cleaned[index] as Point2D, cleaned[start] as Point2D) < 0) {
      start = index;
    }
  }
  return [...cleaned.slice(start), ...cleaned.slice(0, start)].map(
    (point) => [point[0], point[1]] as Point2D,
  );
}

/** O(n log n): QuickHull wrapper returning the same counterclockwise hull as monotone chain. */
function quickHull(
  points: readonly Point2D[],
  includeCollinear: boolean,
): Point2D[] {
  const sorted = sortedUniquePoints(points);
  if (sorted.length <= 1) {
    return sorted;
  }
  let left = sorted[0] as Point2D;
  let right = sorted[sorted.length - 1] as Point2D;
  if (left[0] === right[0] && left[1] === right[1]) {
    return [left];
  }
  const leftSide: Point2D[] = [];
  const rightSide: Point2D[] = [];
  for (const point of sorted) {
    if (
      (point[0] === left[0] && point[1] === left[1]) ||
      (point[0] === right[0] && point[1] === right[1])
    ) {
      continue;
    }
    const turn = orient2dSign(left, right, point);
    if (turn > 0) {
      leftSide.push(point);
    } else if (turn < 0) {
      rightSide.push(point);
    } else if (includeCollinear) {
      leftSide.push(point);
      rightSide.push(point);
    }
  }
  const upper = quickHullSide(leftSide, left, right, includeCollinear);
  const lower = quickHullSide(rightSide, right, left, includeCollinear);
  const hull = [left, ...upper, right, ...lower];
  return canonicalHull(hull);
}

/**
 * O(n log n): convex hull of planar points in counterclockwise order, without a repeated closing
 * point. Uses Andrew's monotone chain by default and QuickHull when selected; both share the exact
 * orientation predicate, so degenerate/collinear inputs agree. Collinear points on hull edges are
 * dropped unless `includeCollinear` is true. Fewer than three non-collinear points produce the
 * one or two extreme points.
 */
export function convexHull(
  points: Iterable<Point2D>,
  options: ConvexHullOptions = {},
): Point2D[] {
  const input = readPoints2D(points);
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("convexHull options must be an object");
  }
  const algorithm = options.algorithm ?? "monotone-chain";
  if (algorithm !== "monotone-chain" && algorithm !== "quickhull") {
    throw new TypeError(`unknown hull algorithm ${String(algorithm)}`);
  }
  const includeCollinear = options.includeCollinear ?? false;
  if (typeof includeCollinear !== "boolean") {
    throw new TypeError("includeCollinear must be a boolean");
  }
  const hull =
    algorithm === "quickhull"
      ? quickHull(input, includeCollinear)
      : monotoneChain(input, includeCollinear);
  return hull.map((point) => [point[0], point[1]] as Point2D);
}

/** Alias for {@link convexHull} with the QuickHull algorithm selected. */
export function convexHullQuickhull(
  points: Iterable<Point2D>,
  options: Omit<ConvexHullOptions, "algorithm"> = {},
): Point2D[] {
  return convexHull(points, { ...options, algorithm: "quickhull" });
}

function orient3dValue(
  a: Point3D,
  b: Point3D,
  c: Point3D,
  d: Point3D,
): number {
  const bx = b[0] - a[0];
  const by = b[1] - a[1];
  const bz = b[2] - a[2];
  const cx = c[0] - a[0];
  const cy = c[1] - a[1];
  const cz = c[2] - a[2];
  const dx = d[0] - a[0];
  const dy = d[1] - a[1];
  const dz = d[2] - a[2];
  return (
    dx * (by * cz - bz * cy) +
    dy * (bz * cx - bx * cz) +
    dz * (bx * cy - by * cx)
  );
}

interface Face3D {
  readonly vertices: [number, number, number];
  alive: boolean;
  conflicts: number[];
  maxDistance: number;
}

function edgeKey3D(a: number, b: number): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

/**
 * Expected O(n log n), O(n²) worst: 3D QuickHull. The hull is maintained as a triangle mesh with
 * face adjacency indexed by undirected edges; each unprocessed point sits in the conflict list of
 * one visible face, and faces are processed farthest-first from a Part 6 `BinaryHeap`. A conflict
 * list point is reassigned only to the new faces created over the horizon of the deleted cap, so
 * the total expected work is linear per insertion level. Coplanar or collinear inputs return no
 * faces.
 */
export function convexHull3D(points: Iterable<Point3D>): ConvexHull3D {
  const input = readPoints3D(points);
  const unique: Point3D[] = [];
  const seen = new Set<string>();
  for (const point of input) {
    const key = `${point[0]},${point[1]},${point[2]}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(point);
    }
  }
  if (unique.length < 4) {
    return { vertices: unique, faces: [], edges: [], volume: 0 };
  }
  // Initial tetrahedron: extreme pair, farthest from the line, farthest from the plane.
  let i0 = 0;
  for (let index = 1; index < unique.length; index++) {
    const point = unique[index] as Point3D;
    const best = unique[i0] as Point3D;
    if (
      point[0] < best[0] ||
      (point[0] === best[0] &&
        (point[1] < best[1] ||
          (point[1] === best[1] && point[2] < best[2])))
    ) {
      i0 = index;
    }
  }
  let i1 = -1;
  let farthest = -1;
  for (let index = 0; index < unique.length; index++) {
    if (index === i0) continue;
    const distance = distanceSquared3D(
      unique[i0] as Point3D,
      unique[index] as Point3D,
    );
    if (distance > farthest) {
      farthest = distance;
      i1 = index;
    }
  }
  if (i1 < 0 || farthest <= 0) {
    return { vertices: unique, faces: [], edges: [], volume: 0 };
  }
  let i2 = -1;
  let bestArea = 0;
  const p0 = unique[i0] as Point3D;
  const p1 = unique[i1] as Point3D;
  for (let index = 0; index < unique.length; index++) {
    if (index === i0 || index === i1) continue;
    // Distance from the line uses cross product magnitude squared.
    const ux = p1[0] - p0[0];
    const uy = p1[1] - p0[1];
    const uz = p1[2] - p0[2];
    const vx = (unique[index] as Point3D)[0] - p0[0];
    const vy = (unique[index] as Point3D)[1] - p0[1];
    const vz = (unique[index] as Point3D)[2] - p0[2];
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    const crossSquared = cx * cx + cy * cy + cz * cz;
    if (crossSquared > bestArea) {
      bestArea = crossSquared;
      i2 = index;
    }
  }
  if (i2 < 0 || bestArea === 0) {
    return { vertices: unique, faces: [], edges: [], volume: 0 };
  }
  let i3 = -1;
  let bestVolume = 0;
  const p2 = unique[i2] as Point3D;
  for (let index = 0; index < unique.length; index++) {
    if (index === i0 || index === i1 || index === i2) continue;
    const side = orient3dSign(p0, p1, p2, unique[index] as Point3D);
    if (side === 0) continue;
    const volume = Math.abs(
      orient3dValue(p0, p1, p2, unique[index] as Point3D),
    );
    if (volume > bestVolume) {
      bestVolume = volume;
      i3 = index;
    }
  }
  if (i3 < 0 || bestVolume === 0) {
    return { vertices: unique, faces: [], edges: [], volume: 0 };
  }
  const p3 = unique[i3] as Point3D;
  const interior: Point3D = [
    (p0[0] + p1[0] + p2[0] + p3[0]) / 4,
    (p0[1] + p1[1] + p2[1] + p3[1]) / 4,
    (p0[2] + p1[2] + p2[2] + p3[2]) / 4,
  ];
  const faces: Face3D[] = [];
  const edgeFaces = new Map<string, Set<number>>();
  const addFace = (a: number, b: number, c: number): number => {
    let pa = unique[a] as Point3D;
    let pb = unique[b] as Point3D;
    let pc = unique[c] as Point3D;
    if (orient3dSign(pa, pb, pc, interior) > 0) {
      const swap = b;
      b = c;
      c = swap;
      pb = unique[b] as Point3D;
      pc = unique[c] as Point3D;
    }
    const id = faces.length;
    faces.push({
      vertices: [a, b, c],
      alive: true,
      conflicts: [],
      maxDistance: 0,
    });
    const keys: Array<[string, number, number]> = [
      [edgeKey3D(a, b), a, b],
      [edgeKey3D(b, c), b, c],
      [edgeKey3D(c, a), c, a],
    ];
    for (const [key] of keys) {
      let owners = edgeFaces.get(key);
      if (owners === undefined) {
        owners = new Set();
        edgeFaces.set(key, owners);
      }
      owners.add(id);
    }
    return id;
  };
  const removeFace = (id: number): void => {
    const face = faces[id] as Face3D;
    face.alive = false;
    const [a, b, c] = face.vertices;
    for (const key of [
      edgeKey3D(a, b),
      edgeKey3D(b, c),
      edgeKey3D(c, a),
    ]) {
      const owners = edgeFaces.get(key);
      if (owners !== undefined) {
        owners.delete(id);
        if (owners.size === 0) {
          edgeFaces.delete(key);
        }
      }
    }
  };

  addFace(i0, i1, i2);
  addFace(i0, i3, i1);
  addFace(i1, i3, i2);
  addFace(i2, i3, i0);

  interface FacePriority {
    readonly face: number;
    readonly priority: number;
  }
  const heap = new BinaryHeap<FacePriority>(
    (a, b) => b.priority - a.priority || a.face - b.face,
  );
  const initialFaces = new Set([i0, i1, i2, i3]);
  for (let index = 0; index < unique.length; index++) {
    if (initialFaces.has(index)) continue;
    const point = unique[index] as Point3D;
    let assigned = false;
    for (let faceId = 0; faceId < faces.length; faceId++) {
      const face = faces[faceId] as Face3D;
      const [a, b, c] = face.vertices;
      if (
        orient3dSign(
          unique[a] as Point3D,
          unique[b] as Point3D,
          unique[c] as Point3D,
          point,
        ) > 0
      ) {
        const distance = orient3dValue(
          unique[a] as Point3D,
          unique[b] as Point3D,
          unique[c] as Point3D,
          point,
        );
        face.conflicts.push(index);
        if (distance > face.maxDistance) {
          face.maxDistance = distance;
        }
        assigned = true;
        break;
      }
    }
    void assigned;
  }
  for (let faceId = 0; faceId < faces.length; faceId++) {
    const face = faces[faceId] as Face3D;
    if (face.conflicts.length > 0) {
      heap.push({ face: faceId, priority: face.maxDistance });
    }
  }

  while (true) {
    let item = heap.pop();
    while (item !== undefined) {
      const candidate = faces[item.face];
      if (
        candidate !== undefined &&
        candidate.alive &&
        candidate.conflicts.length > 0
      ) {
        break;
      }
      item = heap.pop();
    }
    if (item === undefined) {
      break;
    }
    const seedFace = faces[item.face] as Face3D;
    let apex = -1;
    let apexDistance = -1;
    for (const index of seedFace.conflicts) {
      const point = unique[index] as Point3D;
      const [a, b, c] = seedFace.vertices;
      if (
        orient3dSign(
          unique[a] as Point3D,
          unique[b] as Point3D,
          unique[c] as Point3D,
          point,
        ) <= 0
      ) {
        continue;
      }
      const distance = orient3dValue(
        unique[a] as Point3D,
        unique[b] as Point3D,
        unique[c] as Point3D,
        point,
      );
      if (distance > apexDistance) {
        apexDistance = distance;
        apex = index;
      }
    }
    if (apex < 0) {
      seedFace.conflicts = [];
      continue;
    }
    const apexPoint = unique[apex] as Point3D;
    // Flood-fill the visible cap across face adjacency.
    const visible = new Set<number>();
    const queue: number[] = [item.face];
    visible.add(item.face);
    while (queue.length > 0) {
      const faceId = queue.pop() as number;
      const face = faces[faceId] as Face3D;
      const [a, b, c] = face.vertices;
      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ] as Array<[number, number]>) {
        const owners = edgeFaces.get(edgeKey3D(u, v));
        if (owners === undefined) continue;
        for (const neighborId of owners) {
          if (neighborId === faceId || visible.has(neighborId)) continue;
          const neighbor = faces[neighborId] as Face3D;
          if (!neighbor.alive) continue;
          const [na, nb, nc] = neighbor.vertices;
          if (
            orient3dSign(
              unique[na] as Point3D,
              unique[nb] as Point3D,
              unique[nc] as Point3D,
              apexPoint,
            ) > 0
          ) {
            visible.add(neighborId);
            queue.push(neighborId);
          }
        }
      }
    }
    // Horizon edges: edges owned by exactly one visible face whose other owner is outside.
    const horizon = new Map<string, [number, number]>();
    const candidates = new Set<number>();
    for (const faceId of visible) {
      const face = faces[faceId] as Face3D;
      for (const index of face.conflicts) {
        if (index !== apex) {
          candidates.add(index);
        }
      }
      const [a, b, c] = face.vertices;
      for (const [u, v] of [
        [a, b],
        [b, c],
        [c, a],
      ] as Array<[number, number]>) {
        const key = edgeKey3D(u, v);
        const owners = edgeFaces.get(key);
        let outside = false;
        if (owners !== undefined) {
          for (const owner of owners) {
            if (!visible.has(owner)) {
              outside = true;
              break;
            }
          }
        }
        if (outside) {
          horizon.set(key, [u, v]);
        }
      }
    }
    for (const faceId of visible) {
      removeFace(faceId);
    }
    const newFaces: number[] = [];
    for (const [u, v] of horizon.values()) {
      const faceId = addFace(u, v, apex);
      newFaces.push(faceId);
    }
    for (const faceId of newFaces) {
      const face = faces[faceId] as Face3D;
      const [a, b, c] = face.vertices;
      for (const index of candidates) {
        const point = unique[index] as Point3D;
        if (
          orient3dSign(
            unique[a] as Point3D,
            unique[b] as Point3D,
            unique[c] as Point3D,
            point,
          ) > 0
        ) {
          const distance = orient3dValue(
            unique[a] as Point3D,
            unique[b] as Point3D,
            unique[c] as Point3D,
            point,
          );
          face.conflicts.push(index);
          if (distance > face.maxDistance) {
            face.maxDistance = distance;
          }
          break;
        }
      }
      if (face.conflicts.length > 0) {
        heap.push({ face: faceId, priority: face.maxDistance });
      }
    }
  }

  const aliveFaces = faces.filter((face) => face.alive);
  const vertexMap = new Map<number, number>();
  const vertices: Point3D[] = [];
  const remap = (index: number): number => {
    const existing = vertexMap.get(index);
    if (existing !== undefined) {
      return existing;
    }
    const next = vertices.length;
    vertexMap.set(index, next);
    vertices.push(unique[index] as Point3D);
    return next;
  };
  const outputFaces: ConvexHull3DFace[] = [];
  const edgeSet = new Set<string>();
  const edges: Array<[number, number]> = [];
  let volume = 0;
  for (const face of aliveFaces) {
    const [a, b, c] = face.vertices;
    for (const [u, v] of [
      [a, b],
      [b, c],
      [c, a],
    ] as Array<[number, number]>) {
      const key = edgeKey3D(u, v);
      if (!edgeSet.has(key)) {
        edgeSet.add(key);
        edges.push([u, v]);
      }
    }
    const pa = unique[a] as Point3D;
    const pb = unique[b] as Point3D;
    const pc = unique[c] as Point3D;
    const signed =
      pa[0] * (pb[1] * pc[2] - pb[2] * pc[1]) +
      pa[1] * (pb[2] * pc[0] - pb[0] * pc[2]) +
      pa[2] * (pb[0] * pc[1] - pb[1] * pc[0]);
    volume += signed / 6;
    const va = remap(a);
    const vb = remap(b);
    const vc = remap(c);
    outputFaces.push({
      vertices: [va, vb, vc],
      points: [
        [pa[0], pa[1], pa[2]],
        [pb[0], pb[1], pb[2]],
        [pc[0], pc[1], pc[2]],
      ],
    });
  }
  return {
    vertices,
    faces: outputFaces,
    edges: edges.map(([u, v]) => [remap(u), remap(v)] as [number, number]),
    volume: Math.abs(volume),
  };
}
