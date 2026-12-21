import {
  dotVec3,
  inverseRotateVec3,
  readVec3,
  rotateVec3,
} from "./math.ts";
import type {
  Aabb,
  BoxShape,
  CapsuleShape,
  CollisionShape,
  ConvexShape,
  MeshShape,
  Quat,
  SphereShape,
  TriangleShape,
  Vec3,
} from "./types.ts";

interface LocalCache {
  readonly bounds: Aabb;
  readonly radius: number;
}

const LOCAL_CACHE = new WeakMap<CollisionShape, LocalCache>();

function requireNumber(value: unknown, name: string, positive = true): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (positive ? value <= 0 : value < 0) {
    throw new RangeError(`${name} must be ${positive ? "positive" : "non-negative"}`);
  }
  return value;
}

function boundsOfPoints(points: readonly Vec3[]): Aabb {
  if (points.length === 0) {
    const zero: Vec3 = [0, 0, 0];
    return { min: zero, max: zero };
  }
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    if (point[0] < minX) minX = point[0];
    if (point[1] < minY) minY = point[1];
    if (point[2] < minZ) minZ = point[2];
    if (point[0] > maxX) maxX = point[0];
    if (point[1] > maxY) maxY = point[1];
    if (point[2] > maxZ) maxZ = point[2];
  }
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

function radiusOfBounds(bounds: Aabb): number {
  return Math.max(
    Math.hypot(bounds.min[0], bounds.min[1], bounds.min[2]),
    Math.hypot(bounds.max[0], bounds.max[1], bounds.max[2]),
  );
}

/** O(vertices): validates an array of local-space vertices. */
function readVertices(value: unknown, name: string): Vec3[] {
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array of 3-D vertices`);
  }
  const result: Vec3[] = [];
  for (let index = 0; index < value.length; index++) {
    result.push(readVec3(value[index], `${name}[${index}]`));
  }
  return result;
}

/**
 * O(vertices + triangles): validates a shape description and returns a normalized copy.
 * Vertices are copied; invalid dimensions, negative extents, and out-of-range mesh indices throw.
 */
export function normalizeShape(input: CollisionShape): CollisionShape {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("shape must be an object");
  }
  const type = (input as { type?: unknown }).type;
  switch (type) {
    case "sphere": {
      const radius = requireNumber((input as SphereShape).radius, "sphere.radius");
      return { type: "sphere", radius };
    }
    case "box": {
      const halfExtents = readVec3((input as BoxShape).halfExtents, "box.halfExtents");
      for (let axis = 0; axis < 3; axis++) {
        requireNumber(halfExtents[axis], `box.halfExtents[${axis}]`);
      }
      return { type: "box", halfExtents };
    }
    case "capsule": {
      const radius = requireNumber((input as CapsuleShape).radius, "capsule.radius");
      const halfHeight = requireNumber(
        (input as CapsuleShape).halfHeight,
        "capsule.halfHeight",
      );
      return { type: "capsule", radius, halfHeight };
    }
    case "convex": {
      const vertices = readVertices((input as ConvexShape).vertices, "convex.vertices");
      if (vertices.length === 0) {
        throw new RangeError("convex.vertices must contain at least one vertex");
      }
      return { type: "convex", vertices };
    }
    case "triangle": {
      const vertices = readVertices((input as TriangleShape).vertices, "triangle.vertices");
      if (vertices.length !== 3) {
        throw new RangeError("triangle.vertices must contain exactly three vertices");
      }
      return { type: "triangle", vertices };
    }
    case "mesh": {
      const vertices = readVertices((input as MeshShape).vertices, "mesh.vertices");
      const rawTriangles = (input as MeshShape).triangles;
      if (!Array.isArray(rawTriangles)) {
        throw new TypeError("mesh.triangles must be an array of index triples");
      }
      const triangles: Array<readonly [number, number, number]> = [];
      for (let index = 0; index < rawTriangles.length; index++) {
        const triangle = rawTriangles[index];
        if (!Array.isArray(triangle) || triangle.length !== 3) {
          throw new TypeError(`mesh.triangles[${index}] must be a 3-element array`);
        }
        for (let corner = 0; corner < 3; corner++) {
          const vertex = triangle[corner];
          if (
            typeof vertex !== "number" ||
            !Number.isInteger(vertex) ||
            vertex < 0 ||
            vertex >= vertices.length
          ) {
            throw new RangeError(
              `mesh.triangles[${index}][${corner}] is not a valid vertex index`,
            );
          }
        }
        triangles.push([
          triangle[0] as number,
          triangle[1] as number,
          triangle[2] as number,
        ]);
      }
      if (triangles.length > 0 && vertices.length < 3) {
        throw new RangeError("mesh with triangles needs at least three vertices");
      }
      return { type: "mesh", vertices, triangles };
    }
    default:
      throw new TypeError(`unknown collision shape type ${String(type)}`);
  }
}

/** O(1) cached after O(vertices): local-space AABB and bounding radius of a normalized shape. */
export function localShapeCache(shape: CollisionShape): LocalCache {
  const cached = LOCAL_CACHE.get(shape);
  if (cached !== undefined) {
    return cached;
  }
  let bounds: Aabb;
  let radius: number;
  switch (shape.type) {
    case "sphere": {
      const r = shape.radius;
      bounds = { min: [-r, -r, -r], max: [r, r, r] };
      radius = r;
      break;
    }
    case "box": {
      const h = shape.halfExtents;
      bounds = { min: [-h[0], -h[1], -h[2]], max: [h[0], h[1], h[2]] };
      radius = Math.hypot(h[0], h[1], h[2]);
      break;
    }
    case "capsule": {
      const r = shape.radius;
      const h = shape.halfHeight;
      bounds = { min: [-r, -h - r, -r], max: [r, h + r, r] };
      radius = h + r;
      break;
    }
    case "convex": {
      bounds = boundsOfPoints(shape.vertices);
      radius = radiusOfBounds(bounds);
      break;
    }
    case "triangle": {
      bounds = boundsOfPoints(shape.vertices);
      radius = radiusOfBounds(bounds);
      break;
    }
    case "mesh": {
      bounds = boundsOfPoints(shape.vertices);
      radius = radiusOfBounds(bounds);
      break;
    }
  }
  const entry = { bounds, radius };
  LOCAL_CACHE.set(shape, entry);
  return entry;
}

/** O(1): bounding radius around the shape origin. */
export function shapeBoundingRadius(shape: CollisionShape): number {
  return localShapeCache(shape).radius;
}

/** O(1) after local cache: conservative world-space AABB of a transformed shape. */
export function shapeWorldAabb(
  shape: CollisionShape,
  position: Vec3,
  rotation: Quat,
): Aabb {
  if (shape.type === "sphere") {
    const r = shape.radius;
    return {
      min: [position[0] - r, position[1] - r, position[2] - r],
      max: [position[0] + r, position[1] + r, position[2] + r],
    };
  }
  if (shape.type === "box") {
    const h = shape.halfExtents;
    const c0 = rotateVec3(rotation, [1, 0, 0]);
    const c1 = rotateVec3(rotation, [0, 1, 0]);
    const c2 = rotateVec3(rotation, [0, 0, 1]);
    const ex = Math.abs(c0[0]) * h[0] + Math.abs(c1[0]) * h[1] + Math.abs(c2[0]) * h[2];
    const ey = Math.abs(c0[1]) * h[0] + Math.abs(c1[1]) * h[1] + Math.abs(c2[1]) * h[2];
    const ez = Math.abs(c0[2]) * h[0] + Math.abs(c1[2]) * h[1] + Math.abs(c2[2]) * h[2];
    return {
      min: [position[0] - ex, position[1] - ey, position[2] - ez],
      max: [position[0] + ex, position[1] + ey, position[2] + ez],
    };
  }
  if (shape.type === "capsule") {
    const r = shape.radius;
    const axis = rotateVec3(rotation, [0, shape.halfHeight, 0]);
    return {
      min: [
        position[0] + axis[0] - r,
        position[1] + axis[1] - r,
        position[2] + axis[2] - r,
      ],
      max: [
        position[0] + axis[0] + r,
        position[1] + axis[1] + r,
        position[2] + axis[2] + r,
      ],
    };
  }
  // Convex hulls, triangles, and meshes: transform the eight corners of the local AABB. This is
  // conservative under rotation and costs O(1) instead of walking every vertex each frame.
  const { bounds } = localShapeCache(shape);
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  for (let corner = 0; corner < 8; corner++) {
    const local: Vec3 = [
      corner & 1 ? bounds.max[0] : bounds.min[0],
      corner & 2 ? bounds.max[1] : bounds.min[1],
      corner & 4 ? bounds.max[2] : bounds.min[2],
    ];
    const rotated = rotateVec3(rotation, local);
    const x = position[0] + rotated[0];
    const y = position[1] + rotated[1];
    const z = position[2] + rotated[2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
}

/**
 * O(1) for primitives and O(V) for convex hulls and meshes: the farthest world-space point of
 * `shape` in direction `direction`. This is the support mapping used by GJK and EPA.
 */
export function supportWorld(
  shape: CollisionShape,
  position: Vec3,
  rotation: Quat,
  direction: Vec3,
): Vec3 {
  const dir = direction;
  switch (shape.type) {
    case "sphere": {
      const length = Math.hypot(dir[0], dir[1], dir[2]);
      const n: Vec3 = length > 1e-15
        ? [dir[0] / length, dir[1] / length, dir[2] / length]
        : [1, 0, 0];
      const r = shape.radius;
      return [position[0] + n[0] * r, position[1] + n[1] * r, position[2] + n[2] * r];
    }
    case "box": {
      const localDir = inverseRotateVec3(rotation, dir);
      const h = shape.halfExtents;
      const local: Vec3 = [
        localDir[0] >= 0 ? h[0] : -h[0],
        localDir[1] >= 0 ? h[1] : -h[1],
        localDir[2] >= 0 ? h[2] : -h[2],
      ];
      const rotated = rotateVec3(rotation, local);
      return [
        position[0] + rotated[0],
        position[1] + rotated[1],
        position[2] + rotated[2],
      ];
    }
    case "capsule": {
      const localDir = inverseRotateVec3(rotation, dir);
      const length = Math.hypot(localDir[0], localDir[1], localDir[2]);
      const n: Vec3 = length > 1e-15
        ? [localDir[0] / length, localDir[1] / length, localDir[2] / length]
        : [0, 1, 0];
      const cap: Vec3 = [0, localDir[1] >= 0 ? shape.halfHeight : -shape.halfHeight, 0];
      const local: Vec3 = [
        cap[0] + n[0] * shape.radius,
        cap[1] + n[1] * shape.radius,
        cap[2] + n[2] * shape.radius,
      ];
      const rotated = rotateVec3(rotation, local);
      return [
        position[0] + rotated[0],
        position[1] + rotated[1],
        position[2] + rotated[2],
      ];
    }
    case "convex":
    case "triangle":
    case "mesh": {
      const localDir = inverseRotateVec3(rotation, dir);
      let best: Vec3 = shape.vertices[0] as Vec3;
      let bestDot = dotVec3(localDir, best);
      for (let index = 1; index < shape.vertices.length; index++) {
        const vertex = shape.vertices[index] as Vec3;
        const projection = dotVec3(localDir, vertex);
        if (projection > bestDot) {
          bestDot = projection;
          best = vertex;
        }
      }
      const rotated = rotateVec3(rotation, best);
      return [
        position[0] + rotated[0],
        position[1] + rotated[1],
        position[2] + rotated[2],
      ];
    }
  }
}

/** O(1): true for shapes whose narrow phase is handled by a dedicated convex routine. */
export function isConvexShape(shape: CollisionShape): boolean {
  return shape.type !== "mesh";
}

/** O(V): local AABB of a shape (cached). */
export function localShapeBounds(shape: CollisionShape): Aabb {
  return localShapeCache(shape).bounds;
}
