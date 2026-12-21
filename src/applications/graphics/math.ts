import type {
  Aabb,
  Camera,
  Frustum,
  Mat4,
  Plane3,
  Ray,
  TransformDescriptor,
  TransformInput,
  Vec3,
} from "./types.ts";

/** O(1): validates a 3-D vector and returns a defensive copy. */
export function readVec3(value: unknown, name = "vec3"): Vec3 {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TypeError(`${name} must be a [x, y, z] triple`);
  }
  const x = value[0];
  const y = value[1];
  const z = value[2];
  for (const [index, coordinate] of [x, y, z].entries()) {
    if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
  }
  return [x as number, y as number, z as number];
}

/** O(1): validates a row-major 4x4 matrix and returns a defensive copy. */
export function readMat4(value: unknown, name = "matrix"): Mat4 {
  if (!Array.isArray(value) || value.length !== 16) {
    throw new TypeError(`${name} must be a 16-number row-major matrix`);
  }
  const copy = new Array<number>(16);
  for (let index = 0; index < 16; index++) {
    const coordinate = value[index];
    if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    copy[index] = coordinate;
  }
  return copy;
}

/** The 4x4 identity matrix. */
export const IDENTITY_MAT4: Mat4 = [
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
];

export function vec3(x: number, y: number, z: number): Vec3 {
  return [x, y, z];
}

export function addVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function subVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scaleVec3(a: Vec3, scalar: number): Vec3 {
  return [a[0] * scalar, a[1] * scalar, a[2] * scalar];
}

export function negateVec3(a: Vec3): Vec3 {
  return [-a[0], -a[1], -a[2]];
}

export function dotVec3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function crossVec3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function lengthSquaredVec3(a: Vec3): number {
  return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
}

export function lengthVec3(a: Vec3): number {
  return Math.sqrt(lengthSquaredVec3(a));
}

/** O(1): unit vector; throws RangeError for the zero vector. */
export function normalizeVec3(a: Vec3, name = "vector"): Vec3 {
  const length = lengthVec3(a);
  if (length === 0) {
    throw new RangeError(`${name} must not be the zero vector`);
  }
  return [a[0] / length, a[1] / length, a[2] / length];
}

/** O(1): unit vector or `null` for a zero/near-zero input. */
export function tryNormalizeVec3(a: Vec3, epsilon = 0): Vec3 | null {
  const length = lengthVec3(a);
  if (!Number.isFinite(length) || length <= epsilon) {
    return null;
  }
  return [a[0] / length, a[1] / length, a[2] / length];
}

export function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

export function vec3Equal(a: Vec3, b: Vec3, epsilon = 1e-9): boolean {
  return (
    Math.abs(a[0] - b[0]) <= epsilon &&
    Math.abs(a[1] - b[1]) <= epsilon &&
    Math.abs(a[2] - b[2]) <= epsilon
  );
}

/** O(1): row-major matrix product `a * b`. */
export function mat4Multiply(a: Mat4, b: Mat4): Mat4 {
  const out = new Array<number>(16);
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += (a[row * 4 + k] as number) * (b[k * 4 + column] as number);
      }
      out[row * 4 + column] = sum;
    }
  }
  return out;
}

export function mat4Translation(translate: Vec3): Mat4 {
  return [
    1, 0, 0, translate[0],
    0, 1, 0, translate[1],
    0, 0, 1, translate[2],
    0, 0, 0, 1,
  ];
}

export function mat4Scale(scale: Vec3): Mat4 {
  return [
    scale[0], 0, 0, 0,
    0, scale[1], 0, 0,
    0, 0, scale[2], 0,
    0, 0, 0, 1,
  ];
}

export function mat4RotationX(angle: number): Mat4 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [
    1, 0, 0, 0,
    0, c, -s, 0,
    0, s, c, 0,
    0, 0, 0, 1,
  ];
}

export function mat4RotationY(angle: number): Mat4 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [
    c, 0, s, 0,
    0, 1, 0, 0,
    -s, 0, c, 0,
    0, 0, 0, 1,
  ];
}

export function mat4RotationZ(angle: number): Mat4 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [
    c, -s, 0, 0,
    s, c, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ];
}

/** O(1): validates a TRS descriptor and resolves `T * Rz * Ry * Rx * S`. */
export function resolveTransform(input: TransformInput | undefined): Mat4 {
  if (input === undefined) {
    return IDENTITY_MAT4;
  }
  if (Array.isArray(input)) {
    return readMat4(input);
  }
  if (input === null || typeof input !== "object") {
    throw new TypeError("transform must be a matrix or TRS object");
  }
  const descriptor = input as TransformDescriptor;
  const translate =
    descriptor.translate === undefined ? [0, 0, 0] as Vec3 : readVec3(descriptor.translate, "transform.translate");
  const rotate =
    descriptor.rotate === undefined ? [0, 0, 0] as Vec3 : readVec3(descriptor.rotate, "transform.rotate");
  let scale: Vec3 = [1, 1, 1];
  if (descriptor.scale !== undefined) {
    if (typeof descriptor.scale === "number") {
      if (!Number.isFinite(descriptor.scale)) {
        throw new TypeError("transform.scale must be finite");
      }
      scale = [descriptor.scale, descriptor.scale, descriptor.scale];
    } else {
      scale = readVec3(descriptor.scale, "transform.scale");
    }
  }
  let matrix = mat4Multiply(mat4RotationZ(rotate[2]), mat4RotationY(rotate[1]));
  matrix = mat4Multiply(matrix, mat4RotationX(rotate[0]));
  matrix = mat4Multiply(matrix, mat4Scale(scale));
  return mat4Multiply(mat4Translation(translate), matrix);
}

/** O(1): transforms a point by an affine matrix, handling a non-unit homogeneous coordinate. */
export function transformPoint(matrix: Mat4, point: Vec3): Vec3 {
  const x = (matrix[0] as number) * point[0] + (matrix[1] as number) * point[1] + (matrix[2] as number) * point[2] + (matrix[3] as number);
  const y = (matrix[4] as number) * point[0] + (matrix[5] as number) * point[1] + (matrix[6] as number) * point[2] + (matrix[7] as number);
  const z = (matrix[8] as number) * point[0] + (matrix[9] as number) * point[1] + (matrix[10] as number) * point[2] + (matrix[11] as number);
  const w = (matrix[12] as number) * point[0] + (matrix[13] as number) * point[1] + (matrix[14] as number) * point[2] + (matrix[15] as number);
  if (w !== 1 && w !== 0) {
    return [x / w, y / w, z / w];
  }
  return [x, y, z];
}

/** O(1): transforms a direction (ignores translation). */
export function transformDirection(matrix: Mat4, direction: Vec3): Vec3 {
  return [
    (matrix[0] as number) * direction[0] + (matrix[1] as number) * direction[1] + (matrix[2] as number) * direction[2],
    (matrix[4] as number) * direction[0] + (matrix[5] as number) * direction[1] + (matrix[6] as number) * direction[2],
    (matrix[8] as number) * direction[0] + (matrix[9] as number) * direction[1] + (matrix[10] as number) * direction[2],
  ];
}

export function emptyAabb(): Aabb {
  return {
    min: [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY],
    max: [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY],
  };
}

export function isEmptyAabb(bounds: Aabb): boolean {
  return (
    bounds.min[0] > bounds.max[0] ||
    bounds.min[1] > bounds.max[1] ||
    bounds.min[2] > bounds.max[2]
  );
}

/** O(1): bounding box of a triangle. */
export function aabbFromTriangle(a: Vec3, b: Vec3, c: Vec3): Aabb {
  return {
    min: [
      Math.min(a[0], b[0], c[0]),
      Math.min(a[1], b[1], c[1]),
      Math.min(a[2], b[2], c[2]),
    ],
    max: [
      Math.max(a[0], b[0], c[0]),
      Math.max(a[1], b[1], c[1]),
      Math.max(a[2], b[2], c[2]),
    ],
  };
}

export function aabbFromPoints(points: readonly Vec3[]): Aabb {
  const bounds = emptyAabb();
  for (const point of points) {
    expandAabbPoint(bounds, point);
  }
  return bounds;
}

export function unionAabb(a: Aabb, b: Aabb): Aabb {
  if (isEmptyAabb(a)) {
    return { min: [...b.min] as Vec3, max: [...b.max] as Vec3 };
  }
  if (isEmptyAabb(b)) {
    return { min: [...a.min] as Vec3, max: [...a.max] as Vec3 };
  }
  return {
    min: [
      Math.min(a.min[0], b.min[0]),
      Math.min(a.min[1], b.min[1]),
      Math.min(a.min[2], b.min[2]),
    ],
    max: [
      Math.max(a.max[0], b.max[0]),
      Math.max(a.max[1], b.max[1]),
      Math.max(a.max[2], b.max[2]),
    ],
  };
}

/** O(1): expands a mutable box to include a point. */
export function expandAabbPoint(bounds: Aabb, point: Vec3): void {
  const min = bounds.min as [number, number, number];
  const max = bounds.max as [number, number, number];
  if (point[0] < min[0]) min[0] = point[0];
  if (point[1] < min[1]) min[1] = point[1];
  if (point[2] < min[2]) min[2] = point[2];
  if (point[0] > max[0]) max[0] = point[0];
  if (point[1] > max[1]) max[1] = point[1];
  if (point[2] > max[2]) max[2] = point[2];
}

export function cloneAabb(bounds: Aabb): Aabb {
  return {
    min: [bounds.min[0], bounds.min[1], bounds.min[2]],
    max: [bounds.max[0], bounds.max[1], bounds.max[2]],
  };
}

export function aabbIntersects(a: Aabb, b: Aabb): boolean {
  if (isEmptyAabb(a) || isEmptyAabb(b)) {
    return false;
  }
  return (
    a.max[0] >= b.min[0] && a.min[0] <= b.max[0] &&
    a.max[1] >= b.min[1] && a.min[1] <= b.max[1] &&
    a.max[2] >= b.min[2] && a.min[2] <= b.max[2]
  );
}

export function aabbContainsPoint(bounds: Aabb, point: Vec3): boolean {
  if (isEmptyAabb(bounds)) {
    return false;
  }
  return (
    point[0] >= bounds.min[0] && point[0] <= bounds.max[0] &&
    point[1] >= bounds.min[1] && point[1] <= bounds.max[1] &&
    point[2] >= bounds.min[2] && point[2] <= bounds.max[2]
  );
}

export function aabbCenter(bounds: Aabb): Vec3 {
  return [
    (bounds.min[0] + bounds.max[0]) * 0.5,
    (bounds.min[1] + bounds.max[1]) * 0.5,
    (bounds.min[2] + bounds.max[2]) * 0.5,
  ];
}

export function aabbSurfaceArea(bounds: Aabb): number {
  if (isEmptyAabb(bounds)) {
    return 0;
  }
  const dx = bounds.max[0] - bounds.min[0];
  const dy = bounds.max[1] - bounds.min[1];
  const dz = bounds.max[2] - bounds.min[2];
  return 2 * (dx * dy + dy * dz + dz * dx);
}

/** O(1): transforms a box by its eight corners; conservative under rotation/shear. */
export function transformAabb(bounds: Aabb, matrix: Mat4): Aabb {
  if (isEmptyAabb(bounds)) {
    return emptyAabb();
  }
  const out = emptyAabb();
  for (let mask = 0; mask < 8; mask++) {
    const corner: Vec3 = [
      mask & 1 ? bounds.max[0] : bounds.min[0],
      mask & 2 ? bounds.max[1] : bounds.min[1],
      mask & 4 ? bounds.max[2] : bounds.min[2],
    ];
    expandAabbPoint(out, transformPoint(matrix, corner));
  }
  return out;
}

/**
 * O(1): ray/AABB slab intersection. Returns the parameter interval `[tMin, tMax]` over all real
 * `t`, or `null` on a miss. An axis-parallel ray inside the slab never restricts that axis.
 */
export function rayAabbInterval(
  origin: Vec3,
  direction: Vec3,
  bounds: Aabb,
): [number, number] | null {
  let tMin = Number.NEGATIVE_INFINITY;
  let tMax = Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < 3; axis++) {
    const o = origin[axis] as number;
    const d = direction[axis] as number;
    const lo = bounds.min[axis] as number;
    const hi = bounds.max[axis] as number;
    if (Math.abs(d) <= 1e-300) {
      if (o < lo || o > hi) {
        return null;
      }
      continue;
    }
    let t1 = (lo - o) / d;
    let t2 = (hi - o) / d;
    if (t1 > t2) {
      const swap = t1;
      t1 = t2;
      t2 = swap;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) {
      return null;
    }
  }
  return [tMin, tMax];
}

/** One triangle intersection result in ray-parameter units. */
export interface TriangleIntersection {
  t: number;
  u: number;
  v: number;
  frontFace: boolean;
  /** Unit geometric normal oriented against the ray. */
  normal: Vec3;
  /** Unit winding normal (before any backface flip). */
  windingNormal: Vec3;
}

/**
 * O(1): Möller–Trumbore ray/triangle intersection. `direction` does not need to be unit length;
 * `t` is measured in multiples of `direction`. `cullBackfaces` avoids the double-sided branch.
 */
export function rayTriangleIntersection(
  origin: Vec3,
  direction: Vec3,
  a: Vec3,
  b: Vec3,
  c: Vec3,
  options: { cullBackfaces?: boolean; epsilon?: number } = {},
): TriangleIntersection | null {
  const edge1 = subVec3(b, a);
  const edge2 = subVec3(c, a);
  const winding = crossVec3(edge1, edge2);
  const windingLength = lengthVec3(winding);
  const epsilon = options.epsilon ?? 1e-12;
  if (windingLength <= epsilon) {
    return null;
  }
  const pvec = crossVec3(direction, edge2);
  const det = dotVec3(edge1, pvec);
  const cull = options.cullBackfaces === true;
  if (cull) {
    if (det <= epsilon) {
      return null;
    }
  } else if (Math.abs(det) <= epsilon) {
    return null;
  }
  const invDet = 1 / det;
  const tvec = subVec3(origin, a);
  const u = dotVec3(tvec, pvec) * invDet;
  if (u < -epsilon || u > 1 + epsilon) {
    return null;
  }
  const qvec = crossVec3(tvec, edge1);
  const v = dotVec3(direction, qvec) * invDet;
  if (v < -epsilon || u + v > 1 + epsilon) {
    return null;
  }
  const t = dotVec3(edge2, qvec) * invDet;
  if (t < 0) {
    return null;
  }
  const frontFace = det > 0;
  const windingNormal: Vec3 = [
    winding[0] / windingLength,
    winding[1] / windingLength,
    winding[2] / windingLength,
  ];
  const normal = frontFace
    ? windingNormal
    : ([-windingNormal[0], -windingNormal[1], -windingNormal[2]] as Vec3);
  return { t, u, v, frontFace, normal, windingNormal };
}

/** Resolved camera basis used for culling and ray generation. */
export interface ResolvedCamera {
  position: Vec3;
  forward: Vec3;
  right: Vec3;
  up: Vec3;
  fovY: number;
  aspect: number;
  near: number;
  far: number;
  planes: readonly Plane3[];
}

/** O(1): validates a camera and computes its orthonormal basis and six frustum planes. */
export function resolveCamera(camera: Camera): ResolvedCamera {
  if (camera === null || typeof camera !== "object" || Array.isArray(camera)) {
    throw new TypeError("camera must be an object");
  }
  const position = readVec3(camera.position, "camera.position");
  let forward: Vec3;
  if (camera.forward !== undefined) {
    forward = normalizeVec3(readVec3(camera.forward, "camera.forward"), "camera.forward");
  } else if (camera.target !== undefined) {
    forward = normalizeVec3(
      subVec3(readVec3(camera.target, "camera.target"), position),
      "camera.target",
    );
  } else {
    forward = [0, 0, -1];
  }
  const upHint = camera.up === undefined ? [0, 1, 0] as Vec3 : readVec3(camera.up, "camera.up");
  let right = tryNormalizeVec3(crossVec3(forward, upHint));
  if (right === null) {
    throw new RangeError("camera.up must not be parallel to the view direction");
  }
  const up = normalizeVec3(crossVec3(right, forward), "camera.up");
  right = normalizeVec3(right, "camera.right");
  const fovY = camera.fovY ?? Math.PI / 3;
  if (typeof fovY !== "number" || !Number.isFinite(fovY) || fovY <= 0 || fovY >= Math.PI) {
    throw new RangeError("camera.fovY must be in (0, PI)");
  }
  const aspect = camera.aspect ?? 1;
  if (typeof aspect !== "number" || !Number.isFinite(aspect) || aspect <= 0) {
    throw new RangeError("camera.aspect must be positive");
  }
  const near = camera.near ?? 0.1;
  const far = camera.far ?? 1000;
  if (typeof near !== "number" || !Number.isFinite(near) || near <= 0) {
    throw new RangeError("camera.near must be positive");
  }
  if (typeof far !== "number" || !Number.isFinite(far) || far <= near) {
    throw new RangeError("camera.far must be greater than near");
  }
  const tanY = Math.tan(fovY / 2);
  const tanX = tanY * aspect;
  const planes: Plane3[] = [
    { normal: forward, d: -dotVec3(forward, position) - near },
    { normal: negateVec3(forward), d: dotVec3(forward, position) + far },
  ];
  const pushPlane = (raw: Vec3): void => {
    const normal = normalizeVec3(raw);
    planes.push({ normal, d: -dotVec3(normal, position) });
  };
  pushPlane(subVec3(scaleVec3(forward, tanX), right));
  pushPlane(addVec3(scaleVec3(forward, tanX), right));
  pushPlane(subVec3(scaleVec3(forward, tanY), up));
  pushPlane(addVec3(scaleVec3(forward, tanY), up));
  return { position, forward, right, up, fovY, aspect, near, far, planes };
}

/** O(1): resolves a camera, frustum object, or explicit plane list to six planes. */
export function resolveFrustum(input: Camera | Frustum | readonly Plane3[]): readonly Plane3[] {
  if (Array.isArray(input)) {
    if (input.length === 0) {
      throw new RangeError("frustum must have at least one plane");
    }
    return input.map((plane, index) => {
      if (plane === null || typeof plane !== "object") {
        throw new TypeError(`frustum[${index}] must be a plane`);
      }
      return {
        normal: normalizeVec3(readVec3(plane.normal, `frustum[${index}].normal`)),
        d: readFinite(plane.d, `frustum[${index}].d`),
      };
    });
  }
  if (input === null || typeof input !== "object") {
    throw new TypeError("camera or frustum must be an object");
  }
  if ("planes" in input) {
    return resolveFrustum((input as Frustum).planes);
  }
  return resolveCamera(input as Camera).planes;
}

function readFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

/** O(p): true when the closed box intersects the frustum; uses the positive-vertex test. */
export function aabbIntersectsFrustum(bounds: Aabb, planes: readonly Plane3[]): boolean {
  if (isEmptyAabb(bounds)) {
    return false;
  }
  for (const plane of planes) {
    const p: Vec3 = [
      plane.normal[0] >= 0 ? bounds.max[0] : bounds.min[0],
      plane.normal[1] >= 0 ? bounds.max[1] : bounds.min[1],
      plane.normal[2] >= 0 ? bounds.max[2] : bounds.min[2],
    ];
    if (dotVec3(plane.normal, p) + plane.d < 0) {
      return false;
    }
  }
  return true;
}

/** O(1): camera ray through normalized device coordinates `ndcX, ndcY` in `[-1, 1]`. */
export function cameraRay(camera: Camera, ndcX: number, ndcY: number): Ray {
  const resolved = resolveCamera(camera);
  const tanX = Math.tan(resolved.fovY / 2) * resolved.aspect;
  const tanY = Math.tan(resolved.fovY / 2);
  const direction = normalizeVec3(
    addVec3(
      addVec3(
        resolved.forward,
        scaleVec3(resolved.right, ndcX * tanX),
      ),
      scaleVec3(resolved.up, ndcY * tanY),
    ),
  );
  return { origin: resolved.position, direction };
}

/** O(1): unit barycentric triangle normal, or `null` for a degenerate triangle. */
export function triangleNormal(a: Vec3, b: Vec3, c: Vec3): Vec3 | null {
  return tryNormalizeVec3(crossVec3(subVec3(b, a), subVec3(c, a)), 1e-15);
}
