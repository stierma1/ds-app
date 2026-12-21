import type { Aabb, Quat, Vec3 } from "./types.ts";

/** O(1): creates a vector tuple. */
export function vec3(x: number, y: number, z: number): Vec3 {
  return [x, y, z];
}

/** O(1): reads a finite 3-D vector, throwing TypeError otherwise. */
export function readVec3(value: unknown, name = "vector"): Vec3 {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TypeError(`${name} must be a 3-element array`);
  }
  for (const component of value) {
    if (typeof component !== "number" || !Number.isFinite(component)) {
      throw new TypeError(`${name} must contain finite numbers`);
    }
  }
  return [value[0] as number, value[1] as number, value[2] as number];
}

/** O(1): reads a quaternion and normalizes it; a zero quaternion throws RangeError. */
export function readQuat(value: unknown, name = "rotation"): Quat {
  if (!Array.isArray(value) || value.length !== 4) {
    throw new TypeError(`${name} must be a 4-element quaternion`);
  }
  for (const component of value) {
    if (typeof component !== "number" || !Number.isFinite(component)) {
      throw new TypeError(`${name} must contain finite numbers`);
    }
  }
  const length = Math.hypot(
    value[0] as number,
    value[1] as number,
    value[2] as number,
    value[3] as number,
  );
  if (!(length > 0)) {
    throw new RangeError(`${name} must be a non-zero quaternion`);
  }
  return [
    (value[0] as number) / length,
    (value[1] as number) / length,
    (value[2] as number) / length,
    (value[3] as number) / length,
  ];
}

/** O(1): reads an AABB with `min <= max` on every axis. */
export function readAabb(value: unknown, name = "bounds"): Aabb {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object with min and max`);
  }
  const record = value as { min?: unknown; max?: unknown };
  const min = readVec3(record.min, `${name}.min`);
  const max = readVec3(record.max, `${name}.max`);
  for (let axis = 0; axis < 3; axis++) {
    if ((min[axis] as number) > (max[axis] as number)) {
      throw new RangeError(`${name} min must not exceed max`);
    }
  }
  return { min, max };
}

/** O(1). */
export function addVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

/** O(1). */
export function subVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

/** O(1). */
export function scaleVec3(a: Vec3, scalar: number): Vec3 {
  return [a[0] * scalar, a[1] * scalar, a[2] * scalar];
}

/** O(1). */
export function negateVec3(a: Vec3): Vec3 {
  return [-a[0], -a[1], -a[2]];
}

/** O(1). */
export function dotVec3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** O(1). */
export function crossVec3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/** O(1). */
export function lengthSquaredVec3(a: Vec3): number {
  return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
}

/** O(1). */
export function lengthVec3(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

/** O(1). */
export function distanceVec3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/** O(1): normalizes a vector; returns `fallback` when the vector is numerically zero. */
export function normalizeVec3(a: Vec3, fallback: Vec3 = [1, 0, 0]): Vec3 {
  const length = lengthVec3(a);
  if (!(length > 1e-15)) {
    return fallback;
  }
  return [a[0] / length, a[1] / length, a[2] / length];
}

/** O(1). */
export function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

/** O(1): component-wise absolute value. */
export function absVec3(a: Vec3): Vec3 {
  return [Math.abs(a[0]), Math.abs(a[1]), Math.abs(a[2])];
}

/** O(1): component-wise minimum. */
export function minVec3(a: Vec3, b: Vec3): Vec3 {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2])];
}

/** O(1): component-wise maximum. */
export function maxVec3(a: Vec3, b: Vec3): Vec3 {
  return [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.max(a[2], b[2])];
}

/** O(1): unit identity quaternion. */
export const IDENTITY_QUAT: Quat = [0, 0, 0, 1];

/** O(1): quaternion product `a * b`. */
export function multiplyQuat(a: Quat, b: Quat): Quat {
  const ax = a[0];
  const ay = a[1];
  const az = a[2];
  const aw = a[3];
  const bx = b[0];
  const by = b[1];
  const bz = b[2];
  const bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

/** O(1): rotates a vector by a unit quaternion. */
export function rotateVec3(q: Quat, v: Vec3): Vec3 {
  const qx = q[0];
  const qy = q[1];
  const qz = q[2];
  const qw = q[3];
  const tx = 2 * (qy * v[2] - qz * v[1]);
  const ty = 2 * (qz * v[0] - qx * v[2]);
  const tz = 2 * (qx * v[1] - qy * v[0]);
  return [
    v[0] + qw * tx + (qy * tz - qz * ty),
    v[1] + qw * ty + (qz * tx - qx * tz),
    v[2] + qw * tz + (qx * ty - qy * tx),
  ];
}

/** O(1): rotates a vector by the inverse (conjugate) of a unit quaternion. */
export function inverseRotateVec3(q: Quat, v: Vec3): Vec3 {
  return rotateVec3([-q[0], -q[1], -q[2], q[3]], v);
}

/** O(1): quaternion for a rotation of `angle` radians around unit axis `axis`. */
export function quatFromAxisAngle(axis: Vec3, angle: number): Quat {
  if (typeof angle !== "number" || !Number.isFinite(angle)) {
    throw new TypeError("angle must be a finite number");
  }
  const unit = normalizeVec3(axis);
  const half = angle * 0.5;
  const sine = Math.sin(half);
  return [unit[0] * sine, unit[1] * sine, unit[2] * sine, Math.cos(half)];
}

/** O(1): Euler XYZ radians composed as `Rz * Ry * Rx`. */
export function quatFromEuler(euler: Vec3): Quat {
  const rx = quatFromAxisAngle([1, 0, 0], euler[0]);
  const ry = quatFromAxisAngle([0, 1, 0], euler[1]);
  const rz = quatFromAxisAngle([0, 0, 1], euler[2]);
  return multiplyQuat(rz, multiplyQuat(ry, rx));
}

/** O(1): advances `rotation` by `angularVelocity * dt` using the exponential map. */
export function integrateQuat(
  rotation: Quat,
  angularVelocity: Vec3,
  dt: number,
): Quat {
  const speed = lengthVec3(angularVelocity);
  if (!(speed > 1e-15) || dt === 0) {
    return rotation;
  }
  const delta = quatFromAxisAngle(angularVelocity, speed * dt);
  return readQuat(multiplyQuat(delta, rotation));
}

/** O(1): closed AABB test with the supplied tolerance. */
export function aabbIntersects(a: Aabb, b: Aabb, tolerance = 0): boolean {
  return (
    a.min[0] <= b.max[0] + tolerance &&
    a.max[0] >= b.min[0] - tolerance &&
    a.min[1] <= b.max[1] + tolerance &&
    a.max[1] >= b.min[1] - tolerance &&
    a.min[2] <= b.max[2] + tolerance &&
    a.max[2] >= b.min[2] - tolerance
  );
}

/** O(1): union of two AABBs. */
export function unionAabb(a: Aabb, b: Aabb): Aabb {
  return {
    min: [Math.min(a.min[0], b.min[0]), Math.min(a.min[1], b.min[1]), Math.min(a.min[2], b.min[2])],
    max: [Math.max(a.max[0], b.max[0]), Math.max(a.max[1], b.max[1]), Math.max(a.max[2], b.max[2])],
  };
}

/** O(1): AABB expanded on every side by `amount`. */
export function expandAabb(a: Aabb, amount: number): Aabb {
  return {
    min: [a.min[0] - amount, a.min[1] - amount, a.min[2] - amount],
    max: [a.max[0] + amount, a.max[1] + amount, a.max[2] + amount],
  };
}

/** O(1): point inside closed AABB. */
export function pointInAabb(point: Vec3, aabb: Aabb): boolean {
  return (
    point[0] >= aabb.min[0] &&
    point[0] <= aabb.max[0] &&
    point[1] >= aabb.min[1] &&
    point[1] <= aabb.max[1] &&
    point[2] >= aabb.min[2] &&
    point[2] <= aabb.max[2]
  );
}

/** O(1): squared distance from a point to an AABB (zero inside). */
export function pointAabbDistanceSquared(point: Vec3, aabb: Aabb): number {
  let total = 0;
  for (let axis = 0; axis < 3; axis++) {
    const value = point[axis] as number;
    const min = aabb.min[axis] as number;
    const max = aabb.max[axis] as number;
    if (value < min) {
      const delta = min - value;
      total += delta * delta;
    } else if (value > max) {
      const delta = value - max;
      total += delta * delta;
    }
  }
  return total;
}

/** O(1): clamps a scalar. */
export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

/** O(1): true when two tuples are within `tolerance` on every component. */
export function vec3Near(a: Vec3, b: Vec3, tolerance = 1e-9): boolean {
  return (
    Math.abs(a[0] - b[0]) <= tolerance &&
    Math.abs(a[1] - b[1]) <= tolerance &&
    Math.abs(a[2] - b[2]) <= tolerance
  );
}
