import {
  parseSerialized,
  readArray,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import type { DenseMatrix } from "../numeric/dense.ts";
import { DenseMatrix as DenseMatrixClass } from "../numeric/dense.ts";
import { SVDFactorization } from "../numeric/svd.ts";

export type Vec3 = readonly [number, number, number];

type Quaternion = readonly [number, number, number, number];

const ORTHONORMALITY_TOLERANCE = 1e-9;
const UNIT_NORM_TOLERANCE = 1e-12;
const DEFAULT_EQUALS_TOLERANCE = 1e-9;
const SMALL_ANGLE = 1e-6;

function assertFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function assertTolerance(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("tolerance must be a finite number");
  }
  if (value < 0) {
    throw new RangeError("tolerance must be non-negative");
  }
  return value;
}

function readVec3(value: unknown, name: string): [number, number, number] {
  if (
    value === null ||
    typeof value !== "object" ||
    typeof (value as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of three numbers`);
  }
  const array = value as ArrayLike<number>;
  if (array.length !== 3) {
    throw new RangeError(`${name} must have length 3`);
  }
  return [
    assertFinite(array[0], `${name}[0]`),
    assertFinite(array[1], `${name}[1]`),
    assertFinite(array[2], `${name}[2]`),
  ];
}

function readQuaternionArray(value: unknown, name: string): Quaternion {
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array`);
  }
  if (value.length !== 4) {
    throw new TypeError(`${name} must have length 4`);
  }
  return [
    assertFinite(value[0], `${name}[0]`),
    assertFinite(value[1], `${name}[1]`),
    assertFinite(value[2], `${name}[2]`),
    assertFinite(value[3], `${name}[3]`),
  ];
}

function canonicalizeQuaternion(q: Quaternion): Quaternion {
  let [w, x, y, z] = q;
  let flip = false;
  if (w < 0) {
    flip = true;
  } else if (w === 0) {
    if (x < 0 || (x === 0 && (y < 0 || (y === 0 && z < 0)))) {
      flip = true;
    }
  }
  if (flip) {
    w = -w;
    x = -x;
    y = -y;
    z = -z;
  }
  if (w === 0) {
    w = 0;
  }
  return [w, x, y, z];
}

function normalizeQuaternion(q: Quaternion): Quaternion {
  const norm = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(norm > 0)) {
    throw new RangeError("quaternion must have non-zero norm");
  }
  return canonicalizeQuaternion([
    q[0] / norm,
    q[1] / norm,
    q[2] / norm,
    q[3] / norm,
  ]);
}

function quaternionIssue(q: unknown): true | string {
  if (!Array.isArray(q) || q.length !== 4) {
    return "quaternion must be an array of length 4";
  }
  for (let index = 0; index < 4; index++) {
    const value: unknown = q[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      return `quaternion[${index}] must be a finite number`;
    }
  }
  const [w, x, y, z] = q as unknown as Quaternion;
  const norm = Math.hypot(w, x, y, z);
  if (Math.abs(norm - 1) > UNIT_NORM_TOLERANCE) {
    return "quaternion must have unit norm";
  }
  if (w < 0) {
    return "quaternion must be in the canonical hemisphere (w >= 0)";
  }
  if (w === 0 && (x < 0 || (x === 0 && (y < 0 || (y === 0 && z < 0))))) {
    return "quaternion has a non-canonical sign at w = 0";
  }
  return true;
}

function multiplyQuaternions(a: Quaternion, b: Quaternion): Quaternion {
  const [aw, ax, ay, az] = a;
  const [bw, bx, by, bz] = b;
  return [
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ];
}

function det3(m: ArrayLike<number>): number {
  const a = m[0] as number;
  const b = m[1] as number;
  const c = m[2] as number;
  const d = m[3] as number;
  const e = m[4] as number;
  const f = m[5] as number;
  const g = m[6] as number;
  const h = m[7] as number;
  const i = m[8] as number;
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

function quaternionFromRotationMatrix(m: ArrayLike<number>): Quaternion {
  const m00 = m[0] as number;
  const m01 = m[1] as number;
  const m02 = m[2] as number;
  const m10 = m[3] as number;
  const m11 = m[4] as number;
  const m12 = m[5] as number;
  const m20 = m[6] as number;
  const m21 = m[7] as number;
  const m22 = m[8] as number;
  const trace = m00 + m11 + m22;
  let w: number;
  let x: number;
  let y: number;
  let z: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  return normalizeQuaternion([w, x, y, z]);
}

function readRotationMatrix(
  input: ArrayLike<number> | DenseMatrix,
): Float64Array {
  const candidate = input as unknown;
  if (
    candidate !== null &&
    typeof candidate === "object" &&
    typeof (candidate as { rows?: unknown }).rows === "number" &&
    typeof (candidate as { columns?: unknown }).columns === "number" &&
    typeof (candidate as { get?: unknown }).get === "function"
  ) {
    const matrix = candidate as DenseMatrix;
    if (matrix.rows !== 3 || matrix.columns !== 3) {
      throw new RangeError("matrix must be 3 x 3");
    }
    const values = new Float64Array(9);
    for (let row = 0; row < 3; row++) {
      for (let column = 0; column < 3; column++) {
        values[row * 3 + column] = assertFinite(
          matrix.get(row, column),
          `m[${row * 3 + column}]`,
        );
      }
    }
    return values;
  }
  if (
    candidate === null ||
    typeof candidate !== "object" ||
    typeof (candidate as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError("matrix must be an array-like of nine numbers");
  }
  const array = candidate as ArrayLike<number>;
  if (array.length !== 9) {
    throw new RangeError("matrix must have length 9");
  }
  const values = new Float64Array(9);
  for (let index = 0; index < 9; index++) {
    values[index] = assertFinite(array[index], `m[${index}]`);
  }
  return values;
}

function projectToSO3(values: Float64Array): Float64Array {
  const svd = new SVDFactorization(new DenseMatrixClass(3, 3, values));
  const u = svd.u().toArray();
  const v = svd.v().toArray();
  const sign = det3(u) * det3(v) < 0 ? -1 : 1;
  const projected = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        const scale = k === 2 ? sign : 1;
        sum +=
          (u[row * 3 + k] as number) *
          scale *
          (v[column * 3 + k] as number);
      }
      projected[row * 3 + column] = sum;
    }
  }
  return projected;
}

function assertRotationMatrix(values: Float64Array): void {
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let dot = 0;
      for (let k = 0; k < 3; k++) {
        dot +=
          (values[k * 3 + row] as number) * (values[k * 3 + column] as number);
      }
      const target = row === column ? 1 : 0;
      if (Math.abs(dot - target) > ORTHONORMALITY_TOLERANCE) {
        throw new RangeError("matrix is not orthonormal");
      }
    }
  }
  const determinant = det3(values);
  if (Math.abs(determinant - 1) > ORTHONORMALITY_TOLERANCE) {
    throw new RangeError("matrix determinant must be +1");
  }
}

/** Creates an SO3 from an already validated unit quaternion. */
export function so3FromNormalizedQuaternion(quaternion: Quaternion): SO3 {
  const issue = quaternionIssue(quaternion);
  if (issue !== true) {
    throw new TypeError(issue);
  }
  const SO3Constructor = SO3 as unknown as new (q: Quaternion) => SO3;
  return new SO3Constructor(quaternion);
}

function assertSO3(value: unknown, name: string): SO3 {
  if (!(value instanceof SO3)) {
    throw new TypeError(`${name} must be an SO3`);
  }
  return value;
}

/**
 * Immutable 3-D rotation stored as a unit quaternion in the canonical
 * hemisphere `w >= 0`.
 */
export class SO3 {
  readonly quaternion: Quaternion;

  private constructor(quaternion: Quaternion) {
    this.quaternion = quaternion;
  }

  static identity(): SO3 {
    return new SO3([1, 0, 0, 0]);
  }

  static fromQuaternion(w: number, x: number, y: number, z: number): SO3 {
    assertFinite(w, "w");
    assertFinite(x, "x");
    assertFinite(y, "y");
    assertFinite(z, "z");
    return new SO3(normalizeQuaternion([w, x, y, z]));
  }

  static fromAxisAngle(axis: Vec3, angle: number): SO3 {
    const [ax, ay, az] = readVec3(axis, "axis");
    assertFinite(angle, "angle");
    const length = Math.hypot(ax, ay, az);
    if (!(length > 0)) {
      throw new RangeError("axis must be non-zero");
    }
    const half = angle / 2;
    const scale = Math.sin(half) / length;
    return new SO3(
      normalizeQuaternion([Math.cos(half), ax * scale, ay * scale, az * scale]),
    );
  }

  static fromMatrix(
    m: ArrayLike<number> | DenseMatrix,
    options: { project?: boolean } = {},
  ): SO3 {
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    if (options.project !== undefined && typeof options.project !== "boolean") {
      throw new TypeError("project must be a boolean");
    }
    const values = readRotationMatrix(m);
    const matrix = options.project === true ? projectToSO3(values) : values;
    if (options.project !== true) {
      assertRotationMatrix(matrix);
    }
    return new SO3(quaternionFromRotationMatrix(matrix));
  }

  static exp(omega: Vec3): SO3 {
    const [wx, wy, wz] = readVec3(omega, "omega");
    const theta = Math.hypot(wx, wy, wz);
    if (theta === 0) {
      return SO3.identity();
    }
    let c: number;
    let s: number;
    if (theta < SMALL_ANGLE) {
      const theta2 = theta * theta;
      const theta4 = theta2 * theta2;
      const theta6 = theta4 * theta2;
      c = 1 - theta2 / 8 + theta4 / 384 - theta6 / 46080;
      s = 1 / 2 - theta2 / 48 + theta4 / 3840 - theta6 / 645120;
    } else {
      c = Math.cos(theta / 2);
      s = Math.sin(theta / 2) / theta;
    }
    return new SO3(
      normalizeQuaternion([c, wx * s, wy * s, wz * s]),
    );
  }

  log(): Vec3 {
    const [w, x, y, z] = this.quaternion;
    const s = Math.hypot(x, y, z);
    if (s === 0) {
      return [0, 0, 0];
    }
    let angle = 2 * Math.atan2(s, w);
    let ax = x / s;
    let ay = y / s;
    let az = z / s;
    if (Math.abs(w) <= 1e-15) {
      angle = Math.PI;
      if (ax < 0 || (ax === 0 && (ay < 0 || (ay === 0 && az < 0)))) {
        ax = -ax;
        ay = -ay;
        az = -az;
      }
    }
    return [ax * angle, ay * angle, az * angle];
  }

  compose(other: SO3): SO3 {
    const right = assertSO3(other, "other");
    return new SO3(
      normalizeQuaternion(
        multiplyQuaternions(this.quaternion, right.quaternion),
      ),
    );
  }

  inverse(): SO3 {
    const [w, x, y, z] = this.quaternion;
    return new SO3(normalizeQuaternion([w, -x, -y, -z]));
  }

  apply(point: Vec3): Vec3 {
    const [vx, vy, vz] = readVec3(point, "point");
    const [w, x, y, z] = this.quaternion;
    const tx = 2 * (y * vz - z * vy);
    const ty = 2 * (z * vx - x * vz);
    const tz = 2 * (x * vy - y * vx);
    return [
      vx + w * tx + (y * tz - z * ty),
      vy + w * ty + (z * tx - x * tz),
      vz + w * tz + (x * ty - y * tx),
    ];
  }

  matrix(): Float64Array {
    const [w, x, y, z] = this.quaternion;
    const xx = x * x;
    const yy = y * y;
    const zz = z * z;
    const xy = x * y;
    const xz = x * z;
    const yz = y * z;
    const wx = w * x;
    const wy = w * y;
    const wz = w * z;
    return new Float64Array([
      1 - 2 * (yy + zz),
      2 * (xy - wz),
      2 * (xz + wy),
      2 * (xy + wz),
      1 - 2 * (xx + zz),
      2 * (yz - wx),
      2 * (xz - wy),
      2 * (yz + wx),
      1 - 2 * (xx + yy),
    ]);
  }

  adjoint(): Float64Array {
    return this.matrix();
  }

  interpolate(other: SO3, t: number): SO3 {
    const target = assertSO3(other, "other");
    assertFinite(t, "t");
    const [w1, x1, y1, z1] = this.quaternion;
    let [w2, x2, y2, z2] = target.quaternion;
    let dot = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2;
    if (dot < 0) {
      w2 = -w2;
      x2 = -x2;
      y2 = -y2;
      z2 = -z2;
      dot = -dot;
    }
    const clamped = Math.min(1, dot);
    if (clamped > 1 - 1e-12) {
      return new SO3(
        normalizeQuaternion([
          w1 * (1 - t) + w2 * t,
          x1 * (1 - t) + x2 * t,
          y1 * (1 - t) + y2 * t,
          z1 * (1 - t) + z2 * t,
        ]),
      );
    }
    const theta = Math.acos(clamped);
    const sinTheta = Math.sin(theta);
    const weightThis = Math.sin((1 - t) * theta) / sinTheta;
    const weightOther = Math.sin(t * theta) / sinTheta;
    return new SO3(
      normalizeQuaternion([
        w1 * weightThis + w2 * weightOther,
        x1 * weightThis + x2 * weightOther,
        y1 * weightThis + y2 * weightOther,
        z1 * weightThis + z2 * weightOther,
      ]),
    );
  }

  angleTo(other: SO3): number {
    const target = assertSO3(other, "other");
    const [w1, x1, y1, z1] = this.quaternion;
    const [w2, x2, y2, z2] = target.quaternion;
    const relative = multiplyQuaternions(
      [w1, -x1, -y1, -z1],
      [w2, x2, y2, z2],
    );
    return (
      2 *
      Math.atan2(
        Math.hypot(relative[1], relative[2], relative[3]),
        Math.abs(relative[0]),
      )
    );
  }

  equals(other: SO3, tolerance = DEFAULT_EQUALS_TOLERANCE): boolean {
    const target = assertSO3(other, "other");
    const resolved = assertTolerance(tolerance);
    const q = this.quaternion;
    const r = target.quaternion;
    const dot = q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + q[3] * r[3];
    const sign = dot < 0 ? -1 : 1;
    return (
      Math.abs(q[0] - sign * r[0]) <= resolved &&
      Math.abs(q[1] - sign * r[1]) <= resolved &&
      Math.abs(q[2] - sign * r[2]) <= resolved &&
      Math.abs(q[3] - sign * r[3]) <= resolved
    );
  }

  validate(): true | string {
    const issue = quaternionIssue(this.quaternion);
    if (issue !== true) {
      return issue;
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SO3", {
      quaternion: [
        this.quaternion[0],
        this.quaternion[1],
        this.quaternion[2],
        this.quaternion[3],
      ],
    });
  }

  static deserialize(json: unknown): SO3 {
    const record = parseSerialized(json, "SO3");
    const raw = readArray(record, "quaternion");
    if (raw.length !== 4) {
      throw new TypeError("quaternion must have length 4");
    }
    const quaternion: Quaternion = [
      readNumberValue(raw[0], "quaternion[0]"),
      readNumberValue(raw[1], "quaternion[1]"),
      readNumberValue(raw[2], "quaternion[2]"),
      readNumberValue(raw[3], "quaternion[3]"),
    ];
    return so3FromNormalizedQuaternion(quaternion);
  }
}
