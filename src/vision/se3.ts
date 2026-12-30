import {
  parseSerialized,
  readArray,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import type { DenseMatrix } from "../numeric/dense.ts";
import {
  SO3,
  so3FromNormalizedQuaternion,
  type Vec3,
} from "./so3.ts";

const SMALL_ANGLE = 1e-6;
const MATRIX_TOLERANCE = 1e-9;
const DEFAULT_EQUALS_TOLERANCE = 1e-9;

type SE3Tangent = readonly [
  number,
  number,
  number,
  number,
  number,
  number,
];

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

function readTangent(value: unknown, name: string): SE3Tangent {
  if (
    value === null ||
    typeof value !== "object" ||
    typeof (value as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of six numbers`);
  }
  const array = value as ArrayLike<number>;
  if (array.length !== 6) {
    throw new RangeError(`${name} must have length 6`);
  }
  return [
    assertFinite(array[0], `${name}[0]`),
    assertFinite(array[1], `${name}[1]`),
    assertFinite(array[2], `${name}[2]`),
    assertFinite(array[3], `${name}[3]`),
    assertFinite(array[4], `${name}[4]`),
    assertFinite(array[5], `${name}[5]`),
  ];
}

function cross(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function add(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): [number, number, number] {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function readMatrixValues(
  input: ArrayLike<number> | DenseMatrix,
): { values: Float64Array; full: boolean } {
  const candidate = input as unknown;
  if (
    candidate !== null &&
    typeof candidate === "object" &&
    typeof (candidate as { rows?: unknown }).rows === "number" &&
    typeof (candidate as { columns?: unknown }).columns === "number" &&
    typeof (candidate as { get?: unknown }).get === "function"
  ) {
    const matrix = candidate as DenseMatrix;
    const rows = matrix.rows;
    const columns = matrix.columns;
    if (!((rows === 4 && columns === 4) || (rows === 3 && columns === 4))) {
      throw new RangeError("matrix must be 4 x 4 or 3 x 4");
    }
    const values = new Float64Array(rows * columns);
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        values[row * columns + column] = assertFinite(
          matrix.get(row, column),
          `m[${row * columns + column}]`,
        );
      }
    }
    return { values, full: rows === 4 };
  }
  if (
    candidate === null ||
    typeof candidate !== "object" ||
    typeof (candidate as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError("matrix must be an array-like of twelve or sixteen numbers");
  }
  const array = candidate as ArrayLike<number>;
  if (array.length !== 16 && array.length !== 12) {
    throw new RangeError("matrix must have length 12 or 16");
  }
  const values = new Float64Array(array.length);
  for (let index = 0; index < array.length; index++) {
    values[index] = assertFinite(array[index], `m[${index}]`);
  }
  return { values, full: array.length === 16 };
}

function assertSE3(value: unknown, name: string): SE3 {
  if (!(value instanceof SE3)) {
    throw new TypeError(`${name} must be an SE3`);
  }
  return value;
}

/**
 * Immutable 3-D rigid motion `(R, t)` with `x -> R x + t`.
 */
export class SE3 {
  readonly rotation: SO3;
  readonly translation: Vec3;

  constructor(rotation: SO3, translation: Vec3) {
    if (!(rotation instanceof SO3)) {
      throw new TypeError("rotation must be an SO3");
    }
    if (rotation.validate() !== true) {
      throw new TypeError("rotation must be a valid SO3");
    }
    const t = readVec3(translation, "translation");
    this.rotation = rotation;
    this.translation = t;
  }

  static identity(): SE3 {
    return new SE3(SO3.identity(), [0, 0, 0]);
  }

  static exp(xi: SE3Tangent): SE3 {
    const [rx, ry, rz, wx, wy, wz] = readTangent(xi, "xi");
    const omega: [number, number, number] = [wx, wy, wz];
    const rho: [number, number, number] = [rx, ry, rz];
    const rotation = SO3.exp(omega);
    const theta = Math.hypot(wx, wy, wz);
    let a: number;
    let b: number;
    if (theta < SMALL_ANGLE) {
      const theta2 = theta * theta;
      const theta4 = theta2 * theta2;
      const theta6 = theta4 * theta2;
      a = 1 / 2 - theta2 / 24 + theta4 / 720 - theta6 / 40320;
      b = 1 / 6 - theta2 / 120 + theta4 / 5040 - theta6 / 362880;
    } else {
      a = (1 - Math.cos(theta)) / (theta * theta);
      b = (theta - Math.sin(theta)) / (theta * theta * theta);
    }
    const kRho = cross(omega, rho);
    const k2Rho = cross(omega, kRho);
    const translation: [number, number, number] = [
      rho[0] + a * kRho[0] + b * k2Rho[0],
      rho[1] + a * kRho[1] + b * k2Rho[1],
      rho[2] + a * kRho[2] + b * k2Rho[2],
    ];
    return new SE3(rotation, translation);
  }

  static fromMatrix(
    m: ArrayLike<number> | DenseMatrix,
    options: { project?: boolean } = {},
  ): SE3 {
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    if (options.project !== undefined && typeof options.project !== "boolean") {
      throw new TypeError("project must be a boolean");
    }
    const { values, full } = readMatrixValues(m);
    if (full) {
      if (
        Math.abs((values[12] as number) - 0) > MATRIX_TOLERANCE ||
        Math.abs((values[13] as number) - 0) > MATRIX_TOLERANCE ||
        Math.abs((values[14] as number) - 0) > MATRIX_TOLERANCE ||
        Math.abs((values[15] as number) - 1) > MATRIX_TOLERANCE
      ) {
        throw new RangeError("matrix bottom row must be [0, 0, 0, 1]");
      }
    }
    const rotationValues = [
      values[0] as number,
      values[1] as number,
      values[2] as number,
      values[4] as number,
      values[5] as number,
      values[6] as number,
      values[8] as number,
      values[9] as number,
      values[10] as number,
    ];
    const rotation = SO3.fromMatrix(rotationValues, options);
    const translation: [number, number, number] = [
      values[3] as number,
      values[7] as number,
      values[11] as number,
    ];
    return new SE3(rotation, translation);
  }

  log(): [number, number, number, number, number, number] {
    const omegaTuple = this.rotation.log();
    const omega: [number, number, number] = [
      omegaTuple[0],
      omegaTuple[1],
      omegaTuple[2],
    ];
    const t = this.translation;
    const theta = Math.hypot(omega[0], omega[1], omega[2]);
    let c: number;
    if (theta < SMALL_ANGLE) {
      const theta2 = theta * theta;
      const theta4 = theta2 * theta2;
      const theta6 = theta4 * theta2;
      c = 1 / 12 + theta2 / 720 + theta4 / 30240 + theta6 / 1209600;
    } else {
      const half = theta / 2;
      const cot = Math.cos(half) / Math.sin(half);
      c = (1 - half * cot) / (theta * theta);
    }
    const kt = cross(omega, t);
    const k2t = cross(omega, kt);
    return [
      t[0] - 0.5 * kt[0] + c * k2t[0],
      t[1] - 0.5 * kt[1] + c * k2t[1],
      t[2] - 0.5 * kt[2] + c * k2t[2],
      omega[0],
      omega[1],
      omega[2],
    ];
  }

  compose(other: SE3): SE3 {
    const right = assertSE3(other, "other");
    const rotation = this.rotation.compose(right.rotation);
    const translated = this.rotation.apply(right.translation);
    const translation = add(translated, this.translation);
    return new SE3(rotation, translation);
  }

  inverse(): SE3 {
    const rotation = this.rotation.inverse();
    const t = this.translation;
    const translation = rotation.apply([-t[0], -t[1], -t[2]]);
    return new SE3(rotation, translation);
  }

  apply(point: Vec3): Vec3 {
    const [px, py, pz] = readVec3(point, "point");
    const rotated = this.rotation.apply([px, py, pz]);
    const t = this.translation;
    return [rotated[0] + t[0], rotated[1] + t[1], rotated[2] + t[2]];
  }

  matrix(): Float64Array {
    const r = this.rotation.matrix();
    const t = this.translation;
    return new Float64Array([
      r[0] as number,
      r[1] as number,
      r[2] as number,
      t[0],
      r[3] as number,
      r[4] as number,
      r[5] as number,
      t[1],
      r[6] as number,
      r[7] as number,
      r[8] as number,
      t[2],
      0,
      0,
      0,
      1,
    ]);
  }

  adjoint(): Float64Array {
    const r = this.rotation.matrix();
    const [tx, ty, tz] = this.translation;
    const skew = [
      0,
      -tz,
      ty,
      tz,
      0,
      -tx,
      -ty,
      tx,
      0,
    ];
    const upperRight = new Float64Array(9);
    for (let row = 0; row < 3; row++) {
      for (let column = 0; column < 3; column++) {
        let sum = 0;
        for (let k = 0; k < 3; k++) {
          sum +=
            (skew[row * 3 + k] as number) * (r[k * 3 + column] as number);
        }
        upperRight[row * 3 + column] = sum;
      }
    }
    const result = new Float64Array(36);
    for (let row = 0; row < 3; row++) {
      for (let column = 0; column < 3; column++) {
        result[row * 6 + column] = r[row * 3 + column] as number;
        result[row * 6 + 3 + column] = upperRight[row * 3 + column] as number;
        result[(row + 3) * 6 + 3 + column] = r[row * 3 + column] as number;
      }
    }
    return result;
  }

  interpolate(other: SE3, t: number): SE3 {
    const target = assertSE3(other, "other");
    assertFinite(t, "t");
    const relative = this.inverse().compose(target);
    const delta = relative.log();
    const scaled: [number, number, number, number, number, number] = [
      delta[0] * t,
      delta[1] * t,
      delta[2] * t,
      delta[3] * t,
      delta[4] * t,
      delta[5] * t,
    ];
    return this.compose(SE3.exp(scaled));
  }

  equals(other: SE3, tolerance = DEFAULT_EQUALS_TOLERANCE): boolean {
    const target = assertSE3(other, "other");
    const resolved = assertTolerance(tolerance);
    if (!this.rotation.equals(target.rotation, resolved)) {
      return false;
    }
    const a = this.translation;
    const b = target.translation;
    return (
      Math.abs(a[0] - b[0]) <= resolved &&
      Math.abs(a[1] - b[1]) <= resolved &&
      Math.abs(a[2] - b[2]) <= resolved
    );
  }

  validate(): true | string {
    if (!(this.rotation instanceof SO3)) {
      return "rotation must be an SO3";
    }
    const rotationValidation = this.rotation.validate();
    if (rotationValidation !== true) {
      return `rotation is invalid: ${rotationValidation}`;
    }
    const translation: unknown = this.translation;
    if (!Array.isArray(translation) || translation.length !== 3) {
      return "translation must be an array of length 3";
    }
    for (let index = 0; index < 3; index++) {
      const value: unknown = translation[index];
      if (typeof value !== "number" || !Number.isFinite(value)) {
        return `translation[${index}] must be a finite number`;
      }
    }
    return true;
  }

  serialize(): string {
    const q = this.rotation.quaternion;
    return serializeRecord("SE3", {
      quaternion: [q[0], q[1], q[2], q[3]],
      translation: [
        this.translation[0],
        this.translation[1],
        this.translation[2],
      ],
    });
  }

  static deserialize(json: unknown): SE3 {
    const record = parseSerialized(json, "SE3");
    const rawQuaternion = readArray(record, "quaternion");
    if (rawQuaternion.length !== 4) {
      throw new TypeError("quaternion must have length 4");
    }
    const rotation = so3FromNormalizedQuaternion([
      readNumberValue(rawQuaternion[0], "quaternion[0]"),
      readNumberValue(rawQuaternion[1], "quaternion[1]"),
      readNumberValue(rawQuaternion[2], "quaternion[2]"),
      readNumberValue(rawQuaternion[3], "quaternion[3]"),
    ]);
    const rawTranslation = readArray(record, "translation");
    if (rawTranslation.length !== 3) {
      throw new TypeError("translation must have length 3");
    }
    const translation: [number, number, number] = [
      readNumberValue(rawTranslation[0], "translation[0]"),
      readNumberValue(rawTranslation[1], "translation[1]"),
      readNumberValue(rawTranslation[2], "translation[2]"),
    ];
    return new SE3(rotation, translation);
  }
}
