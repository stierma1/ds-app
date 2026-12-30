import {
  parseSerialized,
  readNumber,
  serializeRecord,
  type Serializable,
} from "../core/index.ts";

export interface PinholeIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  skew?: number;
}

export interface PinholeCameraSize {
  width: number;
  height: number;
}

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function assertPositiveNumber(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (number <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return number;
}

function assertPositiveInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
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
    assertFiniteNumber(array[0], `${name}[0]`),
    assertFiniteNumber(array[1], `${name}[1]`),
    assertFiniteNumber(array[2], `${name}[2]`),
  ];
}

export class PinholeCamera implements Serializable {
  readonly fx: number;
  readonly fy: number;
  readonly cx: number;
  readonly cy: number;
  readonly skew: number;
  readonly width: number | undefined;
  readonly height: number | undefined;

  constructor(intrinsics: PinholeIntrinsics, size?: PinholeCameraSize) {
    if (
      intrinsics === null ||
      typeof intrinsics !== "object" ||
      Array.isArray(intrinsics)
    ) {
      throw new TypeError("intrinsics must be an object");
    }
    this.fx = assertPositiveNumber(intrinsics.fx, "fx");
    this.fy = assertPositiveNumber(intrinsics.fy, "fy");
    this.cx = assertFiniteNumber(intrinsics.cx, "cx");
    this.cy = assertFiniteNumber(intrinsics.cy, "cy");
    this.skew =
      intrinsics.skew === undefined
        ? 0
        : assertFiniteNumber(intrinsics.skew, "skew");
    if (size !== undefined) {
      if (size === null || typeof size !== "object" || Array.isArray(size)) {
        throw new TypeError("size must be an object");
      }
      this.width = assertPositiveInteger(size.width, "width");
      this.height = assertPositiveInteger(size.height, "height");
    } else {
      this.width = undefined;
      this.height = undefined;
    }
  }

  project(point: [number, number, number]): [number, number] | undefined;
  project(point: readonly [number, number, number]): [number, number] | undefined;
  project(point: ArrayLike<number>): [number, number] | undefined;
  project(point: ArrayLike<number>): [number, number] | undefined {
    const [x, y, z] = readVec3(point, "point");
    if (z <= 0) {
      return undefined;
    }
    const inverseDepth = 1 / z;
    return [
      (this.fx * x + this.skew * y) * inverseDepth + this.cx,
      this.fy * y * inverseDepth + this.cy,
    ];
  }

  unproject(x: number, y: number, depth: number): [number, number, number] {
    const px = assertFiniteNumber(x, "x");
    const py = assertFiniteNumber(y, "y");
    const z = assertFiniteNumber(depth, "depth");
    const normalizedY = (py - this.cy) / this.fy;
    const normalizedX = (px - this.cx - this.skew * normalizedY) / this.fx;
    return [normalizedX * z, normalizedY * z, z];
  }

  ray(x: number, y: number): [number, number, number] {
    const [nx, ny] = this.normalize(x, y);
    const length = Math.hypot(nx, ny, 1);
    return [nx / length, ny / length, 1 / length];
  }

  matrix(): Float64Array {
    return new Float64Array([
      this.fx,
      this.skew,
      this.cx,
      0,
      this.fy,
      this.cy,
      0,
      0,
      1,
    ]);
  }

  inverseMatrix(): Float64Array {
    const fx = this.fx;
    const fy = this.fy;
    const skew = this.skew;
    const cx = this.cx;
    const cy = this.cy;
    const denom = fx * fy;
    return new Float64Array([
      1 / fx,
      -skew / denom,
      (skew * cy - cx * fy) / denom,
      0,
      1 / fy,
      -cy / fy,
      0,
      0,
      1,
    ]);
  }

  normalize(x: number, y: number): [number, number] {
    const px = assertFiniteNumber(x, "x");
    const py = assertFiniteNumber(y, "y");
    const normalizedY = (py - this.cy) / this.fy;
    const normalizedX = (px - this.cx - this.skew * normalizedY) / this.fx;
    return [normalizedX, normalizedY];
  }

  scaled(factor: number): PinholeCamera {
    const scale = assertPositiveNumber(factor, "factor");
    const size =
      this.width !== undefined && this.height !== undefined
        ? {
            width: Math.max(1, Math.ceil(this.width * scale)),
            height: Math.max(1, Math.ceil(this.height * scale)),
          }
        : undefined;
    return new PinholeCamera(
      {
        fx: this.fx * scale,
        fy: this.fy * scale,
        cx: (this.cx + 0.5) * scale - 0.5,
        cy: (this.cy + 0.5) * scale - 0.5,
        skew: this.skew * scale,
      },
      size,
    );
  }

  contains(x: number, y: number): boolean {
    if (this.width === undefined || this.height === undefined) {
      throw new TypeError("camera size is required for contains");
    }
    const px = assertFiniteNumber(x, "x");
    const py = assertFiniteNumber(y, "y");
    return px >= 0 && py >= 0 && px < this.width && py < this.height;
  }

  validate(): true | string {
    if (typeof this.fx !== "number" || !Number.isFinite(this.fx) || this.fx <= 0) {
      return "fx must be a positive finite number";
    }
    if (typeof this.fy !== "number" || !Number.isFinite(this.fy) || this.fy <= 0) {
      return "fy must be a positive finite number";
    }
    if (typeof this.cx !== "number" || !Number.isFinite(this.cx)) {
      return "cx must be a finite number";
    }
    if (typeof this.cy !== "number" || !Number.isFinite(this.cy)) {
      return "cy must be a finite number";
    }
    if (typeof this.skew !== "number" || !Number.isFinite(this.skew)) {
      return "skew must be a finite number";
    }
    if (this.width !== undefined && (!Number.isInteger(this.width) || this.width < 1)) {
      return "width must be a positive integer";
    }
    if (this.height !== undefined && (!Number.isInteger(this.height) || this.height < 1)) {
      return "height must be a positive integer";
    }
    if ((this.width === undefined) !== (this.height === undefined)) {
      return "width and height must both be defined or both undefined";
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      fx: this.fx,
      fy: this.fy,
      cx: this.cx,
      cy: this.cy,
      skew: this.skew,
    };
    if (this.width !== undefined && this.height !== undefined) {
      payload.width = this.width;
      payload.height = this.height;
    }
    return serializeRecord("PinholeCamera", payload);
  }

  static deserialize(json: unknown): PinholeCamera {
    const record = parseSerialized(json, "PinholeCamera");
    const fx = readNumber(record, "fx");
    const fy = readNumber(record, "fy");
    const cx = readNumber(record, "cx");
    const cy = readNumber(record, "cy");
    const skew = record.skew === undefined ? 0 : readNumber(record, "skew");
    let size: PinholeCameraSize | undefined;
    if (record.width !== undefined || record.height !== undefined) {
      const width = record.width;
      const height = record.height;
      if (
        typeof width !== "number" ||
        !Number.isInteger(width) ||
        width < 1 ||
        typeof height !== "number" ||
        !Number.isInteger(height) ||
        height < 1
      ) {
        throw new TypeError("camera width and height must be positive integers");
      }
      size = { width, height };
    }
    if (fx <= 0 || fy <= 0) {
      throw new TypeError("fx and fy must be positive");
    }
    return new PinholeCamera({ fx, fy, cx, cy, skew }, size);
  }
}
