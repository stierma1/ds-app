import { BitSet } from "../../sets/index.ts";
import type {
  Bit,
  Connectivity,
  MorphologyKernel,
  PixelInput,
} from "./types.ts";

/** O(1): validates positive integer image dimensions. */
export function requireDimensions(
  width: number,
  height: number,
): void {
  if (!Number.isInteger(width) || width < 1) {
    throw new RangeError("width must be a positive integer");
  }
  if (!Number.isInteger(height) || height < 1) {
    throw new RangeError("height must be a positive integer");
  }
}

/** O(1): validates an integer pixel coordinate. */
export function requireInteger(value: number, name: string): void {
  if (!Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
}

/** O(1): smallest power of two at least `value`. */
export function nextPowerOfTwo(value: number): number {
  let result = 1;
  while (result < value) {
    result *= 2;
  }
  return result;
}

/** O(1): exact base-two logarithm of a power of two. */
export function exactLog2(value: number): number {
  let exponent = 0;
  let remaining = value;
  while (remaining > 1) {
    remaining /= 2;
    exponent++;
  }
  return exponent;
}

/** O(1): converts a boolean/0/1 input into a 0/1 number. */
export function readBit(value: unknown, name = "value"): Bit {
  if (value === true || value === 1) {
    return 1;
  }
  if (value === false || value === 0) {
    return 0;
  }
  throw new TypeError(`${name} must be a boolean or 0/1`);
}

/** O(1): validates a connectivity option. */
export function readConnectivity(
  value: unknown,
  fallback: Connectivity = 4,
): Connectivity {
  if (value === undefined) {
    return fallback;
  }
  if (value !== 4 && value !== 8) {
    throw new RangeError("connectivity must be 4 or 8");
  }
  return value;
}

/** O(1): parses `[x, y]` or `{ x, y }` into an integer pixel coordinate. */
export function readPixelInput(value: PixelInput, name = "seed"): [number, number] {
  let x: unknown;
  let y: unknown;
  if (Array.isArray(value)) {
    if (value.length !== 2) {
      throw new TypeError(`${name} must be an [x, y] pair`);
    }
    x = value[0];
    y = value[1];
  } else if (value !== null && typeof value === "object") {
    x = (value as { x?: unknown }).x;
    y = (value as { y?: unknown }).y;
  } else {
    throw new TypeError(`${name} must be an [x, y] pair or { x, y }`);
  }
  if (typeof x !== "number" || !Number.isInteger(x)) {
    throw new TypeError(`${name}.x must be an integer`);
  }
  if (typeof y !== "number" || !Number.isInteger(y)) {
    throw new TypeError(`${name}.y must be an integer`);
  }
  return [x, y];
}

/** O(W·H): normalizes a flat array, typed array, BitSet, or row matrix into 0/1 bytes. */
export function normalizeBits(
  bits: unknown,
  width: number,
  height: number,
): Uint8Array {
  requireDimensions(width, height);
  const total = width * height;
  const data = new Uint8Array(total);
  if (bits === undefined) {
    return data;
  }
  if (bits instanceof BitSet) {
    if (bits.universe !== total) {
      throw new RangeError("BitSet universe must equal width * height");
    }
    for (const index of bits.toArray()) {
      data[index] = 1;
    }
    return data;
  }
  if (typeof bits === "string") {
    if (bits.length !== total) {
      throw new RangeError("bit string length must equal width * height");
    }
    for (let index = 0; index < total; index++) {
      const character = bits[index];
      if (character === "1" || character === "#") {
        data[index] = 1;
      } else if (character === "0" || character === ".") {
        data[index] = 0;
      } else {
        throw new TypeError("bit string characters must be 0/1, ., or #");
      }
    }
    return data;
  }
  if (Array.isArray(bits) && bits.length > 0 && Array.isArray(bits[0])) {
    if (bits.length !== height) {
      throw new RangeError("row count must equal height");
    }
    for (let y = 0; y < height; y++) {
      const row = bits[y] as unknown[];
      if (!Array.isArray(row) || row.length !== width) {
        throw new RangeError("each row must have length width");
      }
      for (let x = 0; x < width; x++) {
        data[y * width + x] = readBit(row[x], "pixel");
      }
    }
    return data;
  }
  let values: unknown[];
  if (
    bits !== null &&
    typeof bits === "object" &&
    typeof (bits as { length?: unknown }).length === "number"
  ) {
    values = Array.from(bits as ArrayLike<unknown>);
  } else if (
    bits !== null &&
    typeof bits === "object" &&
    typeof (bits as { [Symbol.iterator]?: unknown })[Symbol.iterator] === "function"
  ) {
    values = Array.from(bits as Iterable<unknown>);
  } else {
    throw new TypeError("bits must be an array, typed array, BitSet, or row matrix");
  }
  if (values.length !== total) {
    throw new RangeError("bits length must equal width * height");
  }
  for (let index = 0; index < total; index++) {
    data[index] = readBit(values[index], "pixel");
  }
  return data;
}

export interface ResolvedKernel {
  readonly w: number;
  readonly h: number;
  readonly anchorX: number;
  readonly anchorY: number;
  readonly border: Bit;
}

/** O(1): validates and resolves a rectangular morphology kernel. */
export function readKernel(kernel: MorphologyKernel): ResolvedKernel {
  if (kernel === null || typeof kernel !== "object" || Array.isArray(kernel)) {
    throw new TypeError("kernel must be an object with w and h");
  }
  const { w, h } = kernel;
  if (!Number.isInteger(w) || w < 1) {
    throw new RangeError("kernel width must be a positive integer");
  }
  if (!Number.isInteger(h) || h < 1) {
    throw new RangeError("kernel height must be a positive integer");
  }
  const anchorX = kernel.anchorX ?? Math.floor(w / 2);
  const anchorY = kernel.anchorY ?? Math.floor(h / 2);
  if (!Number.isInteger(anchorX) || anchorX < 0 || anchorX >= w) {
    throw new RangeError("kernel anchorX must be an integer in [0, w)");
  }
  if (!Number.isInteger(anchorY) || anchorY < 0 || anchorY >= h) {
    throw new RangeError("kernel anchorY must be an integer in [0, h)");
  }
  const border = kernel.border === undefined ? 0 : readBit(kernel.border, "kernel border");
  return { w, h, anchorX, anchorY, border };
}
