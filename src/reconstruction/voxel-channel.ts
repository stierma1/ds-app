export type VoxelChannelType = "uint8" | "uint16" | "float32" | "float64";

export type VoxelChannelArray =
  | Uint8Array
  | Uint16Array
  | Float32Array
  | Float64Array;

export interface VoxelChannelSpec {
  readonly name: string;
  readonly type: VoxelChannelType;
  readonly fill: number;
}

const CHANNEL_TYPES: readonly VoxelChannelType[] = [
  "uint8",
  "uint16",
  "float32",
  "float64",
];

export function assertVoxelOptions(
  value: unknown,
  name = "options",
): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value as Record<string, unknown>;
}

export function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

export function assertPositiveNumber(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (number <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return number;
}

export function assertNonNegativeNumber(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (number < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return number;
}

export function assertIntegerValue(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

export function assertPositiveInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return integer;
}

export function assertNonNegativeInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return integer;
}

export function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

export function readVec3(value: unknown, name: string): [number, number, number] {
  if (
    value === null ||
    (typeof value !== "object" && typeof value !== "function") ||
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

export function assertChannelType(
  value: unknown,
  name: string,
): VoxelChannelType {
  if (typeof value !== "string" || !CHANNEL_TYPES.includes(value as VoxelChannelType)) {
    throw new TypeError(`${name} must be a voxel channel type`);
  }
  return value as VoxelChannelType;
}

export function createVoxelChannelArray(
  type: VoxelChannelType,
  length: number,
): VoxelChannelArray {
  switch (type) {
    case "uint8":
      return new Uint8Array(length);
    case "uint16":
      return new Uint16Array(length);
    case "float32":
      return new Float32Array(length);
    case "float64":
      return new Float64Array(length);
  }
}

export function channelArrayMatchesType(
  array: unknown,
  type: VoxelChannelType,
): boolean {
  switch (type) {
    case "uint8":
      return array instanceof Uint8Array;
    case "uint16":
      return array instanceof Uint16Array;
    case "float32":
      return array instanceof Float32Array;
    case "float64":
      return array instanceof Float64Array;
  }
}

export function checkVoxelChannelValue(
  value: unknown,
  type: VoxelChannelType,
  name: string,
): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (type === "uint8" || type === "uint16") {
    if (!Number.isInteger(value)) {
      throw new RangeError(`${name} must be an integer for ${type}`);
    }
    const max = type === "uint8" ? 255 : 65535;
    if (value < 0 || value > max) {
      throw new RangeError(`${name} is outside the ${type} range`);
    }
  } else if (type === "float32" && !Number.isFinite(Math.fround(value))) {
    throw new RangeError(`${name} is outside the float32 range`);
  }
  return value;
}

export function resolveVoxelChannels(
  channels: unknown,
  fill: unknown,
): VoxelChannelSpec[] {
  const channelRecord = assertVoxelOptions(channels, "channels");
  const fillRecord =
    fill === undefined ? {} : assertVoxelOptions(fill, "fill");
  const names = Object.keys(channelRecord);
  const specs: VoxelChannelSpec[] = [];
  for (const name of names) {
    if (name.length === 0) {
      throw new TypeError("channel names must be non-empty strings");
    }
    const type = assertChannelType(channelRecord[name], `channels.${name}`);
    const rawFill = fillRecord[name];
    const fillValue =
      rawFill === undefined
        ? 0
        : checkVoxelChannelValue(rawFill, type, `fill.${name}`);
    specs.push({ name, type, fill: fillValue });
  }
  for (const name of Object.keys(fillRecord)) {
    if (!Object.prototype.hasOwnProperty.call(channelRecord, name)) {
      throw new TypeError(`fill.${name} does not name a channel`);
    }
  }
  return specs;
}

export function isPowerOfTwo(value: number): boolean {
  return Number.isInteger(value) && value > 0 && (value & (value - 1)) === 0;
}
