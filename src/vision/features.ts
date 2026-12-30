import {
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import { BinaryHeap } from "../heaps/binary-heap.ts";
import { KdTree } from "../spatial/kd-tree.ts";
import { SpatialHash } from "../spatial/spatial-hash.ts";

export interface Keypoint {
  x: number;
  y: number;
  scale: number;
  orientation: number;
  response: number;
  octave: number;
  layer: number;
}

const DEFAULT_CAPACITY = 16;
const INT16_MIN = -32768;
const INT16_MAX = 32767;

function assertOptionsObject(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  return value as Record<string, unknown>;
}

function assertIntegerValue(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function assertNonNegativeInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return integer;
}

function assertPositiveInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return integer;
}

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function checkFloat32(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (!Number.isFinite(Math.fround(number))) {
    throw new RangeError(`${name} is outside the float32 range`);
  }
  return number;
}

function assertArrayLike(
  value: unknown,
  name: string,
): ArrayLike<number> {
  if (
    value === null ||
    (typeof value !== "object" && typeof value !== "function") ||
    typeof (value as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const length = (value as { length: number }).length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  return value as ArrayLike<number>;
}

function assertIndex(index: unknown, size: number, name = "index"): number {
  const value = assertIntegerValue(index, name);
  if (value < 0 || value >= size) {
    throw new RangeError(`${name} is out of range`);
  }
  return value;
}

function resolveCapacity(
  value: unknown,
  fallback: number = 0,
): number {
  if (value === undefined) {
    return fallback;
  }
  return assertNonNegativeInteger(value, "capacity");
}

function checkFloat32Component(value: number, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (!Number.isFinite(Math.fround(value))) {
    throw new RangeError(`${name} is outside the float32 range`);
  }
  return value;
}

function popcount32(value: number): number {
  let word = value >>> 0;
  word = word - ((word >>> 1) & 0x5555_5555);
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}

function growCapacity(capacity: number, required: number): number {
  let next = capacity === 0 ? DEFAULT_CAPACITY : capacity;
  while (next < required) {
    next *= 2;
  }
  return next;
}

function readSerializedOrientation(value: unknown, name: string): number {
  if (value === null) {
    return Number.NaN;
  }
  if (typeof value === "number" && Number.isNaN(value)) {
    return Number.NaN;
  }
  const number = readNumberValue(value, name);
  if (number < -Math.PI || number >= Math.PI) {
    throw new TypeError(`${name} is out of range`);
  }
  return number;
}

function readSerializedInt16(value: unknown, name: string): number {
  const number = readNumberValue(value, name);
  if (!Number.isInteger(number)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (number < INT16_MIN || number > INT16_MAX) {
    throw new TypeError(`${name} is outside the int16 range`);
  }
  return number;
}

function validateKeypoint(keypoint: unknown): Keypoint {
  if (
    keypoint === null ||
    typeof keypoint !== "object" ||
    Array.isArray(keypoint)
  ) {
    throw new TypeError("keypoint must be an object");
  }
  const candidate = keypoint as Record<string, unknown>;
  const x = checkFloat32(candidate.x, "x");
  const y = checkFloat32(candidate.y, "y");
  const scale = checkFloat32(candidate.scale, "scale");
  const response = checkFloat32(candidate.response, "response");
  const orientationValue = candidate.orientation;
  let orientation: number;
  if (typeof orientationValue !== "number") {
    throw new TypeError("orientation must be a number");
  }
  if (Number.isNaN(orientationValue)) {
    orientation = orientationValue;
  } else {
    if (!Number.isFinite(orientationValue)) {
      throw new TypeError("orientation must be finite or NaN");
    }
    if (orientationValue < -Math.PI || orientationValue >= Math.PI) {
      throw new RangeError("orientation must be in [-π, π)");
    }
    orientation = orientationValue;
  }
  const octave = assertIntegerValue(candidate.octave, "octave");
  if (octave < INT16_MIN || octave > INT16_MAX) {
    throw new RangeError("octave is outside the int16 range");
  }
  const layer = assertIntegerValue(candidate.layer, "layer");
  if (layer < INT16_MIN || layer > INT16_MAX) {
    throw new RangeError("layer is outside the int16 range");
  }
  return { x, y, scale, orientation, response, octave, layer };
}

export class KeypointSet extends ContainerBase<Keypoint> {
  private _x: Float32Array;
  private _y: Float32Array;
  private _scale: Float32Array;
  private _orientation: Float32Array;
  private _response: Float32Array;
  private _octave: Int16Array;
  private _layer: Int16Array;

  constructor(options: { capacity?: number } = {}) {
    super();
    const input = assertOptionsObject(options);
    const capacity = resolveCapacity(input.capacity);
    this._x = new Float32Array(capacity);
    this._y = new Float32Array(capacity);
    this._scale = new Float32Array(capacity);
    this._orientation = new Float32Array(capacity);
    this._response = new Float32Array(capacity);
    this._octave = new Int16Array(capacity);
    this._layer = new Int16Array(capacity);
  }

  get x(): Float32Array {
    return this._x;
  }
  get y(): Float32Array {
    return this._y;
  }
  get scale(): Float32Array {
    return this._scale;
  }
  get orientation(): Float32Array {
    return this._orientation;
  }
  get response(): Float32Array {
    return this._response;
  }
  get octave(): Int16Array {
    return this._octave;
  }
  get layer(): Int16Array {
    return this._layer;
  }

  private _ensureCapacity(required: number): void {
    const current = this._x.length;
    if (required <= current) {
      return;
    }
    const capacity = growCapacity(current, required);
    const x = new Float32Array(capacity);
    x.set(this._x);
    this._x = x;
    const y = new Float32Array(capacity);
    y.set(this._y);
    this._y = y;
    const scale = new Float32Array(capacity);
    scale.set(this._scale);
    this._scale = scale;
    const orientation = new Float32Array(capacity);
    orientation.set(this._orientation);
    this._orientation = orientation;
    const response = new Float32Array(capacity);
    response.set(this._response);
    this._response = response;
    const octave = new Int16Array(capacity);
    octave.set(this._octave);
    this._octave = octave;
    const layer = new Int16Array(capacity);
    layer.set(this._layer);
    this._layer = layer;
  }

  push(keypoint: Keypoint): number {
    const value = validateKeypoint(keypoint);
    const index = this._size;
    this._ensureCapacity(index + 1);
    this._x[index] = value.x;
    this._y[index] = value.y;
    this._scale[index] = value.scale;
    this._orientation[index] = value.orientation;
    this._response[index] = value.response;
    this._octave[index] = value.octave;
    this._layer[index] = value.layer;
    this._size = index + 1;
    this.touch();
    return index;
  }

  get(index: number): Keypoint {
    const position = assertIndex(index, this._size);
    return {
      x: this._x[position] as number,
      y: this._y[position] as number,
      scale: this._scale[position] as number,
      orientation: this._orientation[position] as number,
      response: this._response[position] as number,
      octave: this._octave[position] as number,
      layer: this._layer[position] as number,
    };
  }

  set(index: number, keypoint: Keypoint): void {
    const position = assertIndex(index, this._size);
    const value = validateKeypoint(keypoint);
    this._x[position] = value.x;
    this._y[position] = value.y;
    this._scale[position] = value.scale;
    this._orientation[position] = value.orientation;
    this._response[position] = value.response;
    this._octave[position] = value.octave;
    this._layer[position] = value.layer;
    this.touch();
  }

  private _validateIndices(indices: unknown): number[] {
    const list = assertArrayLike(indices, "indices");
    const result = new Array<number>(list.length);
    for (let index = 0; index < list.length; index++) {
      result[index] = assertIndex(list[index], this._size);
    }
    return result;
  }

  select(indices: ArrayLike<number>): KeypointSet {
    const selected = this._validateIndices(indices);
    const result = new KeypointSet({ capacity: selected.length });
    for (const index of selected) {
      result.push(this.get(index));
    }
    return result;
  }

  topK(k: number): Int32Array {
    const count = assertNonNegativeInteger(k, "k");
    if (count === 0 || this._size === 0) {
      return new Int32Array(0);
    }
    const limit = Math.min(count, this._size);
    const response = this._response;
    const worseFirst = (a: number, b: number): number => {
      const ra = response[a] as number;
      const rb = response[b] as number;
      if (ra !== rb) {
        return ra - rb;
      }
      return b - a;
    };
    const heap = new BinaryHeap<number>(worseFirst);
    for (let index = 0; index < this._size; index++) {
      if (heap.size < limit) {
        heap.push(index);
      } else {
        const worst = heap.peek() as number;
        const rw = response[worst] as number;
        const ri = response[index] as number;
        if (ri > rw || (ri === rw && index < worst)) {
          heap.pop();
          heap.push(index);
        }
      }
    }
    const result = new Int32Array(heap.size);
    for (let position = result.length - 1; position >= 0; position--) {
      result[position] = heap.pop() as number;
    }
    return result;
  }

  gridSuppress(cellSize: number, perCell: number): Int32Array {
    const size = assertFiniteNumber(cellSize, "cellSize");
    if (size <= 0) {
      throw new RangeError("cellSize must be positive");
    }
    const limit = assertPositiveInteger(perCell, "perCell");
    if (this._size === 0) {
      return new Int32Array(0);
    }
    const buckets = new Map<string, number[]>();
    for (let index = 0; index < this._size; index++) {
      const cellX = Math.floor((this._x[index] as number) / size);
      const cellY = Math.floor((this._y[index] as number) / size);
      const key = `${cellX},${cellY}`;
      const bucket = buckets.get(key);
      if (bucket === undefined) {
        buckets.set(key, [index]);
      } else {
        bucket.push(index);
      }
    }
    const response = this._response;
    const better = (a: number, b: number): number => {
      const ra = response[a] as number;
      const rb = response[b] as number;
      if (ra !== rb) {
        return rb - ra;
      }
      return a - b;
    };
    const selected: number[] = [];
    for (const bucket of buckets.values()) {
      bucket.sort(better);
      const take = Math.min(limit, bucket.length);
      for (let index = 0; index < take; index++) {
        selected.push(bucket[index] as number);
      }
    }
    selected.sort(better);
    return Int32Array.from(selected);
  }

  adaptiveSuppress(k: number, robustness = 0.9): Int32Array {
    const count = assertNonNegativeInteger(k, "k");
    const ratio = assertFiniteNumber(robustness, "robustness");
    if (ratio <= 0 || ratio > 1) {
      throw new RangeError("robustness must be in (0, 1]");
    }
    if (count === 0 || this._size === 0) {
      return new Int32Array(0);
    }
    const n = this._size;
    const response = this._response;
    const x = this._x;
    const y = this._y;
    const better = (a: number, b: number): number => {
      const ra = response[a] as number;
      const rb = response[b] as number;
      if (ra !== rb) {
        return rb - ra;
      }
      return a - b;
    };
    const order = new Array<number>(n);
    for (let index = 0; index < n; index++) {
      order[index] = index;
    }
    order.sort(better);

    const tree = new KdTree<number>({ dimensions: 2 });
    const radii = new Float64Array(n);
    let inserted = 0;
    for (let position = 0; position < n; position++) {
      const current = order[position] as number;
      const threshold = ratio * (response[current] as number);
      while (
        inserted < n &&
        (response[order[inserted] as number] as number) > threshold
      ) {
        const candidate = order[inserted] as number;
        tree.insert([x[candidate] as number, y[candidate] as number], candidate);
        inserted++;
      }
      if (tree.size === 0) {
        radii[current] = Number.POSITIVE_INFINITY;
        continue;
      }
      const nearest = tree.nearest(
        [x[current] as number, y[current] as number],
        2,
      );
      let best = Number.POSITIVE_INFINITY;
      for (const candidate of nearest) {
        if (candidate.value !== current) {
          best = candidate.distance;
          break;
        }
      }
      radii[current] = best;
    }

    const ranked = new Array<number>(n);
    for (let index = 0; index < n; index++) {
      ranked[index] = index;
    }
    ranked.sort((a, b) => {
      const ra = radii[a] as number;
      const rb = radii[b] as number;
      if (ra !== rb) {
        return ra > rb ? -1 : 1;
      }
      return better(a, b);
    });
    const limit = Math.min(count, n);
    const chosen = ranked.slice(0, limit);
    chosen.sort(better);
    return Int32Array.from(chosen);
  }

  radiusSuppress(radius: number): Int32Array {
    const distance = assertFiniteNumber(radius, "radius");
    if (distance < 0) {
      throw new RangeError("radius must be non-negative");
    }
    if (this._size === 0) {
      return new Int32Array(0);
    }
    const n = this._size;
    const response = this._response;
    const x = this._x;
    const y = this._y;
    const order = new Array<number>(n);
    for (let index = 0; index < n; index++) {
      order[index] = index;
    }
    order.sort((a, b) => {
      const ra = response[a] as number;
      const rb = response[b] as number;
      if (ra !== rb) {
        return rb - ra;
      }
      return a - b;
    });
    const hash = new SpatialHash<number>({
      dimensions: 2,
      cellSize: distance > 0 ? distance : 1,
    });
    const kept: number[] = [];
    for (const index of order) {
      const point = [x[index] as number, y[index] as number] as const;
      const neighbors = hash.range(point as unknown as number[], distance);
      if (neighbors.length === 0) {
        kept.push(index);
        hash.insert(point as unknown as number[], index);
      }
    }
    return Int32Array.from(kept);
  }

  clear(): void {
    this._size = 0;
    this.touch();
  }

  toArray(): Keypoint[] {
    const result = new Array<Keypoint>(this._size);
    for (let index = 0; index < this._size; index++) {
      result[index] = this.get(index);
    }
    return result;
  }

  [Symbol.iterator](): IterableIterator<Keypoint> {
    return this.snapshotIterator(this.toArray());
  }

  validate(): true | string {
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size must be a non-negative integer";
    }
    const columns: unknown[] = [
      this._x,
      this._y,
      this._scale,
      this._orientation,
      this._response,
      this._octave,
      this._layer,
    ];
    if (!(this._x instanceof Float32Array)) {
      return "x must be a Float32Array";
    }
    const capacity = this._x.length;
    if (
      !(this._y instanceof Float32Array) ||
      !(this._scale instanceof Float32Array) ||
      !(this._orientation instanceof Float32Array) ||
      !(this._response instanceof Float32Array) ||
      !(this._octave instanceof Int16Array) ||
      !(this._layer instanceof Int16Array)
    ) {
      return "a keypoint column has the wrong type";
    }
    for (const column of columns) {
      if ((column as { length: number }).length !== capacity) {
        return "keypoint columns have different lengths";
      }
    }
    if (this._size > capacity) {
      return "size exceeds column capacity";
    }
    for (let index = 0; index < this._size; index++) {
      if (
        !Number.isFinite(this._x[index]) ||
        !Number.isFinite(this._y[index]) ||
        !Number.isFinite(this._scale[index]) ||
        !Number.isFinite(this._response[index])
      ) {
        return `a keypoint at index ${index} has a non-finite value`;
      }
      const orientation = this._orientation[index] as number;
      if (!Number.isNaN(orientation) && !Number.isFinite(orientation)) {
        return `a keypoint at index ${index} has a non-finite orientation`;
      }
    }
    return true;
  }

  serialize(): string {
    const n = this._size;
    return serializeRecord("KeypointSet", {
      x: Array.from(this._x.subarray(0, n)),
      y: Array.from(this._y.subarray(0, n)),
      scale: Array.from(this._scale.subarray(0, n)),
      orientation: Array.from(this._orientation.subarray(0, n)),
      response: Array.from(this._response.subarray(0, n)),
      octave: Array.from(this._octave.subarray(0, n)),
      layer: Array.from(this._layer.subarray(0, n)),
    });
  }

  static deserialize(json: unknown): KeypointSet {
    const record = parseSerialized(json, "KeypointSet");
    const xRaw = readArray(record, "x");
    const yRaw = readArray(record, "y");
    const scaleRaw = readArray(record, "scale");
    const orientationRaw = readArray(record, "orientation");
    const responseRaw = readArray(record, "response");
    const octaveRaw = readArray(record, "octave");
    const layerRaw = readArray(record, "layer");
    const n = xRaw.length;
    if (
      yRaw.length !== n ||
      scaleRaw.length !== n ||
      orientationRaw.length !== n ||
      responseRaw.length !== n ||
      octaveRaw.length !== n ||
      layerRaw.length !== n
    ) {
      throw new TypeError("keypoint columns must have the same length");
    }
    const result = new KeypointSet({ capacity: n });
    for (let index = 0; index < n; index++) {
      result.push({
        x: readNumberValue(xRaw[index], `x[${index}]`),
        y: readNumberValue(yRaw[index], `y[${index}]`),
        scale: readNumberValue(scaleRaw[index], `scale[${index}]`),
        orientation: readSerializedOrientation(
          orientationRaw[index],
          `orientation[${index}]`,
        ),
        response: readNumberValue(responseRaw[index], `response[${index}]`),
        octave: readSerializedInt16(octaveRaw[index], `octave[${index}]`),
        layer: readSerializedInt16(layerRaw[index], `layer[${index}]`),
      });
    }
    if (result.validate() !== true) {
      throw new TypeError("serialized keypoint set is malformed");
    }
    return result;
  }
}

export class DescriptorMatrix extends ContainerBase<Float32Array> {
  readonly dimensions: number;
  private _dimensions: number;
  private _data: Float32Array;

  constructor(
    dimensions: number,
    options: {
      capacity?: number;
      data?: Float32Array | ArrayLike<number>;
      copy?: boolean;
    } = {},
  ) {
    super();
    const dims = assertPositiveInteger(dimensions, "dimensions");
    const input = assertOptionsObject(options);
    const copy = input.copy === undefined ? true : input.copy;
    if (typeof copy !== "boolean") {
      throw new TypeError("copy must be a boolean");
    }
    this._dimensions = dims;
    this.dimensions = dims;

    if (input.data === undefined) {
      const capacity = resolveCapacity(input.capacity);
      this._data = new Float32Array(capacity * dims);
      return;
    }

    const raw = input.data;
    if (copy === false) {
      if (!(raw instanceof Float32Array)) {
        throw new TypeError("data must be a Float32Array when copy is false");
      }
      if (raw.length % dims !== 0) {
        throw new RangeError("data length must be a multiple of dimensions");
      }
      const rows = raw.length / dims;
      if (input.capacity !== undefined) {
        const capacity = resolveCapacity(input.capacity);
        if (capacity !== rows) {
          throw new RangeError(
            "capacity must match the number of rows in data",
          );
        }
      }
      for (let index = 0; index < raw.length; index++) {
        if (typeof raw[index] !== "number" || !Number.isFinite(raw[index])) {
          throw new TypeError(`data[${index}] must be a finite number`);
        }
      }
      this._data = raw;
      this._size = rows;
      return;
    }

    const source = assertArrayLike(raw, "data");
    if (source.length % dims !== 0) {
      throw new RangeError("data length must be a multiple of dimensions");
    }
    const rows = source.length / dims;
    const capacity = resolveCapacity(input.capacity, rows);
    if (capacity < rows) {
      throw new RangeError("capacity must be at least the number of rows");
    }
    const data = new Float32Array(capacity * dims);
    for (let index = 0; index < source.length; index++) {
      const value = checkFloat32Component(
        source[index] as number,
        `data[${index}]`,
      );
      data[index] = value;
    }
    this._data = data;
    this._size = rows;
  }

  get data(): Float32Array {
    return this._data;
  }

  private _ensureCapacity(required: number): void {
    const current = this._data.length / this._dimensions;
    if (required <= current) {
      return;
    }
    const capacity = growCapacity(current, required);
    const next = new Float32Array(capacity * this._dimensions);
    next.set(this._data);
    this._data = next;
  }

  row(index: number): Float32Array {
    const position = assertIndex(index, this._size);
    const start = position * this._dimensions;
    return this._data.subarray(start, start + this._dimensions);
  }

  push(descriptor: ArrayLike<number>): number {
    const source = assertArrayLike(descriptor, "descriptor");
    if (source.length !== this._dimensions) {
      throw new RangeError(
        `descriptor must have length ${this._dimensions}`,
      );
    }
    const dims = this._dimensions;
    for (let index = 0; index < dims; index++) {
      checkFloat32Component(source[index] as number, `descriptor[${index}]`);
    }
    const position = this._size;
    this._ensureCapacity(position + 1);
    const offset = position * dims;
    for (let index = 0; index < dims; index++) {
      this._data[offset + index] = source[index] as number;
    }
    this._size = position + 1;
    this.touch();
    return position;
  }

  normalize(norm: "l2" | "l1" | "root" = "l2"): this {
    if (norm !== "l2" && norm !== "l1" && norm !== "root") {
      throw new TypeError("norm must be 'l2', 'l1', or 'root'");
    }
    const dims = this._dimensions;
    const n = this._size;
    if (norm === "root") {
      for (let index = 0; index < n * dims; index++) {
        if ((this._data[index] as number) < 0) {
          throw new RangeError(
            "root normalization requires non-negative components",
          );
        }
      }
    }
    for (let row = 0; row < n; row++) {
      const offset = row * dims;
      if (norm === "l2") {
        let sum = 0;
        for (let index = 0; index < dims; index++) {
          const value = this._data[offset + index] as number;
          sum += value * value;
        }
        if (sum === 0) {
          continue;
        }
        const inverse = 1 / Math.sqrt(sum);
        for (let index = 0; index < dims; index++) {
          this._data[offset + index] =
            (this._data[offset + index] as number) * inverse;
        }
      } else {
        let sum = 0;
        for (let index = 0; index < dims; index++) {
          sum += Math.abs(this._data[offset + index] as number);
        }
        if (sum === 0) {
          continue;
        }
        if (norm === "l1") {
          for (let index = 0; index < dims; index++) {
            this._data[offset + index] =
              (this._data[offset + index] as number) / sum;
          }
        } else {
          for (let index = 0; index < dims; index++) {
            this._data[offset + index] = Math.sqrt(
              (this._data[offset + index] as number) / sum,
            );
          }
        }
      }
    }
    this.touch();
    return this;
  }

  distance(
    i: number,
    other: DescriptorMatrix | ArrayLike<number>,
    j?: number,
    metric: "l2" | "l2squared" | "cosine" = "l2",
  ): number {
    const row = assertIndex(i, this._size);
    if (metric !== "l2" && metric !== "l2squared" && metric !== "cosine") {
      throw new TypeError("metric must be 'l2', 'l2squared', or 'cosine'");
    }
    const dims = this._dimensions;
    let otherMatrix: DescriptorMatrix | undefined;
    let otherOffset = 0;
    let otherVector: ArrayLike<number> | undefined;
    if (other instanceof DescriptorMatrix) {
      if (other._dimensions !== dims) {
        throw new RangeError("descriptor dimensions must match");
      }
      otherMatrix = other;
      const otherRow =
        j === undefined ? 0 : assertIndex(j, other._size, "j");
      otherOffset = otherRow * dims;
    } else {
      otherVector = assertArrayLike(other, "other");
      if (otherVector.length !== dims) {
        throw new RangeError(`other must have length ${dims}`);
      }
    }
    const selfOffset = row * dims;
    const a = this._data;
    const b = otherMatrix !== undefined ? otherMatrix._data : undefined;
    const readOther = (index: number): number => {
      const value =
        b !== undefined
          ? (b[otherOffset + index] as number)
          : (otherVector![index] as number);
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError("other descriptor components must be finite");
      }
      return value;
    };
    const readSelf = (index: number): number => {
      const value = a[selfOffset + index] as number;
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError("descriptor components must be finite");
      }
      return value;
    };
    if (metric === "cosine") {
      let dot = 0;
      let selfNorm = 0;
      let otherNorm = 0;
      for (let index = 0; index < dims; index++) {
        const av = readSelf(index);
        const bv = readOther(index);
        dot += av * bv;
        selfNorm += av * av;
        otherNorm += bv * bv;
      }
      if (selfNorm === 0 || otherNorm === 0) {
        return selfNorm === 0 && otherNorm === 0 ? 0 : 1;
      }
      return 1 - dot / Math.sqrt(selfNorm * otherNorm);
    }
    let sum = 0;
    for (let index = 0; index < dims; index++) {
      const difference = readSelf(index) - readOther(index);
      sum += difference * difference;
    }
    return metric === "l2squared" ? sum : Math.sqrt(sum);
  }

  select(indices: ArrayLike<number>): DescriptorMatrix {
    const list = assertArrayLike(indices, "indices");
    const dims = this._dimensions;
    const data = new Float32Array(list.length * dims);
    for (let position = 0; position < list.length; position++) {
      const sourceIndex = assertIndex(list[position], this._size);
      const start = sourceIndex * dims;
      data.set(this._data.subarray(start, start + dims), position * dims);
    }
    return new DescriptorMatrix(dims, { data, copy: false });
  }

  clear(): void {
    this._size = 0;
    this.touch();
  }

  toArray(): Float32Array[] {
    const result = new Array<Float32Array>(this._size);
    for (let index = 0; index < this._size; index++) {
      result[index] = this.row(index).slice();
    }
    return result;
  }

  [Symbol.iterator](): IterableIterator<Float32Array> {
    return this.snapshotIterator(this.toArray());
  }

  validate(): true | string {
    if (this.dimensions !== this._dimensions) {
      return "dimensions do not match the backing store";
    }
    if (!Number.isInteger(this._dimensions) || this._dimensions < 1) {
      return "dimensions must be a positive integer";
    }
    if (!(this._data instanceof Float32Array)) {
      return "data must be a Float32Array";
    }
    if (this._data.length % this._dimensions !== 0) {
      return "data length must be a multiple of dimensions";
    }
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._size * this._dimensions > this._data.length) {
      return "size exceeds data capacity";
    }
    const live = this._size * this._dimensions;
    for (let index = 0; index < live; index++) {
      if (
        typeof this._data[index] !== "number" ||
        !Number.isFinite(this._data[index])
      ) {
        return `descriptor component at position ${index} is not finite`;
      }
    }
    return true;
  }

  serialize(): string {
    const live = this._size * this._dimensions;
    return serializeRecord("DescriptorMatrix", {
      dimensions: this._dimensions,
      values: Array.from(this._data.subarray(0, live)),
    });
  }

  static deserialize(json: unknown): DescriptorMatrix {
    const record = parseSerialized(json, "DescriptorMatrix");
    const dimensions = readInteger(record, "dimensions");
    if (dimensions < 1) {
      throw new TypeError("dimensions must be positive");
    }
    const raw = readArray(record, "values");
    if (raw.length % dimensions !== 0) {
      throw new TypeError("values length must be a multiple of dimensions");
    }
    const data = new Float32Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      data[index] = readNumberValue(raw[index], `values[${index}]`);
    }
    const matrix = new DescriptorMatrix(dimensions, { data, copy: false });
    if (matrix.validate() !== true) {
      throw new TypeError("serialized descriptor matrix is malformed");
    }
    return matrix;
  }
}

export class BinaryDescriptorSet extends ContainerBase<Uint32Array> {
  readonly bits: number;
  readonly wordsPerDescriptor: number;
  private _bits: number;
  private _words: number;
  private _data: Uint32Array;

  constructor(
    bits: number,
    options: {
      capacity?: number;
      data?: Uint32Array | ArrayLike<number>;
      copy?: boolean;
    } = {},
  ) {
    super();
    const bitCount = assertPositiveInteger(bits, "bits");
    if (bitCount % 32 !== 0) {
      throw new RangeError("bits must be a multiple of 32");
    }
    const input = assertOptionsObject(options);
    const copy = input.copy === undefined ? true : input.copy;
    if (typeof copy !== "boolean") {
      throw new TypeError("copy must be a boolean");
    }
    this._bits = bitCount;
    this._words = bitCount / 32;
    this.bits = bitCount;
    this.wordsPerDescriptor = bitCount / 32;

    if (input.data === undefined) {
      const capacity = resolveCapacity(input.capacity);
      this._data = new Uint32Array(capacity * this._words);
      return;
    }

    const raw = input.data;
    if (copy === false) {
      if (!(raw instanceof Uint32Array)) {
        throw new TypeError("data must be a Uint32Array when copy is false");
      }
      if (raw.length % this._words !== 0) {
        throw new RangeError("data length must be a multiple of wordsPerDescriptor");
      }
      const rows = raw.length / this._words;
      if (input.capacity !== undefined) {
        const capacity = resolveCapacity(input.capacity);
        if (capacity !== rows) {
          throw new RangeError(
            "capacity must match the number of rows in data",
          );
        }
      }
      this._data = raw;
      this._size = rows;
      return;
    }

    const source = assertArrayLike(raw, "data");
    if (source.length % this._words !== 0) {
      throw new RangeError("data length must be a multiple of wordsPerDescriptor");
    }
    const rows = source.length / this._words;
    const capacity = resolveCapacity(input.capacity, rows);
    if (capacity < rows) {
      throw new RangeError("capacity must be at least the number of rows");
    }
    const data = new Uint32Array(capacity * this._words);
    for (let index = 0; index < source.length; index++) {
      const value = source[index] as number;
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`data[${index}] must be a finite number`);
      }
      if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) {
        throw new RangeError(`data[${index}] must be a uint32`);
      }
      data[index] = value;
    }
    this._data = data;
    this._size = rows;
  }

  get data(): Uint32Array {
    return this._data;
  }

  private _ensureCapacity(required: number): void {
    const current = this._data.length / this._words;
    if (required <= current) {
      return;
    }
    const capacity = growCapacity(current, required);
    const next = new Uint32Array(capacity * this._words);
    next.set(this._data);
    this._data = next;
  }

  row(index: number): Uint32Array {
    const position = assertIndex(index, this._size);
    const start = position * this._words;
    return this._data.subarray(start, start + this._words);
  }

  push(descriptor: ArrayLike<number> | Uint32Array): number {
    const source = assertArrayLike(descriptor, "descriptor");
    const words = this._words;
    const bits = this._bits;
    const length = source.length;
    if (length !== bits && length !== words) {
      throw new RangeError(
        `descriptor must have length ${bits} (bits) or ${words} (words)`,
      );
    }
    const position = this._size;
    if (length === bits) {
      for (let bit = 0; bit < bits; bit++) {
        const value = source[bit] as number;
        if (typeof value !== "number") {
          throw new TypeError(`descriptor[${bit}] must be a number`);
        }
        if (value !== 0 && value !== 1) {
          throw new RangeError(`descriptor[${bit}] must be 0 or 1`);
        }
      }
      this._ensureCapacity(position + 1);
      const offset = position * words;
      for (let word = 0; word < words; word++) {
        let value = 0;
        const base = word * 32;
        for (let bit = 0; bit < 32; bit++) {
          if ((source[base + bit] as number) === 1) {
            value |= 1 << bit;
          }
        }
        this._data[offset + word] = value >>> 0;
      }
    } else {
      for (let word = 0; word < words; word++) {
        const value = source[word] as number;
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(`descriptor[${word}] must be a finite number`);
        }
        if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) {
          throw new RangeError(`descriptor[${word}] must be a uint32`);
        }
      }
      this._ensureCapacity(position + 1);
      const offset = position * words;
      for (let word = 0; word < words; word++) {
        this._data[offset + word] = source[word] as number;
      }
    }
    this._size = position + 1;
    this.touch();
    return position;
  }

  bit(index: number, position: number): 0 | 1 {
    const row = assertIndex(index, this._size);
    const bit = assertIntegerValue(position, "position");
    if (bit < 0 || bit >= this._bits) {
      throw new RangeError("position is out of range");
    }
    const word = this._data[row * this._words + (bit >>> 5)] as number;
    return ((word >>> (bit & 31)) & 1) as 0 | 1;
  }

  hamming(
    i: number,
    other: BinaryDescriptorSet | Uint32Array,
    j?: number,
  ): number {
    const row = assertIndex(i, this._size);
    const words = this._words;
    let otherData: Uint32Array;
    let otherOffset = 0;
    if (other instanceof BinaryDescriptorSet) {
      if (other._bits !== this._bits) {
        throw new RangeError("descriptor bit lengths must match");
      }
      const otherRow = j === undefined ? 0 : assertIndex(j, other._size, "j");
      otherData = other._data;
      otherOffset = otherRow * words;
    } else if (other instanceof Uint32Array) {
      if (other.length !== words) {
        throw new RangeError(`other must have length ${words}`);
      }
      otherData = other;
    } else {
      throw new TypeError(
        "other must be a BinaryDescriptorSet or Uint32Array",
      );
    }
    const offset = row * words;
    let distance = 0;
    for (let word = 0; word < words; word++) {
      const a = this._data[offset + word] as number;
      const b = otherData[otherOffset + word] as number;
      distance += popcount32((a ^ b) >>> 0);
    }
    return distance;
  }

  select(indices: ArrayLike<number>): BinaryDescriptorSet {
    const list = assertArrayLike(indices, "indices");
    const words = this._words;
    const data = new Uint32Array(list.length * words);
    for (let position = 0; position < list.length; position++) {
      const sourceIndex = assertIndex(list[position], this._size);
      const start = sourceIndex * words;
      data.set(this._data.subarray(start, start + words), position * words);
    }
    return new BinaryDescriptorSet(this._bits, { data, copy: false });
  }

  clear(): void {
    this._size = 0;
    this.touch();
  }

  toArray(): Uint32Array[] {
    const result = new Array<Uint32Array>(this._size);
    for (let index = 0; index < this._size; index++) {
      result[index] = this.row(index).slice();
    }
    return result;
  }

  [Symbol.iterator](): IterableIterator<Uint32Array> {
    return this.snapshotIterator(this.toArray());
  }

  validate(): true | string {
    if (this.bits !== this._bits) {
      return "bits do not match the backing store";
    }
    if (this.wordsPerDescriptor !== this._words) {
      return "wordsPerDescriptor does not match the backing store";
    }
    if (!Number.isInteger(this._bits) || this._bits < 32 || this._bits % 32 !== 0) {
      return "bits must be a positive multiple of 32";
    }
    if (this._words !== this._bits / 32) {
      return "wordsPerDescriptor does not match bits";
    }
    if (!(this._data instanceof Uint32Array)) {
      return "data must be a Uint32Array";
    }
    if (this._data.length % this._words !== 0) {
      return "data length must be a multiple of wordsPerDescriptor";
    }
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._size * this._words > this._data.length) {
      return "size exceeds data capacity";
    }
    return true;
  }

  serialize(): string {
    const live = this._size * this._words;
    return serializeRecord("BinaryDescriptorSet", {
      bits: this._bits,
      values: Array.from(this._data.subarray(0, live)),
    });
  }

  static deserialize(json: unknown): BinaryDescriptorSet {
    const record = parseSerialized(json, "BinaryDescriptorSet");
    const bits = readInteger(record, "bits");
    if (bits < 32 || bits % 32 !== 0) {
      throw new TypeError("bits must be a positive multiple of 32");
    }
    const words = bits / 32;
    const raw = readArray(record, "values");
    if (raw.length % words !== 0) {
      throw new TypeError("values length must be a multiple of wordsPerDescriptor");
    }
    const data = new Uint32Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      const value = readNumberValue(raw[index], `values[${index}]`);
      if (!Number.isInteger(value)) {
        throw new TypeError(`values[${index}] must be an integer`);
      }
      if (value < 0 || value > 0xffff_ffff) {
        throw new TypeError(`values[${index}] must be a uint32`);
      }
      data[index] = value;
    }
    const set = new BinaryDescriptorSet(bits, { data, copy: false });
    if (set.validate() !== true) {
      throw new TypeError("serialized binary descriptor set is malformed");
    }
    return set;
  }
}
