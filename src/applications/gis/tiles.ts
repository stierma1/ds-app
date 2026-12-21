import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readObject,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import type { Bounds } from "../../core/index.ts";
import { BPlusTree } from "../../b-trees/index.ts";
import { mortonCellBounds, mortonCode } from "../../quadtrees/index.ts";
import {
  boundsIntersect2D,
  fromCoreBounds,
  pointInBounds,
  readBounds2D,
  readPoint2D,
  toCoreBounds,
} from "./geometry.ts";
import type {
  Bounds2D,
  GeohashArea,
  HilbertEntry,
  HilbertKeyStoreOptions,
  Point2D,
} from "./types.ts";

const GEOHASH_ALPHABET = "0123456789bcdefghjkmnpqrstuvwxyz";
const GEOHASH_LOOKUP = new Map(
  [...GEOHASH_ALPHABET].map((character, index) => [character, index]),
);
const MAX_HILBERT_BITS = 26;
const KEY_SHIFT = 32n;
const SEQ_MASK = (1n << KEY_SHIFT) - 1n;

function compareBigInt(a: bigint, b: bigint): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** O(1): validates Hilbert bits per axis. */
function resolveBits(value: number | undefined, name = "bits"): number {
  const bits = value ?? 16;
  if (typeof bits !== "number" || !Number.isInteger(bits)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (bits < 1 || bits > MAX_HILBERT_BITS) {
    throw new RangeError(`${name} must be between 1 and ${MAX_HILBERT_BITS}`);
  }
  return bits;
}

/** O(1): normalizes a coordinate to a cell index in `[0, 2^bits - 1]`. */
function quantizeCoordinate(
  value: number,
  min: number,
  max: number,
  scale: number,
): number {
  if (max === min) {
    return 0;
  }
  const span = max - min;
  let normalized: number;
  if (Number.isFinite(span)) {
    normalized = (value - min) / span;
  } else {
    const magnitude = Math.max(Math.abs(min), Math.abs(max), Math.abs(value), 1);
    const low = min / magnitude;
    const high = max / magnitude;
    normalized = (value / magnitude - low) / (high - low);
  }
  normalized = Math.min(1, Math.max(0, normalized));
  const cell = Math.floor(normalized * scale);
  return Math.min(scale - 1, Math.max(0, cell));
}

/** O(1): cell index back to a world coordinate at the cell's lower edge. */
function dequantizeCoordinate(
  cell: number,
  min: number,
  max: number,
  scale: number,
): number {
  if (max === min) {
    return min;
  }
  const span = max - min;
  if (Number.isFinite(span)) {
    return min + (cell / scale) * span;
  }
  const magnitude = Math.max(Math.abs(min), Math.abs(max), 1);
  const low = min / magnitude;
  const high = max / magnitude;
  return (low + (cell / scale) * (high - low)) * magnitude;
}

/**
 * O(bits): Hilbert curve index of an integer cell `(x, y)` in a `2^bits × 2^bits` grid.
 * The curve is the standard recursive rotation Hilbert order, giving contiguous curves through
 * aligned quadtree blocks.
 */
export function hilbertIndex(
  x: number,
  y: number,
  bits: number,
): bigint {
  const resolved = resolveBits(bits);
  const scale = 2 ** resolved;
  if (
    !Number.isInteger(x) ||
    !Number.isInteger(y) ||
    x < 0 ||
    y < 0 ||
    x >= scale ||
    y >= scale
  ) {
    throw new RangeError("hilbert cell coordinates are outside the grid");
  }
  let px = x;
  let py = y;
  let distance = 0n;
  const n = scale;
  for (let s = scale / 2; s >= 1; s /= 2) {
    const rx = Math.floor(px / s) % 2;
    const ry = Math.floor(py / s) % 2;
    distance += BigInt(s) * BigInt(s) * BigInt((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        px = n - 1 - px;
        py = n - 1 - py;
      }
      const swap = px;
      px = py;
      py = swap;
    }
  }
  return distance;
}

/** O(bits): inverse of {@link hilbertIndex}; returns integer cell coordinates `[x, y]`. */
export function hilbertDecode(
  distance: bigint,
  bits: number,
): [number, number] {
  const resolved = resolveBits(bits);
  const scale = 2 ** resolved;
  if (distance < 0n || distance >= BigInt(scale) * BigInt(scale)) {
    throw new RangeError("hilbert index is outside the grid");
  }
  let t = distance;
  let x = 0;
  let y = 0;
  for (let s = 1; s < scale; s *= 2) {
    const rx = Number((t >> 1n) & 1n);
    const ry = Number((t ^ BigInt(rx)) & 1n);
    if (ry === 0) {
      if (rx === 1) {
        x = s - 1 - x;
        y = s - 1 - y;
      }
      const swap = x;
      x = y;
      y = swap;
    }
    x += s * rx;
    y += s * ry;
    t >>= 2n;
  }
  return [x, y];
}

/** O(bits): Hilbert key of a world point quantized inside `bounds`. */
export function hilbertKeyForPoint(
  point: Point2D,
  bounds: Bounds2D,
  bits = 16,
): bigint {
  const resolved = resolveBits(bits);
  const checkedBounds = readBounds2D(bounds);
  const checkedPoint = readPoint2D(point);
  const scale = 2 ** resolved;
  const x = quantizeCoordinate(
    checkedPoint[0],
    checkedBounds.min[0],
    checkedBounds.max[0],
    scale,
  );
  const y = quantizeCoordinate(
    checkedPoint[1],
    checkedBounds.min[1],
    checkedBounds.max[1],
    scale,
  );
  return hilbertIndex(x, y, resolved);
}

/** O(bits): world bounds of the Hilbert cell encoded by `key`. */
export function hilbertCellBounds(
  key: bigint,
  bounds: Bounds2D,
  bits = 16,
): Bounds2D {
  const resolved = resolveBits(bits);
  const checkedBounds = readBounds2D(bounds);
  const scale = 2 ** resolved;
  const [x, y] = hilbertDecode(key, resolved);
  const x0 = dequantizeCoordinate(x, checkedBounds.min[0], checkedBounds.max[0], scale);
  const x1 = dequantizeCoordinate(x + 1, checkedBounds.min[0], checkedBounds.max[0], scale);
  const y0 = dequantizeCoordinate(y, checkedBounds.min[1], checkedBounds.max[1], scale);
  const y1 = dequantizeCoordinate(y + 1, checkedBounds.min[1], checkedBounds.max[1], scale);
  return { min: [x0, y0], max: [x1, y1] };
}

/**
 * O(precision): base-32 geohash of a longitude/latitude point. Longitude is in `[-180, 180]` and
 * latitude in `[-90, 90]`; `geohashDecode(geohashEncode(p, n)).bounds` is the quantized cell.
 */
export function geohashEncode(point: Point2D, precision = 12): string {
  const [lon, lat] = readPoint2D(point);
  if (lon < -180 || lon > 180) {
    throw new RangeError("longitude must be between -180 and 180");
  }
  if (lat < -90 || lat > 90) {
    throw new RangeError("latitude must be between -90 and 90");
  }
  if (!Number.isInteger(precision) || precision < 1 || precision > 22) {
    throw new RangeError("geohash precision must be an integer between 1 and 22");
  }
  let lonMin = -180;
  let lonMax = 180;
  let latMin = -90;
  let latMax = 90;
  let bits = 0;
  let value = 0;
  let even = true;
  let hash = "";
  const totalBits = precision * 5;
  while (hash.length < precision) {
    if (even) {
      const mid = (lonMin + lonMax) / 2;
      if (lon >= mid) {
        value = value * 2 + 1;
        lonMin = mid;
      } else {
        value *= 2;
        lonMax = mid;
      }
    } else {
      const mid = (latMin + latMax) / 2;
      if (lat >= mid) {
        value = value * 2 + 1;
        latMin = mid;
      } else {
        value *= 2;
        latMax = mid;
      }
    }
    even = !even;
    bits++;
    if (bits === 5) {
      hash += GEOHASH_ALPHABET[value] as string;
      value = 0;
      bits = 0;
    }
  }
  if (totalBits > 0 && hash.length === 0) {
    throw new Error("unreachable");
  }
  return hash;
}

/** O(length): decodes a base-32 geohash into its cell bounds and centre. */
export function geohashDecode(hash: string): GeohashArea {
  if (typeof hash !== "string" || hash.length === 0) {
    throw new TypeError("geohash must be a non-empty string");
  }
  const normalized = hash.toLowerCase();
  let lonMin = -180;
  let lonMax = 180;
  let latMin = -90;
  let latMax = 90;
  let even = true;
  for (const character of normalized) {
    const digit = GEOHASH_LOOKUP.get(character);
    if (digit === undefined) {
      throw new RangeError(`invalid geohash character ${character}`);
    }
    for (let bit = 4; bit >= 0; bit--) {
      const set = (digit >> bit) & 1;
      if (even) {
        const mid = (lonMin + lonMax) / 2;
        if (set === 1) lonMin = mid;
        else lonMax = mid;
      } else {
        const mid = (latMin + latMax) / 2;
        if (set === 1) latMin = mid;
        else latMax = mid;
      }
      even = !even;
    }
  }
  return {
    hash: normalized,
    precision: normalized.length,
    bounds: { min: [lonMin, latMin], max: [lonMax, latMax] },
    center: [(lonMin + lonMax) / 2, (latMin + latMax) / 2],
  };
}

interface HilbertRecord<T> {
  readonly key: bigint;
  readonly hilbert: bigint;
  readonly point: Point2D;
  readonly value: T;
  seq: number;
}

interface BlockRange {
  readonly lo: bigint;
  readonly hi: bigint;
}

/** O(blocks): appends contiguous Hilbert cell intervals covering an integer cell rectangle. */
function collectBlockRanges(
  x0: number,
  y0: number,
  size: number,
  qx0: number,
  qy0: number,
  qx1: number,
  qy1: number,
  bits: number,
  stopSize: number,
  ranges: BlockRange[],
): void {
  const x1 = x0 + size - 1;
  const y1 = y0 + size - 1;
  if (x1 < qx0 || y1 < qy0 || x0 > qx1 || y0 > qy1) {
    return;
  }
  const fullyInside = qx0 <= x0 && x1 <= qx1 && qy0 <= y0 && y1 <= qy1;
  if (fullyInside || size <= stopSize) {
    const cellBits = Math.round(Math.log2(size));
    const lowCode = hilbertIndex(x0, y0, bits);
    const shift = BigInt(2 * cellBits);
    const prefix = lowCode >> shift;
    const lo = prefix << shift;
    const hi = ((prefix + 1n) << shift) - 1n;
    ranges.push({ lo, hi });
    return;
  }
  const half = size / 2;
  collectBlockRanges(x0, y0, half, qx0, qy0, qx1, qy1, bits, stopSize, ranges);
  collectBlockRanges(x0 + half, y0, half, qx0, qy0, qx1, qy1, bits, stopSize, ranges);
  collectBlockRanges(x0, y0 + half, half, qx0, qy0, qx1, qy1, bits, stopSize, ranges);
  collectBlockRanges(x0 + half, y0 + half, half, qx0, qy0, qx1, qy1, bits, stopSize, ranges);
}

/** O(1): exact-coordinate map key for deletion. */
function pointKey(point: Point2D): string {
  return `${point[0]},${point[1]}`;
}

/**
 * Hilbert-keyed feature tile store built on a Part 14 B+-tree.
 *
 * Every entry is stored under the composite key `(hilbertKey << 32) | sequence`, so `window`
 * decomposes the query box into aligned quadtree blocks, turns each block into one contiguous
 * Hilbert interval, and performs a small number of B+-tree range scans. This is the storage layout
 * used by tile servers: a map tile becomes O(blocks) leaf scans instead of a full feature scan.
 *
 * Performance summary (`N` entries, `B` B+-tree order, `b` quadtree blocks covering a window,
 * `s` stored points in those covering blocks, `k` reported points, `h = log_B N`):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `insert` | O(h + bits) | `hilbertIndex` per point plus one B+-tree insert |
 * | `delete` | O(h + d) | `d` duplicate points at the exact coordinate |
 * | `window` | O(b·h + s + k log k) typical | Subdivides only to blocks at most 64 cells across, scans each block once, and filters points exactly |
 * | `range` | O(h + k) | Direct inclusive Hilbert-key range scan |
 * | `keyAt` | O(bits) | Pure Hilbert encoding |
 * | `toArray` / `validate` | O(N) | B+-tree leaf scan |
 * | Space | O(N) | One B+-tree entry per point |
 */
export class HilbertKeyStore<T> extends ContainerBase<T> {
  readonly bounds: Bounds2D;
  readonly bits: number;
  readonly order: number;
  private readonly tree: BPlusTree<bigint, HilbertRecord<T>>;
  private readonly records = new Map<bigint, HilbertRecord<T>>();
  private readonly byPoint = new Map<string, Set<bigint>>();
  private nextSequence = 0;

  /** O(1): validates bounds, bits, and tree order. */
  constructor(options: HilbertKeyStoreOptions) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("HilbertKeyStore options must be an object");
    }
    this.bounds = readBounds2D(options.bounds);
    this.bits = resolveBits(options.bits);
    const order = options.order ?? 4;
    if (!Number.isInteger(order) || order < 3) {
      throw new RangeError("order must be an integer at least 3");
    }
    this.order = order;
    this.tree = new BPlusTree<bigint, HilbertRecord<T>>({
      compare: compareBigInt,
      order,
    });
  }

  /** O(bits): Hilbert key of a map point inside the store universe. */
  keyAt(point: Point2D): bigint {
    return hilbertKeyForPoint(point, this.bounds, this.bits);
  }

  /** O(h + bits): inserts a point/value pair and returns its Hilbert entry handle. */
  insert(point: Point2D, value: T): HilbertEntry<T> {
    assertDefined(value, "value");
    const checked = readPoint2D(point);
    if (!pointInBounds(checked, this.bounds)) {
      throw new RangeError("point is outside the tile bounds");
    }
    if (this.nextSequence > Number(SEQ_MASK)) {
      throw new RangeError("HilbertKeyStore sequence space is exhausted");
    }
    const hilbert = hilbertKeyForPoint(checked, this.bounds, this.bits);
    const key = (hilbert << KEY_SHIFT) | BigInt(this.nextSequence++);
    const record: HilbertRecord<T> = {
      key,
      hilbert,
      point: checked,
      value,
      seq: this.nextSequence,
    };
    this.tree.set(key, record);
    this.records.set(key, record);
    const pointId = pointKey(checked);
    let keys = this.byPoint.get(pointId);
    if (keys === undefined) {
      keys = new Set();
      this.byPoint.set(pointId, keys);
    }
    keys.add(key);
    this._size++;
    this.touch();
    return { key, hilbert, point: [checked[0], checked[1]], value };
  }

  /** O(h + d): removes the oldest matching point/value pair. */
  delete(point: Point2D, value?: T): boolean {
    const checked = readPoint2D(point);
    const pointId = pointKey(checked);
    const keys = this.byPoint.get(pointId);
    if (keys === undefined) {
      return false;
    }
    let targetKey: bigint | undefined;
    for (const key of keys) {
      const record = this.records.get(key);
      if (record !== undefined && (value === undefined || record.value === value)) {
        targetKey = key;
        break;
      }
    }
    if (targetKey === undefined) {
      return false;
    }
    keys.delete(targetKey);
    if (keys.size === 0) {
      this.byPoint.delete(pointId);
    }
    this.records.delete(targetKey);
    this.tree.delete(targetKey);
    this._size--;
    this.touch();
    return true;
  }

  /** O(h + k): inclusive Hilbert-key range scan between two cell keys. */
  range(loHilbert: bigint, hiHilbert: bigint): T[] {
    if (loHilbert > hiHilbert) {
      return [];
    }
    const lo = loHilbert << KEY_SHIFT;
    const hi = (hiHilbert << KEY_SHIFT) | SEQ_MASK;
    const values: T[] = [];
    for (const [, record] of this.tree.range(lo, hi)) {
      values.push(record.value);
    }
    return values;
  }

  /**
   * O(b·h + s + k log k) typical: reports stored values whose anchor point lies in the closed
   * window. The window is decomposed into aligned quadtree blocks, each contributing one contiguous
   * Hilbert interval; boundary slivers stop at a coarse block and the exact point filter discards
   * the extra candidates. Results are returned in ascending Hilbert-key order.
   */
  window(bounds: Bounds2D): T[] {
    const query = readBounds2D(bounds);
    if (!boundsIntersect2D(query, this.bounds)) {
      return [];
    }
    const scale = 2 ** this.bits;
    const minX = quantizeCoordinate(
      Math.max(query.min[0], this.bounds.min[0]),
      this.bounds.min[0],
      this.bounds.max[0],
      scale,
    );
    const maxX = quantizeCoordinate(
      Math.min(query.max[0], this.bounds.max[0]),
      this.bounds.min[0],
      this.bounds.max[0],
      scale,
    );
    const minY = quantizeCoordinate(
      Math.max(query.min[1], this.bounds.min[1]),
      this.bounds.min[1],
      this.bounds.max[1],
      scale,
    );
    const maxY = quantizeCoordinate(
      Math.min(query.max[1], this.bounds.max[1]),
      this.bounds.min[1],
      this.bounds.max[1],
      scale,
    );
    const ranges: BlockRange[] = [];
    // Stop subdividing boundary slivers at a block of at most 64 cells across: intersecting
    // blocks are disjoint and the exact point filter discards points outside the query, so a
    // window costs a few range scans instead of one scan per boundary cell.
    const stopSize = 2 ** Math.max(0, this.bits - 6);
    collectBlockRanges(
      0,
      0,
      scale,
      minX,
      minY,
      maxX,
      maxY,
      this.bits,
      stopSize,
      ranges,
    );
    const found = new Map<bigint, T>();
    for (const block of ranges) {
      const lo = block.lo << KEY_SHIFT;
      const hi = (block.hi << KEY_SHIFT) | SEQ_MASK;
      for (const [key, record] of this.tree.range(lo, hi)) {
        if (pointInBounds(record.point, query)) {
          found.set(key, record.value);
        }
      }
    }
    return [...found.entries()]
      .sort((a, b) => compareBigInt(a[0], b[0]))
      .map(([, value]) => value);
  }

  /** Alias for {@link window}. */
  query(bounds: Bounds2D): T[] {
    return this.window(bounds);
  }

  /** Alias for {@link window}. */
  search(bounds: Bounds2D): T[] {
    return this.window(bounds);
  }

  /** O(N): entries in ascending Hilbert-key order. */
  override toArray(): T[] {
    return [...this.tree.entries()].map(([, record]) => record.value);
  }

  /** O(N) snapshot, O(1) per step; mutations invalidate live iterators. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): discards every entry and resets the B+-tree. */
  override clear(): void {
    this.tree.clear();
    this.records.clear();
    this.byPoint.clear();
    this.nextSequence = 0;
    this._size = 0;
    this.touch();
  }

  /** O(1): B+-tree simulated page counters, useful for block-transfer checks. */
  get pageStats(): {
    readonly reads: number;
    readonly writes: number;
    readonly blockTransfers: number;
  } {
    return this.tree.pageStats;
  }

  /** O(1): number of simulated block transfers since the last reset. */
  get blockTransfers(): number {
    return this.tree.blockTransfers;
  }

  /** O(1): zeroes the B+-tree page counters. */
  resetPageCounters(): void {
    this.tree.resetPageCounters();
  }

  /** O(N): validates the B+-tree, key encoding, point bounds, and record indexes. */
  override validate(): true | string {
    const treeCheck = this.tree.validate();
    if (treeCheck !== true) {
      return `tile tree: ${treeCheck}`;
    }
    if (this.tree.size !== this._size || this.records.size !== this._size) {
      return `size is ${this._size} but tree holds ${this.tree.size} and map holds ${this.records.size}`;
    }
    let seen = 0;
    for (const [key, record] of this.tree.entries()) {
      seen++;
      if (key !== record.key) {
        return "tile tree key does not match its record";
      }
      if (this.records.get(key) !== record) {
        return "tile record map entry is missing or duplicated";
      }
      if (!pointInBounds(record.point, this.bounds)) {
        return "tile record point is outside the store bounds";
      }
      const expectedHilbert = hilbertKeyForPoint(
        record.point,
        this.bounds,
        this.bits,
      );
      if (record.hilbert !== expectedHilbert) {
        return "tile record Hilbert key does not match its point";
      }
      if ((key >> KEY_SHIFT) !== expectedHilbert) {
        return "tile tree composite key does not match its Hilbert key";
      }
      const keys = this.byPoint.get(pointKey(record.point));
      if (keys === undefined || !keys.has(key)) {
        return "tile point index is missing a record";
      }
    }
    if (seen !== this._size) {
      return `tile tree iteration yielded ${seen} entries but size is ${this._size}`;
    }
    return true;
  }

  /** O(N): serializes bounds, options, and point/value entries in Hilbert order. */
  override serialize(): string {
    return serializeRecord("HilbertKeyStore", {
      bounds: {
        min: [...this.bounds.min],
        max: [...this.bounds.max],
      },
      bits: this.bits,
      order: this.order,
      entries: [...this.tree.entries()].map(([, record]) => ({
        point: [...record.point],
        value: record.value,
      })),
    });
  }

  /** O(N log N): restores a store from {@link serialize}. */
  static deserialize<T>(json: unknown): HilbertKeyStore<T> {
    const record = parseSerialized(json, "HilbertKeyStore");
    const boundsRaw = readObject(record.bounds, "bounds");
    const bounds = readBounds2D(boundsRaw);
    const bits = resolveBits(readInteger(record, "bits"));
    const order = readInteger(record, "order");
    const rawEntries = readArray(record, "entries");
    const store = new HilbertKeyStore<T>({ bounds, bits, order });
    for (let index = 0; index < rawEntries.length; index++) {
      const item = readObject(rawEntries[index], `entries[${index}]`);
      const point = readPoint2D(item.point, `entries[${index}].point`);
      store.insert(point, readValue<T>(item.value, `entries[${index}].value`));
    }
    return store;
  }
}

/** Convenience wrapper: Morton cell bounds through the Part 18 helper. */
export function mortonTileBounds(
  point: Point2D,
  bounds: Bounds2D,
  resolution = 16,
): { code: bigint; bounds: Bounds2D } {
  const core: Bounds = toCoreBounds(bounds);
  const code = mortonCode(point, core, resolution);
  return {
    code,
    bounds: fromCoreBounds(mortonCellBounds(code, core, resolution)),
  };
}
