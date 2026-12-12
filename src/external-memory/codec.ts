import type { BlockStore } from "./types.ts";

/**
 * Binary block codec for the external-memory structures. Every node, leaf,
 * buffer, and run is serialized into an `ArrayBuffer` and written through the
 * {@link BlockStore}; nothing is kept in JavaScript memory between operations
 * except a constant-size superblock and the documented `O(M)` working set.
 *
 * Encodable values are plain data: `null`, booleans, numbers (including `NaN`,
 * infinities, and `-0`), strings, bigints, `Date`s, dense arrays, and plain
 * objects (prototype `Object.prototype` or `null`) whose properties are
 * encodable. `undefined`, functions, symbols, class instances, sparse arrays,
 * and cycles throw `TypeError`. A block payload that does not decode throws
 * `TypeError`.
 */

const MAGIC = 0xb7;
const VERSION = 1;
const HEADER = 6;

const T_NULL = 0;
const T_FALSE = 1;
const T_TRUE = 2;
const T_FLOAT = 3;
const T_INT = 4;
const T_STRING = 5;
const T_ARRAY = 6;
const T_OBJECT = 7;
const T_BIGINT = 8;
const T_DATE = 9;
const T_UNDEFINED = 10;

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });

class Writer {
  bytes = new Uint8Array(512);
  view = new DataView(this.bytes.buffer);
  length = HEADER;

  ensure(extra: number): void {
    if (this.length + extra <= this.bytes.length) {
      return;
    }
    let capacity = this.bytes.length * 2;
    while (capacity < this.length + extra) {
      capacity *= 2;
    }
    const next = new Uint8Array(capacity);
    next.set(this.bytes.subarray(0, this.length));
    this.bytes = next;
    this.view = new DataView(next.buffer);
  }

  u8(value: number): void {
    this.ensure(1);
    this.bytes[this.length++] = value;
  }

  u32(value: number): void {
    this.ensure(4);
    this.view.setUint32(this.length, value);
    this.length += 4;
  }

  i32(value: number): void {
    this.ensure(4);
    this.view.setInt32(this.length, value);
    this.length += 4;
  }

  f64(value: number): void {
    this.ensure(8);
    this.view.setFloat64(this.length, value);
    this.length += 8;
  }

  string(value: string): void {
    const encoded = encoder.encode(value);
    this.u32(encoded.length);
    this.ensure(encoded.length);
    this.bytes.set(encoded, this.length);
    this.length += encoded.length;
  }
}

function invalid(message: string): never {
  throw new TypeError(`value is not encodable: ${message}`);
}

function encodeValue(
  writer: Writer,
  value: unknown,
  ancestors: Set<object>,
  allowUndefined: boolean,
): void {
  switch (typeof value) {
    case "number":
      if (Number.isInteger(value) && value >= -0x8000_0000 && value <= 0x7fff_ffff && !Object.is(value, -0)) {
        writer.u8(T_INT);
        writer.i32(value);
      } else {
        writer.u8(T_FLOAT);
        writer.f64(value);
      }
      return;
    case "string":
      writer.u8(T_STRING);
      writer.string(value);
      return;
    case "boolean":
      writer.u8(value ? T_TRUE : T_FALSE);
      return;
    case "bigint":
      writer.u8(T_BIGINT);
      writer.string(value.toString());
      return;
    case "undefined":
      if (!allowUndefined) {
        invalid("undefined is reserved for absent values");
      }
      writer.u8(T_UNDEFINED);
      return;
    case "object":
      break;
    default:
      invalid(`${typeof value} values cannot be stored in a block`);
  }
  if (value === null) {
    writer.u8(T_NULL);
    return;
  }
  const object = value as object;
  if (object instanceof Date) {
    writer.u8(T_DATE);
    writer.f64(object.getTime());
    return;
  }
  if (ancestors.has(object)) {
    invalid("cyclic structures cannot be stored in a block");
  }
  ancestors.add(object);
  if (Array.isArray(object)) {
    writer.u8(T_ARRAY);
    writer.u32(object.length);
    for (let index = 0; index < object.length; index++) {
      if (!(index in object)) {
        invalid("sparse arrays cannot be stored in a block");
      }
      encodeValue(writer, object[index], ancestors, allowUndefined);
    }
  } else {
    const prototype = Object.getPrototypeOf(object);
    if (prototype !== Object.prototype && prototype !== null) {
      invalid("only plain objects, arrays, and Dates can be stored in a block");
    }
    const keys = Object.keys(object);
    writer.u8(T_OBJECT);
    writer.u32(keys.length);
    for (const key of keys) {
      writer.string(key);
      encodeValue(writer, (object as Record<string, unknown>)[key], ancestors, allowUndefined);
    }
  }
  ancestors.delete(object);
}

/**
 * O(size): encodes `payload` into a self-describing block image. User data is
 * checked strictly; `allowUndefined` is for structure-internal metadata only.
 */
export function encodeBlock(payload: unknown, allowUndefined = false): ArrayBuffer {
  const writer = new Writer();
  encodeValue(writer, payload, new Set(), allowUndefined);
  writer.bytes[0] = MAGIC;
  writer.bytes[1] = VERSION;
  writer.view.setUint32(2, writer.length - HEADER);
  return writer.bytes.buffer.slice(0, writer.length);
}

/** O(size): throws `TypeError` unless `value` can be stored in a block. */
export function assertEncodable(value: unknown, name = "value"): void {
  if (value === undefined) {
    throw new TypeError(`${name} must not be undefined`);
  }
  try {
    encodeValue(new Writer(), value, new Set(), false);
  } catch (error) {
    if (error instanceof TypeError) {
      throw new TypeError(`${name} ${error.message.replace(/^value /, "")}`);
    }
    throw error;
  }
}

/** O(size): structural equality of two encodable values (equal encodings). */
export function sameEncoding(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) {
    return true;
  }
  const a = new Uint8Array(encodeBlock(left, true));
  const b = new Uint8Array(encodeBlock(right, true));
  if (a.length !== b.length) {
    return false;
  }
  for (let index = 0; index < a.length; index++) {
    if (a[index] !== b[index]) {
      return false;
    }
  }
  return true;
}

class Reader {
  offset = HEADER;
  readonly view: DataView;
  readonly bytes: Uint8Array;
  readonly end: number;

  constructor(buffer: ArrayBuffer) {
    if (!(buffer instanceof ArrayBuffer)) {
      throw new TypeError("invalid block payload: not an ArrayBuffer");
    }
    this.bytes = new Uint8Array(buffer);
    this.view = new DataView(buffer);
    if (buffer.byteLength < HEADER || this.bytes[0] !== MAGIC || this.bytes[1] !== VERSION) {
      throw new TypeError("invalid block payload: missing header");
    }
    this.end = HEADER + this.view.getUint32(2);
    if (this.end > buffer.byteLength) {
      throw new TypeError("invalid block payload: truncated");
    }
  }

  need(count: number): void {
    if (this.offset + count > this.end) {
      throw new TypeError("invalid block payload: truncated");
    }
  }

  u8(): number {
    this.need(1);
    return this.bytes[this.offset++] as number;
  }

  u32(): number {
    this.need(4);
    const value = this.view.getUint32(this.offset);
    this.offset += 4;
    return value;
  }

  string(): string {
    const length = this.u32();
    this.need(length);
    const slice = this.bytes.subarray(this.offset, this.offset + length);
    this.offset += length;
    try {
      return decoder.decode(slice);
    } catch {
      throw new TypeError("invalid block payload: malformed string");
    }
  }

  value(depth: number): unknown {
    if (depth > 10_000) {
      throw new TypeError("invalid block payload: nesting too deep");
    }
    const tag = this.u8();
    switch (tag) {
      case T_NULL:
        return null;
      case T_FALSE:
        return false;
      case T_TRUE:
        return true;
      case T_UNDEFINED:
        return undefined;
      case T_INT: {
        this.need(4);
        const value = this.view.getInt32(this.offset);
        this.offset += 4;
        return value;
      }
      case T_FLOAT:
      case T_DATE: {
        this.need(8);
        const value = this.view.getFloat64(this.offset);
        this.offset += 8;
        return tag === T_DATE ? new Date(value) : value;
      }
      case T_STRING:
        return this.string();
      case T_BIGINT: {
        const text = this.string();
        try {
          return BigInt(text);
        } catch {
          throw new TypeError("invalid block payload: malformed bigint");
        }
      }
      case T_ARRAY: {
        const length = this.u32();
        if (length > this.end - this.offset) {
          throw new TypeError("invalid block payload: truncated");
        }
        const array = new Array<unknown>(length);
        for (let index = 0; index < length; index++) {
          array[index] = this.value(depth + 1);
        }
        return array;
      }
      case T_OBJECT: {
        const count = this.u32();
        if (count > this.end - this.offset) {
          throw new TypeError("invalid block payload: truncated");
        }
        const object: Record<string, unknown> = {};
        for (let index = 0; index < count; index++) {
          const key = this.string();
          Object.defineProperty(object, key, {
            value: this.value(depth + 1),
            enumerable: true,
            writable: true,
            configurable: true,
          });
        }
        return object;
      }
      default:
        throw new TypeError(`invalid block payload: unknown tag ${tag}`);
    }
  }
}

/** O(size): decodes a block image written by {@link encodeBlock}; malformed input throws `TypeError`. */
export function decodeBlock(buffer: ArrayBuffer): unknown {
  const reader = new Reader(buffer);
  const value = reader.value(0);
  if (reader.offset !== reader.end) {
    throw new TypeError("invalid block payload: trailing bytes");
  }
  return value;
}

/**
 * One decoded block: a tag naming the block kind, a `next` link (`-1` for
 * none), small metadata, and at most `B` items.
 */
export interface BlockImage {
  readonly tag: string;
  readonly next: number;
  readonly meta: unknown;
  readonly items: unknown[];
}

/**
 * Typed block access over a {@link BlockStore}. `read` and `write` are counted
 * transfers; `peek` uses the store's non-counting `peek` when it has one (as
 * {@link MemoryBlockStore} does), so `validate()` can inspect blocks without
 * changing the transfer counters. Every write is checked to hold at most `B`
 * items.
 */
export class BlockIO {
  readonly store: BlockStore;
  readonly blockSize: number;
  readonly memorySize: number;

  constructor(store: BlockStore) {
    this.store = store;
    this.blockSize = store.blockSize;
    this.memorySize = store.memorySize;
  }

  allocate(): number {
    return this.store.allocate();
  }

  free(block: number): void {
    this.store.free(block);
  }

  /** One transfer: writes `items` (at most `B`) with a tag, link, and metadata. */
  write(block: number, tag: string, next: number, meta: unknown, items: unknown[]): void {
    if (items.length > this.blockSize) {
      throw new Error(`internal: block of ${items.length} items exceeds B = ${this.blockSize}`);
    }
    this.store.write(block, encodeBlock([tag, next, meta, items], true));
  }

  /** One transfer: reads and decodes a block; a malformed payload throws `TypeError`. */
  read(block: number): BlockImage {
    return toImage(block, decodeBlock(this.store.read(block)), this.blockSize);
  }

  /** Reads a block without counting a transfer when the store supports `peek`. */
  peek(block: number): BlockImage {
    const store = this.store as BlockStore & { peek?: (block: number) => ArrayBuffer };
    const data = typeof store.peek === "function" ? store.peek(block) : store.read(block);
    return toImage(block, decodeBlock(data), this.blockSize);
  }
}

function toImage(block: number, decoded: unknown, blockSize: number): BlockImage {
  if (
    !Array.isArray(decoded) ||
    decoded.length !== 4 ||
    typeof decoded[0] !== "string" ||
    !Number.isInteger(decoded[1]) ||
    !Array.isArray(decoded[3])
  ) {
    throw new TypeError(`invalid block payload in block ${block}: not a structure block`);
  }
  if ((decoded[3] as unknown[]).length > blockSize) {
    throw new TypeError(`invalid block payload in block ${block}: more than B items`);
  }
  return {
    tag: decoded[0] as string,
    next: decoded[1] as number,
    meta: decoded[2],
    items: decoded[3] as unknown[],
  };
}
