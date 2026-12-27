import {
  ContainerBase,
  parseSerialized,
  readArray,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import {
  COMPRESSION_CODECS,
  compressWithCodec,
  decompressWithCodec,
  resolveCompressionCodec,
} from "./codecs.ts";
import {
  computeCompressionStats,
  normalizeBytes,
  readOptions,
} from "./bytes.ts";
import type {
  BytesInput,
  CompressionCodec,
  CompressionOptions,
  CompressionSolverEntry,
  CompressionSolverOptions,
  CompressionSolverStats,
} from "./types.ts";

interface CacheEntry {
  readonly version: number;
  readonly bytes: Uint8Array;
}

interface StoredStream {
  readonly id: string;
  data: Uint8Array;
  version: number;
  readonly cache: Map<string, CacheEntry>;
}

interface CompressionCall {
  readonly codec: CompressionCodec;
  readonly options: CompressionOptions | undefined;
}

function assertId(id: unknown, name = "id"): asserts id is string {
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

function resolveCompressionCall(
  options: CompressionOptions | undefined,
  fallback: CompressionCodec,
): CompressionCall {
  const raw = readOptions(options, "compression options");
  return {
    codec: resolveCompressionCodec(raw.codec, fallback),
    options,
  };
}

function cacheKey(
  codec: CompressionCodec,
  options: CompressionOptions | undefined,
): string {
  if (options === undefined) {
    return `${codec}|`;
  }
  const raw = readOptions(options, "compression options");
  const keys = Object.keys(raw)
    .filter((key) => key !== "codec" && raw[key] !== undefined)
    .sort();
  const entries = keys.map((key) => [key, raw[key]]);
  return `${codec}|${JSON.stringify(entries)}`;
}

function equalBytes(left: Uint8Array, right: Uint8Array): boolean {
  if (left.length !== right.length) {
    return false;
  }
  for (let index = 0; index < left.length; index++) {
    if (left[index] !== right[index]) {
      return false;
    }
  }
  return true;
}

export class CompressionSolver extends ContainerBase<CompressionSolverEntry> {
  private readonly streams = new Map<string, StoredStream>();
  private readonly defaultCodec: CompressionCodec;

  constructor(options?: CompressionSolverOptions) {
    super();
    const raw = readOptions(options, "CompressionSolver options");
    this.defaultCodec = resolveCompressionCodec(raw.codec);
  }

  get codec(): CompressionCodec {
    return this.defaultCodec;
  }

  get codecs(): readonly CompressionCodec[] {
    return COMPRESSION_CODECS;
  }

  add(id: string, input: BytesInput): this {
    assertId(id);
    if (this.streams.has(id)) {
      throw new RangeError(`stream ${id} already exists`);
    }
    const data = normalizeBytes(input);
    this.streams.set(id, { id, data, version: 1, cache: new Map() });
    this._size = this.streams.size;
    this.touch();
    return this;
  }

  set(id: string, input: BytesInput): this {
    assertId(id);
    const data = normalizeBytes(input);
    const existing = this.streams.get(id);
    if (existing === undefined) {
      this.streams.set(id, { id, data, version: 1, cache: new Map() });
      this._size = this.streams.size;
    } else {
      existing.data = data;
      existing.version++;
      existing.cache.clear();
    }
    this.touch();
    return this;
  }

  has(id: string): boolean {
    assertId(id);
    return this.streams.has(id);
  }

  get(id: string): Uint8Array | undefined {
    assertId(id);
    const record = this.streams.get(id);
    return record === undefined ? undefined : record.data.slice();
  }

  data(id: string): Uint8Array | undefined {
    return this.get(id);
  }

  sizeOf(id: string): number {
    const record = this.requireStream(id);
    return record.data.length;
  }

  delete(id: string): boolean {
    assertId(id);
    if (!this.streams.delete(id)) {
      return false;
    }
    this._size = this.streams.size;
    this.touch();
    return true;
  }

  remove(id: string): boolean {
    return this.delete(id);
  }

  ids(): string[] {
    return [...this.streams.keys()];
  }

  override clear(): void {
    this.streams.clear();
    this._size = 0;
    this.touch();
  }

  override toArray(): CompressionSolverEntry[] {
    return [...this.streams.values()].map((record) => ({
      id: record.id,
      size: record.data.length,
    }));
  }

  override [Symbol.iterator](): IterableIterator<CompressionSolverEntry> {
    return this.snapshotIterator(this.toArray());
  }

  compress(input: BytesInput, options?: CompressionOptions): Uint8Array;
  compress(id: string, options?: CompressionOptions): Uint8Array;
  compress(
    idOrInput: string | BytesInput,
    options?: CompressionOptions,
  ): Uint8Array {
    const call = resolveCompressionCall(options, this.defaultCodec);
    if (typeof idOrInput === "string") {
      const record = this.requireStream(idOrInput);
      return this.compressedBytes(record, call).slice();
    }
    return compressWithCodec(idOrInput, call.codec, call.options);
  }

  decompress(
    input: BytesInput,
    options?: CompressionOptions,
  ): Uint8Array {
    const call = resolveCompressionCall(options, this.defaultCodec);
    return decompressWithCodec(input, call.codec);
  }

  stats(id: string, options?: CompressionOptions): CompressionSolverStats {
    const record = this.requireStream(id);
    const call = resolveCompressionCall(options, this.defaultCodec);
    const compressed = this.compressedBytes(record, call);
    return {
      id,
      ...computeCompressionStats(
        call.codec,
        record.data.length,
        compressed.length,
      ),
    };
  }

  roundTrip(id: string, options?: CompressionOptions): boolean {
    const record = this.requireStream(id);
    const call = resolveCompressionCall(options, this.defaultCodec);
    const compressed = this.compressedBytes(record, call);
    const decoded = decompressWithCodec(compressed, call.codec);
    return equalBytes(record.data, decoded);
  }

  override validate(): true | string {
    if (this._size !== this.streams.size) {
      return `size ${this._size} does not match stream count ${this.streams.size}`;
    }
    for (const [id, record] of this.streams) {
      if (record.id !== id || typeof id !== "string" || id.length === 0) {
        return "stream id is invalid";
      }
      if (!(record.data instanceof Uint8Array)) {
        return `stream ${id} does not hold bytes`;
      }
      if (!Number.isInteger(record.version) || record.version < 1) {
        return `stream ${id} has an invalid version`;
      }
      for (const [key, entry] of record.cache) {
        if (typeof key !== "string" || key.length === 0) {
          return `stream ${id} has an invalid cache key`;
        }
        if (entry.version !== record.version) {
          return `stream ${id} has a stale cache entry`;
        }
        if (!(entry.bytes instanceof Uint8Array)) {
          return `stream ${id} has a non-byte cache entry`;
        }
      }
    }
    return true;
  }

  override serialize(): string {
    return serializeRecord("CompressionSolver", {
      codec: this.defaultCodec,
      streams: [...this.streams.values()].map((record) => ({
        id: record.id,
        data: Array.from(record.data),
      })),
    });
  }

  static deserialize(json: unknown): CompressionSolver {
    const payload = parseSerialized(json, "CompressionSolver");
    const codec = resolveCompressionCodec(payload.codec);
    const solver = new CompressionSolver({ codec });
    const streams = readArray(payload, "streams");
    for (let index = 0; index < streams.length; index++) {
      const raw = readObject(streams[index], `streams[${index}]`);
      const id = readString(raw, "id");
      const data = readArray(raw, "data");
      solver.add(id, data as number[]);
    }
    const status = solver.validate();
    if (status !== true) {
      throw new TypeError(`Invalid CompressionSolver payload: ${status}`);
    }
    return solver;
  }

  private requireStream(id: string): StoredStream {
    assertId(id);
    const record = this.streams.get(id);
    if (record === undefined) {
      throw new RangeError(`unknown stream ${id}`);
    }
    return record;
  }

  private compressedBytes(
    record: StoredStream,
    call: CompressionCall,
  ): Uint8Array {
    const key = cacheKey(call.codec, call.options);
    const cached = record.cache.get(key);
    if (cached !== undefined && cached.version === record.version) {
      return cached.bytes;
    }
    const bytes = compressWithCodec(record.data, call.codec, call.options);
    record.cache.set(key, { version: record.version, bytes });
    return bytes;
  }
}

export const CompressionIndex = CompressionSolver;
export const CompressionCodecSolver = CompressionSolver;
