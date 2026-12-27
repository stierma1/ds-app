import type { BytesInput } from "./types.ts";

export function normalizeBytes(input: unknown, name = "input"): Uint8Array {
  if (input instanceof Uint8Array) {
    return input.slice();
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input.slice(0));
  }
  if (!Array.isArray(input)) {
    throw new TypeError(`${name} must be a Uint8Array, ArrayBuffer, or array of bytes`);
  }
  const bytes = new Uint8Array(input.length);
  for (let index = 0; index < input.length; index++) {
    const value = input[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    if (!Number.isInteger(value) || value < 0 || value > 255) {
      throw new RangeError(`${name}[${index}] must be an integer in 0..255`);
    }
    bytes[index] = value === 0 ? 0 : value;
  }
  return bytes;
}

export function readOptions<T extends object>(
  options: T | undefined,
  name: string,
): Record<string, unknown> {
  if (options === undefined) {
    return {};
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError(`${name} must be an object`);
  }
  return options as Record<string, unknown>;
}

export function readIntegerOption(
  value: unknown,
  name: string,
  fallback: number,
  minimum: number,
  maximum: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < minimum || value > maximum) {
    throw new RangeError(`${name} must be an integer in ${minimum}..${maximum}`);
  }
  return value;
}

export function readBooleanOption(
  value: unknown,
  name: string,
  fallback: boolean,
): boolean {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

export class ByteWriter {
  private readonly bytes: number[] = [];

  get length(): number {
    return this.bytes.length;
  }

  writeByte(value: number): this {
    this.bytes.push(value & 0xff);
    return this;
  }

  writeBytes(values: Uint8Array): this {
    for (let index = 0; index < values.length; index++) {
      this.bytes.push(values[index] as number);
    }
    return this;
  }

  writeUint16(value: number): this {
    this.bytes.push(value & 0xff, (value >>> 8) & 0xff);
    return this;
  }

  writeVarint(value: number): this {
    if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || !Number.isSafeInteger(value)) {
      throw new RangeError("varint value must be a non-negative safe integer");
    }
    let remaining = value;
    while (remaining >= 0x80) {
      this.bytes.push((remaining % 0x80) | 0x80);
      remaining = Math.floor(remaining / 0x80);
    }
    this.bytes.push(remaining);
    return this;
  }

  finish(): Uint8Array {
    return Uint8Array.from(this.bytes);
  }
}

export class ByteReader {
  readonly data: Uint8Array;
  private offset = 0;

  constructor(data: Uint8Array) {
    this.data = data;
  }

  get position(): number {
    return this.offset;
  }

  get remaining(): number {
    return this.data.length - this.offset;
  }

  readByte(): number {
    if (this.offset >= this.data.length) {
      throw new RangeError("unexpected end of compressed data");
    }
    const value = this.data[this.offset] as number;
    this.offset++;
    return value;
  }

  peekByte(): number {
    if (this.offset >= this.data.length) {
      throw new RangeError("unexpected end of compressed data");
    }
    return this.data[this.offset] as number;
  }

  readUint16(): number {
    const low = this.readByte();
    const high = this.readByte();
    return low | (high << 8);
  }

  readVarint(): number {
    let value = 0;
    let multiplier = 1;
    for (let count = 0; count < 8; count++) {
      const byte = this.readByte();
      value += (byte & 0x7f) * multiplier;
      if (!Number.isSafeInteger(value)) {
        throw new RangeError("varint exceeds the safe integer range");
      }
      if ((byte & 0x80) === 0) {
        return value;
      }
      multiplier *= 0x80;
    }
    throw new RangeError("varint encoding is too long");
  }

  readBytes(count: number): Uint8Array {
    if (!Number.isInteger(count) || count < 0) {
      throw new RangeError("byte count must be a non-negative integer");
    }
    if (count > this.remaining) {
      throw new RangeError("unexpected end of compressed data");
    }
    const result = this.data.slice(this.offset, this.offset + count);
    this.offset += count;
    return result;
  }

  readRemaining(): Uint8Array {
    const rest = this.data.slice(this.offset);
    this.offset = this.data.length;
    return rest;
  }
}

export class LsbBitWriter {
  private readonly bytes: number[] = [];
  private current = 0;
  private bitCount = 0;

  writeBit(bit: number): void {
    if (bit !== 0 && bit !== 1) {
      throw new RangeError("bit must be 0 or 1");
    }
    this.current |= bit << this.bitCount;
    this.bitCount++;
    if (this.bitCount === 8) {
      this.bytes.push(this.current);
      this.current = 0;
      this.bitCount = 0;
    }
  }

  writeBits(value: number, count: number): void {
    if (!Number.isInteger(count) || count < 0 || count > 32) {
      throw new RangeError("bit count must be an integer in 0..32");
    }
    if (typeof value !== "number" || !Number.isInteger(value)) {
      throw new TypeError("bit value must be an integer");
    }
    for (let index = 0; index < count; index++) {
      this.writeBit((value >>> index) & 1);
    }
  }

  writeCode(code: number, length: number): void {
    for (let index = length - 1; index >= 0; index--) {
      this.writeBit((code >>> index) & 1);
    }
  }

  alignToByte(): void {
    if (this.bitCount > 0) {
      this.bytes.push(this.current);
      this.current = 0;
      this.bitCount = 0;
    }
  }

  finish(): Uint8Array {
    this.alignToByte();
    return Uint8Array.from(this.bytes);
  }
}

export class LsbBitReader {
  private readonly data: Uint8Array;
  private bitPosition = 0;

  constructor(data: Uint8Array) {
    this.data = data;
  }

  get remainingBits(): number {
    return this.data.length * 8 - this.bitPosition;
  }

  readBit(): number {
    if (this.bitPosition >= this.data.length * 8) {
      throw new RangeError("unexpected end of bit stream");
    }
    const byte = this.data[this.bitPosition >> 3] as number;
    const bit = (byte >> (this.bitPosition & 7)) & 1;
    this.bitPosition++;
    return bit;
  }

  readBits(count: number): number {
    if (!Number.isInteger(count) || count < 0 || count > 32) {
      throw new RangeError("bit count must be an integer in 0..32");
    }
    if (this.bitPosition + count > this.data.length * 8) {
      throw new RangeError("unexpected end of bit stream");
    }
    let value = 0;
    for (let index = 0; index < count; index++) {
      const byte = this.data[this.bitPosition >> 3] as number;
      const bit = (byte >> (this.bitPosition & 7)) & 1;
      if (bit === 1) {
        value |= 1 << index;
      }
      this.bitPosition++;
    }
    return value;
  }

  alignToByte(): void {
    const remainder = this.bitPosition & 7;
    if (remainder !== 0) {
      this.bitPosition += 8 - remainder;
    }
    if (this.bitPosition > this.data.length * 8) {
      throw new RangeError("unexpected end of bit stream");
    }
  }

  readByteAligned(): number {
    if ((this.bitPosition & 7) !== 0) {
      throw new RangeError("bit stream is not byte aligned");
    }
    if (this.bitPosition + 8 > this.data.length * 8) {
      throw new RangeError("unexpected end of bit stream");
    }
    const value = this.data[this.bitPosition >> 3] as number;
    this.bitPosition += 8;
    return value;
  }

  readBytesAligned(count: number): Uint8Array {
    if (!Number.isInteger(count) || count < 0) {
      throw new RangeError("byte count must be a non-negative integer");
    }
    if ((this.bitPosition & 7) !== 0) {
      throw new RangeError("bit stream is not byte aligned");
    }
    if (this.bitPosition + count * 8 > this.data.length * 8) {
      throw new RangeError("unexpected end of bit stream");
    }
    const start = this.bitPosition >> 3;
    const result = this.data.slice(start, start + count);
    this.bitPosition += count * 8;
    return result;
  }
}

export class MsbBitWriter {
  private readonly bytes: number[] = [];
  private current = 0;
  private bitCount = 0;

  writeBit(bit: number): void {
    if (bit !== 0 && bit !== 1) {
      throw new RangeError("bit must be 0 or 1");
    }
    this.current = (this.current << 1) | bit;
    this.bitCount++;
    if (this.bitCount === 8) {
      this.bytes.push(this.current);
      this.current = 0;
      this.bitCount = 0;
    }
  }

  writeBits(value: number, count: number): void {
    if (!Number.isInteger(count) || count < 0 || count > 32) {
      throw new RangeError("bit count must be an integer in 0..32");
    }
    if (typeof value !== "number" || !Number.isInteger(value)) {
      throw new TypeError("bit value must be an integer");
    }
    for (let index = count - 1; index >= 0; index--) {
      this.writeBit((value >>> index) & 1);
    }
  }

  writeString(bits: string): void {
    for (let index = 0; index < bits.length; index++) {
      this.writeBit(bits[index] === "1" ? 1 : 0);
    }
  }

  finish(): Uint8Array {
    if (this.bitCount > 0) {
      this.bytes.push(this.current << (8 - this.bitCount));
      this.current = 0;
      this.bitCount = 0;
    }
    return Uint8Array.from(this.bytes);
  }
}

export class MsbBitReader {
  private readonly data: Uint8Array;
  private bitPosition = 0;

  constructor(data: Uint8Array) {
    this.data = data;
  }

  get remainingBits(): number {
    return this.data.length * 8 - this.bitPosition;
  }

  readBit(): number {
    if (this.bitPosition >= this.data.length * 8) {
      throw new RangeError("unexpected end of bit stream");
    }
    const byte = this.data[this.bitPosition >> 3] as number;
    const bit = (byte >> (7 - (this.bitPosition & 7))) & 1;
    this.bitPosition++;
    return bit;
  }

  readBits(count: number): number {
    if (!Number.isInteger(count) || count < 0 || count > 32) {
      throw new RangeError("bit count must be an integer in 0..32");
    }
    if (this.bitPosition + count > this.data.length * 8) {
      throw new RangeError("unexpected end of bit stream");
    }
    let value = 0;
    for (let index = 0; index < count; index++) {
      value = value * 2 + this.readBit();
    }
    return value;
  }
}

export function concatBytes(...chunks: readonly Uint8Array[]): Uint8Array {
  let length = 0;
  for (const chunk of chunks) {
    length += chunk.length;
  }
  const result = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }
  return result;
}

export function bytesToText(bytes: Uint8Array): string {
  const chunks: string[] = [];
  const chunkSize = 8192;
  for (let start = 0; start < bytes.length; start += chunkSize) {
    const end = Math.min(bytes.length, start + chunkSize);
    let chunk = "";
    for (let index = start; index < end; index++) {
      chunk += String.fromCharCode((bytes[index] as number) + 1);
    }
    chunks.push(chunk);
  }
  return chunks.join("");
}

export function computeCompressionStats(
  codec: import("./types.ts").CompressionCodec,
  originalSize: number,
  compressedSize: number,
): import("./types.ts").CompressionStats {
  const ratio = originalSize === 0 ? 0 : compressedSize / originalSize;
  return {
    codec,
    originalSize,
    compressedSize,
    ratio,
    spaceSaved: originalSize - compressedSize,
    bitsPerByte: originalSize === 0 ? 0 : (compressedSize * 8) / originalSize,
  };
}
