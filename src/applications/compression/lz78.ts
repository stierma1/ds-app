import { StandardTrie } from "../../tries/index.ts";
import {
  ByteReader,
  ByteWriter,
  concatBytes,
  MsbBitReader,
  MsbBitWriter,
  normalizeBytes,
  readIntegerOption,
  readOptions,
} from "./bytes.ts";
import type { BytesInput, Lz78Options, Lz78Token, LzwOptions } from "./types.ts";

const LZ78_MAGIC = 0x5a;
const LZW_MAGIC = 0x4c;

function appendStringBytes(target: number[], text: string): void {
  for (let index = 0; index < text.length; index++) {
    target.push(text.charCodeAt(index));
  }
}

export function lz78Tokenize(input: BytesInput): Lz78Token[] {
  const bytes = normalizeBytes(input);
  const tokens: Lz78Token[] = [];
  if (bytes.length === 0) {
    return tokens;
  }
  const trie = new StandardTrie<number>();
  let nextCode = 1;
  let position = 0;
  while (position < bytes.length) {
    let phrase = "";
    let code = 0;
    while (position < bytes.length) {
      const character = String.fromCharCode(bytes[position] as number);
      const candidate = phrase + character;
      const existing = trie.get(candidate);
      if (existing === undefined) {
        break;
      }
      phrase = candidate;
      code = existing;
      position++;
    }
    if (position < bytes.length) {
      const nextByte = bytes[position] as number;
      const character = String.fromCharCode(nextByte);
      tokens.push({ code, nextByte });
      trie.set(phrase + character, nextCode);
      nextCode++;
      position++;
    } else {
      if (code !== 0) {
        tokens.push({ code, nextByte: null });
      }
      break;
    }
  }
  return tokens;
}

export function lz78Detokenize(tokens: readonly Lz78Token[]): Uint8Array {
  if (!Array.isArray(tokens)) {
    throw new TypeError("tokens must be an array");
  }
  const entries: string[] = [""];
  const output: number[] = [];
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index];
    if (token === null || typeof token !== "object") {
      throw new TypeError(`tokens[${index}] must be an object`);
    }
    const code = token.code;
    if (typeof code !== "number" || !Number.isInteger(code) || code < 0) {
      throw new RangeError(`tokens[${index}].code must be a non-negative integer`);
    }
    if (code >= entries.length) {
      throw new RangeError(`tokens[${index}].code is out of range`);
    }
    const prefix = entries[code] as string;
    if (token.nextByte === null) {
      if (code === 0) {
        throw new RangeError("empty LZ78 terminator");
      }
      if (index !== tokens.length - 1) {
        throw new RangeError("LZ78 terminator must be the last token");
      }
      appendStringBytes(output, prefix);
      continue;
    }
    const nextByte = token.nextByte;
    if (
      typeof nextByte !== "number" ||
      !Number.isInteger(nextByte) ||
      nextByte < 0 ||
      nextByte > 255
    ) {
      throw new RangeError(`tokens[${index}].nextByte must be a byte or null`);
    }
    const entry = prefix + String.fromCharCode(nextByte);
    appendStringBytes(output, entry);
    entries.push(entry);
  }
  return Uint8Array.from(output);
}

export function lz78Compress(
  input: BytesInput,
  options?: Lz78Options,
): Uint8Array {
  readOptions(options, "lz78 options");
  const bytes = normalizeBytes(input);
  const tokens = lz78Tokenize(bytes);
  const writer = new ByteWriter();
  writer.writeByte(LZ78_MAGIC);
  writer.writeVarint(bytes.length);
  for (const token of tokens) {
    writer.writeVarint(token.code);
    writer.writeVarint(token.nextByte === null ? 0 : token.nextByte + 1);
  }
  return writer.finish();
}

export function lz78Decompress(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const reader = new ByteReader(bytes);
  const magic = reader.readByte();
  if (magic !== LZ78_MAGIC) {
    throw new RangeError("invalid LZ78 stream");
  }
  const originalLength = reader.readVarint();
  const entries: string[] = [""];
  const output: number[] = [];
  let terminated = false;
  while (reader.remaining > 0) {
    if (terminated) {
      throw new RangeError("trailing data after LZ78 terminator");
    }
    const code = reader.readVarint();
    const nextFlag = reader.readVarint();
    if (code >= entries.length) {
      throw new RangeError("LZ78 code is out of range");
    }
    const prefix = entries[code] as string;
    if (nextFlag === 0) {
      if (code === 0) {
        throw new RangeError("empty LZ78 terminator");
      }
      appendStringBytes(output, prefix);
      terminated = true;
    } else if (nextFlag <= 256) {
      const nextByte = nextFlag - 1;
      const entry = prefix + String.fromCharCode(nextByte);
      appendStringBytes(output, entry);
      entries.push(entry);
    } else {
      throw new RangeError("LZ78 payload byte is out of range");
    }
  }
  if (output.length !== originalLength) {
    throw new RangeError("LZ78 decoded length does not match header");
  }
  return Uint8Array.from(output);
}

function resolveLzwMaxBits(options: LzwOptions | undefined): number {
  const raw = readOptions(options, "lzw options");
  return readIntegerOption(raw.maxBits, "maxBits", 12, 9, 16);
}

export function lzwCompress(
  input: BytesInput,
  options?: LzwOptions,
): Uint8Array {
  const maxBits = resolveLzwMaxBits(options);
  const bytes = normalizeBytes(input);
  const header = new ByteWriter();
  header.writeByte(LZW_MAGIC);
  header.writeByte(maxBits);
  header.writeVarint(bytes.length);
  if (bytes.length === 0) {
    return header.finish();
  }
  const dictionary = new StandardTrie<number>();
  for (let symbol = 0; symbol < 256; symbol++) {
    dictionary.set(String.fromCharCode(symbol), symbol);
  }
  const maxSize = 1 << maxBits;
  let nextCode = 256;
  let width = 9;
  const bits = new MsbBitWriter();
  let phrase = String.fromCharCode(bytes[0] as number);
  for (let index = 1; index < bytes.length; index++) {
    const character = String.fromCharCode(bytes[index] as number);
    const candidate = phrase + character;
    const existing = dictionary.get(candidate);
    if (existing !== undefined) {
      phrase = candidate;
      continue;
    }
    bits.writeBits(dictionary.get(phrase) as number, width);
    if (nextCode < maxSize) {
      dictionary.set(candidate, nextCode);
      nextCode++;
      if (width < maxBits && nextCode === 1 << width) {
        width++;
      }
    }
    phrase = character;
  }
  bits.writeBits(dictionary.get(phrase) as number, width);
  return concatBytes(header.finish(), bits.finish());
}

export function lzwDecompress(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const reader = new ByteReader(bytes);
  const magic = reader.readByte();
  if (magic !== LZW_MAGIC) {
    throw new RangeError("invalid LZW stream");
  }
  const maxBits = reader.readByte();
  if (maxBits < 9 || maxBits > 16) {
    throw new RangeError("LZW maxBits must be in 9..16");
  }
  const originalLength = reader.readVarint();
  if (originalLength === 0) {
    return new Uint8Array(0);
  }
  const bits = new MsbBitReader(reader.readRemaining());
  const entries: string[] = new Array<string>(256);
  for (let symbol = 0; symbol < 256; symbol++) {
    entries[symbol] = String.fromCharCode(symbol);
  }
  const maxSize = 1 << maxBits;
  let width = 9;
  let previous: string | null = null;
  const output: number[] = [];
  while (output.length < originalLength) {
    if (bits.remainingBits < width) {
      throw new RangeError("unexpected end of LZW stream");
    }
    const code = bits.readBits(width);
    let entry: string;
    if (code < entries.length) {
      entry = entries[code] as string;
    } else if (code === entries.length && previous !== null) {
      entry = previous + (previous[0] as string);
    } else {
      throw new RangeError("LZW code is out of range");
    }
    if (output.length + entry.length > originalLength) {
      throw new RangeError("LZW output exceeds the declared length");
    }
    appendStringBytes(output, entry);
    if (previous !== null && entries.length < maxSize) {
      entries.push(previous + (entry[0] as string));
      if (width < maxBits && entries.length + 1 === 1 << width) {
        width++;
      }
    }
    previous = entry;
  }
  return Uint8Array.from(output);
}
