import { SeparateChaining } from "../../hash-tables/index.ts";
import { SuffixArray } from "../../suffix/index.ts";
import {
  ByteReader,
  ByteWriter,
  bytesToText,
  normalizeBytes,
  readIntegerOption,
  readOptions,
} from "./bytes.ts";
import type {
  BytesInput,
  Lz77MatchToken,
  Lz77Options,
  Lz77Strategy,
  Lz77Token,
} from "./types.ts";

export interface ResolvedLz77Options {
  readonly windowSize: number;
  readonly maxMatchLength: number;
  readonly maxChainLength: number;
  readonly niceLength: number;
  readonly strategy: Lz77Strategy;
}

export function resolveLz77Options(
  options: Lz77Options | undefined,
  defaults?: Partial<ResolvedLz77Options>,
): ResolvedLz77Options {
  const raw = readOptions(options, "lz77 options");
  const windowSize = readIntegerOption(
    raw.windowSize,
    "windowSize",
    defaults?.windowSize ?? 32768,
    1,
    1 << 24,
  );
  const maxMatchLength = readIntegerOption(
    raw.maxMatchLength,
    "maxMatchLength",
    defaults?.maxMatchLength ?? 258,
    3,
    1 << 16,
  );
  const maxChainLength = readIntegerOption(
    raw.maxChainLength,
    "maxChainLength",
    defaults?.maxChainLength ?? 128,
    1,
    1 << 24,
  );
  const niceLength = readIntegerOption(
    raw.niceLength,
    "niceLength",
    defaults?.niceLength ?? 128,
    3,
    1 << 16,
  );
  const strategyValue = raw.strategy ?? defaults?.strategy ?? "hash";
  if (strategyValue !== "hash" && strategyValue !== "suffix") {
    throw new TypeError('strategy must be "hash" or "suffix"');
  }
  return {
    windowSize,
    maxMatchLength,
    maxChainLength,
    niceLength,
    strategy: strategyValue,
  };
}

function hashKey(bytes: Uint8Array, position: number): number {
  return (
    ((bytes[position] as number) << 16) |
    ((bytes[position + 1] as number) << 8) |
    (bytes[position + 2] as number)
  );
}

function tokenizeHash(
  bytes: Uint8Array,
  options: ResolvedLz77Options,
): Lz77Token[] {
  const length = bytes.length;
  const tokens: Lz77Token[] = [];
  if (length === 0) {
    return tokens;
  }
  const table = new SeparateChaining<number, number>();
  const previous = new Int32Array(length);
  previous.fill(-1);
  const insert = (position: number): void => {
    if (position + 2 >= length) {
      return;
    }
    const key = hashKey(bytes, position);
    const existing = table.get(key);
    if (existing !== undefined) {
      previous[position] = existing;
    }
    table.set(key, position);
  };
  let position = 0;
  while (position < length) {
    let bestLength = 0;
    let bestDistance = 0;
    if (position + 2 < length) {
      const maxLength = Math.min(options.maxMatchLength, length - position);
      const key = hashKey(bytes, position);
      let candidate = table.get(key);
      let steps = 0;
      while (
        candidate !== undefined &&
        steps < options.maxChainLength &&
        position - candidate <= options.windowSize
      ) {
        let match = 0;
        while (
          match < maxLength &&
          bytes[candidate + match] === bytes[position + match]
        ) {
          match++;
        }
        if (match > bestLength) {
          bestLength = match;
          bestDistance = position - candidate;
          if (bestLength >= options.niceLength || bestLength >= maxLength) {
            break;
          }
        }
        const older = previous[candidate] as number;
        candidate = older >= 0 ? older : undefined;
        steps++;
      }
    }
    if (bestLength >= 3) {
      tokens.push({ type: "match", distance: bestDistance, length: bestLength });
      for (let offset = 0; offset < bestLength; offset++) {
        insert(position + offset);
      }
      position += bestLength;
    } else {
      tokens.push({ type: "literal", value: bytes[position] as number });
      insert(position);
      position++;
    }
  }
  return tokens;
}

function tokenizeSuffix(
  bytes: Uint8Array,
  options: ResolvedLz77Options,
): Lz77Token[] {
  const length = bytes.length;
  const tokens: Lz77Token[] = [];
  if (length === 0) {
    return tokens;
  }
  const suffix = new SuffixArray(bytesToText(bytes), { alphabet: "unicode" });
  const suffixArray = suffix.suffixArray();
  const lcp = suffix.lcpArray();
  const rank = new Int32Array(length);
  for (let row = 0; row < length; row++) {
    rank[suffixArray[row] as number] = row;
  }
  let position = 0;
  while (position < length) {
    let bestLength = 0;
    let bestDistance = 0;
    const maxPossible = Math.min(options.maxMatchLength, length - position);
    if (maxPossible >= 3 && position + 2 < length) {
      const row = rank[position] as number;
      let running = Number.POSITIVE_INFINITY;
      for (let neighbor = row - 1; neighbor >= 0; neighbor--) {
        const shared = Math.min(running, lcp[neighbor + 1] as number);
        running = shared;
        if (shared < 3 || shared <= bestLength) {
          break;
        }
        const candidate = suffixArray[neighbor] as number;
        if (candidate < position && position - candidate <= options.windowSize) {
          const matchLength = Math.min(shared, maxPossible);
          if (matchLength > bestLength) {
            bestLength = matchLength;
            bestDistance = position - candidate;
          }
        }
        if (bestLength >= maxPossible) {
          break;
        }
      }
      if (bestLength < maxPossible) {
        running = Number.POSITIVE_INFINITY;
        for (let neighbor = row + 1; neighbor < length; neighbor++) {
          const shared = Math.min(running, lcp[neighbor] as number);
          running = shared;
          if (shared < 3 || shared <= bestLength) {
            break;
          }
          const candidate = suffixArray[neighbor] as number;
          if (candidate < position && position - candidate <= options.windowSize) {
            const matchLength = Math.min(shared, maxPossible);
            if (matchLength > bestLength) {
              bestLength = matchLength;
              bestDistance = position - candidate;
            }
          }
          if (bestLength >= maxPossible) {
            break;
          }
        }
      }
    }
    if (bestLength >= 3) {
      tokens.push({ type: "match", distance: bestDistance, length: bestLength });
      position += bestLength;
    } else {
      tokens.push({ type: "literal", value: bytes[position] as number });
      position++;
    }
  }
  return tokens;
}

export function lz77Tokenize(
  input: BytesInput,
  options?: Lz77Options,
): Lz77Token[] {
  const bytes = normalizeBytes(input);
  const resolved = resolveLz77Options(options);
  return resolved.strategy === "suffix"
    ? tokenizeSuffix(bytes, resolved)
    : tokenizeHash(bytes, resolved);
}

export function lz77Detokenize(tokens: readonly Lz77Token[]): Uint8Array {
  if (!Array.isArray(tokens)) {
    throw new TypeError("tokens must be an array");
  }
  let total = 0;
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index];
    if (token === null || typeof token !== "object") {
      throw new TypeError(`tokens[${index}] must be an object`);
    }
    if (token.type === "literal") {
      if (
        typeof token.value !== "number" ||
        !Number.isInteger(token.value) ||
        token.value < 0 ||
        token.value > 255
      ) {
        throw new RangeError(`tokens[${index}].value must be a byte`);
      }
      total++;
    } else if (token.type === "match") {
      if (
        typeof token.length !== "number" ||
        !Number.isInteger(token.length) ||
        token.length < 3 ||
        typeof token.distance !== "number" ||
        !Number.isInteger(token.distance) ||
        token.distance < 1
      ) {
        throw new RangeError(`tokens[${index}] has an invalid match`);
      }
      total += token.length;
    } else {
      throw new TypeError(`tokens[${index}].type must be "literal" or "match"`);
    }
    if (!Number.isSafeInteger(total)) {
      throw new RangeError("token stream expands beyond the safe integer range");
    }
  }
  const output = new Uint8Array(total);
  let position = 0;
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index] as Lz77Token;
    if (token.type === "literal") {
      output[position] = token.value;
      position++;
    } else {
      if (token.distance > position) {
        throw new RangeError(`tokens[${index}] distance exceeds decoded output`);
      }
      for (let offset = 0; offset < token.length; offset++) {
        output[position] = output[position - token.distance] as number;
        position++;
      }
    }
  }
  return output;
}

export function encodeLz77Tokens(tokens: readonly Lz77Token[]): Uint8Array {
  if (!Array.isArray(tokens)) {
    throw new TypeError("tokens must be an array");
  }
  const writer = new ByteWriter();
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index] as Lz77Token;
    if (token === null || typeof token !== "object") {
      throw new TypeError(`tokens[${index}] must be an object`);
    }
    if (token.type === "literal") {
      const value = token.value;
      if (
        typeof value !== "number" ||
        !Number.isInteger(value) ||
        value < 0 ||
        value > 255
      ) {
        throw new RangeError(`tokens[${index}].value must be a byte`);
      }
      writer.writeVarint(value * 2);
    } else if (token.type === "match") {
      const length = token.length;
      const distance = token.distance;
      if (
        typeof length !== "number" ||
        !Number.isInteger(length) ||
        length < 3 ||
        typeof distance !== "number" ||
        !Number.isInteger(distance) ||
        distance < 1
      ) {
        throw new RangeError(`tokens[${index}] has an invalid match`);
      }
      writer.writeVarint((length - 3) * 2 + 1);
      writer.writeVarint(distance);
    } else {
      throw new TypeError(`tokens[${index}].type must be "literal" or "match"`);
    }
  }
  return writer.finish();
}

export function decodeLz77Tokens(input: BytesInput): Lz77Token[] {
  const bytes = normalizeBytes(input);
  const reader = new ByteReader(bytes);
  const tokens: Lz77Token[] = [];
  while (reader.remaining > 0) {
    const header = reader.readVarint();
    const payload = Math.floor(header / 2);
    if ((header & 1) === 0) {
      if (payload > 255) {
        throw new RangeError("LZ77 literal is not a byte");
      }
      tokens.push({ type: "literal", value: payload });
    } else {
      const distance = reader.readVarint();
      if (distance < 1) {
        throw new RangeError("LZ77 match distance must be positive");
      }
      const token: Lz77MatchToken = {
        type: "match",
        distance,
        length: payload + 3,
      };
      tokens.push(token);
    }
  }
  return tokens;
}

export function lz77Compress(
  input: BytesInput,
  options?: Lz77Options,
): Uint8Array {
  return encodeLz77Tokens(lz77Tokenize(input, options));
}

export function lz77Decompress(input: BytesInput): Uint8Array {
  return lz77Detokenize(decodeLz77Tokens(input));
}
