import { LengthLimitedHuffman } from "../../mwpl-trees/index.ts";
import {
  LsbBitReader,
  LsbBitWriter,
  normalizeBytes,
  readIntegerOption,
  readOptions,
} from "./bytes.ts";
import { lz77Tokenize } from "./lz77.ts";
import type { BytesInput, DeflateOptions, Lz77Token } from "./types.ts";

const LENGTH_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];

const LENGTH_EXTRA = [
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DISTANCE_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193,
  12289, 16385, 24577,
];

const DISTANCE_EXTRA = [
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];

const CODE_LENGTH_ORDER = [
  16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEVEL_CHAIN = [0, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
const LEVEL_NICE = [0, 8, 16, 32, 64, 128, 256, 512, 1024, 4096];

interface DeflateTree {
  readonly left: number[];
  readonly right: number[];
  readonly symbol: number[];
}

interface CodeLengthToken {
  readonly symbol: number;
  readonly extra: number;
}

function lengthCode(length: number): number {
  if (length === 258) {
    return 285;
  }
  for (let index = 0; index < 28; index++) {
    const base = LENGTH_BASE[index] as number;
    const extra = LENGTH_EXTRA[index] as number;
    if (length >= base && length <= base + (1 << extra) - 1) {
      return 257 + index;
    }
  }
  throw new RangeError(`invalid deflate match length ${length}`);
}

function distanceCode(distance: number): number {
  for (let index = 0; index < 30; index++) {
    const base = DISTANCE_BASE[index] as number;
    const extra = DISTANCE_EXTRA[index] as number;
    if (distance >= base && distance <= base + (1 << extra) - 1) {
      return index;
    }
  }
  throw new RangeError(`invalid deflate match distance ${distance}`);
}

function buildHuffmanLengths(
  frequencies: Uint32Array,
  used: number,
  maxLength: number,
): number[] {
  const present: number[] = [];
  for (let symbol = 0; symbol < used; symbol++) {
    if ((frequencies[symbol] as number) > 0) {
      present.push(symbol);
    }
  }
  if (present.length === 0) {
    throw new RangeError("cannot build a Huffman code with no symbols");
  }
  const symbols = [...present];
  if (symbols.length === 1) {
    const only = symbols[0] as number;
    symbols.push(only === 0 ? 1 : 0);
  }
  symbols.sort((left, right) => left - right);
  const weights = new Map<number, number>();
  for (const symbol of symbols) {
    const frequency = frequencies[symbol] as number;
    weights.set(symbol, frequency > 0 ? frequency : 1);
  }
  const code = new LengthLimitedHuffman<number>(weights, { maxLength });
  const total = Math.max(used, (symbols[symbols.length - 1] as number) + 1);
  const lengths = new Array<number>(total).fill(0);
  for (const [symbol, bits] of code.codes()) {
    lengths[symbol] = bits.length;
  }
  return lengths;
}

function deflateCodes(lengths: readonly number[]): number[] {
  let maxBits = 0;
  for (const length of lengths) {
    if (length > maxBits) {
      maxBits = length;
    }
  }
  const counts = new Array<number>(maxBits + 1).fill(0);
  for (const length of lengths) {
    if (length > 0) {
      counts[length] = (counts[length] as number) + 1;
    }
  }
  const nextCode = new Array<number>(maxBits + 1).fill(0);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + (counts[bits - 1] as number)) << 1;
    nextCode[bits] = code;
  }
  const codes = new Array<number>(lengths.length).fill(0);
  for (let symbol = 0; symbol < lengths.length; symbol++) {
    const length = lengths[symbol] as number;
    if (length > 0) {
      const assigned = nextCode[length] as number;
      if (assigned >= 2 ** length) {
        throw new RangeError("deflate Huffman code lengths are oversubscribed");
      }
      codes[symbol] = assigned;
      nextCode[length] = assigned + 1;
    }
  }
  return codes;
}

function rleCodeLengths(lengths: readonly number[]): CodeLengthToken[] {
  const tokens: CodeLengthToken[] = [];
  let index = 0;
  while (index < lengths.length) {
    const length = lengths[index] as number;
    if (length === 0) {
      let run = 1;
      while (index + run < lengths.length && lengths[index + run] === 0) {
        run++;
      }
      index += run;
      while (run >= 11) {
        const take = Math.min(138, run);
        tokens.push({ symbol: 18, extra: take - 11 });
        run -= take;
      }
      if (run >= 3) {
        const take = Math.min(10, run);
        tokens.push({ symbol: 17, extra: take - 3 });
        run -= take;
      }
      while (run > 0) {
        tokens.push({ symbol: 0, extra: 0 });
        run--;
      }
    } else {
      tokens.push({ symbol: length, extra: 0 });
      index++;
      let run = 0;
      while (
        index + run < lengths.length &&
        lengths[index + run] === length
      ) {
        run++;
      }
      index += run;
      while (run >= 3) {
        const take = Math.min(6, run);
        tokens.push({ symbol: 16, extra: take - 3 });
        run -= take;
      }
      while (run > 0) {
        tokens.push({ symbol: length, extra: 0 });
        run--;
      }
    }
  }
  return tokens;
}

function writeStoredBlocks(bytes: Uint8Array, writer: LsbBitWriter): void {
  if (bytes.length === 0) {
    writer.writeBits(1, 1);
    writer.writeBits(0, 2);
    writer.alignToByte();
    writer.writeBits(0, 16);
    writer.writeBits(0xffff, 16);
    return;
  }
  let offset = 0;
  while (offset < bytes.length) {
    const chunk = Math.min(65535, bytes.length - offset);
    const final = offset + chunk === bytes.length;
    writer.writeBits(final ? 1 : 0, 1);
    writer.writeBits(0, 2);
    writer.alignToByte();
    writer.writeBits(chunk, 16);
    writer.writeBits((~chunk) & 0xffff, 16);
    for (let index = 0; index < chunk; index++) {
      writer.writeBits(bytes[offset + index] as number, 8);
    }
    offset += chunk;
  }
}

function fixedLengthTables(): { literal: number[]; distance: number[] } {
  const literal = new Array<number>(288);
  for (let symbol = 0; symbol <= 143; symbol++) {
    literal[symbol] = 8;
  }
  for (let symbol = 144; symbol <= 255; symbol++) {
    literal[symbol] = 9;
  }
  for (let symbol = 256; symbol <= 279; symbol++) {
    literal[symbol] = 7;
  }
  for (let symbol = 280; symbol <= 287; symbol++) {
    literal[symbol] = 8;
  }
  return { literal, distance: new Array<number>(32).fill(5) };
}

function writeFixedBlock(
  tokens: readonly Lz77Token[],
  final: boolean,
  writer: LsbBitWriter,
): void {
  const tables = fixedLengthTables();
  const literalCodes = deflateCodes(tables.literal);
  const distanceCodes = deflateCodes(tables.distance);
  writer.writeBits(final ? 1 : 0, 1);
  writer.writeBits(1, 2);
  for (const token of tokens) {
    if (token.type === "literal") {
      writer.writeCode(literalCodes[token.value] as number, tables.literal[token.value] as number);
    } else {
      const lengthSymbol = lengthCode(token.length);
      writer.writeCode(
        literalCodes[lengthSymbol] as number,
        tables.literal[lengthSymbol] as number,
      );
      const lengthExtra = LENGTH_EXTRA[lengthSymbol - 257] as number;
      if (lengthExtra > 0) {
        writer.writeBits(token.length - (LENGTH_BASE[lengthSymbol - 257] as number), lengthExtra);
      }
      const distSymbol = distanceCode(token.distance);
      writer.writeCode(
        distanceCodes[distSymbol] as number,
        tables.distance[distSymbol] as number,
      );
      const distExtra = DISTANCE_EXTRA[distSymbol] as number;
      if (distExtra > 0) {
        writer.writeBits(token.distance - (DISTANCE_BASE[distSymbol] as number), distExtra);
      }
    }
  }
  writer.writeCode(literalCodes[256] as number, tables.literal[256] as number);
}

function writeDynamicBlock(
  tokens: readonly Lz77Token[],
  final: boolean,
  writer: LsbBitWriter,
): void {
  const literalFrequencies = new Uint32Array(286);
  const distanceFrequencies = new Uint32Array(30);
  literalFrequencies[256] = 1;
  for (const token of tokens) {
    if (token.type === "literal") {
      literalFrequencies[token.value] = (literalFrequencies[token.value] as number) + 1;
    } else {
      const lengthSymbol = lengthCode(token.length);
      literalFrequencies[lengthSymbol] =
        (literalFrequencies[lengthSymbol] as number) + 1;
      const distSymbol = distanceCode(token.distance);
      distanceFrequencies[distSymbol] =
        (distanceFrequencies[distSymbol] as number) + 1;
    }
  }
  let literalUsed = 257;
  for (let symbol = 0; symbol < 286; symbol++) {
    if ((literalFrequencies[symbol] as number) > 0 && symbol + 1 > literalUsed) {
      literalUsed = symbol + 1;
    }
  }
  let distanceUsed = 1;
  for (let symbol = 0; symbol < 30; symbol++) {
    if ((distanceFrequencies[symbol] as number) > 0 && symbol + 1 > distanceUsed) {
      distanceUsed = symbol + 1;
    }
  }
  if (distanceUsed === 1 && (distanceFrequencies[0] as number) === 0) {
    distanceFrequencies[0] = 1;
  }
  const literalLengths = buildHuffmanLengths(literalFrequencies, literalUsed, 15);
  const distanceLengths = buildHuffmanLengths(distanceFrequencies, distanceUsed, 15);
  literalUsed = Math.max(257, literalLengths.length);
  distanceUsed = Math.max(1, distanceLengths.length);
  if (literalUsed > 286 || distanceUsed > 30) {
    throw new RangeError("deflate Huffman table is too large");
  }
  const literalCodes = deflateCodes(literalLengths);
  const distanceCodes = deflateCodes(distanceLengths);
  const combined = [...literalLengths, ...distanceLengths];
  const lengthTokens = rleCodeLengths(combined);
  const codeLengthFrequencies = new Uint32Array(19);
  for (const token of lengthTokens) {
    codeLengthFrequencies[token.symbol] =
      (codeLengthFrequencies[token.symbol] as number) + 1;
  }
  const codeLengthLengths = buildHuffmanLengths(codeLengthFrequencies, 19, 7);
  const codeLengthCodes = deflateCodes(codeLengthLengths);
  writer.writeBits(final ? 1 : 0, 1);
  writer.writeBits(2, 2);
  writer.writeBits(literalUsed - 257, 5);
  writer.writeBits(distanceUsed - 1, 5);
  writer.writeBits(15, 4);
  for (const symbol of CODE_LENGTH_ORDER) {
    writer.writeBits(codeLengthLengths[symbol] ?? 0, 3);
  }
  for (const token of lengthTokens) {
    const length = codeLengthLengths[token.symbol] as number;
    writer.writeCode(codeLengthCodes[token.symbol] as number, length);
    if (token.symbol === 16) {
      writer.writeBits(token.extra, 2);
    } else if (token.symbol === 17) {
      writer.writeBits(token.extra, 3);
    } else if (token.symbol === 18) {
      writer.writeBits(token.extra, 7);
    }
  }
  for (const token of tokens) {
    if (token.type === "literal") {
      writer.writeCode(
        literalCodes[token.value] as number,
        literalLengths[token.value] as number,
      );
    } else {
      const lengthSymbol = lengthCode(token.length);
      writer.writeCode(
        literalCodes[lengthSymbol] as number,
        literalLengths[lengthSymbol] as number,
      );
      const lengthExtra = LENGTH_EXTRA[lengthSymbol - 257] as number;
      if (lengthExtra > 0) {
        writer.writeBits(
          token.length - (LENGTH_BASE[lengthSymbol - 257] as number),
          lengthExtra,
        );
      }
      const distSymbol = distanceCode(token.distance);
      writer.writeCode(
        distanceCodes[distSymbol] as number,
        distanceLengths[distSymbol] as number,
      );
      const distExtra = DISTANCE_EXTRA[distSymbol] as number;
      if (distExtra > 0) {
        writer.writeBits(
          token.distance - (DISTANCE_BASE[distSymbol] as number),
          distExtra,
        );
      }
    }
  }
  writer.writeCode(
    literalCodes[256] as number,
    literalLengths[256] as number,
  );
}

export function deflateCompress(
  input: BytesInput,
  options?: DeflateOptions,
): Uint8Array {
  const raw = readOptions(options, "deflate options");
  const level = readIntegerOption(raw.level, "level", 6, 0, 9);
  const windowSize = readIntegerOption(
    raw.windowSize,
    "windowSize",
    32768,
    1,
    32768,
  );
  const maxChainLength = readIntegerOption(
    raw.maxChainLength,
    "maxChainLength",
    LEVEL_CHAIN[level] as number,
    1,
    1 << 24,
  );
  const niceLength = readIntegerOption(
    raw.niceLength,
    "niceLength",
    LEVEL_NICE[level] as number,
    3,
    1 << 16,
  );
  const bytes = normalizeBytes(input);
  const writer = new LsbBitWriter();
  if (level === 0) {
    writeStoredBlocks(bytes, writer);
    return writer.finish();
  }
  if (bytes.length === 0) {
    writeFixedBlock([], true, writer);
    return writer.finish();
  }
  const tokens = lz77Tokenize(bytes, {
    windowSize,
    maxMatchLength: 258,
    maxChainLength,
    niceLength,
    strategy: "hash",
  });
  writeDynamicBlock(tokens, true, writer);
  return writer.finish();
}

function buildDeflateTree(
  lengths: readonly number[],
  name: string,
  requireSymbol: number | undefined,
  allowEmpty: boolean,
): DeflateTree {
  let maxBits = 0;
  for (const length of lengths) {
    if (!Number.isInteger(length) || length < 0 || length > 15) {
      throw new RangeError(`invalid deflate ${name} code length`);
    }
    if (length > maxBits) {
      maxBits = length;
    }
  }
  if (maxBits === 0) {
    if (!allowEmpty) {
      throw new RangeError(`deflate ${name} code table is empty`);
    }
    return { left: [-1], right: [-1], symbol: [-1] };
  }
  if (requireSymbol !== undefined) {
    if ((lengths[requireSymbol] ?? 0) === 0) {
      throw new RangeError(`deflate ${name} table is missing symbol ${requireSymbol}`);
    }
  }
  const counts = new Array<number>(maxBits + 1).fill(0);
  for (const length of lengths) {
    if (length > 0) {
      counts[length] = (counts[length] as number) + 1;
    }
  }
  const nextCode = new Array<number>(maxBits + 1).fill(0);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + (counts[bits - 1] as number)) << 1;
    nextCode[bits] = code;
  }
  const left = [-1];
  const right = [-1];
  const symbol = [-1];
  for (let sym = 0; sym < lengths.length; sym++) {
    const length = lengths[sym] as number;
    if (length === 0) {
      continue;
    }
    const assigned = nextCode[length] as number;
    if (assigned >= 2 ** length) {
      throw new RangeError(`deflate ${name} code lengths are oversubscribed`);
    }
    nextCode[length] = assigned + 1;
    let node = 0;
    for (let bitIndex = length - 1; bitIndex >= 0; bitIndex--) {
      const bit = (assigned >>> bitIndex) & 1;
      if (symbol[node] !== -1) {
        throw new RangeError(`deflate ${name} code lengths are not prefix-free`);
      }
      let child = bit === 0 ? (left[node] as number) : (right[node] as number);
      if (child === -1) {
        child = left.length;
        left.push(-1);
        right.push(-1);
        symbol.push(-1);
        if (bit === 0) {
          left[node] = child;
        } else {
          right[node] = child;
        }
      }
      node = child;
    }
    if (
      symbol[node] !== -1 ||
      left[node] !== -1 ||
      right[node] !== -1
    ) {
      throw new RangeError(`deflate ${name} code lengths are not prefix-free`);
    }
    symbol[node] = sym;
  }
  return { left, right, symbol };
}

function decodeTreeSymbol(tree: DeflateTree, reader: LsbBitReader): number {
  let node = 0;
  for (;;) {
    const value = tree.symbol[node] as number;
    if (value >= 0) {
      return value;
    }
    const bit = reader.readBit();
    node = bit === 0 ? (tree.left[node] as number) : (tree.right[node] as number);
    if (node < 0) {
      throw new RangeError("invalid deflate Huffman code");
    }
  }
}

let fixedTreesCache:
  | { readonly literal: DeflateTree; readonly distance: DeflateTree }
  | undefined;

function getFixedTrees(): { literal: DeflateTree; distance: DeflateTree } {
  if (fixedTreesCache === undefined) {
    const tables = fixedLengthTables();
    fixedTreesCache = {
      literal: buildDeflateTree(tables.literal, "literal/length", 256, false),
      distance: buildDeflateTree(tables.distance, "distance", undefined, false),
    };
  }
  return fixedTreesCache;
}

function readDynamicTrees(
  reader: LsbBitReader,
): { literal: DeflateTree; distance: DeflateTree } {
  const literalCount = reader.readBits(5) + 257;
  const distanceCount = reader.readBits(5) + 1;
  const codeLengthCount = reader.readBits(4) + 4;
  if (literalCount > 286 || distanceCount > 30) {
    throw new RangeError("deflate Huffman header defines too many symbols");
  }
  const codeLengthLengths = new Array<number>(19).fill(0);
  for (let index = 0; index < codeLengthCount; index++) {
    codeLengthLengths[CODE_LENGTH_ORDER[index] as number] = reader.readBits(3);
  }
  const codeLengthTree = buildDeflateTree(
    codeLengthLengths,
    "code length",
    undefined,
    false,
  );
  const total = literalCount + distanceCount;
  const lengths = new Array<number>(total).fill(0);
  let index = 0;
  while (index < total) {
    const symbol = decodeTreeSymbol(codeLengthTree, reader);
    if (symbol <= 15) {
      lengths[index] = symbol;
      index++;
      continue;
    }
    let repeat = 0;
    let value = 0;
    if (symbol === 16) {
      if (index === 0) {
        throw new RangeError("deflate code length repeat has no previous value");
      }
      repeat = 3 + reader.readBits(2);
      value = lengths[index - 1] as number;
    } else if (symbol === 17) {
      repeat = 3 + reader.readBits(3);
    } else if (symbol === 18) {
      repeat = 11 + reader.readBits(7);
    } else {
      throw new RangeError("invalid deflate code length symbol");
    }
    if (index + repeat > total) {
      throw new RangeError("deflate code length repeat overflows table");
    }
    for (let offset = 0; offset < repeat; offset++) {
      lengths[index] = value;
      index++;
    }
  }
  const literalLengths = lengths.slice(0, literalCount);
  const distanceLengths = lengths.slice(literalCount);
  if (literalLengths.length <= 256 || literalLengths[256] === 0) {
    throw new RangeError("deflate literal/length table has no end-of-block code");
  }
  return {
    literal: buildDeflateTree(literalLengths, "literal/length", 256, false),
    distance: buildDeflateTree(distanceLengths, "distance", undefined, true),
  };
}

function decodeCompressedBlock(
  reader: LsbBitReader,
  literalTree: DeflateTree,
  distanceTree: DeflateTree,
  output: number[],
): void {
  for (;;) {
    const symbol = decodeTreeSymbol(literalTree, reader);
    if (symbol < 256) {
      output.push(symbol);
      continue;
    }
    if (symbol === 256) {
      return;
    }
    if (symbol > 285) {
      throw new RangeError("invalid deflate length symbol");
    }
    const lengthIndex = symbol - 257;
    const length =
      (LENGTH_BASE[lengthIndex] as number) +
      reader.readBits(LENGTH_EXTRA[lengthIndex] as number);
    const distanceSymbol = decodeTreeSymbol(distanceTree, reader);
    if (distanceSymbol > 29) {
      throw new RangeError("invalid deflate distance symbol");
    }
    const distance =
      (DISTANCE_BASE[distanceSymbol] as number) +
      reader.readBits(DISTANCE_EXTRA[distanceSymbol] as number);
    if (distance > output.length) {
      throw new RangeError("deflate match distance exceeds decoded output");
    }
    const start = output.length - distance;
    for (let offset = 0; offset < length; offset++) {
      output.push(output[start + offset] as number);
    }
  }
}

export function deflateDecompress(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const reader = new LsbBitReader(bytes);
  const output: number[] = [];
  let final = false;
  while (!final) {
    final = reader.readBit() === 1;
    const type = reader.readBits(2);
    if (type === 0) {
      reader.alignToByte();
      const length = reader.readByteAligned() | (reader.readByteAligned() << 8);
      const inverse = reader.readByteAligned() | (reader.readByteAligned() << 8);
      if (((length ^ 0xffff) & 0xffff) !== inverse) {
        throw new RangeError("invalid deflate stored block length");
      }
      const chunk = reader.readBytesAligned(length);
      for (let index = 0; index < chunk.length; index++) {
        output.push(chunk[index] as number);
      }
    } else if (type === 1) {
      const trees = getFixedTrees();
      decodeCompressedBlock(reader, trees.literal, trees.distance, output);
    } else if (type === 2) {
      const trees = readDynamicTrees(reader);
      decodeCompressedBlock(reader, trees.literal, trees.distance, output);
    } else {
      throw new RangeError("invalid deflate block type");
    }
  }
  return Uint8Array.from(output);
}
