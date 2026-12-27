import { AdaptiveHuffmanCode, LengthLimitedHuffman } from "../../mwpl-trees/index.ts";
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
import type {
  AdaptiveHuffmanOptions,
  BytesInput,
  HuffmanOptions,
} from "./types.ts";

interface DecodeTrieNode {
  left: number;
  right: number;
  symbol: number;
}

interface DecodeTrie {
  readonly nodes: DecodeTrieNode[];
}

const STATIC_MAGIC = 0x48;
const ADAPTIVE_MAGIC = 0x41;

function buildDecodeTrie(
  lengths: readonly number[],
  symbolLimit: number,
  allowEmpty: boolean,
): DecodeTrie {
  const used: number[] = [];
  let maxLength = 0;
  for (let symbol = 0; symbol < symbolLimit; symbol++) {
    const length = lengths[symbol] ?? 0;
    if (!Number.isInteger(length) || length < 0) {
      throw new RangeError("invalid Huffman code length");
    }
    if (length > 0) {
      used.push(symbol);
      maxLength = Math.max(maxLength, length);
    }
  }
  if (maxLength > 30) {
    throw new RangeError("Huffman code length exceeds 30 bits");
  }
  if (used.length === 0) {
    if (allowEmpty) {
      return { nodes: [{ left: -1, right: -1, symbol: -1 }] };
    }
    throw new RangeError("Huffman code table is empty");
  }
  used.sort((left, right) => {
    const difference = (lengths[left] as number) - (lengths[right] as number);
    return difference !== 0 ? difference : left - right;
  });
  const nodes: DecodeTrieNode[] = [{ left: -1, right: -1, symbol: -1 }];
  let code = 0;
  let previousLength = 0;
  for (const symbol of used) {
    const length = lengths[symbol] as number;
    code <<= length - previousLength;
    if (code >= 2 ** length) {
      throw new RangeError("Huffman code lengths are not prefix-free");
    }
    let nodeIndex = 0;
    for (let bitIndex = length - 1; bitIndex >= 0; bitIndex--) {
      const bit = (code >>> bitIndex) & 1;
      const current = nodes[nodeIndex] as DecodeTrieNode;
      if (current.symbol >= 0) {
        throw new RangeError("Huffman code lengths are not prefix-free");
      }
      let child = bit === 0 ? current.left : current.right;
      if (child < 0) {
        child = nodes.length;
        nodes.push({ left: -1, right: -1, symbol: -1 });
        if (bit === 0) {
          current.left = child;
        } else {
          current.right = child;
        }
      }
      nodeIndex = child;
    }
    const leaf = nodes[nodeIndex] as DecodeTrieNode;
    if (leaf.symbol >= 0 || leaf.left >= 0 || leaf.right >= 0) {
      throw new RangeError("Huffman code lengths are not prefix-free");
    }
    leaf.symbol = symbol;
    code++;
    previousLength = length;
  }
  return { nodes };
}

function decodeTrieSymbol(
  trie: DecodeTrie,
  reader: MsbBitReader,
): number {
  let nodeIndex = 0;
  for (;;) {
    const node = trie.nodes[nodeIndex] as DecodeTrieNode;
    if (node.symbol >= 0) {
      return node.symbol;
    }
    const bit = reader.readBit();
    const next = bit === 0 ? node.left : node.right;
    if (next < 0) {
      throw new RangeError("invalid Huffman code word");
    }
    nodeIndex = next;
  }
}

function resolveHuffmanMaxLength(options: HuffmanOptions | undefined): number {
  const raw = readOptions(options, "huffman options");
  return readIntegerOption(raw.maxLength, "maxLength", 20, 1, 30);
}

export function huffmanCompress(
  input: BytesInput,
  options?: HuffmanOptions,
): Uint8Array {
  const bytes = normalizeBytes(input);
  const maxLength = resolveHuffmanMaxLength(options);
  const header = new ByteWriter();
  header.writeByte(STATIC_MAGIC);
  header.writeVarint(bytes.length);
  if (bytes.length === 0) {
    header.writeUint16(0);
    return header.finish();
  }
  const counts = new Uint32Array(256);
  for (let index = 0; index < bytes.length; index++) {
    counts[bytes[index] as number]++;
  }
  const frequencies = new Map<number, number>();
  for (let symbol = 0; symbol < 256; symbol++) {
    const count = counts[symbol] as number;
    if (count > 0) {
      frequencies.set(symbol, count);
    }
  }
  const code = new LengthLimitedHuffman<number>(frequencies, { maxLength });
  const codeMap = code.codes();
  const lengths = new Array<number>(256).fill(0);
  for (const [symbol, bits] of codeMap) {
    lengths[symbol] = bits.length;
  }
  header.writeUint16(frequencies.size);
  for (let symbol = 0; symbol < 256; symbol++) {
    const length = lengths[symbol] as number;
    if (length > 0) {
      header.writeByte(symbol);
      header.writeByte(length);
    }
  }
  const bits = new MsbBitWriter();
  for (let index = 0; index < bytes.length; index++) {
    const symbol = bytes[index] as number;
    bits.writeString(codeMap.get(symbol) as string);
  }
  return concatBytes(header.finish(), bits.finish());
}

export function huffmanDecompress(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const reader = new ByteReader(bytes);
  const magic = reader.readByte();
  if (magic !== STATIC_MAGIC) {
    throw new RangeError("invalid Huffman stream");
  }
  const originalLength = reader.readVarint();
  const symbolCount = reader.readUint16();
  if (symbolCount > 256) {
    throw new RangeError("Huffman symbol table is too large");
  }
  if (originalLength === 0) {
    if (symbolCount !== 0) {
      throw new RangeError("empty Huffman stream must have no symbols");
    }
    return new Uint8Array(0);
  }
  if (symbolCount === 0) {
    throw new RangeError("Huffman stream has no symbols");
  }
  const lengths = new Array<number>(256).fill(0);
  for (let index = 0; index < symbolCount; index++) {
    const symbol = reader.readByte();
    const length = reader.readByte();
    if (length < 1 || length > 30) {
      throw new RangeError("invalid Huffman code length");
    }
    if (lengths[symbol] !== 0) {
      throw new RangeError("duplicate Huffman symbol");
    }
    lengths[symbol] = length;
  }
  const trie = buildDecodeTrie(lengths, 256, false);
  const bits = new MsbBitReader(reader.readRemaining());
  const output = new Uint8Array(originalLength);
  for (let index = 0; index < originalLength; index++) {
    output[index] = decodeTrieSymbol(trie, bits);
  }
  return output;
}

export function adaptiveHuffmanCompress(
  input: BytesInput,
  options?: AdaptiveHuffmanOptions,
): Uint8Array {
  readOptions(options, "adaptive Huffman options");
  const bytes = normalizeBytes(input);
  const header = new ByteWriter();
  header.writeByte(ADAPTIVE_MAGIC);
  header.writeVarint(bytes.length);
  if (bytes.length === 0) {
    return header.finish();
  }
  const alphabet = new Array<number>(256);
  for (let symbol = 0; symbol < 256; symbol++) {
    alphabet[symbol] = symbol;
  }
  const code = new AdaptiveHuffmanCode<number>(alphabet);
  const bits = new MsbBitWriter();
  for (let index = 0; index < bytes.length; index++) {
    const symbol = bytes[index] as number;
    bits.writeString(code.encode([symbol]));
    code.update(symbol);
  }
  return concatBytes(header.finish(), bits.finish());
}

export function adaptiveHuffmanDecompress(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const reader = new ByteReader(bytes);
  const magic = reader.readByte();
  if (magic !== ADAPTIVE_MAGIC) {
    throw new RangeError("invalid adaptive Huffman stream");
  }
  const originalLength = reader.readVarint();
  if (originalLength === 0) {
    return new Uint8Array(0);
  }
  const alphabet = new Array<number>(256);
  for (let symbol = 0; symbol < 256; symbol++) {
    alphabet[symbol] = symbol;
  }
  const code = new AdaptiveHuffmanCode<number>(alphabet);
  const bits = new MsbBitReader(reader.readRemaining());
  const output = new Uint8Array(originalLength);
  for (let index = 0; index < originalLength; index++) {
    const table = code.codes();
    const byCode = new Map<string, number>();
    let maxWordLength = 0;
    for (const [symbol, word] of table) {
      byCode.set(word, symbol);
      maxWordLength = Math.max(maxWordLength, word.length);
    }
    let word = "";
    let symbol: number | undefined;
    while (word.length <= maxWordLength) {
      word += bits.readBit() === 1 ? "1" : "0";
      symbol = byCode.get(word);
      if (symbol !== undefined) {
        break;
      }
    }
    if (symbol === undefined) {
      throw new RangeError("invalid adaptive Huffman code word");
    }
    output[index] = symbol;
    code.update(symbol);
  }
  return output;
}
