import { bzipCompress, bzipDecompress } from "./bzip.ts";
import { deflateCompress, deflateDecompress } from "./deflate.ts";
import {
  adaptiveHuffmanCompress,
  adaptiveHuffmanDecompress,
  huffmanCompress,
  huffmanDecompress,
} from "./huffman-stage.ts";
import {
  lz77Compress,
  lz77Decompress,
  lz77Detokenize,
  lz77Tokenize,
} from "./lz77.ts";
import {
  lz78Compress,
  lz78Decompress,
  lz78Detokenize,
  lz78Tokenize,
  lzwCompress,
  lzwDecompress,
} from "./lz78.ts";
import { readOptions } from "./bytes.ts";
import { runLengthDecode, runLengthEncode } from "./rle.ts";
import type {
  AdaptiveHuffmanOptions,
  BzipOptions,
  BytesInput,
  CompressionCodec,
  CompressionOptions,
  DeflateOptions,
  HuffmanOptions,
  Lz77Options,
  Lz78Options,
  LzwOptions,
} from "./types.ts";

export const COMPRESSION_CODECS: readonly CompressionCodec[] = [
  "bzip",
  "deflate",
  "lzw",
  "lz78",
  "lz77",
  "huffman",
  "adaptive-huffman",
  "rle",
];

export function isCompressionCodec(value: unknown): value is CompressionCodec {
  return (
    typeof value === "string" &&
    (COMPRESSION_CODECS as readonly string[]).includes(value)
  );
}

export function resolveCompressionCodec(
  value: unknown,
  fallback: CompressionCodec = "bzip",
): CompressionCodec {
  if (value === undefined) {
    return fallback;
  }
  if (!isCompressionCodec(value)) {
    throw new TypeError(
      `unknown compression codec ${JSON.stringify(value)}`,
    );
  }
  return value;
}

export function compressWithCodec(
  input: BytesInput,
  codec: CompressionCodec,
  options?: CompressionOptions,
): Uint8Array {
  const raw = readOptions(options, "compression options");
  switch (codec) {
    case "bzip":
      return bzipCompress(input, {
        blockSize: raw.blockSize as BzipOptions["blockSize"],
        huffmanMaxLength: raw.huffmanMaxLength as BzipOptions["huffmanMaxLength"],
      });
    case "deflate":
      return deflateCompress(input, {
        level: raw.level as DeflateOptions["level"],
        windowSize: raw.windowSize as DeflateOptions["windowSize"],
        maxChainLength: raw.maxChainLength as DeflateOptions["maxChainLength"],
        niceLength: raw.niceLength as DeflateOptions["niceLength"],
      });
    case "lzw":
      return lzwCompress(input, { maxBits: raw.maxBits as LzwOptions["maxBits"] });
    case "lz78":
      return lz78Compress(input, {} as Lz78Options);
    case "lz77":
      return lz77Compress(input, {
        windowSize: raw.windowSize as Lz77Options["windowSize"],
        maxMatchLength: raw.maxMatchLength as Lz77Options["maxMatchLength"],
        maxChainLength: raw.maxChainLength as Lz77Options["maxChainLength"],
        niceLength: raw.niceLength as Lz77Options["niceLength"],
        strategy: raw.strategy as Lz77Options["strategy"],
      });
    case "huffman":
      return huffmanCompress(input, {
        maxLength: raw.maxLength as HuffmanOptions["maxLength"],
      });
    case "adaptive-huffman":
      return adaptiveHuffmanCompress(input, {} as AdaptiveHuffmanOptions);
    case "rle":
      return runLengthEncode(input);
  }
}

export function decompressWithCodec(
  input: BytesInput,
  codec: CompressionCodec,
): Uint8Array {
  switch (codec) {
    case "bzip":
      return bzipDecompress(input);
    case "deflate":
      return deflateDecompress(input);
    case "lzw":
      return lzwDecompress(input);
    case "lz78":
      return lz78Decompress(input);
    case "lz77":
      return lz77Decompress(input);
    case "huffman":
      return huffmanDecompress(input);
    case "adaptive-huffman":
      return adaptiveHuffmanDecompress(input);
    case "rle":
      return runLengthDecode(input);
  }
}

export function compress(
  input: BytesInput,
  options?: CompressionOptions,
): Uint8Array {
  const raw = readOptions(options, "compression options");
  const codec = resolveCompressionCodec(raw.codec);
  return compressWithCodec(input, codec, options);
}

export function decompress(
  input: BytesInput,
  options?: CompressionOptions,
): Uint8Array {
  const raw = readOptions(options, "compression options");
  const codec = resolveCompressionCodec(raw.codec);
  return decompressWithCodec(input, codec);
}

export const bzip = {
  compress: bzipCompress,
  decompress: bzipDecompress,
} as const;

export const deflate = {
  compress: deflateCompress,
  decompress: deflateDecompress,
} as const;

export const lzw = {
  compress: lzwCompress,
  decompress: lzwDecompress,
} as const;

export const lz78 = {
  compress: lz78Compress,
  decompress: lz78Decompress,
  tokenize: lz78Tokenize,
  detokenize: lz78Detokenize,
} as const;

export const lz77 = {
  compress: lz77Compress,
  decompress: lz77Decompress,
  tokenize: lz77Tokenize,
  detokenize: lz77Detokenize,
} as const;

export const huffman = {
  compress: huffmanCompress,
  decompress: huffmanDecompress,
} as const;

export const adaptiveHuffman = {
  compress: adaptiveHuffmanCompress,
  decompress: adaptiveHuffmanDecompress,
} as const;

export const rle = {
  compress: runLengthEncode,
  decompress: runLengthDecode,
} as const;
