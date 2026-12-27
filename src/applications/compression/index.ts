export {
  bwtDecode,
  bwtEncode,
  burrowsWheelerTransform,
  inverseBurrowsWheelerTransform,
} from "./bwt.ts";
export {
  moveToFrontDecode,
  moveToFrontEncode,
  mtfDecode,
  mtfEncode,
} from "./mtf.ts";
export {
  rleDecode,
  rleEncode,
  runLengthDecode,
  runLengthEncode,
} from "./rle.ts";
export {
  adaptiveHuffmanCompress,
  adaptiveHuffmanDecompress,
  huffmanCompress,
  huffmanDecompress,
} from "./huffman-stage.ts";
export {
  decodeLz77Tokens,
  encodeLz77Tokens,
  lz77Compress,
  lz77Decompress,
  lz77Detokenize,
  lz77Tokenize,
  resolveLz77Options,
} from "./lz77.ts";
export type { ResolvedLz77Options } from "./lz77.ts";
export {
  lz78Compress,
  lz78Decompress,
  lz78Detokenize,
  lz78Tokenize,
  lzwCompress,
  lzwDecompress,
} from "./lz78.ts";
export { bzipCompress, bzipDecompress } from "./bzip.ts";
export { deflateCompress, deflateDecompress } from "./deflate.ts";
export {
  COMPRESSION_CODECS,
  adaptiveHuffman,
  bzip,
  compress,
  compressWithCodec,
  decompress,
  decompressWithCodec,
  deflate,
  huffman,
  isCompressionCodec,
  lz77,
  lz78,
  lzw,
  rle,
  resolveCompressionCodec,
} from "./codecs.ts";
export {
  CompressionCodecSolver,
  CompressionIndex,
  CompressionSolver,
} from "./compression-solver.ts";
export {
  bwtDecode as decodeBwt,
  bwtEncode as encodeBwt,
} from "./bwt.ts";
export {
  moveToFrontDecode as decodeMoveToFront,
  moveToFrontEncode as encodeMoveToFront,
} from "./mtf.ts";
export {
  runLengthDecode as decodeRunLength,
  runLengthEncode as encodeRunLength,
} from "./rle.ts";
export type {
  AdaptiveHuffmanOptions,
  BurrowsWheelerResult,
  BzipOptions,
  BytesInput,
  CompressionCodec,
  CompressionOptions,
  CompressionSolverEntry,
  CompressionSolverOptions,
  CompressionSolverStats,
  CompressionStats,
  DeflateOptions,
  HuffmanOptions,
  Lz77LiteralToken,
  Lz77MatchToken,
  Lz77Options,
  Lz77Strategy,
  Lz77Token,
  Lz78Options,
  Lz78Token,
  LzwOptions,
  RleOptions,
} from "./types.ts";

import {
  bwtDecode,
  bwtEncode,
} from "./bwt.ts";
import {
  moveToFrontDecode,
  moveToFrontEncode,
} from "./mtf.ts";

export const bwt = {
  encode: bwtEncode,
  decode: bwtDecode,
} as const;

export const mtf = {
  encode: moveToFrontEncode,
  decode: moveToFrontDecode,
} as const;
