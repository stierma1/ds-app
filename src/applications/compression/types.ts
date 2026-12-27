export type BytesInput = Uint8Array | ArrayBuffer | readonly number[];

export interface BurrowsWheelerResult {
  readonly last: Uint8Array;
  readonly primaryIndex: number;
}

export interface Lz77LiteralToken {
  readonly type: "literal";
  readonly value: number;
}

export interface Lz77MatchToken {
  readonly type: "match";
  readonly distance: number;
  readonly length: number;
}

export type Lz77Token = Lz77LiteralToken | Lz77MatchToken;

export type Lz77Strategy = "hash" | "suffix";

export interface Lz77Options {
  windowSize?: number;
  maxMatchLength?: number;
  maxChainLength?: number;
  niceLength?: number;
  strategy?: Lz77Strategy;
}

export interface BzipOptions {
  blockSize?: number;
  huffmanMaxLength?: number;
}

export interface DeflateOptions {
  level?: number;
  windowSize?: number;
  maxChainLength?: number;
  niceLength?: number;
}

export interface LzwOptions {
  maxBits?: number;
}

export interface Lz78Options {}

export interface HuffmanOptions {
  maxLength?: number;
}

export interface AdaptiveHuffmanOptions {}

export interface RleOptions {}

export type CompressionCodec =
  | "bzip"
  | "deflate"
  | "lzw"
  | "lz78"
  | "lz77"
  | "huffman"
  | "adaptive-huffman"
  | "rle";

export interface CompressionOptions {
  codec?: CompressionCodec;
  blockSize?: number;
  huffmanMaxLength?: number;
  level?: number;
  windowSize?: number;
  maxMatchLength?: number;
  maxChainLength?: number;
  niceLength?: number;
  strategy?: Lz77Strategy;
  maxBits?: number;
  maxLength?: number;
}

export interface CompressionStats {
  readonly codec: CompressionCodec;
  readonly originalSize: number;
  readonly compressedSize: number;
  readonly ratio: number;
  readonly spaceSaved: number;
  readonly bitsPerByte: number;
}

export interface CompressionSolverOptions {
  codec?: CompressionCodec;
}

export interface CompressionSolverEntry {
  readonly id: string;
  readonly size: number;
}

export interface CompressionSolverStats extends CompressionStats {
  readonly id: string;
}

export interface Lz78Token {
  readonly code: number;
  readonly nextByte: number | null;
}
