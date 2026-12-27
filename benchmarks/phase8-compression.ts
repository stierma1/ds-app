import {
  adaptiveHuffmanCompress,
  adaptiveHuffmanDecompress,
  bzipCompress,
  bzipDecompress,
  compressWithCodec,
  decompressWithCodec,
  deflateCompress,
  deflateDecompress,
  huffmanCompress,
  huffmanDecompress,
  lz77Compress,
  lz77Decompress,
  lz78Compress,
  lz78Decompress,
  lzwCompress,
  lzwDecompress,
} from "../src/applications/compression/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function makeText(length: number, seed: number): Uint8Array {
  const random = seeded(seed);
  const words = [
    "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
    "compression", "suffix", "array", "huffman", "dictionary", "trie",
    "data", "structures", "algorithm", "transform", "encode", "decode",
    "banana", "repeated", "structure", "random", "seed", "entropy",
  ];
  const output = new Uint8Array(length);
  let position = 0;
  while (position < length) {
    const word = words[Math.floor(random() * words.length)] as string;
    for (let index = 0; index < word.length && position < length; index++) {
      output[position++] = word.charCodeAt(index);
    }
    if (position < length) {
      output[position++] = random() < 0.85 ? 32 : 10;
    }
  }
  return output;
}

function makeBinary(length: number, seed: number): Uint8Array {
  const random = seeded(seed);
  const output = new Uint8Array(length);
  for (let index = 0; index < length; index++) {
    if (index > 0 && index % 17 < 9) {
      output[index] = output[index - 1] as number;
    } else if (index > 31 && random() < 0.25) {
      output[index] = output[index - 31] as number;
    } else {
      output[index] = Math.floor(random() * 256);
    }
  }
  return output;
}

function report(
  label: string,
  original: Uint8Array,
  compress: () => Uint8Array,
  decompress: (data: Uint8Array) => Uint8Array,
): void {
  let compressed: Uint8Array = new Uint8Array(0);
  const encodeMs = milliseconds(() => {
    compressed = compress();
  });
  let decoded: Uint8Array = new Uint8Array(0);
  const decodeMs = milliseconds(() => {
    decoded = decompress(compressed);
  });
  let valid = decoded.length === original.length;
  if (valid) {
    for (let index = 0; index < original.length; index++) {
      if (decoded[index] !== original[index]) {
        valid = false;
        break;
      }
    }
  }
  const ratio = original.length === 0 ? 0 : compressed.length / original.length;
  const mib = original.length / (1024 * 1024);
  const encodeRate = encodeMs > 0 ? mib / (encodeMs / 1000) : Infinity;
  const decodeRate = decodeMs > 0 ? mib / (decodeMs / 1000) : Infinity;
  console.log(
    `${label.padEnd(18)} ratio=${ratio.toFixed(3)} encode=${encodeMs.toFixed(1)}ms (${encodeRate.toFixed(2)} MiB/s) decode=${decodeMs.toFixed(1)}ms (${decodeRate.toFixed(2)} MiB/s) valid=${valid}`,
  );
}

const textSize = Number(process.argv[2] ?? 40_000);
const binarySize = Number(process.argv[3] ?? 40_000);
const adaptiveSize = Number(process.argv[4] ?? 1_500);
console.log(
  `Compression benchmark: ${textSize} text bytes, ${binarySize} structured binary bytes, ${adaptiveSize} adaptive Huffman bytes`,
);

const text = makeText(textSize, 0x0a13);
const binary = makeBinary(binarySize, 0x0b13);

for (const [label, data] of [["text", text], ["binary", binary]] as const) {
  console.log(`--- ${label} ---`);
  report(
    "bzip",
    data,
    () => bzipCompress(data, { blockSize: 100_000 }),
    bzipDecompress,
  );
  for (const level of [1, 6, 9]) {
    report(
      `deflate level ${level}`,
      data,
      () => deflateCompress(data, { level }),
      deflateDecompress,
    );
  }
  report(
    "lz77 hash",
    data,
    () => lz77Compress(data),
    lz77Decompress,
  );
  report(
    "lz77 suffix",
    data,
    () => lz77Compress(data, { strategy: "suffix" }),
    lz77Decompress,
  );
  report(
    "lzw",
    data,
    () => lzwCompress(data),
    lzwDecompress,
  );
  report(
    "lz78",
    data,
    () => lz78Compress(data),
    lz78Decompress,
  );
  report(
    "huffman",
    data,
    () => huffmanCompress(data),
    huffmanDecompress,
  );
}

const adaptiveSample = text.slice(0, adaptiveSize);
report(
  "adaptive huffman",
  adaptiveSample,
  () => adaptiveHuffmanCompress(adaptiveSample),
  adaptiveHuffmanDecompress,
);
report(
  "generic deflate",
  text,
  () => compressWithCodec(text, "deflate", { level: 6 }),
  (data) => decompressWithCodec(data, "deflate"),
);
