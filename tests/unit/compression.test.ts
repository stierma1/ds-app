import test from "node:test";
import assert from "node:assert/strict";
import { deflateRawSync, inflateRawSync } from "node:zlib";
import {
  CompressionSolver,
  adaptiveHuffman,
  adaptiveHuffmanCompress,
  adaptiveHuffmanDecompress,
  bzip,
  bzipCompress,
  bzipDecompress,
  bwt,
  bwtDecode,
  bwtEncode,
  compress,
  compressWithCodec,
  decodeLz77Tokens,
  decompress,
  decompressWithCodec,
  deflate,
  deflateCompress,
  deflateDecompress,
  encodeLz77Tokens,
  huffman,
  huffmanCompress,
  huffmanDecompress,
  lz77,
  lz77Compress,
  lz77Decompress,
  lz77Detokenize,
  lz77Tokenize,
  lz78,
  lz78Compress,
  lz78Decompress,
  lz78Detokenize,
  lzw,
  lzwCompress,
  lzwDecompress,
  moveToFrontDecode,
  moveToFrontEncode,
  rle,
  runLengthDecode,
  runLengthEncode,
} from "../../src/applications/compression/index.ts";
import type { CompressionCodec } from "../../src/applications/compression/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function bytesOf(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

function assertBytesEqual(actual: Uint8Array, expected: Uint8Array): void {
  assert.equal(actual.length, expected.length);
  for (let index = 0; index < actual.length; index++) {
    assert.equal(actual[index], expected[index], `byte ${index}`);
  }
}

function randomBytes(
  length: number,
  seed: number,
  alphabet = 256,
): Uint8Array {
  const random = seeded(seed);
  const bytes = new Uint8Array(length);
  for (let index = 0; index < length; index++) {
    bytes[index] = Math.floor(random() * alphabet);
  }
  return bytes;
}

function naiveBwt(bytes: Uint8Array): { last: Uint8Array; primaryIndex: number } {
  const length = bytes.length;
  if (length === 0) {
    return { last: new Uint8Array(0), primaryIndex: 0 };
  }
  const rotations: Array<{ start: number; value: Uint8Array }> = [];
  for (let start = 0; start < length; start++) {
    const value = new Uint8Array(length);
    for (let offset = 0; offset < length; offset++) {
      value[offset] = bytes[(start + offset) % length] as number;
    }
    rotations.push({ start, value });
  }
  rotations.sort((left, right) => {
    for (let index = 0; index < length; index++) {
      const difference =
        (left.value[index] as number) - (right.value[index] as number);
      if (difference !== 0) {
        return difference;
      }
    }
    return left.start - right.start;
  });
  const last = new Uint8Array(length);
  let primaryIndex = 0;
  for (let row = 0; row < length; row++) {
    const rotation = rotations[row] as { start: number; value: Uint8Array };
    last[row] = rotation.value[length - 1] as number;
    if (rotation.start === 0) {
      primaryIndex = row;
    }
  }
  return { last, primaryIndex };
}

test("BWT matches the naive cyclic rotation transform and inverts", () => {
  const samples = [
    new Uint8Array(0),
    Uint8Array.of(0),
    Uint8Array.of(255),
    bytesOf("banana"),
    bytesOf("mississippi"),
    bytesOf("banana banana banana"),
    randomBytes(97, 0x1111),
  ];
  for (const sample of samples) {
    const transform = bwtEncode(sample);
    const expected = naiveBwt(sample);
    assertBytesEqual(transform.last, expected.last);
    if (sample.length > 0) {
      assert.equal(transform.primaryIndex, expected.primaryIndex);
    }
    assertBytesEqual(
      bwtDecode(transform.last, transform.primaryIndex),
      sample,
    );
  }
  const withSentinelBytes = Uint8Array.of(0, 0, 1, 0, 255, 0);
  const transform = bwtEncode(withSentinelBytes);
  assertBytesEqual(
    bwt.decode(transform.last, transform.primaryIndex),
    withSentinelBytes,
  );
  assert.throws(() => bwtDecode(Uint8Array.of(1, 2), 2), RangeError);
  assert.throws(() => bwtDecode(new Uint8Array(0), 1), RangeError);
  assert.throws(() => bwtDecode(Uint8Array.of(1), 0.5), TypeError);
  assert.deepEqual(bwtEncode(new Uint8Array(0)), {
    last: new Uint8Array(0),
    primaryIndex: 0,
  });
});

test("move-to-front and run-length stages round-trip and validate input", () => {
  const random = seeded(0x2222);
  const samples: Uint8Array[] = [
    new Uint8Array(0),
    bytesOf("banana"),
    Uint8Array.of(0, 0, 0, 1, 2, 2, 255, 255, 255, 255),
    randomBytes(200, 0x3333, 8),
  ];
  for (const sample of samples) {
    const mtf = moveToFrontEncode(sample);
    assertBytesEqual(moveToFrontDecode(mtf), sample);
    const rleBytes = runLengthEncode(sample);
    assertBytesEqual(runLengthDecode(rleBytes), sample);
  }
  assert.deepEqual(Array.from(moveToFrontEncode(bytesOf("banana"))), [
    98, 98, 110, 1, 1, 1,
  ]);
  const longRun = new Uint8Array(700);
  const encodedRun = runLengthEncode(longRun);
  assert.equal(encodedRun.length, 6);
  assertBytesEqual(runLengthDecode(encodedRun), longRun);
  assert.deepEqual(Array.from(runLengthEncode(Uint8Array.of(7, 7, 9))), [
    7, 2, 9, 1,
  ]);
  assert.throws(() => runLengthDecode(Uint8Array.of(1)), RangeError);
  assert.throws(() => runLengthDecode(Uint8Array.of(1, 0)), RangeError);
  assert.throws(() => moveToFrontDecode([256]), RangeError);
  assert.throws(() => bzip.compress("not bytes" as unknown as Uint8Array), TypeError);
  const randomInput = new Uint8Array(50);
  for (let index = 0; index < randomInput.length; index++) {
    randomInput[index] = Math.floor(random() * 100);
  }
  assert.equal(rle.decompress(rle.compress(randomInput)).length, 50);
});

test("static and adaptive Huffman stages round-trip binary data", () => {
  const samples: Uint8Array[] = [
    new Uint8Array(0),
    Uint8Array.of(0),
    bytesOf("aaaaaaaaaaaaaaaabbbbbbbbccccdd"),
    randomBytes(600, 0x4444),
    new Uint8Array(300).fill(42),
  ];
  for (const sample of samples) {
    for (const maxLength of [1, 8, 20, 30]) {
      if (maxLength === 1 && new Set(sample).size > 2) {
        continue;
      }
      const compressed = huffmanCompress(sample, { maxLength });
      assertBytesEqual(huffmanDecompress(compressed), sample);
    }
    assertBytesEqual(
      huffman.decompress(huffman.compress(sample)),
      sample,
    );
  }
  const skewed = bytesOf("a".repeat(2000) + "b".repeat(10) + "c");
  assert.ok(huffmanCompress(skewed).length < skewed.length);
  for (const sample of [
    new Uint8Array(0),
    Uint8Array.of(7),
    bytesOf("the quick brown fox"),
    bytesOf("aaaaabbbbccccde"),
  ]) {
    const stream = adaptiveHuffmanCompress(sample);
    assertBytesEqual(adaptiveHuffmanDecompress(stream), sample);
    assertBytesEqual(
      adaptiveHuffman.decompress(adaptiveHuffman.compress(sample)),
      sample,
    );
  }
  assert.throws(
    () => huffmanDecompress(Uint8Array.of(0, 0, 0)),
    RangeError,
  );
  assert.throws(
    () => adaptiveHuffmanDecompress(Uint8Array.of(0)),
    RangeError,
  );
  assert.throws(
    () => huffmanCompress(bytesOf("abc"), { maxLength: 1 }),
    RangeError,
  );
});

test("LZ77 hash and suffix strategies produce replayable tokens", () => {
  const samples: Uint8Array[] = [
    new Uint8Array(0),
    Uint8Array.of(9),
    bytesOf("abcabcabcabcabcabcabcabc"),
    bytesOf("the quick brown fox jumps over the quick brown fox"),
    randomBytes(400, 0x5555, 5),
  ];
  for (const sample of samples) {
    for (const strategy of ["hash", "suffix"] as const) {
      const tokens = lz77Tokenize(sample, { strategy });
      assertBytesEqual(lz77Detokenize(tokens), sample);
      const encoded = encodeLz77Tokens(tokens);
      const decodedTokens = decodeLz77Tokens(encoded);
      assert.deepEqual(decodedTokens, tokens);
      assertBytesEqual(lz77Detokenize(decodedTokens), sample);
      const compressed = lz77Compress(sample, { strategy });
      assertBytesEqual(lz77Decompress(compressed), sample);
      assertBytesEqual(lz77.decompress(lz77.compress(sample, { strategy })), sample);
    }
  }
  const repeated = bytesOf("abcabc".repeat(20));
  const tokens = lz77Tokenize(repeated);
  assert.ok(tokens.some((token) => token.type === "match"));
  assert.ok(lz77Compress(repeated).length < repeated.length);
  assert.throws(
    () => lz77Detokenize([{ type: "match", distance: 1, length: 3 }]),
    RangeError,
  );
  assert.throws(
    () => lz77Detokenize([{ type: "literal", value: 300 }]),
    RangeError,
  );
  assert.throws(
    () => lz77Tokenize(repeated, { strategy: "bad" as "hash" }),
    TypeError,
  );
  assert.throws(
    () => lz77Tokenize(repeated, { windowSize: 0 }),
    RangeError,
  );
});

test("LZ78 and LZW round-trip through trie-based dictionaries", () => {
  const samples: Uint8Array[] = [
    new Uint8Array(0),
    Uint8Array.of(0),
    bytesOf("abracadabra abracadabra"),
    bytesOf("TOBEORNOTTOBEORTOBEORNOT"),
    bytesOf("aaaaaaabbbbbbbaaaaaaaa"),
    randomBytes(700, 0x6666, 12),
  ];
  for (const sample of samples) {
    const lz78Compressed = lz78Compress(sample);
    assertBytesEqual(lz78Decompress(lz78Compressed), sample);
    assertBytesEqual(
      lz78.decompress(lz78.compress(sample)),
      sample,
    );
    assertBytesEqual(
      lz78.detokenize(lz78.tokenize(sample)),
      sample,
    );
    for (const maxBits of [9, 10, 12, 16]) {
      const compressed = lzwCompress(sample, { maxBits });
      assertBytesEqual(lzwDecompress(compressed), sample);
      assertBytesEqual(
        lzw.decompress(lzw.compress(sample, { maxBits })),
        sample,
      );
    }
  }
  const boundary = new Uint8Array(900);
  for (let index = 0; index < boundary.length; index++) {
    boundary[index] = (index * 31 + (index >> 2)) & 255;
  }
  for (const maxBits of [9, 10, 12]) {
    assertBytesEqual(
      lzwDecompress(lzwCompress(boundary, { maxBits })),
      boundary,
    );
  }
  assert.ok(lzwCompress(bytesOf("AAAA".repeat(100))).length < 100);
  assert.throws(() => lzwCompress(bytesOf("x"), { maxBits: 8 }), RangeError);
  assert.throws(() => lzwDecompress(Uint8Array.of(0)), RangeError);
  assert.throws(() => lz78Decompress(Uint8Array.of(0)), RangeError);
  assert.throws(() => lz78Detokenize([{ code: 4, nextByte: 1 }]), RangeError);
});

test("deflate interoperates with zlib and round-trips at every level", () => {
  const samples: Uint8Array[] = [
    new Uint8Array(0),
    Uint8Array.of(0),
    bytesOf("hello hello hello world"),
    bytesOf("banana banana banana"),
    bytesOf("the quick brown fox jumps over the lazy dog ".repeat(30)),
    randomBytes(900, 0x7777),
    new Uint8Array(300).map((_, index) => (index % 5 === 0 ? 65 : 0)),
  ];
  for (const sample of samples) {
    for (let level = 0; level <= 9; level++) {
      const compressed = deflateCompress(sample, { level });
      assertBytesEqual(deflateDecompress(compressed), sample);
      assertBytesEqual(
        new Uint8Array(inflateRawSync(Buffer.from(compressed))),
        sample,
      );
      const reference = new Uint8Array(
        deflateRawSync(Buffer.from(sample), { level }),
      );
      assertBytesEqual(deflateDecompress(reference), sample);
    }
    assertBytesEqual(
      deflate.decompress(deflate.compress(sample)),
      sample,
    );
  }
  const repeated = bytesOf("abc123".repeat(200));
  assert.ok(deflateCompress(repeated, { level: 6 }).length < repeated.length / 2);
  assert.throws(
    () => deflateCompress(bytesOf("abc"), { level: 10 }),
    RangeError,
  );
  assert.throws(() => deflateDecompress(Uint8Array.of(0xff)), RangeError);
  assert.throws(() => deflateDecompress(new Uint8Array(0)), RangeError);
  assert.throws(() => deflateDecompress(Uint8Array.of(0x01, 0, 0, 1, 1)), RangeError);
});

test("bzip pipeline composes blocks, BWT, MTF, RLE, and length-limited Huffman", () => {
  const samples: Uint8Array[] = [
    new Uint8Array(0),
    Uint8Array.of(255),
    bytesOf("banana banana banana"),
    bytesOf("the quick brown fox jumps over the lazy dog ".repeat(40)),
    randomBytes(500, 0x8888),
  ];
  for (const sample of samples) {
    const compressed = bzipCompress(sample, {
      blockSize: 61,
      huffmanMaxLength: 12,
    });
    assertBytesEqual(bzipDecompress(compressed), sample);
    assertBytesEqual(bzip.decompress(bzip.compress(sample)), sample);
  }
  const text = bytesOf("compression compresses compressed strings ".repeat(30));
  const compressed = bzipCompress(text);
  assert.ok(compressed.length < text.length);
  assert.throws(() => bzipCompress(text, { blockSize: 0 }), RangeError);
  assert.throws(() => bzipDecompress(Uint8Array.of(0, 0, 0, 0)), RangeError);
  const damaged = compressed.slice();
  damaged[0] = 0;
  assert.throws(() => bzipDecompress(damaged), RangeError);
});

test("generic codec dispatch and options cover every codec", () => {
  const data = bytesOf("abcabcabcabc-the quick brown fox".repeat(8));
  const codecs: CompressionCodec[] = [
    "bzip",
    "deflate",
    "lzw",
    "lz78",
    "lz77",
    "huffman",
    "adaptive-huffman",
    "rle",
  ];
  for (const codec of codecs) {
    const options = { level: 6, maxBits: 10 };
    const compressed = compressWithCodec(data, codec, options);
    assertBytesEqual(decompressWithCodec(compressed, codec), data);
    assertBytesEqual(compress(data, { codec, ...options }), compressed);
    assertBytesEqual(decompress(compressed, { codec }), data);
  }
  assert.throws(() => compress(data, { codec: "nope" as CompressionCodec }), TypeError);
  assert.throws(() => decompress(data), RangeError);
  assert.throws(() => compressWithCodec([1, 2, 300], "rle"), RangeError);
  assert.throws(() => compressWithCodec("nope" as unknown as Uint8Array, "rle"), TypeError);
  assert.throws(() => compressWithCodec([1, 2.5], "rle"), RangeError);
});

test("CompressionSolver caches, validates, serializes, and round-trips", () => {
  const solver = new CompressionSolver({ codec: "deflate" });
  const data = bytesOf("solver solver solver solver".repeat(20));
  assert.equal(solver.validate(), true);
  assert.equal(solver.size, 0);
  assert.equal(solver.isEmpty(), true);
  solver.add("a", data);
  solver.add("b", Uint8Array.of(1, 2, 3, 2, 1));
  assert.equal(solver.size, 2);
  assert.throws(() => solver.add("a", data), RangeError);
  assert.deepEqual(solver.ids(), ["a", "b"]);
  assert.deepEqual(solver.toArray(), [
    { id: "a", size: data.length },
    { id: "b", size: 5 },
  ]);
  assert.deepEqual([...solver].map((entry) => entry.id), ["a", "b"]);
  assertBytesEqual(solver.get("a") as Uint8Array, data);
  assert.equal(solver.get("missing"), undefined);
  assert.equal(solver.sizeOf("a"), data.length);
  assert.equal(solver.has("a"), true);

  const codecs = solver.codecs;
  assert.equal(codecs.length, 8);
  for (const codec of codecs) {
    const compressed = solver.compress("a", { codec });
    assertBytesEqual(solver.decompress(compressed, { codec }), data);
    assert.equal(solver.roundTrip("a", { codec }), true);
    const stats = solver.stats("a", { codec });
    assert.equal(stats.id, "a");
    assert.equal(stats.codec, codec);
    assert.equal(stats.originalSize, data.length);
    assert.equal(stats.compressedSize, compressed.length);
    assert.equal(stats.spaceSaved, data.length - compressed.length);
    assert.ok(stats.ratio > 0);
    assert.equal(solver.compress(data, { codec }).length, compressed.length);
  }
  const cached = solver.compress("a", { codec: "bzip" });
  assertBytesEqual(cached, solver.compress("a", { codec: "bzip" }));
  cached[0] = 0;
  assert.notEqual(solver.compress("a", { codec: "bzip" })[0], 0);

  solver.set("a", bytesOf("short text"));
  assert.equal(solver.roundTrip("a", { codec: "deflate" }), true);
  assert.equal(solver.validate(), true);
  assert.equal(solver.delete("b"), true);
  assert.equal(solver.delete("b"), false);
  assert.equal(solver.size, 1);
  assert.throws(() => solver.compress("missing"), RangeError);
  assert.throws(() => solver.stats("missing"), RangeError);
  assert.throws(() => solver.roundTrip("missing"), RangeError);
  assert.throws(() => solver.add("", data), TypeError);

  const restored = CompressionSolver.deserialize(solver.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.codec, "deflate");
  assert.deepEqual(restored.ids(), ["a"]);
  assertBytesEqual(restored.get("a") as Uint8Array, bytesOf("short text"));
  assert.equal(restored.roundTrip("a"), true);
  assert.throws(() => CompressionSolver.deserialize("{}"), TypeError);

  solver.clear();
  assert.equal(solver.size, 0);
  assert.equal(solver.isEmpty(), true);
  assert.deepEqual(solver.toArray(), []);
  assert.equal(solver.validate(), true);
});
