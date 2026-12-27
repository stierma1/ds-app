# applications/compression — compression solver

A lossless compression solver for the A13 application. It composes the string-indexing and
prefix-coding modules into the classic block-sorting pipeline (Burrows-Wheeler, move-to-front, run-length, Huffman or
adaptive Huffman) and the dictionary pipelines (LZ77 with hash chains or a suffix array, LZ78, LZW),
plus a raw RFC 1951 deflate codec and a stateful `CompressionSolver` for named byte streams.

```js
import {
  CompressionSolver,
  bzip,
  deflate,
  lzw,
} from 'ds-app/applications/compression';

const data = new TextEncoder().encode('the quick brown fox jumps over the lazy dog '.repeat(100));
const a = bzip.compress(data, { blockSize: 900_000 });
const b = deflate.compress(data, { level: 6 });
const c = lzw.compress(data);

bzip.decompress(a);                    // equals data
deflate.decompress(b);                 // equals data
lzw.decompress(c);                     // equals data
[a.length, b.length, c.length].map((n) => n / data.length);

const solver = new CompressionSolver({ codec: 'deflate' });
solver.add('doc', data);
solver.compress('doc', { codec: 'bzip' });           // cached, copied compressed bytes
solver.decompress(solver.compress('doc'));           // default codec
solver.roundTrip('doc', { codec: 'lzw' });           // true
solver.stats('doc', { codec: 'deflate' });           // { id, codec, originalSize, compressedSize, ratio, ... }
solver.validate();                                   // true
```

## Input and output rules

`BytesInput` is a `Uint8Array`, an `ArrayBuffer`, or an array of integers in `0..255`. Every
compressor accepts any of these and returns a fresh `Uint8Array`; every decompressor accepts any
of these and returns a fresh `Uint8Array`. Inputs are defensively copied and never mutated.
Non-numeric entries throw `TypeError`; out-of-range or non-integer bytes throw `RangeError`.
Options objects are validated and unknown option keys are ignored unless an invalid value for a known
key is supplied.

## Stage APIs

### Burrows-Wheeler transform

- `bwtEncode(input)`, `bwt.encode(input)`, `burrowsWheelerTransform`, `encodeBwt` →
  `{ last: Uint8Array, primaryIndex: number }`.
- `bwtDecode(last, primaryIndex)`, `bwt.decode(last, primaryIndex)`,
  `inverseBurrowsWheelerTransform`, `decodeBwt` → `Uint8Array`.

`last` is the cyclic BWT last column of the byte block (length equals the input length, no
terminator). The encoder maps bytes to code units and sorts all cyclic rotations with a Part 23
`SuffixArray` (SA-IS) over the doubled text, filtering starts below the block length and computing
the preceding byte per row. The decoder builds cumulative frequency tables and the LF mapping and
walks back from `primaryIndex` in `O(n)`. Empty input gives `{ last: empty, primaryIndex: 0 }`;
non-integer indices throw `TypeError`, out-of-range indices throw `RangeError`.

### Move-to-front

- `moveToFrontEncode(input)`, `mtfEncode`, `encodeMoveToFront`, `mtf.encode`.
- `moveToFrontDecode(input)`, `mtfDecode`, `decodeMoveToFront`, `mtf.decode`.

A Part 1 `ArrayList<number>` holds the 256-symbol alphabet. Encoding replaces each byte with its
current position and moves it to the front; decoding reverses the operation. Every byte sequence is
a valid encoded stream.

### Run-length encoding

- `runLengthEncode(input)`, `rleEncode`, `encodeRunLength`, `rle.compress`.
- `runLengthDecode(input)`, `rleDecode`, `decodeRunLength`, `rle.decompress`.

The wire format is pairs `[value, count]` with `count` in `1..255`; runs longer than 255 are split
into consecutive pairs with the same value. Empty input encodes to empty. Odd-length input and
zero counts throw `RangeError`.

### Static and adaptive Huffman

- `huffmanCompress(input, options?)`, `huffman.compress`: Part 13 `LengthLimitedHuffman<number>`
  over byte symbols `0..255`, `options.maxLength` defaults to `20` and must be an integer in
  `1..30`. Header: magic `0x48`, varint original length, `u16` used-symbol count, then
  `(symbol, length)` byte pairs, then an MSB-first bitstream. Empty input is a header-only stream.
- `huffmanDecompress(input)`, `huffman.decompress`: validates header, symbol uniqueness, prefix-free
  code lengths, and decoded length; ignores trailing padding bits.
- `adaptiveHuffmanCompress(input)`, `adaptiveHuffman.compress`: Part 13
  `AdaptiveHuffmanCode<number>` over the fixed byte alphabet; header magic `0x41` plus varint
  original length followed by the MSB-first bitstream. No code table is transmitted: each encoded
  symbol updates the model, and the decoder mirrors `update(symbol)` after each decoded symbol.
- `adaptiveHuffmanDecompress(input)`, `adaptiveHuffman.decompress`: rebuilds the model from the same
  initial state and reads complete code words from the current `codes()` table until the declared
  length is reached. The adaptive path costs `O(n · σ log σ)` with `σ = 256` because the underlying
  Part 13 model rebuilds its Huffman tree per observation.

### LZ77

- `lz77Tokenize(input, options?)` → `Lz77Token[]`, where `Lz77Token` is either
  `{ type: "literal", value }` or `{ type: "match", distance, length }`.
- `lz77Detokenize(tokens)` → `Uint8Array`.
- `encodeLz77Tokens(tokens)` / `decodeLz77Tokens(bytes)` serialize the token stream: a varint
  header `(value << 1)` for literals or `((length - 3) << 1) | 1` followed by a varint `distance`
  for matches.
- `lz77Compress(input, options?)` / `lz77Decompress(bytes)`; namespaces: `lz77`.

Options (`Lz77Options`):

- `windowSize?: number` — maximum match distance, default `32768`, `1..2^24`.
- `maxMatchLength?: number` — maximum match length, default `258`, `3..65536`.
- `maxChainLength?: number` — hash-chain probe bound, default `128`, positive.
- `niceLength?: number` — stop searching once a match this long is found, default `128`, `>= 3`.
- `strategy?: "hash" | "suffix"` — default `"hash"`.

The `"hash"` strategy uses a Part 8 `SeparateChaining<number, number>` hash table keyed by the next
three bytes and a `prev` chain array; matches shorter than 3 become literals. The `"suffix"`
strategy builds a Part 23 `SuffixArray` over the block and scans neighboring suffixes in LCP order
outside-in, bounding search range and stopping when the running LCP cannot beat the best match
found. Both strategies emit identical token semantics and decode identically.

### LZ78 and LZW

- `lz78Tokenize(input)` → `Lz78Token[]` of `{ code, nextByte }`, with `nextByte: null` marking a
  trailing known phrase at end of input. `lz78Detokenize(tokens)` rebuilds the output.
- `lz78Compress(input, options?)` / `lz78Decompress(input)`; namespace `lz78`. Stream header:
  magic `0x5a`, varint original length, then varint `code` and varint `nextByte + 1` (`0` means
  trailing phrase, no new dictionary entry).
- `lzwCompress(input, options?)` / `lzwDecompress(input)`; namespace `lzw`. Options:
  `maxBits?: number` in `9..16`, default `12`. Stream header: magic `0x4c`, one byte `maxBits`,
  varint original length, then MSB-first variable-width codes starting at 9 bits. Width increases
  when the next dictionary code reaches `2^width`; once `2^maxBits` entries exist, both sides stop
  adding entries and reuse the frozen dictionary. The decoder handles the standard
  one-step-behind `KwKwK` code immediately following a newly constructed entry.

Both encoders maintain phrases in a Part 22 `StandardTrie<number>`; LZ78 emits a `(dictionary code,
next byte)` pair and adds that phrase extended by the next byte. LZW pre-seeds all single bytes and
compares phrases with the dictionary before emitting a code.

## Deflate and bzip pipelines

### `deflate` — raw RFC 1951

- `deflate.compress(input, options?)` / `deflateCompress`: raw DEFLATE stream with no zlib or gzip
  wrapper, interoperable with Node `zlib.inflateRawSync` and `zlib.deflateRawSync`.
  - `level?: number` — integer `0..9`, default `6`. Level `0` emits stored blocks (chunks of at most
    65,535 bytes). Levels `1..9` tokenize with LZ77 (hash chains; window default `32768`, maximum
    match `258`) and emit a dynamic Huffman block with Part 13 length-limited literal/length,
    distance, and code-length trees (`maxLength` 15 and 7). Levels select chain length and nice
    length from `4..1024` and `8..4096` respectively; `windowSize`, `maxChainLength`, and
    `niceLength` override them.
- `deflate.decompress(input)` / `deflateDecompress`: full RFC 1951 inflater for stored, fixed
  Huffman, and dynamic Huffman blocks. Validates block types, stored `LEN`/`NLEN` complements,
  code-length tables, codes, lengths, and back-reference distances.

### `bzip` — block-sorting pipeline

- `bzip.compress(input, options?)` / `bzipCompress`:
  - `blockSize?: number` — bytes per block, default `900000`, positive.
  - `huffmanMaxLength?: number` — code-length cap passed to the static Huffman stage, default `20`,
    `1..30`.
- `bzip.decompress(input)` / `bzipDecompress`.

Stream layout: magic `DSBZ` (`[0x44, 0x53, 0x42, 0x5a]`), version byte `1`, varint block count.
Each block stores varint block length, varint BWT primary index, varint payload length, and the
Huffman payload of `runLengthEncode(moveToFrontEncode(bwt.last))`. Decompression reverses the four
stages and verifies block length and trailing data. Empty input is a header with zero blocks.

## Generic dispatch and codecs

`CompressionCodec` is one of
`"bzip" | "deflate" | "lzw" | "lz78" | "lz77" | "huffman" | "adaptive-huffman" | "rle"`.

- `COMPRESSION_CODECS`, `isCompressionCodec(value)`, `resolveCompressionCodec(value, fallback?)`.
- `compressWithCodec(input, codec, options?)`, `decompressWithCodec(input, codec)`.
- `compress(input, { codec?, ...options })` and `decompress(input, { codec?, ...options })` default
  the codec to `"bzip"`. `CompressionOptions` carries the union of stage options: `blockSize`,
  `huffmanMaxLength`, `level`, `windowSize`, `maxMatchLength`, `maxChainLength`, `niceLength`,
  `strategy`, `maxBits`, `maxLength`.

## `CompressionSolver` (aliases `CompressionIndex`, `CompressionCodecSolver`)

Extends `ContainerBase<CompressionSolverEntry>` where entries are `{ id, size }` and `size` is the
stream count. Inputs are named non-empty strings.

| Member | Semantics |
|--------|-----------|
| `constructor({ codec? })` | Stores the default codec (default `"bzip"`). `codec` getter and `codecs` list expose supported codecs. |
| `add(id, input)`, `set(id, input)`, `has(id)`, `get(id)` / `data(id)`, `sizeOf(id)`, `delete(id)` / `remove(id)` | Named stream lifecycle. `add` rejects duplicate ids with `RangeError`; `set` replaces and invalidates cached compressed results. `get` returns a copy. |
| `ids()`, `toArray()`, `size`, `isEmpty()`, `clear()`, fail-fast `[Symbol.iterator]` | Container surface. |
| `compress(id, options?)` / `compress(input, options?)` | With a stream id: compresses the named bytes with the requested codec/default and caches the result per codec + canonical options. With `BytesInput`: stateless generic compression. Returns a fresh copy. |
| `decompress(input, options?)` | Stateless decode with `options.codec` or the default codec. |
| `stats(id, options?)` | `CompressionSolverStats`: `{ id, codec, originalSize, compressedSize, ratio, spaceSaved, bitsPerByte }`. `ratio` is `compressedSize / originalSize`, or `0` for empty input; `bitsPerByte` is `8 * compressedSize / originalSize`. |
| `roundTrip(id, options?)` | Compresses and decompresses the named stream and returns byte equality. |
| `validate()`, `serialize()`, `CompressionSolver.deserialize(json)` | Checks records, versions, cache freshness, and byte buffers. Serialization writes the default codec and raw stream bytes; caches rebuild lazily. |

Unknown stream ids throw `RangeError`; unknown codecs throw `TypeError`. Compressed caches are keyed
by codec and sorted option entries, so repeated calls with the same effective options are `O(1)`
after the first compression. Replacing a stream bumps its version and clears its cache.

## Solver performance

`n` input bytes, `σ = 256`, `w` window size, `c` chain bound, `L` match length, `s` dictionary
phrases.

| Operation | Time | Notes |
|-----------|------|-------|
| `bwtEncode` / `bwtDecode` | O(n) / O(n) | SA-IS on doubled text; LF-mapping walk |
| Move-to-front encode/decode | O(n · σ) worst, near O(n) in practice | Part 1 `ArrayList` positions and moves |
| Static Huffman compress / decompress | O(n + σ log σ) / O(n) | Length-limited code build, bit-packed stream |
| Adaptive Huffman | O(n · σ log σ) | Part 13 rebuilds the model per symbol |
| LZ77 hash | O(n · c) worst | Hash-chain walk bounded by `maxChainLength` |
| LZ77 suffix | O(n) build + match scans | Part 23 suffix array and LCP array |
| LZ78 / LZW | O(n) trie walks, amortized | Part 22 trie phrase lookup; LZW width changes O(log alphabet) times |
| Deflate compress | O(n · c + tokens + σ log σ) | Levels 1..9; level 0 is O(n) stored blocks |
| Deflate decompress | O(output bytes) | Full stored/fixed/dynamic inflater |
| bzip compress / decompress | O(n) BWT + O(n · σ) MTF + Huffman | Per block; blocks split by `blockSize` |
| `CompressionSolver.validate` | O(streams + cached entries) | Checks ids, versions, cache freshness |
| Space | O(n) per stream plus one block / cached compression | Container stores raw named bytes; caches are derived |

## Algorithms

- **Block sorting.** The BWT encoder builds the cyclic rotation order through Part 23 `SuffixArray`
  over the repeated block, maps bytes to code units (`byte + 1`), and reads the preceding byte for
  each sorted start. The decoder reconstructs cumulative symbol starts and the LF permutation; it
  walks from `primaryIndex` backwards to recover the original block. Move-to-front turns clustered
  local repetition into small indices, run-length pairs compress zero runs, and static
  length-limited Huffman (Part 13) codes the pairs within the 20-bit cap.
- **Dictionary coding.** LZ77 hash chains key three-byte prefixes into Part 8 `SeparateChaining` and
  walk older occurrences boundedly; the suffix strategy uses Part 23 suffix order and LCP values to
  find the longest previous match. LZ78 and LZW both use a Part 22 `StandardTrie` over phrase
  strings; LZW's decoder reconstructs every phrase from codes alone and handles the `KwKwK` case.
- **Deflate.** RFC 1951 bit packing is LSB-first for headers and extra bits, MSB-first for Huffman
  codes. The encoder builds canonical literal/length (286), distance (30), and code-length (19)
  tables, run-length encodes the combined code lengths with symbols 16/17/18, and writes one
  dynamic block. The decoder builds canonical tries from transmitted lengths and supports all three
  block types for interoperability with standard inflaters.
- **Bzip container.** Blocks independently run BWT, MTF, RLE, and length-limited Huffman. The stream
  header records block count and each block records its length, primary index, and payload length.

## Validation and benchmarks

- `tests/unit/compression.test.ts` covers BWT against a naive cyclic-rotation reference with
  inverted reconstruction; MTF and RLE round trips including long runs; static and adaptive Huffman
  round trips and option errors; LZ77 hash and suffix strategies plus token serialization and
  malformed input; LZ78/LZW round trips across dictionary boundaries and `maxBits` values; deflate
  self round trips at all levels and interoperability with Node `zlib` inflate/deflate in both
  directions; bzip multi-block round trips; generic codec dispatch and error handling; solver
  caching, mutation invalidation, serialization, and validation.
- `npm run benchmark:compression` (default 40,000 text bytes, 40,000 structured binary bytes, 1,500
  adaptive Huffman bytes) reports compression ratio, encode/decode milliseconds, throughput, and
  round-trip validity for every pipeline and deflate level. Pass text size, binary size, and
  adaptive size as arguments to resize.
- `npm run build` discovers `applications/compression` automatically and emits its subpath build and
  declarations.
