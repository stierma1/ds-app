import { assertInteger } from "../../core/index.ts";
import { EliasFanoSequence } from "../../succinct/index.ts";
import type { Posting, PostingListOptions } from "./types.ts";

function writeVarint(target: number[], value: number): void {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) {
    throw new RangeError("variable-byte value must be an unsigned 32-bit integer");
  }
  let remaining = value;
  while (remaining >= 0x80) {
    target.push((remaining & 0x7f) | 0x80);
    remaining = Math.floor(remaining / 0x80);
  }
  target.push(remaining);
}

function readVarint(
  bytes: Uint8Array,
  cursor: { offset: number },
): number {
  let value = 0;
  let multiplier = 1;
  let count = 0;
  while (true) {
    if (cursor.offset >= bytes.length) {
      throw new RangeError("truncated variable-byte integer");
    }
    const byte = bytes[cursor.offset++] as number;
    value += (byte & 0x7f) * multiplier;
    count++;
    if ((byte & 0x80) === 0) {
      break;
    }
    if (count >= 5) {
      throw new RangeError("variable-byte integer is too long");
    }
    multiplier *= 0x80;
  }
  return value;
}

interface PostingBlock {
  readonly firstDoc: number;
  readonly lastDoc: number;
  readonly docs: EliasFanoSequence;
  readonly freqBytes: Uint8Array;
  readonly posBytes: Uint8Array;
  freqCache: Uint32Array | null;
  posOffsetsCache: Uint32Array | null;
  posValuesCache: Uint32Array | null;
}

function decodeFrequencies(block: PostingBlock): Uint32Array {
  if (block.freqCache !== null) {
    return block.freqCache;
  }
  const length = block.docs.length;
  const frequencies = new Uint32Array(length);
  const cursor = { offset: 0 };
  for (let index = 0; index < length; index++) {
    frequencies[index] = readVarint(block.freqBytes, cursor);
  }
  if (cursor.offset !== block.freqBytes.length) {
    throw new RangeError("trailing bytes in posting frequencies");
  }
  block.freqCache = frequencies;
  return frequencies;
}

function decodePositions(block: PostingBlock): {
  offsets: Uint32Array;
  values: Uint32Array;
} {
  if (block.posOffsetsCache !== null && block.posValuesCache !== null) {
    return { offsets: block.posOffsetsCache, values: block.posValuesCache };
  }
  const frequencies = decodeFrequencies(block);
  const length = block.docs.length;
  const offsets = new Uint32Array(length + 1);
  let total = 0;
  for (let index = 0; index < length; index++) {
    offsets[index] = total;
    total += frequencies[index] as number;
  }
  offsets[length] = total;
  const values = new Uint32Array(total);
  const cursor = { offset: 0 };
  let position = 0;
  for (let index = 0; index < length; index++) {
    const count = frequencies[index] as number;
    let previous = 0;
    for (let occurrence = 0; occurrence < count; occurrence++) {
      const delta = readVarint(block.posBytes, cursor);
      const value = occurrence === 0 ? delta : previous + delta;
      values[position++] = value;
      previous = value;
    }
  }
  if (cursor.offset !== block.posBytes.length) {
    throw new RangeError("trailing bytes in posting positions");
  }
  block.posOffsetsCache = offsets;
  block.posValuesCache = values;
  return { offsets, values };
}

function validateEntry(
  entry: Posting,
  index: number,
): { doc: number; frequency: number; positions: number[] | undefined } {
  if (entry === null || typeof entry !== "object") {
    throw new TypeError(`entries[${index}] must be a posting object`);
  }
  const doc = entry.doc;
  if (!Number.isInteger(doc) || doc < 0) {
    throw new RangeError(`entries[${index}].doc must be a non-negative integer`);
  }
  const frequency = entry.frequency;
  if (!Number.isInteger(frequency) || frequency < 1) {
    throw new RangeError(
      `entries[${index}].frequency must be a positive integer`,
    );
  }
  let positions: number[] | undefined;
  if (entry.positions !== undefined) {
    if (!Array.isArray(entry.positions)) {
      throw new TypeError(`entries[${index}].positions must be an array`);
    }
    positions = new Array<number>(entry.positions.length);
    let previous = -1;
    for (let position = 0; position < entry.positions.length; position++) {
      const value = entry.positions[position] as number;
      if (!Number.isInteger(value) || value <= previous) {
        throw new RangeError(
          `entries[${index}].positions must be strictly increasing integers`,
        );
      }
      positions[position] = value;
      previous = value;
    }
  }
  return { doc, frequency, positions };
}

/**
 * Compressed posting list for one vocabulary term.
 *
 * Documents are stored as strictly increasing internal ids in fixed-size blocks. Within each block
 * the document ids are offsets from the block's first document and are encoded as a Part 26
 * `EliasFanoSequence`; term frequencies and (optionally) token positions are stored alongside as
 * variable-byte integers, with positions gap-encoded. `lowerBound` and `nextGEQ` binary-search
 * blocks and then use the Elias-Fano lower bound within one block, so a seek costs
 * `O(log(number of blocks) + log(span / blockSize))`.
 *
 * Posting lists are immutable values: {@link withEntry} and {@link withoutDoc} return updated
 * lists. Cached decoded frequencies and positions are built lazily on first access and are not
 * part of the encoded size reported by {@link bitSize}.
 */
export class PostingList implements Iterable<Posting> {
  private readonly _blocks: readonly PostingBlock[];
  private readonly _length: number;
  private readonly _positional: boolean;
  private readonly _blockSize: number;
  private readonly _bitSize: number;

  private constructor(
    blocks: PostingBlock[],
    length: number,
    positional: boolean,
    blockSize: number,
  ) {
    this._blocks = blocks;
    this._length = length;
    this._positional = positional;
    this._blockSize = blockSize;
    let bitSize = 0;
    for (const block of blocks) {
      bitSize += block.docs.bitSize + block.freqBytes.length * 8 +
        block.posBytes.length * 8;
    }
    this._bitSize = bitSize;
  }

  private static empty(
    positional: boolean,
    blockSize: number,
  ): PostingList {
    return new PostingList([], 0, positional, blockSize);
  }

  /**
   * O(P log P): validates, sorts by document id, and encodes postings into blocks.
   * Duplicate document ids throw `RangeError`; malformed frequencies or positions throw.
   */
  static fromEntries(
    entries: Iterable<Posting>,
    options: PostingListOptions = {},
  ): PostingList {
    if (
      options === null || typeof options !== "object" || Array.isArray(options)
    ) {
      throw new TypeError("PostingList options must be an object");
    }
    const blockSize = options.blockSize ?? 128;
    if (!Number.isInteger(blockSize) || blockSize < 1) {
      throw new RangeError("blockSize must be a positive integer");
    }
    if (options.positions !== undefined && typeof options.positions !== "boolean") {
      throw new TypeError("positions must be a boolean");
    }
    const validated: Array<{
      doc: number;
      frequency: number;
      positions: number[] | undefined;
    }> = [];
    let index = 0;
    for (const entry of entries) {
      validated.push(validateEntry(entry, index));
      index++;
    }
    validated.sort((left, right) => left.doc - right.doc);
    for (let position = 1; position < validated.length; position++) {
      if (
        (validated[position] as { doc: number }).doc ===
          (validated[position - 1] as { doc: number }).doc
      ) {
        throw new RangeError("posting list contains duplicate document ids");
      }
    }
    const hasAnyPositions = validated.some((entry) =>
      entry.positions !== undefined
    );
    const hasAllPositions = validated.every((entry) =>
      entry.positions !== undefined
    );
    let positional: boolean;
    if (options.positions !== undefined) {
      positional = options.positions;
    } else {
      if (hasAnyPositions && !hasAllPositions) {
        throw new TypeError("either every posting has positions or none does");
      }
      positional = validated.length === 0 ? true : hasAllPositions;
    }
    if (positional) {
      for (let position = 0; position < validated.length; position++) {
        const entry = validated[position] as {
          frequency: number;
          positions: number[] | undefined;
        };
        if (entry.positions === undefined) {
          throw new TypeError("positions are required for a positional posting list");
        }
        if (entry.positions.length !== entry.frequency) {
          throw new RangeError(
            "a posting's position count must equal its frequency",
          );
        }
      }
    }
    if (validated.length === 0) {
      return PostingList.empty(positional, blockSize);
    }
    const blocks: PostingBlock[] = [];
    for (
      let start = 0;
      start < validated.length;
      start += blockSize
    ) {
      const end = Math.min(start + blockSize, validated.length);
      const firstDoc = (validated[start] as { doc: number }).doc;
      const lastDoc = (validated[end - 1] as { doc: number }).doc;
      const offsets = new Array<number>(end - start);
      const frequencyBytes: number[] = [];
      const positionBytes: number[] = [];
      for (let offset = 0; offset < end - start; offset++) {
        const entry = validated[start + offset] as {
          doc: number;
          frequency: number;
          positions: number[] | undefined;
        };
        offsets[offset] = entry.doc - firstDoc;
        writeVarint(frequencyBytes, entry.frequency);
        if (positional) {
          const positions = entry.positions as number[];
          let previous = 0;
          for (
            let occurrence = 0;
            occurrence < positions.length;
            occurrence++
          ) {
            const value = positions[occurrence] as number;
            writeVarint(
              positionBytes,
              occurrence === 0 ? value : value - previous,
            );
            previous = value;
          }
        }
      }
      const lastOffset = offsets[offsets.length - 1] as number;
      const docs = EliasFanoSequence.fromSequence(offsets, lastOffset + 1);
      blocks.push({
        firstDoc,
        lastDoc,
        docs,
        freqBytes: Uint8Array.from(frequencyBytes),
        posBytes: Uint8Array.from(positionBytes),
        freqCache: null,
        posOffsetsCache: null,
        posValuesCache: null,
      });
    }
    return new PostingList(blocks, validated.length, positional, blockSize);
  }

  /** O(1): number of postings. */
  get length(): number {
    return this._length;
  }

  /** O(1): alias for {@link length}. */
  get size(): number {
    return this._length;
  }

  /** O(1): whether positions are encoded. */
  get positional(): boolean {
    return this._positional;
  }

  /** O(1): encoded bits of the document ids, frequencies, and positions. */
  get bitSize(): number {
    return this._bitSize;
  }

  /** O(1): encoded bits per posting. */
  get bitsPerPosting(): number {
    return this._length === 0 ? 0 : this._bitSize / this._length;
  }

  /** O(1): blocks in the encoded list. */
  get blockCount(): number {
    return this._blocks.length;
  }

  /** O(1): documents per full block. */
  get blockSize(): number {
    return this._blockSize;
  }

  /** O(1): true when the list has no postings. */
  isEmpty(): boolean {
    return this._length === 0;
  }

  /** O(1): document id at ordinal `index`; throws outside `[0, length)`. */
  docAt(index: number): number {
    assertInteger(index);
    if (index < 0 || index >= this._length) {
      throw new RangeError("posting index is out of range");
    }
    const blockIndex = Math.floor(index / this._blockSize);
    const local = index - blockIndex * this._blockSize;
    const block = this._blocks[blockIndex] as PostingBlock;
    return block.firstDoc + block.docs.get(local);
  }

  /** O(1) plus lazy block decode: term frequency at ordinal `index`. */
  frequencyAt(index: number): number {
    assertInteger(index);
    if (index < 0 || index >= this._length) {
      throw new RangeError("posting index is out of range");
    }
    const blockIndex = Math.floor(index / this._blockSize);
    const local = index - blockIndex * this._blockSize;
    const block = this._blocks[blockIndex] as PostingBlock;
    return decodeFrequencies(block)[local] as number;
  }

  /** O(positions) after lazy block decode: a fresh positions array, empty when not positional. */
  positionsAt(index: number): number[] {
    assertInteger(index);
    if (index < 0 || index >= this._length) {
      throw new RangeError("posting index is out of range");
    }
    if (!this._positional) {
      return [];
    }
    const blockIndex = Math.floor(index / this._blockSize);
    const local = index - blockIndex * this._blockSize;
    const block = this._blocks[blockIndex] as PostingBlock;
    const { offsets, values } = decodePositions(block);
    const start = offsets[local] as number;
    const end = offsets[local + 1] as number;
    return Array.from(values.subarray(start, end));
  }

  /** O(1): the posting at ordinal `index`, or `undefined` when out of range. */
  get(index: number): Posting | undefined {
    assertInteger(index);
    if (index < 0 || index >= this._length) {
      return undefined;
    }
    const doc = this.docAt(index);
    const frequency = this.frequencyAt(index);
    if (!this._positional) {
      return { doc, frequency };
    }
    return { doc, frequency, positions: this.positionsAt(index) };
  }

  /** O(1): the `k`-th document id, or `undefined` past the end. */
  select(k: number): number | undefined {
    assertInteger(k, "k");
    if (k < 0) {
      throw new RangeError("k must not be negative");
    }
    if (k >= this._length) {
      return undefined;
    }
    return this.docAt(k);
  }

  /**
   * O(log(blocks) + log(span / blockSize)): ordinal of the first posting whose document id is
   * at least `doc`; returns `length` when there is none.
   */
  lowerBound(doc: number): number {
    assertInteger(doc, "doc");
    if (this._length === 0) {
      return 0;
    }
    if (doc <= (this._blocks[0] as PostingBlock).firstDoc) {
      return 0;
    }
    let low = 0;
    let high = this._blocks.length - 1;
    while (low < high) {
      const middle = (low + high) >>> 1;
      const block = this._blocks[middle] as PostingBlock;
      if (block.lastDoc < doc) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    const blockIndex = low;
    const block = this._blocks[blockIndex] as PostingBlock;
    if (doc <= block.firstDoc) {
      return blockIndex * this._blockSize;
    }
    if (doc > block.lastDoc) {
      return this._length;
    }
    const local = block.docs.lowerBound(doc - block.firstDoc);
    return blockIndex * this._blockSize + Math.min(local, block.docs.length);
  }

  /** O(log(blocks) + log(span / blockSize)): first document id at least `doc`, or `undefined`. */
  nextGEQ(doc: number): number | undefined {
    const index = this.lowerBound(doc);
    return index >= this._length ? undefined : this.docAt(index);
  }

  /** O(log(blocks) + log(span / blockSize)): first posting whose id is at least `doc`. */
  nextPostingGEQ(doc: number): Posting | undefined {
    const index = this.lowerBound(doc);
    return index >= this._length ? undefined : this.get(index);
  }

  /** O(length): a fresh array of postings. */
  toArray(): Posting[] {
    const postings = new Array<Posting>(this._length);
    for (let index = 0; index < this._length; index++) {
      postings[index] = this.get(index) as Posting;
    }
    return postings;
  }

  /** O(length): snapshot iterator over postings in document order. */
  [Symbol.iterator](): IterableIterator<Posting> {
    let index = 0;
    const list = this;
    const iterator: IterableIterator<Posting> = {
      next(): IteratorResult<Posting> {
        if (index >= list._length) {
          return { done: true, value: undefined };
        }
        return { done: false, value: list.get(index++) as Posting };
      },
      [Symbol.iterator]() {
        return iterator;
      },
    };
    return iterator;
  }

  /** O(length): returns a new list with `entry` inserted; duplicate document ids throw. */
  withEntry(entry: Posting): PostingList {
    return PostingList.fromEntries([...this.toArray(), entry], {
      positions: this._positional,
      blockSize: this._blockSize,
    });
  }

  /** O(length): returns a new list without `doc`, or this list when `doc` is absent. */
  withoutDoc(doc: number): PostingList {
    assertInteger(doc, "doc");
    const index = this.lowerBound(doc);
    if (index >= this._length || this.docAt(index) !== doc) {
      return this;
    }
    const entries = this.toArray();
    entries.splice(index, 1);
    return PostingList.fromEntries(entries, {
      positions: this._positional,
      blockSize: this._blockSize,
    });
  }

  /** O(length): verifies block structure, Elias-Fano encoding, and decoded values. */
  validate(): true | string {
    if (!Number.isInteger(this._blockSize) || this._blockSize < 1) {
      return "posting block size is invalid";
    }
    const expectedBlocks = Math.ceil(this._length / this._blockSize);
    if (this._blocks.length !== expectedBlocks) {
      return "posting block count does not match length";
    }
    let count = 0;
    let previousLastDoc = -1;
    let encodedBits = 0;
    for (let blockIndex = 0; blockIndex < this._blocks.length; blockIndex++) {
      const block = this._blocks[blockIndex] as PostingBlock;
      const expectedLength = Math.min(
        this._blockSize,
        this._length - blockIndex * this._blockSize,
      );
      if (block.docs.length !== expectedLength) {
        return `block ${blockIndex} has the wrong posting count`;
      }
      const status = block.docs.validate();
      if (status !== true) {
        return `block ${blockIndex} documents: ${status}`;
      }
      if (block.docs.get(0) !== 0) {
        return `block ${blockIndex} does not start at offset 0`;
      }
      if (!Number.isInteger(block.firstDoc) || block.firstDoc <= previousLastDoc) {
        return `block ${blockIndex} first document is out of order`;
      }
      for (let local = 1; local < expectedLength; local++) {
        if (block.docs.get(local) <= block.docs.get(local - 1)) {
          return `block ${blockIndex} document offsets are not strictly increasing`;
        }
      }
      const lastOffset = block.docs.get(expectedLength - 1);
      if (block.lastDoc !== block.firstDoc + lastOffset) {
        return `block ${blockIndex} last document is stale`;
      }
      if (block.lastDoc > 0xffff_ffff) {
        return `block ${blockIndex} document id exceeds the encoding range`;
      }
      let frequencies: Uint32Array;
      try {
        frequencies = decodeFrequencies(block);
      } catch (error) {
        return `block ${blockIndex} frequencies: ${
          error instanceof Error ? error.message : String(error)
        }`;
      }
      if (frequencies.length !== expectedLength) {
        return `block ${blockIndex} frequency count does not match its documents`;
      }
      for (let local = 0; local < expectedLength; local++) {
        if ((frequencies[local] as number) < 1) {
          return `block ${blockIndex} posting ${local} has a non-positive frequency`;
        }
      }
      if (this._positional) {
        let decoded: { offsets: Uint32Array; values: Uint32Array };
        try {
          decoded = decodePositions(block);
        } catch (error) {
          return `block ${blockIndex} positions: ${
            error instanceof Error ? error.message : String(error)
          }`;
        }
        const { offsets, values } = decoded;
        if (offsets.length !== expectedLength + 1) {
          return `block ${blockIndex} position offsets have the wrong length`;
        }
        for (let local = 0; local < expectedLength; local++) {
          const start = offsets[local] as number;
          const end = offsets[local + 1] as number;
          if (end - start !== (frequencies[local] as number)) {
            return `block ${blockIndex} posting ${local} positions do not match its frequency`;
          }
          for (let position = start; position < end; position++) {
            if (
              position > start &&
              (values[position] as number) <= (values[position - 1] as number)
            ) {
              return `block ${blockIndex} posting ${local} positions are not strictly increasing`;
            }
          }
        }
      } else if (block.posBytes.length !== 0) {
        return `block ${blockIndex} stores positions on a non-positional list`;
      }
      encodedBits += block.docs.bitSize + block.freqBytes.length * 8 +
        block.posBytes.length * 8;
      previousLastDoc = block.lastDoc;
      count += expectedLength;
    }
    if (count !== this._length) {
      return `posting count ${count} does not match length ${this._length}`;
    }
    if (encodedBits !== this._bitSize) {
      return "encoded bit size is stale";
    }
    return true;
  }
}
