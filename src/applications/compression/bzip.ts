import { bwtDecode, bwtEncode } from "./bwt.ts";
import {
  ByteReader,
  ByteWriter,
  concatBytes,
  normalizeBytes,
  readIntegerOption,
  readOptions,
} from "./bytes.ts";
import { huffmanCompress, huffmanDecompress } from "./huffman-stage.ts";
import { moveToFrontDecode, moveToFrontEncode } from "./mtf.ts";
import { runLengthDecode, runLengthEncode } from "./rle.ts";
import type { BzipOptions, BytesInput } from "./types.ts";

const BZIP_MAGIC = [0x44, 0x53, 0x42, 0x5a];
const BZIP_VERSION = 1;

export function bzipCompress(
  input: BytesInput,
  options?: BzipOptions,
): Uint8Array {
  const raw = readOptions(options, "bzip options");
  const blockSize = readIntegerOption(
    raw.blockSize,
    "blockSize",
    900000,
    1,
    1 << 30,
  );
  const huffmanMaxLength = readIntegerOption(
    raw.huffmanMaxLength,
    "huffmanMaxLength",
    20,
    1,
    30,
  );
  const bytes = normalizeBytes(input);
  const blockCount = bytes.length === 0
    ? 0
    : Math.ceil(bytes.length / blockSize);
  const writer = new ByteWriter();
  for (const value of BZIP_MAGIC) {
    writer.writeByte(value);
  }
  writer.writeByte(BZIP_VERSION);
  writer.writeVarint(blockCount);
  for (let blockIndex = 0; blockIndex < blockCount; blockIndex++) {
    const start = blockIndex * blockSize;
    const end = Math.min(bytes.length, start + blockSize);
    const block = bytes.slice(start, end);
    const transform = bwtEncode(block);
    const mtf = moveToFrontEncode(transform.last);
    const rle = runLengthEncode(mtf);
    const payload = huffmanCompress(rle, { maxLength: huffmanMaxLength });
    writer.writeVarint(block.length);
    writer.writeVarint(transform.primaryIndex);
    writer.writeVarint(payload.length);
    writer.writeBytes(payload);
  }
  return writer.finish();
}

export function bzipDecompress(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const reader = new ByteReader(bytes);
  for (const value of BZIP_MAGIC) {
    if (reader.readByte() !== value) {
      throw new RangeError("invalid bzip stream");
    }
  }
  const version = reader.readByte();
  if (version !== BZIP_VERSION) {
    throw new RangeError(`unsupported bzip stream version ${version}`);
  }
  const blockCount = reader.readVarint();
  const chunks: Uint8Array[] = [];
  for (let blockIndex = 0; blockIndex < blockCount; blockIndex++) {
    const blockLength = reader.readVarint();
    if (blockLength < 1) {
      throw new RangeError("bzip block length must be positive");
    }
    const primaryIndex = reader.readVarint();
    const payloadLength = reader.readVarint();
    const payload = reader.readBytes(payloadLength);
    const rle = huffmanDecompress(payload);
    const mtf = runLengthDecode(rle);
    const last = moveToFrontDecode(mtf);
    if (last.length !== blockLength) {
      throw new RangeError("bzip block length does not match BWT column");
    }
    const block = bwtDecode(last, primaryIndex);
    if (block.length !== blockLength) {
      throw new RangeError("bzip decoded block has the wrong length");
    }
    chunks.push(block);
  }
  if (reader.remaining !== 0) {
    throw new RangeError("trailing data after bzip stream");
  }
  return chunks.length === 0 ? new Uint8Array(0) : concatBytes(...chunks);
}
