import { SuffixArray } from "../../suffix/index.ts";
import { bytesToText, normalizeBytes } from "./bytes.ts";
import type { BurrowsWheelerResult, BytesInput } from "./types.ts";

export function bwtEncode(input: BytesInput): BurrowsWheelerResult {
  const bytes = normalizeBytes(input);
  const length = bytes.length;
  if (length === 0) {
    return { last: new Uint8Array(0), primaryIndex: 0 };
  }
  const text = bytesToText(bytes);
  const suffix = new SuffixArray(text + text, { alphabet: "unicode" });
  const suffixArray = suffix.suffixArray();
  const starts: number[] = [];
  for (let row = 0; row < suffixArray.length; row++) {
    const start = suffixArray[row] as number;
    if (start < length) {
      starts.push(start);
    }
  }
  if (starts.length !== length) {
    throw new RangeError("failed to construct the cyclic suffix order");
  }
  const last = new Uint8Array(length);
  let primaryIndex = 0;
  for (let row = 0; row < length; row++) {
    const start = starts[row] as number;
    if (start === 0) {
      primaryIndex = row;
    }
    last[row] = bytes[(start + length - 1) % length] as number;
  }
  return { last, primaryIndex };
}

export function bwtDecode(
  lastInput: BytesInput,
  primaryIndex: number,
): Uint8Array {
  const last = normalizeBytes(lastInput, "last");
  const length = last.length;
  if (!Number.isInteger(primaryIndex)) {
    throw new TypeError("primaryIndex must be an integer");
  }
  if (length === 0) {
    if (primaryIndex !== 0) {
      throw new RangeError("primaryIndex must be 0 for an empty BWT");
    }
    return new Uint8Array(0);
  }
  if (primaryIndex < 0 || primaryIndex >= length) {
    throw new RangeError("primaryIndex is out of range");
  }
  const counts = new Uint32Array(256);
  for (let index = 0; index < length; index++) {
    counts[last[index] as number]++;
  }
  const starts = new Uint32Array(256);
  let total = 0;
  for (let symbol = 0; symbol < 256; symbol++) {
    starts[symbol] = total;
    total += counts[symbol] as number;
  }
  const seen = new Uint32Array(256);
  const lf = new Uint32Array(length);
  for (let row = 0; row < length; row++) {
    const symbol = last[row] as number;
    lf[row] = (starts[symbol] as number) + (seen[symbol] as number);
    seen[symbol]++;
  }
  const output = new Uint8Array(length);
  let row = primaryIndex;
  for (let index = length - 1; index >= 0; index--) {
    const symbol = last[row] as number;
    output[index] = symbol;
    row = lf[row] as number;
  }
  return output;
}

export const burrowsWheelerTransform = bwtEncode;
export const inverseBurrowsWheelerTransform = bwtDecode;
