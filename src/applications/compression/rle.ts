import { ByteWriter, normalizeBytes } from "./bytes.ts";
import type { BytesInput } from "./types.ts";

export function runLengthEncode(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const writer = new ByteWriter();
  let index = 0;
  while (index < bytes.length) {
    const value = bytes[index] as number;
    let run = 1;
    while (index + run < bytes.length && bytes[index + run] === value && run < 255) {
      run++;
    }
    writer.writeByte(value);
    writer.writeByte(run);
    index += run;
  }
  return writer.finish();
}

export function runLengthDecode(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  if (bytes.length % 2 !== 0) {
    throw new RangeError("run-length data must contain value/count pairs");
  }
  let total = 0;
  for (let index = 0; index < bytes.length; index += 2) {
    const count = bytes[index + 1] as number;
    if (count < 1) {
      throw new RangeError("run-length count must be at least 1");
    }
    total += count;
    if (!Number.isSafeInteger(total)) {
      throw new RangeError("run-length decoded size exceeds the safe integer range");
    }
  }
  const output = new Uint8Array(total);
  let offset = 0;
  for (let index = 0; index < bytes.length; index += 2) {
    const value = bytes[index] as number;
    const count = bytes[index + 1] as number;
    output.fill(value, offset, offset + count);
    offset += count;
  }
  return output;
}

export const rleEncode = runLengthEncode;
export const rleDecode = runLengthDecode;
