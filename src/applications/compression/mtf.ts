import { ArrayList } from "../../lists/index.ts";
import { normalizeBytes } from "./bytes.ts";
import type { BytesInput } from "./types.ts";

function initialAlphabet(): ArrayList<number> {
  const list = new ArrayList<number>();
  for (let symbol = 0; symbol < 256; symbol++) {
    list.push(symbol);
  }
  return list;
}

export function moveToFrontEncode(input: BytesInput): Uint8Array {
  const bytes = normalizeBytes(input);
  const list = initialAlphabet();
  const output = new Uint8Array(bytes.length);
  for (let index = 0; index < bytes.length; index++) {
    const symbol = bytes[index] as number;
    const position = list.indexOf(symbol);
    output[index] = position;
    list.remove(position);
    list.unshift(symbol);
  }
  return output;
}

export function moveToFrontDecode(input: BytesInput): Uint8Array {
  const indices = normalizeBytes(input);
  const list = initialAlphabet();
  const output = new Uint8Array(indices.length);
  for (let index = 0; index < indices.length; index++) {
    const position = indices[index] as number;
    if (position > 255) {
      throw new RangeError("move-to-front index must be in 0..255");
    }
    const symbol = list.get(position);
    if (symbol === undefined) {
      throw new RangeError("move-to-front index is out of range");
    }
    output[index] = symbol;
    list.remove(position);
    list.unshift(symbol);
  }
  return output;
}

export const mtfEncode = moveToFrontEncode;
export const mtfDecode = moveToFrontDecode;
