import { BitSet } from "../../sets/index.ts";
import { readKernel } from "./helpers.ts";
import type { MorphologyKernel } from "./types.ts";

function rowToBitSet(
  bits: Uint8Array,
  width: number,
  row: number,
): BitSet {
  const set = new BitSet(width);
  const offset = row * width;
  for (let x = 0; x < width; x++) {
    if (bits[offset + x] === 1) {
      set.add(x);
    }
  }
  return set;
}

function allOnes(width: number): BitSet {
  const set = new BitSet(width);
  for (let x = 0; x < width; x++) {
    set.add(x);
  }
  return set;
}

function invalidHorizontalMask(width: number, dx: number): BitSet {
  const mask = new BitSet(width);
  if (dx > 0) {
    const end = Math.min(dx, width);
    for (let x = 0; x < end; x++) {
      mask.add(x);
    }
  } else if (dx < 0) {
    const start = Math.max(0, width + dx);
    for (let x = start; x < width; x++) {
      mask.add(x);
    }
  }
  return mask;
}

/** O(W·H·(w + h) / 32): rectangular erosion or dilation over bit-packed rows. */
export function morphologyBits(
  width: number,
  height: number,
  bits: Uint8Array,
  kernel: MorphologyKernel,
  operation: "erode" | "dilate",
): Uint8Array {
  const resolved = readKernel(kernel);
  const { w, h, anchorX, anchorY, border } = resolved;
  const minDx = -anchorX;
  const maxDx = w - 1 - anchorX;
  const minDy = -anchorY;
  const maxDy = h - 1 - anchorY;
  const ones = allOnes(width);
  const erode = operation === "erode";

  const invalidMasks = new Map<number, BitSet>();
  for (let dx = minDx; dx <= maxDx; dx++) {
    if (dx !== 0) {
      invalidMasks.set(dx, invalidHorizontalMask(width, dx));
    }
  }
  const shiftedRow = (row: BitSet, dx: number): BitSet => {
    let shifted = row;
    if (dx > 0) {
      shifted = row.shiftLeft(dx);
    } else if (dx < 0) {
      shifted = row.shiftRight(-dx);
    }
    if (border === 1 && dx !== 0) {
      shifted = shifted.union(invalidMasks.get(dx) as BitSet);
    }
    return shifted;
  };

  const horizontal: BitSet[] = new Array<BitSet>(height);
  for (let y = 0; y < height; y++) {
    const row = rowToBitSet(bits, width, y);
    let accumulator = erode ? ones : new BitSet(width);
    for (let dx = minDx; dx <= maxDx; dx++) {
      const candidate = shiftedRow(row, dx);
      if (erode) {
        accumulator = accumulator.intersection(candidate);
        if (accumulator.size === 0) {
          break;
        }
      } else {
        accumulator = accumulator.union(candidate);
        if (accumulator.size === width) {
          break;
        }
      }
    }
    horizontal[y] = accumulator;
  }

  const result = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    let accumulator = erode ? ones : new BitSet(width);
    let stopped = false;
    for (let dy = minDy; dy <= maxDy; dy++) {
      const sourceRow = y - dy;
      if (sourceRow < 0 || sourceRow >= height) {
        if (erode) {
          if (border === 0) {
            accumulator = new BitSet(width);
            stopped = true;
            break;
          }
        } else if (border === 1) {
          accumulator = ones;
          stopped = true;
          break;
        }
        continue;
      }
      const candidate = horizontal[sourceRow] as BitSet;
      if (erode) {
        accumulator = accumulator.intersection(candidate);
        if (accumulator.size === 0) {
          stopped = true;
          break;
        }
      } else {
        accumulator = accumulator.union(candidate);
        if (accumulator.size === width) {
          stopped = true;
          break;
        }
      }
    }
    if (stopped && accumulator.size === 0) {
      continue;
    }
    const offset = y * width;
    for (const x of accumulator) {
      result[offset + x] = 1;
    }
  }
  return result;
}
