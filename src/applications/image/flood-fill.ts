import { ArrayQueue, ArrayStack } from "../../lists/index.ts";
import { readBit, readConnectivity, requireInteger } from "./helpers.ts";
import type { Bit, FloodFillOptions } from "./types.ts";

export interface FloodFillBitsResult {
  readonly bits: Uint8Array;
  readonly imageWidth: number;
  readonly imageHeight: number;
  readonly filled: number;
  readonly spans: number;
  readonly target: Bit;
  readonly value: Bit;
}

/** O(filled pixels + spans): scanline flood fill over a flat 0/1 grid. */
export function floodFillBits(
  width: number,
  height: number,
  bits: Uint8Array,
  seedX: number,
  seedY: number,
  options?: FloodFillOptions,
): FloodFillBitsResult {
  requireInteger(seedX, "x");
  requireInteger(seedY, "y");
  if (seedX < 0 || seedX >= width || seedY < 0 || seedY >= height) {
    throw new RangeError("seed pixel is outside the image");
  }
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("flood fill options must be an object");
    }
  }
  const connectivity = readConnectivity(options?.connectivity, 4);
  const frontier = options?.frontier ?? "stack";
  if (frontier !== "stack" && frontier !== "queue") {
    throw new TypeError("frontier must be stack or queue");
  }
  const data = bits.slice();
  const target = (data[seedY * width + seedX] as number) as Bit;
  const value: Bit = options?.value === undefined
    ? (target === 1 ? 0 : 1)
    : readBit(options.value, "flood fill value");
  if (value === target) {
    return {
      bits: data,
      imageWidth: width,
      imageHeight: height,
      filled: 0,
      spans: 0,
      target,
      value,
    };
  }

  const stack = frontier === "stack" ? new ArrayStack<number>() : null;
  const queue = frontier === "queue" ? new ArrayQueue<number>() : null;
  const push = (index: number): void => {
    if (stack !== null) {
      stack.push(index);
    } else {
      queue!.enqueue(index);
    }
  };
  const pop = (): number => {
    if (stack !== null) {
      return stack.pop() as number;
    }
    return queue!.dequeue() as number;
  };
  const hasWork = (): boolean => {
    if (stack !== null) {
      return !stack.isEmpty();
    }
    return !queue!.isEmpty();
  };

  const expansion = connectivity === 8 ? 1 : 0;
  let filled = 0;
  let spans = 0;
  push(seedY * width + seedX);

  while (hasWork()) {
    const seed = pop();
    if ((data[seed] as number) !== target) {
      continue;
    }
    const row = Math.floor(seed / width);
    const seedColumn = seed - row * width;
    const rowOffset = row * width;
    let left = seedColumn;
    while (left > 0 && (data[rowOffset + left - 1] as number) === target) {
      left--;
    }
    let right = seedColumn;
    while (right + 1 < width && (data[rowOffset + right + 1] as number) === target) {
      right++;
    }
    for (let x = left; x <= right; x++) {
      data[rowOffset + x] = value;
    }
    const runLength = right - left + 1;
    filled += runLength;
    spans++;

    const scanStart = Math.max(0, left - expansion);
    const scanEnd = Math.min(width - 1, right + expansion);
    for (let offset = -1; offset <= 1; offset += 2) {
      const adjacentRow = row + offset;
      if (adjacentRow < 0 || adjacentRow >= height) {
        continue;
      }
      const adjacentOffset = adjacentRow * width;
      let column = scanStart;
      while (column <= scanEnd) {
        while (
          column <= scanEnd &&
          (data[adjacentOffset + column] as number) !== target
        ) {
          column++;
        }
        if (column > scanEnd) {
          break;
        }
        push(adjacentOffset + column);
        while (
          column <= scanEnd &&
          (data[adjacentOffset + column] as number) === target
        ) {
          column++;
        }
      }
    }
  }

  return {
    bits: data,
    imageWidth: width,
    imageHeight: height,
    filled,
    spans,
    target,
    value,
  };
}
