/** Number of one bits in a 32-bit word. */
export function popcount32(value: number): number {
  let word = value >>> 0;
  word = word - ((word >>> 1) & 0x5555_5555);
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}

/** Low `count` bits set; `count` in `[0, 32]`. */
export function maskForBits(count: number): number {
  if (count <= 0) {
    return 0;
  }
  if (count >= 32) {
    return 0xffff_ffff;
  }
  return (0xffff_ffff >>> (32 - count)) >>> 0;
}

/** Index of the `k`-th set bit (0-based) of a nonzero word, or -1 when absent. */
export function selectBitInWord(word: number, k: number): number {
  let remaining = word >>> 0;
  for (let index = 0; index <= k; index++) {
    if (remaining === 0) {
      return -1;
    }
    const lowest = remaining & -remaining;
    if (index === k) {
      return 31 - Math.clz32(lowest);
    }
    remaining = (remaining & (remaining - 1)) >>> 0;
  }
  return -1;
}
