/**
 * Deterministic low-discrepancy subsampling for the derandomized constructions.
 *
 * Items are mapped to points of a small parameter space (chord endpoints of a line crossing a
 * cell, or a dual point of a hyperplane), ordered along a space-filling curve, and every
 * `m / s`-th item is kept. Taking every second item along a fixed curve order is a halving step
 * whose discrepancy for a range is the number of consecutive pairs the range boundary splits;
 * repeating it is the merge-and-reduce scheme, and because runs of consecutive curve positions
 * are compact regions the error stays proportional to the boundary length at the sample's own
 * resolution. No random numbers are involved: equal inputs always give equal samples.
 */

const GRID_BITS = 16;
const GRID = 1 << GRID_BITS;

function clampUnit(value: number): number {
  if (!(value > 0)) {
    return 0;
  }
  return value >= 1 ? GRID - 1 : Math.floor(value * GRID);
}

/** Hilbert-curve index of a point of `[0, 1)²` on a `2^16 × 2^16` grid. */
export function hilbertIndex(u: number, v: number): number {
  let x = clampUnit(u);
  let y = clampUnit(v);
  let d = 0;
  for (let s = GRID >>> 1; s > 0; s >>>= 1) {
    const rx = (x & s) > 0 ? 1 : 0;
    const ry = (y & s) > 0 ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        x = s - 1 - x;
        y = s - 1 - y;
      }
      const temporary = x;
      x = y;
      y = temporary;
    }
  }
  return d >>> 0;
}

/** Morton (Z-order) index of a point of `[0, 1)³` on a `2^10` grid per axis. */
export function mortonIndex3(u: number, v: number, w: number): number {
  const spread = (value: number): number => {
    let x = Math.min(1023, Math.max(0, Math.floor((value > 0 ? value : 0) * 1024))) >>> 0;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    return x >>> 0;
  };
  return (spread(u) | (spread(v) << 1) | (spread(w) << 2)) >>> 0;
}

/**
 * Stable LSD radix sort of positions `0 .. keys.length - 1` by 32-bit key (two 16-bit passes),
 * linear in the number of keys for keys of fixed width. Ties keep their input order.
 */
export function radixOrder(keys: Uint32Array): Uint32Array {
  const count = keys.length;
  let order = new Uint32Array(count);
  for (let index = 0; index < count; index++) {
    order[index] = index;
  }
  if (count < 64) {
    return order.sort((a, b) => keys[a] - keys[b] || a - b);
  }
  let buffer = new Uint32Array(count);
  const histogram = new Uint32Array(1 << 16);
  for (const shift of [0, 16]) {
    histogram.fill(0);
    for (let index = 0; index < count; index++) {
      histogram[(keys[order[index]] >>> shift) & 0xffff]++;
    }
    let total = 0;
    for (let bucket = 0; bucket < histogram.length; bucket++) {
      const value = histogram[bucket];
      histogram[bucket] = total;
      total += value;
    }
    for (let index = 0; index < count; index++) {
      const item = order[index];
      buffer[histogram[(keys[item] >>> shift) & 0xffff]++] = item;
    }
    const temporary = order;
    order = buffer;
    buffer = temporary;
  }
  return order;
}

/**
 * Keeps `size` of `items`, evenly spaced (centred) along the order of `keys` (parallel to
 * `items`). Returns the kept items in curve order.
 */
export function systematicSample(items: readonly number[], keys: Uint32Array, size: number): number[] {
  const count = items.length;
  if (size >= count) {
    return [...items];
  }
  const order = radixOrder(keys);
  const sample: number[] = [];
  for (let position = 0; position < size; position++) {
    sample.push(items[order[Math.floor(((position + 0.5) * count) / size)]]);
  }
  return sample;
}
