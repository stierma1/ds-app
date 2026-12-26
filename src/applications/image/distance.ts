import type { DistanceMetric, DistanceTransformOptions } from "./types.ts";

const INF = Number.POSITIVE_INFINITY;

interface ResolvedDistanceOptions {
  readonly metric: DistanceMetric;
  readonly target: "set" | "unset";
  readonly normalize: boolean;
}

function readDistanceOptions(
  options: DistanceTransformOptions | undefined,
): ResolvedDistanceOptions {
  if (options === undefined) {
    return { metric: "euclidean", target: "set", normalize: true };
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("distance transform options must be an object");
  }
  const metric = options.metric ?? "euclidean";
  if (
    metric !== "euclidean" &&
    metric !== "chamfer34" &&
    metric !== "chamfer57" &&
    metric !== "chamfer5711" &&
    metric !== "manhattan" &&
    metric !== "chessboard"
  ) {
    throw new TypeError(`unknown distance metric ${String(metric)}`);
  }
  const target = options.target ?? "set";
  if (target !== "set" && target !== "unset") {
    throw new TypeError("distance target must be set or unset");
  }
  const normalize = options.normalize ?? true;
  if (typeof normalize !== "boolean") {
    throw new TypeError("normalize must be a boolean");
  }
  return { metric, target, normalize };
}

/**
 * O(n) lower envelope of parabolas `f[p] + (x - p)^2` at integer positions `x` over the finite
 * entries of `f`; positions not reached by any parabola stay Infinity. When no entry is finite the
 * result is all Infinity.
 */
function dt1dFinite(
  f: Float64Array,
  n: number,
  d: Float64Array,
  v: Int32Array,
  z: Float64Array,
): void {
  d.fill(INF, 0, n);
  let k = -1;
  for (let q = 0; q < n; q++) {
    const fq = f[q] as number;
    if (!Number.isFinite(fq)) {
      continue;
    }
    let s = -INF;
    while (k >= 0) {
      const p = v[k] as number;
      s = ((fq + q * q) - ((f[p] as number) + p * p)) / (2 * (q - p));
      if (s <= (z[k] as number)) {
        k--;
      } else {
        break;
      }
    }
    k++;
    v[k] = q;
    z[k] = k === 0 ? -INF : s;
    z[k + 1] = INF;
  }
  if (k < 0) {
    return;
  }
  let pointer = 0;
  for (let q = 0; q < n; q++) {
    while ((z[pointer + 1] as number) < q) {
      pointer++;
    }
    const p = v[pointer] as number;
    const delta = q - p;
    d[q] = delta * delta + (f[p] as number);
  }
}

/** O(W·H): exact separable squared Euclidean distance transform of the feature mask. */
function euclideanTransform(
  width: number,
  height: number,
  feature: Uint8Array,
): Float64Array {
  const total = width * height;
  const horizontal = new Float64Array(total);
  const maxLength = Math.max(width, height);
  const f = new Float64Array(maxLength);
  const d = new Float64Array(maxLength);
  const v = new Int32Array(maxLength);
  const z = new Float64Array(maxLength + 1);

  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      f[x] = feature[rowOffset + x] === 1 ? 0 : INF;
    }
    dt1dFinite(f, width, d, v, z);
    for (let x = 0; x < width; x++) {
      horizontal[rowOffset + x] = d[x] as number;
    }
  }

  const squared = new Float64Array(total);
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      f[y] = horizontal[y * width + x] as number;
    }
    dt1dFinite(f, height, d, v, z);
    for (let y = 0; y < height; y++) {
      squared[y * width + x] = d[y] as number;
    }
  }

  const result = new Float64Array(total);
  for (let index = 0; index < total; index++) {
    const value = squared[index] as number;
    result[index] = Number.isFinite(value) ? Math.sqrt(value) : INF;
  }
  return result;
}

interface ChamferMask {
  readonly orth: number;
  readonly diag: number;
  readonly knight: number;
  readonly divisor: number;
}

function chamferMask(metric: DistanceMetric): ChamferMask {
  switch (metric) {
    case "chamfer34":
      return { orth: 3, diag: 4, knight: 0, divisor: 3 };
    case "chamfer57":
    case "chamfer5711":
      return { orth: 5, diag: 7, knight: 11, divisor: 5 };
    case "manhattan":
      return { orth: 1, diag: 2, knight: 0, divisor: 1 };
    case "chessboard":
      return { orth: 1, diag: 1, knight: 0, divisor: 1 };
    default:
      return { orth: 1, diag: 1, knight: 0, divisor: 1 };
  }
}

/** O(W·H): two-pass chamfer/weighted distance transform with the given mask. */
function chamferTransform(
  width: number,
  height: number,
  feature: Uint8Array,
  mask: ChamferMask,
  normalize: boolean,
): Float64Array {
  const total = width * height;
  const dist = new Float64Array(total);
  for (let index = 0; index < total; index++) {
    dist[index] = feature[index] === 1 ? 0 : INF;
  }
  const { orth, diag, knight } = mask;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const index = row + x;
      let best = dist[index] as number;
      if (x > 0) {
        const candidate = (dist[index - 1] as number) + orth;
        if (candidate < best) best = candidate;
      }
      if (y > 0) {
        const up = index - width;
        let candidate = (dist[up] as number) + orth;
        if (candidate < best) best = candidate;
        if (x > 0) {
          candidate = (dist[up - 1] as number) + diag;
          if (candidate < best) best = candidate;
        }
        if (x + 1 < width) {
          candidate = (dist[up + 1] as number) + diag;
          if (candidate < best) best = candidate;
        }
        if (knight > 0) {
          if (x > 1) {
            candidate = (dist[up - 2] as number) + knight;
            if (candidate < best) best = candidate;
          }
          if (x + 2 < width) {
            candidate = (dist[up + 2] as number) + knight;
            if (candidate < best) best = candidate;
          }
        }
      }
      if (knight > 0 && y > 1) {
        const up2 = index - 2 * width;
        if (x > 0) {
          const candidate = (dist[up2 - 1] as number) + knight;
          if (candidate < best) best = candidate;
        }
        if (x + 1 < width) {
          const candidate = (dist[up2 + 1] as number) + knight;
          if (candidate < best) best = candidate;
        }
      }
      dist[index] = best;
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    const row = y * width;
    for (let x = width - 1; x >= 0; x--) {
      const index = row + x;
      let best = dist[index] as number;
      if (x + 1 < width) {
        const candidate = (dist[index + 1] as number) + orth;
        if (candidate < best) best = candidate;
      }
      if (y + 1 < height) {
        const down = index + width;
        let candidate = (dist[down] as number) + orth;
        if (candidate < best) best = candidate;
        if (x + 1 < width) {
          candidate = (dist[down + 1] as number) + diag;
          if (candidate < best) best = candidate;
        }
        if (x > 0) {
          candidate = (dist[down - 1] as number) + diag;
          if (candidate < best) best = candidate;
        }
        if (knight > 0) {
          if (x + 2 < width) {
            candidate = (dist[down + 2] as number) + knight;
            if (candidate < best) best = candidate;
          }
          if (x > 1) {
            candidate = (dist[down - 2] as number) + knight;
            if (candidate < best) best = candidate;
          }
        }
      }
      if (knight > 0 && y + 2 < height) {
        const down2 = index + 2 * width;
        if (x + 1 < width) {
          const candidate = (dist[down2 + 1] as number) + knight;
          if (candidate < best) best = candidate;
        }
        if (x > 0) {
          const candidate = (dist[down2 - 1] as number) + knight;
          if (candidate < best) best = candidate;
        }
      }
      dist[index] = best;
    }
  }
  if (normalize && mask.divisor !== 1) {
    const divisor = mask.divisor;
    for (let index = 0; index < total; index++) {
      const value = dist[index] as number;
      if (Number.isFinite(value)) {
        dist[index] = value / divisor;
      }
    }
  }
  return dist;
}

/** O(W·H): flat distance transform of a binary grid. */
export function distanceTransformBits(
  width: number,
  height: number,
  bits: Uint8Array,
  options?: DistanceTransformOptions,
): Float64Array {
  const resolved = readDistanceOptions(options);
  const total = width * height;
  const feature = new Uint8Array(total);
  const wantSet = resolved.target === "set";
  for (let index = 0; index < total; index++) {
    feature[index] = (bits[index] === 1) === wantSet ? 1 : 0;
  }
  if (resolved.metric === "euclidean") {
    return euclideanTransform(width, height, feature);
  }
  return chamferTransform(
    width,
    height,
    feature,
    chamferMask(resolved.metric),
    resolved.normalize,
  );
}
