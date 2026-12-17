import type {
  DecodedPacking,
  FloorplanCostFunction,
  FloorplanCostOptions,
  FloorplanEvaluation,
  FloorplanMetrics,
  FloorplanModuleInput,
  FloorplanNetInput,
  FloorplanPlacement,
} from "./types.ts";

/** Resolved built-in cost weights after defaults and validation. */
export interface ResolvedCostOptions {
  readonly areaWeight: number;
  readonly wirelengthWeight: number;
  readonly aspectWeight: number;
  readonly targetAspectRatio: number;
  readonly perimeterWeight: number;
}

function readWeight(value: unknown, name: string, fallback: number): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

/** O(1): applies defaults (area only) and rejects invalid weights or target aspect ratio. */
export function resolveCostOptions(
  options: FloorplanCostOptions = {},
): ResolvedCostOptions {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("cost options must be an object");
  }
  const target = options.targetAspectRatio ?? 1;
  if (typeof target !== "number" || !Number.isFinite(target)) {
    throw new TypeError("targetAspectRatio must be a finite number");
  }
  if (target <= 0) {
    throw new RangeError("targetAspectRatio must be positive");
  }
  return {
    areaWeight: readWeight(options.areaWeight, "areaWeight", 1),
    wirelengthWeight: readWeight(
      options.wirelengthWeight,
      "wirelengthWeight",
      0,
    ),
    aspectWeight: readWeight(options.aspectWeight, "aspectWeight", 0),
    targetAspectRatio: target,
    perimeterWeight: readWeight(options.perimeterWeight, "perimeterWeight", 0),
  };
}

/**
 * O(n + pins): half-perimeter wirelength over module centers. Each net contributes
 * `weight * ((maxX - minX) + (maxY - minY))` over the centers of its pins. A missing pin id
 * throws `RangeError`, which catches stale netlists early instead of silently under-counting.
 */
export function computeHpwl(
  packing: DecodedPacking,
  nets: readonly FloorplanNetInput[] = [],
): number {
  if (nets.length === 0) {
    return 0;
  }
  const centers = new Map<string, { x: number; y: number }>();
  for (const placement of packing.positions) {
    centers.set(placement.id, {
      x: placement.x + placement.w / 2,
      y: placement.y + placement.h / 2,
    });
  }
  let total = 0;
  for (let netIndex = 0; netIndex < nets.length; netIndex++) {
    const net = nets[netIndex];
    if (net === null || typeof net !== "object" || Array.isArray(net)) {
      throw new TypeError(`nets[${netIndex}] must be an object`);
    }
    if (!Array.isArray(net.pins)) {
      throw new TypeError(`nets[${netIndex}].pins must be an array`);
    }
    const weight = net.weight ?? 1;
    if (typeof weight !== "number" || !Number.isFinite(weight) || weight <= 0) {
      throw new RangeError(`nets[${netIndex}].weight must be positive and finite`);
    }
    if (net.pins.length === 0) {
      throw new RangeError(`nets[${netIndex}] must contain at least one pin`);
    }
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const pin of net.pins) {
      const center = centers.get(pin);
      if (center === undefined) {
        throw new RangeError(
          `net ${net.id ?? netIndex} references unknown module ${String(pin)}`,
        );
      }
      if (center.x < minX) minX = center.x;
      if (center.x > maxX) maxX = center.x;
      if (center.y < minY) minY = center.y;
      if (center.y > maxY) maxY = center.y;
    }
    total += weight * (maxX - minX + (maxY - minY));
  }
  return total;
}

/**
 * O(n^2) for a brute overlap check (used by `validate`, not by decoders): verifies placement
 * dimensions, unique ids, bounding-box agreement, and pairwise non-overlap with a small tolerance.
 */
export function validatePacking(
  packing: DecodedPacking,
  modules?: readonly FloorplanModuleInput[],
  tolerance = 1e-7,
): true | string {
  if (packing === null || typeof packing !== "object") {
    return "packing must be an object";
  }
  if (
    typeof packing.width !== "number" ||
    !Number.isFinite(packing.width) ||
    packing.width < 0
  ) {
    return "packing width must be a finite non-negative number";
  }
  if (
    typeof packing.height !== "number" ||
    !Number.isFinite(packing.height) ||
    packing.height < 0
  ) {
    return "packing height must be a finite non-negative number";
  }
  if (
    typeof packing.area !== "number" ||
    !Number.isFinite(packing.area) ||
    Math.abs(packing.area - packing.width * packing.height) > tolerance
  ) {
    return "packing area does not match width * height";
  }
  if (!Array.isArray(packing.positions)) {
    return "packing positions must be an array";
  }
  const positions = packing.positions as readonly FloorplanPlacement[];
  const seen = new Set<string>();
  let maxX = 0;
  let maxY = 0;
  for (let index = 0; index < positions.length; index++) {
    const placement = positions[index];
    if (
      placement === null ||
      typeof placement !== "object" ||
      typeof placement.id !== "string"
    ) {
      return `positions[${index}] is malformed`;
    }
    if (seen.has(placement.id)) {
      return `positions[${index}] repeats module ${placement.id}`;
    }
    seen.add(placement.id);
    for (const [key, value] of [
      ["x", placement.x],
      ["y", placement.y],
      ["w", placement.w],
      ["h", placement.h],
    ] as const) {
      if (typeof value !== "number" || !Number.isFinite(value)) {
        return `module ${placement.id} ${key} must be finite`;
      }
    }
    if (placement.w <= 0 || placement.h <= 0) {
      return `module ${placement.id} must have positive dimensions`;
    }
    if (placement.x < -tolerance || placement.y < -tolerance) {
      return `module ${placement.id} has a negative coordinate`;
    }
    maxX = Math.max(maxX, placement.x + placement.w);
    maxY = Math.max(maxY, placement.y + placement.h);
  }
  if (positions.length === 0) {
    if (packing.width !== 0 || packing.height !== 0) {
      return "empty packing must have zero width and height";
    }
  } else {
    if (Math.abs(maxX - packing.width) > tolerance) {
      return `packing width ${packing.width} does not match content extent ${maxX}`;
    }
    if (Math.abs(maxY - packing.height) > tolerance) {
      return `packing height ${packing.height} does not match content extent ${maxY}`;
    }
  }
  if (modules !== undefined) {
    if (modules.length !== positions.length) {
      return `packing has ${positions.length} positions for ${modules.length} modules`;
    }
    for (const module of modules) {
      if (!seen.has(module.id)) {
        return `packing is missing module ${module.id}`;
      }
    }
  }
  for (let i = 0; i < positions.length; i++) {
    const a = positions[i];
    for (let j = i + 1; j < positions.length; j++) {
      const b = positions[j];
      const overlapX =
        Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
      const overlapY =
        Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
      if (overlapX > tolerance && overlapY > tolerance) {
        return `modules ${a.id} and ${b.id} overlap`;
      }
    }
  }
  return true;
}

/**
 * O(n + pins): computes the full metric record for a packing. The built-in cost is
 * `areaWeight * area + wirelengthWeight * hpwl + aspectWeight * |width/height - target| +
 * perimeterWeight * perimeter`; a custom `costFunction` replaces that scalar after the metrics
 * are assembled.
 */
export function evaluatePacking(
  packing: DecodedPacking,
  nets: readonly FloorplanNetInput[] = [],
  costOptions: FloorplanCostOptions = {},
  costFunction?: FloorplanCostFunction,
): FloorplanEvaluation {
  const resolved = resolveCostOptions(costOptions);
  const hpwl = computeHpwl(packing, nets);
  const aspectRatio =
    packing.height === 0
      ? packing.width === 0
        ? 1
        : Number.POSITIVE_INFINITY
      : packing.width / packing.height;
  const aspectPenalty = Math.abs(aspectRatio - resolved.targetAspectRatio);
  const perimeter = 2 * (packing.width + packing.height);
  const metrics: FloorplanMetrics = {
    width: packing.width,
    height: packing.height,
    area: packing.area,
    positions: packing.positions,
    hpwl,
    aspectRatio,
    aspectPenalty,
    perimeter,
  };
  let cost: number;
  if (costFunction !== undefined) {
    if (typeof costFunction !== "function") {
      throw new TypeError("costFunction must be a function");
    }
    cost = costFunction(metrics);
    if (typeof cost !== "number" || !Number.isFinite(cost)) {
      throw new TypeError("costFunction must return a finite number");
    }
  } else {
    cost =
      resolved.areaWeight * metrics.area +
      resolved.wirelengthWeight * metrics.hpwl +
      resolved.aspectWeight * metrics.aspectPenalty +
      resolved.perimeterWeight * metrics.perimeter;
  }
  return { ...metrics, cost };
}
