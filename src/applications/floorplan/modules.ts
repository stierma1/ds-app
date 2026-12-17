import type {
  FloorplanModule,
  FloorplanModuleInput,
  FloorplanShape,
} from "./types.ts";

/** Default soft-module aspect-ratio candidates: portrait, square, and landscape. */
export const DEFAULT_SOFT_ASPECT_RATIOS: readonly number[] = [0.5, 1, 2];

function isPositiveFinite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function readId(value: unknown, name: string): string {
  if (typeof value !== "string" || value.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
  return value;
}

function readDimension(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function readShape(shape: FloorplanShape, name: string): FloorplanShape {
  if (shape === null || typeof shape !== "object" || Array.isArray(shape)) {
    throw new TypeError(`${name} must be an object with w and h`);
  }
  const w = readDimension(shape.w, `${name}.w`);
  const h = readDimension(shape.h, `${name}.h`);
  return { w, h };
}

function readAspectRatios(
  ratios: readonly number[] | undefined,
): readonly number[] {
  if (ratios === undefined) {
    return DEFAULT_SOFT_ASPECT_RATIOS;
  }
  if (
    ratios === null ||
    typeof ratios !== "object" ||
    typeof (ratios as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError("softAspectRatios must be an iterable of numbers");
  }
  const result: number[] = [];
  for (const ratio of ratios) {
    if (!isPositiveFinite(ratio)) {
      throw new RangeError("softAspectRatios values must be positive finite numbers");
    }
    result.push(ratio);
  }
  if (result.length === 0) {
    throw new RangeError("softAspectRatios must contain at least one ratio");
  }
  return result;
}

/**
 * O(k log k) for k shape options: sorts by width and removes dominated points. The returned curve
 * has strictly increasing widths and strictly decreasing heights, which is the invariant both
 * slicing shape-curve merges rely on for their linear scans.
 */
export function normalizeShapeCurve(
  shapes: readonly FloorplanShape[],
): FloorplanShape[] {
  if (shapes.length === 0) {
    throw new RangeError("a module must have at least one shape");
  }
  const sorted = shapes
    .map((shape, index) => readShape(shape, `shapes[${index}]`))
    .sort((a, b) => a.w - b.w || a.h - b.h);
  const frontier: FloorplanShape[] = [];
  let bestHeight = Number.POSITIVE_INFINITY;
  for (const point of sorted) {
    if (point.h < bestHeight) {
      frontier.push(point);
      bestHeight = point.h;
    }
  }
  return frontier;
}

/** O(n k log k): validates ids/dimensions and builds Pareto shape curves for every module. */
export function normalizeModules(
  modules: readonly FloorplanModuleInput[],
  softAspectRatios?: readonly number[],
): FloorplanModule[] {
  if (
    modules === null ||
    typeof modules !== "object" ||
    typeof (modules as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError("modules must be an iterable of module inputs");
  }
  const ratios = readAspectRatios(softAspectRatios);
  const result: FloorplanModule[] = [];
  const seen = new Set<string>();
  let index = 0;
  for (const input of modules) {
    if (input === null || typeof input !== "object" || Array.isArray(input)) {
      throw new TypeError(`modules[${index}] must be an object`);
    }
    const id = readId(input.id, `modules[${index}].id`);
    if (seen.has(id)) {
      throw new RangeError(`duplicate module id ${id}`);
    }
    seen.add(id);
    const w = readDimension(input.w, `module ${id} width`);
    const h = readDimension(input.h, `module ${id} height`);
    if (input.rotatable !== undefined && typeof input.rotatable !== "boolean") {
      throw new TypeError(`module ${id} rotatable must be a boolean`);
    }
    if (input.soft !== undefined && typeof input.soft !== "boolean") {
      throw new TypeError(`module ${id} soft must be a boolean`);
    }
    const hasExplicitShapes = input.shapes !== undefined;
    if (hasExplicitShapes) {
      if (
        input.shapes === null ||
        typeof input.shapes !== "object" ||
        typeof (input.shapes as { [Symbol.iterator]?: unknown })[
          Symbol.iterator
        ] !== "function"
      ) {
        throw new TypeError(`module ${id} shapes must be an iterable of shapes`);
      }
      if (input.shapes.length === 0) {
        throw new RangeError(`module ${id} shapes must not be empty`);
      }
    }
    const soft = input.soft ?? (hasExplicitShapes && input.shapes!.length > 1);
    let rawShapes: readonly FloorplanShape[];
    if (hasExplicitShapes) {
      rawShapes = input.shapes!;
    } else if (soft) {
      const area = w * h;
      rawShapes = ratios.map((ratio) => ({
        w: Math.sqrt(area * ratio),
        h: Math.sqrt(area / ratio),
      }));
    } else {
      rawShapes = [{ w, h }];
    }
    const shapes = normalizeShapeCurve(rawShapes);
    result.push({
      id,
      w,
      h,
      soft,
      rotatable: input.rotatable ?? false,
      shapes,
    });
    index++;
  }
  return result;
}

/** O(k): horizontal cut (stacked top/bottom): width is max, height adds. */
export function mergeShapeCurvesHorizontal(
  top: readonly FloorplanShape[],
  bottom: readonly FloorplanShape[],
): FloorplanShape[] {
  if (top.length === 0 || bottom.length === 0) {
    throw new RangeError("cannot merge an empty shape curve");
  }
  const merged: FloorplanShape[] = [];
  let ia = 0;
  let ib = 0;
  let pa = -1;
  let pb = -1;
  while (ia < top.length || ib < bottom.length) {
    const wa = ia < top.length ? top[ia].w : Number.POSITIVE_INFINITY;
    const wb = ib < bottom.length ? bottom[ib].w : Number.POSITIVE_INFINITY;
    const width = Math.min(wa, wb);
    while (ia < top.length && top[ia].w <= width) {
      pa = ia;
      ia++;
    }
    while (ib < bottom.length && bottom[ib].w <= width) {
      pb = ib;
      ib++;
    }
    if (pa >= 0 && pb >= 0) {
      merged.push({
        w: width,
        h: top[pa].h + bottom[pb].h,
      });
    }
  }
  return normalizeShapeCurve(merged);
}

/** O(k): vertical cut (side by side): width adds, height is max. */
export function mergeShapeCurvesVertical(
  left: readonly FloorplanShape[],
  right: readonly FloorplanShape[],
): FloorplanShape[] {
  if (left.length === 0 || right.length === 0) {
    throw new RangeError("cannot merge an empty shape curve");
  }
  const merged: FloorplanShape[] = [];
  let ia = 0;
  let ib = 0;
  let qa = 0;
  let qb = 0;
  while (ia < left.length || ib < right.length) {
    const ha = ia < left.length ? left[ia].h : Number.NEGATIVE_INFINITY;
    const hb = ib < right.length ? right[ib].h : Number.NEGATIVE_INFINITY;
    const height = Math.max(ha, hb);
    if (ha === height) {
      ia++;
    }
    if (hb === height) {
      ib++;
    }
    while (qa < left.length && left[qa].h > height) {
      qa++;
    }
    while (qb < right.length && right[qb].h > height) {
      qb++;
    }
    if (qa < left.length && qb < right.length) {
      merged.push({
        w: left[qa].w + right[qb].w,
        h: height,
      });
    }
  }
  return normalizeShapeCurve(merged);
}

/** O(k): returns the shape chosen for non-slicing decoders: smallest area, then most square. */
export function pickModuleShape(module: FloorplanModule): FloorplanShape {
  let best = module.shapes[0];
  let bestArea = best.w * best.h;
  let bestAspect = Math.abs(best.w - best.h);
  for (let index = 1; index < module.shapes.length; index++) {
    const candidate = module.shapes[index];
    const area = candidate.w * candidate.h;
    const aspect = Math.abs(candidate.w - candidate.h);
    if (area < bestArea || (area === bestArea && aspect < bestAspect)) {
      best = candidate;
      bestArea = area;
      bestAspect = aspect;
    }
  }
  return best;
}

/** O(k): swaps width and height in every shape option. */
export function rotateShapes(
  shapes: readonly FloorplanShape[],
): FloorplanShape[] {
  return shapes.map((shape) => ({ w: shape.h, h: shape.w }));
}

/** O(n): normalized modules keyed by id. */
export function modulesById(
  modules: readonly FloorplanModuleInput[],
): Map<string, FloorplanModuleInput> {
  const map = new Map<string, FloorplanModuleInput>();
  for (const module of modules) {
    if (map.has(module.id)) {
      throw new RangeError(`duplicate module id ${module.id}`);
    }
    map.set(module.id, module);
  }
  return map;
}

/** O(n): validates that a token sequence is a permutation of the supplied module ids. */
export function assertPermutationOfModules(
  sequence: readonly string[],
  moduleIds: readonly string[],
  name: string,
): void {
  if (sequence.length !== moduleIds.length) {
    throw new RangeError(
      `${name} has ${sequence.length} entries but ${moduleIds.length} modules exist`,
    );
  }
  const seen = new Set<string>();
  for (const id of sequence) {
    if (typeof id !== "string") {
      throw new TypeError(`${name} entries must be module ids`);
    }
    if (seen.has(id)) {
      throw new RangeError(`${name} repeats module id ${id}`);
    }
    seen.add(id);
  }
  for (const id of moduleIds) {
    if (!seen.has(id)) {
      throw new RangeError(`${name} is missing module id ${id}`);
    }
  }
}
