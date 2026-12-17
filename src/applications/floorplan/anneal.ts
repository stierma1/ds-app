import { resolveRandomSource } from "../../core/index.ts";
import type { RandomSource } from "../../core/index.ts";
import { evaluatePacking } from "./cost.ts";
import type {
  AnnealOptions,
  AnnealResult,
  DecodedPacking,
  FloorplanCostFunction,
  FloorplanCostOptions,
  FloorplanEvaluation,
  FloorplanNetInput,
  FloorplanRepresentation,
  FloorplanRepresentationKind,
  FloorplanModuleInput,
  RepresentationUndo,
} from "./types.ts";

/** Internal hooks that let the solver share the annealing loop with rotation support. */
export interface AnnealHooks<R extends FloorplanRepresentation> {
  decode(representation: R): DecodedPacking;
  move?(representation: R, rng: RandomSource): RepresentationUndo | null;
  rotatableIds?: readonly string[];
  toggleRotation?: (id: string) => void;
  rotationSnapshot?: () => readonly string[];
}

function readNonNegativeFinite(
  value: unknown,
  name: string,
  fallback: number,
): number {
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

function readIterations(value: unknown): number {
  if (value === undefined) {
    return 10_000;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError("iterations must be an integer");
  }
  if (value < 0) {
    throw new RangeError("iterations must be non-negative");
  }
  return value;
}

function readRotationProbability(value: unknown): number {
  if (value === undefined) {
    return 0.05;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("rotationProbability must be a finite number");
  }
  if (value < 0 || value > 1) {
    throw new RangeError("rotationProbability must be in [0, 1]");
  }
  return value;
}

function readCoolingRate(value: unknown): number | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("coolingRate must be a finite number");
  }
  if (value <= 0) {
    throw new RangeError("coolingRate must be positive");
  }
  return value;
}

/**
 * Shared simulated-annealing loop. Each proposed move is applied in place and undone in O(1) (or
 * O(n) for a slicing normalization/removal, which annealing never uses) when rejected, so the only
 * per-iteration allocations are the decoded coordinates and the metric record: O(n log n) per
 * move for sequence pairs, O(n k) for slicing trees, and O(n) for corner block lists. Best-state
 * copies happen only on strict improvements and cost O(n).
 */
export function runAnneal<R extends FloorplanRepresentation>(
  initial: R,
  options: AnnealOptions,
  hooks: AnnealHooks<R>,
): AnnealResult<R> {
  const iterations = readIterations(options.iterations);
  const rotationProbability = readRotationProbability(
    options.rotationProbability,
  );
  const source = resolveRandomSource(options.rng);
  const nets: readonly FloorplanNetInput[] = options.nets ?? [];
  const costOptions: FloorplanCostOptions = options.costOptions ?? {};
  const costFunction: FloorplanCostFunction | undefined = options.cost;
  const rotatableIds = hooks.rotatableIds ?? [];

  const evaluate = (
    packing: DecodedPacking,
  ): FloorplanEvaluation =>
    evaluatePacking(packing, nets, costOptions, costFunction);

  const current = initial.clone() as R;
  const startPacking = hooks.decode(current);
  const startEvaluation = evaluate(startPacking);
  let currentCost = startEvaluation.cost;
  const initialCost = currentCost;

  let bestRepresentation: R = current.clone() as R;
  let bestPacking = startPacking;
  let bestEvaluation = startEvaluation;
  let bestCost = currentCost;
  let bestRotations: readonly string[] = hooks.rotationSnapshot?.() ?? [];
  const initialTemperature = readNonNegativeFinite(
    options.initialTemperature,
    "initialTemperature",
    Math.max(1, Math.abs(initialCost) * 0.1),
  );
  const finalTemperatureTarget = readNonNegativeFinite(
    options.finalTemperature,
    "finalTemperature",
    Math.max(1e-6, initialTemperature * 1e-3),
  );
  const coolingRate =
    readCoolingRate(options.coolingRate) ??
    (iterations > 0 && initialTemperature > 0
      ? Math.pow(
          finalTemperatureTarget / initialTemperature,
          1 / iterations,
        )
      : 1);
  let temperature = initialTemperature;
  let accepted = 0;
  let improvements = 0;

  for (let iteration = 0; iteration < iterations; iteration++) {
    let undo: RepresentationUndo | null = null;
    if (
      rotatableIds.length > 0 &&
      hooks.toggleRotation !== undefined &&
      source.next() < rotationProbability
    ) {
      const id = rotatableIds[Math.floor(source.next() * rotatableIds.length)];
      hooks.toggleRotation(id);
      undo = (): void => {
        hooks.toggleRotation?.(id);
      };
    } else {
      undo = hooks.move
        ? hooks.move(current, source)
        : current.move(source);
    }
    if (undo === null) {
      temperature *= coolingRate;
      continue;
    }
    let nextPacking: DecodedPacking;
    let nextEvaluation: FloorplanEvaluation;
    try {
      nextPacking = hooks.decode(current);
      nextEvaluation = evaluate(nextPacking);
    } catch (error) {
      undo();
      throw error;
    }
    const nextCost = nextEvaluation.cost;
    const delta = nextCost - currentCost;
    const accept =
      delta <= 0 ||
      (temperature > 0 &&
        source.next() < Math.exp(-delta / temperature));
    if (accept) {
      currentCost = nextCost;
      accepted++;
      if (nextCost < bestCost) {
        bestCost = nextCost;
        bestRepresentation = current.clone() as R;
        bestPacking = nextPacking;
        bestEvaluation = nextEvaluation;
        bestRotations = hooks.rotationSnapshot?.() ?? [];
        improvements++;
      }
    } else {
      undo();
    }
    temperature *= coolingRate;
  }

  return {
    representation: bestRepresentation,
    packing: bestPacking,
    evaluation: bestEvaluation,
    cost: bestCost,
    initialCost,
    iterations,
    accepted,
    improvements,
    finalTemperature: temperature,
    rotations: [...bestRotations],
  };
}

/**
 * Standalone simulated annealing over any floorplan representation. The input representation is
 * not mutated; the returned `representation` is the best clone found. Each iteration proposes one
 * neighborhood move, decodes the candidate packing, and applies a Metropolis accept/reject rule
 * under a geometric cooling schedule.
 *
 * Total work is `iterations * decodeCost`: O(iterations * n log n) for a sequence pair (O(n log
 * log n) with the default vEB decoder), O(iterations * n k) for a slicing tree, and
 * O(iterations * n) for a corner block list. Space is O(n) working state plus one O(n) best copy.
 */
export function anneal<R extends FloorplanRepresentation>(
  representation: R,
  options: AnnealOptions = {},
): AnnealResult<R> {
  const modules: readonly FloorplanModuleInput[] | undefined = options.modules;
  return runAnneal(representation, options, {
    decode: (rep) =>
      modules !== undefined ? rep.decode(modules) : rep.decode(),
  });
}

/** Descriptive alias exported from the module barrel for documentation examples. */
export type { FloorplanRepresentationKind };
