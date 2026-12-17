import type { RandomSource } from "../../core/index.ts";

/** A positive rectangle option for one floorplan module. */
export interface FloorplanShape {
  readonly w: number;
  readonly h: number;
}

/** Raw module description accepted by the solver and decoders. */
export interface FloorplanModuleInput {
  readonly id: string;
  /** Nominal width; used directly for fixed modules and as the nominal area for soft ones. */
  readonly w: number;
  /** Nominal height; used directly for fixed modules and as the nominal area for soft ones. */
  readonly h: number;
  /**
   * Soft modules may take any shape in {@link shapes}; when `true` and `shapes` is omitted the
   * solver derives a shape curve from `w * h` and `softAspectRatios`.
   */
  readonly soft?: boolean;
  /** Explicit allowed shapes. Overrides automatic soft-shape generation. */
  readonly shapes?: readonly FloorplanShape[];
  /** Whether simulated annealing may rotate this module by 90 degrees. */
  readonly rotatable?: boolean;
}

/** Normalized module held by the solver and carried by standalone representations. */
export interface FloorplanModule {
  readonly id: string;
  readonly w: number;
  readonly h: number;
  readonly soft: boolean;
  readonly rotatable: boolean;
  /** Pareto-minimal shape options sorted by increasing width and decreasing height. */
  readonly shapes: readonly FloorplanShape[];
}

/** A hyperedge of the netlist used by the half-perimeter wirelength hook. */
export interface FloorplanNetInput {
  readonly id?: string;
  readonly pins: readonly string[];
  readonly weight?: number;
}

/** Normalized netlist entry. */
export interface FloorplanNet {
  readonly id: string;
  readonly pins: readonly string[];
  readonly weight: number;
}

/** One placed module after decoding a representation. */
export interface FloorplanPlacement {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}

/** Result of decoding a slicing tree, sequence pair, or corner block list. */
export interface DecodedPacking {
  readonly width: number;
  readonly height: number;
  readonly area: number;
  readonly positions: readonly FloorplanPlacement[];
}

/** Packing metrics independent of any particular cost function. */
export interface FloorplanMetrics extends DecodedPacking {
  readonly hpwl: number;
  readonly aspectRatio: number;
  readonly aspectPenalty: number;
  readonly perimeter: number;
}

/** Metrics plus the scalar cost produced by the active cost hook. */
export interface FloorplanEvaluation extends FloorplanMetrics {
  readonly cost: number;
}

/** Weights for the built-in area + wirelength + aspect + perimeter cost hook. */
export interface FloorplanCostOptions {
  areaWeight?: number;
  wirelengthWeight?: number;
  /** Maximum wirelength added by {@link computeHpwl}; pinned modules are outside this model. */
  aspectWeight?: number;
  /** Target width/height ratio used by the aspect penalty; defaults to `1`. */
  targetAspectRatio?: number;
  perimeterWeight?: number;
}

/** Convenience alias matching the metric names in the A5 write-up. */
export type FloorplanCostWeights = FloorplanCostOptions;

/** Custom cost hook. It receives the completed metrics and returns a finite scalar cost. */
export type FloorplanCostFunction = (
  metrics: FloorplanMetrics,
) => number;

/** Supported compact floorplan representations. */
export type FloorplanRepresentationKind =
  | "slicing"
  | "sequence-pair"
  | "corner-block";

/** Undo closure returned by a representation move; applying it restores the prior state. */
export type RepresentationUndo = () => void;

/**
 * Common structural surface implemented by every topological representation. Standalone
 * representations keep their own normalized module snapshot so `decode()` can be called without
 * arguments, while the solver passes its live module list explicitly after rotations.
 */
export interface FloorplanRepresentation {
  readonly kind: FloorplanRepresentationKind;
  setModules(modules: readonly FloorplanModuleInput[]): void;
  clone(): FloorplanRepresentation;
  validate(modules?: readonly FloorplanModuleInput[]): true | string;
  decode(
    modulesOrOptions?: readonly FloorplanModuleInput[] | FloorplanDecodeOptions,
    options?: FloorplanDecodeOptions,
  ): DecodedPacking;
  move(rng?: RandomSource | number): RepresentationUndo | null;
  append(id: string): void;
  remove(id: string): boolean;
  toJSON(): unknown;
}

/** Decoder selection for sequence pairs. */
export type SequencePairDecoder = "veb" | "ordered-map" | "constraint-graph";

/** Common decode options; each representation reads the fields it understands. */
export interface FloorplanDecodeOptions {
  /**
   * `veb` is O(n log log n) after an O(n log log n) frontier build using Part 27's
   * `VanEmdeBoasTree`; `ordered-map` is O(n log n) with Part 9's `RedBlackTree`;
   * `constraint-graph` builds Part 3's horizontal/vertical DAG and is O(n^2), serving as the
   * reference decoder and as the validation oracle for the faster implementations.
   */
  decoder?: SequencePairDecoder;
  /** Shape selector at the slicing root; defaults to minimum area. */
  shapeCost?: (w: number, h: number) => number;
  /** Optional soft-module aspect ratios used when normalizing raw module inputs. */
  softAspectRatios?: readonly number[];
}

/** Options shared by sequence-pair and slicing decoders. */
export type SequencePairDecodeOptions = FloorplanDecodeOptions;

/** Options for slicing-tree shape-curve evaluation. */
export type SlicingDecodeOptions = FloorplanDecodeOptions;

/** Options for corner-block-list decoding. */
export type CornerBlockDecodeOptions = FloorplanDecodeOptions;

/** Result returned by {@link anneal} and by the solver's annealing entry point. */
export interface AnnealResult<R extends FloorplanRepresentation = FloorplanRepresentation> {
  /** Best representation encountered; the solver adopts it as its live state. */
  readonly representation: R;
  /** Packing decoded from the best representation. */
  readonly packing: DecodedPacking;
  /** Full metrics and cost of the best packing. */
  readonly evaluation: FloorplanEvaluation;
  /** Best scalar cost. */
  readonly cost: number;
  /** Cost of the starting state. */
  readonly initialCost: number;
  /** Number of temperature steps actually run. */
  readonly iterations: number;
  /** Number of proposed moves accepted (including neutral moves). */
  readonly accepted: number;
  /** Number of strictly improving states observed. */
  readonly improvements: number;
  /** Final temperature of the geometric schedule. */
  readonly finalTemperature: number;
  /** Module ids rotated in the returned solution (always empty for standalone annealing). */
  readonly rotations: readonly string[];
}

/** Options controlling simulated annealing. */
export interface AnnealOptions {
  /** Number of move proposals; defaults to 10,000. */
  iterations?: number;
  /** Starting temperature; defaults to 10% of the initial cost (at least 1). */
  initialTemperature?: number;
  /** Ending temperature; defaults to `initialTemperature * 1e-3`. */
  finalTemperature?: number;
  /** Per-iteration geometric cooling factor; overrides the endpoints when provided. */
  coolingRate?: number;
  /** Seeded PRNG or raw seed for reproducible moves. */
  rng?: RandomSource | number;
  /** Netlist used for the wirelength metric; defaults to the solver's nets. */
  nets?: readonly FloorplanNetInput[];
  /** Custom cost hook; defaults to the solver's configured cost hook. */
  cost?: FloorplanCostFunction;
  /** Built-in cost weights; defaults to the solver's weights. */
  costOptions?: FloorplanCostOptions;
  /** Probability of proposing a module rotation instead of a topological move; default 0.05. */
  rotationProbability?: number;
  /** Optional module list override, mainly for solver bootstrapping. */
  modules?: readonly FloorplanModuleInput[];
}
