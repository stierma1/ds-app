/**
 * The demo asks one thing of a structure adapter: describe it, build it, expose its
 * public methods, and draw its current state. Everything else — sidebar, routing,
 * forms, formatting, error handling, reset — is shell code that never needs editing
 * when a structure is added.
 *
 * A builder writes ONE structure file plus ONE line in their module's group index.
 */

/** Library phase (README "Roadmap"). The demo covers phases 1-7; phase 7 is the advanced and specialised structures. */
export type Phase = 1 | 2 | 3 | 4 | 5 | 6 | 7;

/** Module ids, one per library subpath export. */
export type ModuleId =
  | "lists"
  | "trees"
  | "graphs"
  | "hash-tables"
  | "sets"
  | "heaps"
  | "leftist-trees"
  | "skew-heaps"
  | "depq"
  | "mwpl-trees"
  | "balanced-trees"
  | "splay-trees"
  | "randomized"
  | "finger-search-trees"
  | "b-trees"
  | "tries"
  | "suffix"
  | "spatial"
  | "pslg"
  | "interval-trees"
  | "quadtrees"
  | "bsp"
  | "r-trees"
  | "approximate"
  | "cache-oblivious"
  | "cuttings"
  | "distance-oracles"
  | "dynamic-graphs"
  | "dynamic-trees"
  | "external-memory"
  | "integer-keys"
  | "kinetic"
  | "online-dictionaries"
  | "persistent"
  | "pq-trees"
  | "spatiotemporal"
  | "string-search"
  | "succinct";

/* -------------------------------------------------------------------------- */
/* Metadata                                                                    */
/* -------------------------------------------------------------------------- */

/** One row of the complexity table. `bound` is display text, e.g. "O(log n)". */
export interface ComplexityNote {
  operation: string;
  bound: string;
  note?: string;
}

export interface StructureMeta {
  /** Stable slug, unique across the whole demo, used in the URL hash. e.g. "array-list". */
  id: string;
  /** Human name, e.g. "ArrayList". */
  name: string;
  module: ModuleId;
  phase: Phase;
  /** Short family label shown as a badge, e.g. "Array-backed list", "Meldable heap". */
  family: string;
  /** 1-2 sentences: what it is. */
  summary: string;
  /**
   * A REAL paragraph (3-6 sentences) on when and why to reach for this structure,
   * including the trade-off against its nearest alternative. Not a rehash of `summary`.
   */
  useCases: string;
  /** Per-operation bounds, rendered as a table when present. */
  complexity?: readonly ComplexityNote[];
  /** Sharp edges, rendered as a warning callout. e.g. "merge() consumes its argument". */
  caveats?: readonly string[];
  /** Free-form tags used by sidebar search. */
  tags?: readonly string[];
  /**
   * What the State panel should try to render.
   * - "auto" (default): show size/isEmpty/toArray/serialize/validate when the instance has them.
   * - "container": same, but suppress the "not a Container" hint.
   * - "index": show size + toArray + serialize only (no isEmpty), e.g. immutable indexes.
   * - "plain": hide the generic Container block (filters, bit sets, code tables, ...).
   */
  state?: "auto" | "container" | "index" | "plain";
}

/* -------------------------------------------------------------------------- */
/* Method parameters                                                           */
/* -------------------------------------------------------------------------- */

/**
 * How the shell turns the text in an input box into an argument.
 *
 * - "string": pass the raw string.
 * - "number" / "integer": parse and validate; NaN/empty is an error.
 * - "boolean": a checkbox.
 * - "json": JSON.parse; invalid JSON is an error (good for arrays/objects).
 * - "value": try JSON.parse, and fall back to the raw string. Use this for generic
 *   element values so `42` becomes a number and `hello` stays a string.
 * - "enum": a <select> over `choices`; the choice's `value` string is passed through
 *   `parse` when provided, otherwise the raw string is passed.
 */
export type ParamKind =
  | "string"
  | "number"
  | "integer"
  | "boolean"
  | "json"
  | "value"
  | "enum";

export interface ParamChoice {
  label: string;
  /** Raw string handed to `parse` (or passed as-is when no parse is supplied). */
  value: string;
}

export interface ParamDescriptor {
  name: string;
  /** Display type, e.g. "number", "T", "(a, b) => number". */
  type: string;
  required: boolean;
  kind?: ParamKind;
  /** Display default, e.g. "0" or "undefined". Does not fill the input. */
  default?: string;
  placeholder?: string;
  description?: string;
  choices?: readonly ParamChoice[];
  /** Overrides the kind's parser. Receives the trimmed raw string. */
  parse?: (raw: string) => unknown;
}

/* -------------------------------------------------------------------------- */
/* Method results                                                              */
/* -------------------------------------------------------------------------- */

/**
 * Formatting hint for the result area. "auto" inspects the value at runtime; the
 * others force a presentation. All of them ultimately render a string plus an
 * optional kind badge, so a wrong hint degrades instead of breaking.
 */
export type ResultKind =
  | "auto"
  | "void"
  | "scalar"
  | "string"
  | "number"
  | "boolean"
  | "list"
  | "map"
  | "set"
  | "entries"
  | "json"
  | "iterator"
  | "this"
  | "custom";

/* -------------------------------------------------------------------------- */
/* Methods                                                                     */
/* -------------------------------------------------------------------------- */

export interface MethodDescriptor<I = unknown> {
  /** Method name as displayed, e.g. "push" or "[Symbol.iterator]()". */
  name: string;
  /** Display signature, e.g. "push(value: T): void". */
  signature: string;
  /** Exactly one sentence. */
  doc: string;
  /** Inputs in call order. Omitted optional inputs arrive as `undefined`. */
  params?: readonly ParamDescriptor[];
  /**
   * Runs the real method. `args` mirrors `params` order; optional inputs that were
   * left blank are `undefined`. Use `arg()` / `optArg()` below to read them.
   */
  invoke: (instance: I, args: readonly unknown[]) => unknown;
  resultKind?: ResultKind;
  /** Full control over the result text. Return a string to override the default. */
  formatResult?: (value: unknown, instance: I) => string;
  /** True when the call mutates the live instance. The shell always re-renders anyway. */
  mutates?: boolean;
  /** True when the return value is a fresh instance of the same structure ("Make live" button). */
  returnsInstance?: boolean;
  /** False for methods that are documented but cannot be driven from the UI (async, callbacks). */
  runnable?: boolean;
  /** Why it is not runnable, or a note shown next to the Run button. */
  note?: string;
}

/** A static/factory method shown in the API reference and runnable when it returns an instance. */
export interface StaticMethodDescriptor {
  name: string;
  signature: string;
  doc: string;
  params?: readonly ParamDescriptor[];
  invoke: (args: readonly unknown[]) => unknown;
  resultKind?: ResultKind;
  formatResult?: (value: unknown) => string;
  /** True when the result should replace the live instance. */
  returnsInstance?: boolean;
}

/* -------------------------------------------------------------------------- */
/* Factory                                                                     */
/* -------------------------------------------------------------------------- */

export interface FactoryContext {
  /** Deterministic seed, stable for a structure id across resets in one session. */
  seed: number;
}

export interface StructureFactory<I> {
  /** Build the initial live instance. Called on selection and on Reset. */
  create(ctx: FactoryContext): I;
  /** Optional in-place reset; default is to call `create()` again. */
  reset?(instance: I, ctx: FactoryContext): void;
  /** One line describing the seeded starting state, shown above the visualization. */
  initialState?: string;
}

/* -------------------------------------------------------------------------- */
/* Visualization                                                               */
/* -------------------------------------------------------------------------- */

/** A label/value pair from `deriveState`, shown in the State panel. */
export interface SnapshotField {
  label: string;
  value: string;
  hint?: string;
}

export interface VizContext {
  seed: number;
  /** Derived state from the same render pass, for captions. */
  snapshot: readonly SnapshotField[];
}

export interface StructureVisualizer<I = unknown> {
  /**
   * Draw the CURRENT state of `instance` into `host`, replacing previous content.
   * Called after every operation, on selection, and on reset. Keep it idempotent.
   */
  render(host: HTMLElement, instance: I, ctx: VizContext): void;
  /** Short view label for the panel header, e.g. "Array strip", "Logical tree view". */
  view?: string;
  /**
   * Honesty note. Use it when the structure exposes no node access and the drawing is
   * reconstructed from `toArray()`/`entries()` — say so explicitly.
   */
  note?: string;
  /** Optional cleanup when navigating away (cancel rAF, drop cached layout). */
  dispose?(host: HTMLElement): void;
}

/* -------------------------------------------------------------------------- */
/* Structure definition and group                                              */
/* -------------------------------------------------------------------------- */

export interface StructureDefinition<I = unknown> {
  meta: StructureMeta;
  factory: StructureFactory<I>;
  /** Every public instance method the UI can drive. */
  methods: readonly MethodDescriptor<I>[];
  /** Static/factory entry points (build/from/deserialize/...). */
  statics?: readonly StaticMethodDescriptor[];
  visualizer: StructureVisualizer<I>;
  /** Extra derived fields for the State panel (height, load factor, bucket count, ...). */
  deriveState?: (instance: I) => readonly SnapshotField[];
}

/**
 * Type-erased definition used by registries. `any` is intentional: each adapter has its
 * own instance type, and the group array must hold all of them. Individual adapters are
 * still fully typed through `defineStructure`.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type AnyStructure = StructureDefinition<any>;

export interface StructureGroup {
  module: ModuleId;
  phase: Phase;
  title: string;
  blurb: string;
  /** Workstream that owns this module's adapters, e.g. "W1". */
  owner: string;
  /** Empty until the owning workstream lands its adapters. */
  structures: readonly AnyStructure[];
}

/* -------------------------------------------------------------------------- */
/* Builder helpers (runtime)                                                   */
/* -------------------------------------------------------------------------- */

/** Identity helper that preserves the instance type for inference and checking. */
export function defineStructure<I>(
  definition: StructureDefinition<I>,
): StructureDefinition<I> {
  return definition;
}

/** Read a required positional argument with a useful error message. */
export function arg<T>(args: readonly unknown[], index: number, name: string): T {
  const value = args[index];
  if (value === undefined) {
    throw new TypeError(`${name} is required`);
  }
  return value as T;
}

/** Read an optional positional argument. */
export function optArg<T>(args: readonly unknown[], index: number): T | undefined {
  const value = args[index];
  return value === undefined ? undefined : (value as T);
}
