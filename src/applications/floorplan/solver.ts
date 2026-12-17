import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  resolveRandomSource,
  serializeRecord,
} from "../../core/index.ts";
import type { RandomSource } from "../../core/index.ts";
import { runAnneal } from "./anneal.ts";
import type { AnnealHooks } from "./anneal.ts";
import { evaluatePacking, computeHpwl, resolveCostOptions } from "./cost.ts";
import type { ResolvedCostOptions } from "./cost.ts";
import { validatePacking } from "./cost.ts";
import { CornerBlockList } from "./corner-block-list.ts";
import type { CornerBlockOrientation } from "./corner-block-list.ts";
import {
  normalizeModules,
  normalizeShapeCurve,
  rotateShapes,
} from "./modules.ts";
import { SequencePair } from "./sequence-pair.ts";
import { PolishExpression } from "./slicing.ts";
import type {
  AnnealOptions,
  AnnealResult,
  DecodedPacking,
  FloorplanCostFunction,
  FloorplanCostOptions,
  FloorplanEvaluation,
  FloorplanModule,
  FloorplanModuleInput,
  FloorplanNet,
  FloorplanNetInput,
  FloorplanRepresentation,
  FloorplanRepresentationKind,
  FloorplanShape,
  SequencePairDecoder,
} from "./types.ts";

/** Construction options for {@link FloorplanSolver}. */
export interface FloorplanSolverOptions {
  /** Initial modules; defaults to an empty floorplan. */
  modules?: Iterable<FloorplanModuleInput>;
  /** Initial netlist used by the wirelength hook. */
  nets?: Iterable<FloorplanNetInput>;
  /** Starting topological representation; defaults to `"sequence-pair"`. */
  representation?: FloorplanRepresentationKind;
  /** Seeded PRNG or raw seed for reproducible moves and annealing. */
  rng?: RandomSource | number;
  /** Aspect-ratio candidates for soft modules without explicit shapes. */
  softAspectRatios?: readonly number[];
  /** Decoder used by the sequence-pair representation; defaults to `"veb"`. */
  decoder?: SequencePairDecoder;
  /** Built-in cost weights; defaults to area only. */
  cost?: FloorplanCostOptions;
  /** Custom scalar cost hook; replaces the built-in weighted sum. */
  costFunction?: FloorplanCostFunction;
}

interface InternalModule {
  readonly id: string;
  readonly w: number;
  readonly h: number;
  readonly soft: boolean;
  readonly rotatable: boolean;
  readonly shapes: readonly FloorplanShape[];
  readonly rotatedShapes: readonly FloorplanShape[];
}

function isKind(value: unknown): value is FloorplanRepresentationKind {
  return value === "slicing" || value === "sequence-pair" || value === "corner-block";
}

function isDecoder(value: unknown): value is SequencePairDecoder {
  return value === "veb" || value === "ordered-map" || value === "constraint-graph";
}

function toIterableArray<T>(value: unknown, name: string): T[] {
  if (
    value === null ||
    typeof value !== "object" ||
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError(`${name} must be an iterable`);
  }
  return Array.from(value as Iterable<T>);
}

function copyShapes(shapes: readonly FloorplanShape[]): FloorplanShape[] {
  return shapes.map((shape) => ({ w: shape.w, h: shape.h }));
}

function toInternalModule(module: FloorplanModule): InternalModule {
  const rotated = normalizeShapeCurve(rotateShapes(module.shapes));
  return {
    id: module.id,
    w: module.w,
    h: module.h,
    soft: module.soft,
    rotatable: module.rotatable,
    shapes: module.shapes.map((shape) => ({ w: shape.w, h: shape.h })),
    rotatedShapes: rotated,
  };
}

function moduleInputFromInternal(
  module: InternalModule,
  rotated: boolean,
): FloorplanModuleInput {
  return {
    id: module.id,
    w: rotated ? module.h : module.w,
    h: rotated ? module.w : module.h,
    soft: module.soft,
    rotatable: module.rotatable,
    shapes: copyShapes(rotated ? module.rotatedShapes : module.shapes),
  };
}

/**
 * Stateful A5 floorplanning solver.
 *
 * The solver owns the module library, netlist, selected topological representation (slicing
 * Polish expression, sequence pair, or corner block list), optional 90-degree module rotations,
 * seeded PRNG stream, and a lazy decode/evaluation cache. It supports incremental module and net
 * edits, one-move perturbations, and a full simulated-annealing run that adopts the best state.
 *
 * Performance summary (`n` modules, `k` shape options per module, `p` netlist pins):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `decode` | O(n log log n) sequence pair (vEB), O(n log n) ordered-map, O(n^2) constraint graph; O(n k) slicing; O(n + B) CBL | Lazy cached until the next topology/rotation/module edit |
 * | `evaluate` / `cost` | O(n + p) after decode | Cached; computes HPWL, aspect penalty, perimeter, scalar cost |
 * | `move` / `rotateModule` | O(1) apply + cache invalidation | Next decode/evaluate pays the table cost above |
 * | `anneal` | `iterations * decodeCost` + O(n + p) evaluation | O(n) best-state copies only on strict improvements |
 * | `addModule` / `removeModule` | O(n + decodeCost of next call) | Representation append/remove plus module snapshot refresh |
 * | `setModules` / `setRepresentation` | O(n k + decodeCost) | Rebuilds a fresh initial representation |
 * | `setNets` / `addNet` / `removeNet` | O(n + pins) validation, O(1) eval-cache invalidation | Does not discard the cached packing |
 * | `validate` | O(n^2 + decodeCost + n + p) | Includes the brute-force pairwise non-overlap check |
 * | `serialize` / `deserialize` | O(n k + n + p) | Cost function closures are not serialized |
 * | Space | O(n k + n + p) | Modules, nets, one representation, O(n) packing/evaluation cache |
 *
 * The cache is deliberately invalidated conservatively: any topological move, rotation, module
 * edit, decoder change, cost change, or net edit that affects metrics drops only the affected
 * cache. The representation's own stored module snapshot is kept in sync so a cloned
 * representation can still decode standalone after solver edits.
 */
export class FloorplanSolver extends ContainerBase<FloorplanModule> {
  private representationState: FloorplanRepresentation;
  private readonly moduleOrder: string[] = [];
  private readonly moduleMap = new Map<string, InternalModule>();
  private netList: FloorplanNet[] = [];
  private rotationState = new Set<string>();
  private readonly rng: RandomSource;
  private readonly softAspectRatios: readonly number[] | undefined;
  private decoder: SequencePairDecoder;
  private costWeights: ResolvedCostOptions;
  private costFunction: FloorplanCostFunction | undefined;
  private effectiveCache: FloorplanModuleInput[] | null = null;
  private packingCache: DecodedPacking | null = null;
  private evaluationCache: FloorplanEvaluation | null = null;

  constructor(options: FloorplanSolverOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("FloorplanSolver options must be an object");
    }
    const kind = options.representation ?? "sequence-pair";
    if (!isKind(kind)) {
      throw new RangeError(`unknown floorplan representation ${String(kind)}`);
    }
    const decoder = options.decoder ?? "veb";
    if (!isDecoder(decoder)) {
      throw new RangeError(`unknown sequence-pair decoder ${String(decoder)}`);
    }
    if (options.costFunction !== undefined && typeof options.costFunction !== "function") {
      throw new TypeError("costFunction must be a function");
    }
    this.rng = resolveRandomSource(options.rng);
    this.softAspectRatios = options.softAspectRatios;
    this.decoder = decoder;
    this.costWeights = resolveCostOptions(options.cost ?? {});
    this.costFunction = options.costFunction;
    const moduleInputs =
      options.modules === undefined
        ? []
        : toIterableArray<FloorplanModuleInput>(options.modules, "modules");
    const normalized = normalizeModules(moduleInputs, this.softAspectRatios);
    this.loadModulesInternal(normalized);
    const netInputs =
      options.nets === undefined
        ? []
        : toIterableArray<FloorplanNetInput>(options.nets, "nets");
    this.netList = this.normalizeNetList(netInputs);
    this.representationState = this.makeInitialRepresentation(kind);
    this.syncRepresentationModules();
  }

  /** O(1): the active representation kind. */
  get representationKind(): FloorplanRepresentationKind {
    return this.representationState.kind;
  }

  /** O(1): the sequence-pair decoder selected for the solver. */
  get sequencePairDecoder(): SequencePairDecoder {
    return this.decoder;
  }

  /** O(n): module snapshot in insertion order. */
  override toArray(): FloorplanModule[] {
    return this.moduleOrder.map((id) => {
      const module = this.moduleMap.get(id) as InternalModule;
      return {
        id: module.id,
        w: module.w,
        h: module.h,
        soft: module.soft,
        rotatable: module.rotatable,
        shapes: copyShapes(module.shapes),
      };
    });
  }

  /** O(n): snapshot iterator; any mutation invalidates it. */
  override [Symbol.iterator](): IterableIterator<FloorplanModule> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): true when the solver owns a module with this id. */
  hasModule(id: string): boolean {
    return this.moduleMap.has(id);
  }

  /** O(n k): returns a copy of one module, or `undefined`. */
  getModule(id: string): FloorplanModule | undefined {
    const module = this.moduleMap.get(id);
    if (module === undefined) {
      return undefined;
    }
    return {
      id: module.id,
      w: module.w,
      h: module.h,
      soft: module.soft,
      rotatable: module.rotatable,
      shapes: copyShapes(module.shapes),
    };
  }

  /** O(1): whether a module is currently rotated by 90 degrees. */
  isRotated(id: string): boolean {
    if (!this.moduleMap.has(id)) {
      throw new RangeError(`unknown module ${id}`);
    }
    return this.rotationState.has(id);
  }

  /** O(n): current rotated module ids in insertion order. */
  rotatedModules(): string[] {
    return this.moduleOrder.filter((id) => this.rotationState.has(id));
  }

  /**
   * O(n k + n): replaces the module library and rebuilds a fresh initial representation. Existing
   * nets are filtered to surviving pins; nets with no pins left are dropped.
   */
  setModules(modules: Iterable<FloorplanModuleInput>): this {
    const inputs = toIterableArray<FloorplanModuleInput>(modules, "modules");
    const normalized = normalizeModules(inputs, this.softAspectRatios);
    this.loadModulesInternal(normalized);
    this.rotationState.clear();
    this.representationState = this.makeInitialRepresentation(
      this.representationState.kind,
    );
    this.netList = this.netList
      .map((net) => ({
        id: net.id,
        pins: net.pins.filter((pin) => this.moduleMap.has(pin)),
        weight: net.weight,
      }))
      .filter((net) => net.pins.length > 0);
    this.effectiveCache = null;
    this.invalidatePacking();
    this.syncRepresentationModules();
    this.touch();
    return this;
  }

  /** O(n + k): adds one module to the library and appends it to the current representation. */
  addModule(input: FloorplanModuleInput): this {
    const normalized = normalizeModules([input], this.softAspectRatios)[0];
    if (this.moduleMap.has(normalized.id)) {
      throw new RangeError(`module ${normalized.id} already exists`);
    }
    this.addInternalModule(normalized);
    this.representationState.append(normalized.id);
    this._size = this.moduleOrder.length;
    this.effectiveCache = null;
    this.invalidatePacking();
    this.syncRepresentationModules();
    this.touch();
    return this;
  }

  /**
   * O(n + decode): removes a module from the library and representation, and strips its pins from
   * nets (dropping nets that no longer have pins). Returns whether the module existed.
   */
  removeModule(id: string): boolean {
    if (!this.moduleMap.has(id)) {
      return false;
    }
    this.moduleMap.delete(id);
    const index = this.moduleOrder.indexOf(id);
    if (index >= 0) {
      this.moduleOrder.splice(index, 1);
    }
    this.rotationState.delete(id);
    this.representationState.remove(id);
    this._size = this.moduleOrder.length;
    this.netList = this.netList
      .map((net) => ({
        id: net.id,
        pins: net.pins.filter((pin) => pin !== id),
        weight: net.weight,
      }))
      .filter((net) => net.pins.length > 0);
    this.effectiveCache = null;
    this.invalidatePacking();
    this.syncRepresentationModules();
    this.touch();
    return true;
  }

  /** O(n): removes every module and net and resets to an empty representation. */
  override clear(): void {
    this.moduleOrder.length = 0;
    this.moduleMap.clear();
    this.netList = [];
    this.rotationState.clear();
    this.representationState = this.makeInitialRepresentation(
      this.representationState.kind,
    );
    this._size = 0;
    this.effectiveCache = null;
    this.invalidatePacking();
    this.syncRepresentationModules();
    this.touch();
  }

  /**
   * O(n + pins): replaces the netlist. Unknown pins throw `RangeError`; duplicate or missing ids
   * throw; a missing id becomes `net-<index>`.
   */
  setNets(nets: Iterable<FloorplanNetInput>): this {
    const input = toIterableArray<FloorplanNetInput>(nets, "nets");
    this.netList = this.normalizeNetList(input);
    this.evaluationCache = null;
    this.touch();
    return this;
  }

  /** O(n + pins): adds one net and returns its normalized snapshot. */
  addNet(input: FloorplanNetInput): FloorplanNet {
    const used = new Set(this.netList.map((net) => net.id));
    const net = this.normalizeNet(input, this.netList.length, used);
    this.netList.push(net);
    this.evaluationCache = null;
    this.touch();
    return { id: net.id, pins: [...net.pins], weight: net.weight };
  }

  /** O(n): removes a net by id. */
  removeNet(id: string): boolean {
    const index = this.netList.findIndex((net) => net.id === id);
    if (index < 0) {
      return false;
    }
    this.netList.splice(index, 1);
    this.evaluationCache = null;
    this.touch();
    return true;
  }

  /** O(n + pins): snapshot of the normalized netlist. */
  nets(): FloorplanNet[] {
    return this.netList.map((net) => ({
      id: net.id,
      pins: [...net.pins],
      weight: net.weight,
    }));
  }

  /** O(1): current resolved built-in cost weights. */
  getCostOptions(): FloorplanCostOptions {
    return { ...this.costWeights };
  }

  /** O(1): replaces the built-in cost weights and invalidates the evaluation cache. */
  setCostOptions(options: FloorplanCostOptions): this {
    this.costWeights = resolveCostOptions(options);
    this.evaluationCache = null;
    this.touch();
    return this;
  }

  /** O(1): merges a partial weight update into the built-in cost options. */
  updateCostOptions(options: FloorplanCostOptions): this {
    this.costWeights = resolveCostOptions({
      ...this.costWeights,
      ...options,
    });
    this.evaluationCache = null;
    this.touch();
    return this;
  }

  /** O(1): installs or clears a custom cost hook. */
  setCostFunction(fn: FloorplanCostFunction | null): this {
    if (fn !== null && typeof fn !== "function") {
      throw new TypeError("cost function must be a function or null");
    }
    this.costFunction = fn ?? undefined;
    this.evaluationCache = null;
    this.touch();
    return this;
  }

  /** O(1): selects the sequence-pair decoder and drops the cached packing. */
  setDecoder(decoder: SequencePairDecoder): this {
    if (!isDecoder(decoder)) {
      throw new RangeError(`unknown sequence-pair decoder ${String(decoder)}`);
    }
    if (decoder !== this.decoder) {
      this.decoder = decoder;
      this.packingCache = null;
      this.evaluationCache = null;
      this.touch();
    }
    return this;
  }

  /**
   * O(n k + decode): reselects the representation kind and rebuilds a fresh initial state from
   * the current modules and PRNG stream. Rotations are reset.
   */
  setRepresentation(kind: FloorplanRepresentationKind): this {
    if (!isKind(kind)) {
      throw new RangeError(`unknown floorplan representation ${String(kind)}`);
    }
    this.representationState = this.makeInitialRepresentation(kind);
    this.rotationState.clear();
    this.effectiveCache = null;
    this.invalidatePacking();
    this.syncRepresentationModules();
    this.touch();
    return this;
  }

  /** O(n): clone of the current representation state. */
  representationSnapshot(): FloorplanRepresentation {
    return this.representationState.clone();
  }

  /** O(n): plain JSON state of the current representation. */
  representationStateJSON(): unknown {
    return this.representationState.toJSON();
  }

  /** O(1): decode and cache the current packing. */
  decode(): DecodedPacking {
    if (this.packingCache !== null) {
      return this.packingCache;
    }
    const packing = this.decodeRepresentation(
      this.representationState,
      this.effectiveModuleInputs(),
    );
    this.packingCache = packing;
    return packing;
  }

  /** O(n + p) after O(decode): cached metrics plus scalar cost. */
  evaluate(): FloorplanEvaluation {
    if (this.evaluationCache !== null) {
      return this.evaluationCache;
    }
    const packing = this.decode();
    const evaluation = evaluatePacking(
      packing,
      this.netList,
      this.costWeights,
      this.costFunction,
    );
    this.evaluationCache = evaluation;
    return evaluation;
  }

  /** O(n + p) after decode: current scalar cost. */
  cost(): number {
    return this.evaluate().cost;
  }

  /** O(1) after decode: current packing area. */
  area(): number {
    return this.decode().area;
  }

  /** O(n + pins): half-perimeter wirelength of a packing (defaults to the cached packing). */
  hpwl(
    packing: DecodedPacking = this.decode(),
    nets: readonly FloorplanNetInput[] = this.netList,
  ): number {
    return computeHpwl(packing, nets);
  }

  /** Alias for {@link hpwl}. */
  wirelength(
    packing: DecodedPacking = this.decode(),
    nets: readonly FloorplanNetInput[] = this.netList,
  ): number {
    return this.hpwl(packing, nets);
  }

  /**
   * O(1) apply: proposes and applies one topological representation move using the solver's PRNG
   * stream. Returns `false` when the representation has no legal neighbor. The next `decode()`
   * pays the decoder cost.
   */
  move(rng?: RandomSource | number): boolean {
    const source =
      rng === undefined ? this.rng : resolveRandomSource(rng);
    const undo = this.representationState.move(source);
    if (undo === null) {
      return false;
    }
    this.invalidatePacking();
    this.touch();
    return true;
  }

  /**
   * O(n k + n) public rotation: toggles a rotatable module by 90 degrees, invalidating the
   * effective-module cache and packing cache. Returns `false` for a non-rotatable module and
   * throws `RangeError` for an unknown module.
   */
  rotateModule(id: string): boolean {
    const module = this.moduleMap.get(id);
    if (module === undefined) {
      throw new RangeError(`unknown module ${id}`);
    }
    if (!module.rotatable) {
      return false;
    }
    this.toggleRotationInternal(id);
    this.syncRepresentationModules();
    this.touch();
    return true;
  }

  /** O(1): clears all module rotations. */
  resetRotations(): this {
    if (this.rotationState.size > 0) {
      this.rotationState.clear();
      this.effectiveCache = null;
      this.invalidatePacking();
      this.syncRepresentationModules();
      this.touch();
    }
    return this;
  }

  /**
   * Runs simulated annealing from the current state and adopts the best state found.
   *
   * Cost is `iterations * decodeCost` plus O(n + p) per iteration for metrics; rejection undoes
   * the proposal in O(1) for all three representations. Rotations are proposed with probability
   * `rotationProbability` (default 0.05) among rotatable modules. Best states are cloned only on
   * strict improvement, so space remains O(n) beyond the live state.
   */
  anneal(options: AnnealOptions = {}): AnnealResult<FloorplanRepresentation> {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("anneal options must be an object");
    }
    const rotatableIds = this.moduleOrder.filter(
      (id) => (this.moduleMap.get(id) as InternalModule).rotatable,
    );
    const hooks: AnnealHooks<FloorplanRepresentation> = {
      decode: (representation) =>
        this.decodeRepresentation(representation, this.effectiveModuleInputs()),
      toggleRotation: (id) => {
        this.toggleRotationInternal(id);
      },
      rotationSnapshot: () => [...this.rotationState],
      rotatableIds,
    };
    const runOptions: AnnealOptions = {
      ...options,
      rng: options.rng ?? this.rng,
      nets: options.nets ?? this.netList,
      costOptions: options.costOptions ?? this.costWeights,
      cost: options.cost ?? this.costFunction,
    };
    const result = runAnneal(
      this.representationState,
      runOptions,
      hooks,
    );
    this.representationState = result.representation;
    this.rotationState = new Set(result.rotations);
    this.effectiveCache = null;
    this.invalidatePacking();
    this.syncRepresentationModules();
    this.packingCache = result.packing;
    this.touch();
    return result;
  }

  /**
   * O(n^2 + decodeCost + n + p): verifies module/net state, representation invariants, a fresh
   * decode, and brute-force pairwise non-overlap of the decoded placement.
   */
  override validate(): true | string {
    if (this._size !== this.moduleOrder.length || this._size !== this.moduleMap.size) {
      return `solver size ${this._size} disagrees with module storage`;
    }
    const seenIds = new Set<string>();
    for (const id of this.moduleOrder) {
      if (seenIds.has(id)) {
        return `module order repeats ${id}`;
      }
      seenIds.add(id);
      const module = this.moduleMap.get(id);
      if (module === undefined) {
        return `module order references missing module ${id}`;
      }
      if (
        typeof module.w !== "number" ||
        !Number.isFinite(module.w) ||
        module.w <= 0 ||
        typeof module.h !== "number" ||
        !Number.isFinite(module.h) ||
        module.h <= 0
      ) {
        return `module ${id} has invalid nominal dimensions`;
      }
      if (module.shapes.length === 0) {
        return `module ${id} has no shapes`;
      }
      for (const shape of module.shapes) {
        if (
          !Number.isFinite(shape.w) ||
          !Number.isFinite(shape.h) ||
          shape.w <= 0 ||
          shape.h <= 0
        ) {
          return `module ${id} has an invalid shape`;
        }
      }
      if (this.rotationState.has(id) && !module.rotatable) {
        return `module ${id} is rotated but not rotatable`;
      }
    }
    for (const id of this.rotationState) {
      if (!this.moduleMap.has(id)) {
        return `rotation references unknown module ${id}`;
      }
    }
    const netIds = new Set<string>();
    for (const net of this.netList) {
      if (netIds.has(net.id)) {
        return `duplicate net id ${net.id}`;
      }
      netIds.add(net.id);
      if (net.pins.length === 0) {
        return `net ${net.id} has no pins`;
      }
      if (!Number.isFinite(net.weight) || net.weight <= 0) {
        return `net ${net.id} has invalid weight`;
      }
      for (const pin of net.pins) {
        if (!this.moduleMap.has(pin)) {
          return `net ${net.id} references unknown module ${pin}`;
        }
      }
    }
    const representationCheck =
      this.representationState.validate(this.moduleInputsSnapshot());
    if (representationCheck !== true) {
      return `representation: ${representationCheck}`;
    }
    const effective = this.effectiveModuleInputs();
    try {
      const packing = this.decodeRepresentation(this.representationState, effective);
      const packingCheck = validatePacking(packing, effective);
      if (packingCheck !== true) {
        return `packing: ${packingCheck}`;
      }
      evaluatePacking(
        packing,
        this.netList,
        this.costWeights,
        this.costFunction,
      );
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    return true;
  }

  /**
   * O(n k + n + p): serialized solver state. Module shape curves, nets, cost weights, decoder,
   * rotations, and representation state are preserved; a custom cost function closure is not.
   */
  override serialize(): string {
    return serializeRecord("FloorplanSolver", {
      representation: this.representationState.kind,
      modules: this.moduleInputsSnapshot(),
      nets: this.nets(),
      cost: { ...this.costWeights },
      decoder: this.decoder,
      rotations: [...this.rotationState],
      state: this.representationState.toJSON(),
    });
  }

  /** O(n k + n + p): restores a solver from its serialization. */
  static deserialize(json: unknown): FloorplanSolver {
    const record = parseSerialized(json, "FloorplanSolver");
    const kind = readString(record, "representation");
    if (!isKind(kind)) {
      throw new TypeError(`unknown representation ${kind}`);
    }
    const decoder = readString(record, "decoder");
    if (!isDecoder(decoder)) {
      throw new TypeError(`unknown decoder ${decoder}`);
    }
    const rawModules = readArray(record, "modules");
    const modules: FloorplanModuleInput[] = [];
    for (let index = 0; index < rawModules.length; index++) {
      const item = readObject(rawModules[index], `modules[${index}]`);
      const id = readString(item, "id");
      const w = readNumber(item, "w");
      const h = readNumber(item, "h");
      const soft = item.soft;
      const rotatable = item.rotatable;
      if (soft !== undefined && typeof soft !== "boolean") {
        throw new TypeError(`modules[${index}].soft must be a boolean`);
      }
      if (rotatable !== undefined && typeof rotatable !== "boolean") {
        throw new TypeError(`modules[${index}].rotatable must be a boolean`);
      }
      const rawShapes = readArray(item, "shapes");
      const shapes: FloorplanShape[] = [];
      for (let shapeIndex = 0; shapeIndex < rawShapes.length; shapeIndex++) {
        const shapeRecord = readObject(
          rawShapes[shapeIndex],
          `modules[${index}].shapes[${shapeIndex}]`,
        );
        shapes.push({
          w: readNumber(shapeRecord, "w"),
          h: readNumber(shapeRecord, "h"),
        });
      }
      modules.push({ id, w, h, soft, rotatable, shapes });
    }
    const rawNets = readArray(record, "nets");
    const nets: FloorplanNetInput[] = [];
    for (let index = 0; index < rawNets.length; index++) {
      const item = readObject(rawNets[index], `nets[${index}]`);
      const id = readString(item, "id");
      const rawPins = readArray(item, "pins");
      const pins: string[] = [];
      for (let pinIndex = 0; pinIndex < rawPins.length; pinIndex++) {
        const pin = rawPins[pinIndex];
        if (typeof pin !== "string") {
          throw new TypeError(`nets[${index}].pins[${pinIndex}] must be a string`);
        }
        pins.push(pin);
      }
      const weight = item.weight === undefined ? 1 : readNumber(item, "weight");
      nets.push({ id, pins, weight });
    }
    const costRecord = readObject(record.cost, "cost");
    const cost: FloorplanCostOptions = {
      areaWeight: readNumber(costRecord, "areaWeight"),
      wirelengthWeight: readNumber(costRecord, "wirelengthWeight"),
      aspectWeight: readNumber(costRecord, "aspectWeight"),
      targetAspectRatio: readNumber(costRecord, "targetAspectRatio"),
      perimeterWeight: readNumber(costRecord, "perimeterWeight"),
    };
    const solver = new FloorplanSolver({
      modules,
      nets,
      representation: kind,
      decoder,
      cost,
    });
    const rawRotations = readArray(record, "rotations");
    const rotations = new Set<string>();
    for (let index = 0; index < rawRotations.length; index++) {
      const id = rawRotations[index];
      if (typeof id !== "string") {
        throw new TypeError(`rotations[${index}] must be a string`);
      }
      const module = solver.moduleMap.get(id);
      if (module === undefined) {
        throw new TypeError(`rotations[${index}] references unknown module ${id}`);
      }
      if (!module.rotatable) {
        throw new TypeError(`rotations[${index}] references non-rotatable module ${id}`);
      }
      rotations.add(id);
    }
    const state = readObject(record.state, "state");
    const moduleInputs = solver.moduleInputsSnapshot();
    let representation: FloorplanRepresentation;
    if (kind === "sequence-pair") {
      const plusRaw = readArray(state, "plus");
      const minusRaw = readArray(state, "minus");
      const plus = plusRaw.map((item, index) => {
        if (typeof item !== "string") {
          throw new TypeError(`state.plus[${index}] must be a string`);
        }
        return item;
      });
      const minus = minusRaw.map((item, index) => {
        if (typeof item !== "string") {
          throw new TypeError(`state.minus[${index}] must be a string`);
        }
        return item;
      });
      representation = new SequencePair(plus, minus, moduleInputs);
    } else if (kind === "slicing") {
      const tokensRaw = readArray(state, "tokens");
      const tokens = tokensRaw.map((item, index) => {
        if (typeof item !== "string" || item.length === 0) {
          throw new TypeError(`state.tokens[${index}] must be a non-empty string`);
        }
        return item;
      });
      representation = new PolishExpression(tokens, moduleInputs, {
        normalize: false,
      });
    } else {
      const sequenceRaw = readArray(state, "sequence");
      const sequence = sequenceRaw.map((item, index) => {
        if (typeof item !== "string") {
          throw new TypeError(`state.sequence[${index}] must be a string`);
        }
        return item;
      });
      const orientationRaw = readArray(state, "orientations");
      const orientations: CornerBlockOrientation[] = [];
      for (let index = 0; index < orientationRaw.length; index++) {
        const value = orientationRaw[index];
        if (value !== 0 && value !== 1) {
          throw new TypeError(`state.orientations[${index}] must be 0 or 1`);
        }
        orientations.push(value);
      }
      const junctionRaw = readArray(state, "junctions");
      const junctions: number[] = [];
      for (let index = 0; index < junctionRaw.length; index++) {
        const value = junctionRaw[index];
        if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
          throw new TypeError(
            `state.junctions[${index}] must be a non-negative integer`,
          );
        }
        junctions.push(value);
      }
      representation = new CornerBlockList(
        sequence,
        orientations,
        junctions,
        moduleInputs,
      );
    }
    solver.representationState = representation;
    solver.rotationState = rotations;
    solver.effectiveCache = null;
    solver.invalidatePacking();
    solver.syncRepresentationModules();
    return solver;
  }

  private loadModulesInternal(normalized: readonly FloorplanModule[]): void {
    this.moduleOrder.length = 0;
    this.moduleMap.clear();
    for (const module of normalized) {
      this.addInternalModule(module);
    }
    this._size = this.moduleOrder.length;
  }

  private addInternalModule(module: FloorplanModule): void {
    this.moduleOrder.push(module.id);
    this.moduleMap.set(module.id, toInternalModule(module));
  }

  private makeInitialRepresentation(
    kind: FloorplanRepresentationKind,
  ): FloorplanRepresentation {
    const modules = this.moduleInputsSnapshot();
    if (kind === "sequence-pair") {
      return SequencePair.initial(modules, {
        rng: this.rng,
        softAspectRatios: this.softAspectRatios,
      });
    }
    if (kind === "slicing") {
      return PolishExpression.initial(modules, {
        rng: this.rng,
        softAspectRatios: this.softAspectRatios,
      });
    }
    return CornerBlockList.initial(modules, {
      rng: this.rng,
      softAspectRatios: this.softAspectRatios,
    });
  }

  private moduleInputsSnapshot(): FloorplanModuleInput[] {
    return this.moduleOrder.map((id) =>
      moduleInputFromInternal(
        this.moduleMap.get(id) as InternalModule,
        false,
      ),
    );
  }

  private effectiveModuleInputs(): FloorplanModuleInput[] {
    if (this.effectiveCache !== null) {
      return this.effectiveCache;
    }
    this.effectiveCache = this.moduleOrder.map((id) => {
      const module = this.moduleMap.get(id) as InternalModule;
      return moduleInputFromInternal(
        module,
        this.rotationState.has(id),
      );
    });
    return this.effectiveCache;
  }

  private syncRepresentationModules(): void {
    this.representationState.setModules(this.effectiveModuleInputs());
  }

  private decodeRepresentation(
    representation: FloorplanRepresentation,
    modules: readonly FloorplanModuleInput[],
  ): DecodedPacking {
    return representation.decode(modules, {
      decoder: this.decoder,
      softAspectRatios: this.softAspectRatios,
    });
  }

  private toggleRotationInternal(id: string): void {
    if (this.rotationState.has(id)) {
      this.rotationState.delete(id);
    } else {
      this.rotationState.add(id);
    }
    this.effectiveCache = null;
    this.invalidatePacking();
  }

  private invalidatePacking(): void {
    this.packingCache = null;
    this.evaluationCache = null;
  }

  private normalizeNetList(inputs: readonly FloorplanNetInput[]): FloorplanNet[] {
    const used = new Set<string>();
    const result: FloorplanNet[] = [];
    for (let index = 0; index < inputs.length; index++) {
      const net = this.normalizeNet(inputs[index], index, used);
      used.add(net.id);
      result.push(net);
    }
    return result;
  }

  private normalizeNet(
    input: FloorplanNetInput,
    index: number,
    usedIds: ReadonlySet<string>,
  ): FloorplanNet {
    if (input === null || typeof input !== "object" || Array.isArray(input)) {
      throw new TypeError(`nets[${index}] must be an object`);
    }
    let id: string;
    if (input.id === undefined) {
      let suffix = index;
      id = `net-${suffix}`;
      while (usedIds.has(id)) {
        suffix++;
        id = `net-${suffix}`;
      }
    } else if (typeof input.id !== "string" || input.id.length === 0) {
      throw new TypeError(`nets[${index}].id must be a non-empty string`);
    } else {
      id = input.id;
      if (usedIds.has(id)) {
        throw new RangeError(`duplicate net id ${id}`);
      }
    }
    if (!Array.isArray(input.pins)) {
      throw new TypeError(`nets[${index}].pins must be an array`);
    }
    if (input.pins.length === 0) {
      throw new RangeError(`nets[${index}] must contain at least one pin`);
    }
    const pins: string[] = [];
    for (const pin of input.pins) {
      if (typeof pin !== "string") {
        throw new TypeError(`nets[${index}].pins must contain module ids`);
      }
      if (!this.moduleMap.has(pin)) {
        throw new RangeError(`net ${id} references unknown module ${pin}`);
      }
      pins.push(pin);
    }
    const weight = input.weight ?? 1;
    if (
      typeof weight !== "number" ||
      !Number.isFinite(weight) ||
      weight <= 0
    ) {
      throw new RangeError(`nets[${index}].weight must be positive and finite`);
    }
    return { id, pins, weight };
  }
}

/** Descriptive alias matching the naming of the other application solvers. */
export { FloorplanSolver as VlsiFloorplanSolver };
