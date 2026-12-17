import {
  parseSerialized,
  readArray,
  resolveRandomSource,
  serializeRecord,
} from "../../core/index.ts";
import type { OrderedMap, RandomSource } from "../../core/index.ts";
import { RedBlackTree } from "../../balanced-trees/index.ts";
import { AdjacencyList, topologicalSort } from "../../graphs/index.ts";
import type { Edge } from "../../graphs/index.ts";
import { VanEmdeBoasTree } from "../../integer-keys/index.ts";
import {
  assertPermutationOfModules,
  modulesById,
  normalizeModules,
  pickModuleShape,
} from "./modules.ts";
import type {
  DecodedPacking,
  FloorplanModule,
  FloorplanModuleInput,
  FloorplanPlacement,
  FloorplanRepresentation,
  RepresentationUndo,
  SequencePairDecodeOptions,
  SequencePairDecoder,
} from "./types.ts";

export interface SequencePairInitOptions {
  rng?: RandomSource | number;
  softAspectRatios?: readonly number[];
}

interface GraphEdgeData {
  axis: "H" | "V";
  size: number;
}

function shuffle(values: string[], rng: RandomSource): void {
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    const swap = values[i];
    values[i] = values[j];
    values[j] = swap;
  }
}

function readIndex(value: unknown, name: string, limit: number): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0 || value >= limit) {
    throw new RangeError(`${name} is out of range`);
  }
  return value;
}

function assertSamePermutation(
  plus: readonly string[],
  minus: readonly string[],
): void {
  if (plus.length !== minus.length) {
    throw new RangeError("plus and minus sequences must have equal length");
  }
  const seen = new Set<string>();
  for (const id of plus) {
    if (typeof id !== "string") {
      throw new TypeError("plus entries must be module ids");
    }
    if (seen.has(id)) {
      throw new RangeError(`plus repeats module id ${id}`);
    }
    seen.add(id);
  }
  if (minus.length !== seen.size) {
    throw new RangeError("plus and minus sequences are not permutations of the same modules");
  }
  const seenMinus = new Set<string>();
  for (const id of minus) {
    if (typeof id !== "string") {
      throw new TypeError("minus entries must be module ids");
    }
    if (seenMinus.has(id)) {
      throw new RangeError(`minus repeats module id ${id}`);
    }
    if (!seen.has(id)) {
      throw new RangeError(`minus contains unknown module id ${id}`);
    }
    seenMinus.add(id);
  }
}

function createFrontier(
  decoder: "veb" | "ordered-map",
  n: number,
): OrderedMap<number, number> {
  if (decoder === "veb") {
    const bits = Math.max(1, Math.ceil(Math.log2(Math.max(2, n))));
    return new VanEmdeBoasTree<number>({ bits });
  }
  return new RedBlackTree<number, number>((a, b) => a - b);
}

/**
 * O(n log log n) with the vEB frontier and O(n log n) with the red-black frontier.
 *
 * The frontier stores the non-dominated pairs `(positionInMinus, bestChainWeight)` for the
 * weighted longest-common-subsequence DP. Because values are strictly increasing with keys, the
 * prefix maximum over keys `< p` is exactly the value of `predecessor(p)`. When a new point is
 * inserted, dominated successors are deleted; each key is inserted and deleted at most once, so
 * the amortized cost is one ordered-map operation per module.
 */
function decodeFast(
  plus: readonly string[],
  posMinus: ReadonlyMap<string, number>,
  width: ReadonlyMap<string, number>,
  height: ReadonlyMap<string, number>,
  decoder: "veb" | "ordered-map",
): { x: Map<string, number>; y: Map<string, number>; width: number; height: number } {
  const n = plus.length;
  const x = new Map<string, number>();
  const y = new Map<string, number>();

  const horizontal = createFrontier(decoder, n);
  const query = (frontier: OrderedMap<number, number>, position: number): number => {
    const predecessor = frontier.predecessor(position);
    return predecessor === undefined ? 0 : predecessor[1];
  };
  const update = (
    frontier: OrderedMap<number, number>,
    position: number,
    value: number,
  ): void => {
    const predecessor = frontier.predecessor(position);
    if (predecessor !== undefined && predecessor[1] >= value) {
      return;
    }
    let successor = frontier.successor(position);
    while (successor !== undefined && successor[1] <= value) {
      frontier.delete(successor[0]);
      successor = frontier.successor(position);
    }
    frontier.set(position, value);
  };

  let maxWidth = 0;
  for (let index = 0; index < n; index++) {
    const id = plus[index];
    const position = posMinus.get(id) as number;
    const coordinate = query(horizontal, position);
    x.set(id, coordinate);
    const extent = coordinate + (width.get(id) as number);
    if (extent > maxWidth) {
      maxWidth = extent;
    }
    update(horizontal, position, extent);
  }

  const vertical = createFrontier(decoder, n);
  let maxHeight = 0;
  for (let index = n - 1; index >= 0; index--) {
    const id = plus[index];
    const position = posMinus.get(id) as number;
    const coordinate = query(vertical, position);
    y.set(id, coordinate);
    const extent = coordinate + (height.get(id) as number);
    if (extent > maxHeight) {
      maxHeight = extent;
    }
    update(vertical, position, extent);
  }

  return { x, y, width: maxWidth, height: maxHeight };
}

/**
 * Reference O(n^2) decoder. Every pair of modules contributes exactly one edge to either the
 * horizontal or the vertical part of a Part 3 DAG; a topological sweep propagates longest paths.
 * The graph has O(n) vertices and O(n^2) edges, so the Part 3 adjacency list and topological sort
 * cost O(n^2) time and space.
 */
function decodeConstraintGraph(
  plus: readonly string[],
  posMinus: ReadonlyMap<string, number>,
  width: ReadonlyMap<string, number>,
  height: ReadonlyMap<string, number>,
): { x: Map<string, number>; y: Map<string, number>; width: number; height: number } {
  const graph = new AdjacencyList<unknown, GraphEdgeData>(true);
  for (const id of plus) {
    graph.addVertex(id);
  }
  for (let i = 0; i < plus.length; i++) {
    const left = plus[i];
    const leftPosition = posMinus.get(left) as number;
    for (let j = i + 1; j < plus.length; j++) {
      const right = plus[j];
      const rightPosition = posMinus.get(right) as number;
      if (leftPosition < rightPosition) {
        // left precedes right in both sequences => left is horizontally before right.
        graph.addEdge(left, right, 1, {
          axis: "H",
          size: width.get(left) as number,
        });
      } else {
        // right follows left in plus but precedes it in minus => right is below left.
        graph.addEdge(right, left, 1, {
          axis: "V",
          size: height.get(right) as number,
        });
      }
    }
  }
  const order = topologicalSort(graph);
  const x = new Map<string, number>();
  const y = new Map<string, number>();
  for (const id of plus) {
    x.set(id, 0);
    y.set(id, 0);
  }
  const bySource = new Map<unknown, Edge<GraphEdgeData>[]>();
  for (const edge of graph.edges()) {
    let list = bySource.get(edge.from);
    if (list === undefined) {
      list = [];
      bySource.set(edge.from, list);
    }
    list.push(edge);
  }
  for (const vertex of order) {
    const id = vertex as string;
    const sourceX = x.get(id) as number;
    const sourceY = y.get(id) as number;
    const outgoing = bySource.get(vertex);
    if (outgoing === undefined) {
      continue;
    }
    for (const edge of outgoing) {
      const target = edge.to as string;
      const data = edge.data as GraphEdgeData;
      if (data.axis === "H") {
        const candidate = sourceX + data.size;
        if (candidate > (x.get(target) as number)) {
          x.set(target, candidate);
        }
      } else {
        const candidate = sourceY + data.size;
        if (candidate > (y.get(target) as number)) {
          y.set(target, candidate);
        }
      }
    }
  }
  let maxWidth = 0;
  let maxHeight = 0;
  for (const id of plus) {
    maxWidth = Math.max(maxWidth, (x.get(id) as number) + (width.get(id) as number));
    maxHeight = Math.max(maxHeight, (y.get(id) as number) + (height.get(id) as number));
  }
  return { x, y, width: maxWidth, height: maxHeight };
}

/**
 * Sequence-pair floorplan representation `(Γ+, Γ-)` (Part 3/9/27 composition).
 *
 * Encoding is two permutations of the module ids: `a` is left of `b` when `a` precedes `b` in
 * both, and `a` is below `b` when `a` follows `b` in Γ+ and precedes it in Γ-. Decoding turns
 * those relations into horizontal and vertical longest paths.
 *
 * Performance summary (`n` modules, `k` shape options, `p` pins):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `decode()` / `decode(modules)` | O(n log log n) default | Tang-Wong frontier over a Part 27 `VanDeEmdeBoasTree` |
 * | `decode(..., { decoder: 'ordered-map' })` | O(n log n) | Portable Part 9 `RedBlackTree` frontier |
 * | `decode(..., { decoder: 'constraint-graph' })` | O(n^2) | Reference Part 3 DAG longest paths |
 * | `move(rng)` / swap methods | O(1) | Swaps two array slots; returns an O(1) undo closure |
 * | `append` / remove / clone / serialize | O(n) | Array copies |
 * | `validate` | O(n) | Checks both sequences are permutations |
 * | Space | O(n) | Two permutations, positions map, O(n) frontier entries (amortized) |
 */
export class SequencePair implements FloorplanRepresentation {
  readonly kind = "sequence-pair" as const;
  private plus: string[];
  private minus: string[];
  private storedModules: FloorplanModule[] | undefined;
  private readonly softAspectRatios: readonly number[] | undefined;

  constructor(
    plus: readonly string[],
    minus: readonly string[],
    modules?: readonly FloorplanModuleInput[],
    options: { softAspectRatios?: readonly number[] } = {},
  ) {
    this.plus = [...plus];
    this.minus = [...minus];
    this.softAspectRatios = options.softAspectRatios;
    assertSamePermutation(this.plus, this.minus);
    if (modules !== undefined) {
      this.setModules(modules);
    }
  }

  /**
   * O(n): builds the representation from a random pair of permutations. The same seed produces
   * the same sequence pair on every platform through the seeded xoshiro128** generator.
   */
  static initial(
    modules: readonly FloorplanModuleInput[],
    options: SequencePairInitOptions = {},
  ): SequencePair {
    const normalized = normalizeModules(modules, options.softAspectRatios);
    const ids = normalized.map((module) => module.id);
    const rng = resolveRandomSource(options.rng);
    const plus = [...ids];
    const minus = [...ids];
    shuffle(plus, rng);
    shuffle(minus, rng);
    return new SequencePair(plus, minus, modules, {
      softAspectRatios: options.softAspectRatios,
    });
  }

  /** O(n): returns a copy that evolves independently. */
  clone(): SequencePair {
    return new SequencePair([...this.plus], [...this.minus], this.storedModules, {
      softAspectRatios: this.softAspectRatios,
    });
  }

  /** O(n k log k): stores a normalized snapshot used when `decode()` is called with no modules. */
  setModules(modules: readonly FloorplanModuleInput[]): void {
    const normalized = normalizeModules(modules, this.softAspectRatios);
    const ids = normalized.map((module) => module.id);
    assertSamePermutation(this.plus, this.minus);
    assertPermutationOfModules(this.plus, ids, "sequence pair");
    this.storedModules = normalized;
  }

  /** O(n): snapshot of the positive sequence. */
  plusSequence(): string[] {
    return [...this.plus];
  }

  /** O(n): snapshot of the negative sequence. */
  minusSequence(): string[] {
    return [...this.minus];
  }

  /** O(n): returns the plus-sequence index of a module, or -1. */
  indexOfPlus(id: string): number {
    return this.plus.indexOf(id);
  }

  /** O(n): returns the minus-sequence index of a module, or -1. */
  indexOfMinus(id: string): number {
    return this.minus.indexOf(id);
  }

  /** O(1): swaps two entries in Γ+ and returns an O(1) undo closure. */
  swapPlus(i: number, j: number): RepresentationUndo {
    const a = readIndex(i, "i", this.plus.length);
    const b = readIndex(j, "j", this.plus.length);
    const swap = this.plus[a];
    this.plus[a] = this.plus[b];
    this.plus[b] = swap;
    return (): void => {
      const back = this.plus[a];
      this.plus[a] = this.plus[b];
      this.plus[b] = back;
    };
  }

  /** O(1): swaps two entries in Γ- and returns an O(1) undo closure. */
  swapMinus(i: number, j: number): RepresentationUndo {
    const a = readIndex(i, "i", this.minus.length);
    const b = readIndex(j, "j", this.minus.length);
    const swap = this.minus[a];
    this.minus[a] = this.minus[b];
    this.minus[b] = swap;
    return (): void => {
      const back = this.minus[a];
      this.minus[a] = this.minus[b];
      this.minus[b] = back;
    };
  }

  /** O(1): swaps the same two indices in both sequences and returns an undo closure. */
  swapBoth(i: number, j: number): RepresentationUndo {
    const undoPlus = this.swapPlus(i, j);
    const undoMinus = this.swapMinus(i, j);
    return (): void => {
      undoMinus();
      undoPlus();
    };
  }

  /**
   * O(1): applies one random neighborhood move — a swap in Γ+, a swap in Γ-, or the same swap in
   * both — and returns the inverse closure. Returns `null` when fewer than two modules exist.
   */
  move(rng?: RandomSource | number): RepresentationUndo | null {
    const n = this.plus.length;
    if (n < 2) {
      return null;
    }
    const source = resolveRandomSource(rng);
    const kind = Math.floor(source.next() * 3);
    const i = Math.floor(source.next() * n);
    let j = Math.floor(source.next() * (n - 1));
    if (j >= i) {
      j++;
    }
    if (kind === 0) {
      return this.swapPlus(i, j);
    }
    if (kind === 1) {
      return this.swapMinus(i, j);
    }
    return this.swapBoth(i, j);
  }

  /** O(n): appends a module to both sequences. */
  append(id: string): void {
    if (this.plus.includes(id)) {
      throw new RangeError(`sequence pair already contains module ${id}`);
    }
    this.plus.push(id);
    this.minus.push(id);
  }

  /** O(n): removes a module from both sequences; returns whether it existed. */
  remove(id: string): boolean {
    const plusIndex = this.plus.indexOf(id);
    if (plusIndex < 0) {
      return false;
    }
    this.plus.splice(plusIndex, 1);
    const minusIndex = this.minus.indexOf(id);
    if (minusIndex >= 0) {
      this.minus.splice(minusIndex, 1);
    }
    return true;
  }

  /**
   * O(n log log n) default / O(n log n) ordered-map / O(n^2) constraint-graph: decodes the pair
   * into non-overlapping module coordinates. Modules may be passed explicitly; otherwise the
   * snapshot from `initial()` or `setModules()` is used.
   */
  decode(
    modulesOrOptions?: readonly FloorplanModuleInput[] | SequencePairDecodeOptions,
    maybeOptions?: SequencePairDecodeOptions,
  ): DecodedPacking {
    let modulesInput: readonly FloorplanModuleInput[] | undefined;
    let options: SequencePairDecodeOptions;
    if (Array.isArray(modulesOrOptions)) {
      modulesInput = modulesOrOptions as readonly FloorplanModuleInput[];
      options = maybeOptions ?? {};
    } else {
      modulesInput = this.storedModules;
      options =
        (modulesOrOptions as SequencePairDecodeOptions | undefined) ?? {};
    }
    if (modulesInput === undefined) {
      throw new RangeError(
        "SequencePair has no stored modules; pass modules to decode()",
      );
    }
    const modules = normalizeModules(
      modulesInput,
      options.softAspectRatios ?? this.softAspectRatios,
    );
    const ids = modules.map((module) => module.id);
    assertSamePermutation(this.plus, this.minus);
    assertPermutationOfModules(this.plus, ids, "sequence pair");
    const decoder: SequencePairDecoder = options.decoder ?? "veb";
    if (
      decoder !== "veb" &&
      decoder !== "ordered-map" &&
      decoder !== "constraint-graph"
    ) {
      throw new RangeError(`unknown sequence-pair decoder ${String(decoder)}`);
    }
    if (modules.length === 0) {
      return { width: 0, height: 0, area: 0, positions: [] };
    }
    const byId = modulesById(modules);
    const width = new Map<string, number>();
    const height = new Map<string, number>();
    for (const module of modules) {
      const shape = pickModuleShape(module);
      width.set(module.id, shape.w);
      height.set(module.id, shape.h);
    }
    const posMinus = new Map<string, number>();
    for (let index = 0; index < this.minus.length; index++) {
      posMinus.set(this.minus[index], index);
    }
    const decoded =
      decoder === "constraint-graph"
        ? decodeConstraintGraph(this.plus, posMinus, width, height)
        : decodeFast(this.plus, posMinus, width, height, decoder);
    const positions: FloorplanPlacement[] = [];
    for (const module of modules) {
      const id = module.id;
      if (!byId.has(id)) {
        throw new RangeError(`sequence pair references missing module ${id}`);
      }
      positions.push({
        id,
        x: decoded.x.get(id) as number,
        y: decoded.y.get(id) as number,
        w: width.get(id) as number,
        h: height.get(id) as number,
      });
    }
    return {
      width: decoded.width,
      height: decoded.height,
      area: decoded.width * decoded.height,
      positions,
    };
  }

  /** O(n): structural validation plus optional module-id agreement. */
  validate(modules?: readonly FloorplanModuleInput[]): true | string {
    try {
      assertSamePermutation(this.plus, this.minus);
      let moduleList: readonly FloorplanModuleInput[] | undefined = modules;
      if (moduleList === undefined && this.storedModules !== undefined) {
        moduleList = this.storedModules;
      }
      if (moduleList !== undefined) {
        const ids = moduleList.map((module) => module.id);
        assertPermutationOfModules(this.plus, ids, "sequence pair");
      }
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    return true;
  }

  /** O(1): plain JSON-friendly state for solver serialization. */
  toJSON(): { plus: string[]; minus: string[] } {
    return { plus: [...this.plus], minus: [...this.minus] };
  }

  /** O(n): serialized sequence pair. */
  serialize(): string {
    return serializeRecord("SequencePair", this.toJSON());
  }

  /** O(n): restores a sequence pair from its serialization. */
  static deserialize(
    json: unknown,
    modules?: readonly FloorplanModuleInput[],
    options: { softAspectRatios?: readonly number[] } = {},
  ): SequencePair {
    const record = parseSerialized(json, "SequencePair");
    const plusRaw = readArray(record, "plus");
    const minusRaw = readArray(record, "minus");
    const plus = plusRaw.map((item, index) => {
      if (typeof item !== "string") {
        throw new TypeError(`plus[${index}] must be a string`);
      }
      return item;
    });
    const minus = minusRaw.map((item, index) => {
      if (typeof item !== "string") {
        throw new TypeError(`minus[${index}] must be a string`);
      }
      return item;
    });
    return new SequencePair(plus, minus, modules, options);
  }

  /** O(n): rebuilds a sequence pair from a plain state object. */
  static fromJSON(
    state: { plus: readonly string[]; minus: readonly string[] },
    modules?: readonly FloorplanModuleInput[],
    options: { softAspectRatios?: readonly number[] } = {},
  ): SequencePair {
    if (
      state === null ||
      typeof state !== "object" ||
      !Array.isArray(state.plus) ||
      !Array.isArray(state.minus)
    ) {
      throw new TypeError("sequence pair state must have plus and minus arrays");
    }
    return new SequencePair(state.plus, state.minus, modules, options);
  }
}
