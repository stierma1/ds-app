import {
  parseSerialized,
  readArray,
  readInteger,
  resolveRandomSource,
  serializeRecord,
} from "../../core/index.ts";
import type { RandomSource } from "../../core/index.ts";
import { DoublyLinkedList } from "../../lists/index.ts";
import {
  assertPermutationOfModules,
  normalizeModules,
  pickModuleShape,
} from "./modules.ts";
import type {
  CornerBlockDecodeOptions,
  DecodedPacking,
  FloorplanModule,
  FloorplanModuleInput,
  FloorplanPlacement,
  FloorplanRepresentation,
  RepresentationUndo,
} from "./types.ts";

export type CornerBlockOrientation = 0 | 1;

export interface CornerBlockListInitOptions {
  rng?: RandomSource | number;
  softAspectRatios?: readonly number[];
}

interface Box {
  readonly id: string;
  readonly w: number;
  readonly h: number;
  x: number;
  y: number;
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

function readOrientation(value: unknown, name: string): CornerBlockOrientation {
  if (value !== 0 && value !== 1) {
    throw new RangeError(`${name} must be 0 (vertical) or 1 (horizontal)`);
  }
  return value;
}

function readJunction(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

const EPSILON = 1e-9;

function intersectsVertical(a: Box, b: Box): boolean {
  return (
    a.y < b.y + b.h - EPSILON &&
    b.y < a.y + a.h - EPSILON
  );
}

function intersectsHorizontal(a: Box, b: Box): boolean {
  return (
    a.x < b.x + b.w - EPSILON &&
    b.x < a.x + a.w - EPSILON
  );
}

function isLeftOf(a: Box, b: Box, requireVerticalIntersection: boolean): boolean {
  return (
    a.x + a.w <= b.x + EPSILON &&
    (!requireVerticalIntersection || intersectsVertical(a, b))
  );
}

function isBelow(a: Box, b: Box, requireHorizontalIntersection: boolean): boolean {
  return (
    a.y + a.h <= b.y + EPSILON &&
    (!requireHorizontalIntersection || intersectsHorizontal(a, b))
  );
}

/**
 * Corner block list `(S, L, T)` for mosaic floorplans.
 *
 * `S` is the bottom-left-to-top-right insertion order, `L[i]` is the corner-block orientation of
 * the `(i+1)`-th inserted block (`0` vertical, `1` horizontal), and `T[i]` is the number of
 * T-junctions it covers. Decoding follows Hong et al.'s corner-block insertion with the two
 * corner placement stacks `Hi` and `Vi` kept as Part 1 doubly linked lists.
 *
 * Performance summary (`n` modules, `B` total covered T-junctions, `p` pins):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `decode()` | O(n + B) | O(n) for canonical CBLs whose T entries sum to O(n); stacks are O(1) end operations |
 * | `move(rng)` | O(1) | Sequence swap, orientation flip, or junction count increment/decrement |
 * | `validate` | O(n) | Permutation, lengths, and T-junction range checks |
 * | `clone` / `serialize` | O(n) | Array copies |
 * | Space | O(n) | Three arrays plus movable placement boxes during decode |
 */
export class CornerBlockList implements FloorplanRepresentation {
  readonly kind = "corner-block" as const;
  private sequence: string[];
  private orientations: CornerBlockOrientation[];
  private junctions: number[];
  private storedModules: FloorplanModule[] | undefined;
  private readonly softAspectRatios: readonly number[] | undefined;

  constructor(
    sequence: readonly string[],
    orientations?: readonly CornerBlockOrientation[],
    junctions?: readonly number[],
    modules?: readonly FloorplanModuleInput[],
    options: { softAspectRatios?: readonly number[] } = {},
  ) {
    this.sequence = [];
    for (let index = 0; index < sequence.length; index++) {
      const id = sequence[index];
      if (typeof id !== "string" || id.length === 0) {
        throw new TypeError(`sequence[${index}] must be a non-empty module id`);
      }
      this.sequence.push(id);
    }
    const seen = new Set<string>();
    for (const id of this.sequence) {
      if (seen.has(id)) {
        throw new RangeError(`corner block list repeats module ${id}`);
      }
      seen.add(id);
    }
    const expected = Math.max(0, this.sequence.length - 1);
    const rawOrientations = orientations ?? [];
    const rawJunctions = junctions ?? [];
    if (rawOrientations.length !== expected) {
      throw new RangeError(
        `orientations must have length ${expected} for ${this.sequence.length} modules`,
      );
    }
    if (rawJunctions.length !== expected) {
      throw new RangeError(
        `junctions must have length ${expected} for ${this.sequence.length} modules`,
      );
    }
    this.orientations = rawOrientations.map((value, index) =>
      readOrientation(value, `orientations[${index}]`),
    );
    this.junctions = rawJunctions.map((value, index) =>
      readJunction(value, `junctions[${index}]`),
    );
    this.softAspectRatios = options.softAspectRatios;
    if (modules !== undefined) {
      this.setModules(modules);
    }
  }

  /**
   * O(n): random permutation `S` with random orientations and zero covered T-junctions. The
   * encoding is always decodeable and gives the annealer a sparse starting topology.
   */
  static initial(
    modules: readonly FloorplanModuleInput[],
    options: CornerBlockListInitOptions = {},
  ): CornerBlockList {
    const normalized = normalizeModules(modules, options.softAspectRatios);
    const ids = normalized.map((module) => module.id);
    const rng = resolveRandomSource(options.rng);
    shuffle(ids, rng);
    const orientations: CornerBlockOrientation[] = [];
    const junctions: number[] = [];
    for (let index = 0; index + 1 < ids.length; index++) {
      orientations.push(rng.next() < 0.5 ? 0 : 1);
      junctions.push(0);
    }
    return new CornerBlockList(ids, orientations, junctions, modules, {
      softAspectRatios: options.softAspectRatios,
    });
  }

  /** O(n): returns a copy that evolves independently. */
  clone(): CornerBlockList {
    return new CornerBlockList(
      [...this.sequence],
      [...this.orientations],
      [...this.junctions],
      this.storedModules,
      { softAspectRatios: this.softAspectRatios },
    );
  }

  /** O(n): snapshot of the block sequence. */
  sequenceArray(): string[] {
    return [...this.sequence];
  }

  /** O(n): snapshot of the orientation list. */
  orientationsArray(): CornerBlockOrientation[] {
    return [...this.orientations];
  }

  /** O(n): snapshot of the T-junction counts. */
  junctionsArray(): number[] {
    return [...this.junctions];
  }

  /** O(n k log k): stores a module snapshot and checks that S is a permutation of its ids. */
  setModules(modules: readonly FloorplanModuleInput[]): void {
    const normalized = normalizeModules(modules, this.softAspectRatios);
    const ids = normalized.map((module) => module.id);
    assertPermutationOfModules(this.sequence, ids, "corner block sequence");
    this.storedModules = normalized;
  }

  /** O(1): swaps two entries of S and returns an O(1) undo closure. */
  swapSequenceEntries(i: number, j: number): RepresentationUndo {
    const a = readIndex(i, "i", this.sequence.length);
    const b = readIndex(j, "j", this.sequence.length);
    const swap = this.sequence[a];
    this.sequence[a] = this.sequence[b];
    this.sequence[b] = swap;
    return (): void => {
      const back = this.sequence[a];
      this.sequence[a] = this.sequence[b];
      this.sequence[b] = back;
    };
  }

  /** O(1): flips one orientation bit and returns an O(1) undo closure. */
  flipOrientation(index: number): RepresentationUndo {
    const i = readIndex(index, "index", this.orientations.length);
    this.orientations[i] = this.orientations[i] === 0 ? 1 : 0;
    return (): void => {
      this.orientations[i] = this.orientations[i] === 0 ? 1 : 0;
    };
  }

  /** O(1): replaces a T-junction count and returns an O(1) undo closure. */
  setJunction(index: number, value: number): RepresentationUndo {
    const i = readIndex(index, "index", this.junctions.length);
    const next = readJunction(value, "value");
    const previous = this.junctions[i];
    this.junctions[i] = next;
    return (): void => {
      this.junctions[i] = previous;
    };
  }

  /**
   * O(1): proposes a random CBL move (sequence swap, orientation flip, or T count +/- 1) and
   * returns its inverse closure. Returns `null` when fewer than two modules exist.
   */
  move(rng?: RandomSource | number): RepresentationUndo | null {
    const n = this.sequence.length;
    if (n < 2) {
      return null;
    }
    const source = resolveRandomSource(rng);
    const kind = Math.floor(source.next() * 3);
    if (kind === 0) {
      const i = Math.floor(source.next() * n);
      let j = Math.floor(source.next() * (n - 1));
      if (j >= i) {
        j++;
      }
      return this.swapSequenceEntries(i, j);
    }
    if (kind === 1) {
      const index = Math.floor(source.next() * this.orientations.length);
      return this.flipOrientation(index);
    }
    const index = Math.floor(source.next() * this.junctions.length);
    const previous = this.junctions[index];
    let delta: number;
    if (previous === 0) {
      delta = 1;
    } else {
      delta = source.next() < 0.5 ? -1 : 1;
    }
    return this.setJunction(index, Math.max(0, previous + delta));
  }

  /** O(n): appends a module at the end of S with the supplied orientation and T count. */
  append(
    id: string,
    orientation: CornerBlockOrientation = 0,
    junctions = 0,
  ): void {
    if (this.sequence.includes(id)) {
      throw new RangeError(`corner block list already contains module ${id}`);
    }
    const wasEmpty = this.sequence.length === 0;
    this.sequence.push(id);
    if (!wasEmpty) {
      this.orientations.push(readOrientation(orientation, "orientation"));
      this.junctions.push(readJunction(junctions, "junctions"));
    }
  }

  /** O(n): removes a module and its associated orientation/T entries. */
  remove(id: string): boolean {
    const index = this.sequence.indexOf(id);
    if (index < 0) {
      return false;
    }
    this.sequence.splice(index, 1);
    if (this.sequence.length === 0) {
      this.orientations = [];
      this.junctions = [];
    } else if (index === 0) {
      this.orientations.shift();
      this.junctions.shift();
    } else {
      this.orientations.splice(index - 1, 1);
      this.junctions.splice(index - 1, 1);
    }
    return true;
  }

  /**
   * O(n + B): decodes the corner block list with Hong et al.'s staircase-stack placement. Out-of-
   * range T counts are clamped to the available stack size, so every structural CBL decodes to a
   * non-overlapping placement.
   */
  decode(
    modulesOrOptions?: readonly FloorplanModuleInput[] | CornerBlockDecodeOptions,
    maybeOptions?: CornerBlockDecodeOptions,
  ): DecodedPacking {
    let modulesInput: readonly FloorplanModuleInput[] | undefined;
    let options: CornerBlockDecodeOptions;
    if (Array.isArray(modulesOrOptions)) {
      modulesInput = modulesOrOptions as readonly FloorplanModuleInput[];
      options = maybeOptions ?? {};
    } else {
      modulesInput = this.storedModules;
      options = (modulesOrOptions as CornerBlockDecodeOptions | undefined) ?? {};
    }
    if (modulesInput === undefined) {
      throw new RangeError(
        "CornerBlockList has no stored modules; pass modules to decode()",
      );
    }
    const modules = normalizeModules(
      modulesInput,
      options.softAspectRatios ?? this.softAspectRatios,
    );
    const ids = modules.map((module) => module.id);
    assertPermutationOfModules(this.sequence, ids, "corner block sequence");
    if (modules.length === 0) {
      return { width: 0, height: 0, area: 0, positions: [] };
    }
    const boxes = new Map<string, Box>();
    for (const module of modules) {
      const shape = pickModuleShape(module);
      boxes.set(module.id, {
        id: module.id,
        w: shape.w,
        h: shape.h,
        x: 0,
        y: 0,
      });
    }
    const hi = new DoublyLinkedList<Box>();
    const vi = new DoublyLinkedList<Box>();
    for (let step = 0; step < this.sequence.length; step++) {
      const id = this.sequence[step];
      const box = boxes.get(id) as Box;
      box.x = 0;
      box.y = 0;
      const direction: CornerBlockOrientation =
        step === 0 ? 0 : this.orientations[step - 1];
      const covered = step === 0 ? 0 : this.junctions[step - 1];
      const stack = direction === 1 ? hi : vi;
      const count = Math.min(covered + 1, stack.size);
      const relevant: Box[] = [];
      for (let index = 0; index < count; index++) {
        relevant.push(stack.shift() as Box);
      }
      if (direction === 1) {
        // Horizontal insertion: determine y from the remaining Hi stack, then x from overlap.
        if (hi.size === 0) {
          box.y = 0;
        } else {
          let minY = Number.POSITIVE_INFINITY;
          for (const other of relevant) {
            if (other.y < minY) minY = other.y;
          }
          box.y = minY;
        }
        let x = 0;
        for (const other of relevant) {
          if (intersectsVertical(box, other)) {
            x = Math.max(x, other.x + other.w);
          }
        }
        box.x = x;
        let addToVi = true;
        for (const other of relevant) {
          if (isBelow(box, other, false)) {
            addToVi = false;
            break;
          }
        }
        if (addToVi) {
          vi.unshift(box);
        }
        hi.unshift(box);
        for (let index = relevant.length - 1; index >= 0; index--) {
          const other = relevant[index];
          if (!isLeftOf(other, box, true)) {
            hi.unshift(other);
          }
        }
      } else {
        // Vertical insertion: determine x from the remaining Vi stack, then y from overlap.
        if (vi.size === 0) {
          box.x = 0;
        } else {
          let minX = Number.POSITIVE_INFINITY;
          for (const other of relevant) {
            if (other.x < minX) minX = other.x;
          }
          box.x = minX;
        }
        let y = 0;
        for (const other of relevant) {
          if (intersectsHorizontal(box, other)) {
            y = Math.max(y, other.y + other.h);
          }
        }
        box.y = y;
        let addToHi = true;
        for (const other of relevant) {
          if (isLeftOf(box, other, false)) {
            addToHi = false;
            break;
          }
        }
        if (addToHi) {
          hi.unshift(box);
        }
        vi.unshift(box);
        for (let index = relevant.length - 1; index >= 0; index--) {
          const other = relevant[index];
          if (!isBelow(other, box, true)) {
            vi.unshift(other);
          }
        }
      }
    }
    const placements: FloorplanPlacement[] = [];
    let width = 0;
    let height = 0;
    for (const module of modules) {
      const box = boxes.get(module.id) as Box;
      placements.push({
        id: box.id,
        x: box.x,
        y: box.y,
        w: box.w,
        h: box.h,
      });
      width = Math.max(width, box.x + box.w);
      height = Math.max(height, box.y + box.h);
    }
    return { width, height, area: width * height, positions: placements };
  }

  /** O(n): structural validation plus optional module-id agreement. */
  validate(modules?: readonly FloorplanModuleInput[]): true | string {
    try {
      const seen = new Set<string>();
      for (const id of this.sequence) {
        if (typeof id !== "string" || id.length === 0) {
          return "sequence entries must be non-empty module ids";
        }
        if (seen.has(id)) {
          return `sequence repeats module ${id}`;
        }
        seen.add(id);
      }
      if (this.orientations.length !== Math.max(0, this.sequence.length - 1)) {
        return "orientations length does not match sequence";
      }
      if (this.junctions.length !== Math.max(0, this.sequence.length - 1)) {
        return "junctions length does not match sequence";
      }
      for (const orientation of this.orientations) {
        if (orientation !== 0 && orientation !== 1) {
          return "orientations must contain 0 or 1";
        }
      }
      for (const count of this.junctions) {
        if (!Number.isInteger(count) || count < 0) {
          return "junctions must contain non-negative integers";
        }
      }
      let moduleList = modules;
      if (moduleList === undefined && this.storedModules !== undefined) {
        moduleList = this.storedModules;
      }
      if (moduleList !== undefined) {
        assertPermutationOfModules(
          this.sequence,
          moduleList.map((module) => module.id),
          "corner block sequence",
        );
      }
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    return true;
  }

  /** O(n): plain JSON-friendly state. */
  toJSON(): {
    sequence: string[];
    orientations: CornerBlockOrientation[];
    junctions: number[];
  } {
    return {
      sequence: [...this.sequence],
      orientations: [...this.orientations],
      junctions: [...this.junctions],
    };
  }

  /** O(n): serialized corner block list. */
  serialize(): string {
    return serializeRecord("CornerBlockList", this.toJSON());
  }

  /** O(n): restores a corner block list from serialization. */
  static deserialize(
    json: unknown,
    modules?: readonly FloorplanModuleInput[],
    options: { softAspectRatios?: readonly number[] } = {},
  ): CornerBlockList {
    const record = parseSerialized(json, "CornerBlockList");
    const rawSequence = readArray(record, "sequence");
    const sequence: string[] = [];
    for (let index = 0; index < rawSequence.length; index++) {
      const item = rawSequence[index];
      if (typeof item !== "string" || item.length === 0) {
        throw new TypeError(`sequence[${index}] must be a non-empty string`);
      }
      sequence.push(item);
    }
    const rawOrientations = readArray(record, "orientations");
    const orientations: CornerBlockOrientation[] = [];
    for (let index = 0; index < rawOrientations.length; index++) {
      const value = readInteger({ value: rawOrientations[index] }, "value");
      orientations.push(readOrientation(value, `orientations[${index}]`));
    }
    const rawJunctions = readArray(record, "junctions");
    const junctions: number[] = [];
    for (let index = 0; index < rawJunctions.length; index++) {
      const value = readInteger({ value: rawJunctions[index] }, "value");
      junctions.push(readJunction(value, `junctions[${index}]`));
    }
    return new CornerBlockList(sequence, orientations, junctions, modules, options);
  }

  /** O(n): rebuilds a corner block list from a plain state object. */
  static fromJSON(
    state: {
      sequence: readonly string[];
      orientations?: readonly CornerBlockOrientation[];
      junctions?: readonly number[];
    },
    modules?: readonly FloorplanModuleInput[],
    options: { softAspectRatios?: readonly number[] } = {},
  ): CornerBlockList {
    if (
      state === null ||
      typeof state !== "object" ||
      !Array.isArray(state.sequence)
    ) {
      throw new TypeError("corner block state must have a sequence array");
    }
    return new CornerBlockList(
      state.sequence,
      state.orientations,
      state.junctions,
      modules,
      options,
    );
  }
}

/** Alias for the mosaic representation. */
export { CornerBlockList as MosaicFloorplan };
