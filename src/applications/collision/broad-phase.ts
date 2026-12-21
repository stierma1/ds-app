import { ArrayList } from "../../lists/index.ts";
import { Octree } from "../../quadtrees/index.ts";
import { BVH } from "../../r-trees/index.ts";
import { SpatialHash } from "../../spatial/index.ts";
import {
  aabbIntersects,
  expandAabb,
  pointInAabb,
  unionAabb,
} from "./math.ts";
import type {
  Aabb,
  BvhBuildKind,
  BroadPhaseKind,
  Vec3,
} from "./types.ts";

/** One body footprint passed to a broad phase. `seq` is its stable insertion order. */
export interface BroadPhaseEntry {
  readonly id: string;
  readonly seq: number;
  readonly aabb: Aabb;
}

/** Common contract of the broad-phase implementations. */
export interface BroadPhase {
  readonly kind: BroadPhaseKind;
  update(entries: readonly BroadPhaseEntry[]): Array<[string, string]>;
  clear(): void;
  validate(): true | string;
}

interface PairAccumulator {
  readonly pairs: Map<string, [number, number]>;
}

function pairAccumulator(): PairAccumulator {
  return { pairs: new Map() };
}

function pairKey(seqA: number, seqB: number): string {
  return seqA < seqB ? `${seqA}:${seqB}` : `${seqB}:${seqA}`;
}

function addPair(
  accumulator: PairAccumulator,
  seqA: number,
  seqB: number,
): void {
  if (seqA === seqB) {
    return;
  }
  const key = pairKey(seqA, seqB);
  if (!accumulator.pairs.has(key)) {
    accumulator.pairs.set(
      key,
      seqA < seqB ? [seqA, seqB] : [seqB, seqA],
    );
  }
}

function finalizePairs(
  accumulator: PairAccumulator,
  entries: readonly BroadPhaseEntry[],
): Array<[string, string]> {
  const idBySeq = new Map<number, string>();
  for (const entry of entries) {
    idBySeq.set(entry.seq, entry.id);
  }
  const ordered = [...accumulator.pairs.values()].sort(
    (a, b) => a[0] - b[0] || a[1] - b[1],
  );
  const result: Array<[string, string]> = [];
  for (const [seqA, seqB] of ordered) {
    const idA = idBySeq.get(seqA);
    const idB = idBySeq.get(seqB);
    if (idA !== undefined && idB !== undefined) {
      result.push([idA, idB]);
    }
  }
  return result;
}

function boundsCenter(aabb: Aabb): Vec3 {
  return [
    (aabb.min[0] + aabb.max[0]) * 0.5,
    (aabb.min[1] + aabb.max[1]) * 0.5,
    (aabb.min[2] + aabb.max[2]) * 0.5,
  ];
}

function centreEquals(a: Vec3, b: Vec3): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

function parseBoundsValue(value: Aabb, name: string): Aabb {
  const min = value.min;
  const max = value.max;
  for (let axis = 0; axis < 3; axis++) {
    if (
      !Number.isFinite(min[axis]) ||
      !Number.isFinite(max[axis]) ||
      (min[axis] as number) > (max[axis] as number)
    ) {
      throw new RangeError(`${name} must be a finite closed AABB`);
    }
  }
  return value;
}

/** O(n²): all-pairs AABB scan; the differential reference broad phase. */
export class BruteBroadPhase implements BroadPhase {
  readonly kind: BroadPhaseKind = "brute";
  private readonly tolerance: number;
  private entries: readonly BroadPhaseEntry[] = [];

  constructor(tolerance = 1e-9) {
    this.tolerance = tolerance;
  }

  /** O(n²): every overlapping pair. */
  update(entries: readonly BroadPhaseEntry[]): Array<[string, string]> {
    this.entries = entries;
    const accumulator = pairAccumulator();
    for (let i = 0; i < entries.length; i++) {
      const a = entries[i] as BroadPhaseEntry;
      for (let j = i + 1; j < entries.length; j++) {
        const b = entries[j] as BroadPhaseEntry;
        if (aabbIntersects(a.aabb, b.aabb, this.tolerance)) {
          addPair(accumulator, a.seq, b.seq);
        }
      }
    }
    return finalizePairs(accumulator, entries);
  }

  clear(): void {
    this.entries = [];
  }

  validate(): true | string {
    return true;
  }
}

interface SweepEndpoint {
  readonly id: string;
  readonly seq: number;
  readonly isStart: boolean;
  value: number;
}

function compareEndpoints(a: SweepEndpoint, b: SweepEndpoint): number {
  if (a.value !== b.value) {
    return a.value - b.value;
  }
  if (a.isStart !== b.isStart) {
    // Closed intervals: a start at x precedes an end at x so touching boxes pair.
    return a.isStart ? -1 : 1;
  }
  return a.seq - b.seq;
}

/**
 * Sweep-and-prune broad phase over three Part 1 `ArrayList` endpoint lists.
 *
 * Each frame updates endpoint coordinates in place and re-sorts by insertion sort, which is
 * O(n + inversions) and therefore near-linear when objects move little between frames. The sweep
 * over one axis emits O(n + axis-overlaps) events and tests the other two axes. Objects entering or
 * leaving the scene rebuild the affected axis in O(n log n).
 */
export class SweepAndPruneBroadPhase implements BroadPhase {
  readonly kind: BroadPhaseKind = "sweep-and-prune";
  private readonly tolerance: number;
  private readonly axes: ArrayList<SweepEndpoint>[] = [
    new ArrayList<SweepEndpoint>(),
    new ArrayList<SweepEndpoint>(),
    new ArrayList<SweepEndpoint>(),
  ];
  private readonly endpointMap = new Map<string, SweepEndpoint[]>();
  private previous = new Map<string, BroadPhaseEntry>();
  private initialized = false;
  private _lastSwaps = 0;

  constructor(tolerance = 1e-9) {
    this.tolerance = tolerance;
  }

  /** O(1): adjacent endpoint swaps performed by the last insertion sort (coherence diagnostic). */
  get lastSwaps(): number {
    return this._lastSwaps;
  }

  /**
   * O(n + swaps + axis-overlaps) with coherence, O(n log n) when bodies enter/leave:
   * updates the endpoint lists and returns all pairs overlapping on all three axes.
   */
  update(entries: readonly BroadPhaseEntry[]): Array<[string, string]> {
    this._lastSwaps = 0;
    const pad = this.tolerance * 0.5;
    const current = new Map<string, BroadPhaseEntry>();
    for (const entry of entries) {
      current.set(entry.id, entry);
    }
    let removed = 0;
    for (const id of this.previous.keys()) {
      if (!current.has(id)) removed++;
    }
    const addedIds: string[] = [];
    for (const id of current.keys()) {
      if (!this.previous.has(id)) addedIds.push(id);
    }
    const rebuild =
      !this.initialized ||
      removed > 0 ||
      addedIds.length > Math.max(16, entries.length >> 2);
    if (rebuild) {
      this.endpointMap.clear();
      for (const entry of entries) {
        const endpoints: SweepEndpoint[] = [];
        for (let axis = 0; axis < 3; axis++) {
          endpoints.push(
            {
              id: entry.id,
              seq: entry.seq,
              isStart: true,
              value: (entry.aabb.min[axis] as number) - pad,
            },
            {
              id: entry.id,
              seq: entry.seq,
              isStart: false,
              value: (entry.aabb.max[axis] as number) + pad,
            },
          );
        }
        this.endpointMap.set(entry.id, endpoints);
      }
      for (let axis = 0; axis < 3; axis++) {
        const list = this.axes[axis] as ArrayList<SweepEndpoint>;
        list.clear();
        for (const entry of entries) {
          const endpoints = this.endpointMap.get(entry.id) as SweepEndpoint[];
          list.push(endpoints[axis * 2] as SweepEndpoint);
          list.push(endpoints[axis * 2 + 1] as SweepEndpoint);
        }
        list.sort(compareEndpoints);
      }
    } else {
      for (const id of addedIds) {
        const entry = current.get(id) as BroadPhaseEntry;
        const endpoints: SweepEndpoint[] = [];
        for (let axis = 0; axis < 3; axis++) {
          const start: SweepEndpoint = {
            id: entry.id,
            seq: entry.seq,
            isStart: true,
            value: (entry.aabb.min[axis] as number) - pad,
          };
          const end: SweepEndpoint = {
            id: entry.id,
            seq: entry.seq,
            isStart: false,
            value: (entry.aabb.max[axis] as number) + pad,
          };
          endpoints.push(start, end);
          (this.axes[axis] as ArrayList<SweepEndpoint>).push(start);
          (this.axes[axis] as ArrayList<SweepEndpoint>).push(end);
        }
        this.endpointMap.set(id, endpoints);
      }
      for (const entry of entries) {
        const endpoints = this.endpointMap.get(entry.id) as SweepEndpoint[];
        for (let axis = 0; axis < 3; axis++) {
          (endpoints[axis * 2] as SweepEndpoint).value = (entry.aabb.min[axis] as number) - pad;
          (endpoints[axis * 2 + 1] as SweepEndpoint).value = (entry.aabb.max[axis] as number) + pad;
        }
      }
      const useFullSort =
        addedIds.length > 0 && addedIds.length > Math.max(16, entries.length >> 3);
      for (let axis = 0; axis < 3; axis++) {
        const list = this.axes[axis] as ArrayList<SweepEndpoint>;
        if (useFullSort) {
          list.sort(compareEndpoints);
        } else {
          this.insertionSort(list);
        }
      }
    }
    this.previous = current;
    this.initialized = true;
    return this.sweep(entries);
  }

  private insertionSort(list: ArrayList<SweepEndpoint>): void {
    const length = list.size;
    for (let i = 1; i < length; i++) {
      const current = list.get(i) as SweepEndpoint;
      let j = i - 1;
      while (j >= 0) {
        const previous = list.get(j) as SweepEndpoint;
        if (compareEndpoints(previous, current) <= 0) {
          break;
        }
        list.set(j + 1, previous);
        j--;
        this._lastSwaps++;
      }
      list.set(j + 1, current);
    }
  }

  private sweep(entries: readonly BroadPhaseEntry[]): Array<[string, string]> {
    const accumulator = pairAccumulator();
    const entryById = new Map<string, BroadPhaseEntry>();
    for (const entry of entries) {
      entryById.set(entry.id, entry);
    }
    const active = new Map<string, BroadPhaseEntry>();
    const list = this.axes[0] as ArrayList<SweepEndpoint>;
    for (let index = 0; index < list.size; index++) {
      const endpoint = list.get(index) as SweepEndpoint;
      const entry = entryById.get(endpoint.id);
      if (entry === undefined) {
        continue;
      }
      if (endpoint.isStart) {
        for (const [otherId, other] of active) {
          if (
            otherId !== endpoint.id &&
            aabbIntersects(entry.aabb, other.aabb, this.tolerance)
          ) {
            addPair(accumulator, entry.seq, other.seq);
          }
        }
        active.set(endpoint.id, entry);
      } else {
        active.delete(endpoint.id);
      }
    }
    return finalizePairs(accumulator, entries);
  }

  clear(): void {
    for (const list of this.axes) {
      list.clear();
    }
    this.endpointMap.clear();
    this.previous.clear();
    this.initialized = false;
    this._lastSwaps = 0;
  }

  validate(): true | string {
    if (!this.initialized && this.previous.size === 0) {
      return true;
    }
    if (this.endpointMap.size !== this.previous.size) {
      return "sweep-and-prune endpoint map does not match the previous entries";
    }
    for (let axis = 0; axis < 3; axis++) {
      const list = this.axes[axis] as ArrayList<SweepEndpoint>;
      const listCheck = list.validate();
      if (listCheck !== true) {
        return `sweep-and-prune axis ${axis}: ${listCheck}`;
      }
      if (list.size !== this.previous.size * 2) {
        return `sweep-and-prune axis ${axis} has ${list.size} endpoints for ${this.previous.size} entries`;
      }
      let previous: SweepEndpoint | null = null;
      for (let index = 0; index < list.size; index++) {
        const current = list.get(index) as SweepEndpoint;
        if (previous !== null && compareEndpoints(previous, current) > 0) {
          return `sweep-and-prune axis ${axis} is not sorted`;
        }
        previous = current;
      }
    }
    return true;
  }
}

/** Options shared by the centre-indexed broad phases. */
export interface CentreIndexOptions {
  readonly tolerance?: number;
  readonly cellSize?: number;
  readonly octreeBounds?: Aabb;
  readonly octreeMaxDepth?: number;
  readonly octreeLeafCapacity?: number;
}

/**
 * Uniform-grid / spatial-hash broad phase backed by Part 15 `SpatialHash`.
 *
 * Boxes are indexed by centres in a cell grid whose edge length is at least the largest box extent.
 * Two overlapping boxes then have centres at most one cell length apart per axis, so querying each
 * box AABB expanded by the largest extent touches at most 4³ = 64 cells and finds every candidate.
 * Incremental updates delete/insert only the bodies whose centre moved; a changed cell size (when
 * the largest extent grows) rebuilds in O(n). Expected cost: O(n + candidates).
 */
export class SpatialHashBroadPhase implements BroadPhase {
  readonly kind: BroadPhaseKind = "spatial-hash";
  private readonly tolerance: number;
  private readonly configuredCellSize?: number;
  private hash: SpatialHash<string> | null = null;
  private cellSize = 0;
  private previous = new Map<string, { aabb: Aabb; center: Vec3; seq: number }>();
  private count = 0;
  private lastMaxExtent = 0;

  constructor(options: CentreIndexOptions = {}) {
    this.tolerance = options.tolerance ?? 1e-9;
    const cellSize = options.cellSize;
    if (cellSize !== undefined) {
      if (typeof cellSize !== "number" || !Number.isFinite(cellSize)) {
        throw new TypeError("cellSize must be a finite number");
      }
      if (cellSize <= 0) {
        throw new RangeError("cellSize must be positive");
      }
      this.configuredCellSize = cellSize;
    }
  }

  /** O(1): cell size in use after the last update. */
  get activeCellSize(): number {
    return this.cellSize;
  }

  /** O(n) expected: rebuilds or incrementally updates the spatial hash and queries candidates. */
  update(entries: readonly BroadPhaseEntry[]): Array<[string, string]> {
    let maxExtent = 0;
    for (const entry of entries) {
      const aabb = entry.aabb;
      const extent = Math.max(
        aabb.max[0] - aabb.min[0],
        aabb.max[1] - aabb.min[1],
        aabb.max[2] - aabb.min[2],
      );
      if (extent > maxExtent) maxExtent = extent;
    }
    this.lastMaxExtent = maxExtent;
    let targetCellSize = this.configuredCellSize ?? Math.max(maxExtent, 1);
    if (
      this.configuredCellSize === undefined &&
      this.cellSize > 0 &&
      targetCellSize < this.cellSize
    ) {
      // Never shrink: keeping a previously larger cell avoids a rebuild when the largest box
      // shrinks slightly on one frame.
      targetCellSize = this.cellSize;
    }
    if (
      this.hash === null ||
      Math.abs(targetCellSize - this.cellSize) > 1e-12
    ) {
      this.cellSize = targetCellSize;
      this.hash = new SpatialHash<string>({ dimensions: 3, cellSize: this.cellSize });
      this.previous.clear();
      for (const entry of entries) {
        const center = boundsCenter(entry.aabb);
        this.hash.insert(center, entry.id);
        this.previous.set(entry.id, { aabb: entry.aabb, center, seq: entry.seq });
      }
      this.count = entries.length;
    } else {
      const hash = this.hash;
      const currentIds = new Set<string>();
      for (const entry of entries) {
        currentIds.add(entry.id);
        const center = boundsCenter(entry.aabb);
        const old = this.previous.get(entry.id);
        if (old === undefined) {
          hash.insert(center, entry.id);
          this.previous.set(entry.id, { aabb: entry.aabb, center, seq: entry.seq });
        } else {
          if (!centreEquals(old.center, center)) {
            hash.delete(old.center, entry.id);
            hash.insert(center, entry.id);
          }
          old.aabb = entry.aabb;
          old.center = center;
          old.seq = entry.seq;
        }
      }
      for (const [id, old] of this.previous) {
        if (!currentIds.has(id)) {
          hash.delete(old.center, id);
          this.previous.delete(id);
        }
      }
      this.count = entries.length;
    }
    const accumulator = pairAccumulator();
    const entryById = new Map<string, BroadPhaseEntry>();
    for (const entry of entries) {
      entryById.set(entry.id, entry);
    }
    const expansion = this.lastMaxExtent;
    for (const entry of entries) {
      const query = expandAabb(entry.aabb, expansion);
      const found = (this.hash as SpatialHash<string>).search(query);
      for (const otherId of found) {
        if (otherId === entry.id) continue;
        const other = entryById.get(otherId);
        if (
          other !== undefined &&
          aabbIntersects(entry.aabb, other.aabb, this.tolerance)
        ) {
          addPair(accumulator, entry.seq, other.seq);
        }
      }
    }
    return finalizePairs(accumulator, entries);
  }

  clear(): void {
    this.hash?.clear();
    this.hash = null;
    this.cellSize = 0;
    this.previous.clear();
    this.count = 0;
    this.lastMaxExtent = 0;
  }

  validate(): true | string {
    if (this.hash === null) {
      return true;
    }
    if (this.hash.size !== this.count) {
      return `spatial hash holds ${this.hash.size} entries for ${this.count} bodies`;
    }
    const check = this.hash.validate();
    if (check !== true) {
      return `spatial hash: ${check}`;
    }
    for (const [id, state] of this.previous) {
      if (!this.hash.search({ min: state.center, max: state.center }).includes(id)) {
        return `spatial hash is missing body ${id}`;
      }
    }
    return true;
  }
}

/**
 * Loose octree broad phase backed by Part 18 `Octree`.
 *
 * Object centres are indexed in an octree universe that grows to cover the scene (a fixed
 * `octreeBounds` pins it). Treating each object as a loose cell of half its largest extent lets one
 * centre entry represent the object; an AABB search expanded by the largest object extent finds
 * every overlapping candidate. Expected cost: O(n + cells visited + candidates).
 */
export class OctreeBroadPhase implements BroadPhase {
  readonly kind: BroadPhaseKind = "octree";
  private readonly tolerance: number;
  private readonly fixedBounds?: Aabb;
  private readonly maxDepth: number;
  private readonly leafCapacity: number;
  private octree: Octree<string> | null = null;
  private universe: Aabb | null = null;
  private previous = new Map<string, { aabb: Aabb; center: Vec3; seq: number }>();
  private count = 0;
  private lastMaxExtent = 0;

  constructor(options: CentreIndexOptions = {}) {
    this.tolerance = options.tolerance ?? 1e-9;
    this.fixedBounds = options.octreeBounds === undefined
      ? undefined
      : parseBoundsValue(options.octreeBounds, "octreeBounds");
    const maxDepth = options.octreeMaxDepth ?? 12;
    if (!Number.isInteger(maxDepth) || maxDepth < 0 || maxDepth > 30) {
      throw new RangeError("octreeMaxDepth must be an integer between 0 and 30");
    }
    const leafCapacity = options.octreeLeafCapacity ?? 8;
    if (!Number.isInteger(leafCapacity) || leafCapacity < 1) {
      throw new RangeError("octreeLeafCapacity must be a positive integer");
    }
    this.maxDepth = maxDepth;
    this.leafCapacity = leafCapacity;
  }

  /** O(1): octree universe in use, if built. */
  get universeBounds(): Aabb | null {
    return this.universe;
  }

  private requiredUniverse(entries: readonly BroadPhaseEntry[]): Aabb {
    if (this.fixedBounds !== undefined) {
      return this.fixedBounds;
    }
    if (entries.length === 0) {
      return { min: [-1, -1, -1], max: [1, 1, 1] };
    }
    let bounds = (entries[0] as BroadPhaseEntry).aabb;
    for (let index = 1; index < entries.length; index++) {
      bounds = unionAabb(bounds, (entries[index] as BroadPhaseEntry).aabb);
    }
    // Guard against a degenerate universe when every body has zero extent on an axis.
    const min: Vec3 = [
      bounds.min[0] === bounds.max[0] ? bounds.min[0] - 1 : bounds.min[0],
      bounds.min[1] === bounds.max[1] ? bounds.min[1] - 1 : bounds.min[1],
      bounds.min[2] === bounds.max[2] ? bounds.min[2] - 1 : bounds.min[2],
    ];
    const max: Vec3 = [
      bounds.max[0] === bounds.min[0] ? bounds.max[0] + 1 : bounds.max[0],
      bounds.max[1] === bounds.min[1] ? bounds.max[1] + 1 : bounds.max[1],
      bounds.max[2] === bounds.min[2] ? bounds.max[2] + 1 : bounds.max[2],
    ];
    return { min, max };
  }

  /** O(n + cells + candidates) expected: updates or rebuilds the octree and queries candidates. */
  update(entries: readonly BroadPhaseEntry[]): Array<[string, string]> {
    let maxExtent = 0;
    for (const entry of entries) {
      const aabb = entry.aabb;
      const extent = Math.max(
        aabb.max[0] - aabb.min[0],
        aabb.max[1] - aabb.min[1],
        aabb.max[2] - aabb.min[2],
      );
      if (extent > maxExtent) maxExtent = extent;
    }
    this.lastMaxExtent = maxExtent;
    const required = this.requiredUniverse(entries);
    let rebuild = this.octree === null;
    if (this.octree !== null && this.fixedBounds === undefined) {
      for (const entry of entries) {
        const center = boundsCenter(entry.aabb);
        if (this.universe === null || !pointInAabb(center, this.universe)) {
          rebuild = true;
          break;
        }
      }
    }
    if (rebuild) {
      const universe = this.fixedBounds ?? required;
      for (const entry of entries) {
        const center = boundsCenter(entry.aabb);
        if (!pointInAabb(center, universe)) {
          throw new RangeError(
            `body ${entry.id} lies outside the octree universe`,
          );
        }
      }
      const octree = new Octree<string>({
        dimensions: 3,
        bounds: { min: universe.min, max: universe.max },
        maxDepth: this.maxDepth,
        leafCapacity: this.leafCapacity,
      });
      this.universe = universe;
      this.previous.clear();
      for (const entry of entries) {
        const center = boundsCenter(entry.aabb);
        octree.insert(center, entry.id);
        this.previous.set(entry.id, { aabb: entry.aabb, center, seq: entry.seq });
      }
      this.octree = octree;
      this.count = entries.length;
    } else {
      const octree = this.octree as Octree<string>;
      const currentIds = new Set<string>();
      for (const entry of entries) {
        currentIds.add(entry.id);
        const center = boundsCenter(entry.aabb);
        const old = this.previous.get(entry.id);
        if (old === undefined) {
          octree.insert(center, entry.id);
          this.previous.set(entry.id, { aabb: entry.aabb, center, seq: entry.seq });
        } else {
          if (!centreEquals(old.center, center)) {
            octree.delete(old.center, entry.id);
            octree.insert(center, entry.id);
          }
          old.aabb = entry.aabb;
          old.center = center;
          old.seq = entry.seq;
        }
      }
      for (const [id, old] of this.previous) {
        if (!currentIds.has(id)) {
          octree.delete(old.center, id);
          this.previous.delete(id);
        }
      }
      this.count = entries.length;
    }
    const accumulator = pairAccumulator();
    const entryById = new Map<string, BroadPhaseEntry>();
    for (const entry of entries) {
      entryById.set(entry.id, entry);
    }
    const expansion = this.lastMaxExtent;
    const octree = this.octree as Octree<string>;
    for (const entry of entries) {
      const query = expandAabb(entry.aabb, expansion);
      const found = octree.search(query);
      for (const otherId of found) {
        if (otherId === entry.id) continue;
        const other = entryById.get(otherId);
        if (
          other !== undefined &&
          aabbIntersects(entry.aabb, other.aabb, this.tolerance)
        ) {
          addPair(accumulator, entry.seq, other.seq);
        }
      }
    }
    return finalizePairs(accumulator, entries);
  }

  clear(): void {
    this.octree?.clear();
    this.octree = null;
    this.universe = null;
    this.previous.clear();
    this.count = 0;
    this.lastMaxExtent = 0;
  }

  validate(): true | string {
    if (this.octree === null) {
      return true;
    }
    if (this.octree.size !== this.count) {
      return `octree holds ${this.octree.size} entries for ${this.count} bodies`;
    }
    return this.octree.validate();
  }
}

/** Options for the BVH broad phase. */
export interface BvhBroadPhaseOptions {
  readonly tolerance?: number;
  readonly build?: BvhBuildKind;
  readonly leafSize?: number;
  readonly rebuildInterval?: number;
  readonly rebuildPairFactor?: number;
}

/**
 * BVH broad phase backed by Part 20 `BVH`.
 *
 * When the body set is unchanged the tree topology is kept and `refit` updates every box in O(n);
 * `selfOverlaps` then reports candidate pairs in O(n + p log p) typical. The tree is rebuilt in
 * O(n log n) when bodies enter/leave, after `rebuildInterval` refits, or when the pair count
 * exceeds `rebuildPairFactor * n` (a cheap proxy for degraded SAH quality).
 */
export class BvhBroadPhase implements BroadPhase {
  readonly kind: BroadPhaseKind = "bvh";
  private readonly tolerance: number;
  private readonly build: BvhBuildKind;
  private readonly leafSize: number;
  private readonly rebuildInterval: number;
  private readonly rebuildPairFactor: number;
  private bvh: BVH<string> | null = null;
  private previousIds: string[] = [];
  private refitsSinceBuild = 0;
  private needsRebuild = false;
  private _rebuilds = 0;

  constructor(options: BvhBroadPhaseOptions = {}) {
    this.tolerance = options.tolerance ?? 1e-9;
    this.build = options.build ?? "sah";
    if (!["sah", "median", "lbvh"].includes(this.build)) {
      throw new RangeError("bvh build must be sah, median, or lbvh");
    }
    const leafSize = options.leafSize ?? 4;
    if (!Number.isInteger(leafSize) || leafSize < 1) {
      throw new RangeError("bvhLeafSize must be a positive integer");
    }
    this.leafSize = leafSize;
    const rebuildInterval = options.rebuildInterval ?? 8;
    if (!Number.isInteger(rebuildInterval) || rebuildInterval < 1) {
      throw new RangeError("bvhRebuildInterval must be a positive integer");
    }
    this.rebuildInterval = rebuildInterval;
    const factor = options.rebuildPairFactor ?? 8;
    if (!Number.isFinite(factor) || factor <= 0) {
      throw new RangeError("bvhRebuildPairFactor must be positive");
    }
    this.rebuildPairFactor = factor;
  }

  /** O(1): number of topology builds performed so far. */
  get rebuilds(): number {
    return this._rebuilds;
  }

  /** O(1): number of refits since the last build. */
  get refits(): number {
    return this.refitsSinceBuild;
  }

  /** O(n) refit or O(n log n) build plus O(n + p log p) self-overlap traversal. */
  update(entries: readonly BroadPhaseEntry[]): Array<[string, string]> {
    const sameTopology =
      entries.length === this.previousIds.length &&
      entries.every((entry, index) => entry.id === this.previousIds[index]);
    let rebuild =
      this.bvh === null ||
      !sameTopology ||
      this.needsRebuild ||
      this.refitsSinceBuild >= this.rebuildInterval;
    if (rebuild) {
      this.bvh = new BVH<string>({
        dimensions: 3,
        build: this.build,
        leafSize: this.leafSize,
      });
      this.bvh.build(
        entries.map((entry) => [
          expandAabb(entry.aabb, this.tolerance * 0.5),
          entry.id,
        ] as const),
      );
      this.refitsSinceBuild = 0;
      this.needsRebuild = false;
      this._rebuilds++;
      rebuild = false;
    } else {
      (this.bvh as BVH<string>).refit(
        entries.map((entry) => [
          expandAabb(entry.aabb, this.tolerance * 0.5),
          entry.id,
        ] as const),
      );
      this.refitsSinceBuild++;
    }
    this.previousIds = entries.map((entry) => entry.id);
    const pairs = (this.bvh as BVH<string>).selfOverlaps();
    if (
      entries.length > 0 &&
      pairs.length > this.rebuildPairFactor * entries.length
    ) {
      this.needsRebuild = true;
    }
    const seqById = new Map<string, number>();
    for (const entry of entries) {
      seqById.set(entry.id, entry.seq);
    }
    const accumulator = pairAccumulator();
    for (const [a, b] of pairs) {
      const seqA = seqById.get(a);
      const seqB = seqById.get(b);
      if (seqA !== undefined && seqB !== undefined) {
        addPair(accumulator, seqA, seqB);
      }
    }
    return finalizePairs(accumulator, entries);
  }

  clear(): void {
    this.bvh?.clear();
    this.bvh = null;
    this.previousIds = [];
    this.refitsSinceBuild = 0;
    this.needsRebuild = false;
  }

  validate(): true | string {
    if (this.bvh === null) {
      return true;
    }
    if (this.bvh.size !== this.previousIds.length) {
      return `bvh holds ${this.bvh.size} entries for ${this.previousIds.length} bodies`;
    }
    return this.bvh.validate();
  }
}
