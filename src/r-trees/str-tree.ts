import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import type { Bounds, NearestResult, Point } from "../core/index.ts";
import {
  boxDistance,
  NearestCollector,
  pruneTolerance,
  sortCandidates,
  validateBounds,
  validateDimensions,
  validatePoint,
  validateRadius,
  withinRadius,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";

import {
  boundsEqual,
  boundsIntersect,
  strGroups,
  unionBounds,
} from "./geometry.ts";
import type {
  STRTree as STRTreeContract,
  STRTreeOptions,
} from "./types.ts";

const DEFAULT_MAX_ENTRIES = 8;

/** One packed entry in insertion order. */
interface STRRecord<T> {
  bounds: Bounds;
  value: T;
  seq: number;
}

/** One packed node. Leaves hold records; internal nodes hold children. */
interface STRNode<T> {
  bounds: Bounds;
  leaf: boolean;
  entries: STRRecord<T>[];
  children: STRNode<T>[];
}

/** O(1): validates the packed-tree options. */
function resolveSTROptions(
  options: STRTreeOptions | undefined,
): { dimensions: number; maxEntries: number } {
  if (options === null || typeof options !== "object") {
    throw new TypeError("STRTree requires a dimensions option");
  }
  const dimensions = validateDimensions(options.dimensions);
  const maxEntries = options.maxEntries ?? DEFAULT_MAX_ENTRIES;
  if (typeof maxEntries !== "number" || !Number.isInteger(maxEntries)) {
    throw new TypeError("maxEntries must be an integer");
  }
  if (maxEntries < 2) {
    throw new RangeError("maxEntries must be at least 2");
  }
  return { dimensions, maxEntries };
}

/** O(m·d): exact MBR of a non-empty list of boxes. */
function coverOf(boxes: readonly Bounds[]): Bounds {
  let bounds: Bounds = {
    min: [...(boxes[0] as Bounds).min],
    max: [...(boxes[0] as Bounds).max],
  };
  for (let index = 1; index < boxes.length; index++) {
    bounds = unionBounds(bounds, boxes[index] as Bounds);
  }
  return bounds;
}

/**
 * Packed Sort-Tile-Recursive R-tree. `build` (alias `bulkLoad`) sorts the entries by box center,
 * tiles them into slabs of whole leaves, and packs every level the same way, so all leaves sit at
 * one depth and every non-root node holds between `ceil(B / 2)` and `B` items. The packing is
 * static: `insert` and `delete` throw `UnsupportedError`; rebuild to change the contents.
 */
export class STRTree<T>
  extends ContainerBase<T>
  implements STRTreeContract<T>
{
  readonly dimensions: number;
  readonly maxEntries: number;

  private records: STRRecord<T>[] = [];
  private root: STRNode<T> | null = null;

  /** O(1): validates the dimension count and node capacity. */
  constructor(options: STRTreeOptions) {
    super();
    const resolved = resolveSTROptions(options);
    this.dimensions = resolved.dimensions;
    this.maxEntries = resolved.maxEntries;
  }

  /** O(n log n): validates a serialized packed tree and rebuilds it. Malformed input throws. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<STRTreeOptions>,
  ): STRTree<T> {
    const record = parseSerialized(json, "STRTree");
    const dimensions = readInteger(record, "dimensions");
    if (dimensions < 1) {
      throw new TypeError("dimensions must be a positive integer");
    }
    const maxEntries = readInteger(record, "maxEntries");
    if (maxEntries < 2) {
      throw new TypeError("maxEntries must be at least 2");
    }
    if (options !== undefined && (options === null || typeof options !== "object")) {
      throw new TypeError("STRTree deserialize options must be an object");
    }
    if (options?.dimensions !== undefined && options.dimensions !== dimensions) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const raw = readArray(record, "entries");
    const entries: Array<[Bounds, T]> = [];
    for (let index = 0; index < raw.length; index++) {
      const pair = raw[index];
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [bounds, value] pair`);
      }
      let bounds: Bounds;
      try {
        bounds = validateBounds(pair[0], dimensions);
      } catch (error) {
        const detail = error instanceof Error ? `: ${error.message}` : "";
        throw new TypeError(`entries[${index}][0] is invalid${detail}`);
      }
      entries.push([bounds, readValue<T>(pair[1], `entries[${index}][1]`)]);
    }
    const tree = new STRTree<T>({
      dimensions,
      maxEntries: options?.maxEntries ?? maxEntries,
    });
    tree.bulkLoad(entries);
    return tree;
  }

  /** O(h): number of node levels; zero when empty and one for a root leaf. */
  get height(): number {
    let height = 0;
    let node = this.root;
    while (node !== null) {
      height++;
      node = node.leaf ? null : (node.children[0] as STRNode<T>);
    }
    return height;
  }

  /** Always throws `UnsupportedError`: a packed STR tree is static. */
  insert(_bounds: Bounds, _value: T): void {
    throw new UnsupportedError(
      "STRTree is packed and static; rebuild it with build()",
    );
  }

  /** Always throws `UnsupportedError`: a packed STR tree is static. */
  delete(_bounds: Bounds, _value?: T): boolean {
    throw new UnsupportedError(
      "STRTree is packed and static; rebuild it with build()",
    );
  }

  /** O(n): discards every entry. */
  override clear(): void {
    this.records = [];
    this.root = null;
    this._size = 0;
    this.touch();
  }

  /** O(n): values in insertion order. */
  override toArray(): T[] {
    return this.records.map((record) => record.value);
  }

  /** O(n) to snapshot, O(1) per step; a rebuild invalidates live iterators. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /**
   * O(n log n): validates the whole input, then replaces the contents with a Sort-Tile-Recursive
   * packed tree. Invalid input leaves the current contents untouched.
   */
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void {
    const checked: STRRecord<T>[] = [];
    for (const pair of entries) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError("bulkLoad entries must be [bounds, value] pairs");
      }
      const bounds = validateBounds(pair[0], this.dimensions);
      assertDefined(pair[1], "value");
      checked.push({ bounds, value: pair[1], seq: checked.length });
    }
    this.records = checked;
    this._size = checked.length;
    this.root = this.pack(checked);
    this.touch();
  }

  /** Alias for `bulkLoad`. */
  build(entries: Iterable<readonly [Bounds, T]>): void {
    this.bulkLoad(entries);
  }

  /** O(log n + k) typical, O(n) worst, plus O(k log k) to restore insertion order. */
  search(bounds: Bounds): T[] {
    const query = validateBounds(bounds, this.dimensions);
    const found: STRRecord<T>[] = [];
    const stack: STRNode<T>[] = this.root === null ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as STRNode<T>;
      if (!boundsIntersect(node.bounds, query)) {
        continue;
      }
      if (node.leaf) {
        for (const entry of node.entries) {
          if (boundsIntersect(entry.bounds, query)) {
            found.push(entry);
          }
        }
      } else {
        stack.push(...node.children);
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((record) => record.value);
  }

  /** O(log n + k log k) typical: up to `k` entries nearest to `point` by box distance. */
  nearest(point: Point, k = 1): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0 || this.root === null) {
      return [];
    }
    const collector = new NearestCollector<T>(k);
    this.nearestNode(this.root, query, collector);
    return collector.results().map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** O(log n + k log k) typical: every entry whose box lies within `radius` of `point`. */
  range(point: Point, radius: number): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const limit = validateRadius(radius);
    const found: DistanceCandidate<T>[] = [];
    const stack: STRNode<T>[] = this.root === null ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as STRNode<T>;
      const distance = boxDistance(query, node.bounds);
      if (distance > limit && distance - limit > pruneTolerance(distance, limit)) {
        continue;
      }
      if (node.leaf) {
        for (const entry of node.entries) {
          const entryDistance = boxDistance(query, entry.bounds);
          if (withinRadius(entryDistance, limit)) {
            found.push({ value: entry.value, distance: entryDistance, seq: entry.seq });
          }
        }
      } else {
        stack.push(...node.children);
      }
    }
    return sortCandidates(found).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** O(n): serializes the options and entries in insertion order. */
  override serialize(): string {
    return serializeRecord("STRTree", {
      dimensions: this.dimensions,
      maxEntries: this.maxEntries,
      entries: this.records.map((record) => [
        { min: [...record.bounds.min], max: [...record.bounds.max] },
        record.value,
      ]),
    });
  }

  /**
   * O(n): checks the records (insertion order, defined values, valid boxes) and the packing
   * invariants: equal leaf depth, every node non-empty and at most `B` items, every non-root node
   * at least `ceil(B / 2)` items, exact MBRs, and that each record is stored exactly once.
   */
  override validate(): true | string {
    if (this.records.length !== this._size) {
      return `size is ${this._size} but ${this.records.length} entries are stored`;
    }
    for (let index = 0; index < this.records.length; index++) {
      const record = this.records[index] as STRRecord<T>;
      if (record.seq !== index) {
        return "entries are not in insertion order";
      }
      if (record.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validateBounds(record.bounds, this.dimensions);
      } catch (error) {
        return error instanceof Error ? error.message : "an entry has invalid bounds";
      }
    }
    if (this._size === 0) {
      return this.root === null ? true : "str-tree root is not empty";
    }
    if (this.root === null) {
      return "str-tree root is missing";
    }
    const minimum = Math.ceil(this.maxEntries / 2);
    const seen = new Set<STRRecord<T>>();
    let leafDepth = -1;
    const visit = (node: STRNode<T>, depth: number, isRoot: boolean): string | null => {
      const items = node.leaf ? node.entries.length : node.children.length;
      if (items === 0) {
        return "str-tree node is empty";
      }
      if (items > this.maxEntries) {
        return "str-tree node exceeds maxEntries";
      }
      if (!isRoot && items < minimum) {
        return "str-tree node is underfull";
      }
      if (node.leaf) {
        if (node.children.length !== 0) {
          return "str-tree leaf has children";
        }
        if (leafDepth < 0) {
          leafDepth = depth;
        } else if (leafDepth !== depth) {
          return "str-tree leaves are at different depths";
        }
        for (const entry of node.entries) {
          if (seen.has(entry)) {
            return "str-tree stores an entry more than once";
          }
          seen.add(entry);
        }
        if (!boundsEqual(coverOf(node.entries.map((entry) => entry.bounds)), node.bounds)) {
          return "str-tree leaf bounds do not cover exactly its entries";
        }
        return null;
      }
      if (node.entries.length !== 0) {
        return "str-tree internal node holds entries";
      }
      for (const child of node.children) {
        const failure = visit(child, depth + 1, false);
        if (failure !== null) {
          return failure;
        }
      }
      if (!boundsEqual(coverOf(node.children.map((child) => child.bounds)), node.bounds)) {
        return "str-tree internal bounds do not cover exactly its children";
      }
      return null;
    };
    const failure = visit(this.root, 0, true);
    if (failure !== null) {
      return failure;
    }
    if (seen.size !== this._size) {
      return `str-tree reaches ${seen.size} entries but size is ${this._size}`;
    }
    for (const record of this.records) {
      if (!seen.has(record)) {
        return "an entry is missing from the str-tree";
      }
    }
    return true;
  }

  /** O(n log n): packs leaves with STR tiling, then tiles each parent level the same way. */
  private pack(records: STRRecord<T>[]): STRNode<T> | null {
    if (records.length === 0) {
      return null;
    }
    let level: STRNode<T>[] = strGroups(
      records,
      this.dimensions,
      this.maxEntries,
      (record) => record.bounds,
      (record) => record.seq,
    ).map((group) => ({
      bounds: coverOf(group.map((record) => record.bounds)),
      leaf: true,
      entries: group,
      children: [],
    }));
    while (level.length > 1) {
      const position = new Map<STRNode<T>, number>();
      level.forEach((node, index) => position.set(node, index));
      level = strGroups(
        level,
        this.dimensions,
        this.maxEntries,
        (node) => node.bounds,
        (node) => position.get(node) as number,
      ).map((children) => ({
        bounds: coverOf(children.map((child) => child.bounds)),
        leaf: false,
        entries: [],
        children,
      }));
    }
    return level[0] as STRNode<T>;
  }

  private nearestNode(
    node: STRNode<T>,
    point: Point,
    collector: NearestCollector<T>,
  ): void {
    const distance = boxDistance(point, node.bounds);
    if (
      collector.full &&
      distance > collector.threshold + pruneTolerance(distance, collector.threshold)
    ) {
      return;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        collector.add(entry.value, boxDistance(point, entry.bounds), entry.seq);
      }
      return;
    }
    const order = node.children.map((child, index) => ({
      child,
      index,
      distance: boxDistance(point, child.bounds),
    }));
    order.sort((a, b) => a.distance - b.distance || a.index - b.index);
    for (const item of order) {
      this.nearestNode(item.child, point, collector);
    }
  }
}
