import {
  assertDefined,
  assertInteger,
} from "../core/container.ts";
import type { Bounds, NearestResult, Point } from "../core/index.ts";
import {
  boxDistance,
  euclideanDistance,
  pointInBounds,
  pruneTolerance,
  validateBounds,
  validatePoint,
  NearestCollector,
} from "../spatial/geometry.ts";
import {
  boundsIntersect,
  checkTime,
  entryMotionBox,
  integratedArea,
  motionBoxAt,
  motionBoxDefect,
  motionBoxesEqual,
  motionIntersectsBox,
  partitionMotionItems,
  positionAt,
  resolveMovingOptions,
  unionMotionBoxes,
} from "./geometry.ts";
import type { MotionBox, ResolvedMovingOptions } from "./geometry.ts";
import type { HistoricalRTreeOptions, MovingObjectIndex } from "./types.ts";

/** One immutable leaf entry; `position` is measured at time zero. */
interface HistoryRecord<T> {
  id: number;
  value: T;
  position: number[];
  velocity: number[];
  seq: number;
}

/** One immutable persistent node. Unchanged subtrees are shared between versions. */
class HistoryNode<T> {
  readonly leaf: boolean;
  readonly bounds: MotionBox;
  readonly entries: readonly HistoryRecord<T>[];
  readonly children: readonly HistoryNode<T>[];

  constructor(
    leaf: boolean,
    bounds: MotionBox,
    entries: readonly HistoryRecord<T>[],
    children: readonly HistoryNode<T>[],
  ) {
    this.leaf = leaf;
    this.bounds = bounds;
    this.entries = entries;
    this.children = children;
  }
}

/** One snapshot of the whole index. */
interface HistoryVersion<T> {
  time: number;
  root: HistoryNode<T> | null;
  size: number;
}

function recordBox<T>(record: HistoryRecord<T>): MotionBox {
  return entryMotionBox(record.position, record.velocity);
}

function makeLeaf<T>(entries: readonly HistoryRecord<T>[]): HistoryNode<T> {
  const bounds = unionMotionBoxes(entries.map(recordBox)) as MotionBox;
  return new HistoryNode<T>(true, bounds, entries.slice(), []);
}

function makeInternal<T>(children: readonly HistoryNode<T>[]): HistoryNode<T> {
  const bounds = unionMotionBoxes(
    children.map((child) => child.bounds),
  ) as MotionBox;
  return new HistoryNode<T>(false, bounds, [], children.slice());
}

/** O(B·d): chooses the direct child whose box grows least. */
function chooseHistoryChild<T>(
  node: HistoryNode<T>,
  record: HistoryRecord<T>,
  options: ResolvedMovingOptions,
): HistoryNode<T> {
  const addition = recordBox(record);
  const horizon = options.horizon;
  let best = node.children[0] as HistoryNode<T>;
  let bestScore = Number.POSITIVE_INFINITY;
  for (const child of node.children) {
    const enlarged = unionMotionBoxes([child.bounds, addition]) as MotionBox;
    const score =
      integratedArea(enlarged, horizon) -
      integratedArea(child.bounds, horizon);
    if (score < bestScore) {
      bestScore = score;
      best = child;
    }
  }
  return best;
}

/**
 * O(h·B + splits): persistent insertion. Every visited node is rebuilt and
 * every untouched sibling is shared with the previous version.
 */
function insertPersistent<T>(
  node: HistoryNode<T> | null,
  record: HistoryRecord<T>,
  options: ResolvedMovingOptions,
): HistoryNode<T>[] {
  if (node === null) {
    return [makeLeaf([record])];
  }
  if (node.leaf) {
    const entries = [...node.entries, record];
    if (entries.length <= options.maxEntries) {
      return [makeLeaf(entries)];
    }
    const [first, second] = partitionMotionItems(
      entries,
      recordBox,
      options.maxEntries,
      options.minEntries,
      options.horizon,
      false,
    );
    return [makeLeaf(first), makeLeaf(second)];
  }

  const target = chooseHistoryChild(node, record, options);
  const replacement = insertPersistent(target, record, options);
  const children = node.children.slice();
  const index = children.indexOf(target);
  children.splice(index, 1, ...replacement);
  if (children.length <= options.maxEntries) {
    return [makeInternal(children)];
  }
  const [first, second] = partitionMotionItems(
    children,
    (child) => child.bounds,
    options.maxEntries,
    options.minEntries,
    options.horizon,
    false,
  );
  return [makeInternal(first), makeInternal(second)];
}

/**
 * O(h·B) average: persistent deletion. Unchanged branches are shared, and the
 * caller replaces the root with the single returned node or an internal root
 * over the two nodes returned after a root split.
 */
function deletePersistent<T>(
  node: HistoryNode<T>,
  id: number,
): { nodes: HistoryNode<T>[]; found: boolean } {
  if (node.leaf) {
    const index = node.entries.findIndex((entry) => entry.id === id);
    if (index < 0) {
      return { nodes: [node], found: false };
    }
    const entries = node.entries.slice();
    entries.splice(index, 1);
    return {
      nodes: entries.length === 0 ? [] : [makeLeaf(entries)],
      found: true,
    };
  }
  for (let index = 0; index < node.children.length; index++) {
    const child = node.children[index] as HistoryNode<T>;
    const result = deletePersistent(child, id);
    if (!result.found) {
      continue;
    }
    const children = node.children.slice();
    children.splice(index, 1, ...result.nodes);
    return {
      nodes: children.length === 0 ? [] : [makeInternal(children)],
      found: true,
    };
  }
  return { nodes: [node], found: false };
}

/**
 * Historical R-tree over linearly moving objects. Every `advance` records a
 * version whose root shares all unchanged subtrees with the previous version,
 * so a query at a past time is answered from the matching snapshot and space
 * grows with the number of updates rather than with versions times `n`.
 */
export class HistoricalRTree<T> implements MovingObjectIndex<T> {
  protected readonly _options: ResolvedMovingOptions;
  protected _root: HistoryNode<T> | null = null;
  protected _versions: HistoryVersion<T>[];
  protected _records = new Map<number, HistoryRecord<T>>();
  protected _now = 0;
  protected _size = 0;
  protected _nextSeq = 0;

  constructor(options: HistoricalRTreeOptions) {
    this._options = resolveMovingOptions(options, "HistoricalRTree");
    this._versions = [{ time: 0, root: null, size: 0 }];
  }

  /** O(1): number of live objects in the current version. */
  get size(): number {
    return this._size;
  }

  /** O(1): current reference time. */
  get now(): number {
    return this._now;
  }

  /** O(1): configured dimension count. */
  get dimensions(): number {
    return this._options.dimensions;
  }

  /** O(1): configured horizon. */
  get horizon(): number {
    return this._options.horizon;
  }

  /** O(log n) average: registers one object in the current version. */
  insert(
    id: number,
    value: T,
    position: Point,
    velocity: Point,
    time = this._now,
  ): void {
    assertInteger(id, "id");
    assertDefined(value, "value");
    if (this._records.has(id)) {
      throw new RangeError(`object ${id} is already indexed`);
    }
    const at = checkTime(time, "time");
    if (at < this._now) {
      throw new RangeError("time cannot precede the current reference time");
    }
    const checkedPosition = validatePoint(
      position,
      this._options.dimensions,
      "position",
    );
    const checkedVelocity = validatePoint(
      velocity,
      this._options.dimensions,
      "velocity",
    );
    const record: HistoryRecord<T> = {
      id,
      value,
      position: positionAt(checkedPosition, checkedVelocity, at, 0),
      velocity: checkedVelocity,
      seq: this._nextSeq++,
    };
    this._root = insertRoot(this._root, record, this._options);
    this._records.set(id, record);
    this._size++;
    this.syncVersion();
  }

  /** O(log n) average: replaces one object's motion; `false` for an unknown id. */
  update(
    id: number,
    position: Point,
    velocity: Point,
    time = this._now,
  ): boolean {
    assertInteger(id, "id");
    const existing = this._records.get(id);
    if (existing === undefined) {
      return false;
    }
    const at = checkTime(time, "time");
    if (at < this._now) {
      throw new RangeError("time cannot precede the current reference time");
    }
    const checkedPosition = validatePoint(
      position,
      this._options.dimensions,
      "position",
    );
    const checkedVelocity = validatePoint(
      velocity,
      this._options.dimensions,
      "velocity",
    );
    const replacement: HistoryRecord<T> = {
      id,
      value: existing.value,
      position: positionAt(checkedPosition, checkedVelocity, at, 0),
      velocity: checkedVelocity,
      seq: existing.seq,
    };
    const removed = deletePersistent(this._root as HistoryNode<T>, id);
    if (!removed.found) {
      return false;
    }
    const remaining =
      removed.nodes.length === 0
        ? null
        : removed.nodes.length === 1
          ? removed.nodes[0] as HistoryNode<T>
          : makeInternal(removed.nodes);
    this._root = insertRoot(remaining, replacement, this._options);
    this._records.set(id, replacement);
    this.syncVersion();
    return true;
  }

  /** O(log n) average: removes one object from the current version. */
  delete(id: number): boolean {
    assertInteger(id, "id");
    if (!this._records.has(id) || this._root === null) {
      return false;
    }
    const result = deletePersistent(this._root, id);
    if (!result.found) {
      return false;
    }
    this._root = result.nodes.length === 0 ? null : result.nodes[0] as HistoryNode<T>;
    this._records.delete(id);
    this._size--;
    this.syncVersion();
    return true;
  }

  /** O(1): records a version; unchanged subtrees are shared automatically. */
  advance(time: number): void {
    const at = checkTime(time, "time");
    if (at < this._now) {
      throw new RangeError("time cannot move backwards");
    }
    if (at === this._now) {
      return;
    }
    this._now = at;
    this._versions.push({
      time: at,
      root: this._root,
      size: this._size,
    });
  }

  /** O(log n + k) average: values intersecting `bounds` at `time`, past or future. */
  searchAt(bounds: Bounds, time: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const at = checkTime(time, "time");
    const root = this.versionRootFor(at);
    const found: HistoryRecord<T>[] = [];
    if (root !== null) {
      this.collectSearchAt(root, query, at, found);
    }
    found.sort((left, right) => left.seq - right.seq);
    return found.map((record) => record.value);
  }

  /** O(log n + k) average: values inside `bounds` at some time in `[from, to]`. */
  searchDuring(bounds: Bounds, from: number, to: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const start = checkTime(from, "from");
    const end = checkTime(to, "to");
    if (start > end) {
      throw new RangeError("from must not exceed to");
    }
    if (start < (this._versions[0] as HistoryVersion<T>).time) {
      throw new RangeError("searchDuring cannot query before the first version");
    }
    if (start === end) {
      return this.searchAt(bounds, start);
    }
    const found = new Map<number, HistoryRecord<T>>();
    for (let index = 0; index < this._versions.length; index++) {
      const version = this._versions[index] as HistoryVersion<T>;
      const next = this._versions[index + 1] as HistoryVersion<T> | undefined;
      const low = Math.max(start, version.time);
      const high = next === undefined ? end : Math.min(end, next.time);
      if (next === undefined ? low > high : low >= high) {
        continue;
      }
      const records: HistoryRecord<T>[] = [];
      if (version.root !== null) {
        collectAll(version.root, records);
      }
      for (const record of records) {
        if (
          motionIntersectsBox(
            record.position,
            record.velocity,
            0,
            query,
            low,
            high,
          )
        ) {
          const previous = found.get(record.id);
          if (previous === undefined || record.seq < previous.seq) {
            found.set(record.id, record);
          }
        }
      }
    }
    const endRoot = this.versionRootFor(end);
    if (endRoot !== null) {
      const records: HistoryRecord<T>[] = [];
      collectAll(endRoot, records);
      for (const record of records) {
        const position = positionAt(record.position, record.velocity, 0, end);
        if (pointInBounds(position, query)) {
          const previous = found.get(record.id);
          if (previous === undefined || record.seq < previous.seq) {
            found.set(record.id, record);
          }
        }
      }
    }
    return [...found.values()]
      .sort((left, right) => left.seq - right.seq)
      .map((record) => record.value);
  }

  /** O(log n + k log k) average: up to `k` nearest objects at `time`. */
  nearestAt(point: Point, time: number, k = 1): NearestResult<T>[] {
    const query = validatePoint(point, this._options.dimensions);
    const at = checkTime(time, "time");
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0) {
      return [];
    }
    const root = this.versionRootFor(at);
    if (root === null) {
      return [];
    }
    const collector = new NearestCollector<HistoryRecord<T>>(k);
    this.collectNearest(root, query, at, collector);
    return collector.results().map((candidate) => ({
      value: candidate.value.value,
      distance: candidate.distance,
    }));
  }

  /** O(n): checks every version, box, occupancy, depth, and size. */
  validate(): true | string {
    if (!Number.isFinite(this._now) || this._now < 0) {
      return "now must be a finite non-negative time";
    }
    if (this._versions.length === 0) {
      return "at least one version is required";
    }
    const first = this._versions[0] as HistoryVersion<T>;
    if (first.time !== 0) {
      return "the first version must start at time zero";
    }
    for (let index = 1; index < this._versions.length; index++) {
      const previous = this._versions[index - 1] as HistoryVersion<T>;
      const current = this._versions[index] as HistoryVersion<T>;
      if (
        !Number.isFinite(current.time) ||
        current.time <= previous.time
      ) {
        return "version times must be finite and strictly increasing";
      }
    }
    const last = this._versions[this._versions.length - 1] as HistoryVersion<T>;
    if (last.time !== this._now) {
      return "the last version time does not match now";
    }
    if (last.root !== this._root || last.size !== this._size) {
      return "the current version is not the live root";
    }
    if (this._size !== this._records.size) {
      return `size is ${this._size} but ${this._records.size} objects are registered`;
    }
    for (let index = 0; index < this._versions.length; index++) {
      const version = this._versions[index] as HistoryVersion<T>;
      if (version.root === null) {
        if (version.size !== 0) {
          return `version ${index} has size ${version.size} but no root`;
        }
        continue;
      }
      const seen = new Set<HistoryRecord<T>>();
      const inspection = this.validateNode(version.root, 0, seen);
      if (typeof inspection === "string") {
        return inspection;
      }
      if (inspection.count !== version.size) {
        return `version ${index} has ${inspection.count} objects but size is ${version.size}`;
      }
    }
    for (const record of this._records.values()) {
      if (record.position.length !== this._options.dimensions) {
        return `object ${record.id} has an invalid position`;
      }
    }
    return true;
  }

  private syncVersion(): void {
    const last = this._versions[this._versions.length - 1] as HistoryVersion<T>;
    last.root = this._root;
    last.size = this._size;
  }

  private versionRootFor(time: number): HistoryNode<T> | null {
    const first = this._versions[0] as HistoryVersion<T>;
    if (time < first.time) {
      throw new RangeError("no version exists for the requested time");
    }
    let low = 0;
    let high = this._versions.length - 1;
    while (low < high) {
      const middle = Math.ceil((low + high) / 2);
      const candidate = this._versions[middle] as HistoryVersion<T>;
      if (candidate.time <= time) {
        low = middle;
      } else {
        high = middle - 1;
      }
    }
    return (this._versions[low] as HistoryVersion<T>).root;
  }

  private collectSearchAt(
    node: HistoryNode<T>,
    query: Bounds,
    time: number,
    found: HistoryRecord<T>[],
  ): void {
    if (!boundsIntersect(motionBoxAt(node.bounds, 0, time), query)) {
      return;
    }
    if (node.leaf) {
      for (const record of node.entries) {
        const position = positionAt(record.position, record.velocity, 0, time);
        if (pointInBounds(position, query)) {
          found.push(record);
        }
      }
      return;
    }
    for (const child of node.children) {
      this.collectSearchAt(child, query, time, found);
    }
  }

  private collectNearest(
    node: HistoryNode<T>,
    point: Point,
    time: number,
    collector: NearestCollector<HistoryRecord<T>>,
  ): void {
    const nodeDistance = boxDistance(point, motionBoxAt(node.bounds, 0, time));
    if (
      collector.full &&
      nodeDistance >
        collector.threshold + pruneTolerance(nodeDistance, collector.threshold)
    ) {
      return;
    }
    if (node.leaf) {
      for (const record of node.entries) {
        const position = positionAt(record.position, record.velocity, 0, time);
        collector.add(record, euclideanDistance(point, position), record.seq);
      }
      return;
    }
    const order = node.children.map((child, index) => ({
      child,
      index,
      distance: boxDistance(point, motionBoxAt(child.bounds, 0, time)),
    }));
    order.sort(
      (left, right) => left.distance - right.distance || left.index - right.index,
    );
    for (const item of order) {
      this.collectNearest(item.child, point, time, collector);
    }
  }

  private validateNode(
    node: HistoryNode<T>,
    depth: number,
    seen: Set<HistoryRecord<T>>,
  ): { count: number; leafDepth: number } | string {
    const defect = motionBoxDefect(node.bounds, this._options.dimensions);
    if (defect !== undefined) {
      return defect;
    }
    if (node.leaf) {
      if (node.children.length !== 0) {
        return "historical leaf has children";
      }
      if (node.entries.length === 0) {
        return "historical leaf is empty";
      }
      if (node.entries.length > this._options.maxEntries) {
        return "historical leaf exceeds maxEntries";
      }
      const boxes: MotionBox[] = [];
      for (const entry of node.entries) {
        if (seen.has(entry)) {
          return `object ${entry.id} is stored more than once in a version`;
        }
        seen.add(entry);
        if (
          entry.position.length !== this._options.dimensions ||
          entry.velocity.length !== this._options.dimensions
        ) {
          return `object ${entry.id} has invalid motion`;
        }
        for (let axis = 0; axis < this._options.dimensions; axis++) {
          if (
            !Number.isFinite(entry.position[axis]) ||
            !Number.isFinite(entry.velocity[axis])
          ) {
            return `object ${entry.id} has non-finite motion`;
          }
        }
        boxes.push(recordBox(entry));
      }
      const bounds = unionMotionBoxes(boxes);
      if (bounds === undefined || !motionBoxesEqual(bounds, node.bounds)) {
        return "historical leaf bounds are not tight";
      }
      return { count: node.entries.length, leafDepth: depth };
    }

    if (node.entries.length !== 0) {
      return "historical internal node holds entries";
    }
    if (node.children.length === 0) {
      return "historical internal node has no children";
    }
    if (node.children.length > this._options.maxEntries) {
      return "historical internal node exceeds maxEntries";
    }
    let count = 0;
    let leafDepth: number | null = null;
    const boxes: MotionBox[] = [];
    for (const child of node.children) {
      const result = this.validateNode(child, depth + 1, seen);
      if (typeof result === "string") {
        return result;
      }
      if (leafDepth === null) {
        leafDepth = result.leafDepth;
      } else if (leafDepth !== result.leafDepth) {
        return "historical leaves are at different depths";
      }
      count += result.count;
      boxes.push(child.bounds);
    }
    const bounds = unionMotionBoxes(boxes);
    if (bounds === undefined || !motionBoxesEqual(bounds, node.bounds)) {
      return "historical internal bounds are not tight";
    }
    return { count, leafDepth: leafDepth ?? depth };
  }
}

function insertRoot<T>(
  root: HistoryNode<T> | null,
  record: HistoryRecord<T>,
  options: ResolvedMovingOptions,
): HistoryNode<T> {
  const nodes = insertPersistent(root, record, options);
  return nodes.length === 1
    ? nodes[0] as HistoryNode<T>
    : makeInternal(nodes);
}

function collectAll<T>(node: HistoryNode<T>, out: HistoryRecord<T>[]): void {
  if (node.leaf) {
    out.push(...node.entries);
    return;
  }
  for (const child of node.children) {
    collectAll(child, out);
  }
}
