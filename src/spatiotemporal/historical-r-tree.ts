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

/**
 * One immutable leaf entry: the object's position at `anchor` (the reference
 * time when it was written) and its constant velocity.
 */
interface HistoryRecord<T> {
  id: number;
  value: T;
  position: number[];
  velocity: number[];
  anchor: number;
  seq: number;
}

/**
 * One immutable persistent node. `bounds` is a time-parameterized box measured
 * from `anchor`, the reference time at which the node was built; it contains
 * every descendant for all times `>= anchor`. Unchanged subtrees are shared
 * between versions, and every version only queries times at or after the
 * anchors of its nodes.
 */
class HistoryNode<T> {
  readonly leaf: boolean;
  readonly anchor: number;
  readonly bounds: MotionBox;
  readonly entries: readonly HistoryRecord<T>[];
  readonly children: readonly HistoryNode<T>[];

  constructor(
    leaf: boolean,
    anchor: number,
    bounds: MotionBox,
    entries: readonly HistoryRecord<T>[],
    children: readonly HistoryNode<T>[],
  ) {
    this.leaf = leaf;
    this.anchor = anchor;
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

/** O(d): `box`, measured from `from`, re-expressed relative to `to >= from`. */
function translateBox(box: MotionBox, from: number, to: number): MotionBox {
  if (from === to) {
    return box;
  }
  const bounds = motionBoxAt(box, from, to);
  return {
    min: bounds.min as number[],
    max: bounds.max as number[],
    minVelocity: box.minVelocity,
    maxVelocity: box.maxVelocity,
  };
}

/** O(d): exact point box of one record at `time`. */
function recordBoxAt<T>(record: HistoryRecord<T>, time: number): MotionBox {
  return entryMotionBox(
    time === record.anchor
      ? record.position
      : positionAt(record.position, record.velocity, record.anchor, time),
    record.velocity,
  );
}

/** O(d): a node's box re-expressed relative to `time`. */
function nodeBoxAt<T>(node: HistoryNode<T>, time: number): MotionBox {
  return translateBox(node.bounds, node.anchor, time);
}

/** O(d): position of one record at `time`. */
function recordPositionAt<T>(record: HistoryRecord<T>, time: number): number[] {
  return positionAt(record.position, record.velocity, record.anchor, time);
}

/**
 * O(d): sides of a node box at `time`, widened by a relative tolerance. Node
 * boxes are re-anchored when they are rebuilt, so their sides and the exact
 * record positions are rounded along different paths; the slack (far above
 * that rounding, far below any meaningful extent) keeps pruning conservative.
 * Leaves still test exact positions.
 */
function looseBoundsAt<T>(node: HistoryNode<T>, time: number): Bounds {
  const box = node.bounds;
  const delta = time - node.anchor;
  const timeScale = Math.abs(time) + Math.abs(node.anchor);
  const min = new Array<number>(box.min.length);
  const max = new Array<number>(box.min.length);
  for (let axis = 0; axis < box.min.length; axis++) {
    const low = (box.min[axis] as number) + (box.minVelocity[axis] as number) * delta;
    const high = (box.max[axis] as number) + (box.maxVelocity[axis] as number) * delta;
    const slack =
      1e-12 *
        (Math.abs(low) +
          Math.abs(high) +
          Math.abs(box.min[axis] as number) +
          Math.abs(box.max[axis] as number) +
          (Math.abs(box.minVelocity[axis] as number) +
            Math.abs(box.maxVelocity[axis] as number)) *
            timeScale) +
      64 * Number.MIN_VALUE;
    min[axis] = low - slack;
    max[axis] = high + slack;
  }
  return { min, max };
}

/** O(d): loose envelope of a node box over the closed interval `[from, to]`. */
function looseEnvelope<T>(node: HistoryNode<T>, from: number, to: number): Bounds {
  const first = looseBoundsAt(node, from);
  if (from === to) {
    return first;
  }
  const second = looseBoundsAt(node, to);
  const min = first.min.map((value, axis) => Math.min(value, second.min[axis] as number));
  const max = first.max.map((value, axis) => Math.max(value, second.max[axis] as number));
  return { min, max };
}

/** O(k·d): leaf over `entries`, anchored at `now`. */
function makeLeaf<T>(entries: readonly HistoryRecord<T>[], now: number): HistoryNode<T> {
  const bounds = unionMotionBoxes(
    entries.map((entry) => recordBoxAt(entry, now)),
  ) as MotionBox;
  return new HistoryNode<T>(true, now, bounds, entries.slice(), []);
}

/** O(k·d): internal node over `children`, anchored at `now`. */
function makeInternal<T>(children: readonly HistoryNode<T>[], now: number): HistoryNode<T> {
  const bounds = unionMotionBoxes(
    children.map((child) => nodeBoxAt(child, now)),
  ) as MotionBox;
  return new HistoryNode<T>(false, now, bounds, [], children.slice());
}

/** O(m²·d): splits `items` with their boxes evaluated once at `now`. */
function partitionAt<U>(
  items: readonly U[],
  boxAt: (item: U) => MotionBox,
  options: ResolvedMovingOptions,
): [U[], U[]] {
  const boxes = new Map<U, MotionBox>();
  for (const item of items) {
    boxes.set(item, boxAt(item));
  }
  return partitionMotionItems(
    items,
    (item) => boxes.get(item) as MotionBox,
    options.maxEntries,
    options.minEntries,
    options.horizon,
    false,
  );
}

/** O(B·d): chooses the direct child whose box, seen from `now`, grows least. */
function chooseHistoryChild<T>(
  node: HistoryNode<T>,
  record: HistoryRecord<T>,
  options: ResolvedMovingOptions,
  now: number,
): HistoryNode<T> {
  const addition = recordBoxAt(record, now);
  const horizon = options.horizon;
  let best = node.children[0] as HistoryNode<T>;
  let bestScore = Number.POSITIVE_INFINITY;
  let bestArea = Number.POSITIVE_INFINITY;
  for (const child of node.children) {
    const current = nodeBoxAt(child, now);
    const area = integratedArea(current, horizon);
    const enlarged = unionMotionBoxes([current, addition]) as MotionBox;
    const score = integratedArea(enlarged, horizon) - area;
    if (score < bestScore || (score === bestScore && area < bestArea)) {
      bestScore = score;
      bestArea = area;
      best = child;
    }
  }
  return best;
}

/**
 * O(h·B + splits): persistent insertion at reference time `now`. Every visited
 * node is rebuilt (anchored at `now`, which tightens it) and every untouched
 * sibling is shared with the previous version.
 */
function insertPersistent<T>(
  node: HistoryNode<T> | null,
  record: HistoryRecord<T>,
  options: ResolvedMovingOptions,
  now: number,
): HistoryNode<T>[] {
  if (node === null) {
    return [makeLeaf([record], now)];
  }
  if (node.leaf) {
    const entries = [...node.entries, record];
    if (entries.length <= options.maxEntries) {
      return [makeLeaf(entries, now)];
    }
    const [first, second] = partitionAt(
      entries,
      (entry) => recordBoxAt(entry, now),
      options,
    );
    return [makeLeaf(first, now), makeLeaf(second, now)];
  }

  const target = chooseHistoryChild(node, record, options, now);
  const replacement = insertPersistent(target, record, options, now);
  const children = node.children.slice();
  const index = children.indexOf(target);
  children.splice(index, 1, ...replacement);
  if (children.length <= options.maxEntries) {
    return [makeInternal(children, now)];
  }
  const [first, second] = partitionAt(
    children,
    (child) => nodeBoxAt(child, now),
    options,
  );
  return [makeInternal(first, now), makeInternal(second, now)];
}

/** O(d): whether `node` can hold `record`: velocity bounds and position at `now`. */
function mayContain<T>(
  node: HistoryNode<T>,
  record: HistoryRecord<T>,
  now: number,
): boolean {
  const box = node.bounds;
  for (let axis = 0; axis < record.velocity.length; axis++) {
    const velocity = record.velocity[axis] as number;
    if (
      velocity < (box.minVelocity[axis] as number) ||
      velocity > (box.maxVelocity[axis] as number)
    ) {
      return false;
    }
  }
  return pointInBounds(recordPositionAt(record, now), looseBoundsAt(node, now));
}

/**
 * O(h·B) average: persistent deletion of `record` at reference time `now`.
 * With `guided` set, only children whose box can contain the record are
 * searched. Unchanged branches are shared; rebuilt ancestors are anchored at
 * `now`. Returns no node when the subtree becomes empty.
 */
function deletePersistent<T>(
  node: HistoryNode<T>,
  record: HistoryRecord<T>,
  now: number,
  guided: boolean,
): { nodes: HistoryNode<T>[]; found: boolean } {
  if (node.leaf) {
    const index = node.entries.findIndex((entry) => entry === record);
    if (index < 0) {
      return { nodes: [node], found: false };
    }
    const entries = node.entries.slice();
    entries.splice(index, 1);
    return {
      nodes: entries.length === 0 ? [] : [makeLeaf(entries, now)],
      found: true,
    };
  }
  for (let index = 0; index < node.children.length; index++) {
    const child = node.children[index] as HistoryNode<T>;
    if (guided && !mayContain(child, record, now)) {
      continue;
    }
    const result = deletePersistent(child, record, now, guided);
    if (!result.found) {
      continue;
    }
    const children = node.children.slice();
    children.splice(index, 1, ...result.nodes);
    return {
      nodes: children.length === 0 ? [] : [makeInternal(children, now)],
      found: true,
    };
  }
  return { nodes: [node], found: false };
}

/** One time span of a version visited by `searchDuring`; `open` excludes `high`. */
interface Span {
  low: number;
  high: number;
  open: boolean;
}

/** O(s log s): merges spans that abut (`[a, b)` then `[b, c]`) into one. */
function mergeSpans(spans: Span[]): Span[] {
  if (spans.length < 2) {
    return spans;
  }
  spans.sort((left, right) => left.low - right.low);
  const merged: Span[] = [spans[0] as Span];
  for (let index = 1; index < spans.length; index++) {
    const span = spans[index] as Span;
    const last = merged[merged.length - 1] as Span;
    if (last.open && last.high === span.low) {
      merged[merged.length - 1] = { low: last.low, high: span.high, open: span.open };
    } else {
      merged.push(span);
    }
  }
  return merged;
}

function addSpan<T>(
  frontier: Map<HistoryNode<T>, Span[]>,
  node: HistoryNode<T>,
  span: Span,
): void {
  const spans = frontier.get(node);
  if (spans === undefined) {
    frontier.set(node, [span]);
  } else {
    spans.push(span);
  }
}

/**
 * Historical R-tree over linearly moving objects. Every `advance` records a
 * version whose root shares all unchanged subtrees with the previous version,
 * so a query at a past time is answered from the matching snapshot and space
 * grows with the number of updates rather than with versions times `n`.
 * Rebuilt nodes are anchored at the current reference time, which keeps the
 * boxes on every modified path tight as time advances.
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
    const [checkedPosition, checkedVelocity] = this.checkMotion(position, velocity, time);
    const record: HistoryRecord<T> = {
      id,
      value,
      position: positionAt(checkedPosition, checkedVelocity, time, this._now),
      velocity: checkedVelocity,
      anchor: this._now,
      seq: this._nextSeq++,
    };
    this._root = insertRoot(this._root, record, this._options, this._now);
    this._records.set(id, record);
    this._size++;
    this.syncVersion();
  }

  /**
   * O(log n) average: replaces one object's motion in the current version;
   * `false` for an unknown id. Arguments are validated before the id lookup.
   */
  update(
    id: number,
    position: Point,
    velocity: Point,
    time = this._now,
  ): boolean {
    assertInteger(id, "id");
    const [checkedPosition, checkedVelocity] = this.checkMotion(position, velocity, time);
    const existing = this._records.get(id);
    if (existing === undefined) {
      return false;
    }
    const replacement: HistoryRecord<T> = {
      id,
      value: existing.value,
      position: positionAt(checkedPosition, checkedVelocity, time, this._now),
      velocity: checkedVelocity,
      anchor: this._now,
      seq: existing.seq,
    };
    this._root = insertRoot(this.removeFromRoot(existing), replacement, this._options, this._now);
    this._records.set(id, replacement);
    this.syncVersion();
    return true;
  }

  /** O(log n) average: removes one object from the current version. */
  delete(id: number): boolean {
    assertInteger(id, "id");
    const record = this._records.get(id);
    if (record === undefined) {
      return false;
    }
    this._root = this.removeFromRoot(record);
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

  /**
   * O(log v + log n + k) average for `v` versions: values intersecting
   * `bounds` at `time`, past or future, answered from the newest version whose
   * time is at most `time`.
   */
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

  /**
   * Values inside `bounds` at some time in the closed interval `[from, to]`,
   * where each time is answered by its own version: version `i` covers
   * `[time_i, time_(i+1))`. The versions overlapping the interval are walked
   * together and a subtree shared by consecutive versions is visited once over
   * their merged span, so the cost is O(log v + w log n + k) average, where `w`
   * counts the versions whose changed paths meet the query.
   */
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
    let frontier = new Map<HistoryNode<T>, Span[]>();
    for (let index = this.versionIndexFor(start); index < this._versions.length; index++) {
      const version = this._versions[index] as HistoryVersion<T>;
      if (version.time > end) {
        break;
      }
      const next = this._versions[index + 1] as HistoryVersion<T> | undefined;
      const open = next !== undefined && next.time <= end;
      const low = Math.max(start, version.time);
      const high = open ? (next as HistoryVersion<T>).time : end;
      if (open ? low >= high : low > high) {
        continue;
      }
      if (version.root !== null) {
        addSpan(frontier, version.root, { low, high, open });
      }
    }
    const found = new Map<number, HistoryRecord<T>>();
    while (frontier.size > 0) {
      const next = new Map<HistoryNode<T>, Span[]>();
      for (const [node, spans] of frontier) {
        for (const span of mergeSpans(spans)) {
          if (!boundsIntersect(looseEnvelope(node, span.low, span.high), query)) {
            continue;
          }
          if (!node.leaf) {
            for (const child of node.children) {
              addSpan(next, child, span);
            }
            continue;
          }
          for (const record of node.entries) {
            if (
              !found.has(record.id) &&
              motionIntersectsBox(
                record.position,
                record.velocity,
                record.anchor,
                query,
                span.low,
                span.high,
                span.open,
              )
            ) {
              found.set(record.id, record);
            }
          }
        }
      }
      frontier = next;
    }
    return [...found.values()]
      .sort((left, right) => left.seq - right.seq)
      .map((record) => record.value);
  }

  /** O(log v + log n + k log k) average: up to `k` nearest objects at `time`. */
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

  /**
   * O(n + v + u log n): checks the version chain, every distinct node once (shared
   * subtrees are not re-walked), node anchors, tight boxes, occupancy, equal
   * leaf depth, per-version sizes, and the live registry against the current
   * version.
   */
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
    const memo = new Map<HistoryNode<T>, { count: number; leafDepth: number }>();
    for (let index = 0; index < this._versions.length; index++) {
      const version = this._versions[index] as HistoryVersion<T>;
      if (version.root === null) {
        if (version.size !== 0) {
          return `version ${index} has size ${version.size} but no root`;
        }
        continue;
      }
      if (!(version.root.anchor <= version.time)) {
        return `version ${index} has a root anchored after its time`;
      }
      const inspection = this.validateNode(version.root, memo);
      if (typeof inspection === "string") {
        return inspection;
      }
      if (inspection.count !== version.size) {
        return `version ${index} has ${inspection.count} objects but size is ${version.size}`;
      }
    }
    if (this._root !== null) {
      const live: HistoryRecord<T>[] = [];
      collectAll(this._root, live);
      const seen = new Set<number>();
      for (const record of live) {
        if (seen.has(record.id)) {
          return `object ${record.id} is stored more than once in a version`;
        }
        seen.add(record.id);
        if (this._records.get(record.id) !== record) {
          return `object ${record.id} in the current version is not registered`;
        }
      }
    }
    return true;
  }

  private checkMotion(position: Point, velocity: Point, time: number): [number[], number[]] {
    const at = checkTime(time, "time");
    const checkedPosition = validatePoint(position, this._options.dimensions, "position");
    const checkedVelocity = validatePoint(velocity, this._options.dimensions, "velocity");
    if (at < this._now) {
      throw new RangeError("time cannot precede the current reference time");
    }
    return [checkedPosition, checkedVelocity];
  }

  /** O(log n) average: the current root without `record`, path-copied. */
  private removeFromRoot(record: HistoryRecord<T>): HistoryNode<T> | null {
    const root = this._root;
    if (root === null) {
      throw new Error(`object ${record.id} is registered but the tree is empty`);
    }
    let result = deletePersistent(root, record, this._now, true);
    if (!result.found) {
      result = deletePersistent(root, record, this._now, false);
    }
    if (!result.found) {
      throw new Error(`object ${record.id} is registered but missing from the tree`);
    }
    let next = result.nodes.length === 0 ? null : result.nodes[0] as HistoryNode<T>;
    while (next !== null && !next.leaf && next.children.length === 1) {
      next = next.children[0] as HistoryNode<T>;
    }
    return next;
  }

  private syncVersion(): void {
    const last = this._versions[this._versions.length - 1] as HistoryVersion<T>;
    last.root = this._root;
    last.size = this._size;
  }

  /** O(log v): index of the newest version whose time is at most `time`. */
  private versionIndexFor(time: number): number {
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
    return low;
  }

  private versionRootFor(time: number): HistoryNode<T> | null {
    return (this._versions[this.versionIndexFor(time)] as HistoryVersion<T>).root;
  }

  private collectSearchAt(
    node: HistoryNode<T>,
    query: Bounds,
    time: number,
    found: HistoryRecord<T>[],
  ): void {
    if (!boundsIntersect(looseBoundsAt(node, time), query)) {
      return;
    }
    if (node.leaf) {
      for (const record of node.entries) {
        if (pointInBounds(recordPositionAt(record, time), query)) {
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
    const nodeDistance = boxDistance(point, looseBoundsAt(node, time));
    if (
      collector.full &&
      nodeDistance >
        collector.threshold + pruneTolerance(nodeDistance, collector.threshold)
    ) {
      return;
    }
    if (node.leaf) {
      for (const record of node.entries) {
        collector.add(
          record,
          euclideanDistance(point, recordPositionAt(record, time)),
          record.seq,
        );
      }
      return;
    }
    const order = node.children.map((child, index) => ({
      child,
      index,
      distance: boxDistance(point, looseBoundsAt(child, time)),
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
    memo: Map<HistoryNode<T>, { count: number; leafDepth: number }>,
  ): { count: number; leafDepth: number } | string {
    const known = memo.get(node);
    if (known !== undefined) {
      return known;
    }
    if (!Number.isFinite(node.anchor) || node.anchor < 0) {
      return "historical node has an invalid anchor";
    }
    const defect = motionBoxDefect(node.bounds, this._options.dimensions);
    if (defect !== undefined) {
      return defect;
    }
    let result: { count: number; leafDepth: number };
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
        if (!(entry.anchor <= node.anchor) || entry.anchor < 0) {
          return `object ${entry.id} is anchored after its leaf`;
        }
        if (
          !Number.isInteger(entry.seq) ||
          entry.seq < 0 ||
          entry.seq >= this._nextSeq
        ) {
          return `object ${entry.id} has an invalid sequence`;
        }
        boxes.push(recordBoxAt(entry, node.anchor));
      }
      const bounds = unionMotionBoxes(boxes);
      if (bounds === undefined || !motionBoxesEqual(bounds, node.bounds)) {
        return "historical leaf bounds are not tight";
      }
      result = { count: node.entries.length, leafDepth: 0 };
    } else {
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
        if (!(child.anchor <= node.anchor)) {
          return "historical child is anchored after its parent";
        }
        const inspection = this.validateNode(child, memo);
        if (typeof inspection === "string") {
          return inspection;
        }
        if (leafDepth === null) {
          leafDepth = inspection.leafDepth;
        } else if (leafDepth !== inspection.leafDepth) {
          return "historical leaves are at different depths";
        }
        count += inspection.count;
        boxes.push(nodeBoxAt(child, node.anchor));
      }
      const bounds = unionMotionBoxes(boxes);
      if (bounds === undefined || !motionBoxesEqual(bounds, node.bounds)) {
        return "historical internal bounds are not tight";
      }
      result = { count, leafDepth: (leafDepth ?? 0) + 1 };
    }
    memo.set(node, result);
    return result;
  }
}

function insertRoot<T>(
  root: HistoryNode<T> | null,
  record: HistoryRecord<T>,
  options: ResolvedMovingOptions,
  now: number,
): HistoryNode<T> {
  const nodes = insertPersistent(root, record, options, now);
  return nodes.length === 1
    ? nodes[0] as HistoryNode<T>
    : makeInternal(nodes, now);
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
