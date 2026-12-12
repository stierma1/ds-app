import {
  assertDefined,
  assertInteger,
} from "../core/container.ts";
import type {
  Bounds,
  NearestResult,
  Point,
} from "../core/index.ts";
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
  integratedMargin,
  integratedOverlap,
  motionBoxAt,
  motionBoxContainsOverHorizon,
  motionBoxDefect,
  motionBoxEnvelope,
  motionBoxesEqual,
  motionIntersectsBox,
  partitionMotionItems,
  positionAt,
  resolveMovingOptions,
  unionMotionBoxes,
} from "./geometry.ts";
import type { MotionBox, ResolvedMovingOptions } from "./geometry.ts";
import type { MovingObjectIndex, TPRTreeOptions } from "./types.ts";

type Variant = "tpr" | "tprstar";

/** One moving object: position and velocity at the reference time. */
interface MotionRecord<T> {
  id: number;
  value: T;
  position: number[];
  velocity: number[];
  seq: number;
  node: MotionNode<T> | null;
}

/** One time-parameterized R-tree node. */
class MotionNode<T> {
  bounds: MotionBox;
  readonly leaf: boolean;
  entries: MotionRecord<T>[] = [];
  children: MotionNode<T>[] = [];
  parent: MotionNode<T> | null = null;

  constructor(leaf: boolean, bounds: MotionBox) {
    this.leaf = leaf;
    this.bounds = bounds;
  }
}

/** O(d): time-parameterized box of one leaf entry. */
function recordBox<T>(record: MotionRecord<T>): MotionBox {
  return entryMotionBox(record.position, record.velocity);
}

/** O(k·d): union of every entry or child box in `node`. */
function nodeBounds<T>(node: MotionNode<T>): MotionBox | undefined {
  if (node.leaf) {
    return unionMotionBoxes(node.entries.map(recordBox));
  }
  return unionMotionBoxes(node.children.map((child) => child.bounds));
}

/** O(1): entries in a leaf or children in an internal node. */
function occupancy<T>(node: MotionNode<T>): number {
  return node.leaf ? node.entries.length : node.children.length;
}

/** O(h): recomputes every node box from `node` to the root. */
function refreshBoundsUp<T>(node: MotionNode<T> | null): void {
  let current = node;
  while (current !== null) {
    const bounds = nodeBounds(current);
    if (bounds === undefined) {
      return;
    }
    current.bounds = bounds;
    current = current.parent;
  }
}

/** O(m²·d): splits an overfull node, updating entry leaf pointers and parent links. */
function splitNode<T>(
  node: MotionNode<T>,
  options: ResolvedMovingOptions,
  variant: Variant,
): MotionNode<T> {
  const sibling = new MotionNode<T>(node.leaf, node.bounds);
  sibling.parent = node.parent;
  if (node.leaf) {
    const [first, second] = partitionMotionItems(
      node.entries,
      recordBox,
      options.maxEntries,
      options.minEntries,
      options.horizon,
      variant === "tprstar",
    );
    node.entries = first;
    sibling.entries = second;
    for (const entry of first) {
      entry.node = node;
    }
    for (const entry of second) {
      entry.node = sibling;
    }
  } else {
    const [first, second] = partitionMotionItems(
      node.children,
      (child) => child.bounds,
      options.maxEntries,
      options.minEntries,
      options.horizon,
      variant === "tprstar",
    );
    node.children = first;
    sibling.children = second;
    for (const child of first) {
      child.parent = node;
    }
    for (const child of second) {
      child.parent = sibling;
    }
  }
  node.bounds = nodeBounds(node) as MotionBox;
  sibling.bounds = nodeBounds(sibling) as MotionBox;
  return sibling;
}

/** O(h + splits): inserts a record and splits every overfull node on the path. */
function insertRecord<T>(
  root: MotionNode<T>,
  record: MotionRecord<T>,
  options: ResolvedMovingOptions,
  variant: Variant,
): MotionNode<T> {
  const leaf = chooseLeaf(root, record, options, variant);
  leaf.entries.push(record);
  record.node = leaf;
  refreshBoundsUp(leaf);

  let current = leaf;
  let result = root;
  while (occupancy(current) > options.maxEntries) {
    const sibling = splitNode(current, options, variant);
    const parent = current.parent;
    if (parent === null) {
      const newRoot = new MotionNode<T>(false, unionMotionBoxes([
        current.bounds,
        sibling.bounds,
      ]) as MotionBox);
      newRoot.children = [current, sibling];
      current.parent = newRoot;
      sibling.parent = newRoot;
      result = newRoot;
      break;
    }
    const index = parent.children.indexOf(current);
    if (index < 0) {
      parent.children.push(sibling);
    } else {
      parent.children.splice(index + 1, 0, sibling);
    }
    sibling.parent = parent;
    refreshBoundsUp(parent);
    current = parent;
  }
  return result;
}

/** O(h·B·d): descends to the leaf whose insertion costs the least. */
function chooseLeaf<T>(
  root: MotionNode<T>,
  record: MotionRecord<T>,
  options: ResolvedMovingOptions,
  variant: Variant,
): MotionNode<T> {
  const addition = recordBox(record);
  let node = root;
  while (!node.leaf) {
    let best = 0;
    let bestScore = Number.POSITIVE_INFINITY;
    let bestArea = Number.POSITIVE_INFINITY;
    let bestOccupancy = Number.POSITIVE_INFINITY;
    for (let index = 0; index < node.children.length; index++) {
      const child = node.children[index] as MotionNode<T>;
      const enlarged = unionMotionBoxes([child.bounds, addition]) as MotionBox;
      const area = integratedArea(child.bounds, options.horizon);
      const enlargement =
        integratedArea(enlarged, options.horizon) - area;
      let score = enlargement;
      if (variant === "tprstar") {
        let oldOverlap = 0;
        let newOverlap = 0;
        for (let other = 0; other < node.children.length; other++) {
          if (other === index) {
            continue;
          }
          const sibling = node.children[other] as MotionNode<T>;
          oldOverlap += integratedOverlap(
            child.bounds,
            sibling.bounds,
            options.horizon,
          );
          newOverlap += integratedOverlap(
            enlarged,
            sibling.bounds,
            options.horizon,
          );
        }
        score = newOverlap - oldOverlap + enlargement * 1e-9;
      }
      const count = occupancy(child);
      if (
        score < bestScore ||
        (score === bestScore && area < bestArea) ||
        (score === bestScore && area === bestArea && count < bestOccupancy)
      ) {
        best = index;
        bestScore = score;
        bestArea = area;
        bestOccupancy = count;
      }
    }
    node = node.children[best] as MotionNode<T>;
  }
  return node;
}

/**
 * Time-parameterized R-tree over linearly moving points. Leaves store the
 * motion of one object; every internal node stores a box with position and
 * velocity bounds that contain its descendants over the horizon. The base
 * implementation uses the TPR-tree insertion and split heuristics;
 * `TPRStarTree` overrides the variant with TPR* overlap-aware choices.
 */
export class TPRTree<T> implements MovingObjectIndex<T> {
  protected readonly _options: ResolvedMovingOptions;
  protected _variant: Variant;
  protected _records = new Map<number, MotionRecord<T>>();
  protected root: MotionNode<T> | null = null;
  protected _now = 0;
  protected _size = 0;
  protected _nextSeq = 0;

  constructor(options: TPRTreeOptions) {
    this._options = resolveMovingOptions(options, "TPRTree");
    this._variant = "tpr";
  }

  /** O(1): number of live objects. */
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

  /** O(1): configured prediction horizon. */
  get horizon(): number {
    return this._options.horizon;
  }

  /** O(log n) average: registers one object and its constant velocity. */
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
    const checkedPosition = validatePoint(position, this._options.dimensions, "position");
    const checkedVelocity = validatePoint(velocity, this._options.dimensions, "velocity");
    const anchorPosition = positionAt(checkedPosition, checkedVelocity, at, this._now);
    const record: MotionRecord<T> = {
      id,
      value,
      position: anchorPosition,
      velocity: checkedVelocity,
      seq: this._nextSeq++,
      node: null,
    };
    this._records.set(id, record);
    this._size++;
    this.placeRecord(record);
  }

  /** O(log n) average: puts a detached record into the tree. */
  private placeRecord(record: MotionRecord<T>): void {
    if (this.root === null) {
      const node = new MotionNode<T>(true, recordBox(record));
      node.entries.push(record);
      record.node = node;
      this.root = node;
    } else {
      this.root = insertRecord(this.root, record, this._options, this._variant);
    }
  }

  /**
   * O(log n) average: replaces one object's motion; `false` for an unknown id.
   * The object is removed from its leaf and reinserted, so its new motion is
   * clustered with nearby objects instead of stretching its old leaf's box.
   * Arguments are validated before the id lookup.
   */
  update(
    id: number,
    position: Point,
    velocity: Point,
    time = this._now,
  ): boolean {
    assertInteger(id, "id");
    const at = checkTime(time, "time");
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
    if (at < this._now) {
      throw new RangeError("time cannot precede the current reference time");
    }
    const record = this._records.get(id);
    if (record === undefined) {
      return false;
    }
    this.removeRecord(record);
    record.position = positionAt(checkedPosition, checkedVelocity, at, this._now);
    record.velocity = checkedVelocity;
    this.placeRecord(record);
    return true;
  }

  /** O(log n) average: removes one object; `false` for an unknown id. */
  delete(id: number): boolean {
    assertInteger(id, "id");
    const record = this._records.get(id);
    if (record === undefined) {
      return false;
    }
    this._records.delete(id);
    this._size--;
    this.removeRecord(record);
    return true;
  }

  /** O(log n + k) average: values whose positions intersect `bounds` at `time`. */
  searchAt(bounds: Bounds, time: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const at = checkTime(time, "time");
    if (at < this._now) {
      throw new RangeError("searchAt cannot query before the reference time");
    }
    const found: MotionRecord<T>[] = [];
    if (this.root !== null) {
      this.collectSearchAt(this.root, query, at, found);
    }
    found.sort((left, right) => left.seq - right.seq);
    return found.map((record) => record.value);
  }

  /**
   * O(log n + k) average, O(n) worst: values inside `bounds` at some time in
   * the closed interval `[from, to]`.
   */
  searchDuring(bounds: Bounds, from: number, to: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const start = checkTime(from, "from");
    const end = checkTime(to, "to");
    if (start > end) {
      throw new RangeError("from must not exceed to");
    }
    if (start < this._now) {
      throw new RangeError("searchDuring cannot query before the reference time");
    }
    const found: MotionRecord<T>[] = [];
    if (this.root !== null) {
      this.collectSearchDuring(this.root, query, start, end, found);
    }
    found.sort((left, right) => left.seq - right.seq);
    return found.map((record) => record.value);
  }

  /** O(log n + k log k) average: up to `k` nearest objects at `time`. */
  nearestAt(point: Point, time: number, k = 1): NearestResult<T>[] {
    const query = validatePoint(point, this._options.dimensions);
    const at = checkTime(time, "time");
    if (at < this._now) {
      throw new RangeError("nearestAt cannot query before the reference time");
    }
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0 || this.root === null) {
      return [];
    }
    const collector = new NearestCollector<MotionRecord<T>>(k);
    this.collectNearest(this.root, query, at, collector);
    return collector.results().map((candidate) => ({
      value: candidate.value.value,
      distance: candidate.distance,
    }));
  }

  /** O(n): moves the reference time forward and tightens every box. */
  advance(time: number): void {
    const at = checkTime(time, "time");
    if (at < this._now) {
      throw new RangeError("time cannot move backwards");
    }
    if (at === this._now) {
      return;
    }
    const delta = at - this._now;
    for (const record of this._records.values()) {
      for (let axis = 0; axis < record.position.length; axis++) {
        record.position[axis] =
          (record.position[axis] as number) +
          (record.velocity[axis] as number) * delta;
      }
    }
    this._now = at;
    if (this.root !== null) {
      this.recomputeAll(this.root);
    }
  }

  /** O(n): checks the registry, boxes, occupancy, depth, and size. */
  validate(): true | string {
    if (!Number.isFinite(this._now) || this._now < 0) {
      return "now must be a finite non-negative time";
    }
    if (this._size !== this._records.size) {
      return `size is ${this._size} but ${this._records.size} objects are registered`;
    }
    if (this._size === 0) {
      return this.root === null ? true : "r-tree root is not empty";
    }
    if (this.root === null) {
      return "r-tree root is missing";
    }
    const seen = new Set<MotionRecord<T>>();
    const inspection = this.validateNode(this.root, null, 0, seen);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `r-tree has ${inspection.count} objects but size is ${this._size}`;
    }
    for (const record of this._records.values()) {
      if (!seen.has(record)) {
        return `object ${record.id} is missing from the tree`;
      }
      if (record.node === null) {
        return `object ${record.id} has no leaf`;
      }
    }
    return true;
  }

  private removeRecord(record: MotionRecord<T>): void {
    const leaf = record.node;
    record.node = null;
    if (leaf === null) {
      return;
    }
    const index = leaf.entries.indexOf(record);
    if (index < 0) {
      return;
    }
    leaf.entries.splice(index, 1);

    let node: MotionNode<T> | null = leaf;
    while (node !== null) {
      const parent: MotionNode<T> | null = node.parent;
      if (occupancy(node) === 0) {
        if (parent === null) {
          this.root = null;
          return;
        }
        const position = parent.children.indexOf(node);
        if (position >= 0) {
          parent.children.splice(position, 1);
        }
        node.parent = null;
      } else {
        const bounds = nodeBounds(node);
        if (bounds !== undefined) {
          node.bounds = bounds;
        }
      }
      node = parent;
    }

    while (
      this.root !== null &&
      !this.root.leaf &&
      this.root.children.length === 1
    ) {
      const child = this.root.children[0] as MotionNode<T>;
      this.root = child;
      child.parent = null;
    }
    if (this.root !== null) {
      const bounds = nodeBounds(this.root);
      if (bounds !== undefined) {
        this.root.bounds = bounds;
      }
    }
  }

  private recomputeAll(node: MotionNode<T>): void {
    if (!node.leaf) {
      for (const child of node.children) {
        this.recomputeAll(child);
      }
    }
    const bounds = nodeBounds(node);
    if (bounds !== undefined) {
      node.bounds = bounds;
    }
  }

  private collectSearchAt(
    node: MotionNode<T>,
    query: Bounds,
    time: number,
    found: MotionRecord<T>[],
  ): void {
    if (!boundsIntersect(motionBoxAt(node.bounds, this._now, time), query)) {
      return;
    }
    if (node.leaf) {
      for (const record of node.entries) {
        const position = positionAt(
          record.position,
          record.velocity,
          this._now,
          time,
        );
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

  private collectSearchDuring(
    node: MotionNode<T>,
    query: Bounds,
    from: number,
    to: number,
    found: MotionRecord<T>[],
  ): void {
    if (!boundsIntersect(motionBoxEnvelope(node.bounds, this._now, from, to), query)) {
      return;
    }
    if (node.leaf) {
      for (const record of node.entries) {
        if (
          motionIntersectsBox(
            record.position,
            record.velocity,
            this._now,
            query,
            from,
            to,
          )
        ) {
          found.push(record);
        }
      }
      return;
    }
    for (const child of node.children) {
      this.collectSearchDuring(child, query, from, to, found);
    }
  }

  private collectNearest(
    node: MotionNode<T>,
    point: Point,
    time: number,
    collector: NearestCollector<MotionRecord<T>>,
  ): void {
    const nodeDistance = boxDistance(
      point,
      motionBoxAt(node.bounds, this._now, time),
    );
    if (
      collector.full &&
      nodeDistance >
        collector.threshold + pruneTolerance(nodeDistance, collector.threshold)
    ) {
      return;
    }
    if (node.leaf) {
      for (const record of node.entries) {
        const position = positionAt(
          record.position,
          record.velocity,
          this._now,
          time,
        );
        collector.add(
          record,
          euclideanDistance(point, position),
          record.seq,
        );
      }
      return;
    }
    const order = node.children.map((child, index) => ({
      child,
      index,
      distance: boxDistance(
        point,
        motionBoxAt(child.bounds, this._now, time),
      ),
    }));
    order.sort(
      (left, right) => left.distance - right.distance || left.index - right.index,
    );
    for (const item of order) {
      this.collectNearest(item.child, point, time, collector);
    }
  }

  private validateNode(
    node: MotionNode<T>,
    parent: MotionNode<T> | null,
    depth: number,
    seen: Set<MotionRecord<T>>,
  ): { count: number; leafDepth: number } | string {
    if (node.parent !== parent) {
      return "r-tree node has a broken parent link";
    }
    const defect = motionBoxDefect(node.bounds, this._options.dimensions);
    if (defect !== undefined) {
      return defect;
    }
    if (node.leaf) {
      if (node.children.length !== 0) {
        return "r-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "r-tree leaf is empty";
      }
      if (node.entries.length > this._options.maxEntries) {
        return "r-tree leaf exceeds maxEntries";
      }
      const boxes: MotionBox[] = [];
      for (const entry of node.entries) {
        if (seen.has(entry)) {
          return `object ${entry.id} is stored more than once`;
        }
        seen.add(entry);
        if (this._records.get(entry.id) !== entry) {
          return `object ${entry.id} is not registered`;
        }
        if (entry.node !== node) {
          return `object ${entry.id} has a stale leaf link`;
        }
        if (
          !Number.isInteger(entry.seq) ||
          entry.seq < 0 ||
          entry.seq >= this._nextSeq
        ) {
          return `object ${entry.id} has an invalid sequence`;
        }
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
        const box = recordBox(entry);
        if (
          !motionBoxContainsOverHorizon(
            node.bounds,
            box,
            this._options.horizon,
          )
        ) {
          return `r-tree leaf does not contain object ${entry.id} over the horizon`;
        }
        boxes.push(box);
      }
      const bounds = unionMotionBoxes(boxes);
      if (bounds === undefined || !motionBoxesEqual(bounds, node.bounds)) {
        return "r-tree leaf bounds are not tight";
      }
      return { count: node.entries.length, leafDepth: depth };
    }

    if (node.entries.length !== 0) {
      return "r-tree internal node holds entries";
    }
    if (node.children.length === 0) {
      return "r-tree internal node has no children";
    }
    if (node.children.length > this._options.maxEntries) {
      return "r-tree internal node exceeds maxEntries";
    }
    let count = 0;
    let leafDepth: number | null = null;
    const boxes: MotionBox[] = [];
    for (const child of node.children) {
      const result = this.validateNode(child, node, depth + 1, seen);
      if (typeof result === "string") {
        return result;
      }
      if (leafDepth === null) {
        leafDepth = result.leafDepth;
      } else if (leafDepth !== result.leafDepth) {
        return "r-tree leaves are at different depths";
      }
      count += result.count;
      boxes.push(child.bounds);
    }
    const bounds = unionMotionBoxes(boxes);
    if (bounds === undefined || !motionBoxesEqual(bounds, node.bounds)) {
      return "r-tree internal bounds are not tight";
    }
    return { count, leafDepth: leafDepth ?? depth };
  }
}

/**
 * TPR*-tree. It shares the time-parameterized representation with `TPRTree`
 * but chooses insertion paths by overlap enlargement and splits by overlap as
 * well as area, and tightens every ancestor box after each update.
 */
export class TPRStarTree<T> extends TPRTree<T> {
  constructor(options: TPRTreeOptions) {
    super(options);
    this._variant = "tprstar";
  }
}
