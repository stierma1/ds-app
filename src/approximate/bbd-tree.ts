import type { Bounds, Point } from "../core/index.ts";
import {
  boxDistance,
  pointInBounds,
  pruneTolerance,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import { NearestCollector } from "../spatial/geometry.ts";
import type { SpatialEntry } from "../spatial/types.ts";

import { ApproximateIndexBase } from "./base.ts";
import type { ApproximateCandidates } from "./base.ts";
import {
  compareMorton,
  dyadicBox,
  levelAxis,
  separatingLevel,
  splitCoordinate,
} from "./dyadic.ts";
import {
  boundsContains,
  boundsFarthestDistance,
  boundsIntersect,
  boundsOfEntries,
  expandBounds,
  nearestErrorBound,
  shouldPrune,
  validateEpsilon,
} from "./geometry.ts";
import {
  readApproximateEntries,
  readStructuralOption,
} from "./serialization.ts";
import type { ApproximateOptions } from "./types.ts";

/** How a BBD node divides its cell. */
const LEAF = 0;
/** A fair split: the cell's quadtree box is halved by one dyadic hyperplane. */
const SPLIT = 1;
/** A shrink: the cell is divided into a quadtree box (`left`) and the rest of the cell (`right`). */
const SHRINK = 2;

/**
 * One box-decomposition node. Its cell is the quadtree box `outer` minus the optional quadtree box
 * `hole`; `inner` is the tight bounding box of the entries in the cell.
 */
class BbdNode<T> {
  readonly kind: number;
  readonly outer: Bounds;
  readonly hole: Bounds | null;
  readonly inner: Bounds;
  /** For a shrink, the quadtree box around which the cell was divided; otherwise `null`. */
  shrinkBox: Bounds | null = null;
  readonly axis: number;
  readonly split: number;
  readonly entries: SpatialEntry<T>[] | null;
  /** True for a leaf whose entries all share one point; they are stored in insertion order. */
  readonly coincident: boolean;
  left: BbdNode<T> | null = null;
  right: BbdNode<T> | null = null;
  count = 0;

  constructor(
    kind: number,
    outer: Bounds,
    hole: Bounds | null,
    inner: Bounds,
    axis: number,
    split: number,
    entries: SpatialEntry<T>[] | null,
    coincident: boolean,
  ) {
    this.kind = kind;
    this.outer = outer;
    this.hole = hole;
    this.inner = inner;
    this.axis = axis;
    this.split = split;
    this.entries = entries;
    this.coincident = coincident;
  }
}

/**
 * Compressed quadtree over Morton-sorted entries, stored as parallel arrays. Node `i` covers the
 * sorted range `[lo[i], hi[i])`; an internal node splits at level `key[i]` into `left[i]` and
 * `right[i]`, and a leaf (`key[i] = -1`) is a run of coincident entries.
 */
interface CompressedTree {
  lo: number[];
  hi: number[];
  key: number[];
  left: number[];
  right: number[];
  root: number;
}

/**
 * O(n): Cartesian tree of the separating levels of Morton-adjacent entries. Within any node's range
 * the highest separating level is unique, so the tree is binary and every node is the smallest
 * quadtree box (with empty splits skipped) of its entries.
 */
function compressedTree<T>(sorted: readonly SpatialEntry<T>[]): CompressedTree {
  const tree: CompressedTree = {
    lo: [],
    hi: [],
    key: [],
    left: [],
    right: [],
    root: -1,
  };
  const add = (lo: number, hi: number, key: number): number => {
    tree.lo.push(lo);
    tree.hi.push(hi);
    tree.key.push(key);
    tree.left.push(-1);
    tree.right.push(-1);
    return tree.lo.length - 1;
  };
  let runStart = 0;
  let current = -1;
  const stack: number[] = [];
  for (let index = 1; index <= sorted.length; index++) {
    const level =
      index === sorted.length
        ? Number.POSITIVE_INFINITY
        : separatingLevel(
            (sorted[index - 1] as SpatialEntry<T>).point,
            (sorted[index] as SpatialEntry<T>).point,
          );
    if (level < 0) {
      continue;
    }
    const leaf = add(runStart, index, -1);
    runStart = index;
    current = leaf;
    // Close every pending node whose level is below the next separation.
    while (stack.length > 0 && (tree.key[stack[stack.length - 1] as number] as number) < level) {
      const top = stack.pop() as number;
      tree.right[top] = current;
      tree.hi[top] = tree.hi[current] as number;
      current = top;
    }
    if (index < sorted.length) {
      const node = add(tree.lo[current] as number, -1, level);
      tree.left[node] = current;
      stack.push(node);
    }
  }
  tree.root = current;
  return tree;
}

/** Inputs shared by one decomposition. */
interface DecompositionContext<T> {
  sorted: SpatialEntry<T>[];
  tree: CompressedTree;
  dimensions: number;
  leafSize: number;
  maxDepth: number;
  boxes: Array<Bounds | undefined>;
}

function weight(tree: CompressedTree, node: number): number {
  return (tree.hi[node] as number) - (tree.lo[node] as number);
}

function containsNode(tree: CompressedTree, ancestor: number, node: number): boolean {
  return (
    (tree.lo[ancestor] as number) <= (tree.lo[node] as number) &&
    (tree.hi[node] as number) <= (tree.hi[ancestor] as number)
  );
}

/** O(d), memoized: quadtree box of a compressed-tree node. */
function cellBox<T>(context: DecompositionContext<T>, node: number): Bounds {
  const cached = context.boxes[node];
  if (cached !== undefined) {
    return cached;
  }
  const box = dyadicBox(
    (context.sorted[context.tree.lo[node] as number] as SpatialEntry<T>).point,
    context.tree.key[node] as number,
  );
  context.boxes[node] = box;
  return box;
}

function unionBox(a: Bounds, b: Bounds): Bounds {
  const min = new Array<number>(a.min.length);
  const max = new Array<number>(a.max.length);
  for (let axis = 0; axis < a.min.length; axis++) {
    min[axis] = Math.min(a.min[axis] as number, b.min[axis] as number);
    max[axis] = Math.max(a.max[axis] as number, b.max[axis] as number);
  }
  return { min, max };
}

/** O(m·d): a leaf holding the entries of cell `top` minus cell `hole`. */
function makeLeaf<T>(
  context: DecompositionContext<T>,
  top: number,
  hole: number,
): BbdNode<T> {
  const { sorted, tree } = context;
  const entries: SpatialEntry<T>[] = [];
  const lo = tree.lo[top] as number;
  const hi = tree.hi[top] as number;
  const holeLo = hole < 0 ? hi : (tree.lo[hole] as number);
  const holeHi = hole < 0 ? hi : (tree.hi[hole] as number);
  for (let index = lo; index < holeLo; index++) {
    entries.push(sorted[index] as SpatialEntry<T>);
  }
  for (let index = holeHi; index < hi; index++) {
    entries.push(sorted[index] as SpatialEntry<T>);
  }
  const node = new BbdNode<T>(
    LEAF,
    cellBox(context, top),
    hole < 0 ? null : cellBox(context, hole),
    boundsOfEntries(entries, context.dimensions),
    -1,
    0,
    entries,
    (tree.key[top] as number) < 0,
  );
  node.count = entries.length;
  return node;
}

function internalNode<T>(
  context: DecompositionContext<T>,
  kind: number,
  top: number,
  hole: number,
  axis: number,
  split: number,
  left: BbdNode<T>,
  right: BbdNode<T>,
): BbdNode<T> {
  const node = new BbdNode<T>(
    kind,
    cellBox(context, top),
    hole < 0 ? null : cellBox(context, hole),
    unionBox(left.inner, right.inner),
    axis,
    split,
    null,
    false,
  );
  node.left = left;
  node.right = right;
  node.count = left.count + right.count;
  return node;
}

/** A fair split of compressed node `top`; `hole` follows the child that contains it. */
function fairSplit<T>(
  context: DecompositionContext<T>,
  top: number,
  hole: number,
  depth: number,
): BbdNode<T> {
  const { tree, sorted } = context;
  const leftChild = tree.left[top] as number;
  const rightChild = tree.right[top] as number;
  const holeLeft = hole >= 0 && containsNode(tree, leftChild, hole) ? hole : -1;
  const holeRight = hole >= 0 && holeLeft < 0 ? hole : -1;
  const key = tree.key[top] as number;
  const left = decompose(context, leftChild, holeLeft, depth + 1);
  const right = decompose(context, rightChild, holeRight, depth + 1);
  return internalNode(
    context,
    SPLIT,
    top,
    hole,
    levelAxis(key, context.dimensions),
    splitCoordinate(
      key,
      (sorted[tree.lo[leftChild] as number] as SpatialEntry<T>).point,
      (sorted[tree.lo[rightChild] as number] as SpatialEntry<T>).point,
    ),
    left,
    right,
  );
}

/** A shrink of cell (`top`, `hole`) around quadtree box `box` (a compressed node inside the cell). */
function shrink<T>(
  context: DecompositionContext<T>,
  top: number,
  hole: number,
  box: number,
  depth: number,
): BbdNode<T> {
  const innerHole =
    hole >= 0 && containsNode(context.tree, box, hole) ? hole : -1;
  const inside = decompose(context, box, innerHole, depth + 1);
  const outside = decompose(context, top, box, depth + 1);
  const node = internalNode(context, SHRINK, top, hole, -1, 0, inside, outside);
  node.shrinkBox = cellBox(context, box);
  return node;
}

/**
 * Balanced box decomposition of the cell (`top` minus `hole`) with `m` entries. A hole-free cell is
 * fair-split when both halves hold at most `2m/3` entries, and otherwise shrunk around the first
 * box on its heavy path holding at most `2m/3` (and so at least `m/3`) entries. A cell with a hole
 * is cut on the path towards the hole; it reaches pieces of at most `2m/3` entries within three
 * levels, so the depth is at most `3 log_{3/2}(n / leafSize) + 3`. Every cell is a quadtree box
 * minus at most one quadtree box, which bounds the aspect ratio of the decomposition.
 */
function decompose<T>(
  context: DecompositionContext<T>,
  top: number,
  hole: number,
  depth: number,
): BbdNode<T> {
  const { tree } = context;
  if (hole >= 0 && (tree.left[top] === hole || tree.right[top] === hole)) {
    // The cell holds exactly the hole's sibling, whose quadtree box lies inside the cell.
    top = tree.left[top] === hole ? (tree.right[top] as number) : (tree.left[top] as number);
    hole = -1;
  }
  const size = weight(tree, top) - (hole < 0 ? 0 : weight(tree, hole));
  if (
    size <= context.leafSize ||
    depth >= context.maxDepth ||
    (tree.key[top] as number) < 0
  ) {
    return makeLeaf(context, top, hole);
  }

  if (hole < 0) {
    let node = top;
    while (true) {
      const leftChild = tree.left[node] as number;
      const rightChild = tree.right[node] as number;
      const heavy =
        weight(tree, leftChild) >= weight(tree, rightChild) ? leftChild : rightChild;
      if (3 * weight(tree, heavy) > 2 * size) {
        if ((tree.key[heavy] as number) < 0) {
          return shrink(context, top, hole, heavy, depth);
        }
        node = heavy;
        continue;
      }
      if (node === top) {
        return fairSplit(context, top, hole, depth);
      }
      return shrink(context, top, hole, heavy, depth);
    }
  }

  // Walk the path from `top` towards the hole until the cell below holds at most 2m/3 entries.
  const holeWeight = weight(tree, hole);
  let previous = top;
  let node = top;
  while (true) {
    const leftChild = tree.left[node] as number;
    node = containsNode(tree, leftChild, hole)
      ? leftChild
      : (tree.right[node] as number);
    const below = weight(tree, node) - holeWeight;
    if (3 * below <= 2 * size) {
      break;
    }
    previous = node;
  }
  const below = weight(tree, node) - holeWeight;
  if (3 * below >= size) {
    return shrink(context, top, hole, node, depth);
  }
  if (previous === top) {
    return fairSplit(context, top, hole, depth);
  }
  return shrink(context, top, hole, previous, depth);
}

/** O(n log n): Morton sort, compressed quadtree, and balanced box decomposition. */
function buildBbd<T>(
  entries: SpatialEntry<T>[],
  dimensions: number,
  leafSize: number,
  maxDepth: number,
): BbdNode<T> {
  const sorted = [...entries].sort(
    (a, b) => compareMorton(a.point, b.point) || a.seq - b.seq,
  );
  const tree = compressedTree(sorted);
  return decompose(
    { sorted, tree, dimensions, leafSize, maxDepth, boxes: [] },
    tree.root,
    -1,
    0,
  );
}

/** O(n): appends every active entry in a subtree. */
function collectSubtree<T>(root: BbdNode<T>, out: SpatialEntry<T>[]): void {
  const stack: BbdNode<T>[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as BbdNode<T>;
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (entry.active) {
          out.push(entry);
        }
      }
      continue;
    }
    if (node.right !== null) {
      stack.push(node.right);
    }
    if (node.left !== null) {
      stack.push(node.left);
    }
  }
}

/** O(d): true when both corners are finite and ordered. */
function validBox(bounds: Bounds): boolean {
  for (let axis = 0; axis < bounds.min.length; axis++) {
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    if (!Number.isFinite(min) || !Number.isFinite(max) || min > max) {
      return false;
    }
  }
  return true;
}

/** O(d): exact box equality, used to detect corrupted stored bounding data. */
function sameBox(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.min[axis] as number) !== (b.min[axis] as number) ||
      (a.max[axis] as number) !== (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** O(d): true when the point lies strictly inside the box on every axis. */
function strictlyInside(point: Point, box: Bounds): boolean {
  for (let axis = 0; axis < point.length; axis++) {
    const coordinate = point[axis] as number;
    if (
      coordinate <= (box.min[axis] as number) ||
      coordinate >= (box.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** O(d): true when the open interior of `box` meets the closed box `other`. */
function meetsInterior(box: Bounds, other: Bounds): boolean {
  for (let axis = 0; axis < box.min.length; axis++) {
    if (
      (other.max[axis] as number) <= (box.min[axis] as number) ||
      (other.min[axis] as number) >= (box.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** Binary min-heap of BBD nodes keyed by their distance lower bound. */
class NodeQueue<T> {
  private readonly nodes: BbdNode<T>[] = [];
  private readonly keys: number[] = [];

  get size(): number {
    return this.nodes.length;
  }

  peekKey(): number {
    return this.keys[0] as number;
  }

  push(node: BbdNode<T>, key: number): void {
    const nodes = this.nodes;
    const keys = this.keys;
    let index = nodes.length;
    nodes.push(node);
    keys.push(key);
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if ((keys[parent] as number) <= key) {
        break;
      }
      nodes[index] = nodes[parent] as BbdNode<T>;
      keys[index] = keys[parent] as number;
      index = parent;
    }
    nodes[index] = node;
    keys[index] = key;
  }

  pop(): BbdNode<T> {
    const nodes = this.nodes;
    const keys = this.keys;
    const top = nodes[0] as BbdNode<T>;
    const lastNode = nodes.pop() as BbdNode<T>;
    const lastKey = keys.pop() as number;
    const length = nodes.length;
    if (length > 0) {
      let index = 0;
      while (true) {
        const left = index * 2 + 1;
        if (left >= length) {
          break;
        }
        const right = left + 1;
        const child =
          right < length && (keys[right] as number) < (keys[left] as number)
            ? right
            : left;
        if ((keys[child] as number) >= lastKey) {
          break;
        }
        nodes[index] = nodes[child] as BbdNode<T>;
        keys[index] = keys[child] as number;
        index = child;
      }
      nodes[index] = lastNode;
      keys[index] = lastKey;
    }
    return top;
  }
}

/**
 * Balanced box-decomposition tree (BBD-tree, Arya, Mount, Netanyahu, Silverman, and Wu) over
 * points in `d` dimensions. Each node's cell is a quadtree box (`outer`) minus at most one quadtree
 * box (`hole`), and the node also keeps the tight box of its entries (`inner`). The build
 * alternates fair splits and shrinks so that the entry count falls by a constant factor every
 * three levels: the depth is O(log n), every leaf holds at most `leafSize` entries unless they
 * coincide, and the cells have bounded aspect ratio.
 *
 * Range queries descend only where the inner box meets the widened query box and report a whole
 * subtree once its inner box is inside it. Nearest-neighbour search is a best-first (priority)
 * search on box distance that stops once the closest unvisited box is beyond the current worst
 * distance divided by `1 + epsilon`, so every reported result is within that factor of the true
 * distance; `epsilon = 0` selects the exact mode. Mutations are recorded and the tree is rebuilt
 * before the next query.
 */
export class BBDTree<T> extends ApproximateIndexBase<T> {
  private _root: BbdNode<T> | null = null;
  private _dirty = false;

  /** O(1); requires `dimensions` and `epsilon`, plus optional metric, leaf size, and depth cap. */
  constructor(options: ApproximateOptions) {
    super(options, "BBDTree");
  }

  /** O(n log n): validates a serialized BBD-tree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<ApproximateOptions>,
  ): BBDTree<T> {
    return deserializeBbdPayload<T, BBDTree<T>>(
      json,
      "BBDTree",
      options,
      (resolved) => new BBDTree<T>(resolved),
    );
  }

  protected override get serializationType(): string {
    return "BBDTree";
  }

  protected override serializationExtras(): Record<string, unknown> {
    return { leafSize: this.leafSize, maxDepth: this.maxDepth };
  }

  /** O(n log n): replaces the contents with a fresh decomposition. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuild();
  }

  protected override get dirty(): boolean {
    return this._dirty;
  }

  protected override onInsert(_entry: SpatialEntry<T>): void {
    this._dirty = true;
  }

  protected override onDelete(_entry: SpatialEntry<T>): void {
    if (this._size === 0) {
      this._root = null;
      this._dirty = false;
      return;
    }
    this._dirty = true;
  }

  protected override onClear(): void {
    this._root = null;
    this._dirty = false;
  }

  protected override searchApproximate(bounds: Bounds, epsilon: number): T[] {
    this.ensureBuilt();
    if (this._root === null) {
      return [];
    }
    const target = expandBounds(bounds, epsilon, this.dimensions);
    const found: SpatialEntry<T>[] = [];
    const stack: BbdNode<T>[] = [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as BbdNode<T>;
      // Arya-Mount approximate range search: prune on the EXACT box, report on the widened one.
      // A cell that misses the exact box holds nothing that must be reported; a cell inside the
      // widened box is reported whole. Only cells that meet the exact box and cross the widened
      // boundary are opened, which is what bounds the cost by O(log n + ε^{-(d-1)} + k).
      if (!boundsIntersect(node.inner, bounds)) {
        continue;
      }
      if (boundsContains(target, node.inner)) {
        collectSubtree(node, found);
        continue;
      }
      if (node.entries !== null) {
        for (const entry of node.entries) {
          if (entry.active && pointInBounds(entry.point, target)) {
            found.push(entry);
          }
        }
        continue;
      }
      if (node.right !== null) {
        stack.push(node.right);
      }
      if (node.left !== null) {
        stack.push(node.left);
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestApproximate(
    point: Point,
    k: number,
    epsilon: number,
  ): ApproximateCandidates<T> {
    if (!this.euclidean) {
      return { candidates: this.scanNearest(point, k), errorBound: 1 };
    }
    this.ensureBuilt();
    if (this._root === null) {
      return { candidates: [], errorBound: 1 };
    }
    const collector = new NearestCollector<T>(k);
    let minPruned = Number.POSITIVE_INFINITY;
    const queue = new NodeQueue<T>();
    queue.push(this._root, boxDistance(point, this._root.inner));
    while (queue.size > 0) {
      const lower = queue.peekKey();
      if (shouldPrune(lower, collector.threshold, epsilon)) {
        // Every queued box is at least this far away.
        minPruned = lower;
        break;
      }
      const node = queue.pop();
      if (node.entries !== null) {
        if (node.coincident) {
          // The entries share one point and are in insertion order, so only the first k can
          // outrank anything: one distance serves the whole bucket.
          const first = node.entries[0] as SpatialEntry<T>;
          const distance = this.distance(point, first.point);
          const limit = Math.min(k, node.entries.length);
          for (let index = 0; index < limit; index++) {
            const entry = node.entries[index] as SpatialEntry<T>;
            collector.add(entry.value, distance, entry.seq);
          }
          continue;
        }
        for (const entry of node.entries) {
          collector.add(entry.value, this.distance(point, entry.point), entry.seq);
        }
        continue;
      }
      const left = node.left as BbdNode<T>;
      const right = node.right as BbdNode<T>;
      queue.push(left, boxDistance(point, left.inner));
      queue.push(right, boxDistance(point, right.inner));
    }
    const candidates = collector.results();
    const best =
      candidates.length === 0
        ? Number.POSITIVE_INFINITY
        : (candidates[candidates.length - 1] as DistanceCandidate<T>).distance;
    return { candidates, errorBound: nearestErrorBound(best, minPruned, epsilon) };
  }

  protected override annulusExact(
    center: Point,
    inner: number,
    outer: number,
  ): T[] {
    if (!this.euclidean) {
      const found: SpatialEntry<T>[] = [];
      for (const entry of this.entries) {
        if (!entry.active) {
          continue;
        }
        const distance = this.distance(center, entry.point);
        if (distance >= inner && distance <= outer) {
          found.push(entry);
        }
      }
      return found.map((entry) => entry.value);
    }
    this.ensureBuilt();
    if (this._root === null) {
      return [];
    }
    const found: SpatialEntry<T>[] = [];
    const stack: BbdNode<T>[] = [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as BbdNode<T>;
      const lower = boxDistance(center, node.inner);
      if (lower > outer + pruneTolerance(lower, outer)) {
        continue;
      }
      const upper = boundsFarthestDistance(center, node.inner);
      if (upper < inner - pruneTolerance(upper, inner)) {
        continue;
      }
      if (node.entries !== null) {
        for (const entry of node.entries) {
          if (!entry.active) {
            continue;
          }
          const distance = this.distance(center, entry.point);
          if (distance >= inner && distance <= outer) {
            found.push(entry);
          }
        }
        continue;
      }
      if (node.right !== null) {
        stack.push(node.right);
      }
      if (node.left !== null) {
        stack.push(node.left);
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override validateStructure(): true | string {
    if (this._size === 0) {
      return this._root === null ? true : "BBD-tree root is not empty";
    }
    if (this._root === null) {
      return "BBD-tree root is missing";
    }
    const count = this.inspectNode(this._root, null, 0);
    if (typeof count === "string") {
      return count;
    }
    if (count !== this._size) {
      return `BBD-tree stores ${count} entries but size is ${this._size}`;
    }
    return true;
  }

  private ensureBuilt(): void {
    if (this._dirty) {
      this.rebuild();
    }
  }

  private rebuild(): void {
    this.compact();
    const active = this.activeEntries();
    if (active.length === 0) {
      this._root = null;
      this._dirty = false;
      return;
    }
    this._root = buildBbd(active, this.dimensions, this.leafSize, this.maxDepth);
    this._dirty = false;
  }

  private inspectNode(
    node: BbdNode<T>,
    parent: BbdNode<T> | null,
    depth: number,
  ): number | string {
    if (!validBox(node.inner) || !validBox(node.outer)) {
      return "BBD-tree node has an invalid bounding box";
    }
    if (node.hole !== null && !validBox(node.hole)) {
      return "BBD-tree node has an invalid hole";
    }
    if (!boundsContains(node.outer, node.inner)) {
      return "BBD-tree inner box escapes its outer cell";
    }
    if (node.hole !== null && !boundsContains(node.outer, node.hole)) {
      return "BBD-tree hole escapes its outer cell";
    }
    if (depth > this.maxDepth) {
      return "BBD-tree is deeper than maxDepth";
    }
    if (parent !== null) {
      if (!boundsContains(parent.outer, node.outer)) {
        return "BBD-tree cell escapes its parent";
      }
      // A child's hole contains its parent's hole, or the child's cell lies outside it.
      if (
        parent.hole !== null &&
        (node.hole === null || !boundsContains(node.hole, parent.hole)) &&
        meetsInterior(parent.hole, node.outer)
      ) {
        return "BBD-tree cell overlaps its parent's hole";
      }
    }

    if (node.kind === LEAF) {
      if (node.entries === null || node.left !== null || node.right !== null) {
        return "BBD-tree leaf has children";
      }
      if (node.entries.length === 0) {
        return "BBD-tree leaf is empty";
      }
      const expected = boundsOfEntries(node.entries, this.dimensions);
      if (!sameBox(expected, node.inner)) {
        return "BBD-tree leaf inner box does not match its entries";
      }
      const first = (node.entries[0] as SpatialEntry<T>).point;
      let coincident = true;
      let previousSeq = -1;
      for (const entry of node.entries) {
        if (!entry.active) {
          return "BBD-tree leaf contains an inactive entry";
        }
        if (!pointInBounds(entry.point, node.inner)) {
          return "BBD-tree entry lies outside its inner box";
        }
        if (node.hole !== null && strictlyInside(entry.point, node.hole)) {
          return "BBD-tree entry lies inside its cell's hole";
        }
        for (let axis = 0; axis < this.dimensions; axis++) {
          if (entry.point[axis] !== first[axis]) {
            coincident = false;
          }
        }
        if (node.coincident && entry.seq <= previousSeq) {
          return "BBD-tree coincident bucket is not in insertion order";
        }
        previousSeq = entry.seq;
      }
      if (node.coincident && !coincident) {
        return "BBD-tree coincident bucket holds distinct points";
      }
      if (!coincident && node.entries.length > this.leafSize && depth < this.maxDepth) {
        return "BBD-tree leaf exceeds leafSize";
      }
      if (node.count !== node.entries.length) {
        return "BBD-tree leaf count is wrong";
      }
      return node.entries.length;
    }

    if (node.entries !== null || node.left === null || node.right === null) {
      return "BBD-tree internal node is missing a child";
    }
    if (node.kind === SPLIT) {
      if (node.axis < 0 || node.axis >= this.dimensions) {
        return "BBD-tree split axis is out of range";
      }
      if (
        (node.left.inner.max[node.axis] as number) > node.split ||
        (node.right.inner.min[node.axis] as number) < node.split
      ) {
        return "BBD-tree split does not separate its children";
      }
    } else if (node.kind === SHRINK) {
      const box = node.shrinkBox;
      if (box === null || !validBox(box) || !boundsContains(node.outer, box)) {
        return "BBD-tree shrink box is missing or escapes its cell";
      }
      if (!boundsContains(box, node.left.outer)) {
        return "BBD-tree inner child escapes its shrink box";
      }
      // The outer child either carries the shrink box as its hole or lies outside it.
      if (
        (node.right.hole === null || !sameBox(node.right.hole, box)) &&
        meetsInterior(box, node.right.outer)
      ) {
        return "BBD-tree shrink box overlaps the outer child";
      }
    } else {
      return "BBD-tree node has an unknown kind";
    }
    const left = this.inspectNode(node.left, node, depth + 1);
    if (typeof left === "string") {
      return left;
    }
    const right = this.inspectNode(node.right, node, depth + 1);
    if (typeof right === "string") {
      return right;
    }
    if (!sameBox(unionBox(node.left.inner, node.right.inner), node.inner)) {
      return "BBD-tree internal inner box does not match its children";
    }
    if (node.count !== left + right) {
      return "BBD-tree node count is wrong";
    }
    return node.count;
  }
}

/** Shared static-deserialize implementation; AnnulusIndex reuses it with its own type tag. */
export function deserializeBbdPayload<T, R extends BBDTree<T>>(
  json: unknown,
  type: string,
  options: Partial<ApproximateOptions> | undefined,
  create: (options: ApproximateOptions) => R,
): R {
  const payload = readApproximateEntries<T>(json, type);
  if (
    options?.dimensions !== undefined &&
    options.dimensions !== payload.dimensions
  ) {
    throw new TypeError("dimensions do not match the serialized value");
  }
  const epsilon = options?.epsilon ?? payload.epsilon;
  if (options?.epsilon !== undefined && options.epsilon !== payload.epsilon) {
    throw new TypeError("epsilon does not match the serialized value");
  }
  validateEpsilon(epsilon);
  const storedLeafSize = readStructuralOption(payload.record, "leafSize");
  if (
    options?.leafSize !== undefined &&
    storedLeafSize !== undefined &&
    options.leafSize !== storedLeafSize
  ) {
    throw new TypeError("leafSize does not match the serialized value");
  }
  const storedMaxDepth = readStructuralOption(payload.record, "maxDepth");
  if (
    options?.maxDepth !== undefined &&
    storedMaxDepth !== undefined &&
    options.maxDepth !== storedMaxDepth
  ) {
    throw new TypeError("maxDepth does not match the serialized value");
  }
  const tree = create({
    dimensions: payload.dimensions,
    epsilon,
    metric: options?.metric,
    leafSize: options?.leafSize ?? storedLeafSize,
    maxDepth: options?.maxDepth ?? storedMaxDepth,
  });
  tree.build(payload.entries);
  return tree;
}
