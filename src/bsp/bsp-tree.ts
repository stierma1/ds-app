import {
  assertDefined,
  ContainerBase,
  resolveRandomSource,
} from "../core/index.ts";
import type { Point, RandomSource } from "../core/index.ts";

import {
  classifyPolygon,
  clonePolygon,
  DEFAULT_EPSILON,
  longestEdgeSquared,
  MIN_DIMENSIONS,
  normalizePolygon,
  planeIsNormalized,
  pointSide,
  polygonDimensions,
  polygonScale,
  ROUNDING_SLACK,
  samePlane,
  scaleTolerance,
  signedDistance,
  splitPolygon,
  validateFreeQueryPoint,
  validatePoint,
} from "./geometry.ts";
import type { PolygonScale, PolygonSplit } from "./geometry.ts";
import { readBSPPayload, serializeBSP } from "./serialization.ts";
import type {
  BSPOptions,
  BSPTree as BSPTreeContract,
  Plane,
  Polygon,
  SplitterStrategy,
} from "./types.ts";

const BEST_CANDIDATE_LIMIT = 16;
/** Inactive logical entries tolerated before `delete` compacts `_entries`. */
const COMPACT_MIN_INACTIVE = 32;

/**
 * One stored polygon fragment. Fragments of the same logical entry share `ownerId` and point at
 * the entry through `owner`, so `query` reaches the entry without scanning `_entries`. `slot` is
 * the fragment's index in `node.entries`, so `delete` removes it in O(1).
 */
interface StoredPolygon<T> {
  polygon: Polygon;
  value: T;
  ownerId: number;
  owner: LogicalEntry<T>;
  node: BSPNode<T> | null;
  slot: number;
}

/**
 * One logical entry supplied by the caller; splitting produces several stored fragments. `scale`
 * is the logical polygon's size (see `PolygonScale`); every fragment is classified with the
 * tolerance it implies, so cuts never shrink the tolerance a fragment is judged by.
 */
interface LogicalEntry<T> {
  id: number;
  value: T;
  seq: number;
  polygon: Polygon;
  scale: PolygonScale;
  active: boolean;
  fragments: StoredPolygon<T>[];
}

/**
 * The active logical entries sharing one value, in insertion order from `head`. `delete` always
 * removes the first of them, so it advances `head` instead of shifting the array.
 */
interface ValueBucket<T> {
  entries: LogicalEntry<T>[];
  head: number;
}

/** A queued build item carrying the logical entry it belongs to. */
interface BuildItem<T> {
  polygon: Polygon;
  owner: LogicalEntry<T>;
}

/**
 * A polygon/value pair detached from any tree, used by the CSG algorithms. `scale` is that of the
 * logical polygon the fragment was cut from.
 */
interface PolygonPair<T> {
  polygon: Polygon;
  value: T;
  scale: PolygonScale;
}

/** A polygon, its value, and the scale its tolerance is computed from. */
type ScaledPair<T> = [Polygon, T, PolygonScale];

/**
 * One node of the binary space partition. `parent` lets `delete` prune upward only. `extent` is
 * the size of the logical polygon whose plane the node uses; point queries treat a point as on
 * the plane within `epsilon · extent` (plus rounding).
 */
class BSPNode<T> {
  plane: Plane;
  extent: number;
  entries: StoredPolygon<T>[] = [];
  front: BSPNode<T> | null = null;
  back: BSPNode<T> | null = null;
  parent: BSPNode<T> | null;
  /** Set once `delete` splices the node out of the tree. */
  removed = false;

  constructor(plane: Plane, extent: number, parent: BSPNode<T> | null) {
    this.plane = plane;
    this.extent = extent;
    this.parent = parent;
  }
}

/**
 * One node of a temporary CSG operand: a structural copy of a tree's planes and fragments that
 * the CSG algorithms clip and invert in place without touching the source tree.
 */
interface CSGNode<T> {
  plane: Plane;
  pairs: PolygonPair<T>[];
  front: CSGNode<T> | null;
  back: CSGNode<T> | null;
}

/** One link of the ancestor chain `validate` carries down the tree. */
interface AncestorLink {
  plane: Plane;
  side: 1 | -1;
  previous: AncestorLink | null;
}

/** O(1): copies a plane so callers cannot mutate the tree's split plane. */
function clonePlane(plane: Plane): Plane {
  return { normal: [...plane.normal], offset: plane.offset };
}

/** O(v·d): the same polygon facing the other way (reversed winding, negated plane). */
function flipPolygon(polygon: Polygon): Polygon {
  const result: Polygon = {
    vertices: [...polygon.vertices].reverse(),
    plane: {
      normal: polygon.plane.normal.map((value) => -value),
      offset: -polygon.plane.offset,
    },
  };
  if (polygon.data !== undefined) {
    result.data = polygon.data;
  }
  return result;
}

/**
 * O(v·d): which sides of `plane` the polygon reaches beyond the tolerance of `scale` plus one more
 * rounding allowance. `validate` uses this slightly looser test so the cut vertices created by
 * splitting (convex combinations rounded to the nearest double) are not reported as off-plane.
 */
function polygonReach(
  polygon: Polygon,
  plane: Plane,
  epsilon: number,
  scale: PolygonScale,
): { front: boolean; back: boolean } {
  const tolerance =
    scaleTolerance(scale, epsilon) + ROUNDING_SLACK * scale.magnitude;
  let front = false;
  let back = false;
  for (const vertex of polygon.vertices) {
    const side = pointSide(plane, vertex, tolerance);
    if (side > 0) {
      front = true;
    } else if (side < 0) {
      back = true;
    }
  }
  return { front, back };
}

/** O(n): copies a tree's planes and fragments into a detached CSG operand, iteratively. */
function copyForCSG<T>(root: BSPNode<T>): CSGNode<T> {
  const copy = (node: BSPNode<T>): CSGNode<T> => ({
    plane: clonePlane(node.plane),
    pairs: node.entries.map((stored) => ({
      polygon: stored.polygon,
      value: stored.value,
      scale: stored.owner.scale,
    })),
    front: null,
    back: null,
  });
  const result = copy(root);
  const stack: Array<[BSPNode<T>, CSGNode<T>]> = [[root, result]];
  while (stack.length > 0) {
    const [source, target] = stack.pop() as [BSPNode<T>, CSGNode<T>];
    if (source.front !== null) {
      target.front = copy(source.front);
      stack.push([source.front, target.front]);
    }
    if (source.back !== null) {
      target.back = copy(source.back);
      stack.push([source.back, target.back]);
    }
  }
  return result;
}

/** O(n): negates every plane and polygon and swaps every front/back child, in place. */
function invertCSG<T>(root: CSGNode<T>): void {
  const stack: CSGNode<T>[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as CSGNode<T>;
    node.plane = {
      normal: node.plane.normal.map((value) => -value),
      offset: -node.plane.offset,
    };
    node.pairs = node.pairs.map((pair) => ({
      polygon: flipPolygon(pair.polygon),
      value: pair.value,
      scale: pair.scale,
    }));
    const front = node.front;
    node.front = node.back;
    node.back = front;
    if (node.front !== null) {
      stack.push(node.front);
    }
    if (node.back !== null) {
      stack.push(node.back);
    }
  }
}

/**
 * O(visited nodes + fragments) with an explicit stack: keeps the parts of `pairs` in front of the
 * solid `root`, dropping parts that reach an empty back cell. Coplanar polygons follow their own
 * orientation. A branch stops as soon as no pieces remain.
 */
function clipPairsTo<T>(
  root: CSGNode<T>,
  pairs: PolygonPair<T>[],
  epsilon: number,
): PolygonPair<T>[] {
  const output: PolygonPair<T>[] = [];
  const stack: Array<{ node: CSGNode<T>; pairs: PolygonPair<T>[] }> = [
    { node: root, pairs },
  ];
  while (stack.length > 0) {
    const frame = stack.pop() as { node: CSGNode<T>; pairs: PolygonPair<T>[] };
    const node = frame.node;
    const frontPairs: PolygonPair<T>[] = [];
    const backPairs: PolygonPair<T>[] = [];
    for (const pair of frame.pairs) {
      const split = splitPolygon(pair.polygon, node.plane, epsilon, pair.scale);
      if (split.classification === "coplanar") {
        if (split.coplanarFront === true) {
          frontPairs.push(pair);
        } else {
          backPairs.push(pair);
        }
      } else {
        if (split.front !== undefined) {
          frontPairs.push({ polygon: split.front, value: pair.value, scale: pair.scale });
        }
        if (split.back !== undefined) {
          backPairs.push({ polygon: split.back, value: pair.value, scale: pair.scale });
        }
      }
    }
    // Same order as the recursive definition: the front subtree's output precedes the back's.
    if (node.back !== null && backPairs.length > 0) {
      stack.push({ node: node.back, pairs: backPairs });
    }
    if (node.front === null) {
      for (const pair of frontPairs) {
        output.push(pair);
      }
    } else if (frontPairs.length > 0) {
      stack.push({ node: node.front, pairs: frontPairs });
    }
  }
  return output;
}

/** O(|target| · clip cost): clips every polygon stored in `target` against `solid`, in place. */
function clipCSGTo<T>(
  target: CSGNode<T>,
  solid: CSGNode<T>,
  epsilon: number,
): void {
  const stack: CSGNode<T>[] = [target];
  while (stack.length > 0) {
    const node = stack.pop() as CSGNode<T>;
    if (node.pairs.length > 0) {
      node.pairs = clipPairsTo(solid, node.pairs, epsilon);
    }
    if (node.front !== null) {
      stack.push(node.front);
    }
    if (node.back !== null) {
      stack.push(node.back);
    }
  }
}

/** O(n): every polygon/value/scale triple of a CSG operand in node order. */
function collectCSGPairs<T>(root: CSGNode<T>): Array<ScaledPair<T>> {
  const pairs: Array<ScaledPair<T>> = [];
  const stack: CSGNode<T>[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as CSGNode<T>;
    for (const pair of node.pairs) {
      pairs.push([pair.polygon, pair.value, pair.scale]);
    }
    if (node.back !== null) {
      stack.push(node.back);
    }
    if (node.front !== null) {
      stack.push(node.front);
    }
  }
  return pairs;
}

/** O(1): validates an options object without resolving its random source. */
function readOptions(
  options: BSPOptions | undefined,
  fallback: SplitterStrategy,
  fallbackEpsilon: number,
): { splitter: SplitterStrategy; epsilon: number; rng?: RandomSource | number } {
  if (options === undefined) {
    return { splitter: fallback, epsilon: fallbackEpsilon };
  }
  if (options === null || typeof options !== "object") {
    throw new TypeError("options must be an object");
  }
  const splitter = options.splitter ?? fallback;
  if (
    splitter !== "first" &&
    splitter !== "random" &&
    splitter !== "best" &&
    splitter !== "longest"
  ) {
    throw new TypeError(
      "splitter must be first, random, best, or longest",
    );
  }
  const epsilon = options.epsilon ?? fallbackEpsilon;
  if (typeof epsilon !== "number" || !Number.isFinite(epsilon)) {
    throw new TypeError("epsilon must be a finite number");
  }
  if (epsilon < 0) {
    throw new RangeError("epsilon must be non-negative");
  }
  return {
    splitter,
    epsilon,
    ...(options.rng === undefined ? {} : { rng: options.rng }),
  };
}

/** O(v·d): validates a build item pair and returns its normalized polygon. */
function readBuildPair<T>(
  pair: unknown,
  dimensions: number,
  epsilon: number,
): [Polygon, T] {
  if (!Array.isArray(pair) || pair.length !== 2) {
    throw new TypeError("build entries must be [polygon, value] pairs");
  }
  const polygon = normalizePolygon(pair[0], dimensions, "polygon", epsilon);
  assertDefined(pair[1], "value");
  return [polygon, pair[1] as T];
}

/** O(v): dimension inferred from a raw polygon before normalization. */
function inferRawDimensions(polygon: unknown): number {
  if (
    polygon === null ||
    typeof polygon !== "object" ||
    Array.isArray(polygon)
  ) {
    throw new TypeError("polygon must be an object");
  }
  const vertices = (polygon as { vertices?: unknown }).vertices;
  if (!Array.isArray(vertices) || vertices.length < 3) {
    throw new TypeError("polygon.vertices must contain at least three points");
  }
  const first = vertices[0];
  if (!Array.isArray(first)) {
    throw new TypeError("polygon.vertices[0] must be a point");
  }
  if (first.length < MIN_DIMENSIONS) {
    throw new RangeError(
      `polygon.vertices[0] must have at least ${MIN_DIMENSIONS} dimensions`,
    );
  }
  return first.length;
}

/** O(1): true when two polygons have the same dimension. */
function dimensionsMatch(
  dimensions: number,
  polygon: Polygon,
): boolean {
  return dimensions === 0 || polygonDimensions(polygon) === dimensions;
}

/**
 * Binary space partitioning tree over convex polygons. Each node stores one splitting plane and
 * every polygon coplanar with it; remaining polygons recurse front or back, and spanning polygons
 * are cut into front and back fragments. Values are preserved through cuts, clipping, and CSG.
 */
export class BSPTree<T>
  extends ContainerBase<T>
  implements BSPTreeContract<T>
{
  private _root: BSPNode<T> | null = null;
  private _entries: LogicalEntry<T>[] = [];
  private _byValue = new Map<T, ValueBucket<T>>();
  private _dimensions = 0;
  private _nextId = 0;
  private _nextSeq = 0;
  private _inactive = 0;
  private _splitCount = 0;
  private _splitter: SplitterStrategy;
  private _epsilon: number;
  private _rng: RandomSource;

  /** O(1): resolves splitter, epsilon, and the random source for the `random` splitter. */
  constructor(options: BSPOptions = {}) {
    super();
    const resolved = readOptions(options, "first", DEFAULT_EPSILON);
    this._splitter = resolved.splitter;
    this._epsilon = resolved.epsilon;
    this._rng = resolveRandomSource(resolved.rng);
  }

  /** O(size of json): validates a serialized BSP tree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options: BSPOptions = {},
  ): BSPTree<T> {
    if (options !== undefined) {
      readOptions(options, "first", DEFAULT_EPSILON);
    }
    const payload = readBSPPayload<T>(json, options?.epsilon);
    const tree = new BSPTree<T>({
      splitter: options.splitter ?? payload.splitter,
      epsilon: options.epsilon ?? payload.epsilon,
      ...(options.rng === undefined ? {} : { rng: options.rng }),
    });
    tree._buildCore(payload.dimensions, payload.entries);
    return tree;
  }

  /** O(1): dimensionality fixed by the first inserted polygon; zero while empty. */
  get dimensions(): number {
    return this._dimensions;
  }

  /**
   * O(1): relative coplanarity tolerance. A polygon's vertex is on a plane when its signed
   * distance is at most `epsilon · extent + 1e-12 · magnitude`, where `extent` is the largest side
   * of the logical polygon's bounding box and `magnitude` its largest absolute coordinate (see
   * `scaleTolerance`); a query point uses the extent of the polygon that defined the node plane.
   */
  get epsilon(): number {
    return this._epsilon;
  }

  /** O(1): splitter strategy used by `build`. */
  get splitter(): SplitterStrategy {
    return this._splitter;
  }

  /**
   * O(n): number of nodes on the longest root-to-leaf path — 0 when empty, 1 for a single node.
   */
  get height(): number {
    if (this._root === null) {
      return 0;
    }
    let tallest = 0;
    const stack: Array<{ node: BSPNode<T>; depth: number }> = [
      { node: this._root, depth: 1 },
    ];
    while (stack.length > 0) {
      const { node, depth } = stack.pop() as {
        node: BSPNode<T>;
        depth: number;
      };
      tallest = Math.max(tallest, depth);
      if (node.front !== null) {
        stack.push({ node: node.front, depth: depth + 1 });
      }
      if (node.back !== null) {
        stack.push({ node: node.back, depth: depth + 1 });
      }
    }
    return tallest;
  }

  /** O(1): number of fragments created by splitting polygons beyond their logical entries. */
  get splitCount(): number {
    return this._splitCount;
  }

  /**
   * O(n log n) typical: validates every pair, replaces the contents, and builds the tree with the
   * requested splitter strategy. The new tree is built off to the side and adopted only once it is
   * complete, so a malformed entry or a failing random source leaves the previous contents,
   * splitter, epsilon, and random source unchanged.
   */
  build(entries: Iterable<[Polygon, T]>, options?: BSPOptions): void {
    const resolved = readOptions(
      options,
      this._splitter,
      this._epsilon,
    );
    const validated: Array<[Polygon, T]> = [];
    let dimensions = 0;
    for (const pair of entries) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError("build entries must be [polygon, value] pairs");
      }
      if (dimensions === 0) {
        dimensions = inferRawDimensions(pair[0]);
      }
      const [polygon, value] = readBuildPair<T>(
        pair,
        dimensions,
        resolved.epsilon,
      );
      validated.push([polygon, value]);
    }
    const rng =
      resolved.rng === undefined
        ? this._rng
        : resolveRandomSource(resolved.rng);
    const next = new BSPTree<T>({
      splitter: resolved.splitter,
      epsilon: resolved.epsilon,
    });
    next._rng = rng;
    next._buildCore(dimensions, validated);
    this._splitter = next._splitter;
    this._epsilon = next._epsilon;
    this._rng = rng;
    this._root = next._root;
    this._entries = next._entries;
    this._byValue = next._byValue;
    this._dimensions = next._dimensions;
    this._nextId = next._nextId;
    this._nextSeq = next._nextSeq;
    this._inactive = next._inactive;
    this._splitCount = next._splitCount;
    this._size = next._size;
    this.touch();
  }

  /**
   * O(log n) average, O(n) worst: inserts one polygon, splitting it and creating nodes as needed.
   * The polygon dimension must match the tree's existing dimension.
   */
  insert(polygon: Polygon, value: T): void {
    assertDefined(value, "value");
    let dimensions = this._dimensions;
    if (dimensions === 0) {
      dimensions = inferRawDimensions(polygon);
    }
    const copy = normalizePolygon(
      polygon,
      dimensions,
      "polygon",
      this._epsilon,
    );
    if (this._dimensions === 0) {
      this._dimensions = dimensions;
    }
    const owner = this._addLogical(copy, value);
    const scale = owner.scale;

    if (this._root === null) {
      const node = new BSPNode<T>(clonePlane(copy.plane), scale.extent, null);
      this._root = node;
      this._store(node, owner, copy);
    } else {
      const stack: Array<{ node: BSPNode<T>; polygon: Polygon }> = [
        { node: this._root, polygon: copy },
      ];
      while (stack.length > 0) {
        const { node, polygon: current } = stack.pop() as {
          node: BSPNode<T>;
          polygon: Polygon;
        };
        if (samePlane(current.plane, node.plane)) {
          this._store(node, owner, current);
          continue;
        }
        const split = splitPolygon(current, node.plane, this._epsilon, scale);
        if (split.classification === "coplanar") {
          this._store(node, owner, current);
        } else if (split.classification === "front") {
          this._descend(node, "front", split.front ?? current, owner, stack);
        } else if (split.classification === "back") {
          this._descend(node, "back", split.back ?? current, owner, stack);
        } else {
          this._insertSpanning(node, owner, split, stack);
        }
      }
    }
    this.touch();
  }

  /**
   * O(log n) average, O(n) worst: removes the first logical entry whose value is `value` and every
   * fragment derived from it, then prunes emptied nodes upward from the nodes that held those
   * fragments. Returns false when no active entry matches. Finding the entry and removing each
   * fragment from its node are O(1) (amortized for the per-value queue), however many entries
   * share the value or the node; the cost is the fragments plus the pruned paths. `_entries` is
   * compacted (amortized O(1)) once inactive entries outnumber active ones and number at least 32.
   */
  delete(value: T): boolean {
    const bucket = this._byValue.get(value);
    if (bucket === undefined) {
      return false;
    }
    // Every entry from `head` on is active, in insertion order; the first is the one to remove.
    const target = bucket.entries[bucket.head] as LogicalEntry<T>;
    bucket.head++;
    if (bucket.head === bucket.entries.length) {
      this._byValue.delete(value);
    } else if (bucket.head >= COMPACT_MIN_INACTIVE && 2 * bucket.head >= bucket.entries.length) {
      bucket.entries = bucket.entries.slice(bucket.head);
      bucket.head = 0;
    }
    target.active = false;
    this._size--;
    this._inactive++;
    const affected: BSPNode<T>[] = [];
    for (const stored of target.fragments) {
      const node = stored.node;
      if (node !== null) {
        // Swap-remove: the order of coplanar fragments within one node carries no meaning.
        const last = node.entries.pop() as StoredPolygon<T>;
        if (last !== stored) {
          node.entries[stored.slot] = last;
          last.slot = stored.slot;
        }
        affected.push(node);
      }
      stored.node = null;
    }
    this._splitCount = Math.max(
      0,
      this._splitCount - Math.max(0, target.fragments.length - 1),
    );
    target.fragments = [];
    if (this._size === 0) {
      this._resetStructure(0);
    } else {
      for (const node of affected) {
        this._pruneUpward(node);
      }
      if (
        this._inactive >= COMPACT_MIN_INACTIVE &&
        this._inactive > this._size
      ) {
        this._entries = this._entries.filter((entry) => entry.active);
        this._inactive = 0;
      }
    }
    this.touch();
    return true;
  }

  /** O(1): discards every polygon and resets the partition. */
  override clear(): void {
    this._resetStructure(0);
    this.touch();
  }

  /** O(n): active logical values in insertion order. */
  override toArray(): T[] {
    const values: T[] = [];
    for (const entry of this._entries) {
      if (entry.active) {
        values.push(entry.value);
      }
    }
    return values;
  }

  /** O(n) to snapshot, O(1) per step; mutating the tree invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /**
   * O(log n) average, O(n) worst: returns 0 when the point lies on a visited splitting plane and
   * otherwise the side of the last plane on its path, or the side beyond a missing child.
   */
  classify(point: Point): -1 | 0 | 1 {
    if (this._dimensions === 0) {
      validateFreeQueryPoint(point);
      return 0;
    }
    const query = validatePoint(point, this._dimensions);
    let node = this._root;
    while (node !== null) {
      const side = pointSide(node.plane, query, this._epsilon * node.extent);
      if (side === 0) {
        return 0;
      }
      if (side > 0) {
        if (node.front === null) {
          return 1;
        }
        node = node.front;
      } else {
        if (node.back === null) {
          return -1;
        }
        node = node.back;
      }
    }
    return 0;
  }

  /**
   * O(h + f + k log k), so O(log n + k log k) average: walks one root-to-leaf path (following the
   * front child, or the back child when there is no front child, when the point is on a plane),
   * collects the owners of the `f` fragments stored on it, and reports each logical entry's value
   * once in insertion order.
   */
  query(point: Point): T[] {
    if (this._dimensions === 0) {
      validateFreeQueryPoint(point);
      return [];
    }
    const query = validatePoint(point, this._dimensions);
    const owners = new Set<LogicalEntry<T>>();
    let node = this._root;
    while (node !== null) {
      for (const stored of node.entries) {
        owners.add(stored.owner);
      }
      const side = pointSide(node.plane, query, this._epsilon * node.extent);
      if (side > 0) {
        node = node.front;
      } else if (side < 0) {
        node = node.back;
      } else {
        node = node.front ?? node.back;
      }
    }
    const matched = Array.from(owners);
    matched.sort((a, b) => a.seq - b.seq);
    return matched.map((entry) => entry.value);
  }

  /**
   * O(n): visits every stored fragment in visibility order for `viewer`. `back-to-front` is the
   * painter's order and the exact reverse of `front-to-back`. Split fragments therefore appear once
   * per fragment; logical values appear once in `toArray`.
   */
  traverse(
    viewer: Point,
    order: "front-to-back" | "back-to-front" = "back-to-front",
  ): T[] {
    if (order !== "front-to-back" && order !== "back-to-front") {
      throw new TypeError("order must be front-to-back or back-to-front");
    }
    if (this._dimensions === 0) {
      validateFreeQueryPoint(viewer, "viewer");
      return [];
    }
    const eye = validatePoint(viewer, this._dimensions, "viewer");
    if (this._root === null) {
      return [];
    }

    type Action =
      | { kind: "node"; node: BSPNode<T> }
      | { kind: "emit"; entries: StoredPolygon<T>[]; reverse: boolean };
    const stack: Action[] = [{ kind: "node", node: this._root }];
    const values: T[] = [];
    const frontToBack = order === "front-to-back";

    while (stack.length > 0) {
      const action = stack.pop() as Action;
      if (action.kind === "emit") {
        if (action.reverse) {
          for (let index = action.entries.length - 1; index >= 0; index--) {
            values.push((action.entries[index] as StoredPolygon<T>).value);
          }
        } else {
          for (const stored of action.entries) {
            values.push(stored.value);
          }
        }
        continue;
      }

      const node = action.node;
      const distance = signedDistance(node.plane, eye);
      const frontFirst = distance >= 0;
      if (frontToBack) {
        if (frontFirst) {
          if (node.back !== null) {
            stack.push({ kind: "node", node: node.back });
          }
          stack.push({ kind: "emit", entries: node.entries, reverse: false });
          if (node.front !== null) {
            stack.push({ kind: "node", node: node.front });
          }
        } else {
          if (node.front !== null) {
            stack.push({ kind: "node", node: node.front });
          }
          stack.push({ kind: "emit", entries: node.entries, reverse: false });
          if (node.back !== null) {
            stack.push({ kind: "node", node: node.back });
          }
        }
      } else if (frontFirst) {
        if (node.front !== null) {
          stack.push({ kind: "node", node: node.front });
        }
        stack.push({ kind: "emit", entries: node.entries, reverse: true });
        if (node.back !== null) {
          stack.push({ kind: "node", node: node.back });
        }
      } else {
        if (node.back !== null) {
          stack.push({ kind: "node", node: node.back });
        }
        stack.push({ kind: "emit", entries: node.entries, reverse: true });
        if (node.front !== null) {
          stack.push({ kind: "node", node: node.front });
        }
      }
    }
    return values;
  }

  /**
   * O(n) average, O(n + k): returns the fragments of `polygon` that lie inside the closed solid
   * represented by the tree; O(h) when the polygon stays in one cell. The tree is walked in place
   * with an explicit stack, each node at most once, and a branch stops once no pieces reach it.
   * Back pieces and coplanar pieces continue into the back subtree (and are kept at an empty back
   * cell); front pieces continue into the front subtree (and are dropped at an empty front cell).
   * Neither the tree nor its random source is touched. An empty tree contains nothing.
   */
  clip(polygon: Polygon): Polygon[] {
    const dimensions =
      this._dimensions === 0
        ? inferRawDimensions(polygon)
        : this._dimensions;
    const copy = normalizePolygon(
      polygon,
      dimensions,
      "polygon",
      this._epsilon,
    );
    if (this._root === null) {
      return [];
    }
    const scale = polygonScale(copy);
    const inside: Polygon[] = [];
    const stack: Array<{ node: BSPNode<T>; pieces: Polygon[] }> = [
      { node: this._root, pieces: [copy] },
    ];
    while (stack.length > 0) {
      const frame = stack.pop() as { node: BSPNode<T>; pieces: Polygon[] };
      const node = frame.node;
      const backPieces: Polygon[] = [];
      const frontPieces: Polygon[] = [];
      for (const piece of frame.pieces) {
        const split = splitPolygon(piece, node.plane, this._epsilon, scale);
        if (split.classification === "coplanar") {
          backPieces.push(piece);
        } else {
          if (split.back !== undefined) {
            backPieces.push(split.back);
          }
          if (split.front !== undefined) {
            frontPieces.push(split.front);
          }
        }
      }
      // Back (inside) output precedes front output, matching the order of the inverted walk.
      if (node.front !== null && frontPieces.length > 0) {
        stack.push({ node: node.front, pieces: frontPieces });
      }
      if (node.back === null) {
        for (const piece of backPieces) {
          inside.push(piece);
        }
      } else if (backPieces.length > 0) {
        stack.push({ node: node.back, pieces: backPieces });
      }
    }
    return inside.map((piece) => clonePolygon(piece));
  }

  /**
   * O(n log n + k) typical: returns the union of both solids without mutating either input. The
   * operands are O(n) structural copies; the result is built from the surviving fragments.
   */
  union(other: BSPTreeContract<T>): BSPTree<T> {
    const right = this._requireTree(other);
    if (this._dimensions !== 0 && right._dimensions !== 0 && this._dimensions !== right._dimensions) {
      throw new RangeError("cannot combine trees of different dimensions");
    }
    if (this._root === null) {
      return this._fromPairs(right._collectPairs(), right._dimensions);
    }
    if (right._root === null) {
      return this._fromPairs(this._collectPairs(), this._dimensions);
    }
    const leftEpsilon = this._epsilon;
    const rightEpsilon = right._epsilon;
    const left = copyForCSG(this._root);
    const target = copyForCSG(right._root);
    clipCSGTo(left, target, rightEpsilon);
    clipCSGTo(target, left, leftEpsilon);
    invertCSG(target);
    clipCSGTo(target, left, leftEpsilon);
    invertCSG(target);
    return this._fromPairs(
      collectCSGPairs(left).concat(collectCSGPairs(target)),
      this._dimensions,
    );
  }

  /**
   * O(n log n + k) typical: returns the intersection of both solids without mutating either. The
   * surviving fragments are flipped explicitly before the result is built, so the result's logical
   * polygons (and therefore its serialization) face outward.
   */
  intersect(other: BSPTreeContract<T>): BSPTree<T> {
    const right = this._requireTree(other);
    if (this._dimensions !== 0 && right._dimensions !== 0 && this._dimensions !== right._dimensions) {
      throw new RangeError("cannot combine trees of different dimensions");
    }
    if (this._root === null || right._root === null) {
      return new BSPTree<T>(this._resultOptions());
    }
    const leftEpsilon = this._epsilon;
    const rightEpsilon = right._epsilon;
    const left = copyForCSG(this._root);
    const target = copyForCSG(right._root);
    invertCSG(left);
    clipCSGTo(target, left, leftEpsilon);
    invertCSG(target);
    clipCSGTo(left, target, rightEpsilon);
    clipCSGTo(target, left, leftEpsilon);
    return this._fromFlippedPairs(
      collectCSGPairs(left).concat(collectCSGPairs(target)),
    );
  }

  /**
   * O(n log n + k) typical: returns `this` minus `other` without mutating either input. Like
   * `intersect`, the result is built from explicitly flipped fragments.
   */
  difference(other: BSPTreeContract<T>): BSPTree<T> {
    const right = this._requireTree(other);
    if (this._dimensions !== 0 && right._dimensions !== 0 && this._dimensions !== right._dimensions) {
      throw new RangeError("cannot combine trees of different dimensions");
    }
    if (this._root === null) {
      return new BSPTree<T>(this._resultOptions());
    }
    if (right._root === null) {
      return this._fromPairs(this._collectPairs(), this._dimensions);
    }
    const leftEpsilon = this._epsilon;
    const rightEpsilon = right._epsilon;
    const left = copyForCSG(this._root);
    const target = copyForCSG(right._root);
    invertCSG(left);
    clipCSGTo(left, target, rightEpsilon);
    clipCSGTo(target, left, leftEpsilon);
    invertCSG(target);
    clipCSGTo(target, left, leftEpsilon);
    invertCSG(target);
    return this._fromFlippedPairs(
      collectCSGPairs(left).concat(collectCSGPairs(target)),
    );
  }

  /** O(n·v·d): serializes the active logical entries in insertion order. */
  override serialize(): string {
    const entries: Array<[Polygon, T]> = [];
    for (const entry of this._entries) {
      if (entry.active) {
        entries.push([entry.polygon, entry.value]);
      }
    }
    return serializeBSP(
      this._dimensions,
      this._epsilon,
      this._splitter,
      entries,
    );
  }

  /**
   * O(n·h) worst, O(n log n) typical: checks the size and inactive-entry counters, insertion order
   * of the logical entries, the per-value index, plane normalization, parent links, that every
   * stored polygon is coplanar with its node plane and on the correct side of every ancestor plane
   * (within its logical polygon's tolerance plus one rounding allowance), fragment ownership in
   * both directions (including slots and that each fragment lies in its logical polygon's plane),
   * and the split counter. Never mutates the tree.
   */
  override validate(): true | string {
    if (
      !Number.isInteger(this._dimensions) ||
      this._dimensions < 0
    ) {
      return "dimensions must be a non-negative integer";
    }
    let active = 0;
    let inactive = 0;
    const activeIds = new Set<number>();
    const entriesById = new Map<number, LogicalEntry<T>>();
    let previousSeq = Number.NEGATIVE_INFINITY;
    for (const entry of this._entries) {
      if (entriesById.has(entry.id)) {
        return "two logical entries share an id";
      }
      entriesById.set(entry.id, entry);
      if (entry.value === undefined) {
        return "a logical entry has an undefined value";
      }
      if (!(entry.seq > previousSeq) || entry.seq >= this._nextSeq) {
        return "logical entries are not in insertion order";
      }
      previousSeq = entry.seq;
      if (
        entry.scale === null ||
        typeof entry.scale !== "object" ||
        !Number.isFinite(entry.scale.extent) ||
        !Number.isFinite(entry.scale.magnitude) ||
        entry.scale.extent < 0 ||
        entry.scale.magnitude < 0
      ) {
        return "a logical entry has an invalid scale";
      }
      if (entry.active) {
        active++;
        activeIds.add(entry.id);
      } else {
        inactive++;
        if (entry.fragments.length !== 0) {
          return "a deleted logical entry still owns fragments";
        }
      }
      if (entry.fragments.length === 0 && entry.active) {
        return "a logical entry has no stored fragments";
      }
      for (const stored of entry.fragments) {
        if (
          stored.ownerId !== entry.id ||
          stored.owner !== entry ||
          stored.value !== entry.value
        ) {
          return "a fragment does not match its logical entry";
        }
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    if (inactive !== this._inactive) {
      return "the inactive entry counter does not match the logical entries";
    }
    if (this._splitCount < 0) {
      return "splitCount must be non-negative";
    }
    let indexed = 0;
    for (const [value, bucket] of this._byValue) {
      if (
        bucket === null ||
        typeof bucket !== "object" ||
        !Array.isArray(bucket.entries) ||
        !Number.isInteger(bucket.head) ||
        bucket.head < 0 ||
        bucket.head >= bucket.entries.length
      ) {
        return "the value index has a malformed bucket";
      }
      let previous = Number.NEGATIVE_INFINITY;
      for (let index = bucket.head; index < bucket.entries.length; index++) {
        const entry = bucket.entries[index] as LogicalEntry<T>;
        if (
          entriesById.get(entry.id) !== entry ||
          !entry.active ||
          !(Object.is(entry.value, value) || entry.value === value) ||
          !(entry.seq > previous)
        ) {
          return "the value index does not match the active logical entries";
        }
        previous = entry.seq;
        indexed++;
      }
    }
    if (indexed !== active) {
      return "the value index does not list every active logical entry exactly once";
    }
    if (this._root === null) {
      return active === 0 && this._splitCount === 0
        ? true
        : "an empty tree has active entries";
    }

    type Frame = {
      node: BSPNode<T>;
      parent: BSPNode<T> | null;
      ancestors: AncestorLink | null;
    };
    const visited = new Set<BSPNode<T>>();
    const storedSet = new Set<StoredPolygon<T>>();
    const stack: Frame[] = [{ node: this._root, parent: null, ancestors: null }];
    let fragments = 0;

    while (stack.length > 0) {
      const frame = stack.pop() as Frame;
      const node = frame.node;
      if (visited.has(node)) {
        return "the tree contains a cycle or shared subtree";
      }
      visited.add(node);
      if (node.parent !== frame.parent || node.removed) {
        return "a node's parent link is inconsistent";
      }

      if (
        node.plane === null ||
        typeof node.plane !== "object" ||
        !Array.isArray(node.plane.normal) ||
        node.plane.normal.length !== this._dimensions ||
        !planeIsNormalized(node.plane)
      ) {
        return "a node plane is not normalized";
      }
      for (const coordinate of [...node.plane.normal, node.plane.offset]) {
        if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
          return "a node plane contains a non-finite coordinate";
        }
      }

      if (!Number.isFinite(node.extent) || node.extent < 0) {
        return "a node has an invalid extent";
      }
      for (let slot = 0; slot < node.entries.length; slot++) {
        const stored = node.entries[slot] as StoredPolygon<T>;
        fragments++;
        if (stored.node !== node || stored.slot !== slot) {
          return "a fragment points at the wrong node or slot";
        }
        if (storedSet.has(stored)) {
          return "a fragment is stored more than once";
        }
        storedSet.add(stored);
        if (stored.value === undefined) {
          return "a stored polygon has an undefined value";
        }
        if (!activeIds.has(stored.ownerId)) {
          return "a fragment references an inactive logical entry";
        }
        if (stored.owner !== entriesById.get(stored.ownerId)) {
          return "a fragment does not match its logical entry";
        }
        if (
          !dimensionsMatch(this._dimensions, stored.polygon) ||
          stored.polygon.vertices.length < 3
        ) {
          return "a stored polygon has the wrong dimension or too few vertices";
        }
        if (
          stored.polygon.plane === null ||
          typeof stored.polygon.plane !== "object" ||
          !Array.isArray(stored.polygon.plane.normal) ||
          stored.polygon.plane.normal.length !== this._dimensions ||
          !planeIsNormalized(stored.polygon.plane)
        ) {
          return "a stored polygon plane is not normalized";
        }
        if (!samePlane(stored.polygon.plane, stored.owner.polygon.plane)) {
          return "a fragment's plane differs from its logical polygon's plane";
        }
        for (const vertex of stored.polygon.vertices) {
          for (const coordinate of vertex) {
            if (
              typeof coordinate !== "number" ||
              !Number.isFinite(coordinate)
            ) {
              return "a stored polygon contains a non-finite coordinate";
            }
          }
        }
        const scale = stored.owner.scale;
        const own = polygonReach(stored.polygon, node.plane, this._epsilon, scale);
        if (own.front || own.back) {
          return "a stored polygon is not coplanar with its node plane";
        }
        for (
          let link = frame.ancestors;
          link !== null;
          link = link.previous
        ) {
          const reach = polygonReach(stored.polygon, link.plane, this._epsilon, scale);
          if ((link.side > 0 && reach.back) || (link.side < 0 && reach.front)) {
            return "a polygon is on the wrong side of an ancestor plane";
          }
        }
      }

      if (node.front !== null) {
        stack.push({
          node: node.front,
          parent: node,
          ancestors: { plane: node.plane, side: 1, previous: frame.ancestors },
        });
      }
      if (node.back !== null) {
        stack.push({
          node: node.back,
          parent: node,
          ancestors: { plane: node.plane, side: -1, previous: frame.ancestors },
        });
      }
    }

    let owned = 0;
    for (const entry of this._entries) {
      for (const stored of entry.fragments) {
        if (!storedSet.has(stored)) {
          return "a logical entry owns a fragment that is not stored in the tree";
        }
        owned++;
      }
    }
    if (owned !== storedSet.size) {
      return "a stored polygon is missing from its logical entry";
    }
    if (fragments - active !== this._splitCount) {
      return "splitCount does not match the stored fragments";
    }
    return true;
  }

  /**
   * O(1): options for a CSG result tree — the same splitter and epsilon and a fresh seeded random
   * source, so an operation never draws from (and never changes) an input's random source.
   */
  private _resultOptions(): BSPOptions {
    return { splitter: this._splitter, epsilon: this._epsilon };
  }

  /** O(1): clears every structural field, keeping splitter, epsilon, and the random source. */
  private _resetStructure(dimensions: number): void {
    this._root = null;
    this._entries = [];
    this._byValue = new Map();
    this._dimensions = dimensions;
    this._nextId = 0;
    this._nextSeq = 0;
    this._inactive = 0;
    this._splitCount = 0;
    this._size = 0;
  }

  /**
   * O(n log n) typical: replaces the structure from already validated polygon/value pairs. The
   * chosen splitter, and every item whose plane is identical to it, is stored at the new node
   * without being re-classified against its own plane, so each node removes at least one distinct
   * plane from its subtree and the depth is bounded by the number of distinct planes even when a
   * polygon is coplanar with its plane only up to rounding.
   */
  private _buildCore(
    dimensions: number,
    entries: ReadonlyArray<[Polygon, T] | ScaledPair<T>>,
  ): void {
    this._resetStructure(entries.length === 0 ? 0 : dimensions);
    if (entries.length === 0) {
      return;
    }
    const logicals: LogicalEntry<T>[] = [];
    for (const entry of entries) {
      logicals.push(this._addLogical(entry[0], entry[1], entry[2]));
    }

    type Frame = {
      items: BuildItem<T>[];
      parent: BSPNode<T> | null;
      side: "front" | "back" | null;
    };
    const rootItems: BuildItem<T>[] = logicals.map((owner) => ({
      polygon: owner.polygon,
      owner,
    }));
    const stack: Frame[] = [{ items: rootItems, parent: null, side: null }];

    while (stack.length > 0) {
      const frame = stack.pop() as Frame;
      const items = frame.items;
      if (items.length === 0) {
        continue;
      }
      const splitterIndex = this._chooseSplitter(items);
      const splitter = items[splitterIndex] as BuildItem<T>;
      const splitterPlane = splitter.polygon.plane;
      const node = new BSPNode<T>(
        clonePlane(splitterPlane),
        splitter.owner.scale.extent,
        frame.parent,
      );
      if (frame.parent === null) {
        this._root = node;
      } else if (frame.side === "front") {
        frame.parent.front = node;
      } else {
        frame.parent.back = node;
      }

      const frontItems: BuildItem<T>[] = [];
      const backItems: BuildItem<T>[] = [];
      for (let index = 0; index < items.length; index++) {
        const item = items[index] as BuildItem<T>;
        if (
          index === splitterIndex ||
          samePlane(item.polygon.plane, splitterPlane)
        ) {
          this._store(node, item.owner, item.polygon);
          continue;
        }
        const split = splitPolygon(
          item.polygon,
          node.plane,
          this._epsilon,
          item.owner.scale,
        );
        if (split.classification === "coplanar") {
          this._store(node, item.owner, item.polygon);
        } else if (split.classification === "front") {
          frontItems.push({
            polygon: split.front ?? item.polygon,
            owner: item.owner,
          });
        } else if (split.classification === "back") {
          backItems.push({
            polygon: split.back ?? item.polygon,
            owner: item.owner,
          });
        } else {
          let pieces = 0;
          if (split.front !== undefined) {
            pieces++;
            frontItems.push({ polygon: split.front, owner: item.owner });
          }
          if (split.back !== undefined) {
            pieces++;
            backItems.push({ polygon: split.back, owner: item.owner });
          }
          if (pieces === 2) {
            this._splitCount++;
          }
        }
      }

      if (backItems.length > 0) {
        stack.push({ items: backItems, parent: node, side: "back" });
      }
      if (frontItems.length > 0) {
        stack.push({ items: frontItems, parent: node, side: "front" });
      }
    }
  }

  /**
   * O(v·d): registers a new active logical entry (in `_entries`, the value index, and `size`).
   * `scale` defaults to the polygon's own scale.
   */
  private _addLogical(
    polygon: Polygon,
    value: T,
    scale: PolygonScale = polygonScale(polygon),
  ): LogicalEntry<T> {
    const logical: LogicalEntry<T> = {
      id: this._nextId++,
      value,
      seq: this._nextSeq++,
      polygon,
      scale,
      active: true,
      fragments: [],
    };
    this._entries.push(logical);
    this._size++;
    const bucket = this._byValue.get(value);
    if (bucket === undefined) {
      this._byValue.set(value, { entries: [logical], head: 0 });
    } else {
      bucket.entries.push(logical);
    }
    return logical;
  }

  /** O(1): appends a stored fragment to a node. */
  private _store(
    node: BSPNode<T>,
    owner: LogicalEntry<T>,
    polygon: Polygon,
  ): void {
    const stored: StoredPolygon<T> = {
      polygon,
      value: owner.value,
      ownerId: owner.id,
      owner,
      node,
      slot: node.entries.length,
    };
    node.entries.push(stored);
    owner.fragments.push(stored);
  }

  /** O(1): follows or creates one child for a non-spanning polygon during insertion. */
  private _descend(
    node: BSPNode<T>,
    side: "front" | "back",
    polygon: Polygon,
    owner: LogicalEntry<T>,
    stack: Array<{ node: BSPNode<T>; polygon: Polygon }>,
  ): void {
    const child = side === "front" ? node.front : node.back;
    if (child === null) {
      const created = new BSPNode<T>(
        clonePlane(polygon.plane),
        owner.scale.extent,
        node,
      );
      if (side === "front") {
        node.front = created;
      } else {
        node.back = created;
      }
      this._store(created, owner, polygon);
    } else {
      stack.push({ node: child, polygon });
    }
  }

  /** O(1): sends both pieces of a spanning polygon into the appropriate branches. */
  private _insertSpanning(
    node: BSPNode<T>,
    owner: LogicalEntry<T>,
    split: PolygonSplit,
    stack: Array<{ node: BSPNode<T>; polygon: Polygon }>,
  ): void {
    let pieces = 0;
    if (split.front !== undefined) {
      pieces++;
      this._descend(node, "front", split.front, owner, stack);
    }
    if (split.back !== undefined) {
      pieces++;
      this._descend(node, "back", split.back, owner, stack);
    }
    if (pieces === 2) {
      this._splitCount++;
    }
  }

  /** O(n) typical: chooses a splitting polygon according to the configured strategy. */
  private _chooseSplitter(items: ReadonlyArray<BuildItem<T>>): number {
    if (items.length <= 1) {
      return 0;
    }
    if (this._splitter === "random") {
      const draw = this._rng.next();
      if (
        typeof draw !== "number" ||
        !Number.isFinite(draw) ||
        draw < 0 ||
        draw >= 1
      ) {
        throw new TypeError("rng.next() must return a number in [0, 1)");
      }
      return Math.min(items.length - 1, Math.floor(draw * items.length));
    }
    if (this._splitter === "longest") {
      let bestIndex = 0;
      let bestLength = -1;
      for (let index = 0; index < items.length; index++) {
        const item = items[index] as BuildItem<T>;
        const length = longestEdgeSquared(item.polygon);
        if (length > bestLength) {
          bestLength = length;
          bestIndex = index;
        }
      }
      return bestIndex;
    }
    if (this._splitter === "best") {
      return this._chooseBestSplitter(items);
    }
    return 0;
  }

  /** O(n·c·d): scores a deterministic sample of candidate splitters by splits and imbalance. */
  private _chooseBestSplitter(items: ReadonlyArray<BuildItem<T>>): number {
    const candidates: number[] = [];
    if (items.length <= BEST_CANDIDATE_LIMIT) {
      for (let index = 0; index < items.length; index++) {
        candidates.push(index);
      }
    } else {
      for (let index = 0; index < BEST_CANDIDATE_LIMIT; index++) {
        candidates.push(
          Math.floor((index * items.length) / BEST_CANDIDATE_LIMIT),
        );
      }
    }

    let bestIndex = candidates[0] as number;
    let bestScore = Number.POSITIVE_INFINITY;
    for (const candidateIndex of candidates) {
      const plane = (items[candidateIndex] as BuildItem<T>).polygon.plane;
      let splits = 0;
      let front = 0;
      let back = 0;
      for (const item of items) {
        const classification = classifyPolygon(
          item.polygon,
          plane,
          this._epsilon,
          item.owner.scale,
        );
        if (classification === "spanning") {
          splits++;
        } else if (classification === "front") {
          front++;
        } else if (classification === "back") {
          back++;
        }
      }
      const score = splits * 8 + Math.abs(front - back);
      if (score < bestScore) {
        bestScore = score;
        bestIndex = candidateIndex;
      }
    }
    return bestIndex;
  }


  /**
   * O(depth of `start`): splices out `start` and then each ancestor while it stores nothing and
   * has at most one child, lifting that child into its place. Only the path above a node that lost
   * fragments is visited.
   */
  private _pruneUpward(start: BSPNode<T>): void {
    let node: BSPNode<T> | null = start;
    while (
      node !== null &&
      !node.removed &&
      node.entries.length === 0 &&
      (node.front === null || node.back === null)
    ) {
      const child: BSPNode<T> | null = node.front ?? node.back;
      const parent: BSPNode<T> | null = node.parent;
      if (parent === null) {
        this._root = child;
      } else if (parent.front === node) {
        parent.front = child;
      } else {
        parent.back = child;
      }
      if (child !== null) {
        child.parent = parent;
      }
      node.removed = true;
      node.parent = null;
      node.front = null;
      node.back = null;
      node = parent;
    }
  }

  /** O(1): type guard for CSG inputs. */
  private _requireTree(other: BSPTreeContract<T>): BSPTree<T> {
    if (!(other instanceof BSPTree)) {
      throw new TypeError("expected a BSPTree instance");
    }
    return other;
  }

  /** O(n): collects every stored polygon/value pair, with its owner's scale, in node order. */
  private _collectPairs(): Array<ScaledPair<T>> {
    const pairs: Array<ScaledPair<T>> = [];
    if (this._root === null) {
      return pairs;
    }
    const stack: BSPNode<T>[] = [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as BSPNode<T>;
      for (const stored of node.entries) {
        pairs.push([stored.polygon, stored.value, stored.owner.scale]);
      }
      if (node.back !== null) {
        stack.push(node.back);
      }
      if (node.front !== null) {
        stack.push(node.front);
      }
    }
    return pairs;
  }

  /**
   * O(k·v·d) to copy plus a `_buildCore` of the `k` pairs (O(k log k) typical): builds a new result
   * tree, with its own random source, from copies of detached polygon/value pairs.
   */
  private _fromPairs(
    pairs: ReadonlyArray<ScaledPair<T>>,
    dimensions: number,
  ): BSPTree<T> {
    const result = new BSPTree<T>(this._resultOptions());
    result._buildCore(
      dimensions,
      pairs.map(([polygon, value, scale]) => [clonePolygon(polygon), value, scale]),
    );
    return result;
  }

  /**
   * Same cost as `_fromPairs`: builds a result tree from the pairs with every polygon flipped, so
   * the result's logical polygons are exactly the fragments it stores.
   */
  private _fromFlippedPairs(pairs: ReadonlyArray<ScaledPair<T>>): BSPTree<T> {
    const result = new BSPTree<T>(this._resultOptions());
    result._buildCore(
      this._dimensions,
      pairs.map(([polygon, value, scale]) => [flipPolygon(polygon), value, scale]),
    );
    return result;
  }
}
