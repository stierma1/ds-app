import type { Bounds, Point } from "../core/index.ts";

import { PointIndexBase } from "./base.ts";
import { NearestCollector, sortCandidates } from "./geometry.ts";
import type { DistanceCandidate } from "./geometry.ts";
import { readSpatialEntries } from "./serialization.ts";
import type { PointIndexOptions, SpatialEntry } from "./types.ts";

/** One Burkhard-Keller tree node: a pivot and one child per distinct pivot distance. */
class MetricNode<T> {
  readonly entry: SpatialEntry<T>;
  readonly children = new Map<number, MetricNode<T>>();

  constructor(entry: SpatialEntry<T>) {
    this.entry = entry;
  }
}

interface HeapItem<T> {
  node: MetricNode<T>;
  bound: number;
  seq: number;
}

/** Min-heap of nodes keyed by a triangle-inequality distance lower bound. */
class BoundHeap<T> {
  private readonly items: HeapItem<T>[] = [];

  get size(): number {
    return this.items.length;
  }

  push(item: HeapItem<T>): void {
    const items = this.items;
    items.push(item);
    let index = items.length - 1;
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if (!this.before(items[index] as HeapItem<T>, items[parent] as HeapItem<T>)) {
        break;
      }
      swap(items, index, parent);
      index = parent;
    }
  }

  pop(): HeapItem<T> | undefined {
    const items = this.items;
    if (items.length === 0) {
      return undefined;
    }
    const first = items[0] as HeapItem<T>;
    const last = items.pop() as HeapItem<T>;
    if (items.length > 0) {
      items[0] = last;
      let index = 0;
      while (true) {
        const left = index * 2 + 1;
        const right = left + 1;
        let smallest = index;
        if (
          left < items.length &&
          this.before(items[left] as HeapItem<T>, items[smallest] as HeapItem<T>)
        ) {
          smallest = left;
        }
        if (
          right < items.length &&
          this.before(items[right] as HeapItem<T>, items[smallest] as HeapItem<T>)
        ) {
          smallest = right;
        }
        if (smallest === index) {
          break;
        }
        swap(items, index, smallest);
        index = smallest;
      }
    }
    return first;
  }

  private before(a: HeapItem<T>, b: HeapItem<T>): boolean {
    return a.bound < b.bound || (a.bound === b.bound && a.seq < b.seq);
  }
}

/** O(1): swaps two heap slots. */
function swap<T>(items: T[], a: number, b: number): void {
  const value = items[a] as T;
  items[a] = items[b] as T;
  items[b] = value;
}

/** O(n·h): builds a Burkhard-Keller tree by descending on pivot distance. */
function buildMetric<T>(
  entries: SpatialEntry<T>[],
  distance: (a: Point, b: Point) => number,
): MetricNode<T> | null {
  if (entries.length === 0) {
    return null;
  }
  const root = new MetricNode(entries[0] as SpatialEntry<T>);
  for (let index = 1; index < entries.length; index++) {
    const entry = entries[index] as SpatialEntry<T>;
    let node = root;
    while (true) {
      const childDistance = distance(node.entry.point, entry.point);
      const child = node.children.get(childDistance);
      if (child === undefined) {
        node.children.set(childDistance, new MetricNode(entry));
        break;
      }
      node = child;
    }
  }
  return root;
}

/**
 * Metric tree in the Burkhard-Keller form: each node holds a pivot and one child per distinct
 * distance from that pivot to the points in the child subtree. Triangle-inequality bounds prune
 * both exact radius queries and k-nearest-neighbour search for any true metric, including discrete
 * distances such as Levenshtein distance over point encodings.
 *
 * Mutations mark the tree stale and the next distance query rebuilds it. Orthogonal box queries
 * are exact linear scans; nearest and radius results are sorted by distance and insertion order.
 */
export class MetricTree<T> extends PointIndexBase<T> {
  private _root: MetricNode<T> | null = null;
  private _dirty = true;

  /** O(1); requires `dimensions` and accepts the shared point-index options. */
  constructor(options: PointIndexOptions) {
    super(options);
  }

  /**
   * O(n·h): validates a serialized metric tree and rebuilds it. The metric is a function and is
   * not serialized.
   */
  static deserialize<T>(
    json: unknown,
    options?: PointIndexOptions,
  ): MetricTree<T> {
    const payload = readSpatialEntries<T>(json, "MetricTree");
    const dimensions = options?.dimensions ?? payload.dimensions;
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const tree = new MetricTree<T>({ ...(options ?? {}), dimensions });
    tree.build(payload.entries);
    return tree;
  }

  /** O(n·h): replaces the contents and rebuilds the metric tree. */
  build(points: Iterable<readonly [Point, T]>): void {
    this.load(points);
    this.rebuildTree();
  }

  protected override get serializationType(): string {
    return "MetricTree";
  }

  protected override onInsert(_entry: SpatialEntry<T>): void {
    this._dirty = true;
  }

  protected override onDelete(_entry: SpatialEntry<T>): void {
    this._dirty = true;
  }

  protected override onClear(): void {
    this._root = null;
    this._dirty = true;
  }

  protected override searchBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      let inside = true;
      for (let index = 0; index < this.dimensions; index++) {
        if (
          (entry.point[index] as number) < (bounds.min[index] as number) ||
          (entry.point[index] as number) > (bounds.max[index] as number)
        ) {
          inside = false;
          break;
        }
      }
      if (inside) {
        found.push(entry);
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((entry) => entry.value);
  }

  protected override nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[] {
    this.ensureBuilt();
    if (this._root === null) {
      return [];
    }
    const collector = new NearestCollector<T>(k);
    const heap = new BoundHeap<T>();
    heap.push({ node: this._root, bound: 0, seq: this._root.entry.seq });
    while (heap.size > 0) {
      const item = heap.pop() as HeapItem<T>;
      const threshold = collector.threshold;
      if (
        collector.full &&
        item.bound > threshold + 1e-12 * Math.max(1, threshold)
      ) {
        break;
      }
      const distance = this.distance(point, item.node.entry.point);
      collector.add(
        item.node.entry.value,
        distance,
        item.node.entry.seq,
      );
      for (const [key, child] of item.node.children) {
        heap.push({
          node: child,
          bound: Math.abs(distance - key),
          seq: child.entry.seq,
        });
      }
    }
    return collector.results();
  }

  protected override rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[] {
    this.ensureBuilt();
    const candidates: DistanceCandidate<T>[] = [];
    this.rangeNode(this._root, point, radius, candidates);
    return sortCandidates(candidates);
  }

  protected override validateStructure(): true | string {
    if (this._dirty) {
      return true;
    }
    if (this._size === 0) {
      return this._root === null ? true : "metric tree is not empty";
    }
    if (this._root === null) {
      return "metric tree root is missing";
    }
    const inspection = this.inspectNode(this._root);
    if (typeof inspection === "string") {
      return inspection;
    }
    if (inspection.count !== this._size) {
      return `metric tree has ${inspection.count} nodes but size is ${this._size}`;
    }
    return true;
  }

  private ensureBuilt(): void {
    if (!this._dirty) {
      return;
    }
    this.rebuildTree();
  }

  private rebuildTree(): void {
    this._root = buildMetric(
      this.activeEntries(),
      (a, b) => this.distance(a, b),
    );
    this._dirty = false;
  }

  private rangeNode(
    node: MetricNode<T> | null,
    point: Point,
    radius: number,
    found: DistanceCandidate<T>[],
  ): void {
    if (node === null) {
      return;
    }
    const distance = this.distance(point, node.entry.point);
    if (distance <= radius) {
      found.push({
        value: node.entry.value,
        distance,
        seq: node.entry.seq,
      });
    }
    for (const [key, child] of node.children) {
      if (Math.abs(distance - key) <= radius) {
        this.rangeNode(child, point, radius, found);
      }
    }
  }

  private inspectNode(
    node: MetricNode<T>,
  ): { count: number } | string {
    if (!node.entry.active) {
      return "metric tree contains an inactive entry";
    }
    let count = 1;
    for (const [key, child] of node.children) {
      if (typeof key !== "number" || !Number.isFinite(key) || key < 0) {
        return "metric tree child key is not a finite non-negative number";
      }
      const expected = this.distance(node.entry.point, child.entry.point);
      if (expected !== key) {
        return "metric tree child key does not match its distance";
      }
      const distances = this.checkDistances(
        child,
        node.entry.point,
        key,
      );
      if (distances !== true) {
        return distances;
      }
      const subtree = this.inspectNode(child);
      if (typeof subtree === "string") {
        return subtree;
      }
      count += subtree.count;
    }
    return { count };
  }

  private checkDistances(
    node: MetricNode<T>,
    pivot: Point,
    expected: number,
  ): true | string {
    if (this.distance(pivot, node.entry.point) !== expected) {
      return "metric tree child subtree crosses its pivot distance";
    }
    for (const child of node.children.values()) {
      const violation = this.checkDistances(child, pivot, expected);
      if (violation !== true) {
        return violation;
      }
    }
    return true;
  }
}
