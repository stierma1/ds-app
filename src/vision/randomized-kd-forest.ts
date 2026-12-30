import { parseSerialized, readInteger, serializeRecord } from "../core/index.ts";
import { SeededRandom } from "../core/index.ts";
import { BinaryHeap } from "../heaps/binary-heap.ts";
import { BitSet } from "../sets/bitset.ts";
import {
  DescriptorIndexBase,
  assertInteger,
  assertNonNegativeInteger,
  assertOptionsObject,
  assertPositiveInteger,
  resolveBudget,
  resolveMetric,
  type IndexRecord,
} from "./descriptor-index-base.ts";
import type {
  DescriptorMatch,
  RandomizedKdForestOptions,
} from "./descriptor-index-types.ts";

interface KdNode<T> {
  axis: number;
  threshold: number;
  left: KdNode<T> | undefined;
  right: KdNode<T> | undefined;
  entries: IndexRecord<T>[] | undefined;
  minimum: Float64Array | undefined;
  maximum: Float64Array | undefined;
}

interface HeapEntry<T> {
  bound: number;
  sequence: number;
  node: KdNode<T>;
}

function boundsFor<T>(
  entries: IndexRecord<T>[],
  dimensions: number,
): { minimum: Float64Array; maximum: Float64Array } {
  const minimum = new Float64Array(dimensions);
  const maximum = new Float64Array(dimensions);
  if (entries.length > 0) {
    const first = entries[0] as IndexRecord<T>;
    const firstDescriptor = first.descriptor as Float64Array;
    for (let dimension = 0; dimension < dimensions; dimension++) {
      minimum[dimension] = firstDescriptor[dimension] as number;
      maximum[dimension] = firstDescriptor[dimension] as number;
    }
  }
  for (const entry of entries) {
    const descriptor = entry.descriptor as Float64Array;
    for (let dimension = 0; dimension < dimensions; dimension++) {
      const value = descriptor[dimension] as number;
      if (value < (minimum[dimension] as number)) {
        minimum[dimension] = value;
      }
      if (value > (maximum[dimension] as number)) {
        maximum[dimension] = value;
      }
    }
  }
  return { minimum, maximum };
}

function makeLeaf<T>(
  entries: IndexRecord<T>[],
  dimensions: number,
): KdNode<T> {
  const { minimum, maximum } = boundsFor(entries, dimensions);
  return {
    axis: -1,
    threshold: 0,
    left: undefined,
    right: undefined,
    entries,
    minimum,
    maximum,
  };
}

function buildNode<T>(
  entries: IndexRecord<T>[],
  dimensions: number,
  leafSize: number,
  topVarianceDims: number,
  rng: SeededRandom,
): KdNode<T> {
  if (entries.length <= leafSize) {
    return makeLeaf(entries, dimensions);
  }
  const means = new Float64Array(dimensions);
  const variances = new Float64Array(dimensions);
  const count = entries.length;
  for (const entry of entries) {
    const descriptor = entry.descriptor as Float64Array;
    for (let dimension = 0; dimension < dimensions; dimension++) {
      means[dimension] = (means[dimension] as number) + (descriptor[dimension] as number);
    }
  }
  for (let dimension = 0; dimension < dimensions; dimension++) {
    means[dimension] = (means[dimension] as number) / count;
  }
  for (const entry of entries) {
    const descriptor = entry.descriptor as Float64Array;
    for (let dimension = 0; dimension < dimensions; dimension++) {
      const difference =
        (descriptor[dimension] as number) - (means[dimension] as number);
      variances[dimension] =
        (variances[dimension] as number) + difference * difference;
    }
  }
  const candidates: number[] = [];
  for (let dimension = 0; dimension < dimensions; dimension++) {
    if ((variances[dimension] as number) > 0) {
      candidates.push(dimension);
    }
  }
  if (candidates.length === 0) {
    return makeLeaf(entries, dimensions);
  }
  candidates.sort(
    (a, b) =>
      (variances[b] as number) - (variances[a] as number) || a - b,
  );
  const allowed = candidates.slice(0, Math.min(topVarianceDims, candidates.length));
  const axis = allowed[rng.integer(0, allowed.length)] as number;
  const threshold = means[axis] as number;
  const leftEntries: IndexRecord<T>[] = [];
  const rightEntries: IndexRecord<T>[] = [];
  for (const entry of entries) {
    const value = (entry.descriptor as Float64Array)[axis] as number;
    if (value < threshold) {
      leftEntries.push(entry);
    } else {
      rightEntries.push(entry);
    }
  }
  if (leftEntries.length === 0 || rightEntries.length === 0) {
    return makeLeaf(entries, dimensions);
  }
  const left = buildNode(
    leftEntries,
    dimensions,
    leafSize,
    topVarianceDims,
    rng,
  );
  const right = buildNode(
    rightEntries,
    dimensions,
    leafSize,
    topVarianceDims,
    rng,
  );
  const minimum = new Float64Array(dimensions);
  const maximum = new Float64Array(dimensions);
  for (let dimension = 0; dimension < dimensions; dimension++) {
    minimum[dimension] = Math.min(
      (left.minimum as Float64Array)[dimension] as number,
      (right.minimum as Float64Array)[dimension] as number,
    );
    maximum[dimension] = Math.max(
      (left.maximum as Float64Array)[dimension] as number,
      (right.maximum as Float64Array)[dimension] as number,
    );
  }
  return {
    axis,
    threshold,
    left,
    right,
    entries: undefined,
    minimum,
    maximum,
  };
}

export class RandomizedKdForest<T> extends DescriptorIndexBase<T> {
  private readonly _trees: number;
  private readonly _leafSize: number;
  private readonly _topVarianceDims: number;
  private readonly _checks: number;
  private readonly _seed: number;
  private _roots: Array<KdNode<T>> = [];
  private _dirty = false;

  constructor(options: RandomizedKdForestOptions) {
    const input = assertOptionsObject(options);
    if (input.dimensions === undefined) {
      throw new TypeError("dimensions is required");
    }
    const dimensions = input.dimensions as number;
    const metric = resolveMetric(input.metric, "l2");
    if (metric === "hamming") {
      throw new TypeError("RandomizedKdForest supports float metrics only");
    }
    super(dimensions, metric);
    this._trees =
      input.trees === undefined
        ? 4
        : assertPositiveInteger(input.trees, "trees");
    this._leafSize =
      input.leafSize === undefined
        ? 16
        : assertPositiveInteger(input.leafSize, "leafSize");
    this._topVarianceDims =
      input.topVarianceDims === undefined
        ? 5
        : assertPositiveInteger(input.topVarianceDims, "topVarianceDims");
    if (input.checks === undefined) {
      this._checks = 64;
    } else if (input.checks === Number.POSITIVE_INFINITY) {
      this._checks = input.checks;
    } else {
      this._checks = assertNonNegativeInteger(input.checks, "checks");
    }
    this._seed =
      input.seed === undefined ? 0 : assertInteger(input.seed, "seed");
  }

  get exact(): boolean {
    return this._checks === Number.POSITIVE_INFINITY;
  }

  get trees(): number {
    return this._trees;
  }

  get leafSize(): number {
    return this._leafSize;
  }

  get checks(): number {
    return this._checks;
  }

  private _buildForest(live: IndexRecord<T>[]): void {
    if (live.length === 0) {
      this._roots = [];
      this._dirty = false;
      return;
    }
    const rng = new SeededRandom(this._seed);
    const roots = new Array<KdNode<T>>(this._trees);
    for (let tree = 0; tree < this._trees; tree++) {
      roots[tree] = buildNode(
        live.slice(),
        this.dimensions,
        this._leafSize,
        this._topVarianceDims,
        rng,
      );
    }
    this._roots = roots;
    this._dirty = false;
  }

  private _ensureForest(): void {
    if (this._dirty) {
      this._buildForest(this._liveRecords());
    }
  }

  protected override _onInsert(_record: IndexRecord<T>): void {
    this._dirty = true;
  }

  protected override _onDelete(_record: IndexRecord<T>): void {
    this._dirty = true;
  }

  protected override _onReset(): void {
    this._roots = [];
    this._dirty = false;
  }

  protected override _rebuild(live: IndexRecord<T>[]): void {
    this._buildForest(live);
  }

  private _exactSearch(
    query: Float64Array | Uint32Array,
    maxDistance: number,
  ): DescriptorMatch<T>[] {
    const matches: DescriptorMatch<T>[] = [];
    for (const record of this._entries) {
      if (!record.alive) {
        continue;
      }
      const distance = this._distance(query, record.descriptor);
      if (distance <= maxDistance) {
        matches.push({
          index: record.id,
          value: record.value,
          distance,
        });
      }
    }
    return matches;
  }

  private _lowerBound(
    query: Float64Array | Uint32Array,
    node: KdNode<T>,
  ): number {
    if (this.metric === "cosine") {
      return 0;
    }
    const minimum = node.minimum;
    const maximum = node.maximum;
    if (minimum === undefined || maximum === undefined) {
      return 0;
    }
    const vector = query as Float64Array;
    let sum = 0;
    for (let dimension = 0; dimension < this.dimensions; dimension++) {
      const value = vector[dimension] as number;
      let difference = 0;
      if (value < (minimum[dimension] as number)) {
        difference = (minimum[dimension] as number) - value;
      } else if (value > (maximum[dimension] as number)) {
        difference = value - (maximum[dimension] as number);
      }
      sum += difference * difference;
    }
    return this.metric === "l2" ? Math.sqrt(sum) : sum;
  }

  private _search(
    query: Float64Array | Uint32Array,
    limit: number,
    maxDistance: number,
  ): DescriptorMatch<T>[] {
    if (limit === Number.POSITIVE_INFINITY) {
      return this._exactSearch(query, maxDistance);
    }
    if (limit <= 0 || this._size === 0) {
      return [];
    }
    this._ensureForest();
    if (this._roots.length === 0) {
      return [];
    }
    const matches: DescriptorMatch<T>[] = [];
    const heap = new BinaryHeap<HeapEntry<T>>(
      (a, b) => a.bound - b.bound || a.sequence - b.sequence,
    );
    let sequence = 0;
    const push = (node: KdNode<T>, bound: number): void => {
      if (bound <= maxDistance) {
        heap.push({ bound, sequence: sequence++, node });
      }
    };
    const descend = (node: KdNode<T>, bound: number): void => {
      let current: KdNode<T> | undefined = node;
      let currentBound = bound;
      while (current !== undefined && current.entries === undefined) {
        const value: number = (query as Float64Array)[current.axis] as number;
        const goLeft: boolean = value < current.threshold;
        const near: KdNode<T> | undefined = goLeft
          ? current.left
          : current.right;
        const far: KdNode<T> | undefined = goLeft
          ? current.right
          : current.left;
        if (far !== undefined) {
          push(far, Math.max(currentBound, this._lowerBound(query, far)));
        }
        current = near;
        if (current !== undefined) {
          currentBound = Math.max(currentBound, this._lowerBound(query, current));
        }
      }
      if (current !== undefined) {
        push(current, currentBound);
      }
    };
    for (const root of this._roots) {
      descend(root, this._lowerBound(query, root));
    }
    const seen = new BitSet(Math.max(1, this._nextId));
    let examined = 0;
    while (heap.size > 0 && examined < limit) {
      const item = heap.pop() as HeapEntry<T>;
      if (item.bound > maxDistance) {
        break;
      }
      if (item.node.entries === undefined) {
        descend(item.node, item.bound);
        continue;
      }
      for (const record of item.node.entries) {
        if (!record.alive) {
          continue;
        }
        if (seen.has(record.id)) {
          continue;
        }
        seen.add(record.id);
        examined++;
        const distance = this._distance(query, record.descriptor);
        if (distance <= maxDistance) {
          matches.push({
            index: record.id,
            value: record.value,
            distance,
          });
        }
        if (examined >= limit) {
          break;
        }
      }
    }
    return matches;
  }

  protected override _knnSearch(
    query: Float64Array | Uint32Array,
    _k: number,
    maxDistance: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[] {
    const limit =
      budget === undefined ? this._checks : resolveBudget(budget);
    return this._search(query, limit, maxDistance);
  }

  protected override _radiusSearch(
    query: Float64Array | Uint32Array,
    radius: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[] {
    const limit =
      budget === undefined ? this._checks : resolveBudget(budget);
    return this._search(query, limit, radius);
  }

  override serialize(): string {
    const { entries, tombstones } = this._serializeBasePayload();
    return serializeRecord("RandomizedKdForest", {
      dimensions: this.dimensions,
      metric: this.metric,
      trees: this._trees,
      leafSize: this._leafSize,
      topVarianceDims: this._topVarianceDims,
      checks:
        this._checks === Number.POSITIVE_INFINITY ? null : this._checks,
      seed: this._seed,
      nextId: this._nextId,
      entries,
      tombstones,
    });
  }

  static deserialize<T>(json: unknown): RandomizedKdForest<T> {
    const record = parseSerialized(json, "RandomizedKdForest");
    const dimensions = record.dimensions;
    if (typeof dimensions !== "number") {
      throw new TypeError("dimensions must be a number");
    }
    const rawMetric = record.metric;
    if (typeof rawMetric !== "string") {
      throw new TypeError("metric must be a string");
    }
    const checks =
      record.checks === null
        ? Number.POSITIVE_INFINITY
        : readInteger(record, "checks");
    const index = new RandomizedKdForest<T>({
      dimensions,
      metric: rawMetric as "l2" | "l2squared" | "cosine",
      trees: readInteger(record, "trees"),
      leafSize: readInteger(record, "leafSize"),
      topVarianceDims: readInteger(record, "topVarianceDims"),
      checks,
      seed: readInteger(record, "seed"),
    });
    index._restoreBase(record);
    index._rebuild(index._liveRecords());
    if (index.validate() !== true) {
      throw new TypeError("serialized randomized kd forest is malformed");
    }
    return index;
  }

  private _validateNode(
    node: KdNode<T>,
    liveSeen: Set<number> | undefined,
  ): true | string {
    if (node.entries !== undefined) {
      if (!Array.isArray(node.entries) || node.entries.length === 0) {
        return "leaf entries must be a non-empty array";
      }
      for (const entry of node.entries) {
        if (
          entry === null ||
          typeof entry !== "object" ||
          !Number.isInteger(entry.id)
        ) {
          return "leaf contains a malformed entry";
        }
        if (entry.alive) {
          if (this._byId.get(entry.id) !== entry) {
            return "leaf entry is not a live record";
          }
          if (liveSeen !== undefined) {
            if (liveSeen.has(entry.id)) {
              return "live entry appears more than once in a tree";
            }
            liveSeen.add(entry.id);
          }
        }
      }
      return true;
    }
    if (
      !Number.isInteger(node.axis) ||
      node.axis < 0 ||
      node.axis >= this.dimensions
    ) {
      return "split axis is invalid";
    }
    if (!Number.isFinite(node.threshold)) {
      return "split threshold is not finite";
    }
    if (node.left === undefined || node.right === undefined) {
      return "split node is missing a child";
    }
    const left = this._validateNode(node.left, liveSeen);
    if (left !== true) {
      return left;
    }
    return this._validateNode(node.right, liveSeen);
  }

  override validate(): true | string {
    const base = super.validate();
    if (base !== true) {
      return base;
    }
    if (this._roots.length > this._trees) {
      return "too many trees";
    }
    if (
      !this._dirty &&
      this._size > 0 &&
      this._roots.length !== this._trees
    ) {
      return "forest does not have the configured number of trees";
    }
    for (const root of this._roots) {
      const liveSeen =
        this._dirty || this._size === 0 ? undefined : new Set<number>();
      const result = this._validateNode(root, liveSeen);
      if (result !== true) {
        return result;
      }
      if (liveSeen !== undefined && liveSeen.size !== this._size) {
        return "a tree does not cover every live entry";
      }
    }
    if (
      !this._dirty &&
      this._size === 0 &&
      this._roots.length !== 0
    ) {
      return "empty forest has residual trees";
    }
    return true;
  }
}
