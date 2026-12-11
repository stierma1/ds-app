import { parseSerialized } from "../core/index.ts";
import {
  IntegerMapBase,
  isValidIntegerKey,
  readIntegerEntries,
  readSerializedBits,
  universeFor,
} from "./common.ts";
import type { IntegerOptions } from "./types.ts";

const LEAF_BITS = 5;
const LEAF_UNIVERSE = 1 << LEAF_BITS;

/**
 * One recursive van Emde Boas node. The minimum is stored lazily at the node
 * (it is absent from its cluster), which is what makes insertion and deletion
 * of the minimum cheap. Nodes with at most five bits are bitmask leaves.
 */
class VebNode {
  readonly bits: number;
  readonly isLeaf: boolean;
  readonly lowBits: number;
  readonly highBits: number;
  readonly lowUniverse: number;
  readonly lowMask: number;
  min = -1;
  max = -1;
  leafMask = 0;
  summary: VebNode | null = null;
  clusters: Map<number, VebNode> | null = null;

  constructor(bits: number) {
    this.bits = bits;
    this.isLeaf = bits <= LEAF_BITS;
    if (this.isLeaf) {
      this.lowBits = 0;
      this.highBits = 0;
      this.lowUniverse = 1 << bits;
      this.lowMask = this.lowUniverse - 1;
      return;
    }
    this.lowBits = bits >>> 1;
    this.highBits = bits - this.lowBits;
    this.lowUniverse = 2 ** this.lowBits;
    this.lowMask = this.lowUniverse - 1;
    this.summary = new VebNode(this.highBits);
    this.clusters = new Map();
  }

  private high(key: number): number {
    return Math.floor(key / this.lowUniverse);
  }

  private low(key: number): number {
    return key & this.lowMask;
  }

  private combine(high: number, low: number): number {
    return high * this.lowUniverse + low;
  }

  private hasLeafBit(key: number): boolean {
    return ((this.leafMask >>> key) & 1) === 1;
  }

  private setLeafBit(key: number): void {
    this.leafMask = (this.leafMask | (1 << key)) >>> 0;
  }

  private clearLeafBit(key: number): void {
    this.leafMask = (this.leafMask & ~(1 << key)) >>> 0;
  }

  private leafMin(): number {
    for (let key = 0; key < LEAF_UNIVERSE; key++) {
      if (this.hasLeafBit(key)) {
        return key;
      }
    }
    return -1;
  }

  private leafMax(): number {
    for (let key = LEAF_UNIVERSE - 1; key >= 0; key--) {
      if (this.hasLeafBit(key)) {
        return key;
      }
    }
    return -1;
  }

  contains(key: number): boolean {
    if (key === this.min) {
      return true;
    }
    if (this.min === -1 || key < this.min || key > this.max) {
      return false;
    }
    if (this.isLeaf) {
      return this.hasLeafBit(key);
    }
    const cluster = this.clusters?.get(this.high(key));
    return cluster !== undefined && cluster.contains(this.low(key));
  }

  /**
   * O(log log U): inserts an absent key. The caller guarantees absence (the
   * map checks its value table first), so no membership test is repeated at
   * every level, which would cost O((log log U)^2).
   */
  insert(key: number): void {
    if (this.min === -1) {
      this.min = key;
      this.max = key;
      if (this.isLeaf) {
        this.setLeafBit(key);
      }
      return;
    }
    if (this.isLeaf) {
      this.setLeafBit(key);
      if (key < this.min) {
        this.min = key;
      }
      if (key > this.max) {
        this.max = key;
      }
      return;
    }
    if (key < this.min) {
      const previousMin = this.min;
      this.min = key;
      key = previousMin;
    }
    const high = this.high(key);
    const low = this.low(key);
    const clusters = this.clusters as Map<number, VebNode>;
    let cluster = clusters.get(high);
    if (cluster === undefined) {
      cluster = new VebNode(this.lowBits);
      clusters.set(high, cluster);
    }
    if (cluster.min === -1) {
      (this.summary as VebNode).insert(high);
    }
    cluster.insert(low);
    if (key > this.max) {
      this.max = key;
    }
  }

  /** O(log log U): removes `key` and reports whether it was present. */
  delete(key: number): boolean {
    if (this.min === -1 || key < this.min || key > this.max) {
      return false;
    }
    if (this.min === this.max) {
      if (key !== this.min) {
        return false;
      }
      // A single-key internal node is lazy: its summary and clusters are
      // already empty, so emptying it is O(1) (no recursive clear).
      this.min = -1;
      this.max = -1;
      this.leafMask = 0;
      return true;
    }
    if (this.isLeaf) {
      if (!this.hasLeafBit(key)) {
        return false;
      }
      this.clearLeafBit(key);
      this.min = this.leafMin();
      this.max = this.leafMax();
      return true;
    }
    if (key === this.min) {
      const summary = this.summary as VebNode;
      const clusters = this.clusters as Map<number, VebNode>;
      const nextHigh = summary.min;
      if (nextHigh === -1) {
        return false;
      }
      const nextCluster = clusters.get(nextHigh);
      if (nextCluster === undefined || nextCluster.min === -1) {
        return false;
      }
      this.min = this.combine(nextHigh, nextCluster.min);
      key = this.min;
    }
    const high = this.high(key);
    const low = this.low(key);
    const summary = this.summary as VebNode;
    const clusters = this.clusters as Map<number, VebNode>;
    const cluster = clusters.get(high);
    if (cluster === undefined || !cluster.delete(low)) {
      return false;
    }
    if (cluster.min === -1) {
      clusters.delete(high);
      summary.delete(high);
    }
    if (key === this.max) {
      const maxHigh = summary.max;
      if (maxHigh === -1) {
        this.max = this.min;
      } else {
        const maxCluster = clusters.get(maxHigh) as VebNode;
        this.max = this.combine(maxHigh, maxCluster.max);
      }
    }
    return true;
  }

  successor(key: number): number | undefined {
    if (this.min === -1 || key >= this.max) {
      return undefined;
    }
    if (this.isLeaf) {
      for (let candidate = key + 1; candidate < LEAF_UNIVERSE; candidate++) {
        if (this.hasLeafBit(candidate)) {
          return candidate;
        }
      }
      return undefined;
    }
    if (key < this.min) {
      return this.min;
    }
    const high = this.high(key);
    const low = this.low(key);
    const cluster = this.clusters?.get(high);
    if (cluster !== undefined && cluster.min !== -1 && low < cluster.max) {
      const found = cluster.successor(low);
      if (found !== undefined) {
        return this.combine(high, found);
      }
    }
    const nextHigh = (this.summary as VebNode).successor(high);
    if (nextHigh === undefined) {
      return undefined;
    }
    const nextCluster = (this.clusters as Map<number, VebNode>).get(nextHigh);
    return nextCluster === undefined
      ? undefined
      : this.combine(nextHigh, nextCluster.min);
  }

  predecessor(key: number): number | undefined {
    if (this.min === -1 || key <= this.min) {
      return undefined;
    }
    if (this.isLeaf) {
      for (let candidate = key - 1; candidate >= 0; candidate--) {
        if (this.hasLeafBit(candidate)) {
          return candidate;
        }
      }
      return undefined;
    }
    const high = this.high(key);
    const low = this.low(key);
    const cluster = this.clusters?.get(high);
    if (cluster !== undefined && cluster.min !== -1 && low > cluster.min) {
      const found = cluster.predecessor(low);
      if (found !== undefined) {
        return this.combine(high, found);
      }
    }
    const previousHigh = (this.summary as VebNode).predecessor(high);
    if (previousHigh === undefined) {
      return this.min;
    }
    const previousCluster = (this.clusters as Map<number, VebNode>).get(previousHigh);
    return previousCluster === undefined
      ? undefined
      : this.combine(previousHigh, previousCluster.max);
  }

  clear(): void {
    this.min = -1;
    this.max = -1;
    this.leafMask = 0;
    if (!this.isLeaf) {
      (this.summary as VebNode).clear();
      (this.clusters as Map<number, VebNode>).clear();
    }
  }

  validate(universe: number): true | string {
    if (this.min === -1) {
      if (this.max !== -1) {
        return "empty vEB node has a maximum";
      }
      if (this.isLeaf) {
        return this.leafMask === 0 ? true : "empty vEB leaf has set bits";
      }
      if ((this.summary as VebNode).min !== -1) {
        return "empty vEB node has a non-empty summary";
      }
      if ((this.clusters as Map<number, VebNode>).size !== 0) {
        return "empty vEB node has clusters";
      }
      return true;
    }
    if (
      !Number.isInteger(this.min) ||
      !Number.isInteger(this.max) ||
      this.min < 0 ||
      this.max < this.min ||
      this.max >= universe
    ) {
      return "vEB node has invalid endpoints";
    }
    if (this.isLeaf) {
      if (this.leafMask === 0) {
        return "non-empty vEB leaf has no bits";
      }
      const min = this.leafMin();
      const max = this.leafMax();
      if (min !== this.min) {
        return "vEB leaf minimum does not match its bitmask";
      }
      if (max !== this.max) {
        return "vEB leaf maximum does not match its bitmask";
      }
      return true;
    }
    const summary = this.summary as VebNode;
    const clusters = this.clusters as Map<number, VebNode>;
    const summaryCheck = summary.validate(2 ** this.highBits);
    if (summaryCheck !== true) {
      return `summary: ${summaryCheck}`;
    }
    if (this.min === this.max) {
      if (summary.min !== -1 || clusters.size !== 0) {
        return "single-key vEB node is not lazy";
      }
      return true;
    }
    if (summary.min === -1) {
      return "multi-key vEB node has an empty summary";
    }
    const maxCluster = clusters.get(summary.max);
    if (maxCluster === undefined) {
      return "vEB maximum cluster is missing";
    }
    if (this.max !== this.combine(summary.max, maxCluster.max)) {
      return "vEB maximum does not match the summary";
    }
    let summaryCount = 0;
    let high: number | undefined = summary.min === -1 ? undefined : summary.min;
    while (high !== undefined) {
      summaryCount++;
      if (summaryCount > clusters.size + 1) {
        return "vEB summary contains a cycle";
      }
      const cluster = clusters.get(high);
      if (cluster === undefined) {
        return "vEB summary references a missing cluster";
      }
      const clusterCheck = cluster.validate(this.lowUniverse);
      if (clusterCheck !== true) {
        return `cluster ${high}: ${clusterCheck}`;
      }
      high = summary.successor(high);
    }
    if (summaryCount !== clusters.size) {
      return "vEB cluster count does not match the summary";
    }
    for (const [highKey, cluster] of clusters) {
      if (!isValidIntegerKey(highKey, this.highBits)) {
        return "vEB cluster key is outside the high universe";
      }
      if (cluster.min === -1) {
        return "vEB node stores an empty cluster";
      }
      if (!summary.contains(highKey)) {
        return "vEB cluster is missing from the summary";
      }
    }
    return true;
  }
}

/**
 * van Emde Boas tree over `[0, 2^bits)`. Recursive high/low decomposition keeps
 * `min`, `max`, predecessor, and successor in `O(log log U)`; nodes with at most
 * five bits store a 32-key bitmask, and internal nodes use a hashed cluster map,
 * so space is `O(n log U)` for sparse sets instead of `O(U)`.
 */
export class VanEmdeBoasTree<V = number>
  extends IntegerMapBase<V> {
  private _root: VebNode;

  /** O(1); `options.bits` must be an integer in `[1, 32]`. */
  constructor(options: IntegerOptions) {
    super(options);
    this._root = new VebNode(this._bits);
  }

  /** O(n log log U): restores a serialized tree. */
  static deserialize<V>(json: unknown): VanEmdeBoasTree<V> {
    const record = parseSerialized(json, "VanEmdeBoasTree");
    const bits = readSerializedBits(record);
    const entries = readIntegerEntries<V>(record, bits);
    const tree = new VanEmdeBoasTree<V>({ bits });
    for (const [key, value] of entries) {
      tree.set(key, value);
    }
    return tree;
  }

  protected override get serializationType(): string {
    return "VanEmdeBoasTree";
  }

  protected override insertKey(key: number): void {
    this._root.insert(key);
  }

  protected override deleteKey(key: number): boolean {
    return this._root.delete(key);
  }

  protected override minKey(): number | undefined {
    return this._root.min === -1 ? undefined : this._root.min;
  }

  protected override maxKey(): number | undefined {
    return this._root.max === -1 ? undefined : this._root.max;
  }

  protected override predecessorKey(key: number): number | undefined {
    return this._root.predecessor(key);
  }

  protected override successorKey(key: number): number | undefined {
    return this._root.successor(key);
  }

  protected override collectKeys(limit: number): number[] {
    const keys: number[] = [];
    if (this._root.min === -1) {
      return keys;
    }
    let key: number | undefined = this._root.min;
    while (key !== undefined && keys.length < limit) {
      keys.push(key);
      key = this._root.successor(key);
    }
    return keys;
  }

  protected override clearStructure(): void {
    this._root.clear();
  }

  protected override validateStructure(): true | string {
    return this._root.validate(universeFor(this._bits));
  }

}
