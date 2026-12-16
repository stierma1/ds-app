import { RankSelectBitVector } from "../../succinct/index.ts";
import { extractBits, longerRoute } from "./address.ts";
import type { RouteEntry, RoutingEngine } from "./types.ts";
import { BinaryTrieEngine } from "./binary-trie.ts";

/** Pending updates served by the shadow binary trie before a compact rebuild. */
const REBUILD_THRESHOLD = 32;

/** Mutable node used only while building the Lulea layout. */
interface BuildLuleaNode<V> {
  depth: number;
  level: number;
  best: RouteEntry<V> | undefined;
  children: Map<number, BuildLuleaNode<V>>;
}

/** Frozen, rank-indexed Lulea node. */
interface LuleaNode<V> {
  depth: number;
  branch: number;
  best: RouteEntry<V> | undefined;
  bitmapOffset: number;
  rankBase: number;
  childBase: number;
  childCount: number;
}

/**
 * Lulea-style compressed trie: a fixed set of strides, controlled prefix expansion, and one global
 * rank/select bitmap for every node's child directory.
 *
 * A route of length L is expanded to every aligned prefix of the first stride boundary at or after
 * L. Nodes at the same boundary share one bitmap whose set bits mark occupied child slots; bitmaps
 * are concatenated into one `RankSelectBitVector`, and a slot's child index is
 * `rank(offset + slot) - rank(offset)`. That is one O(1) rank for the child lookup, without storing
 * a full 2^stride pointer directory per node.
 *
 * Performance
 * - Lookup: O(number of levels) = O(W / average stride) memory accesses, plus the `rank` directory
 *   reads. IPv4's default `[16, 8, 8]` layout needs at most three branch levels.
 * - Updates: static layout. Updates change the route map and a shadow binary trie in O(W); while
 *   fewer than 32 updates are pending, lookups use the shadow (O(W)). The 32nd pending update makes
 *   the next lookup rebuild the bitmap layout in O(total prefix length · 2^(stride-1)) worst case.
 * - Space: bitmaps cost one bit per possible child slot instead of one pointer, and child arrays
 *   hold only occupied slots. Short prefixes next to a wide stride expand into many leaves; use
 *   smaller strides, or the binary/LC engines, for tables with many very short prefixes.
 */
export class LuleaEngine<V> implements RoutingEngine<V> {
  readonly structure = "lulea" as const;
  private readonly width: number;
  private readonly boundaries: number[];
  private readonly routes = new Map<string, RouteEntry<V>>();
  private nodes: LuleaNode<V>[] = [];
  private children: number[] = [];
  private bitmap: RankSelectBitVector = RankSelectBitVector.fromBits([]);
  private readonly shadow: BinaryTrieEngine<V>;
  private dirty = false;
  private dirtyWrites = 0;

  constructor(width: number, strides: readonly number[]) {
    if (!Array.isArray(strides) || strides.length === 0) {
      throw new TypeError("Lulea strides must be a non-empty array");
    }
    let total = 0;
    for (const stride of strides) {
      if (!Number.isInteger(stride) || stride < 1 || stride > 16) {
        throw new RangeError("each Lulea stride must be an integer between 1 and 16");
      }
      total += stride;
    }
    if (total !== width) {
      throw new RangeError(
        `Lulea strides sum to ${total} bits, expected ${width}`,
      );
    }
    this.width = width;
    this.shadow = new BinaryTrieEngine<V>(width);
    this.boundaries = [0];
    for (const stride of strides) {
      this.boundaries.push((this.boundaries[this.boundaries.length - 1] as number) + stride);
    }
  }

  get size(): number {
    return this.routes.size;
  }

  /** O(W): records the route in the map and shadow trie; the bitmap layout rebuilds lazily. */
  insert(route: RouteEntry<V>): void {
    this.routes.set(route.prefix, route);
    this.shadow.insert(route);
    this.dirty = true;
    this.dirtyWrites++;
  }

  /** O(W): removes the route from the map and shadow trie; the bitmap layout rebuilds lazily. */
  delete(route: RouteEntry<V>): boolean {
    const removed = this.routes.delete(route.prefix);
    if (removed) {
      this.shadow.delete(route);
      this.dirty = true;
      this.dirtyWrites++;
    }
    return removed;
  }

  /** O(W) while a small batch is pending, otherwise O(levels) bitmap/rank transitions. */
  lookup(address: bigint): RouteEntry<V> | undefined {
    if (this.dirty && this.dirtyWrites < REBUILD_THRESHOLD) {
      return this.shadow.lookup(address);
    }
    this.ensureBuilt();
    if (this.nodes.length === 0) {
      return undefined;
    }
    let nodeIndex = 0;
    let best: RouteEntry<V> | undefined;
    while (nodeIndex >= 0) {
      const node = this.nodes[nodeIndex] as LuleaNode<V>;
      best = longerRoute(best, node.best) as RouteEntry<V> | undefined;
      if (node.branch === 0) {
        break;
      }
      const slot = extractBits(address, node.depth, node.branch, this.width);
      const offset = node.bitmapOffset + slot;
      if (this.bitmap.get(offset) === 0) {
        break;
      }
      const rank = this.bitmap.rank(offset) - node.rankBase;
      const next = this.children[node.childBase + rank];
      if (next === undefined) {
        break;
      }
      nodeIndex = next;
    }
    return best;
  }

  /** O(1): drops the map and the bitmap layout. */
  clear(): void {
    this.routes.clear();
    this.shadow.clear();
    this.nodes = [];
    this.children = [];
    this.bitmap = RankSelectBitVector.fromBits([]);
    this.dirty = false;
    this.dirtyWrites = 0;
  }

  /** O(N + bitmap bits + children) when built; O(N) while dirty. */
  validate(): true | string {
    for (const [key, route] of this.routes) {
      if (key !== route.prefix || route.length > this.width) {
        return `invalid route ${key}`;
      }
    }
    if (this.dirty) {
      if (this.shadow.size !== this.routes.size) {
        return "Lulea shadow size does not match the route map";
      }
      return this.shadow.validate();
    }
    if (this.nodes.length === 0) {
      return this.routes.size === 0 ? true : "empty Lulea layout with routes";
    }
    for (let index = 0; index < this.nodes.length; index++) {
      const node = this.nodes[index] as LuleaNode<V>;
      if (node.depth < 0 || node.depth > this.width) {
        return `Lulea node ${index} has an invalid depth`;
      }
      if (node.best !== undefined && node.best.length > node.depth) {
        return `Lulea node ${index} has a route longer than its depth`;
      }
      if (node.branch === 0) {
        continue;
      }
      const expectedBranch = this.branchAt(node.depth);
      if (node.branch !== expectedBranch) {
        return `Lulea node ${index} has the wrong branch width`;
      }
      const size = 1 << node.branch;
      if (node.bitmapOffset < 0 || node.bitmapOffset + size > this.bitmap.length) {
        return `Lulea node ${index} bitmap is out of range`;
      }
      if (node.rankBase !== this.bitmap.rank(node.bitmapOffset)) {
        return `Lulea node ${index} rank base is stale`;
      }
      const actual = this.bitmap.rank(node.bitmapOffset + size) - node.rankBase;
      if (actual !== node.childCount) {
        return `Lulea node ${index} child count is stale`;
      }
      for (let offset = 0; offset < node.childCount; offset++) {
        const child = this.children[node.childBase + offset];
        if (child === undefined || child < 0 || child >= this.nodes.length) {
          return `Lulea node ${index} has an invalid child index`;
        }
      }
    }
    return true;
  }

  private ensureBuilt(): void {
    if (!this.dirty) {
      return;
    }
    this.build();
    this.dirty = false;
    this.dirtyWrites = 0;
  }

  private branchAt(depth: number): number {
    for (let level = 1; level < this.boundaries.length; level++) {
      if ((this.boundaries[level] as number) > depth) {
        return (this.boundaries[level] as number) - depth;
      }
    }
    return 0;
  }

  private levelForBoundary(target: number): number {
    for (let level = 1; level < this.boundaries.length; level++) {
      if (this.boundaries[level] === target) {
        return level;
      }
    }
    throw new Error(`no Lulea boundary at ${target}`);
  }

  private build(): void {
    const root: BuildLuleaNode<V> = {
      depth: 0,
      level: 0,
      best: undefined,
      children: new Map(),
    };
    for (const route of this.routes.values()) {
      let level = 0;
      while (
        level < this.boundaries.length - 1 &&
        (this.boundaries[level] as number) < route.length
      ) {
        level++;
      }
      const target = this.boundaries[level] as number;
      const expansions = 1 << (target - route.length);
      for (let expansion = 0; expansion < expansions; expansion++) {
        const address =
          route.address | (BigInt(expansion) << BigInt(this.width - target));
        let node = root;
        for (let currentLevel = 1; currentLevel <= level; currentLevel++) {
          const start = this.boundaries[currentLevel - 1] as number;
          const end = this.boundaries[currentLevel] as number;
          const bits = end - start;
          const index = extractBits(address, start, bits, this.width);
          let child = node.children.get(index);
          if (child === undefined) {
            child = {
              depth: end,
              level: currentLevel,
              best: undefined,
              children: new Map(),
            };
            node.children.set(index, child);
          }
          node = child;
        }
        if (node.best === undefined || route.length >= node.best.length) {
          node.best = route;
        }
      }
    }
    this.flatten(root);
  }

  private flatten(root: BuildLuleaNode<V>): void {
    const indexOf = new Map<BuildLuleaNode<V>, number>();
    const queue: BuildLuleaNode<V>[] = [root];
    indexOf.set(root, 0);
    const nodes: LuleaNode<V>[] = [];
    const children: number[] = [];
    const bits: number[] = [];
    let onesBefore = 0;

    for (let position = 0; position < queue.length; position++) {
      const buildNode = queue[position] as BuildLuleaNode<V>;
      const branch =
        buildNode.children.size === 0 ? 0 : this.branchAt(buildNode.depth);
      const node: LuleaNode<V> = {
        depth: buildNode.depth,
        branch,
        best: buildNode.best,
        bitmapOffset: branch > 0 ? bits.length : 0,
        rankBase: branch > 0 ? onesBefore : 0,
        childBase: children.length,
        childCount: 0,
      };
      if (branch > 0) {
        const size = 1 << branch;
        for (let slot = 0; slot < size; slot++) {
          const child = buildNode.children.get(slot);
          if (child === undefined) {
            bits.push(0);
            continue;
          }
          bits.push(1);
          let childIndex = indexOf.get(child);
          if (childIndex === undefined) {
            childIndex = queue.length;
            indexOf.set(child, childIndex);
            queue.push(child);
          }
          children.push(childIndex);
          node.childCount++;
        }
        onesBefore += node.childCount;
      }
      nodes.push(node);
    }

    this.nodes = nodes;
    this.children = children;
    this.bitmap = RankSelectBitVector.fromBits(bits);
  }
}
