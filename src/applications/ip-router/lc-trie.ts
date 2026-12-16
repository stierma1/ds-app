import {
  extractBits,
  longerRoute,
  maskAddress,
} from "./address.ts";
import type { RouteEntry, RoutingEngine } from "./types.ts";
import { BinaryTrieEngine } from "./binary-trie.ts";

/** Pending updates served by the shadow binary trie before a compact rebuild. */
const REBUILD_THRESHOLD = 32;

/** Binary-trie node used only while (re)building an LC-trie. */
interface BuildNode<V> {
  route: RouteEntry<V> | undefined;
  left: BuildNode<V> | undefined;
  right: BuildNode<V> | undefined;
}

/** One slot in an LC-trie branch: either a descendant or a pushed-down route. */
type LcEntry<V> =
  | { readonly kind: "node"; readonly node: LcNode<V> }
  | { readonly kind: "route"; readonly route: RouteEntry<V> };

interface LcNode<V> {
  /** Bits collapsed by path compression before this node's branch or leaf. */
  readonly skip: number;
  /** The actual skipped bit values, verified before a lookup follows the compressed edge. */
  readonly skipValue: bigint;
  /** Number of bits indexed by this node's branch table; 0 for a leaf. */
  readonly branch: number;
  /** Best route that applies before the skipped bits are verified (prefix up to this node). */
  readonly fallback: RouteEntry<V> | undefined;
  /** Best route that applies after the skipped bits are verified (prefix through the skip). */
  readonly route: RouteEntry<V> | undefined;
  /** `2^branch` slots; holes fall back to `route`. */
  readonly entries: Array<LcEntry<V> | undefined>;
}

interface SlotDescription<V> {
  readonly node: BuildNode<V> | undefined;
  readonly route: RouteEntry<V> | undefined;
  readonly hasContent: boolean;
}

/**
 * Level-compressed trie (LC-trie) with path compression.
 *
 * The build first materializes a binary trie. A unary chain with no route of its own is then
 * collapsed into `skip` bits, and a complete region of the binary trie is replaced by a branching
 * node with a `2^branch` table. Slots that disappear because the region is sparse fall back to the
 * best route on the compressed path, which preserves longest-prefix semantics without leaf-pushing
 * every descendant.
 *
 * Performance
 * - Lookup: O(depth) node visits, where depth is the number of LC nodes on the path. Real routing
 *   tables typically see four or five nodes, versus 32 or 128 for a bit-at-a-time trie.
 * - Updates: the compact layout is static. An update is applied to the route map and a shadow
 *   binary trie in O(W); while fewer than 32 updates are pending, lookups use the shadow (O(W)).
 *   The 32nd pending update makes the next lookup rebuild the LC layout once in O(N·W), so a bulk
 *   load or a BGP burst pays one rebuild rather than one per packet.
 * - Space: O(N) LC nodes after compression; each branch table holds 2^branch slots, with holes
 *   represented explicitly rather than as full binary subtrees.
 */
export class LcTrieEngine<V> implements RoutingEngine<V> {
  readonly structure = "lc-trie" as const;
  private readonly width: number;
  private readonly maxBranch: number;
  private readonly fillFactor: number;
  private readonly routes = new Map<string, RouteEntry<V>>();
  private root: LcNode<V> = emptyLcNode();
  private readonly shadow: BinaryTrieEngine<V>;
  private dirty = false;
  private dirtyWrites = 0;

  constructor(width: number, maxBranch = 8, fillFactor = 0.5) {
    if (!Number.isInteger(maxBranch) || maxBranch < 1 || maxBranch > 16) {
      throw new RangeError("LC-trie maxBranch must be an integer between 1 and 16");
    }
    if (typeof fillFactor !== "number" || !(fillFactor > 0 && fillFactor <= 1)) {
      throw new RangeError("LC-trie fillFactor must be in (0, 1]");
    }
    this.width = width;
    this.shadow = new BinaryTrieEngine<V>(width);
    this.maxBranch = maxBranch;
    this.fillFactor = fillFactor;
  }

  get size(): number {
    return this.routes.size;
  }

  /** O(W): records the route in the map and shadow trie; the LC layout rebuilds lazily. */
  insert(route: RouteEntry<V>): void {
    this.routes.set(route.prefix, route);
    this.shadow.insert(route);
    this.dirty = true;
    this.dirtyWrites++;
  }

  /** O(W): removes the route from the map and shadow trie; the LC layout rebuilds lazily. */
  delete(route: RouteEntry<V>): boolean {
    const removed = this.routes.delete(route.prefix);
    if (removed) {
      this.shadow.delete(route);
      this.dirty = true;
      this.dirtyWrites++;
    }
    return removed;
  }

  /** O(W) while a small batch is pending, otherwise O(depth) over compressed branches. */
  lookup(address: bigint): RouteEntry<V> | undefined {
    if (this.dirty && this.dirtyWrites < REBUILD_THRESHOLD) {
      return this.shadow.lookup(address);
    }
    this.ensureBuilt();
    let node: LcNode<V> | undefined = this.root;
    let depth = 0;
    let best: RouteEntry<V> | undefined;
    while (node !== undefined) {
      best = longerRoute(best, node.fallback) as RouteEntry<V> | undefined;
      if (node.skip > 0) {
        const shift = BigInt(this.width - depth - node.skip);
        const skipped =
          (address >> shift) & ((1n << BigInt(node.skip)) - 1n);
        if (skipped !== node.skipValue) {
          return best;
        }
        depth += node.skip;
      }
      best = longerRoute(best, node.route) as RouteEntry<V> | undefined;
      if (node.branch === 0) {
        return best;
      }
      const index = extractBits(address, depth, node.branch, this.width);
      depth += node.branch;
      const entry: LcEntry<V> | undefined = node.entries[index];
      if (entry === undefined) {
        return best;
      }
      if (entry.kind === "route") {
        return longerRoute(best, entry.route) as RouteEntry<V>;
      }
      node = entry.node;
    }
    return best;
  }

  /** O(1): drops the route map and the compressed layout. */
  clear(): void {
    this.routes.clear();
    this.shadow.clear();
    this.root = emptyLcNode();
    this.dirty = false;
    this.dirtyWrites = 0;
  }

  /** O(N·W) when dirty (checks the pending map) or O(LC nodes) when built. */
  validate(): true | string {
    for (const [key, route] of this.routes) {
      if (key !== route.prefix || route.length > this.width) {
        return `invalid route ${key}`;
      }
    }
    if (this.dirty) {
      if (this.shadow.size !== this.routes.size) {
        return "LC-trie shadow size does not match the route map";
      }
      return this.shadow.validate();
    }
    const stack: Array<{ node: LcNode<V>; depth: number; path: bigint }> = [
      { node: this.root, depth: 0, path: 0n },
    ];
    while (stack.length > 0) {
      const { node, depth, path } = stack.pop() as {
        node: LcNode<V>;
        depth: number;
        path: bigint;
      };
      const branchDepth = depth + node.skip;
      if (branchDepth > this.width) {
        return "LC-trie path is deeper than the address width";
      }
      if (node.skipValue >= 1n << BigInt(node.skip)) {
        return "LC-trie skip value is wider than its skip count";
      }
      const afterSkip =
        path |
        (node.skip === 0
          ? 0n
          : node.skipValue << BigInt(this.width - branchDepth));
      if (node.fallback !== undefined) {
        if (node.fallback.length > depth) {
          return `fallback ${node.fallback.prefix} is longer than its LC node`;
        }
        if (maskAddress(path, node.fallback.length, this.width) !== node.fallback.address) {
          return `fallback ${node.fallback.prefix} does not cover its LC path`;
        }
      }
      if (node.route !== undefined) {
        if (node.route.length > branchDepth) {
          return `route ${node.route.prefix} is longer than its LC depth`;
        }
        if (maskAddress(afterSkip, node.route.length, this.width) !== node.route.address) {
          return `route ${node.route.prefix} does not cover its LC path`;
        }
      }
      if (node.branch === 0) {
        if (node.entries.length !== 0) {
          return "LC-trie leaf has branch entries";
        }
        continue;
      }
      if (node.entries.length !== 1 << node.branch) {
        return "LC-trie branch table has the wrong size";
      }
      if (branchDepth + node.branch > this.width) {
        return "LC-trie branch consumes bits past the address width";
      }
      for (let index = 0; index < node.entries.length; index++) {
        const entry: LcEntry<V> | undefined = node.entries[index];
        if (entry === undefined) {
          continue;
        }
        const slotPath =
          afterSkip |
          (BigInt(index) << BigInt(this.width - branchDepth - node.branch));
        if (entry.kind === "route") {
          if (
            entry.route.length > branchDepth + node.branch ||
            maskAddress(slotPath, entry.route.length, this.width) !==
              entry.route.address
          ) {
            return `pushed route ${entry.route.prefix} does not cover its slot`;
          }
        } else {
          stack.push({
            node: entry.node,
            depth: branchDepth + node.branch,
            path: slotPath,
          });
        }
      }
    }
    return true;
  }

  private ensureBuilt(): void {
    if (!this.dirty) {
      return;
    }
    this.root = this.build();
    this.dirty = false;
    this.dirtyWrites = 0;
  }

  private build(): LcNode<V> {
    const binary: BuildNode<V> = {
      route: undefined,
      left: undefined,
      right: undefined,
    };
    for (const route of this.routes.values()) {
      let node = binary;
      for (let index = 0; index < route.length; index++) {
        const bit = (route.address >> BigInt(this.width - 1 - index)) & 1n;
        if (bit === 0n) {
          node.left ??= { route: undefined, left: undefined, right: undefined };
          node = node.left;
        } else {
          node.right ??= { route: undefined, left: undefined, right: undefined };
          node = node.right;
        }
      }
      node.route = route;
    }
    return this.buildNode(binary, 0, undefined);
  }

  private buildNode(
    node: BuildNode<V>,
    depth: number,
    inherited: RouteEntry<V> | undefined,
  ): LcNode<V> {
    let current = node;
    const fallback = longerRoute(inherited, current.route) as
      | RouteEntry<V>
      | undefined;
    let best = fallback;
    let skip = 0;
    let skipValue = 0n;
    while (
      current.route === undefined &&
      this.childCount(current) === 1
    ) {
      const bit = current.left !== undefined ? 0 : 1;
      skipValue = (skipValue << 1n) | BigInt(bit);
      current = (current.left ?? current.right) as BuildNode<V>;
      skip++;
      depth++;
      best = longerRoute(best, current.route) as RouteEntry<V> | undefined;
    }

    if (this.childCount(current) === 0) {
      return {
        skip,
        skipValue,
        fallback,
        branch: 0,
        route: best,
        entries: [],
      };
    }

    const maxBranch = Math.min(this.maxBranch, this.width - depth);
    let branch = 1;
    for (let candidate = 1; candidate <= maxBranch; candidate++) {
      let content = 0;
      for (let index = 0; index < 1 << candidate; index++) {
        const slot = this.describeSlot(current, index, candidate, best);
        if (slot.hasContent) {
          content++;
        }
      }
      if (content >= this.fillFactor * (1 << candidate)) {
        branch = candidate;
      }
    }

    const entries: Array<LcEntry<V> | undefined> = new Array(1 << branch);
    for (let index = 0; index < entries.length; index++) {
      const slot = this.describeSlot(current, index, branch, best);
      if (slot.node !== undefined) {
        entries[index] = {
          kind: "node",
          node: this.buildNode(slot.node, depth + branch, slot.route),
        };
      } else if (slot.route !== undefined && slot.route !== best) {
        entries[index] = { kind: "route", route: slot.route };
      }
    }
    return { skip, skipValue, fallback, branch, route: best, entries };
  }

  private childCount(node: BuildNode<V>): number {
    return (node.left === undefined ? 0 : 1) + (node.right === undefined ? 0 : 1);
  }

  private describeSlot(
    node: BuildNode<V>,
    index: number,
    branch: number,
    best: RouteEntry<V> | undefined,
  ): SlotDescription<V> {
    let current: BuildNode<V> | undefined = node;
    let route = best;
    for (let offset = 0; offset < branch; offset++) {
      if (current === undefined) {
        break;
      }
      const bit = (index >> (branch - 1 - offset)) & 1;
      current = bit === 0 ? current.left : current.right;
      if (current !== undefined) {
        route = longerRoute(route, current.route) as
          | RouteEntry<V>
          | undefined;
      }
    }
    return {
      node: current,
      route,
      hasContent: current !== undefined || (route !== undefined && route !== best),
    };
  }
}

function emptyLcNode<V>(): LcNode<V> {
  return {
    skip: 0,
    skipValue: 0n,
    fallback: undefined,
    branch: 0,
    route: undefined,
    entries: [],
  };
}
