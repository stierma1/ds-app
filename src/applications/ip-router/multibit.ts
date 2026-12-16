import {
  extractBits,
  longerRoute,
  maskAddress,
} from "./address.ts";
import type { RouteEntry, RoutingEngine } from "./types.ts";

interface MultiNode<V> {
  /** Number of bits consumed from the root to this node; always a stride boundary. */
  depth: number;
  /** Direct-indexed children, or undefined when this node has no descendants. */
  children: Array<MultiNode<V> | undefined> | undefined;
  /** Source routes whose controlled-prefix expansion ends at this node, keyed by prefix. */
  candidates: Map<string, RouteEntry<V>>;
  /** Longest candidate at this node, or undefined. */
  best: RouteEntry<V> | undefined;
}

/**
 * Controlled-prefix-expansion multibit trie.
 *
 * A prefix of length L is expanded to the smallest aligned length L' that is a multiple of
 * `stride` (or the address width). Every address covered by the original prefix has the same
 * aligned L' bits, so storing the route at each of the 2^(L'-L) aligned nodes gives exactly the
 * original longest-prefix behavior without leaf-pushing parent values into every child slot.
 *
 * Performance
 * - Lookup: at most ceil(W/stride) node visits with one direct array index each. With the default
 *   stride 8 that is 4 accesses for IPv4 and 16 for IPv6, independent of the number of routes.
 * - Insert/delete: O(2^(stride-1) · W/stride) worst case for the expansion, plus O(stride) to
 *   recompute a node's best candidate. Typical aligned prefixes (L already a multiple of stride)
 *   take O(W/stride).
 * - Space: one direct table of 2^stride slots per internal node. A leaf has no table. A prefix
 *   one bit past a boundary expands into 2^(stride-1) leaves, so large strides trade memory for
 *   lookup accesses.
 */
export class MultibitEngine<V> implements RoutingEngine<V> {
  readonly structure = "multibit" as const;
  private readonly width: number;
  private readonly stride: number;
  private readonly root: MultiNode<V> = {
    depth: 0,
    children: undefined,
    candidates: new Map(),
    best: undefined,
  };
  private readonly keys = new Set<string>();

  constructor(width: number, stride = 8) {
    if (!Number.isInteger(stride) || stride < 1 || stride > 16) {
      throw new RangeError("multibit stride must be an integer between 1 and 16");
    }
    this.width = width;
    this.stride = stride;
  }

  get size(): number {
    return this.keys.size;
  }

  /** O(expansions · depth): inserts the route into every aligned node it covers. */
  insert(route: RouteEntry<V>): void {
    this.keys.add(route.prefix);
    const target = this.alignedLength(route.length);
    const expansions = 1 << (target - route.length);
    for (let expansion = 0; expansion < expansions; expansion++) {
      const address =
        route.address | (BigInt(expansion) << BigInt(this.width - target));
      const node = this.ensureNode(address, target);
      node.candidates.set(route.prefix, route);
      this.recomputeBest(node);
    }
  }

  /** O(expansions · depth): removes the route from every aligned node and prunes empty paths. */
  delete(route: RouteEntry<V>): boolean {
    if (!this.keys.delete(route.prefix)) {
      return false;
    }
    const target = this.alignedLength(route.length);
    const expansions = 1 << (target - route.length);
    for (let expansion = 0; expansion < expansions; expansion++) {
      const address =
        route.address | (BigInt(expansion) << BigInt(this.width - target));
      this.deleteExpansion(address, target, route.prefix);
    }
    return true;
  }

  /** O(W/stride): follows aligned groups of bits and keeps the best route seen. */
  lookup(address: bigint): RouteEntry<V> | undefined {
    let node: MultiNode<V> = this.root;
    let best = node.best;
    let depth = 0;
    while (depth < this.width && node.children !== undefined) {
      const bits = Math.min(this.stride, this.width - depth);
      const index = extractBits(address, depth, bits, this.width);
      const child = node.children[index];
      if (child === undefined) {
        break;
      }
      node = child;
      depth += bits;
      best = longerRoute(best, node.best) as RouteEntry<V> | undefined;
    }
    return best;
  }

  /** O(1): clears the root's tables and candidates. */
  clear(): void {
    this.root.children = undefined;
    this.root.candidates.clear();
    this.root.best = undefined;
    this.keys.clear();
  }

  /** O(nodes·2^stride + N·expansions): checks depths, tables, candidates, and best routes. */
  validate(): true | string {
    const seenKeys = new Set<string>();
    const stack: Array<{ node: MultiNode<V>; depth: number; path: bigint }> = [
      { node: this.root, depth: 0, path: 0n },
    ];
    while (stack.length > 0) {
      const { node, depth, path } = stack.pop() as {
        node: MultiNode<V>;
        depth: number;
        path: bigint;
      };
      if (node.depth !== depth) {
        return `multibit node depth ${node.depth} does not match ${depth}`;
      }
      let expectedBest: RouteEntry<V> | undefined;
      for (const [key, route] of node.candidates) {
        seenKeys.add(key);
        if (route.prefix !== key) {
          return `candidate key ${key} does not match route ${route.prefix}`;
        }
        if (this.alignedLength(route.length) !== depth) {
          return `route ${route.prefix} expanded to the wrong depth ${depth}`;
        }
        if (maskAddress(path, route.length, this.width) !== route.address) {
          return `route ${route.prefix} does not cover its expanded node`;
        }
        expectedBest = longerRoute(expectedBest, route) as
          | RouteEntry<V>
          | undefined;
      }
      if (expectedBest !== node.best) {
        if (
          expectedBest === undefined ||
          node.best === undefined ||
          expectedBest.prefix !== node.best.prefix
        ) {
          return "multibit node best route is stale";
        }
      }
      if (node.children !== undefined) {
        const bits = Math.min(this.stride, this.width - depth);
        if (depth >= this.width) {
          return "multibit node below the address width has children";
        }
        if (node.children.length !== 1 << bits) {
          return "multibit child table has the wrong size";
        }
        for (let index = 0; index < node.children.length; index++) {
          const child = node.children[index];
          if (child !== undefined) {
            stack.push({
              node: child,
              depth: depth + bits,
              path: path | (BigInt(index) << BigInt(this.width - depth - bits)),
            });
          }
        }
      }
    }
    if (seenKeys.size !== this.keys.size) {
      return "multibit stored key set does not match expanded candidates";
    }
    for (const key of this.keys) {
      if (!seenKeys.has(key)) {
        return `multibit route ${key} is not present in any node`;
      }
    }
    return true;
  }

  private alignedLength(length: number): number {
    if (length >= this.width) {
      return this.width;
    }
    return Math.min(this.width, Math.ceil(length / this.stride) * this.stride);
  }

  private ensureNode(address: bigint, target: number): MultiNode<V> {
    let node = this.root;
    let depth = 0;
    while (depth < target) {
      const bits = Math.min(this.stride, this.width - depth);
      const index = extractBits(address, depth, bits, this.width);
      node.children ??= new Array<MultiNode<V> | undefined>(1 << bits);
      let child = node.children[index];
      if (child === undefined) {
        child = {
          depth: depth + bits,
          children: undefined,
          candidates: new Map(),
          best: undefined,
        };
        node.children[index] = child;
      }
      node = child;
      depth += bits;
    }
    return node;
  }

  private deleteExpansion(address: bigint, target: number, key: string): void {
    const path: Array<{
      parent: MultiNode<V>;
      index: number;
      node: MultiNode<V>;
    }> = [];
    let node = this.root;
    let depth = 0;
    while (depth < target) {
      const bits = Math.min(this.stride, this.width - depth);
      const index = extractBits(address, depth, bits, this.width);
      const child = node.children?.[index];
      if (child === undefined) {
        return;
      }
      path.push({ parent: node, index, node: child });
      node = child;
      depth += bits;
    }
    node.candidates.delete(key);
    this.recomputeBest(node);
    for (let position = path.length - 1; position >= 0; position--) {
      const frame = path[position] as {
        parent: MultiNode<V>;
        index: number;
        node: MultiNode<V>;
      };
      const current = frame.node;
      const hasChild =
        current.children !== undefined &&
        current.children.some((child) => child !== undefined);
      if (current.candidates.size > 0 || hasChild) {
        break;
      }
      (frame.parent.children as Array<MultiNode<V> | undefined>)[frame.index] =
        undefined;
      if (!frame.parent.children?.some((child) => child !== undefined)) {
        frame.parent.children = undefined;
      }
    }
  }

  private recomputeBest(node: MultiNode<V>): void {
    let best: RouteEntry<V> | undefined;
    for (const route of node.candidates.values()) {
      best = longerRoute(best, route) as RouteEntry<V> | undefined;
    }
    node.best = best;
  }
}
