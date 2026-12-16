import { bitAt, maskAddress } from "./address.ts";
import type { RouteEntry, RoutingEngine } from "./types.ts";

interface BinaryNode<V> {
  left: BinaryNode<V> | undefined;
  right: BinaryNode<V> | undefined;
  route: RouteEntry<V> | undefined;
}

/**
 * Reference routing engine: one binary-trie node per address bit.
 *
 * Performance
 * - Lookup: O(W) node visits and one route check per visited node, W = 32 or 128. This is the
 *   predictable upper bound used to validate every other engine.
 * - Insert/delete: O(W), allocating or pruning at most W nodes. Both are fully dynamic.
 * - Space: O(N·W) nodes in the worst case and O(total distinct prefix bits) in practice when
 *   prefixes share long common runs.
 * - Each node is an object with two child slots, so the constant factor is the largest here. The
 *   compact engines trade this space for fewer pointer-chasing accesses.
 */
export class BinaryTrieEngine<V> implements RoutingEngine<V> {
  readonly structure = "binary-trie" as const;
  private readonly width: number;
  private readonly root: BinaryNode<V> = {
    left: undefined,
    right: undefined,
    route: undefined,
  };
  private _size = 0;

  constructor(width: number) {
    this.width = width;
  }

  get size(): number {
    return this._size;
  }

  /** O(L) ≤ O(W): walks or creates the path for the route's prefix. */
  insert(route: RouteEntry<V>): void {
    if (route.length > this.width) {
      throw new RangeError("route prefix is wider than the address family");
    }
    let node = this.root;
    for (let index = 0; index < route.length; index++) {
      if (bitAt(route.address, index, this.width) === 0) {
        node.left ??= { left: undefined, right: undefined, route: undefined };
        node = node.left;
      } else {
        node.right ??= { left: undefined, right: undefined, route: undefined };
        node = node.right;
      }
    }
    if (node.route === undefined) {
      this._size++;
    }
    node.route = route;
  }

  /** O(L) ≤ O(W): clears the terminal and prunes the now-empty path bottom-up. */
  delete(route: RouteEntry<V>): boolean {
    const path: Array<{ parent: BinaryNode<V>; bit: 0 | 1; node: BinaryNode<V> }> = [];
    let node: BinaryNode<V> | undefined = this.root;
    for (let index = 0; index < route.length && node !== undefined; index++) {
      const bit = bitAt(route.address, index, this.width);
      const child: BinaryNode<V> | undefined = bit === 0 ? node.left : node.right;
      if (child === undefined) {
        return false;
      }
      path.push({ parent: node, bit, node: child });
      node = child;
    }
    if (node === undefined || node.route === undefined) {
      return false;
    }
    node.route = undefined;
    this._size--;
    for (let index = path.length - 1; index >= 0; index--) {
      const { parent, bit, node: current } = path[index] as {
        parent: BinaryNode<V>;
        bit: 0 | 1;
        node: BinaryNode<V>;
      };
      if (
        current.route !== undefined ||
        current.left !== undefined ||
        current.right !== undefined
      ) {
        break;
      }
      if (bit === 0) {
        parent.left = undefined;
      } else {
        parent.right = undefined;
      }
    }
    return true;
  }

  /** O(W): follows the destination bits, remembering the last route seen. */
  lookup(address: bigint): RouteEntry<V> | undefined {
    let node: BinaryNode<V> | undefined = this.root;
    let best = node.route;
    for (let index = 0; index < this.width && node !== undefined; index++) {
      node = bitAt(address, index, this.width) === 0 ? node.left : node.right;
      if (node !== undefined && node.route !== undefined) {
        best = node.route;
      }
    }
    return best;
  }

  /** O(1): replaces the root. */
  clear(): void {
    this.root.left = undefined;
    this.root.right = undefined;
    this.root.route = undefined;
    this._size = 0;
  }

  /** O(nodes·W): checks terminal depths/addresses, node counts, and acyclic tree shape. */
  validate(): true | string {
    let terminals = 0;
    const stack: Array<{ node: BinaryNode<V>; prefix: bigint; depth: number }> = [
      { node: this.root, prefix: 0n, depth: 0 },
    ];
    while (stack.length > 0) {
      const frame = stack.pop() as {
        node: BinaryNode<V>;
        prefix: bigint;
        depth: number;
      };
      const { node, prefix, depth } = frame;
      if (depth > this.width) {
        return "binary trie path is deeper than the address width";
      }
      if (node.route !== undefined) {
        terminals++;
        if (node.route.length !== depth) {
          return `route ${node.route.prefix} is stored at depth ${depth}`;
        }
        const expected = maskAddress(prefix, depth, this.width);
        if (node.route.address !== expected) {
          return `route ${node.route.prefix} does not match its trie path`;
        }
      }
      if (depth >= this.width) {
        if (node.left !== undefined || node.right !== undefined) {
          return "binary trie has a child below the address width";
        }
        continue;
      }
      if (node.left !== undefined) {
        stack.push({ node: node.left, prefix, depth: depth + 1 });
      }
      if (node.right !== undefined) {
        const bit = 1n << BigInt(this.width - depth - 1);
        stack.push({ node: node.right, prefix: prefix | bit, depth: depth + 1 });
      }
    }
    if (terminals !== this._size) {
      return `binary trie size ${this._size} does not match ${terminals} terminals`;
    }
    return true;
  }
}
