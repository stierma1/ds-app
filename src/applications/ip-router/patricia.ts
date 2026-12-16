import { CompressedTrie } from "../../tries/index.ts";
import { addressToBits, prefixToBits } from "./address.ts";
import type { RouteEntry, RoutingEngine } from "./types.ts";

/**
 * Path-compressed (radix/Patricia) routing engine built on the public `CompressedTrie` API.
 *
 * Each route is stored under the 0/1 string of its prefix bits, so the trie already has the
 * longest-prefix primitive: `longestPrefix(fullAddressBits)` returns the longest stored bit string
 * that prefixes the destination.
 *
 * Performance
 * - Lookup: O(W) bit/edge comparisons and one final edge check, independent of N. Chains of
 *   single-child bit nodes are collapsed into one edge, so a lookup touches far fewer nodes than
 *   the binary trie on sparse routing tables.
 * - Insert/delete: O(W), including edge split/merge. Both are dynamic.
 * - Space: O(N) radix nodes rather than O(N·W) binary nodes.
 * - Cost of the string representation: converting to and from 0/1 strings costs O(W) per operation
 *   and stores one character per bit. The compact engines avoid this.
 */
export class PatriciaEngine<V> implements RoutingEngine<V> {
  readonly structure = "patricia" as const;
  private readonly width: number;
  private readonly trie: CompressedTrie<RouteEntry<V>>;

  constructor(width: number) {
    this.width = width;
    this.trie = new CompressedTrie<RouteEntry<V>>({ alphabet: "binary" });
  }

  get size(): number {
    return this.trie.size;
  }

  /** O(L): inserts the canonical bit string for the route prefix. */
  insert(route: RouteEntry<V>): void {
    this.trie.set(this.keyFor(route), route);
  }

  /** O(L): removes the route's bit string, merging compressed edges as needed. */
  delete(route: RouteEntry<V>): boolean {
    return this.trie.delete(this.keyFor(route));
  }

  /** O(W): longestPrefix over the destination's full-bit string. */
  lookup(address: bigint): RouteEntry<V> | undefined {
    const match = this.trie.longestPrefix(addressToBits(address, this.width));
    return match?.[1];
  }

  /** O(n): rebuilds the root node. */
  clear(): void {
    this.trie.clear();
  }

  /** O(n·W): delegates structural checks and verifies every stored key matches its route. */
  validate(): true | string {
    const trieStatus = this.trie.validate();
    if (trieStatus !== true) {
      return trieStatus;
    }
    for (const [key, route] of this.trie) {
      if (key.length !== route.length) {
        return `key length ${key.length} does not match route ${route.prefix}`;
      }
      if (key !== prefixToBits(route.address, route.length, this.width)) {
        return `key for route ${route.prefix} does not match its address`;
      }
    }
    return true;
  }

  private keyFor(route: RouteEntry<V>): string {
    return prefixToBits(route.address, route.length, this.width);
  }
}
