import { HashMap } from "../../hash-tables/index.ts";
import { maskAddress } from "./address.ts";
import type { RouteEntry, RoutingEngine } from "./types.ts";

/**
 * One hash table per prefix length: the "binary search on prefix lengths" family. A lookup probes
 * the destination prefix at each installed length, longest first, and stops at the first hit.
 *
 * Performance
 * - Lookup: expected O(W) hash probes, W = 32 or 128, because a non-matching length still costs
 *   one probe. In practice only installed lengths are scanned, so the cost is O(D) where D is the
 *   number of distinct installed prefix lengths. This implementation intentionally omits the
 *   marker entries needed for a true O(log W) binary search: markers are error-prone under
 *   deletion, while D is at most 129 for IPv6.
 * - Insert/delete: expected O(1), one hash operation and one address mask.
 * - Space: O(N) entries plus one small table per installed length.
 *
 * The design is the natural IPv6 fallback because its cost does not grow with the stride width and
 * it has no expansion blow-up for short or unaligned prefixes.
 */
export class HashPrefixLengthsEngine<V> implements RoutingEngine<V> {
  readonly structure = "binary-search" as const;
  private readonly width: number;
  private readonly byLength: Array<HashMap<bigint, RouteEntry<V>> | undefined>;
  private _size = 0;

  constructor(width: number) {
    this.width = width;
    this.byLength = new Array<HashMap<bigint, RouteEntry<V>> | undefined>(
      width + 1,
    );
  }

  get size(): number {
    return this._size;
  }

  /** Expected O(1): inserts into the table for the route's length. */
  insert(route: RouteEntry<V>): void {
    let table = this.byLength[route.length];
    if (table === undefined) {
      table = new HashMap<bigint, RouteEntry<V>>();
      this.byLength[route.length] = table;
    }
    if (!table.has(route.address)) {
      this._size++;
    }
    table.set(route.address, route);
  }

  /** Expected O(1): removes from the table for the route's length. */
  delete(route: RouteEntry<V>): boolean {
    const table = this.byLength[route.length];
    if (table === undefined || !table.delete(route.address)) {
      return false;
    }
    this._size--;
    if (table.isEmpty()) {
      this.byLength[route.length] = undefined;
    }
    return true;
  }

  /** Expected O(D): probes installed lengths from longest to shortest. */
  lookup(address: bigint): RouteEntry<V> | undefined {
    for (let length = this.width; length >= 0; length--) {
      const table = this.byLength[length];
      if (table === undefined) {
        continue;
      }
      const route = table.get(maskAddress(address, length, this.width));
      if (route !== undefined) {
        return route;
      }
    }
    return undefined;
  }

  /** O(W): drops every length table. */
  clear(): void {
    this.byLength.fill(undefined);
    this._size = 0;
  }

  /** O(N + tables): checks every entry's length, key, and address. */
  validate(): true | string {
    let total = 0;
    for (let length = 0; length < this.byLength.length; length++) {
      const table = this.byLength[length];
      if (table === undefined) {
        continue;
      }
      const tableStatus = table.validate();
      if (tableStatus !== true) {
        return `length ${length}: ${tableStatus}`;
      }
      for (const [key, route] of table) {
        total++;
        if (route.length !== length) {
          return `route ${route.prefix} is in the length-${length} table`;
        }
        if (route.address !== key) {
          return `route ${route.prefix} is keyed by the wrong address`;
        }
        if (maskAddress(route.address, length, this.width) !== route.address) {
          return `route ${route.prefix} has host bits set`;
        }
      }
    }
    if (total !== this._size) {
      return `hash-length size ${this._size} does not match ${total} entries`;
    }
    return true;
  }
}
