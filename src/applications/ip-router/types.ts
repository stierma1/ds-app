/**
 * Address family understood by the routing table. The family fixes the address width used by every
 * lookup engine: 32 bits for IPv4 and 128 bits for IPv6.
 */
export type IpFamily = "ipv4" | "ipv6";

/**
 * Lookup engine selected by {@link RoutingTable}. The engines have the same observable routing
 * behavior and differ only in how many memory accesses a lookup needs and how much space they use.
 */
export type RoutingStructure =
  | "binary-trie"
  | "patricia"
  | "multibit"
  | "lc-trie"
  | "lulea"
  | "binary-search";

/** Default engine when `RoutingTable` is constructed without a `structure` option. */
export const DEFAULT_STRUCTURE: RoutingStructure = "binary-trie";

/** One installed route, in canonical form. */
export interface RouteEntry<V> {
  /** Canonical CIDR string, for example `"10.0.0.0/8"` or `"2001:db8::/32"`. */
  readonly prefix: string;
  /** Network address with every host bit cleared, as an unsigned integer. */
  readonly address: bigint;
  /** Prefix length in bits, between 0 and the address width. */
  readonly length: number;
  /** Value returned for a packet whose destination has this prefix as its longest match. */
  readonly nextHop: V;
}

/**
 * Internal contract implemented by every lookup engine. The table owns the authoritative route map
 * and feeds engines route entries; an engine only answers longest-prefix queries.
 *
 * Implementations must return the exact route object that was inserted for the winning prefix so
 * the table can expose its canonical prefix and next hop without a second lookup.
 */
export interface RoutingEngine<V> {
  readonly structure: RoutingStructure;
  /** Number of distinct prefixes held by the engine. */
  readonly size: number;
  /** Inserts or replaces one route in O(engine-specific update cost). */
  insert(route: RouteEntry<V>): void;
  /** Removes one route and returns whether it was present. */
  delete(route: RouteEntry<V>): boolean;
  /** Returns the longest stored prefix that covers `address`, or `undefined`. */
  lookup(address: bigint): RouteEntry<V> | undefined;
  /** Removes every route in O(engine-specific clear cost). */
  clear(): void;
  /** Checks the engine's internal invariants in O(engine-specific validate cost). */
  validate(): true | string;
}

/**
 * Engine that is rebuilt from scratch from the authoritative route map after updates. The static
 * compact structures (LC-trie and Lulea) use this hook because their layout is built in bulk.
 */
export interface RebuildableRoutingEngine<V> extends RoutingEngine<V> {
  rebuild(routes: Iterable<RouteEntry<V>>): void;
}

/** Construction options for {@link RoutingTable}. */
export interface RoutingTableOptions {
  /** Address family; defaults to `"ipv4"`. */
  family?: IpFamily;
  /** Lookup engine; defaults to `"binary-trie"`. */
  structure?: RoutingStructure;
  /** Multibit stride in bits, 1-16. Defaults to 8. Ignored by other engines. */
  stride?: number;
  /**
   * Lulea level strides. Their sum must equal the address width. Defaults to `[16, 8, 8]` for IPv4
   * and sixteen 8-bit levels for IPv6.
   */
  strides?: readonly number[];
  /** Maximum LC-trie branch width, 1-16. Defaults to 8. Ignored by other engines. */
  maxBranch?: number;
  /**
   * Minimum fraction of a candidate LC-trie branch table that must be occupied. Defaults to 0.5.
   * Ignored by other engines.
   */
  fillFactor?: number;
}

/** Options accepted when deserializing a table. They may override the serialized engine choice. */
export interface RoutingTableDeserializeOptions extends RoutingTableOptions {}
