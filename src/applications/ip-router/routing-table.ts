import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import {
  assertIpFamily,
  maskAddress,
  parseAddress,
  parseCidr,
  widthForFamily,
} from "./address.ts";
import { BinaryTrieEngine } from "./binary-trie.ts";
import { HashPrefixLengthsEngine } from "./hash-lengths.ts";
import { LcTrieEngine } from "./lc-trie.ts";
import { LuleaEngine } from "./lulea.ts";
import { MultibitEngine } from "./multibit.ts";
import { PatriciaEngine } from "./patricia.ts";
import {
  DEFAULT_STRUCTURE,
  type IpFamily,
  type RouteEntry,
  type RoutingEngine,
  type RoutingStructure,
  type RoutingTableDeserializeOptions,
  type RoutingTableOptions,
} from "./types.ts";

const STRUCTURES: readonly RoutingStructure[] = [
  "binary-trie",
  "patricia",
  "multibit",
  "lc-trie",
  "lulea",
  "binary-search",
];

/** O(1): validates an engine name and narrows its type. */
export function assertRoutingStructure(
  value: unknown,
): asserts value is RoutingStructure {
  if (!STRUCTURES.includes(value as RoutingStructure)) {
    throw new TypeError(
      `structure must be one of ${STRUCTURES.join(", ")}`,
    );
  }
}

/**
 * A stateful IP routing solver: one next-hop decision per destination address, selected by the
 * longest installed CIDR prefix.
 *
 * The table owns the authoritative route map. Every engine answers the same query and is
 * differential-tested against the binary trie; the engine choice only changes the lookup shape.
 *
 * Performance summary (`N` routes, `W` address bits):
 *
 * | Structure | Lookup | Insert/delete | Space |
 * |-----------|--------|---------------|-------|
 * | `binary-trie` | O(W) | O(W) | O(N·W) nodes worst |
 * | `patricia` | O(W) | O(W) | O(N) radix nodes |
 * | `multibit` (stride k) | O(W/k) | O(2^(k-1) · W/k) worst | O(N·2^k·W/k) entries worst |
 * | `lc-trie` | O(LC depth), typically 4-5 | O(N·W) lazy rebuild | O(N) compressed nodes |
 * | `lulea` | O(levels) with O(1) rank/select | O(N·W) lazy rebuild | bitmaps + occupied children |
 * | `binary-search` | O(D) hash probes, D ≤ W + 1 | O(1) expected | O(N) entries |
 *
 * Static compact engines (`lc-trie`, `lulea`) apply every update immediately and serve small
 * pending batches (fewer than 32 updates) from a shadow binary trie. At 32 pending updates the next
 * lookup rebuilds the compact layout once, amortizing the rebuild across the batch. A strictly
 * interleaved insert/lookup workload should use the dynamic engines.
 *
 * The canonical route map makes iteration, serialization, and validation independent of the
 * engine. `lookup` returns the next hop; `lookupRoute` also returns the matched canonical prefix.
 */
export class RoutingTable<V = string> extends ContainerBase<RouteEntry<V>> {
  /** Address family fixed at construction. */
  readonly family: IpFamily;
  /** Lookup engine selected at construction. */
  readonly structure: RoutingStructure;
  /** Address width: 32 for IPv4, 128 for IPv6. */
  readonly width: number;

  private readonly engine: RoutingEngine<V>;
  private readonly routes = new Map<string, RouteEntry<V>>();
  private readonly serializedOptions: Record<string, unknown>;

  constructor(options: RoutingTableOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("RoutingTable options must be an object");
    }
    this.family = options.family ?? "ipv4";
    assertIpFamily(this.family);
    this.width = widthForFamily(this.family);
    this.structure = options.structure ?? DEFAULT_STRUCTURE;
    assertRoutingStructure(this.structure);

    const stride = options.stride ?? 8;
    const maxBranch = options.maxBranch ?? 8;
    const fillFactor = options.fillFactor ?? 0.5;
    const strides =
      options.strides ??
      (this.family === "ipv4" ? [16, 8, 8] : new Array<number>(16).fill(8));
    this.serializedOptions = {
      stride,
      maxBranch,
      fillFactor,
      strides: [...strides],
    };

    switch (this.structure) {
      case "binary-trie":
        this.engine = new BinaryTrieEngine<V>(this.width);
        break;
      case "patricia":
        this.engine = new PatriciaEngine<V>(this.width);
        break;
      case "multibit":
        this.engine = new MultibitEngine<V>(this.width, stride);
        break;
      case "lc-trie":
        this.engine = new LcTrieEngine<V>(this.width, maxBranch, fillFactor);
        break;
      case "lulea":
        this.engine = new LuleaEngine<V>(this.width, strides);
        break;
      case "binary-search":
        this.engine = new HashPrefixLengthsEngine<V>(this.width);
        break;
      default:
        throw new TypeError(`unknown routing structure ${String(this.structure)}`);
    }
  }

  /** O(engine insert): installs or replaces the route for `prefix`. */
  insert(prefix: string, nextHop: V): this {
    assertDefined(nextHop, "nextHop");
    const parsed = parseCidr(prefix, this.family);
    const route: RouteEntry<V> = {
      prefix: parsed.prefix,
      address: parsed.address,
      length: parsed.length,
      nextHop,
    };
    const existing = this.routes.get(route.prefix);
    if (existing === undefined) {
      this.routes.set(route.prefix, route);
      this.engine.insert(route);
      this._size++;
    } else {
      this.routes.set(route.prefix, route);
      this.engine.insert(route);
    }
    this.touch();
    return this;
  }

  /** Alias for `insert`. */
  set(prefix: string, nextHop: V): this {
    return this.insert(prefix, nextHop);
  }

  /** O(engine delete): removes exactly `prefix`; returns whether it was installed. */
  delete(prefix: string): boolean {
    const parsed = parseCidr(prefix, this.family);
    const route = this.routes.get(parsed.prefix);
    if (route === undefined) {
      return false;
    }
    this.routes.delete(parsed.prefix);
    this.engine.delete(route);
    this._size--;
    this.touch();
    return true;
  }

  /** Alias for `delete`. */
  remove(prefix: string): boolean {
    return this.delete(prefix);
  }

  /** O(engine lookup): next hop for the longest prefix covering `address`. */
  lookup(address: string): V | undefined {
    return this.lookupRoute(address)?.nextHop;
  }

  /** Alias for `lookupRoute`, returning the matched prefix and next hop. */
  match(address: string): RouteEntry<V> | undefined {
    return this.lookupRoute(address);
  }

  /** O(engine lookup): the canonical route entry for the longest match. */
  lookupRoute(address: string): RouteEntry<V> | undefined {
    const parsed = parseAddress(address, this.family);
    return this.engine.lookup(parsed);
  }

  /** Expected O(1): exact route lookup by prefix, not a longest-prefix query. */
  get(prefix: string): V | undefined {
    return this.routes.get(parseCidr(prefix, this.family).prefix)?.nextHop;
  }

  /** Expected O(1): whether this exact prefix is installed. */
  has(prefix: string): boolean {
    return this.routes.has(parseCidr(prefix, this.family).prefix);
  }

  /** O(n log n): routes sorted by numeric address, then prefix length. */
  entries(): IterableIterator<RouteEntry<V>> {
    return this.snapshotIterator(this.sortedRoutes());
  }

  /** Same as `entries()`. */
  override [Symbol.iterator](): IterableIterator<RouteEntry<V>> {
    return this.entries();
  }

  /** O(n log n): snapshot of the canonical route list. */
  override toArray(): RouteEntry<V>[] {
    return this.sortedRoutes();
  }

  /** O(1) for dynamic engines; static engines rebuild once on the next lookup. */
  override clear(): void {
    this.routes.clear();
    this.engine.clear();
    this._size = 0;
    this.touch();
  }

  /**
   * O(W) per route: discards engine state and rebuilds it from the authoritative map. Useful
   * before a benchmark or after a batch of updates to the static engines.
   */
  rebuild(): this {
    this.engine.clear();
    for (const route of this.routes.values()) {
      this.engine.insert(route);
    }
    return this;
  }

  /**
   * O(n + n·engine check): verifies canonical keys, masked addresses, route counts, and the
   * engine's own invariants. Pending static rebuilds validate their route map and defer the
   * layout check to the next lookup.
   */
  override validate(): true | string {
    if (this._size !== this.routes.size) {
      return `size ${this._size} does not match ${this.routes.size} routes`;
    }
    for (const [key, route] of this.routes) {
      if (key !== route.prefix) {
        return `route key ${key} does not match prefix ${route.prefix}`;
      }
      if (route.length < 0 || route.length > this.width) {
        return `route ${route.prefix} has an invalid length`;
      }
      if (maskAddress(route.address, route.length, this.width) !== route.address) {
        return `route ${route.prefix} has host bits set`;
      }
      if (route.nextHop === undefined) {
        return `route ${route.prefix} has an undefined next hop`;
      }
    }
    if (this.engine.size !== this.routes.size) {
      return `engine size ${this.engine.size} does not match ${this.routes.size}`;
    }
    return this.engine.validate();
  }

  /** O(n): serializes family, engine, engine options, and sorted canonical entries. */
  override serialize(): string {
    const entries: Array<[string, V]> = [];
    for (const route of this.sortedRoutes()) {
      if (route.nextHop === undefined) {
        throw new TypeError(`route ${route.prefix} has an undefined next hop`);
      }
      entries.push([route.prefix, route.nextHop]);
    }
    return serializeRecord("RoutingTable", {
      family: this.family,
      structure: this.structure,
      options: this.serializedOptions,
      entries,
    });
  }

  /**
   * O(n · engine insert): rebuilds a table from `serialize()`. The serialized family is
   * authoritative; an explicit `family` option must match it. A `structure` override reselects the
   * engine for the same routes, which is how callers compare engines on one table.
   */
  static deserialize<V = string>(
    json: unknown,
    options: RoutingTableDeserializeOptions = {},
  ): RoutingTable<V> {
    const record = parseSerialized(json, "RoutingTable");
    const family = readString(record, "family");
    assertIpFamily(family);
    const structure = readString(record, "structure");
    assertRoutingStructure(structure);
    if (options.family !== undefined && options.family !== family) {
      throw new TypeError("serialized family does not match the requested family");
    }
    const rawOptions = readObject(record.options, "options");
    const merged: RoutingTableOptions = {
      family,
      structure: options.structure ?? structure,
      stride:
        options.stride ??
        optionalNumber(rawOptions, "stride") ??
        undefined,
      maxBranch:
        options.maxBranch ??
        optionalNumber(rawOptions, "maxBranch") ??
        undefined,
      fillFactor:
        options.fillFactor ??
        optionalNumber(rawOptions, "fillFactor") ??
        undefined,
      strides: options.strides ?? optionalStrides(rawOptions),
    };
    const table = new RoutingTable<V>(merged);
    const entries = readArray(record, "entries");
    const seen = new Set<string>();
    for (let index = 0; index < entries.length; index++) {
      const entry = entries[index];
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [prefix, nextHop] pair`);
      }
      const prefix = entry[0];
      if (typeof prefix !== "string") {
        throw new TypeError(`entries[${index}][0] must be a string prefix`);
      }
      const nextHop = readValue<V>(entry[1], `entries[${index}][1]`);
      const canonical = parseCidr(prefix, family).prefix;
      if (seen.has(canonical)) {
        throw new TypeError(`serialized entries contain duplicate prefix ${canonical}`);
      }
      seen.add(canonical);
      table.insert(prefix, nextHop);
    }
    if (table.validate() !== true) {
      throw new TypeError(`Invalid RoutingTable payload: ${table.validate()}`);
    }
    return table;
  }

  private sortedRoutes(): RouteEntry<V>[] {
    return [...this.routes.values()].sort((left, right) => {
      if (left.address < right.address) {
        return -1;
      }
      if (left.address > right.address) {
        return 1;
      }
      if (left.length !== right.length) {
        return left.length - right.length;
      }
      return left.prefix < right.prefix ? -1 : left.prefix > right.prefix ? 1 : 0;
    });
  }
}

function optionalNumber(
  record: Record<string, unknown>,
  key: string,
): number | undefined {
  if (record[key] === undefined) {
    return undefined;
  }
  return readNumber(record, key);
}

function optionalStrides(
  record: Record<string, unknown>,
): number[] | undefined {
  if (record.strides === undefined) {
    return undefined;
  }
  const raw = readArray(record, "strides");
  return raw.map((value, index) => {
    if (typeof value !== "number" || !Number.isInteger(value)) {
      throw new TypeError(`options.strides[${index}] must be an integer`);
    }
    return value;
  });
}
