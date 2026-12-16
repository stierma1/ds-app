# applications/ip-router — longest-prefix routing tables

A stateful IPv4/IPv6 routing solver. It installs CIDR routes, removes them, and answers each
destination with the next hop of the longest installed prefix that covers it. The same lookup
primitive drives forwarding tables, firewalls, software switches, and IP-to-policy maps.

```js
import { RoutingTable } from 'ds-app/applications/ip-router';

const table = new RoutingTable({ family: 'ipv4', structure: 'lc-trie' });
table.insert('10.0.0.0/8', 'hopA');
table.insert('10.1.0.0/16', 'hopB');
table.lookup('10.1.2.3');   // 'hopB'
table.lookup('10.2.0.1');   // 'hopA'
table.lookup('192.0.2.1');  // undefined
table.validate();           // true
```

## Contract

`RoutingTable<V = string>` implements `Container<RouteEntry<V>>`:

```ts
interface RouteEntry<V> {
  prefix: string;    // canonical CIDR text
  address: bigint;   // network address, host bits cleared
  length: number;    // prefix length in bits
  nextHop: V;
}
```

| Member | Semantics |
|--------|-----------|
| `insert(prefix, nextHop)` / `set` | Installs a route, replacing an equal canonical prefix, and returns `this`. |
| `delete(prefix)` / `remove` | Removes exactly that prefix; returns whether it was present. |
| `lookup(address)` | Next hop of the longest match, or `undefined`. |
| `lookupRoute(address)` / `match` | The full matched `RouteEntry`, or `undefined`. |
| `get(prefix)` / `has(prefix)` | Exact-prefix lookup, not a longest-prefix query. |
| `entries()` / `toArray()` | Snapshot sorted by numeric address, then prefix length. |
| `size`, `isEmpty`, `clear`, iteration, `validate`, `serialize` | Common container surface; iterators are fail-fast snapshots. |
| `deserialize(json, options?)` | Rebuilds a table. A `structure` option reselects the engine for the same routes. |
| `rebuild()` | Discards engine state and reinserts the authoritative routes; useful before a benchmark. |

`family` is `"ipv4"` (32 bits) or `"ipv6"` (128 bits). Addresses and prefixes accept standard
textual forms. IPv4 octets with leading zeroes are rejected. IPv6 accepts one `::` run and an
embedded IPv4 tail. Prefix host bits are cleared and the prefix is stored in canonical form, so
`10.1.2.3/8` and `10.0.0.0/8` name the same route. IPv6 output uses the RFC 5952 lower-case form.

Malformed text throws `TypeError`; a prefix length outside the family width throws `RangeError`.
`nextHop` must not be `undefined`, because `undefined` is the absent-lookup sentinel.

## Engines

`structure` selects the lookup engine. All engines return identical results; they are
differential-tested against the binary trie.

| Structure | Lookup | Insert/delete | Space |
|-----------|--------|---------------|-------|
| `binary-trie` (default) | O(W) | O(W) | O(N·W) nodes worst |
| `patricia` | O(W) | O(W) | O(N) radix nodes |
| `multibit` | O(W/k) direct-table accesses | O(2^(k-1) · W/k) worst, O(W/k) for aligned prefixes | O(N·2^k·W/k) slots worst |
| `lc-trie` | O(LC depth), typically 4-5 | O(1) pending, O(N·W) compact rebuild | O(N) compressed nodes |
| `lulea` | O(levels) with O(1) rank/select | O(1) pending, O(N·W) compact rebuild | bitmaps plus occupied children |
| `binary-search` | O(D) hash probes, D ≤ W + 1 | expected O(1) | O(N) entries |

`N` is the number of routes, `W` the address width, `k` the multibit stride, and `D` the number of
installed prefix lengths.

- **Binary trie.** One node per bit and terminal routes on nodes. It is the reference
  implementation and the clearest update path.
- **Patricia.** A path-compressed radix trie over the 0/1 prefix strings, built on the public
  `CompressedTrie`. Single-child chains become one edge.
- **Multibit.** Controlled prefix expansion to the next `stride` boundary. Each node has a direct
  `2^k` table; a prefix that ends between boundaries is stored in all aligned nodes it covers.
  Large strides reduce accesses and increase expansion space.
- **LC-trie.** The binary trie is rebuilt and level-compressed. Unary chains become verified
  `skip` bits, and dense regions become `2^branch` tables with holes falling back to the best
  route on the path. `maxBranch` defaults to 8 and `fillFactor` to 0.5.
- **Lulea.** Fixed strides (default `[16, 8, 8]` for IPv4 and sixteen 8-bit levels for IPv6),
  controlled expansion, and one global `RankSelectBitVector` holding every node's child bitmap.
  A child index is `rank(offset + slot) - rank(offset)`, so no full pointer directory is stored.
- **Binary search on prefix lengths.** One hash table per length, probed longest-first. This is
  the simple, deletion-safe variant of the marker scheme, and the natural fallback for IPv6
  because its cost does not grow with stride width. It scans only installed lengths.

### Update behavior of the compact engines

`lc-trie` and `lulea` are static layouts. `insert` and `delete` update the authoritative route map
and a shadow binary trie in O(W), then mark the layout dirty. The next lookup uses one of two
paths:

- fewer than 32 pending updates: the shadow binary trie answers in O(W), so a small BGP burst does
  not trigger a rebuild per packet;
- 32 or more pending updates: the compact layout is rebuilt once and the pending counter resets.

This keeps correctness immediate while amortizing the O(N·W) rebuild over a batch. A strictly
interleaved write/lookup workload with no batches should select a dynamic engine.

## Options

```ts
new RoutingTable({ family: 'ipv4', structure: 'multibit', stride: 8 });
new RoutingTable({ family: 'ipv4', structure: 'lc-trie', maxBranch: 8, fillFactor: 0.5 });
new RoutingTable({ family: 'ipv4', structure: 'lulea', strides: [16, 8, 8] });
```

`stride` is 1-16. `maxBranch` is 1-16. `fillFactor` is in `(0, 1]`. Lulea strides are each 1-16
and must sum to the address width. Invalid options throw `RangeError` or `TypeError` at
construction.

## Address helpers

The module also exports the parsing and formatting primitives used by the solver:

```ts
parseAddress('2001:db8::1', 'ipv6');       // 0x20010db8000000000000000000000001n
formatAddress(0x0a000001n, 'ipv4');        // '10.0.0.1'
parseCidr('10.1.2.3/8', 'ipv4');           // { prefix: '10.0.0.0/8', address: 167772160n, length: 8 }
maskAddress(value, length, width);
bitAt(address, index, width);
extractBits(address, start, count, width);
prefixToBits(address, length, width);
```

## Serialization

`serialize()` stores `family`, `structure`, the engine options, and the sorted
`[prefix, nextHop]` entries. Internal layouts, bitmaps, shadow tries, and pending updates are
rebuilt on `deserialize`. Duplicate canonical prefixes and non-JSON next hops are rejected.

## Testing and benchmarks

- `tests/unit/ip-router.test.ts` differential-tests all six engines against a brute-force
  longest-prefix scan on randomized IPv4 and IPv6 route sets, including deletes, duplicate
  updates, default routes, prefixes of prefixes, validation after every mutation, serialization
  round trips, engine reselection, invalid inputs, and generic next-hop values.
- `npm run benchmark:ip-router` builds 20,000 IPv4 prefixes and replays 200,000 lookups against
  every engine, then measures dynamic insert/delete throughput. On the reference machine the
  lookup rates range from roughly 0.7M/s (binary trie) to 1.3M/s (LC-trie); the compact engines
  trade a bulk rebuild for fewer pointer-chasing accesses.
