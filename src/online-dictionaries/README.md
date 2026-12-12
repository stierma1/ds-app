# online-dictionaries — LCP trees and string B-trees

Ordered dictionaries over variable-length string keys whose searches cost
`O(L + log n)` character comparisons for a key of length `L`, instead of the
`O(L log n)` a plain balanced tree pays when every comparison rescans the key.
The module ships:

- `LcpTree` — an AVL tree whose nodes store the LCP with their in-order
  predecessor and the subtree minimum of those gaps, so `lcp` of any two stored
  keys is one order-statistic range-minimum query.
- `StringBTree` — a B-tree over string keys (Part 14) sized by a simulated
  block size `B`, with the transfer counters from the Part 34 vocabulary and a
  companion `LcpTree` for prefix and LCP queries.

Both implement `StringDictionary<V>`, which extends `OrderedMap<string, V>` with
`longestPrefix`, `prefixRange`, and `lcp`.

## Contract

```ts
import type { OrderedMap } from 'ds-app/core';

export type StringCollation = 'codeunit' | 'codepoint';

export interface StringDictionary<V = string> extends OrderedMap<string, V> {
  longestPrefix(key: string): [string, V] | undefined;
  prefixRange(prefix: string): IterableIterator<[string, V]>;
  lcp(a: string, b: string): number;
}

export interface StringDictionaryOptions {
  collation?: StringCollation;   // default 'codeunit'
}

export interface StringBTreeOptions extends StringDictionaryOptions {
  blockSize?: number;            // default 32; maximum entries per node
}

new LcpTree<V>(options?);
new StringBTree<V>(options?);
```

Shared members come from [`OrderedMap`](../../docs/api/00-common-contract.md#ordered-map--ordered-set):
`set`, `get`, `has`, `delete`, `min`, `max`, `predecessor`, `successor`, `at`,
`indexOf`, `range`, `keys`, `values`, `entries`, iteration, `size`, `clear`,
`toArray`, `validate`, and serialization.

`set(key)` with no value stores the key itself, which is convenient for a
`LcpTree<string>` used as an ordered set. Passing an explicit `undefined` value
still throws `TypeError`.

## Semantics

- `collation: 'codeunit'` (the default) compares UTF-16 code units, matching
  JavaScript's native `<`. `collation: 'codepoint'` compares Unicode code
  points, so a supplementary-plane character sorts after every BMP character
  regardless of its surrogate encoding. `L` and LCP lengths are measured in the
  selected units.
- `prefixRange(prefix)` yields every key that starts with `prefix`, in ascending
  order. The empty prefix yields every entry, and a code-unit prefix ending in a
  lone surrogate matches keys that begin with that surrogate.
- `longestPrefix(key)` returns the longest stored key that is a prefix of
  `key`. The key itself wins when it is stored; the empty key is a prefix of
  every non-empty query.
- `lcp(a, b)` returns the longest common prefix length of two stored keys and
  throws `RangeError` when either key is absent. It uses the tree's LCP
  augmentation rather than rescanning the strings.
- `at` and `indexOf` are order-statistic operations backed by cached subtree
  sizes.
- Mutating a dictionary invalidates its live iterators; the next step throws
  `ConcurrentModificationError`.
- Serialization emits `{ type, version, collation, entries }` (plus `blockSize`
  for `StringBTree`). Deserialization validates every field and rejects a
  malformed payload with `TypeError`.

`StringBTree` treats each B-tree node as one simulated block. `blockSize` is
both the maximum number of entries in a node and the transfer block size `B`.
`reads`, `writes`, `blockTransfers` (alias `transfers`), `pageStats`,
`resetCounters`, and `resetPageCounters` report the page traffic of the
underlying B-tree. `height` is its height in edges.

## Implementations and complexity

`n` keys, `L` query key length, `B` block size, `k` reported entries, `T` total
output length.

| Operation | `LcpTree` | `StringBTree` |
|-----------|-----------|----------------|
| `get` / `has` | O(L + log n) comparisons | O(L + log_B n) comparisons, O(log_B n) transfers |
| `set` / `delete` | O(L + log n) comparisons | O(L + log_B n) comparisons, O(log_B n) transfers |
| `predecessor` / `successor` | O(L + log n) | O(L + log_B n) |
| `at` / `indexOf` | O(log n) | O(log n) |
| `prefixRange` | O(L + log n + T) | O(L + log_B n + T) |
| `longestPrefix` | O(L + log n) typical; O(L² + L log n) worst | same prefix-index cost |
| `lcp` of stored keys | O(log n) | O(log n) |
| Space | O(n) nodes plus key storage | O(n) nodes plus key storage |

The LCP tree stores, in every node, the LCP with its in-order predecessor and
the minimum gap over its subtree. The LCP of two keys is the minimum gap
strictly between their ranks, which is the same range-minimum identity suffix
arrays use. AVL rotations only recompute sizes, heights, and minima, so the
augmentation adds no rebalancing cases.

A search skips the prefix already matched by its lower and upper bounds. When
both bounds exist, every key between them shares their common prefix, so each
query character is examined a constant number of times per search. The
`longestPrefix` fallback follows predecessor chains when a prefix candidate is
not itself stored; that path is linear in the common case and at most quadratic
in the worst case.

The string B-tree composes the Part 14 B-tree with the LCP tree rather than
introducing new balancing rules: the B-tree owns the ordered map and page
counters, and the LCP tree answers prefix and LCP queries. Each node is one
logical block, so a search reads one page per level.

## Example

```js
import { LcpTree, StringBTree } from 'ds-app/online-dictionaries';

const dict = new LcpTree();
dict.set('interval', 1).set('internal', 2).set('internet', 3).set('trie', 4);

[...dict.prefixRange('inter')].map(([k]) => k); // ['internal', 'internet', 'interval']
dict.longestPrefix('internetworking');           // ['internet', 3]
dict.lcp('internal', 'internet');                // 6
dict.validate();                                 // true

const external = new StringBTree({ blockSize: 64 });
external.set('alpha', 1).set('alphabet', 2);
external.prefixRange('alpha');                   // [['alpha', 1], ['alphabet', 2]]
external.blockTransfers;                         // simulated page reads + writes
```

## Conformance checklist

- Randomized differential tests compare both structures against a sorted `Map`
  for every ordered-map operation, in both collations.
- `lcp` matches a direct character scan for every stored pair, including equal
  keys and prefix pairs.
- `prefixRange` and `longestPrefix` agree with filtered scans, including the
  empty prefix, the empty key, and prefixes ending in a surrogate half.
- Character comparisons for long keys with long shared prefixes stay within a
  small constant times `L + log n`.
- `StringBTree` transfer counts stay within one read per level and increase the
  write count on mutation.
- `validate()` detects a corrupted stored LCP and any divergence between the
  B-tree and its prefix index.
- Serialization round trips preserve order, values, collation, and block size.
