# online-dictionaries — LCP trees and string B-trees

Ordered dictionaries over variable-length string keys whose searches cost
`O(L + log n)` character comparisons for a key of length `L`, instead of the
`O(L log n)` a plain balanced tree pays when every comparison rescans the key.
The module ships:

- `LcpTree` — an AVL tree whose nodes store the LCP with their in-order
  predecessor and the subtree minimum of those gaps, so `lcp` of any two stored
  keys is one order-statistic range-minimum query.
- `StringBTree` — an LCP-augmented B-tree over string keys sized by a
  simulated block size `B`, with the transfer counters from the Part 34
  vocabulary and a companion `LcpTree` for prefix and LCP queries.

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
`resetCounters`, and `resetPageCounters` report its page traffic: `reads`
counts node visits and `writes` counts the distinct nodes a mutation creates or
modifies (including ancestors whose cached counts change). Prefix and LCP
queries go to the companion index and read no pages. `height` is the B-tree
height in edges.

## Implementations and complexity

`n` keys, `L` query key length, `B` block size, `k` reported entries, `T` total
output length.

| Operation | `LcpTree` | `StringBTree` |
|-----------|-----------|----------------|
| `get` / `has` | O(L + log n) comparisons | O(L + log n) comparisons, O(log_B n) transfers |
| `set` / `delete` | O(L + log n) comparisons | O(L + log n) comparisons, O(log_B n) transfers |
| `predecessor` / `successor` | O(L + log n) | O(L + log n) comparisons, O(log_B n) transfers |
| `at` | O(log n) | O(B log_B n) time, O(log_B n) transfers |
| `indexOf` | O(L + log n) | O(L + log n) comparisons, O(log_B n) transfers |
| `prefixRange` | O(L + log n + T) | O(L + log n + T) via the prefix index, no transfers |
| `longestPrefix` | O(L + log n) typical; O(L² + L log n) worst | same prefix-index cost, no transfers |
| `lcp` of stored keys | O(L + log n) | O(L + log n) via the prefix index, no transfers |
| Space | O(n) nodes plus key storage | O(n/B) blocks plus the O(n)-node prefix index and key storage |

The LCP tree stores, in every node, the LCP with its in-order predecessor and
the minimum gap over its subtree. The LCP of two keys is the minimum gap
strictly between their ranks, which is the same range-minimum identity suffix
arrays use. AVL rotations only recompute sizes, heights, and minima, so the
augmentation adds no rebalancing cases.

A search keeps its lower and upper bounds with their exact LCPs against the
query. The LCP of the current node with either bound is a subtree minimum (the
left subtree plus the node for the lower bound, the right subtree plus the
bound for the upper one), so comparing it with the larger of the two query
LCPs decides the node without reading characters unless they tie; a tie
resumes the character comparison at the matched length. The matched length
never decreases, so a search reads `O(L + depth)` characters. Skipping only
`min(lcp(lo), lcp(hi))` would rescan a long shared prefix at every level when
one bound shares nothing with the query. The
`longestPrefix` fallback follows predecessor chains when a prefix candidate is
not itself stored; that path is linear in the common case and at most quadratic
in the worst case.

The string B-tree stores the same augmentation per entry (LCP with the in-order
predecessor) and per node (subtree minimum). Its in-node binary search computes
the LCP of a probe with either bound as a minimum over the node's gaps and child
minima, so lookups cost `O(L + log n)` character comparisons and one page read
per level. Splits, merges, and borrows move gaps with their keys because the
in-order sequence does not change. The companion LCP tree answers prefix and
LCP queries.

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
[...external.prefixRange('alpha')];              // [['alpha', 1], ['alphabet', 2]]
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
