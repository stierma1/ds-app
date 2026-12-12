# Part 38 — Online Dictionary Structures

**Module:** `ds-app/online-dictionaries` · **Source:** `src/online-dictionaries/` · **Status:** done

## Scope

Ordered dictionaries over variable-length string keys whose per-operation cost
is linear in the key length plus logarithmic in the number of keys, with online
insertion and deletion: a balanced tree augmented with longest-common-prefix
information and a string B-tree. Tries (Part 22) cost `O(L)` per operation but
`O(σ)` space per node; these structures give `O(L + log n)` with `O(n)` nodes
and comparison-based ordering.

## Common API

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

export class LcpTree<V = string> implements StringDictionary<V> {
  constructor(options?: StringDictionaryOptions);
  readonly collation: StringCollation;
  readonly characterComparisons: number;
  resetComparisonCounter(): void;
  static deserialize<V = string>(json: unknown, options?: StringDictionaryOptions): LcpTree<V>;
}

export class StringBTree<V = string> implements StringDictionary<V> {
  constructor(options?: StringBTreeOptions);
  readonly collation: StringCollation;
  readonly blockSize: number;
  readonly height: number;
  readonly reads: number;
  readonly writes: number;
  readonly blockTransfers: number;
  readonly transfers: number;      // alias for blockTransfers
  readonly pageStats: { reads: number; writes: number; blockTransfers: number };
  resetCounters(): void;
  resetPageCounters(): void;
  static deserialize<V = string>(json: unknown, options?: StringBTreeOptions): StringBTree<V>;
}
```

Shared members come from
[`OrderedMap`](./00-common-contract.md#ordered-map--ordered-set) with the key
type fixed to `string` and lexicographic order by code unit (or code point).

### Semantics

- Keys are compared lexicographically; the comparator is fixed by `collation`
  and `compare` is exposed for conformance. `codeunit` matches JavaScript's
  native `<`; `codepoint` orders supplementary-plane characters after every BMP
  character. LCP lengths use the selected unit.
- `set(key)` with no value stores the key itself; an explicit `undefined` value
  throws `TypeError`.
- `prefixRange(p)` iterates the keys with prefix `p` in order; the upper bound
  is computed correctly for any prefix, including the empty prefix, the empty
  key, and a code-unit prefix ending in the maximum code unit or a surrogate
  half.
- `longestPrefix(k)` returns the longest stored key that is a prefix of `k`;
  the key itself wins when stored.
- `lcp(a, b)` returns the longest common prefix length of two stored keys in
  `O(log n)` using the augmented tree, not by scanning the strings; a missing
  key throws `RangeError`.
- `at`/`indexOf` are supported through subtree sizes.
- `validate()` checks key order, stored LCP values against direct computation,
  AVL balance, cached sizes and heights, and (for `StringBTree`) agreement
  between the B-tree and its prefix index.
- Serialization emits `{ type, version, collation, entries }`; `StringBTree`
  also emits `blockSize`. Deserialization validates every field and throws
  `TypeError` on malformed input.

## Implementations and complexity

| Operation | `LcpTree` (AVL tree + LCP) | `StringBTree` (Part 14 B-tree + prefix index) |
|-----------|-----------------------------|-----------------------------------------------|
| `get` / `has` | O(L + log n) | O(L + log_B n) comparisons, O(log_B n) transfers |
| `set` / `delete` | O(L + log n) | O(L + log_B n) comparisons, O(log_B n) transfers |
| `predecessor` / `successor` | O(L + log n) | O(L + log_B n) comparisons |
| `at` / `indexOf` | O(log n) | O(log n) |
| `prefixRange` | O(L + log n + T) | O(L + log_B n + T) |
| `longestPrefix` | O(L + log n) typical, O(L² + L log n) worst | same prefix-index bound |
| `lcp` of stored keys | O(log n) | O(log n) |
| Space | O(n) nodes plus key storage | O(n) nodes plus key storage |

Definitions: `n` keys, `L` query key length, `B` block size, `T` total output
length. A plain balanced tree costs `O(L log n)` because every comparison may
scan the whole key; the LCP augmentation ensures each character of the query is
compared a constant number of times per search once both search bounds exist.
`longestPrefix` falls back to a predecessor chain when the candidate prefix is
not itself stored; that chain has at most `L` steps.

### Notes

- **LCP tree:** an AVL tree where each node stores the LCP of its key with its
  in-order predecessor and the minimum gap over its subtree. The LCP of two
  keys is the minimum gap strictly between their ranks, so `lcp` is one
  order-statistic range-minimum query. Rotations recompute only sizes, heights,
  and minima; no new balancing rules are introduced.
- **String B-tree:** the Part 14 B-tree supplies the ordered-map surface and the
  simulated page counters. Every B-tree node is one logical block, and
  `blockSize` is both the maximum node occupancy and the transfer size `B`. A
  companion `LcpTree` answers `longestPrefix`, `prefixRange`, and `lcp`; the
  page counters remain those of the B-tree.
- Both structures use only earlier parts: `core`, Part 14 (`b-trees`), and the
  same collation rules throughout.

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
external.blockTransfers;                         // simulated reads + writes
```

## Conformance checklist

- Passes the ordered-map contract with string keys: insertion, replacement,
  deletion, order statistics, ranges, predecessor/successor, iteration,
  serialization, and iterator invalidation.
- Character comparisons are counted to confirm `O(L + log n)` on long keys
  with long shared prefixes.
- `prefixRange` and `longestPrefix` match a filtered scan, including the empty
  prefix, the empty key, and prefixes ending in a surrogate half.
- `lcp` matches a direct scan for every stored pair and throws on missing keys.
- String B-tree transfer counts are checked against the one-read-per-level
  bound and grow the write counter on mutation.
- `validate()` detects a wrong stored LCP and any B-tree/prefix-index
  divergence.
