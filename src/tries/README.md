# tries — string dictionaries and multi-pattern search

String-keyed dictionaries and multi-pattern indexes from Part 22. This module
ships `StandardTrie`, `CompressedTrie`, `PatriciaTrie`, `TernarySearchTrie`,
`DoubleArrayTrie`, and `AhoCorasick`.

## Contract

`StandardTrie<V>`, `CompressedTrie<V>`, `PatriciaTrie<V>`,
`TernarySearchTrie<V>`, and `DoubleArrayTrie<V>` implement
[`Trie<V>`](../../docs/api/22-tries.md), which extends the common
`Container<[string, V]>` contract:

- `set/get/has/delete`; `set` returns `this`, `delete` returns whether a key was
  removed.
- `keys(prefix?)`, `values(prefix?)`, and `entries(prefix?)` yield matching
  entries in lexicographic key order. The default prefix is the empty string.
- `longestPrefix(key)` returns the longest stored key that is a prefix of `key`
  together with its value, or `undefined`.
- `startsWith(prefix)` tests for at least one matching key without materializing
  the matches.
- `size`, `isEmpty`, `clear`, `toArray`, iteration, `validate`, and `serialize`;
  `Trie.deserialize(json, options?)` rebuilds the same implementation.

`AhoCorasick<V>` implements `MultiPatternIndex<V>` and the common container
surface over `[pattern, value]` pairs: `add(pattern, value)`, `build()`, and
`search(text)`. A search reports `{ start, end, value }` with an exclusive
`end`, includes overlapping matches, and sorts by start position, then pattern
length, then insertion order. Calling `search` before `build`, or after adding a
new pattern, throws `UnsupportedError`.

All constructors accept the same options:

```ts
new StandardTrie({ alphabet: "unicode", caseSensitive: true });
new AhoCorasick({ caseSensitive: false });
```

`alphabet` is `binary` (only `0`/`1`), `ascii` (code units at most `0x7f`), or
`unicode` (the default). With `caseSensitive: false`, keys and Aho-Corasick
patterns/text are folded one Unicode code point at a time with `toLowerCase()`,
keeping the UTF-16 length stable. A code point whose lowercase form changes
length (such as `"İ"`) is left unchanged; supplementary-plane letters fold
normally. Every trie and Aho-Corasick use the same rule, so keys and match
offsets agree. Folding is not context sensitive, so a Greek capital sigma always
becomes `σ` and a folded prefix remains a prefix of a folded key. The empty
string is always a valid key or pattern.

## Implementations

| Implementation | Representation |
|----------------|----------------|
| `StandardTrie` | One node per code unit, `Map` transitions per node. |
| `CompressedTrie` | Radix tree: maximal single-child chains become edge labels; edges are keyed by their first code unit. |
| `PatriciaTrie` | Binary radix tree over a sentinel-terminated 17-bit encoding of each code unit; leaves store full keys, internal nodes store only the first differing bit. |
| `TernarySearchTrie` | Left/equal/right child per character: a BST over the character at each position, with the equal child advancing to the next position. |
| `DoubleArrayTrie` | `base`/`check` integer arrays over a compacted alphabet of the distinct code units inserted; conflicting child blocks are relocated and deleted states return to a free list. |
| `AhoCorasick` | Trie of patterns plus breadth-first failure and output links. |

## Complexity

`L` is the key length in code units, `k` the number of reported entries, `σ`
the alphabet size (compact distinct symbols for the double-array trie), and `n`
the number of stored keys.

| Operation | Standard | Compressed | Patricia | Ternary | Double array |
|-----------|----------|------------|----------|---------|--------------|
| `get` / `has` | O(L) | O(L) | O(L) | O(L log σ) avg, O(L·σ) worst | O(L) |
| `set` | O(L) | O(L) | O(L) | O(L log σ) avg, O(L·σ) worst | O(L + σ) amortized |
| `delete` | O(L) | O(L) | O(L) | O(L log σ) avg, O(L·σ) worst | O(L + σ) amortized |
| `keys(prefix)` | O(L + k) | O(L + k) | O(n log n) | O(L log σ + k) avg | O(L + k) |
| `longestPrefix` | O(L) | O(L) | O(L²) | O(L log σ) avg | O(L) |
| `startsWith` | O(L) | O(L) | O(L) | O(L log σ) avg | O(L) |
| Space | O(total characters · σ) worst | O(nodes) | O(nodes) | O(nodes) | O(states + transitions) |

The Patricia trie stores only branching bits and leaves, which makes lookups
short and memory compact, but it does not order keys lexicographically; prefix
enumeration filters all leaves. The double-array trie relocates a node's child
block when a new child collides with an occupied slot, so insertion and deletion
are amortized rather than strict worst-case bounds.

Aho-Corasick uses `m` for total pattern length and `t` for the text length:

| Operation | Bound |
|-----------|-------|
| `add` | O(pattern length) |
| `build` | O(m) with `Map` transitions (plus output-link setup) |
| `search` | O(t + matches) |
| Space | O(m) |

## Invariants

1. Every trie stores canonical keys: case-folded and alphabet-checked.
2. Entries iterate in lexicographic code-unit order, which matches the default
   string comparator and `String.prototype` relational operators.
3. `StandardTrie` and `CompressedTrie` prune non-terminal leaves after deletion.
   A non-root compressed node with no value and exactly one child is redundant
   and must have been merged into that child.
4. `PatriciaTrie` internal nodes have two children, split bits strictly increase
   down every path, and the first leaf below each child carries the expected
   `0`/`1` bit at the parent's split bit. Every leaf stores a unique full key; no
   second encoded copy of the key is kept.
5. `TernarySearchTrie` obeys the per-position BST ordering: left characters are
   smaller and right characters are larger than the node character. Each
   character is one code unit.
6. `DoubleArrayTrie` uses `check[base[state] + symbol] = state` for every
   transition, every used state is reachable exactly once from the root, symbols
   are unique, and terminal states alone carry values.
7. Aho-Corasick failure links point to the longest proper suffix state; output
   links skip to the nearest failure ancestor that terminates a pattern. Node
   depths and insertion order records match the trie.
8. `serialize()` stores entries and normalization options only. Internal layouts,
   failure links, free lists, and bit encodings are rebuilt on deserialization.

`validate()` returns the first violation as a string and never mutates. The test
suite calls it after every randomized mutation.

## Example

```js
import {
  AhoCorasick,
  CompressedTrie,
  DoubleArrayTrie,
  PatriciaTrie,
  StandardTrie,
  TernarySearchTrie,
} from 'ds-app/tries';

const trie = new StandardTrie();
trie.set('car', 1).set('cart', 2).set('cat', 3);

trie.get('cart');               // 2
[...trie.keys('car')];          // ['car', 'cart']
trie.longestPrefix('cartoon');  // ['cart', 2]
trie.startsWith('ca');          // true
trie.validate();                // true

const ac = new AhoCorasick();
ac.add('he', 'he').add('she', 'she').add('hers', 'hers');
ac.build();
ac.search('ushers');
// [
//   { start: 1, end: 4, value: 'she' },
//   { start: 2, end: 4, value: 'he' },
//   { start: 2, end: 6, value: 'hers' },
// ]
```

## Testing and benchmarks

- `tests/unit/tries.test.ts` drives all five dictionaries through the same
  randomized differential suite against a `Map`, plus randomized
  `longestPrefix`/`startsWith` checks against a linear scan. The randomized
  suite runs on the mixed Unicode alphabet and on single-character, binary, and
  ASCII alphabets with the matching alphabet option. It covers empty strings,
  shared prefixes, Unicode keys, case folding, alphabet restrictions,
  pruning on deletion, serialization round trips and malformed payloads, live
  iterator invalidation, and deliberate structural corruption. Aho-Corasick is
  checked against a brute-force multi-pattern scan on randomized inputs,
  including overlapping and empty patterns, rebuilding after `add`, case
  folding, alphabet restrictions, serialization with duplicate patterns, and
  corrupted failure links.
- `npm run benchmark:phase5-tries` compares insertion, hit and miss lookup,
  prefix enumeration, `longestPrefix`, deletion, and approximate heap growth on
  20,000 random keys. It also compares Aho-Corasick against a brute-force scan
  over 2,000 patterns and a 60,000-character text.
