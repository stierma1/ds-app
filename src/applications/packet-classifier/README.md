# applications/packet-classifier — multi-dimensional packet classification

A stateful five-tuple packet classification solver. It stores prioritized rules over source and
destination prefixes, source and destination ports, and protocol; `classify(packet)` returns the
highest-priority matching rule (with insertion-order tie breaking), or `undefined` when no rule
matches. Firewalls, ACLs, QoS classifiers, and software switches all use this primitive.

```js
import { Classifier } from 'ds-app/applications/packet-classifier';

const classifier = new Classifier({ structure: 'hypercuts', binth: 8 });
classifier.addRule({
  priority: 10,
  src: '10.0.0.0/8',
  dst: '0.0.0.0/0',
  sport: [0, 65535],
  dport: [80, 80],
  proto: 6,
  action: 'allow',
});
classifier.addRule({
  priority: 1,
  src: '0.0.0.0/0',
  dst: '0.0.0.0/0',
  sport: [0, 65535],
  dport: [0, 65535],
  proto: '*',
  action: 'deny',
});
classifier.build();
classifier.classify({
  src: '10.1.2.3',
  dst: '198.51.100.7',
  sport: 40000,
  dport: 80,
  proto: 6,
}).action; // 'allow'
classifier.validate(); // true
```

## Contract

`Classifier<V = string>` implements `Container<RuleEntry<V>>`:

```ts
interface RuleInput<V> {
  id?: string;                 // generated as rule-<n> when omitted
  priority: number;            // higher wins; ties break to earlier insertion
  src: string;                 // CIDR or "*"
  dst: string;                 // CIDR or "*"
  sport?: number | [number, number] | "*";
  dport?: number | [number, number] | "*";
  proto?: number | "*";        // 0..255 or wildcard
  action: V;
}

interface RuleEntry<V> {
  id: string;
  priority: number;
  src: string;                 // canonical CIDR text
  dst: string;
  sport: readonly [number, number];
  dport: readonly [number, number];
  proto: number | "*";
  action: V;
}

interface Packet {
  src: string;
  dst: string;
  sport: number;               // 0..65535
  dport: number;               // 0..65535
  proto: number;               // 0..255
}
```

| Member | Semantics |
|--------|-----------|
| `addRule(rule)` | Validates, canonicalizes, and installs a rule; returns `this`. An existing `id` replaces the rule while keeping its insertion sequence. |
| `addRules(rules)` | Adds an iterable of rules in order. |
| `deleteRule(id)` / `removeRule` / `delete` / `remove` | Removes a rule by id; returns whether it was present. |
| `classify(packet)` / `lookup` / `match` | Returns the winning `RuleEntry`, or `undefined`. |
| `getRule(id)` / `hasRule(id)` | Exact rule lookup by id. |
| `entries()` / `toArray()` | Snapshot in insertion order; iteration is fail-fast. |
| `size`, `isEmpty`, `clear`, `validate`, `serialize` | Common container surface. |
| `build()` / `rebuild()` | Eagerly builds the selected engine's layout from the canonical rules. |
| `deserialize(json, options?)` | Rebuilds a classifier; a `structure` option reselects the engine for the same rules. |

`family` is `"ipv4"` (32-bit addresses) or `"ipv6"` (128-bit addresses). IPv4/IPv6 parsing and
canonicalization follow the same rules as the IP router module: host bits are cleared, output uses
canonical dotted-decimal or RFC 5952 IPv6 text, and malformed text throws `TypeError`. Invalid
ports, protocols, priorities, or options throw `TypeError` or `RangeError`.

## Engines

`structure` selects the layout. Every engine returns identical results and is differential-tested
against a brute-force five-field linear scan.

| Structure | Lookup | Add/remove | Build/space |
|-----------|--------|------------|-------------|
| `tuple-space` (default) | O(T) expected hash probes + bucket scan | O(variants) expected, incremental | O(total variants) |
| `hierarchical-trie` | O(W^d) node visits worst case | O(d·W) per variant, incremental | O(variant prefix nodes) |
| `set-pruning-trie` | O(d·W), no backtracking | O(1) dirty; lazy rebuild | O(N^d·W) worst |
| `grid-of-tries` | O(W_src·W_dst + candidates) | O(1) dirty; lazy rebuild | O(N·W) |
| `bit-vector` | O(d·log N + d·N/32) word ops | O(1) dirty; lazy rebuild | O(d·N²/32) bits |
| `hicuts` / `hypercuts` | tree depth + ≤`binth` scan | O(1) dirty; lazy rebuild | rule-set dependent |

`N` is the number of rules, `T` the number of distinct prefix-length tuples, `d = 5`, and `W`
the per-field bit widths (`32/32/16/16/8` for IPv4; `128/128/16/16/8` for IPv6). Range fields
are decomposed into at most `2W` aligned dyadic prefixes, and both port fields multiply the
per-rule variant count.

- **Tuple space.** Rules are expanded into dyadic prefixes and grouped by the tuple of five
  prefix lengths. Each tuple owns a `HashMap` keyed by the masked fields. Updates touch only the
  hash buckets for the updated rule; lookups probe every distinct tuple. This is the practical
  choice for frequent rule changes and rule sets with few distinct tuples.
- **Hierarchical trie.** Nested bit tries on the five fields with rules stored at their prefix
  endpoints. A lookup walks the packet path and recurses into the next-field trie at every
  ancestor endpoint, backtracking across dimensions. Updates are local and dynamic.
- **Set-pruning trie.** Copies inherited rule sets into deeper nodes' next-field tries so lookup
  descends to the deepest matching prefix in each field without backtracking. The builder shares
  identical next-tries and orders fields with the fewest distinct prefixes first, which keeps
  realistic rule sets compact while worst-case adversarial nesting remains O(N^d·W).
- **Grid-of-tries.** A source-prefix trie whose nodes own destination tries; each rule is stored
  once. The textbook 2D switch-pointer optimization assumes a single winning rule per node and
  dominance pruning; because this classifier also filters ports and protocol, this implementation
  walks each matching source ancestor's destination path and checks every candidate bucket.
- **Bit vector.** Rules are sorted by precedence and each field's elementary intervals hold
  `BitSet`s of covering rule indices. Lookups intersect five bitsets and take the lowest set bit.
  `IntervalTree` maps coordinates to intervals for 32-bit-or-smaller fields; IPv6 address fields
  use a bigint binary search. Memory grows quadratically in `N`, so this wins for moderate `N`.
- **HiCuts / HyperCuts.** Recursively partition the five-dimensional space into boxes with equal
  cuts, copying rules into every overlapping child until a node holds at most `binth` rules.
  HiCuts cuts one dimension per node; HyperCuts greedily cuts several dimensions within
  `maxChildren`. Leaves scan their rules linearly. Memory and lookup time depend heavily on rule
  overlap.

Static engines (`set-pruning-trie`, `grid-of-tries`, `hicuts`, `hypercuts`, `bit-vector`) mark
the layout dirty on updates and rebuild once before the next lookup or explicit `build()`.
Dynamic engines (`tuple-space`, `hierarchical-trie`) update immediately.

## Options

```js
new Classifier({
  family: 'ipv4',
  structure: 'hypercuts',
  binth: 8,
  maxDepth: 16,
  maxCuts: 6,
  maxChildren: 16,
  spfac: 4,
});
```

`binth` and `maxDepth` are positive integers. `maxCuts` and `maxChildren` are integers ≥ 2.
`spfac` is a positive finite space-factor weight used by the decision-tree cut heuristic
(`score = maxChildSize + totalCopies / spfac`). Options are validated at construction and stored
in serialized payloads.

## Serialization

`serialize()` stores `family`, `structure`, the resolved options, and the rules in insertion order
with canonical fields. Internal trie nodes, tuple tables, bitsets, and decision trees are rebuilt
on `deserialize`. Duplicate rule ids, missing fields, and non-JSON actions are rejected.

## Testing and benchmarks

- `tests/unit/packet-classifier.test.ts` differential-tests all seven engines against a
  brute-force five-field scan on randomized IPv4 and IPv6 rule sets with adds, replacements,
  deletes, priority ties, arbitrary port ranges, validation after every step, serialization round
  trips, engine reselection, generic action values, and invalid input handling.
- `npm run benchmark:packet-classifier` builds a 600-rule IPv4 classifier and replays 20,000
  lookups against every engine, then measures update throughput on the dynamic engines.
