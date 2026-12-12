/**
 * StringBTree — a B-tree over strings, one page read per level, with an LCP-aware in-page search.
 *
 * The page shows the ordered keys with adjacent LCPs, the canonical page layout at the tree's own
 * blockSize with fill percentages, the root-to-leaf path of the last probe, and the library's real
 * simulated page-traffic counters.
 */
import { defineStructure } from "../../registry/types.ts";
import type { StringBTree } from "@ds/online-dictionaries/index.ts";
import { btreeMethods, btreeState, createStringBTree, renderBTreePage } from "./shared.ts";

export const stringBTree = defineStructure<StringBTree<string>>({
  meta: {
    id: "string-b-tree",
    name: "StringBTree",
    module: "online-dictionaries",
    phase: 7,
    family: "Block-based string dictionary",
    summary:
      "A B-tree over string keys sized by a simulated block size, with in-page binary search that only inspects characters past the longest matched prefix and a companion LcpTree for prefix and LCP queries.",
    useCases:
      "A string B-tree is what you reach for when the dictionary lives on disk or in a page cache: keys are packed into blocks, each block is read once, and the fan-out keeps the height at O(log_B n) so a lookup costs a handful of block transfers instead of one per tree level. Concretely it is the index behind full-text search engines (a string B-tree or a suffix-array block index), LSM-tree SSTable indexes where each block has a separator key, database indexes on VARCHAR columns, and any embedded key-value store that needs ordered iteration with bounded I/O. The LCP-aware in-page search is the string-specific trick: because neighbouring keys in a page share prefixes, binary search inside the page can start comparing past the prefix inherited from the parent separator, which cuts character comparisons dramatically on long keys. Compared with an LcpTree it trades memory locality and cache behaviour for a taller, pointer-chasing structure; compared with a plain B-tree on strings it keeps the same block layout but avoids rescanning prefixes at every comparison.",
    complexity: [
      { operation: "get / set / delete", bound: "O(L + log n)", note: "character comparisons; O(log_B n) page reads" },
      { operation: "prefixRange", bound: "O(L + log n + k)", note: "one search, then a scan" },
      { operation: "range", bound: "O(log_B n + k)", note: "block transfers dominate" },
      { operation: "longestPrefix", bound: "O(L + log n)", note: "served by the companion LcpTree" },
      { operation: "space", bound: "O(n / B) pages", note: "each page holds up to blockSize keys" },
      { operation: "page transfers", bound: "O(log_B n)", note: "the counters in the State panel are simulated, not timed" },
    ],
    caveats: [
      "Requires blockSize ≥ 2 and page splits redistribute keys; a small block size makes the tree tall and the drawings crowded.",
      "The read/write counters are simulated events, not measured I/O — they count node visits and modified nodes.",
      "Deletion borrows and merges pages, so the fill factors in the drawing can legitimately drop below half only transiently.",
      "Real page boundaries depend on insertion order and are private; the page layout drawn here is a canonical bulk load of the same sorted keys at the same blockSize, and it is labelled as such.",
    ],
    state: "container",
    tags: ["string b-tree", "b-tree", "block", "prefix query", "range query"],
  },
  factory: {
    create: () => createStringBTree(),
    initialState:
      'blockSize 4 and eight keys: "car", "carbon", "care", "cart", "cat", "do", "dog", "door". The canonical layout has two leaves under one root, so a lookup visits two pages; run get("carbon") and watch the page-traffic counters move.',
  },
  methods: btreeMethods,
  visualizer: {
    view: "ordered keys · canonical page layout · probe path · page counters",
    note:
      "Keys, values, height, blockSize, prefix/range results and the read/write counters come from the real StringBTree. The node structure is private and depends on insertion order, so the page layout is REBUILT by bulk-loading the same sorted keys at the tree's own blockSize — a canonical B-tree shape, explicitly not the live node layout. The highlighted probe path is the path through that rebuilt layout.",
    render: (host, tree) => renderBTreePage(host, tree),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (tree) => btreeState(tree),
});
