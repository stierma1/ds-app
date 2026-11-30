/**
 * WORKSTREAM W6 — B-Trees, Tries & Suffix Indexes
 *
 * Owner: W6 builder (Tries). This file and every file under
 * demo/src/structures/tries/ belong to W6.
 *
 * Module notes
 * ------------
 * The five `Trie<V>` implementations share set/get/has/delete/keys(prefix)/values(prefix)/
 * entries(prefix)/longestPrefix/startsWith, so their descriptors live once in `shared.ts`.
 * `serialize()` carries only `{type, version, options, entries}` — no nodes — so each adapter
 * draws the real nodes by reading the implementation's private `root` (or `base`/`check` for the
 * double array) defensively, and falls back to an honest content-only table when that fails.
 *
 * `AhoCorasick` is NOT a Trie: it has add/build/search and no key/value lookups. Its visualizer
 * draws the automaton with dashed failure links plus match highlighting on the searched text.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { ahoCorasick } from "./aho-corasick.ts";
import { compressedTrie } from "./compressed-trie.ts";
import { doubleArrayTrie } from "./double-array-trie.ts";
import { patriciaTrie } from "./patricia-trie.ts";
import { standardTrie } from "./standard-trie.ts";
import { ternarySearchTrie } from "./ternary-search-trie.ts";

export const group: StructureGroup = {
  module: "tries",
  phase: 5,
  title: "Tries",
  blurb:
    "Standard, compressed, Patricia, ternary-search and double-array tries, plus Aho–Corasick multi-pattern search.",
  owner: "W6",
  structures: [
    standardTrie,
    compressedTrie,
    patriciaTrie,
    ternarySearchTrie,
    doubleArrayTrie,
    ahoCorasick,
  ],
};
