/**
 * WORKSTREAM W9 — Phase 7 — Online Dictionaries
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/online-dictionaries/
 * belong to W9.
 *
 * Module notes
 * ------------
 * Text is mutable here, unlike `suffix`: strings are inserted into a live dictionary. Both pages read
 * the real keys, values, results and counters from the library; their node/page shapes are private,
 * so the drawings are rebuilt from the key set and labelled on the page.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { lcpTree } from "./lcp-tree.ts";
import { stringBTree } from "./string-b-tree.ts";

export const group: StructureGroup = {
  module: "online-dictionaries",
  phase: 7,
  title: "Online Dictionaries",
  blurb:
    "Incremental text dictionaries — LCP trees and string B-trees — that answer prefix and range queries while strings are inserted.",
  owner: "W9",
  structures: [lcpTree, stringBTree],
};
