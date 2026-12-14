/**
 * WORKSTREAM W4 — DEPQs & Prefix Codes
 *
 * Owner: W4 builder (Prefix Codes). This file and every file under
 * demo/src/structures/mwpl-trees/ belong to W4. Do not edit the shell, the
 * registry contract, shared viz, or another workstream's directory.
 *
 * HOW TO ADD A STRUCTURE
 *   1. Create demo/src/structures/mwpl-trees/<structure-id>.ts by copying the shape of
 *      demo/src/structures/lists/array-list.ts.
 *   2. Import it below and add ONE entry to `structures`.
 *   3. Run `npm run typecheck && npm run build` inside demo/.
 *
 * Target for this module: 5 structures. Currently registered: 5.
 *
 * NOTES FOR THIS MODULE
 * Prefix codes are codecs, not Containers: `meta.state` is "plain" for every entry.
 * Shared plumbing (frequency parsing, the code tree rebuilt from `codes()`, the code table,
 * the encode/decode trace and the compression comparison) lives in ./code-shared.ts.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { adaptiveHuffmanCode } from "./adaptive-huffman-code.ts";
import { garsiaWachsCode } from "./garsia-wachs-code.ts";
import { huTuckerCode } from "./hu-tucker-code.ts";
import { huffmanCode } from "./huffman-code.ts";
import { lengthLimitedHuffman } from "./length-limited-huffman.ts";

export const group: StructureGroup = {
  module: "mwpl-trees",
  phase: 3,
  title: "Prefix Codes",
  blurb:
    "Huffman, adaptive Huffman, length-limited Huffman, and Hu–Tucker and Garsia–Wachs optimal alphabetic codes.",
  owner: "W4",
  structures: [huffmanCode, adaptiveHuffmanCode, lengthLimitedHuffman, huTuckerCode, garsiaWachsCode],
};
