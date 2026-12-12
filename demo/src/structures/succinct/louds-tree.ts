/**
 * PHASE 7 — LoudsTree adapter (id `louds-tree`).
 *
 * Reads the real `_bits` LOUDS sequence and shows both halves of the idea at
 * once: the bit string (degree(v) one bits then one zero per node, in level
 * order) and the ordinal tree it encodes, reconstructed from the library's own
 * `toParentArray()`. Selecting a node highlights exactly its segment, which is
 * how degree is derived — count the ones before the terminating zero.
 */
import { LoudsTree } from "@ds/succinct/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { createQueryMemory } from "../interval-trees/shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells } from "../interval-trees/one-d.ts";
import { bitsOf, renderBitStrip, renderSuccinctTree } from "./shared.ts";

interface Focus {
  node: number;
  note: string;
}

const focus = createQueryMemory<Focus>();

const PARENTS = [-1, 0, 0, 0, 1, 1, 2, 5];

/** Node segment boundaries in the real LOUDS sequence. */
function segments(tree: LoudsTree): Array<{ start: number; end: number; degree: number }> {
  const result: Array<{ start: number; end: number; degree: number }> = [];
  let cursor = 0;
  for (let node = 0; node < tree.size; node++) {
    const degree = tree.degree(node);
    result.push({ start: cursor, end: cursor + degree, degree });
    cursor += degree + 1;
  }
  return result;
}

function paint(host: HTMLElement, tree: LoudsTree): void {
  host.replaceChildren();
  const bits = bitsOf(tree);
  const parents = tree.toParentArray();
  const current = focus.recall(tree);
  const selected = current?.node ?? 0;
  const spans = segments(tree);
  const span = spans[selected] ?? { start: 0, end: 0, degree: 0 };

  const stripHost = document.createElement("div");
  host.append(stripHost);
  renderBitStrip(stripHost, bits, {
    perRow: 24,
    caption: `LOUDS · ${bits.length} bits for ${tree.size} nodes (2n−1): one bit per edge plus one terminating zero per node · node ${selected}'s segment is hot: ${"1".repeat(span.degree)}0 → degree ${span.degree}`,
    tone: (index) =>
      index >= span.start && index <= span.end ? "hot" : index < span.start ? "dim" : "normal",
  });

  const treeHost = document.createElement("div");
  host.append(treeHost);
  renderSuccinctTree(treeHost, parents, {
    caption: `decoded tree · handles are level order · node ${selected} is hot; its children are the ${span.degree} node${span.degree === 1 ? "" : "s"} starting at firstChild(${selected})`,
    subOf: (node) => `d${tree.depth(node)}`,
    toneOf: (node) => (node === selected ? "hot" : "normal"),
  });

  const rows: CellRowSpec[] = [];
  for (let node = 0; node < tree.size; node++) {
    const own = spans[node] ?? { start: 0, end: 0, degree: 0 };
    rows.push({
      label: `n${node}`,
      cells: [
        {
          text: `${"1".repeat(own.degree)}0`,
          tone: node === selected ? ("hot" as const) : ("normal" as const),
          title: `bits ${own.start}…${own.end}: ${own.degree} one(s) then the terminating zero`,
        },
        { text: String(own.degree), tone: node === selected ? ("hot" as const) : ("normal" as const) },
        { text: tree.firstChild(node) === undefined ? "—" : String(tree.firstChild(node)), tone: "normal" as const },
        { text: tree.parent(node) === undefined ? "root" : String(tree.parent(node)), tone: "normal" as const },
        { text: String(tree.depth(node)), tone: "dim" as const },
      ],
    });
  }

  const tableHost = document.createElement("div");
  host.append(tableHost);
  renderCells(tableHost, {
    caption: "degree is derived, not stored: read the segment's ones; firstChild(v) is an O(1) rank/select lookup, and children are consecutive level-order handles",
    rows,
    colLabels: ["segment", "degree", "firstChild", "parent", "depth"],
    minWidth: 460,
    cellWidth: 96,
  });
}

export const loudsTree = defineStructure<LoudsTree>({
  meta: {
    id: "louds-tree",
    name: "LoudsTree",
    module: "succinct",
    phase: 7,
    family: "Succinct ordinal tree (LOUDS)",
    summary:
      "A level-order unary degree sequence: one bit per edge plus one zero per node encodes an n-node ordinal tree in 2n−1 bits, with parent/firstChild/nextSibling/degree as constant-time rank/select lookups.",
    useCases:
      "LOUDS is the encoding used by succinct tries, XML/JSON document indexes, routing tables and grammar-compressed trees, where a tree with millions of nodes must fit in a few bits per node. It supports the navigational queries (parent, child, sibling, degree, depth) that breadth-first traversals need, and because nodes are numbered in level order the child ranges are contiguous. The trade-off against a pointer-based tree is space: 2 bits per node versus two or three machine words per node, at the cost of rank/select indirection and no subtree-aggregate access. It also cannot answer subtreeSize or LCA without extra structures — that is what the balanced-parentheses encoding is for.",
    complexity: [
      { operation: "parent(v)", bound: "O(1)", note: "rank/select on the LOUDS bits" },
      { operation: "firstChild(v) / nextSibling(v)", bound: "O(1)" },
      { operation: "degree(v)", bound: "O(1) on the encoding", note: "this implementation derives it via rank/select" },
      { operation: "depth(v)", bound: "O(1) amortised here", note: "encoded by walking up in this implementation" },
      { operation: "space", bound: "2n−1 bits ≈ 2 bits/node", note: "plus the rank/select directory" },
      { operation: "subtreeSize / lca", bound: "unsupported", note: "LOUDS does not encode matching parentheses" },
    ],
    caveats: [
      "`subtreeSize` and `lca` throw `UnsupportedError`: LOUDS has no matching-parenthesis information, so subtree extents are not derivable.",
      "Node handles are level-order indices, not your original ids; a serialized `parents` array is reinterpreted in level order.",
      "The encoding is static — build a new tree to change it.",
      "The 2n-bit bound excludes the rank/select directory; `bitSize` reports the real total.",
    ],
    tags: ["succinct", "louds", "ordinal tree", "rank select", "level order", "compressed tree"],
  },

  factory: {
    create: () => {
      const tree = LoudsTree.fromParentArray(PARENTS);
      focus.remember(tree, { node: 1, note: "seeded tree: root with three children, node 1 with two, a chain to depth 3" });
      return tree;
    },
    initialState:
      "8-node tree in level order: root 0 with children 1,2,3; node 1 with 4,5; node 2 with 6; node 5 with 7. Its 15-bit LOUDS sequence is drawn with node 1's degree segment highlighted.",
  },

  methods: [
    {
      name: "parent",
      signature: "parent(v: number): number | undefined",
      doc: "Parent of a level-order handle, or undefined for the root.",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "4", description: "Node handle." }],
      invoke: (tree, args) => {
        const node = arg<number>(args, 0, "v");
        focus.remember(tree, { node, note: `parent(${node})` });
        return tree.parent(node);
      },
      resultKind: "number",
    },
    {
      name: "firstChild",
      signature: "firstChild(v: number): number | undefined",
      doc: "First child handle, or undefined for a leaf.",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "1", description: "Node handle." }],
      invoke: (tree, args) => {
        const node = arg<number>(args, 0, "v");
        focus.remember(tree, { node, note: `firstChild(${node})` });
        return tree.firstChild(node);
      },
      resultKind: "number",
    },
    {
      name: "nextSibling",
      signature: "nextSibling(v: number): number | undefined",
      doc: "Next sibling handle, or undefined when `v` is the last child.",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "1", description: "Node handle." }],
      invoke: (tree, args) => {
        const node = arg<number>(args, 0, "v");
        focus.remember(tree, { node, note: `nextSibling(${node})` });
        return tree.nextSibling(node);
      },
      resultKind: "number",
    },
    {
      name: "degree",
      signature: "degree(v: number): number",
      doc: "Number of children, derived from the node's LOUDS segment.",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "0", description: "Node handle." }],
      invoke: (tree, args) => {
        const node = arg<number>(args, 0, "v");
        focus.remember(tree, { node, note: `degree(${node})` });
        return tree.degree(node);
      },
      resultKind: "number",
    },
    {
      name: "depth",
      signature: "depth(v: number): number",
      doc: "Depth of a node (root is 0).",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "7", description: "Node handle." }],
      invoke: (tree, args) => {
        const node = arg<number>(args, 0, "v");
        focus.remember(tree, { node, note: `depth(${node})` });
        return tree.depth(node);
      },
      resultKind: "number",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of nodes.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "root",
      signature: "get root(): number",
      doc: "Root handle (always 0).",
      invoke: (tree) => tree.root,
      resultKind: "number",
    },
    {
      name: "bitSize",
      signature: "get bitSize(): number",
      doc: "LOUDS bits plus the rank/select directory, in bits.",
      invoke: (tree) => tree.bitSize,
      resultKind: "number",
    },
    {
      name: "subtreeSize",
      signature: "subtreeSize(v: number): number",
      doc: "Not supported by the LOUDS encoding: it throws UnsupportedError.",
      invoke: (tree) => tree.subtreeSize(0),
      resultKind: "number",
      runnable: false,
      note: "Documented to throw UnsupportedError — use BalancedParenthesesTree for subtree extents.",
    },
    {
      name: "lca",
      signature: "lca(a: number, b: number): number",
      doc: "Not supported by the LOUDS encoding: it throws UnsupportedError.",
      invoke: (tree) => tree.lca(1, 2),
      resultKind: "number",
      runnable: false,
      note: "Documented to throw UnsupportedError — LOUDS has no matching parentheses.",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the bit vector, node count, zero/one counts and every parent/child range.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the LOUDS bits as JSON.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "fromParentArray",
      signature: "static fromParentArray(parents: ArrayLike<number>): LoudsTree",
      doc: "Build from a parent array with -1 marking the root.",
      params: [
        {
          name: "parents",
          type: "number[]",
          required: true,
          kind: "json",
          placeholder: "[-1,0,0,0,1,1,2,5]",
          description: "JSON parent array (-1 = root).",
        },
      ],
      invoke: (args) => LoudsTree.fromParentArray(args[0] as number[]),
      returnsInstance: true,
    },
    {
      name: "fromBits",
      signature: "static fromBits(bits: Iterable<number>): LoudsTree",
      doc: "Rebuild from a raw LOUDS bit sequence.",
      params: [
        {
          name: "bits",
          type: "number[]",
          required: true,
          kind: "json",
          placeholder: "[1,1,1,0,1,0,0,0,0]",
          description: "JSON array of LOUDS bits.",
        },
      ],
      invoke: (args) => LoudsTree.fromBits(args[0] as number[]),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): LoudsTree",
      doc: "Restore from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"LoudsTree","bits":[...]}',
          description: "Serialized LOUDS record.",
        },
      ],
      invoke: (args) => LoudsTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "LOUDS bits + decoded tree",
    note: "Real structure: the bit strip is the live `_bits` vector; the tree is reconstructed with the library's own `toParentArray()` (which uses its rank/select parent query), not from the seed array. Node segments are the real degree punctuation; subtreeSize/lca are genuinely absent from this encoding.",
    render(host, tree) {
      paint(host, tree);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const bits = bitsOf(tree);
    const current = focus.recall(tree);
    return [
      { label: "nodes", value: String(tree.size) },
      { label: "bits", value: `${bits.length} (2n−1)` },
      { label: "bitSize", value: `${tree.bitSize} bits`, hint: `${(tree.bitSize / Math.max(1, tree.size)).toFixed(2)} bits/node including directory` },
      { label: "ones / zeros", value: `${bits.filter((bit) => bit === 1).length} / ${bits.filter((bit) => bit === 0).length}`, hint: "ones = edges, zeros = nodes" },
      { label: "selected node", value: current === undefined ? "0" : String(current.node), hint: current?.note ?? "click a query method" },
      { label: "degree", value: String(tree.degree(current?.node ?? 0)) },
    ];
  },
});
