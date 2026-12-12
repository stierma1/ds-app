/**
 * PHASE 7 — BalancedParenthesesTree adapter (id `balanced-parentheses-tree`).
 *
 * The bit sequence and the tree are two views of one object. The page reads the
 * real `_bits` parentheses, computes the excess (opens minus closes) at every
 * position, and highlights the balanced block [open(v), close(v)] that is the
 * subtree of the selected node. parent/degree/subtreeSize are then visibly
 * rank/select questions about that sequence, not stored pointers.
 */
import { BalancedParenthesesTree } from "@ds/succinct/index.ts";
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

const CHILDREN: readonly (readonly number[])[] = [[1, 2, 3], [4, 5], [6], [], [], [], []];

/** Open/close positions and matching close for every preorder node. */
function ranges(bits: readonly (0 | 1)[]): Array<{ open: number; close: number }> {
  const result: Array<{ open: number; close: number }> = [];
  const opens: number[] = [];
  for (let position = 0; position < bits.length; position++) {
    if (bits[position] === 1) {
      opens.push(position);
      result.push({ open: position, close: -1 });
    } else {
      const open = opens.pop();
      if (open === undefined) continue;
      const node = result.findIndex((entry) => entry.open === open);
      if (node >= 0) {
        (result[node] as { open: number; close: number }).close = position;
      }
    }
  }
  return result;
}

function paint(host: HTMLElement, tree: BalancedParenthesesTree): void {
  host.replaceChildren();
  const bits = bitsOf(tree);
  const parents = Array.from({ length: tree.size }, (_unused, node) =>
    node === 0 ? -1 : (tree.parent(node) ?? -1),
  );
  const spans = ranges(bits);
  const current = focus.recall(tree);
  const selected = current?.node ?? 0;
  const span = spans[selected] ?? { open: 0, close: 0 };

  const excess: number[] = [];
  let running = 0;
  for (const bit of bits) {
    running += bit === 1 ? 1 : -1;
    excess.push(running);
  }

  const stripHost = document.createElement("div");
  host.append(stripHost);
  renderBitStrip(stripHost, bits, {
    perRow: 28,
    tickEvery: 4,
    caption: `BP sequence · ${bits.length} bits for ${tree.size} nodes · 1 = "(", 0 = ")" · subtree of node ${selected} is the balanced block [${span.open}, ${span.close}] (hot); the small numbers are the running excess`,
    sub: (index) => String(excess[index]),
    tone: (index) =>
      index >= span.open && index <= span.close ? "hot" : index < span.open ? "dim" : "normal",
  });

  const treeHost = document.createElement("div");
  host.append(treeHost);
  renderSuccinctTree(treeHost, parents, {
    caption: `decoded tree · preorder handles · node ${selected} is hot, its subtree spans ${tree.subtreeSize(selected)} node(s); parent(v) is a find-previous-excess query, subtreeSize(v) is (close−open+1)/2`,
    subOf: (node) => `d${tree.depth(node)}`,
    toneOf: (node) => (node === selected ? "hot" : "normal"),
  });

  const rows: CellRowSpec[] = [];
  for (let node = 0; node < tree.size; node++) {
    const own = spans[node] ?? { open: 0, close: 0 };
    rows.push({
      label: `n${node}`,
      cells: [
        {
          text: `[${own.open},${own.close}]`,
          tone: node === selected ? ("hot" as const) : ("normal" as const),
          title: `subtree parentheses span for node ${node}`,
        },
        { text: String(tree.subtreeSize(node)), tone: node === selected ? ("hot" as const) : ("normal" as const) },
        { text: String(tree.degree(node)), tone: "normal" as const },
        { text: tree.parent(node) === undefined ? "root" : String(tree.parent(node)), tone: "normal" as const },
        { text: String(tree.depth(node)), tone: "dim" as const },
      ],
    });
  }

  const tableHost = document.createElement("div");
  host.append(tableHost);
  renderCells(tableHost, {
    caption: "balanced blocks · the span column is what parent/firstChild/nextSibling/subtreeSize are computed from; no node stores its children",
    rows,
    colLabels: ["span", "subtreeSize", "degree", "parent", "depth"],
    minWidth: 460,
    cellWidth: 96,
  });
}

export const balancedParenthesesTree = defineStructure<BalancedParenthesesTree>({
  meta: {
    id: "balanced-parentheses-tree",
    name: "BalancedParenthesesTree",
    module: "succinct",
    phase: 7,
    family: "Succinct ordinal tree (balanced parentheses)",
    summary:
      "A depth-first parentheses sequence for an ordinal tree: 2n bits whose matching open/close pairs encode subtrees, with parent, degree and subtreeSize answered by rank/select and a block-minimum directory.",
    useCases:
      "Balanced parentheses are the encoding of choice when subtree extents and LCA matter: document models, AST/JSON indexes, computational phylogenetics and XML query engines all need 'how large is this subtree' and 'what is the nearest common ancestor'. Because a subtree is one contiguous balanced block, subtreeSize is a matching-parenthesis lookup and LCA reduces to a range-minimum over excess, which the library precomputes in a block-minimum tree. The trade-off against LOUDS is 2n bits instead of 2n−1 but an extra directory for excess minima, in exchange for subtree and ancestor queries LOUDS cannot answer. Against a pointer tree it is a few bits per node instead of a few words, paid for with slower, rank/select-mediated navigation.",
    complexity: [
      { operation: "parent(v)", bound: "O(log n)", note: "find-previous-excess over the block directory" },
      { operation: "firstChild(v)", bound: "O(1)" },
      { operation: "nextSibling(v)", bound: "O(log n)", note: "find-close then the next open" },
      { operation: "degree(v)", bound: "O(deg(v) log n)" },
      { operation: "depth(v)", bound: "O(1)", note: "excess at the opening parenthesis" },
      { operation: "subtreeSize(v)", bound: "O(log n)" },
      { operation: "lca(a, b)", bound: "O(log n)", note: "range minimum of excess between the opens" },
      { operation: "space", bound: "2n bits + o(n) directory", note: "plus the block-minimum tree" },
    ],
    caveats: [
      "The sequence must be balanced; `fromBits` rejects anything with unequal opens/closes or a negative prefix.",
      "`degree` walks the sibling chain, so it costs O(deg(v) log n) rather than O(1).",
      "The excess block-minimum directory is rebuilt on construction and is not part of `serialize()`; deserialize rebuilds it.",
      "Node handles are preorder indices, not the ids from a parent array you passed in.",
    ],
    tags: ["succinct", "balanced parentheses", "rank select", "lca", "subtree", "compressed tree"],
  },

  factory: {
    create: () => {
      const tree = BalancedParenthesesTree.fromChildren(
        CHILDREN.map((list) => [...list]),
      );
      focus.remember(tree, { node: 1, note: "seeded 7-node tree: root with 3 children, one child with 2, one with 1" });
      return tree;
    },
    initialState:
      "7-node tree (root with three children, node 1 with two children, node 2 with one) encoded as 14 parentheses; node 1's balanced block and its excess values are highlighted.",
  },

  methods: [
    {
      name: "parent",
      signature: "parent(v: number): number | undefined",
      doc: "Parent of a preorder handle, or undefined for the root.",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "2", description: "Node handle." }],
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
      doc: "First child handle (the open parenthesis right after v's open).",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "0", description: "Node handle." }],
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
      doc: "Number of children (walks the sibling chain).",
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
      doc: "Depth of `v` (root is 0), read from the excess at its open parenthesis.",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "4", description: "Node handle." }],
      invoke: (tree, args) => {
        const node = arg<number>(args, 0, "v");
        focus.remember(tree, { node, note: `depth(${node})` });
        return tree.depth(node);
      },
      resultKind: "number",
    },
    {
      name: "subtreeSize",
      signature: "subtreeSize(v: number): number",
      doc: "Number of nodes in v's subtree, from its matching close parenthesis.",
      params: [{ name: "v", type: "number", required: true, kind: "integer", placeholder: "0", description: "Node handle." }],
      invoke: (tree, args) => {
        const node = arg<number>(args, 0, "v");
        focus.remember(tree, { node, note: `subtreeSize(${node})` });
        return tree.subtreeSize(node);
      },
      resultKind: "number",
    },
    {
      name: "lca",
      signature: "lca(a: number, b: number): number",
      doc: "Lowest common ancestor via a range minimum of excess between the two opens.",
      params: [
        { name: "a", type: "number", required: true, kind: "integer", placeholder: "4", description: "First node handle." },
        { name: "b", type: "number", required: true, kind: "integer", placeholder: "6", description: "Second node handle." },
      ],
      invoke: (tree, args) => {
        const a = arg<number>(args, 0, "a");
        const b = arg<number>(args, 1, "b");
        const result = tree.lca(a, b);
        focus.remember(tree, { node: result, note: `lca(${a}, ${b})` });
        return result;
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
      doc: "Parentheses plus the rank/select and block-minimum directories, in bits.",
      invoke: (tree) => tree.bitSize,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check balance, the single-tree condition and the excess block directory.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the parentheses bits as JSON.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "fromParentArray",
      signature: "static fromParentArray(parents: ArrayLike<number>): BalancedParenthesesTree",
      doc: "Build from a parent array (-1 marks the root); handles become preorder indices.",
      params: [
        {
          name: "parents",
          type: "number[]",
          required: true,
          kind: "json",
          placeholder: "[-1,0,0,0,1,1,2]",
          description: "JSON parent array.",
        },
      ],
      invoke: (args) => BalancedParenthesesTree.fromParentArray(args[0] as number[]),
      returnsInstance: true,
    },
    {
      name: "fromChildren",
      signature: "static fromChildren(lists: readonly (readonly number[])[]): BalancedParenthesesTree",
      doc: "Build from an adjacency list of children.",
      params: [
        {
          name: "lists",
          type: "number[][]",
          required: true,
          kind: "json",
          placeholder: "[[1,2,3],[4,5],[6],[],[],[],[]]",
          description: "JSON array of child lists.",
        },
      ],
      invoke: (args) => BalancedParenthesesTree.fromChildren(args[0] as number[][]),
      returnsInstance: true,
    },
    {
      name: "fromBits",
      signature: "static fromBits(bits: Iterable<number>): BalancedParenthesesTree",
      doc: "Rebuild from a balanced parentheses bit sequence (1 = open).",
      params: [
        {
          name: "bits",
          type: "number[]",
          required: true,
          kind: "json",
          placeholder: "[1,1,0,0]",
          description: "JSON array of parentheses bits.",
        },
      ],
      invoke: (args) => BalancedParenthesesTree.fromBits(args[0] as number[]),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): BalancedParenthesesTree",
      doc: "Restore from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BalancedParenthesesTree","bits":[...]}',
          description: "Serialized BP record.",
        },
      ],
      invoke: (args) => BalancedParenthesesTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Parentheses + excess + encoded tree",
    note: "Real structure: bits come from `_bits`; excess is recomputed from those bits; the tree is reconstructed with the library's own `parent(v)` preorder handles; spans are matching open/close pairs in the same sequence. The block-minimum directory used by parent/lca is not drawn, only described.",
    render(host, tree) {
      paint(host, tree);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const bits = bitsOf(tree);
    const selected = focus.recall(tree)?.node ?? 0;
    const spans = ranges(bits);
    const span = spans[selected];
    return [
      { label: "nodes", value: String(tree.size) },
      { label: "bits", value: `${bits.length} (2n)` },
      { label: "bitSize", value: `${tree.bitSize} bits`, hint: `${(tree.bitSize / Math.max(1, tree.size)).toFixed(2)} bits/node including directories` },
      { label: "selected node", value: String(selected), hint: focus.recall(tree)?.note ?? "run a query" },
      { label: "subtree span", value: span === undefined ? "—" : `[${span.open}, ${span.close}]`, hint: (tree.subtreeSize(selected) || 0) + " node(s)" },
      { label: "depth", value: String(tree.depth(selected)) },
    ];
  },
});
