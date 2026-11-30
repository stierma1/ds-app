/**
 * GeneralTree — the multi-way (rose) tree.
 *
 * `addChild` / `remove` / `parent` / `children` / `degree` take NODE OBJECTS, which a text
 * form cannot carry. The adapter therefore keeps a per-instance registry of stable labels
 * ("node#3 (Sales)") on top of the live nodes, shows those labels as node badges and in
 * the State panel, and resolves whatever the user types back to the live node object.
 */
import { GeneralNode, GeneralTree } from "@ds/trees/index.ts";
import type { TreeNode } from "@ds/trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { disposeTree, labelOf, renderTree, treeFromGeneralRoot } from "../../viz/index.ts";
import { elementParam, nodeRefParam, sameValue } from "./shared.ts";

const ROOT = "Company";
const SEED: ReadonlyArray<readonly [string | null, string]> = [
  [null, ROOT],
  [ROOT, "Engineering"],
  [ROOT, "Product"],
  [ROOT, "Sales"],
  ["Engineering", "Platform"],
  ["Engineering", "Mobile"],
  ["Sales", "EMEA"],
];

/* -------------------------------------------------------------------------- */
/* Stable node labels (node#N) over the live GeneralNodes                      */
/* -------------------------------------------------------------------------- */

interface NodeRegistry {
  nodeOf: Map<string, GeneralNode<unknown>>;
  labelOf: WeakMap<GeneralNode<unknown>, string>;
  next: number;
  version: number;
}

const REGISTRIES = new WeakMap<GeneralTree<unknown>, NodeRegistry>();

function isGeneralNode(node: TreeNode<unknown>): node is GeneralNode<unknown> {
  return node instanceof GeneralNode;
}

function descendants(tree: GeneralTree<unknown>): GeneralNode<unknown>[] {
  const root = tree.root;
  if (root === null) return [];
  const queue: GeneralNode<unknown>[] = [root];
  for (let index = 0; index < queue.length; index += 1) {
    for (const child of tree.children(queue[index])) {
      if (isGeneralNode(child)) queue.push(child);
    }
  }
  return queue;
}

/** Breadth-first label assignment; labels survive mutations until the node is detached. */
function registryFor(tree: GeneralTree<unknown>): NodeRegistry {
  let registry = REGISTRIES.get(tree);
  if (registry === undefined) {
    registry = { nodeOf: new Map(), labelOf: new WeakMap(), next: 0, version: -1 };
    REGISTRIES.set(tree, registry);
  }
  if (registry.version !== tree.version) {
    const live = descendants(tree);
    const reachable = new Set(live);
    for (const [label, node] of registry.nodeOf) {
      if (!reachable.has(node)) registry.nodeOf.delete(label);
    }
    for (const node of live) {
      if (!registry.labelOf.has(node)) {
        const label = `node#${registry.next}`;
        registry.next += 1;
        registry.labelOf.set(node, label);
        registry.nodeOf.set(label, node);
      }
    }
    registry.version = tree.version;
  }
  return registry;
}

/** `node#3` (the stable handle). */
function baseLabel(tree: GeneralTree<unknown>, node: GeneralNode<unknown>): string {
  return registryFor(tree).labelOf.get(node) ?? "node#?";
}

/** `node#3 (Sales)` — the form shown in badges and accepted by the node inputs. */
function displayLabel(tree: GeneralTree<unknown>, node: GeneralNode<unknown>): string {
  return `${baseLabel(tree, node)} (${labelOf(node.value)})`;
}

/** Resolve user input ("node#3", "#3", "3", "node#3 (Sales)", or a unique value) to a node. */
function resolveNode(
  tree: GeneralTree<unknown>,
  raw: string,
  field: string,
): GeneralNode<unknown> {
  const registry = registryFor(tree);
  const text = raw.trim();
  const head = text.split(/\s+/)[0] ?? text;
  const candidates = [text, head, text.split("(")[0]?.trim() ?? text];
  for (const candidate of candidates) {
    const direct = registry.nodeOf.get(candidate);
    if (direct !== undefined) return direct;
  }
  const numeric = /^#?(\d+)$/.exec(head);
  if (numeric !== null) {
    const direct = registry.nodeOf.get(`node#${numeric[1]}`);
    if (direct !== undefined) return direct;
  }
  const byValue = [...registry.nodeOf.values()].filter((node) => sameValue(node.value, text));
  if (byValue.length === 1) return byValue[0];
  const known = [...registry.nodeOf.keys()].join(", ");
  throw new TypeError(
    `${field}="${raw}" is not a node label${byValue.length > 1 ? " (value is ambiguous)" : ""} — known labels: ${known || "(tree is empty)"}`,
  );
}

function describeGeneralNode(tree: GeneralTree<unknown>, node: GeneralNode<unknown>): string {
  const parent = node.parent;
  return [
    displayLabel(tree, node),
    `degree ${tree.degree(node)}`,
    `parent ${parent === null ? "null (root)" : displayLabel(tree, parent)}`,
    `validate ${String(tree.validate())}`,
  ].join(" · ");
}

/* -------------------------------------------------------------------------- */
/* Focus: which node the last node-reference call touched                      */
/* -------------------------------------------------------------------------- */

interface GeneralFocus {
  labels: string[];
  version: number;
}

const FOCUS = new WeakMap<GeneralTree<unknown>, GeneralFocus>();

function setFocus(tree: GeneralTree<unknown>, labels: string[]): void {
  FOCUS.set(tree, { labels, version: tree.version });
}

function currentFocus(tree: GeneralTree<unknown>): GeneralFocus | undefined {
  const focus = FOCUS.get(tree);
  return focus !== undefined && focus.version === tree.version ? focus : undefined;
}

const parentParam: ParamDescriptor = {
  ...nodeRefParam(
    'Parent node label (e.g. "node#1", "#1" or "node#1 (Engineering)"). Leave blank to create the root of an empty tree.',
    "parent",
  ),
  required: false,
  placeholder: "(blank = null → new root)",
};

const nodeParam = (description: string, name = "node"): ParamDescriptor =>
  nodeRefParam(description, name);

export const generalTree = defineStructure<GeneralTree<unknown>>({
  meta: {
    id: "general-tree",
    name: "General Tree",
    module: "trees",
    phase: 1,
    family: "Multi-way (rose) tree",
    summary:
      "Arbitrary-arity tree stored as a first-child/next-sibling chain with parent pointers: two links per node no matter how many children a node has.",
    useCases:
      "Reach for a general tree whenever the hierarchy is intrinsically multi-way: a file system or directory tree, an org chart, a comment thread, a parse or syntax tree, or the DOM. Encoding the same hierarchy as a binary tree is possible — first-child/next-sibling is exactly that encoding — but you then write sibling walks by hand in every consumer, so the general tree is the clearer vocabulary. Compared with a parent-pointer array or a child-list-of-arrays representation, the left-child/right-sibling chain keeps exactly two pointers per node and detaches an entire subtree with one relink, at the price of O(d) child access: there is no last-child pointer, so addChild appends by walking the sibling chain and a node with d children costs O(d) to inspect. If a node's children are read far more often than they change, a per-node array of children beats this layout; if memory and cheap subtree moves matter, the chain wins. The nodes are also accepted by buildLca(), which special-cases this layout, so ancestor queries work on hierarchies as well as on binary trees.",
    complexity: [
      { operation: "addChild(parent, value)", bound: "O(depth + d)", note: "ownership climb, then a walk to the last sibling" },
      { operation: "remove(node)", bound: "O(depth + d)", note: "detaches the whole subtree by relinking; subtree size not visited" },
      { operation: "parent(node)", bound: "O(depth)", note: "pointer read, but preceded by the ownership climb" },
      { operation: "children(node) / degree(node)", bound: "O(depth + d)", note: "copies the sibling chain" },
      { operation: "preorder / postorder", bound: "O(n)", note: "iterative, materialized snapshot" },
      { operation: "levelOrder", bound: "O(n)", note: "index-cursor BFS" },
      { operation: "size / height", bound: "O(n)", note: "no cached count" },
      { operation: "clear", bound: "O(1)" },
      { operation: "serialize / toArray", bound: "O(n)" },
      { operation: "validate", bound: "O(n)", note: "visits every node twice (visited set + size)" },
      { operation: "deserialize", bound: "O(n · (depth + d))", note: "per-node addChild; O(n²) for a star or a path" },
    ],
    caveats: [
      "addChild/remove/parent/children/degree take NODE objects. Use the node#N labels from the State panel, the node badges, or the “node#N (value)” form in the node inputs — the adapter resolves them to the live nodes.",
      "remove(node) removes the ENTIRE subtree rooted at that node; its children are detached with it, not re-parented.",
      "addChild(parent, value) appends as the LAST child, walking the sibling chain: building a star with n children is O(n²) overall.",
      "addChild(null, value) only works on an empty tree; a second root throws RangeError.",
      "Nodes store first-child/next-sibling in their left/right fields — node.left is the first child and node.right the next sibling, not binary children.",
      "No cached size: size, height and validate each walk all n nodes per call.",
    ],
    tags: ["tree", "general tree", "rose tree", "multi-way", "file system", "org chart", "hierarchy"],
  },

  factory: {
    create: () => {
      const tree = new GeneralTree<unknown>();
      const byValue = new Map<string, GeneralNode<unknown>>();
      for (const [parentValue, value] of SEED) {
        const parent = parentValue === null ? null : byValue.get(parentValue) ?? null;
        const node = tree.addChild(parent, value);
        byValue.set(value, node);
      }
      return tree;
    },
    initialState:
      "7-node org chart: Company → Engineering (Platform, Mobile), Product, Sales (EMEA). Node handles are node#0…node#6, shown as badges and in the State panel.",
  },

  methods: [
    {
      name: "root",
      signature: "get root(): GeneralNode<T> | null",
      doc: "Return the live root node with its parent and first-child/next-sibling links.",
      invoke: (tree) => tree.root,
      resultKind: "custom",
      formatResult: (value, tree) =>
        value === null
          ? "null   // empty tree"
          : describeGeneralNode(tree, value as GeneralNode<unknown>),
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Longest root-to-leaf edge count (-1 when empty), from a level sweep.",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Count every node; GeneralTree caches no count.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "addChild",
      signature: "addChild(parent: TreeNode<T> | null, value: T): GeneralNode<T>",
      doc: "Append a new last child to the labelled parent and return the new node (or create the root).",
      params: [
        parentParam,
        elementParam("Value for the new child node.", "value"),
      ],
      invoke: (tree, args) => {
        const raw = optArg<string>(args, 0);
        const value = arg(args, 1, "value");
        const parent =
          raw === undefined || raw.trim() === "" || raw.trim().toLowerCase() === "null"
            ? null
            : resolveNode(tree, raw, "parent");
        const node = tree.addChild(parent, value);
        setFocus(tree, [baseLabel(tree, node)]);
        return node;
      },
      mutates: true,
      resultKind: "custom",
      formatResult: (value, tree) =>
        describeGeneralNode(tree, value as GeneralNode<unknown>),
    },
    {
      name: "remove",
      signature: "remove(node: TreeNode<T>): boolean",
      doc: "Detach the labelled node and its whole subtree in one relink, returning true.",
      params: [
        nodeParam(
          'Node label to remove. The subtree below it goes with it. e.g. "node#3" or "node#3 (Sales)".',
        ),
      ],
      invoke: (tree, args) => {
        const raw = arg<string>(args, 0, "node");
        const node = resolveNode(tree, raw, "node");
        const detached = descendantsOf(tree, node);
        const removed = tree.remove(node);
        setFocus(tree, []);
        return { removed, detachedNodes: detached, detachedValues: detached.map((entry) => entry.value) };
      },
      mutates: true,
      resultKind: "json",
      note: "Reports what was detached as well as the returned boolean.",
    },
    {
      name: "parent",
      signature: "parent(node: TreeNode<T>): TreeNode<T> | null",
      doc: "Return the live parent node, or null for the root.",
      params: [nodeParam('Node label whose parent to read, e.g. "node#5 (Mobile)".')],
      invoke: (tree, args) => {
        const raw = arg<string>(args, 0, "node");
        const node = resolveNode(tree, raw, "node");
        setFocus(tree, [baseLabel(tree, node)]);
        return tree.parent(node);
      },
      resultKind: "custom",
      formatResult: (value, tree) =>
        value === null
          ? "null   // the node is the root"
          : displayLabel(tree, value as GeneralNode<unknown>),
    },
    {
      name: "children",
      signature: "children(node: TreeNode<T>): Iterable<TreeNode<T>>",
      doc: "Return the node's children in sibling order (a fresh array built from the chain).",
      params: [nodeParam('Node label whose children to list, e.g. "node#1 (Engineering)".')],
      invoke: (tree, args) => {
        const raw = arg<string>(args, 0, "node");
        const node = resolveNode(tree, raw, "node");
        setFocus(tree, [baseLabel(tree, node)]);
        return [...tree.children(node)];
      },
      resultKind: "custom",
      formatResult: (value, tree) => {
        const nodes = (value as TreeNode<unknown>[]).filter(isGeneralNode);
        return nodes.length === 0
          ? "(no children)   // degree 0 — a leaf"
          : nodes.map((node) => displayLabel(tree, node)).join(" · ");
      },
    },
    {
      name: "degree",
      signature: "degree(node: TreeNode<T>): number",
      doc: "Number of direct children (0 for a leaf), counted by copying the sibling chain.",
      params: [nodeParam('Node label to measure, e.g. "node#0 (Company)".')],
      invoke: (tree, args) => {
        const raw = arg<string>(args, 0, "node");
        const node = resolveNode(tree, raw, "node");
        setFocus(tree, [baseLabel(tree, node)]);
        return tree.degree(node);
      },
      resultKind: "number",
    },
    {
      name: "preorder",
      signature: "preorder(): IterableIterator<T>",
      doc: "Node before its children, left to right — the natural file-system walk.",
      invoke: (tree) => tree.preorder(),
      resultKind: "iterator",
    },
    {
      name: "postorder",
      signature: "postorder(): IterableIterator<T>",
      doc: "Children before their parent — bottom-up, e.g. for freeing or aggregating.",
      invoke: (tree) => tree.postorder(),
      resultKind: "iterator",
    },
    {
      name: "levelOrder",
      signature: "levelOrder(): IterableIterator<T>",
      doc: "Breadth-first by depth — the rows of the drawing.",
      invoke: (tree) => tree.levelOrder(),
      resultKind: "iterator",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop the root pointer (O(1)); detached nodes are left to the GC.",
      invoke: (tree) => tree.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the tree has no root.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Preorder values as a fresh array.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit a versioned JSON record of values with parent indices in preorder.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check parent links, sibling chains and undefined values; true or the first violation.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate in preorder via a snapshot iterator.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): GeneralTree<T>",
      doc: "Rebuild a general tree from the preorder record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"GeneralTree","version":1,"nodes":[{"value":"Company","parent":-1},…]}',
          description: "Serialized GeneralTree record (paste the output of serialize()).",
        },
      ],
      invoke: (args) => GeneralTree.deserialize<unknown>(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "True multi-way shape + node labels",
    note: "Drawn from tree.root through children() — a genuine multi-way tree, not a reconstruction. Badges are the adapter's stable node#N handles used by addChild/remove/parent/children/degree.",
    render(host, tree) {
      const focus = currentFocus(tree);
      const extracted = treeFromGeneralRoot<unknown>(
        tree.root,
        (node) => tree.children(node as GeneralNode<unknown>),
        {
          maxNodes: 120,
          label: (value) => labelOf(value),
          highlight: (value) => {
            if (focus === undefined) return false;
            const node = registryNodeByValue(tree, value);
            return node !== undefined && focus.labels.includes(baseLabel(tree, node));
          },
          badge: (value) => {
            const node = registryNodeByValue(tree, value);
            return node === undefined ? undefined : baseLabel(tree, node).replace("node", "");
          },
        },
      );
      const parts = [
        `${extracted.count} node${extracted.count === 1 ? "" : "s"} drawn`,
        `height ${tree.height}`,
        `root ${tree.root === null ? "null" : labelOf(tree.root.value)}`,
        registryFor(tree).next === 0
          ? "no node labels yet"
          : `labels node#0…node#${registryFor(tree).next - 1}`,
      ];
      if (extracted.truncated) {
        parts.push(`first ${extracted.count} of ${tree.size} shown — the rest is hidden`);
      }
      if (focus !== undefined && focus.labels.length > 0) {
        parts.push(`focused ${focus.labels.join(", ")}`);
      }
      renderTree(host, extracted.spec, { maxNodes: 120, caption: parts.join(" · ") });
    },
    dispose(host) {
      disposeTree(host);
    },
  },

  deriveState: (tree) => {
    const registry = registryFor(tree);
    const nodes = descendants(tree);
    let leaves = 0;
    let maxDegree = 0;
    for (const node of nodes) {
      const degree = tree.degree(node);
      if (degree === 0) leaves += 1;
      if (degree > maxDegree) maxDegree = degree;
    }
    const labels = [...registry.nodeOf.keys()];
    return [
      { label: "size", value: String(tree.size), hint: "O(n) walk — no cached count" },
      { label: "height", value: String(tree.height), hint: "-1 when empty" },
      { label: "root", value: tree.root === null ? "null" : displayLabel(tree, tree.root) },
      { label: "leaves", value: String(leaves) },
      { label: "max degree", value: String(maxDegree), hint: "widest fan-out in the tree" },
      {
        label: "node registry",
        value: `${labels.length} label${labels.length === 1 ? "" : "s"}: ${labels.slice(0, 10).join(", ")}${labels.length > 10 ? ", …" : ""}`,
        hint: "stable handles for the node-reference methods",
      },
      { label: "validate", value: String(tree.validate()) },
    ];
  },
});

/** Subtree nodes below `node`, inclusive (used to report what remove() detached). */
function descendantsOf(tree: GeneralTree<unknown>, node: GeneralNode<unknown>): GeneralNode<unknown>[] {
  const queue: GeneralNode<unknown>[] = [node];
  for (let index = 0; index < queue.length; index += 1) {
    for (const child of tree.children(queue[index])) {
      if (isGeneralNode(child)) queue.push(child);
    }
  }
  return queue;
}

/** The registry node holding `value` (mirrors the extractor's label pass). */
function registryNodeByValue(
  tree: GeneralTree<unknown>,
  value: unknown,
): GeneralNode<unknown> | undefined {
  for (const node of registryFor(tree).nodeOf.values()) {
    if (sameValue(node.value, value)) return node;
  }
  return undefined;
}
