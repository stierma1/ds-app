/**
 * Shared machinery for the online-dictionaries pages.
 *
 * Honest split: the key/value sets, prefix/range/longestPrefix results and the page-traffic counters
 * are read from the real LcpTree / StringBTree. Their node shapes are `private` with no accessor, so
 * the Patricia tree drawn for the LCP page is rebuilt from the ordered key set (for a given key set
 * the compressed trie is unique — this is not a guess about the AVL shape, it is a different tree
 * over the same keys), and the String B-tree pages are a canonical bulk-load layout at the tree's own
 * `blockSize`, labelled as such, because real page boundaries depend on insertion order.
 */
import type { MethodDescriptor, SnapshotField } from "../../registry/types.ts";
import { LcpTree, StringBTree } from "@ds/online-dictionaries/index.ts";
import type { StringDictionary } from "@ds/online-dictionaries/index.ts";
import { renderGrid, renderSequence, renderText } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import { renderSections } from "../suffix/sections.ts";
import type { VizSection } from "../suffix/sections.ts";

/* -------------------------------------------------------------------------- */
/* Seeds                                                                       */
/* -------------------------------------------------------------------------- */

export const SEED_KEYS: readonly [string, string][] = [
  ["car", "a road vehicle"],
  ["cart", "a wagon"],
  ["carbon", "element 6"],
  ["care", "to look after"],
  ["cat", "a feline"],
  ["do", "to perform"],
  ["dog", "a canine"],
  ["door", "an entrance"],
];

export const SEED_PROBE = "cart";
export const SEED_PREFIX = "car";

/* -------------------------------------------------------------------------- */
/* Probe bookkeeping (same idiom as the suffix pages)                           */
/* -------------------------------------------------------------------------- */

export interface Probe {
  kind: "get" | "set" | "delete" | "prefix" | "range" | "longest" | "lcp" | "none";
  key?: string;
  prefix?: string;
  result?: string;
}

const probes = new WeakMap<object, Probe>();

export function probeOf(instance: object): Probe {
  return probes.get(instance) ?? { kind: "none" };
}

function record(instance: object, probe: Probe): void {
  probes.set(instance, probe);
}

export function formatEntries(entries: Iterable<[string, string]>): string {
  const rows = [...entries].map(([key, value]) => `${JSON.stringify(key)} → ${JSON.stringify(value)}`);
  return rows.length === 0 ? "(no entries)" : rows.join("\n");
}

/* -------------------------------------------------------------------------- */
/* LCP page                                                                    */
/* -------------------------------------------------------------------------- */

export function createLcpTree(): LcpTree<string> {
  const tree = new LcpTree<string>();
  for (const [key, value] of SEED_KEYS) tree.set(key, value);
  return tree;
}

export const lcpMethods: readonly MethodDescriptor<LcpTree<string>>[] = [
  {
    name: "get",
    signature: "get(key: string): string | undefined",
    doc: "Value stored under `key`, or undefined; the search carries the LCP with its bounds so no character is compared twice.",
    params: [{ name: "key", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const result = tree.get(String(args[0]));
      record(tree, { kind: "get", key: String(args[0]), result: result === undefined ? "not found" : JSON.stringify(result) });
      return result;
    },
    resultKind: "auto",
  },
  {
    name: "set",
    signature: "set(key: string, value: string): this",
    doc: "Insert or overwrite a key, in O(L + log n) character comparisons.",
    params: [
      { name: "key", type: "string", required: true, kind: "string" },
      { name: "value", type: "string", required: true, kind: "string" },
    ],
    invoke: (tree, args) => {
      const key = String(args[0]);
      const value = String(args[1]);
      tree.set(key, value);
      record(tree, { kind: "set", key, result: `stored ${JSON.stringify(value)}` });
      return tree;
    },
    resultKind: "this",
    mutates: true,
    returnsInstance: true,
  },
  {
    name: "delete",
    signature: "delete(key: string): boolean",
    doc: "Remove a key and rebalance, or return false when it is absent.",
    params: [{ name: "key", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const removed = tree.delete(String(args[0]));
      record(tree, { kind: "delete", key: String(args[0]), result: removed ? "removed" : "absent" });
      return removed;
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "prefixRange",
    signature: "prefixRange(prefix: string): IterableIterator<[string, string]>",
    doc: "Every entry whose key starts with `prefix`, in ascending order.",
    params: [{ name: "prefix", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const prefix = String(args[0]);
      const entries = [...tree.prefixRange(prefix)];
      record(tree, { kind: "prefix", prefix, result: formatEntries(entries) });
      return entries;
    },
    resultKind: "entries",
  },
  {
    name: "range",
    signature: "range(lo?: string, hi?: string): IterableIterator<[string, string]>",
    doc: "Entries between the two bounds, ascending.",
    params: [
      { name: "lo", type: "string", required: false, kind: "string", placeholder: '"car"' },
      { name: "hi", type: "string", required: false, kind: "string", placeholder: '"dog"' },
    ],
    invoke: (tree, args) => {
      const lo = args[0] === undefined ? undefined : String(args[0]);
      const hi = args[1] === undefined ? undefined : String(args[1]);
      const entries = [...tree.range(lo, hi, { lo: "inclusive", hi: "exclusive" })];
      record(tree, { kind: "range", key: `${lo ?? "−∞"} .. ${hi ?? "+∞"}`, result: formatEntries(entries) });
      return entries;
    },
    resultKind: "entries",
  },
  {
    name: "longestPrefix",
    signature: "longestPrefix(key: string): [string, string] | undefined",
    doc: "Longest stored key that is a prefix of `key` — the autocomplete / routing-table query.",
    params: [{ name: "key", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const key = String(args[0]);
      const found = tree.longestPrefix(key);
      record(tree, { kind: "longest", key, result: found === undefined ? "no stored prefix" : JSON.stringify(found[0]) });
      return found;
    },
    resultKind: "auto",
  },
  {
    name: "lcp",
    signature: "lcp(a: string, b: string): number",
    doc: "Shared prefix length of two STORED keys, answered by one order-statistic range-minimum query.",
    params: [
      { name: "a", type: "string", required: true, kind: "string" },
      { name: "b", type: "string", required: true, kind: "string" },
    ],
    invoke: (tree, args) => tree.lcp(String(args[0]), String(args[1])),
    resultKind: "number",
  },
  {
    name: "at",
    signature: "at(index: number): [string, string] | undefined",
    doc: "The entry at a 0-based in-order rank.",
    params: [{ name: "index", type: "integer", required: true, kind: "integer" }],
    invoke: (tree, args) => tree.at(Number(args[0])),
    resultKind: "auto",
  },
  {
    name: "indexOf",
    signature: "indexOf(key: string): number",
    doc: "Ascending rank of `key`, or -1 when absent.",
    params: [{ name: "key", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => tree.indexOf(String(args[0])),
    resultKind: "number",
  },
  {
    name: "entries",
    signature: "entries(): IterableIterator<[string, string]>",
    doc: "All entries in ascending key order.",
    invoke: (tree) => formatEntries(tree.entries()),
    resultKind: "custom",
    formatResult: (value) => String(value),
  },
];

/* -------------------------------------------------------------------------- */
/* String B-tree page                                                          */
/* -------------------------------------------------------------------------- */

export function createStringBTree(): StringBTree<string> {
  const tree = new StringBTree<string>({ blockSize: 4 });
  for (const [key, value] of SEED_KEYS) tree.set(key, value);
  return tree;
}

export const btreeMethods: readonly MethodDescriptor<StringBTree<string>>[] = [
  {
    name: "get",
    signature: "get(key: string): string | undefined",
    doc: "Root-to-leaf search: one page read per level, and only characters past the longest matched prefix inside a page.",
    params: [{ name: "key", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const result = tree.get(String(args[0]));
      record(tree, { kind: "get", key: String(args[0]), result: result === undefined ? "not found" : JSON.stringify(result) });
      return result;
    },
    resultKind: "auto",
  },
  {
    name: "set",
    signature: "set(key: string, value: string): this",
    doc: "Insert or overwrite; a full page splits and the height can grow.",
    params: [
      { name: "key", type: "string", required: true, kind: "string" },
      { name: "value", type: "string", required: true, kind: "string" },
    ],
    invoke: (tree, args) => {
      const key = String(args[0]);
      const value = String(args[1]);
      tree.set(key, value);
      record(tree, { kind: "set", key, result: `stored ${JSON.stringify(value)}` });
      return tree;
    },
    resultKind: "this",
    mutates: true,
    returnsInstance: true,
  },
  {
    name: "delete",
    signature: "delete(key: string): boolean",
    doc: "Remove a key, merging or borrowing pages as needed.",
    params: [{ name: "key", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const removed = tree.delete(String(args[0]));
      record(tree, { kind: "delete", key: String(args[0]), result: removed ? "removed" : "absent" });
      return removed;
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "prefixRange",
    signature: "prefixRange(prefix: string): IterableIterator<[string, string]>",
    doc: "Prefix query, served by the companion LcpTree so it costs one search plus a scan.",
    params: [{ name: "prefix", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const prefix = String(args[0]);
      const entries = [...tree.prefixRange(prefix)];
      record(tree, { kind: "prefix", prefix, result: formatEntries(entries) });
      return entries;
    },
    resultKind: "entries",
  },
  {
    name: "range",
    signature: "range(lo?: string, hi?: string): IterableIterator<[string, string]>",
    doc: "Keys between the bounds, ascending, touching only the pages that straddle them.",
    params: [
      { name: "lo", type: "string", required: false, kind: "string", placeholder: '"car"' },
      { name: "hi", type: "string", required: false, kind: "string", placeholder: '"dog"' },
    ],
    invoke: (tree, args) => {
      const lo = args[0] === undefined ? undefined : String(args[0]);
      const hi = args[1] === undefined ? undefined : String(args[1]);
      const entries = [...tree.range(lo, hi, { lo: "inclusive", hi: "exclusive" })];
      record(tree, { kind: "range", key: `${lo ?? "−∞"} .. ${hi ?? "+∞"}`, result: formatEntries(entries) });
      return entries;
    },
    resultKind: "entries",
  },
  {
    name: "longestPrefix",
    signature: "longestPrefix(key: string): [string, string] | undefined",
    doc: "Longest stored key that is a prefix of `key`.",
    params: [{ name: "key", type: "string", required: true, kind: "string" }],
    invoke: (tree, args) => {
      const key = String(args[0]);
      const found = tree.longestPrefix(key);
      record(tree, { kind: "longest", key, result: found === undefined ? "no stored prefix" : JSON.stringify(found[0]) });
      return found;
    },
    resultKind: "auto",
  },
  {
    name: "resetPageCounters",
    signature: "resetPageCounters(): void",
    doc: "Zero the simulated read/write counters so the next query can be measured alone.",
    invoke: (tree) => {
      tree.resetPageCounters();
      return undefined;
    },
    resultKind: "void",
    mutates: true,
  },
  {
    name: "pageStats",
    signature: "pageStats: { reads, writes, blockTransfers }",
    doc: "Simulated page traffic since the last reset.",
    invoke: (tree) => tree.pageStats,
    resultKind: "json",
  },
  {
    name: "entries",
    signature: "entries(): IterableIterator<[string, string]>",
    doc: "All entries in ascending key order.",
    invoke: (tree) => formatEntries(tree.entries()),
    resultKind: "custom",
    formatResult: (value) => String(value),
  },
];

/* -------------------------------------------------------------------------- */
/* Rebuilt compressed trie (unique for a key set)                              */
/* -------------------------------------------------------------------------- */

export interface TrieNode {
  prefix: string;
  depth: number;
  key?: string;
  value?: string;
  children: TrieNode[];
  size: number;
}

export function buildTrie(entries: readonly [string, string][]): TrieNode {
  const sorted = [...entries].sort((left, right) => (left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0));
  const build = (lo: number, hi: number, depth: number): TrieNode => {
    const first = (sorted[lo] as [string, string])[0];
    const last = (sorted[hi] as [string, string])[0];
    let common = 0;
    while (common < first.length && first[common] === last[common]) common++;
    const end = common > depth ? common : depth;
    const node: TrieNode = { prefix: first.slice(depth, end), depth: end, children: [], size: hi - lo + 1 };
    if (first.length === end && lo === hi) {
      node.key = first;
      node.value = (sorted[lo] as [string, string])[1];
      return node;
    }
    let index = lo;
    while (index <= hi) {
      const key = (sorted[index] as [string, string])[0];
      if (key.length === end) {
        node.key = key;
        node.value = (sorted[index] as [string, string])[1];
        index++;
        continue;
      }
      const char = key[end] as string;
      let stop = index + 1;
      while (stop <= hi && ((sorted[stop] as [string, string])[0][end] ?? "\u0000") === char) stop++;
      node.children.push(build(index, stop - 1, end));
      index = stop;
    }
    return node;
  };
  if (sorted.length === 0) return { prefix: "", depth: 0, children: [], size: 0 };
  return build(0, sorted.length - 1, 0);
}

export function trieToText(node: TrieNode, indent = "", last = true, root = true): string {
  const label = node.prefix === "" ? "∅" : `"${node.prefix}"`;
  const head = root
    ? `root ${label} · ${node.size} key(s)`
    : `${indent}${last ? "└─ " : "├─ "}${label} [LCP ${node.depth}]${node.key ? ` ★ ${JSON.stringify(node.key)} → ${JSON.stringify(node.value)}` : ""}`;
  const childIndent = root ? "" : indent + (last ? "   " : "│  ");
  const lines = [head];
  node.children.forEach((child, index) => {
    lines.push(trieToText(child, childIndent, index === node.children.length - 1, false));
  });
  if (root && node.key) lines.push(`   ★ ${JSON.stringify(node.key)} → ${JSON.stringify(node.value)}`);
  return lines.join("\n");
}

/** Walk the rebuilt trie for a key, recording the edge comparisons a lookup makes. */
export function trieWalk(node: TrieNode, key: string): GridValue[][] {
  const rows: GridValue[][] = [];
  let current: TrieNode | undefined = node;
  let position = 0;
  while (current) {
    const edge = current.prefix;
    const candidate = key.slice(position, position + edge.length);
    rows.push([
      rows.length,
      edge === "" ? "∅" : edge,
      position,
      edge === candidate ? "edge matches" : `edge mismatches (${JSON.stringify(candidate)})`,
      current.key === key ? `★ found ${JSON.stringify(key)}` : current.key ? `stored key ${JSON.stringify(current.key)}` : "",
    ]);
    if (edge !== candidate) return rows;
    position += edge.length;
    if (current.key === key || position >= key.length) {
      if (current.key !== undefined && current.key !== key) {
        rows.push([rows.length, "—", position, `key ends inside this subtree; nearest stored key ${JSON.stringify(current.key)}`, ""]);
      }
      return rows;
    }
    const next = key[position] as string;
    current = current.children.find((child) => child.prefix === "" || child.prefix[0] === next);
    if (!current) {
      rows.push([rows.length, "—", position, `no edge starts with "${next}" → miss`, ""]);
      return rows;
    }
  }
  return rows;
}

/* -------------------------------------------------------------------------- */
/* Canonical B-tree page layout (rebuilt)                                      */
/* -------------------------------------------------------------------------- */

export interface PageNode {
  id: number;
  level: number;
  keys: string[];
  children: PageNode[];
}

export function layoutBTree(keys: readonly string[], blockSize: number): { root: PageNode | null; pages: PageNode[] } {
  const pages: PageNode[] = [];
  const make = (level: number, nodeKeys: string[], children: PageNode[]): PageNode => {
    const page: PageNode = { id: pages.length, level, keys: nodeKeys, children };
    pages.push(page);
    return page;
  };
  if (keys.length === 0) return { root: null, pages };
  const sorted = [...keys].sort((left, right) => (left < right ? -1 : left > right ? 1 : 0));
  let level = 0;
  let nodes: PageNode[] = [];
  for (let index = 0; index < sorted.length; index += blockSize) {
    nodes.push(make(0, sorted.slice(index, index + blockSize), []));
  }
  while (nodes.length > 1) {
    level++;
    const parents: PageNode[] = [];
    for (let index = 0; index < nodes.length; index += blockSize + 1) {
      const group = nodes.slice(index, index + blockSize + 1);
      const separators = group.slice(1).map((child) => child.keys[0] as string);
      parents.push(make(level, separators, group));
    }
    nodes = parents;
  }
  return { root: nodes[0] as PageNode, pages };
}

export function pagePath(root: PageNode | null, key: string): PageNode[] {
  const path: PageNode[] = [];
  let current = root;
  while (current) {
    path.push(current);
    let index = 0;
    while (index < current.keys.length && key >= (current.keys[index] as string)) index++;
    current = current.children[index] ?? null;
  }
  return path;
}

export function layoutRows(root: PageNode | null, blockSize: number): GridValue[][] {
  const rows: GridValue[][] = [];
  const visit = (page: PageNode, depth: number): void => {
    rows.push([
      page.id,
      page.level,
      "  ".repeat(depth) + (depth === 0 ? "root" : "page"),
      page.keys.length,
      `${Math.round((page.keys.length / blockSize) * 100)}%`,
      page.keys.join(" · "),
      page.children.length,
    ]);
    page.children.forEach((child) => visit(child, depth + 1));
  };
  if (root) visit(root, 0);
  return rows;
}

/* -------------------------------------------------------------------------- */
/* Rendering                                                                   */
/* -------------------------------------------------------------------------- */

function keyRows(tree: StringDictionary<string>, probe: Probe): { rows: GridValue[][]; keys: string[] } {
  const entries = [...tree.entries()];
  const keys = entries.map(([key]) => key);
  const rows: GridValue[][] = entries.map(([key, value], index) => {
    const previous = index === 0 ? "" : (entries[index - 1] as [string, string])[0];
    const lcp = index === 0 ? 0 : tree.lcp(previous as string, key);
    const touched =
      (probe.kind === "get" || probe.kind === "longest") && probe.key === key
        ? "★ probe"
        : probe.kind === "prefix" && key.startsWith(probe.prefix ?? "")
          ? "prefix hit"
          : probe.kind === "get" && probe.result === "not found" && key === nearest(keys, probe.key ?? "")
            ? "nearest"
            : "";
    return [index, key, value, lcp, touched, prefixBar(key)];
  });
  return { rows, keys };
}

function nearest(keys: readonly string[], key: string): string {
  let best = "";
  for (const candidate of keys) if (candidate <= key) best = candidate;
  return best;
}

function prefixBar(key: string): string {
  return key
    .split("")
    .map((char) => char)
    .join(" ");
}

export function renderLcpPage(host: HTMLElement, tree: LcpTree<string>): void {
  const probe = probeOf(tree);
  const entries = [...tree.entries()];
  const { rows } = keyRows(tree, probe);
  const trie = buildTrie(entries);
  const walk = probe.kind === "get" || probe.kind === "longest" ? trieWalk(trie, probe.key ?? "") : [];
  const sections: VizSection[] = [
    {
      id: "keys",
      title: `ordered dictionary · ${entries.length} key(s) · height ${tree.height} · ${tree.characterComparisons} character comparison(s) on the library counter (the page's own LCP probes add to it)`,
      render: (body) =>
        renderGrid(body, rows, {
          headers: ["rank", "key", "value", "LCP with previous", "probe", "characters"],
          highlightRows: rows.flatMap((row, index) => (row[4] === "★ probe" ? [index] : [])),
          maxRows: 60,
          emptyLabel: "empty dictionary",
        }),
    },
    {
      id: "trie",
      title: "compressed trie rebuilt from the stored keys — edge labels show the prefix, [LCP n] is the depth",
      render: (body) =>
        renderText(body, trieToText(trie), {
          caption:
            "A Patricia tree over the same key set is unique, so this drawing is exact — but it is NOT the live AVL shape, which depends on insertion order and is private. Each edge label is the slice that edge contributes, and the bracketed LCP is how many characters of the key were already matched before the edge.",
        }),
    },
    {
      id: "walk",
      title:
        probe.kind === "get" || probe.kind === "longest"
          ? `lookup walk for "${probe.key}" (rebuilt trie) — the real call returned ${probe.result ?? "—"}`
          : "lookup walk: run get(key) or longestPrefix(key) to trace a descent",
      render: (body) =>
        renderGrid(body, walk, {
          headers: ["step", "edge label", "offset", "comparison", "outcome"],
          maxRows: 40,
          emptyLabel: "no probe yet",
        }),
    },
    {
      id: "result",
      title: probe.kind === "none" ? "last query" : `last query: ${probe.kind}${probe.key ? ` "${probe.key}"` : ""}${probe.prefix ? ` "${probe.prefix}"` : ""}`,
      render: (body) =>
        renderText(body, probe.result ?? "run a method to see its result here", {
          caption:
            "The result text is the real return value of the library call; prefixRange / range / entries are formatted one entry per line.",
        }),
    },
  ];
  renderSections(host, sections);
}

export function renderBTreePage(host: HTMLElement, tree: StringBTree<string>): void {
  const probe = probeOf(tree);
  const entries = [...tree.entries()];
  const keys = entries.map(([key]) => key);
  const { root } = layoutBTree(keys, tree.blockSize);
  const path = probe.kind === "get" || probe.kind === "longest" ? pagePath(root, probe.key ?? "") : [];
  const pathIds = new Set(path.map((page) => page.id));
  const layout = layoutRows(root, tree.blockSize);
  const highlighted = layout.flatMap((row, index) =>
    row[0] !== null && pathIds.has(row[0] as number) ? [index] : [],
  );
  const { rows } = keyRows(tree, probe);
  const stats = tree.pageStats;
  const sections: VizSection[] = [
    {
      id: "keys",
      title: `ordered keys · ${entries.length} entries · blockSize ${tree.blockSize} · height ${tree.height} · ${stats.reads} read(s) / ${stats.writes} write(s) simulated`,
      render: (body) =>
        renderGrid(body, rows, {
          headers: ["rank", "key", "value", "LCP with previous", "probe", "characters"],
          highlightRows: rows.flatMap((row, index) => (row[4] === "prefix hit" || row[4] === "★ probe" ? [index] : [])),
          maxRows: 60,
          emptyLabel: "empty tree",
        }),
    },
    {
      id: "pages",
      title: `page layout (canonical bulk load at blockSize ${tree.blockSize}) — highlighted pages are on the probe's root-to-leaf path`,
      render: (body) =>
        renderGrid(body, layout, {
          headers: ["page", "level", "role", "keys", "fill", "boundaries", "children"],
          highlightRows: highlighted,
          maxRows: 60,
          emptyLabel: "no pages",
        }),
    },
    {
      id: "result",
      title:
        probe.kind === "none"
          ? "last query — run get / prefixRange / range"
          : `last query: ${probe.kind} "${probe.key ?? probe.prefix ?? ""}"`,
      render: (body) =>
        renderText(body, probe.result ?? "run a method to see its result here", {
          caption:
            "Page boundaries depend on insertion order and are private, so the layout above is rebuilt by bulk-loading the same sorted keys at the tree's own blockSize. The page read/write counters in the title are the library's real simulated traffic.",
        }),
    },
  ];
  renderSections(host, sections);
}

/* -------------------------------------------------------------------------- */
/* State fields                                                                */
/* -------------------------------------------------------------------------- */

export function lcpState(tree: LcpTree<string>): readonly SnapshotField[] {
  const entries = [...tree.entries()];
  let maxLcp = 0;
  for (let index = 1; index < entries.length; index++) {
    const value = tree.lcp((entries[index - 1] as [string, string])[0], (entries[index] as [string, string])[0]);
    if (value > maxLcp) maxLcp = value;
  }
  return [
    { label: "size", value: String(tree.size) },
    { label: "height", value: String(tree.height), hint: "AVL height in edges" },
    { label: "character comparisons", value: String(tree.characterComparisons), hint: "library counter; the page's LCP probes increment it too" },
    { label: "max adjacent LCP", value: String(maxLcp) },
    { label: "collation", value: tree.collation },
  ];
}

export function btreeState(tree: StringBTree<string>): readonly SnapshotField[] {
  const stats = tree.pageStats;
  return [
    { label: "size", value: String(tree.size) },
    { label: "height", value: String(tree.height), hint: "B-tree height in edges" },
    { label: "block size", value: String(tree.blockSize), hint: "max keys per page" },
    { label: "reads", value: String(stats.reads) },
    { label: "writes", value: String(stats.writes) },
    { label: "block transfers", value: String(stats.blockTransfers) },
    { label: "character comparisons", value: String(tree.characterComparisons) },
    { label: "collation", value: tree.collation },
  ];
}

/** Shared key strip so the pages show the actual strings, not only table cells. */
export function renderKeyStrip(host: HTMLElement, keys: readonly string[], probe: Probe): void {
  renderSequence(
    host,
    keys.map((key) => ({
      label: key,
      tone:
        probe.key === key || (probe.prefix !== undefined && key.startsWith(probe.prefix))
          ? "good"
          : "normal",
      title: `key "${key}"`,
    })),
    { maxCells: 40, caption: "stored keys in order — green carries the current probe or prefix" },
  );
}
