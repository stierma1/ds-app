import { HashMap } from "../../hash-tables/index.ts";
import { SinglyLinkedList } from "../../lists/index.ts";
import { StandardTrie } from "../../tries/index.ts";
import {
  compareItemsets,
  frequentItemKey,
  materializeItemset,
  normalizeTransactions,
  resolveFrequentOptions,
} from "./common.ts";
import type {
  FrequentItem,
  FrequentItemset,
  FpGrowthOptions,
} from "./types.ts";

interface FPTreeNode {
  /** Internal item id; `-1` for the virtual root. */
  readonly item: number;
  count: number;
  readonly parent: FPTreeNode | null;
  readonly children: FPTreeNode[];
  /** Prefix path key in the Part 22 `StandardTrie`. */
  readonly key: string;
}

interface FPTree {
  readonly root: FPTreeNode;
  readonly paths: StandardTrie<FPTreeNode>;
  readonly header: HashMap<number, SinglyLinkedList<FPTreeNode>>;
  readonly totals: HashMap<number, number>;
}

interface WeightedTransaction {
  readonly items: readonly number[];
  readonly weight: number;
}

interface ItemDictionary {
  readonly items: FrequentItem[];
  readonly counts: number[];
  readonly idByKey: HashMap<string, number>;
  readonly transactionIds: number[][];
}

function buildDictionary(
  transactions: readonly FrequentItem[][],
): ItemDictionary {
  const originalByKey = new HashMap<string, FrequentItem>();
  const keys: string[] = [];
  for (const transaction of transactions) {
    for (const item of transaction) {
      const key = frequentItemKey(item);
      if (!originalByKey.has(key)) {
        originalByKey.set(key, item);
        keys.push(key);
      }
    }
  }
  const entries = keys.map((key) => ({
    key,
    item: originalByKey.get(key) as FrequentItem,
  }));
  entries.sort((a, b) => {
    if (typeof a.item === "number" && typeof b.item === "number") {
      return (a.item as number) < (b.item as number)
        ? -1
        : (a.item as number) > (b.item as number)
        ? 1
        : 0;
    }
    if (typeof a.item === "number") {
      return -1;
    }
    if (typeof b.item === "number") {
      return 1;
    }
    return (a.item as string) < (b.item as string)
      ? -1
      : (a.item as string) > (b.item as string)
      ? 1
      : 0;
  });
  const items = entries.map((entry) => entry.item);
  const idByKey = new HashMap<string, number>();
  const counts = new Array<number>(items.length).fill(0);
  for (let index = 0; index < entries.length; index++) {
    idByKey.set((entries[index] as { key: string }).key, index);
  }
  for (const transaction of transactions) {
    for (const item of transaction) {
      const id = idByKey.get(frequentItemKey(item));
      if (id !== undefined) {
        counts[id] = (counts[id] as number) + 1;
      }
    }
  }
  const transactionIds = transactions.map((transaction) =>
    transaction.map((item) => idByKey.get(frequentItemKey(item)) as number)
  );
  return { items, counts, idByKey, transactionIds };
}

function makeRoot(): FPTreeNode {
  return { item: -1, count: 0, parent: null, children: [], key: "" };
}

/**
 * Builds an FP-tree from weighted transactions. Items with total weighted support below `minCount`
 * are dropped; surviving items are ordered by descending support, ties by canonical item order.
 * Each root-to-node path is indexed in a Part 22 `StandardTrie`, and every occurrence of an item is
 * linked from that item's Part 1 `SinglyLinkedList` header list.
 */
function buildFPTree(
  transactions: readonly WeightedTransaction[],
  minCount: number,
): FPTree {
  const totals = new HashMap<number, number>();
  for (const transaction of transactions) {
    for (const item of transaction.items) {
      const previous = totals.get(item) ?? 0;
      totals.set(item, previous + transaction.weight);
    }
  }
  const frequentIds = totals.toArray()
    .filter(([, count]) => count >= minCount)
    .map(([item]) => item);
  frequentIds.sort((a, b) => {
    const countA = totals.get(a) as number;
    const countB = totals.get(b) as number;
    if (countA !== countB) {
      return countB - countA;
    }
    return a - b;
  });
  const rank = new Map<number, number>();
  for (let index = 0; index < frequentIds.length; index++) {
    rank.set(frequentIds[index] as number, index);
  }

  const root = makeRoot();
  const paths = new StandardTrie<FPTreeNode>();
  const header = new HashMap<number, SinglyLinkedList<FPTreeNode>>();

  for (const transaction of transactions) {
    const ordered: number[] = [];
    for (const item of transaction.items) {
      if (rank.has(item)) {
        ordered.push(item);
      }
    }
    if (ordered.length === 0) {
      continue;
    }
    ordered.sort(
      (a, b) => (rank.get(a) as number) - (rank.get(b) as number),
    );
    let parent = root;
    let parentKey = "";
    for (const item of ordered) {
      const key = `${parentKey}${item}|`;
      let node = paths.get(key);
      if (node === undefined) {
        node = {
          item,
          count: 0,
          parent,
          children: [],
          key,
        };
        paths.set(key, node);
        parent.children.push(node);
        let list = header.get(item);
        if (list === undefined) {
          list = new SinglyLinkedList<FPTreeNode>();
          header.set(item, list);
        }
        list.unshift(node);
      }
      node.count += transaction.weight;
      parent = node;
      parentKey = key;
    }
  }
  return { root, paths, header, totals };
}

/** O(nodes): true when the tree below `root` is a single unbranched path. */
function singlePath(root: FPTreeNode): FPTreeNode[] | undefined {
  const path: FPTreeNode[] = [];
  let node = root;
  while (node.children.length === 1) {
    node = node.children[0] as FPTreeNode;
    path.push(node);
  }
  if (node.children.length > 1) {
    return undefined;
  }
  return path;
}

interface MiningContext {
  readonly dictionary: ItemDictionary;
  readonly transactionCount: number;
  readonly minCount: number;
  readonly maxLength: number;
  readonly results: FrequentItemset[];
}

function emit(context: MiningContext, ids: readonly number[], count: number): void {
  const sorted = [...ids].sort((a, b) => a - b);
  const items = sorted.map(
    (id) => context.dictionary.items[id] as FrequentItem,
  );
  context.results.push(
    materializeItemset(items, count, context.transactionCount),
  );
}

/**
 * Emits every non-empty subset of a single FP-tree path combined with `prefix`, limited by
 * `maxLength`. On an unbranched path with node counts `c0 >= c1 >= ...`, the support of a subset is
 * the count of its deepest node because every transaction through that node includes its ancestors.
 */
function mineSinglePath(
  context: MiningContext,
  prefix: readonly number[],
  path: readonly FPTreeNode[],
): void {
  const limit = Math.min(
    path.length,
    context.maxLength - prefix.length,
  );
  if (limit <= 0) {
    return;
  }
  const chosen: number[] = [];
  const visit = (start: number): void => {
    if (chosen.length > 0) {
      const deepest = chosen[chosen.length - 1] as number;
      const count = (path[deepest] as FPTreeNode).count;
      emit(context, [...prefix, ...chosen.map((index) => (path[index] as FPTreeNode).item)], count);
    }
    if (chosen.length >= limit) {
      return;
    }
    for (let index = start; index < path.length; index++) {
      chosen.push(index);
      visit(index + 1);
      chosen.pop();
    }
  };
  visit(0);
}

/** Builds the conditional pattern base of `item` from its header occurrences. */
function conditionalTransactions(
  tree: FPTree,
  item: number,
): WeightedTransaction[] {
  const occurrences = tree.header.get(item);
  if (occurrences === undefined) {
    return [];
  }
  const result: WeightedTransaction[] = [];
  for (const node of occurrences) {
    const path: number[] = [];
    let ancestor = node.parent;
    while (ancestor !== null && ancestor.item !== -1) {
      path.push(ancestor.item);
      ancestor = ancestor.parent;
    }
    if (path.length > 0) {
      result.push({ items: path, weight: node.count });
    }
  }
  return result;
}

function mineTree(
  context: MiningContext,
  tree: FPTree,
  prefix: readonly number[],
): void {
  const path = singlePath(tree.root);
  if (path !== undefined) {
    if (path.length > 0) {
      mineSinglePath(context, prefix, path);
    }
    return;
  }
  // Process header items from least to most frequent; ancestor extensions are always more frequent
  // in the current tree, so each itemset is produced exactly once.
  const headerItems = tree.header.toArray().map(([item]) => item);
  headerItems.sort((a, b) => {
    const countA = tree.totals.get(a) as number;
    const countB = tree.totals.get(b) as number;
    if (countA !== countB) {
      return countA - countB;
    }
    return a - b;
  });
  for (const item of headerItems) {
    const count = tree.totals.get(item) ?? 0;
    const nextPrefix = [...prefix, item];
    if (nextPrefix.length > context.maxLength) {
      continue;
    }
    emit(context, nextPrefix, count);
    if (nextPrefix.length === context.maxLength) {
      continue;
    }
    const conditional = conditionalTransactions(tree, item);
    if (conditional.length === 0) {
      continue;
    }
    const conditionalTree = buildFPTree(conditional, context.minCount);
    if (conditionalTree.root.children.length === 0) {
      continue;
    }
    mineTree(context, conditionalTree, nextPrefix);
  }
}

/**
 * FP-growth frequent-itemset miner.
 *
 * Transactions are inserted into an FP-tree: a Part 22 `StandardTrie` keyed by item-path prefixes,
 * with each item's occurrences chained through a Part 1 `SinglyLinkedList`. Items are ordered by
 * descending frequency. Mining reads each item's conditional pattern base from the header links,
 * builds a conditional FP-tree from items meeting the support threshold, and recurses. A tree that
 * is a single root-to-leaf path is enumerated directly. Transaction data is scanned twice (count
 * and build), and mining is output-sensitive; candidate itemsets are never generated.
 */
export function fpGrowth(
  transactions: Iterable<Iterable<FrequentItem>>,
  options?: FpGrowthOptions,
): FrequentItemset[] {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const normalized = normalizeTransactions(transactions);
  const transactionCount = normalized.transactionCount;
  const resolved = resolveFrequentOptions(options, transactionCount);
  if (transactionCount === 0 || resolved.maxLength < 1) {
    return [];
  }
  const dictionary = buildDictionary(normalized.transactions);
  const weighted: WeightedTransaction[] = dictionary.transactionIds.map(
    (items) => ({ items, weight: 1 }),
  );
  const tree = buildFPTree(weighted, resolved.minCount);
  const context: MiningContext = {
    dictionary,
    transactionCount,
    minCount: resolved.minCount,
    maxLength: resolved.maxLength,
    results: [],
  };
  mineTree(context, tree, []);
  context.results.sort(compareItemsets);
  return context.results;
}
