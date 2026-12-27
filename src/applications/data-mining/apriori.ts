import { HashMap, mix32 } from "../../hash-tables/index.ts";
import {
  compareFrequentItems,
  compareItemsets,
  frequentItemKey,
  itemsetKey,
  materializeItemset,
  normalizeFrequentItem,
  normalizeTransactions,
  resolveFrequentOptions,
} from "./common.ts";
import type {
  AprioriOptions,
  FrequentItem,
  FrequentItemset,
} from "./types.ts";

interface Candidate {
  readonly items: number[];
  count: number;
}

interface HashLeaf {
  readonly leaf: true;
  readonly candidates: Candidate[];
  stamp: number;
}

interface HashInternal {
  readonly leaf: false;
  readonly children: Array<HashNode | undefined>;
}

type HashNode = HashLeaf | HashInternal;

function itemBucket(item: number, branchFactor: number): number {
  return mix32((item + 1) >>> 0) % branchFactor;
}

/**
 * Classic Apriori hash tree over fixed-size candidate itemsets. Internal nodes partition candidates
 * by hashing item `depth` into `branchFactor` buckets; leaves hold candidate lists. Counting a
 * transaction walks only buckets reachable from the transaction's items, and stamps each leaf so a
 * candidate is checked at most once per transaction.
 */
class CandidateHashTree {
  private readonly root: HashInternal;
  private readonly depth: number;
  private readonly branchFactor: number;

  constructor(depth: number, branchFactor: number, candidates: Candidate[]) {
    this.depth = depth;
    this.branchFactor = branchFactor;
    this.root = { leaf: false, children: new Array(branchFactor) };
    for (const candidate of candidates) {
      this.insert(candidate.items, candidate);
    }
  }

  private insert(items: readonly number[], candidate: Candidate): void {
    let node: HashNode = this.root;
    for (let level = 0; level < this.depth; level++) {
      if (node.leaf) {
        throw new Error("hash tree depth mismatch");
      }
      const bucket = itemBucket(items[level] as number, this.branchFactor);
      const isLeaf = level === this.depth - 1;
      let child: HashNode | undefined = node.children[bucket];
      if (child === undefined) {
        child = isLeaf
          ? { leaf: true, candidates: [], stamp: 0 }
          : { leaf: false, children: new Array(this.branchFactor) };
        node.children[bucket] = child;
      }
      node = child;
    }
    if (!node.leaf) {
      throw new Error("hash tree depth mismatch");
    }
    node.candidates.push(candidate);
  }

  countTransaction(transaction: readonly number[], stamp: number): void {
    this.countNode(this.root, 0, transaction, 0, stamp);
  }

  private countNode(
    node: HashNode,
    level: number,
    transaction: readonly number[],
    start: number,
    stamp: number,
  ): void {
    if (node.leaf) {
      if (node.stamp === stamp) {
        return;
      }
      node.stamp = stamp;
      for (const candidate of node.candidates) {
        if (isSubset(candidate.items, transaction)) {
          candidate.count++;
        }
      }
      return;
    }
    const needed = this.depth - level;
    const lastStart = transaction.length - needed;
    for (let index = start; index <= lastStart; index++) {
      const bucket = itemBucket(
        transaction[index] as number,
        this.branchFactor,
      );
      const child = node.children[bucket];
      if (child !== undefined) {
        this.countNode(child, level + 1, transaction, index + 1, stamp);
      }
    }
  }
}

/** O(|candidate| + |transaction|): two-pointer subset test on sorted internal item ids. */
function isSubset(
  candidate: readonly number[],
  transaction: readonly number[],
): boolean {
  let left = 0;
  let right = 0;
  while (left < candidate.length && right < transaction.length) {
    const wanted = candidate[left] as number;
    const available = transaction[right] as number;
    if (wanted === available) {
      left++;
      right++;
    } else if (wanted > available) {
      right++;
    } else {
      return false;
    }
  }
  return left === candidate.length;
}

/** O(k²): checks that every (k-1)-subset of `candidate` is present in `previous`. */
function allSubsetsFrequent(
  candidate: readonly number[],
  previous: HashMap<string, boolean>,
): boolean {
  const size = candidate.length;
  if (size <= 1) {
    return true;
  }
  for (let skip = 0; skip < size; skip++) {
    const subset = new Array<number>(size - 1);
    let out = 0;
    for (let index = 0; index < size; index++) {
      if (index !== skip) {
        subset[out++] = candidate[index] as number;
      }
    }
    if (!previous.has(itemsetKey(subset))) {
      return false;
    }
  }
  return true;
}

/** Generates size-`k` candidates from sorted frequent size-(`k-1`) itemsets. */
function generateCandidates(
  previous: readonly Candidate[],
  previousIndex: HashMap<string, boolean>,
): Candidate[] {
  const candidates: Candidate[] = [];
  const count = previous.length;
  if (count === 0) {
    return candidates;
  }
  const size = (previous[0] as Candidate).items.length;
  for (let left = 0; left < count; left++) {
    const a = previous[left] as Candidate;
    for (let right = left + 1; right < count; right++) {
      const b = previous[right] as Candidate;
      let samePrefix = true;
      for (let index = 0; index < size - 1; index++) {
        if (a.items[index] !== b.items[index]) {
          samePrefix = false;
          break;
        }
      }
      if (!samePrefix) {
        break;
      }
      const lastA = a.items[size - 1] as number;
      const lastB = b.items[size - 1] as number;
      if (lastA >= lastB) {
        continue;
      }
      const candidate = [...a.items, lastB];
      if (allSubsetsFrequent(candidate, previousIndex)) {
        candidates.push({ items: candidate, count: 0 });
      }
    }
  }
  return candidates;
}

interface ItemDictionary {
  readonly idByItem: HashMap<FrequentItem, number>;
  readonly items: FrequentItem[];
  readonly counts: number[];
  readonly denseTransactions: number[][];
}

function buildDictionary(
  transactions: readonly FrequentItem[][],
): ItemDictionary {
  const keyByItem = new HashMap<FrequentItem, number>();
  const originalByKey = new HashMap<string, FrequentItem>();
  for (const transaction of transactions) {
    for (const item of transaction) {
      const key = frequentItemKey(item);
      if (!originalByKey.has(key)) {
        originalByKey.set(key, normalizeFrequentItem(item));
      }
    }
  }
  const unique = originalByKey.toArray().map(([, item]) => item);
  unique.sort(compareFrequentItems);
  const idByItem = new HashMap<FrequentItem, number>();
  const idByKey = new HashMap<string, number>();
  const counts = new Array<number>(unique.length).fill(0);
  for (let index = 0; index < unique.length; index++) {
    const item = unique[index] as FrequentItem;
    idByItem.set(item, index);
    idByKey.set(frequentItemKey(item), index);
  }
  for (const transaction of transactions) {
    for (const item of transaction) {
      const id = idByKey.get(frequentItemKey(item));
      if (id !== undefined) {
        counts[id] = (counts[id] as number) + 1;
      }
    }
  }
  const denseTransactions = transactions.map((transaction) =>
    transaction.map((item) => idByItem.get(item) as number)
  );
  return { idByItem, items: unique, counts, denseTransactions };
}

/**
 * Apriori frequent-itemset miner with a hash-tree candidate counter.
 *
 * Items are normalized to a canonical order and assigned dense ids; transactions are sorted and
 * deduplicated. Candidate size-`k` itemsets are generated by prefix joining frequent size-(`k-1`)
 * itemsets, pruned by the downward-closure property using a Part 8 `HashMap`, stored in a hash
 * tree, and counted in one pass per level. Results are sorted by size and then canonical item order.
 *
 * Cost is one transaction scan per level, visiting only hash-tree nodes reachable from each
 * transaction's items, plus O(candidates · k²) candidate generation and pruning.
 */
export function apriori(
  transactions: Iterable<Iterable<FrequentItem>>,
  options?: AprioriOptions,
): FrequentItemset[] {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const branchFactor = options?.branchFactor ?? 8;
  if (typeof branchFactor !== "number" || !Number.isInteger(branchFactor)) {
    throw new TypeError("branchFactor must be an integer");
  }
  if (branchFactor < 2) {
    throw new RangeError("branchFactor must be at least 2");
  }
  const normalized = normalizeTransactions(transactions);
  const transactionCount = normalized.transactionCount;
  const resolved = resolveFrequentOptions(options, transactionCount);
  if (transactionCount === 0 || resolved.maxLength < 1) {
    return [];
  }
  const dictionary = buildDictionary(normalized.transactions);
  const results: FrequentItemset[] = [];

  let previous: Candidate[] = [];
  for (let id = 0; id < dictionary.items.length; id++) {
    const count = dictionary.counts[id] as number;
    if (count >= resolved.minCount) {
      const candidate: Candidate = { items: [id], count };
      previous.push(candidate);
      results.push(
        materializeItemset(
          [dictionary.items[id] as FrequentItem],
          count,
          transactionCount,
        ),
      );
    }
  }

  let size = 2;
  const stampBase = 0;
  while (
    previous.length > 0 &&
    size <= resolved.maxLength &&
    size <= dictionary.items.length
  ) {
    const previousIndex = new HashMap<string, boolean>();
    for (const candidate of previous) {
      previousIndex.set(itemsetKey(candidate.items), true);
    }
    const candidates = generateCandidates(previous, previousIndex);
    if (candidates.length === 0) {
      break;
    }
    const tree = new CandidateHashTree(size, branchFactor, candidates);
    const transactions = dictionary.denseTransactions;
    for (let index = 0; index < transactions.length; index++) {
      const transaction = transactions[index] as number[];
      if (transaction.length < size) {
        continue;
      }
      tree.countTransaction(transaction, stampBase + index + 1);
    }
    const next: Candidate[] = [];
    for (const candidate of candidates) {
      if (candidate.count >= resolved.minCount) {
        next.push(candidate);
        const items = candidate.items.map(
          (id) => dictionary.items[id] as FrequentItem,
        );
        results.push(
          materializeItemset(items, candidate.count, transactionCount),
        );
      }
    }
    previous = next;
    size++;
  }

  results.sort(compareItemsets);
  return results;
}
