import { BinaryHeap } from "../../heaps/index.ts";
import type { CompletionSuggestion } from "./types.ts";

interface CompletionLeaf {
  readonly term: string;
  readonly popularity: number;
  readonly df: number;
}

class CompletionNode {
  readonly prefix: string;
  readonly children = new Map<string, CompletionNode>();
  leaf: CompletionLeaf | undefined;
  maxPopularity = -Infinity;
  bestTerm = "";

  constructor(prefix: string) {
    this.prefix = prefix;
  }
}

function isBetter(
  popularity: number,
  term: string,
  bestPopularity: number,
  bestTerm: string,
): boolean {
  if (popularity !== bestPopularity) {
    return popularity > bestPopularity;
  }
  return bestPopularity === -Infinity ? true : term < bestTerm;
}

type Candidate =
  | {
    readonly kind: "node";
    readonly node: CompletionNode;
    readonly popularity: number;
    readonly term: string;
  }
  | {
    readonly kind: "leaf";
    readonly leaf: CompletionLeaf;
    readonly popularity: number;
    readonly term: string;
  };

function compareCandidates(left: Candidate, right: Candidate): number {
  if (left.popularity !== right.popularity) {
    return right.popularity - left.popularity;
  }
  if (left.term !== right.term) {
    return left.term < right.term ? -1 : 1;
  }
  if (left.kind === right.kind) {
    return 0;
  }
  return left.kind === "leaf" ? -1 : 1;
}

/**
 * Character trie over the vocabulary that stores each node's maximum collection frequency and the
 * lexicographically smallest term attaining it. Best-first search with a Part 6 `BinaryHeap`
 * expands only nodes whose popularity bound can still enter the top `k`, so completion returns the
 * most popular prefix matches without walking the whole subtree.
 */
export class CompletionTrie {
  private readonly root = new CompletionNode("");
  private readonly terms = new Map<string, CompletionLeaf>();

  constructor() {
  }

  /** O(length): inserts a vocabulary term; a duplicate term throws `RangeError`. */
  insert(term: string, popularity: number, df: number): this {
    if (typeof term !== "string") {
      throw new TypeError("term must be a string");
    }
    if (!Number.isFinite(popularity) || popularity < 0) {
      throw new RangeError("popularity must be a non-negative finite number");
    }
    if (!Number.isInteger(df) || df < 0) {
      throw new RangeError("df must be a non-negative integer");
    }
    if (this.terms.has(term)) {
      throw new RangeError(`duplicate completion term ${JSON.stringify(term)}`);
    }
    const leaf: CompletionLeaf = { term, popularity, df };
    this.terms.set(term, leaf);
    let node = this.root;
    this.updateNode(node, term, popularity);
    for (const char of term) {
      let child = node.children.get(char);
      if (child === undefined) {
        child = new CompletionNode(node.prefix + char);
        node.children.set(char, child);
      }
      node = child;
      this.updateNode(node, term, popularity);
    }
    node.leaf = leaf;
    return this;
  }

  /** O(1): number of inserted terms. */
  get size(): number {
    return this.terms.size;
  }

  /**
   * O(prefix length + visited nodes · log heap): top completions in descending popularity order,
   * breaking ties lexicographically.
   */
  complete(prefix: string, limit: number): CompletionSuggestion[] {
    if (limit <= 0) {
      return [];
    }
    let node: CompletionNode | undefined = this.root;
    for (const char of prefix) {
      node = node.children.get(char);
      if (node === undefined) {
        return [];
      }
    }
    if (node.maxPopularity === -Infinity) {
      return [];
    }
    const heap = new BinaryHeap<Candidate>(compareCandidates);
    heap.push({
      kind: "node",
      node,
      popularity: node.maxPopularity,
      term: node.bestTerm,
    });
    const results: CompletionSuggestion[] = [];
    while (results.length < limit && !heap.isEmpty()) {
      const candidate = heap.pop() as Candidate;
      if (candidate.kind === "leaf") {
        results.push({
          term: candidate.leaf.term,
          popularity: candidate.leaf.popularity,
          df: candidate.leaf.df,
        });
        continue;
      }
      const current = candidate.node;
      if (current.leaf !== undefined) {
        heap.push({
          kind: "leaf",
          leaf: current.leaf,
          popularity: current.leaf.popularity,
          term: current.leaf.term,
        });
      }
      for (const child of current.children.values()) {
        heap.push({
          kind: "node",
          node: child,
          popularity: child.maxPopularity,
          term: child.bestTerm,
        });
      }
    }
    return results;
  }

  /** O(vocabulary · term length): checks child links and cached subtree bounds. */
  validate(): true | string {
    let leaves = 0;
    const stack: CompletionNode[] = [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as CompletionNode;
      let bestPopularity = -Infinity;
      let bestTerm = "";
      const consider = (popularity: number, term: string): void => {
        if (isBetter(popularity, term, bestPopularity, bestTerm)) {
          bestPopularity = popularity;
          bestTerm = term;
        }
      };
      if (node.leaf !== undefined) {
        leaves++;
        if (!node.leaf.term.startsWith(node.prefix)) {
          return `term ${JSON.stringify(node.leaf.term)} is not under its prefix`;
        }
        if (this.terms.get(node.leaf.term) !== node.leaf) {
          return `term ${JSON.stringify(node.leaf.term)} is not registered`;
        }
        consider(node.leaf.popularity, node.leaf.term);
      }
      for (const [char, child] of node.children) {
        if (child.prefix !== node.prefix + char) {
          return `child edge ${JSON.stringify(char)} has a stale prefix`;
        }
        consider(child.maxPopularity, child.bestTerm);
        stack.push(child);
      }
      if (node.maxPopularity !== bestPopularity || node.bestTerm !== bestTerm) {
        return `subtree bound at prefix ${JSON.stringify(node.prefix)} is stale`;
      }
    }
    if (leaves !== this.terms.size) {
      return `completion trie has ${leaves} leaves but ${this.terms.size} terms`;
    }
    return true;
  }

  private updateNode(
    node: CompletionNode,
    term: string,
    popularity: number,
  ): void {
    if (
      isBetter(popularity, term, node.maxPopularity, node.bestTerm)
    ) {
      node.maxPopularity = popularity;
      node.bestTerm = term;
    }
  }
}
