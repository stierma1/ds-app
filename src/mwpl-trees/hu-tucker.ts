import { PrefixCodeBase } from "./base.ts";
import { alphabeticCodes, readFrequencies } from "./internal.ts";
import type { SymbolKey } from "./types.ts";

interface HuTuckerNode {
  weight: number;
  /** Input index of a leaf (a "square" node), or -1 for a combined ("circle") node. */
  symbol: number;
  left?: HuTuckerNode;
  right?: HuTuckerNode;
}

/**
 * O(n²): optimal alphabetic leaf depths by the Hu–Tucker algorithm (1971).
 *
 * Phase 1 (combination). The working sequence holds leaves ("squares") and combined nodes
 * ("circles"). Two nodes are compatible when no square lies strictly between them. Each step
 * combines the minimum compatible pair, the one with the least weight sum, ties going to the
 * smallest left index and then the smallest right index. The combined node is a circle that takes
 * the left node's position; the right node is removed.
 *
 * Phase 2 (level assignment). The depths of the leaves in the phase-1 tree, which is generally not
 * alphabetic, are the depths of an optimal alphabetic tree.
 *
 * Phase 3 (recombination) is `alphabeticCodes`, which assigns ordered code words to those depths.
 *
 * Each step finds the minimum compatible pair in one right-to-left sweep. The best partner of
 * position `i` is the lightest node of `i+1 … s`, where `s` is the first square after `i`. That
 * range is `{i+1}` when `i+1` is a square, and `{i+1}` plus the range of `i+1` otherwise.
 */
export function huTuckerLengths(weights: readonly number[]): number[] {
  const count = weights.length;
  if (count === 0) {
    throw new RangeError("at least one symbol is required");
  }
  if (count === 1) {
    return [1];
  }

  const sequence: HuTuckerNode[] = weights.map((weight, symbol) => ({ weight, symbol }));
  while (sequence.length > 1) {
    let bestLeft = -1;
    let bestRight = -1;
    let bestSum = Number.POSITIVE_INFINITY;
    let partner = -1;
    for (let left = sequence.length - 2; left >= 0; left--) {
      const next = left + 1;
      const node = sequence[next] as HuTuckerNode;
      if (
        node.symbol >= 0 ||
        partner < 0 ||
        node.weight <= (sequence[partner] as HuTuckerNode).weight
      ) {
        partner = next;
      }
      const sum = (sequence[left] as HuTuckerNode).weight + (sequence[partner] as HuTuckerNode).weight;
      if (sum <= bestSum) {
        bestSum = sum;
        bestLeft = left;
        bestRight = partner;
      }
    }
    const left = sequence[bestLeft] as HuTuckerNode;
    const right = sequence[bestRight] as HuTuckerNode;
    sequence[bestLeft] = { weight: left.weight + right.weight, symbol: -1, left, right };
    sequence.splice(bestRight, 1);
  }

  const root = sequence[0] as HuTuckerNode;
  const lengths = new Array<number>(count).fill(0);
  const stack: Array<[HuTuckerNode, number]> = [[root, 0]];
  while (stack.length > 0) {
    const [node, depth] = stack.pop() as [HuTuckerNode, number];
    if (node.symbol >= 0) {
      lengths[node.symbol] = depth;
    } else {
      if (node.left !== undefined) {
        stack.push([node.left, depth + 1]);
      }
      if (node.right !== undefined) {
        stack.push([node.right, depth + 1]);
      }
    }
  }
  return lengths;
}

/**
 * Hu–Tucker optimal alphabetic code. The left-to-right order of the supplied frequency map is the
 * required order of the symbols; codes preserve that order lexicographically.
 *
 * Runs the three phases of the Hu–Tucker algorithm: combination of minimum compatible pairs, level
 * assignment, and recombination into an alphabetic tree. `GarsiaWachsCode` reaches the same optimum
 * with a simpler rule.
 */
export class HuTuckerCode<S extends SymbolKey = string> extends PrefixCodeBase<S> {
  constructor(frequencies: ReadonlyMap<S, number>) {
    const { symbols, weights } = readFrequencies(frequencies);
    const lengths = huTuckerLengths(weights);
    super(symbols, frequencies, alphabeticCodes(lengths));
  }

  /** O(n²): constructs an optimal alphabetic code. */
  static fromFrequencies<S extends SymbolKey = string>(
    frequencies: ReadonlyMap<S, number>,
  ): HuTuckerCode<S> {
    return new HuTuckerCode<S>(frequencies);
  }
}
