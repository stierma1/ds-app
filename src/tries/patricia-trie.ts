import { assertDefined } from "../core/index.ts";
import { compareCodeUnits, TrieBase } from "./base.ts";
import { mergeTrieOptions } from "./options.ts";
import { loadTrieEntries, readTrieEntries } from "./serialization.ts";
import type { TrieOptions } from "./types.ts";

const SENTINEL = 0x10000;
const BITS_PER_SYMBOL = 17;

interface PatriciaLeaf<V> {
  kind: "leaf";
  key: string;
  value: V;
}

interface PatriciaInternal<V> {
  kind: "internal";
  /** Index of the first bit where the two child subtrees disagree. */
  bit: number;
  left: PatriciaNode<V>;
  right: PatriciaNode<V>;
}

type PatriciaNode<V> = PatriciaLeaf<V> | PatriciaInternal<V>;

/**
 * Binary radix (Patricia) trie. Every key is encoded as a sentinel-terminated sequence of 17-bit
 * code units; internal nodes store only the first bit where their child subtrees differ, and each
 * stored key is a leaf. Lookups follow bit tests and then compare the full key at the leaf.
 */
export class PatriciaTrie<V> extends TrieBase<V> {
  private root: PatriciaNode<V> | null = null;

  constructor(options?: TrieOptions) {
    super(options);
  }

  protected override get serializationType(): string {
    return "PatriciaTrie";
  }

  /** O(L): inserts a leaf and one distinguishing internal node. */
  set(key: string, value: V): this {
    const canonical = this.normalize(key);
    assertDefined(value, "value");
    if (this.root === null) {
      this.root = { kind: "leaf", key: canonical, value };
      this._size = 1;
      this.touch();
      return this;
    }

    const leaf = this.findLeaf(canonical);
    if (leaf.key === canonical) {
      leaf.value = value;
      this.touch();
      return this;
    }

    const split = firstDifferenceKeys(canonical, leaf.key);
    let parent: PatriciaInternal<V> | null = null;
    let side: "left" | "right" | null = null;
    let current: PatriciaNode<V> = this.root;
    while (current.kind === "internal" && current.bit < split) {
      parent = current;
      side = keyBit(canonical, current.bit) === 0 ? "left" : "right";
      current = side === "left" ? current.left : current.right;
    }

    const oldSide = keyBit(leaf.key, split);
    const newLeaf: PatriciaLeaf<V> = { kind: "leaf", key: canonical, value };
    const created: PatriciaInternal<V> = {
      kind: "internal",
      bit: split,
      left: oldSide === 0 ? current : newLeaf,
      right: oldSide === 0 ? newLeaf : current,
    };
    if (parent === null) {
      this.root = created;
    } else if (side === "left") {
      parent.left = created;
    } else {
      parent.right = created;
    }
    this._size++;
    this.touch();
    return this;
  }

  /** O(L): walks split bits and compares the reached leaf's full key. */
  get(key: string): V | undefined {
    const canonical = this.normalize(key);
    if (this.root === null) {
      return undefined;
    }
    const leaf = this.findLeaf(canonical);
    return leaf.key === canonical ? leaf.value : undefined;
  }

  /** O(L): membership test. */
  has(key: string): boolean {
    return this.get(key) !== undefined;
  }

  /** O(L): removes the leaf and splices its parent out of the tree. */
  delete(key: string): boolean {
    const canonical = this.normalize(key);
    if (this.root === null) {
      return false;
    }
    let parent: PatriciaInternal<V> | null = null;
    let grand: PatriciaInternal<V> | null = null;
    let side: "left" | "right" | null = null;
    let grandSide: "left" | "right" | null = null;
    let current: PatriciaNode<V> = this.root;
    while (current.kind === "internal") {
      grand = parent;
      grandSide = side;
      parent = current;
      side = keyBit(canonical, current.bit) === 0 ? "left" : "right";
      current = side === "left" ? current.left : current.right;
    }
    if (current.key !== canonical) {
      return false;
    }
    if (parent === null) {
      this.root = null;
    } else {
      const sibling = side === "left" ? parent.right : parent.left;
      if (grand === null) {
        this.root = sibling;
      } else if (grandSide === "left") {
        grand.left = sibling;
      } else {
        grand.right = sibling;
      }
    }
    this._size--;
    this.touch();
    return true;
  }

  /** O(L): true when any stored key starts with `prefix`. */
  startsWith(prefix: string): boolean {
    const canonical = this.normalize(prefix, "prefix");
    if (canonical.length === 0) {
      return this._size > 0;
    }
    if (this.root === null) {
      return false;
    }
    const prefixBits = canonical.length * BITS_PER_SYMBOL;
    let node = this.root;
    while (node.kind === "internal") {
      if (node.bit >= prefixBits) {
        return firstLeaf(node).key.startsWith(canonical);
      }
      node = keyBit(canonical, node.bit) === 0 ? node.left : node.right;
    }
    return node.key.startsWith(canonical);
  }

  /** O(L²): probes progressively shorter prefixes through the bit tree. */
  longestPrefix(key: string): [string, V] | undefined {
    const canonical = this.normalize(key);
    for (let length = canonical.length; length >= 0; length--) {
      const candidate = canonical.slice(0, length);
      const value = this.get(candidate);
      if (value !== undefined) {
        return [candidate, value];
      }
    }
    return undefined;
  }

  /** O(n log n): filters every leaf and returns the matches in lexicographic order. */
  protected override collectEntries(prefix: string): Array<[string, V]> {
    const entries: Array<[string, V]> = [];
    this.forEachLeaf((leaf) => {
      if (leaf.key.startsWith(prefix)) {
        entries.push([leaf.key, leaf.value]);
      }
    });
    entries.sort((a, b) => compareCodeUnits(a[0], b[0]));
    return entries;
  }

  /** O(1): drops the root. */
  override clear(): void {
    this.root = null;
    this._size = 0;
    this.touch();
  }

  /**
   * O(nL): checks cycles, strictly increasing split bits, the first-leaf bit on each side of a
   * split, duplicate or undefined leaves, and the leaf count.
   */
  override validate(): true | string {
    if (this.root === null) {
      return this._size === 0 ? true : "non-empty size with an empty root";
    }
    const seen = new Set<PatriciaNode<V>>();
    const keys = new Set<string>();
    let leaves = 0;
    const stack: Array<{
      node: PatriciaNode<V>;
      ancestorBit: number;
      phase: 0 | 1;
    }> = [{ node: this.root, ancestorBit: -1, phase: 0 }];
    while (stack.length > 0) {
      const frame = stack[stack.length - 1] as {
        node: PatriciaNode<V>;
        ancestorBit: number;
        phase: 0 | 1;
      };
      const node = frame.node;
      if (frame.phase === 0) {
        if (seen.has(node)) {
          return "cycle or shared node detected";
        }
        seen.add(node);
        if (node.kind === "leaf") {
          if (node.value === undefined) {
            return `leaf for ${JSON.stringify(node.key)} has an undefined value`;
          }
          if (keys.has(node.key)) {
            return `duplicate leaf for ${JSON.stringify(node.key)}`;
          }
          keys.add(node.key);
          leaves++;
          stack.pop();
          continue;
        }
        if (!Number.isInteger(node.bit) || node.bit < 0) {
          return "internal node has an invalid split bit";
        }
        if (node.bit <= frame.ancestorBit) {
          return "internal split bits do not strictly increase along a path";
        }
        frame.phase = 1;
        stack.push({
          node: node.right,
          ancestorBit: node.bit,
          phase: 0,
        });
        stack.push({
          node: node.left,
          ancestorBit: node.bit,
          phase: 0,
        });
        continue;
      }
      if (node.kind !== "internal") {
        stack.pop();
        continue;
      }
      const leftLeaf = firstLeaf(node.left);
      const rightLeaf = firstLeaf(node.right);
      if (keyBit(leftLeaf.key, node.bit) !== 0) {
        return "left subtree has a 1 at its parent split bit";
      }
      if (keyBit(rightLeaf.key, node.bit) !== 1) {
        return "right subtree has a 0 at its parent split bit";
      }
      stack.pop();
    }
    if (leaves !== this._size) {
      return `size ${this._size} does not match ${leaves} leaves`;
    }
    return true;
  }

  private findLeaf(key: string): PatriciaLeaf<V> {
    let node = this.root as PatriciaNode<V>;
    while (node.kind === "internal") {
      node = keyBit(key, node.bit) === 0 ? node.left : node.right;
    }
    return node;
  }

  private forEachLeaf(visit: (leaf: PatriciaLeaf<V>) => void): void {
    if (this.root === null) {
      return;
    }
    const stack: Array<PatriciaNode<V>> = [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as PatriciaNode<V>;
      if (node.kind === "leaf") {
        visit(node);
      } else {
        stack.push(node.right, node.left);
      }
    }
  }

  static deserialize<V>(json: unknown, options?: TrieOptions): PatriciaTrie<V> {
    const payload = readTrieEntries<V>(json, "PatriciaTrie");
    const trie = new PatriciaTrie<V>(mergeTrieOptions(payload.options, options));
    loadTrieEntries(trie, payload.entries);
    return trie;
  }
}

function keyBitLength(key: string): number {
  return (key.length + 1) * BITS_PER_SYMBOL;
}

function symbolAt(key: string, symbolIndex: number): number {
  if (symbolIndex < key.length) {
    return key.charCodeAt(symbolIndex);
  }
  return symbolIndex === key.length ? SENTINEL : 0;
}

function keyBit(key: string, index: number): number {
  const symbolIndex = Math.floor(index / BITS_PER_SYMBOL);
  const symbol = symbolAt(key, symbolIndex);
  const shift = BITS_PER_SYMBOL - 1 - (index % BITS_PER_SYMBOL);
  return (symbol >> shift) & 1;
}

function firstDifferenceKeys(left: string, right: string): number {
  const common = Math.min(left.length, right.length);
  for (let index = 0; index < common; index++) {
    const leftCode = left.charCodeAt(index);
    const rightCode = right.charCodeAt(index);
    if (leftCode !== rightCode) {
      return index * BITS_PER_SYMBOL + firstDifferenceBit(leftCode, rightCode);
    }
  }
  if (left.length === right.length) {
    return keyBitLength(left);
  }
  const longer = left.length > right.length ? left : right;
  return common * BITS_PER_SYMBOL +
    firstDifferenceBit(SENTINEL, longer.charCodeAt(common));
}

function firstDifferenceBit(left: number, right: number): number {
  for (let bit = 0; bit < BITS_PER_SYMBOL; bit++) {
    const shift = BITS_PER_SYMBOL - 1 - bit;
    if (((left >> shift) & 1) !== ((right >> shift) & 1)) {
      return bit;
    }
  }
  return BITS_PER_SYMBOL;
}

function firstLeaf<V>(node: PatriciaNode<V>): PatriciaLeaf<V> {
  let current = node;
  while (current.kind === "internal") {
    current = current.left;
  }
  return current;
}
