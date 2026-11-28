import { assertDefined } from "../core/index.ts";
import { compareCodeUnits, TrieBase } from "./base.ts";
import { loadTrieEntries, readTrieEntries } from "./serialization.ts";
import type { TrieOptions } from "./types.ts";

const SENTINEL = 0x10000;
const BITS_PER_SYMBOL = 17;

interface PatriciaLeaf<V> {
  kind: "leaf";
  key: string;
  bits: number[];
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
    const bits = encodeKey(canonical);
    if (this.root === null) {
      this.root = { kind: "leaf", key: canonical, bits, value };
      this._size = 1;
      this.touch();
      return this;
    }

    const leaf = this.findLeaf(bits);
    if (leaf.key === canonical) {
      leaf.value = value;
      this.touch();
      return this;
    }

    const split = firstDifference(bits, leaf.bits);
    let parent: PatriciaInternal<V> | null = null;
    let side: "left" | "right" | null = null;
    let current: PatriciaNode<V> = this.root;
    while (current.kind === "internal" && current.bit < split) {
      parent = current;
      side = bitAt(bits, current.bit) === 0 ? "left" : "right";
      current = side === "left" ? current.left : current.right;
    }

    const oldSide = bitAt(leaf.bits, split);
    const newLeaf: PatriciaLeaf<V> = { kind: "leaf", key: canonical, bits, value };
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
    if (this.root === null) {
      return undefined;
    }
    const canonical = this.normalize(key);
    const leaf = this.findLeaf(encodeKey(canonical));
    return leaf.key === canonical ? leaf.value : undefined;
  }

  /** O(L): membership test. */
  has(key: string): boolean {
    return this.get(key) !== undefined;
  }

  /** O(L): removes the leaf and splices its parent out of the tree. */
  delete(key: string): boolean {
    if (this.root === null) {
      return false;
    }
    const canonical = this.normalize(key);
    const bits = encodeKey(canonical);
    let parent: PatriciaInternal<V> | null = null;
    let grand: PatriciaInternal<V> | null = null;
    let side: "left" | "right" | null = null;
    let grandSide: "left" | "right" | null = null;
    let current: PatriciaNode<V> = this.root;
    while (current.kind === "internal") {
      grand = parent;
      grandSide = side;
      parent = current;
      side = bitAt(bits, current.bit) === 0 ? "left" : "right";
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
    let found = false;
    this.forEachLeaf((leaf) => {
      if (!found && leaf.key.startsWith(canonical)) {
        found = true;
      }
    });
    return found;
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

  /** O(nL): verifies bit order, leaf encodings, split sides, cycles, and the terminal count. */
  override validate(): true | string {
    if (this.root === null) {
      return this._size === 0 ? true : "non-empty size with an empty root";
    }
    const seen = new Set<PatriciaNode<V>>();
    const keys = new Set<string>();
    let leaves = 0;
    const visit = (node: PatriciaNode<V>, ancestorBit: number): true | string => {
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
        const expected = encodeKey(node.key);
        if (!sameBits(expected, node.bits)) {
          return `leaf for ${JSON.stringify(node.key)} has a stale bit encoding`;
        }
        leaves++;
        return true;
      }
      if (!Number.isInteger(node.bit) || node.bit < 0) {
        return "internal node has an invalid split bit";
      }
      if (node.bit <= ancestorBit) {
        return "internal split bits do not strictly increase along a path";
      }
      const leftResult = visit(node.left, node.bit);
      if (leftResult !== true) {
        return leftResult;
      }
      const rightResult = visit(node.right, node.bit);
      if (rightResult !== true) {
        return rightResult;
      }
      const leftLeaf = firstLeaf(node.left);
      const rightLeaf = firstLeaf(node.right);
      if (bitAt(leftLeaf.bits, node.bit) !== 0) {
        return "left subtree has a 1 at its parent split bit";
      }
      if (bitAt(rightLeaf.bits, node.bit) !== 1) {
        return "right subtree has a 0 at its parent split bit";
      }
      return true;
    };
    const result = visit(this.root, -1);
    if (result !== true) {
      return result;
    }
    if (leaves !== this._size) {
      return `size ${this._size} does not match ${leaves} leaves`;
    }
    return true;
  }

  private findLeaf(bits: number[]): PatriciaLeaf<V> {
    let node = this.root as PatriciaNode<V>;
    while (node.kind === "internal") {
      node = bitAt(bits, node.bit) === 0 ? node.left : node.right;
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
    const trie = new PatriciaTrie<V>({ ...payload.options, ...options });
    loadTrieEntries(trie, payload.entries);
    return trie;
  }
}

function encodeKey(key: string): number[] {
  const bits: number[] = [];
  for (let index = 0; index < key.length; index++) {
    appendSymbol(bits, key.charCodeAt(index));
  }
  appendSymbol(bits, SENTINEL);
  return bits;
}

function appendSymbol(bits: number[], symbol: number): void {
  for (let shift = BITS_PER_SYMBOL - 1; shift >= 0; shift--) {
    bits.push((symbol >> shift) & 1);
  }
}

function bitAt(bits: readonly number[], index: number): number {
  return bits[index] ?? 0;
}

function firstDifference(left: readonly number[], right: readonly number[]): number {
  const limit = Math.min(left.length, right.length);
  let index = 0;
  while (index < limit && left[index] === right[index]) {
    index++;
  }
  if (index === limit && left.length !== right.length) {
    return index;
  }
  return index;
}

function sameBits(left: readonly number[], right: readonly number[]): boolean {
  if (left.length !== right.length) {
    return false;
  }
  for (let index = 0; index < left.length; index++) {
    if (left[index] !== right[index]) {
      return false;
    }
  }
  return true;
}

function firstLeaf<V>(node: PatriciaNode<V>): PatriciaLeaf<V> {
  let current = node;
  while (current.kind === "internal") {
    current = current.left;
  }
  return current;
}
