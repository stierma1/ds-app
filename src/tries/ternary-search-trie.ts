import { assertDefined } from "../core/index.ts";
import { compareCodeUnits, TrieBase } from "./base.ts";
import { loadTrieEntries, readTrieEntries } from "./serialization.ts";
import type { TrieOptions } from "./types.ts";

interface TernaryNode<V> {
  char: string;
  value: V | undefined;
  left: TernaryNode<V> | null;
  mid: TernaryNode<V> | null;
  right: TernaryNode<V> | null;
}

/**
 * Ternary search trie: each node holds one character, with left/equal/right children. The
 * left/right links form a binary search tree over the character at that key position; the mid link
 * advances to the next position.
 */
export class TernarySearchTrie<V> extends TrieBase<V> {
  private root: TernaryNode<V> | null = null;
  private emptyValue: V | undefined = undefined;

  constructor(options?: TrieOptions) {
    super(options);
  }

  protected override get serializationType(): string {
    return "TernarySearchTrie";
  }

  /** O(L log σ) average, O(L·σ) worst: inserts or replaces `key`. */
  set(key: string, value: V): this {
    const canonical = this.normalize(key);
    assertDefined(value, "value");
    if (canonical.length === 0) {
      if (this.emptyValue === undefined) {
        this._size++;
      }
      this.emptyValue = value;
      this.touch();
      return this;
    }
    const [root, added] = this.insert(this.root, canonical, 0, value);
    this.root = root;
    if (added) {
      this._size++;
    }
    this.touch();
    return this;
  }

  /** O(L log σ) average: exact lookup. */
  get(key: string): V | undefined {
    const canonical = this.normalize(key);
    if (canonical.length === 0) {
      return this.emptyValue;
    }
    let node = this.root;
    let index = 0;
    while (node !== null) {
      const comparison = compareCodeUnits(canonical[index] as string, node.char);
      if (comparison < 0) {
        node = node.left;
      } else if (comparison > 0) {
        node = node.right;
      } else if (index === canonical.length - 1) {
        return node.value;
      } else {
        index++;
        node = node.mid;
      }
    }
    return undefined;
  }

  /** O(L log σ) average: membership test. */
  has(key: string): boolean {
    return this.get(key) !== undefined;
  }

  /** O(L log σ) average: removes `key` and prunes empty nodes. */
  delete(key: string): boolean {
    const canonical = this.normalize(key);
    if (canonical.length === 0) {
      if (this.emptyValue === undefined) {
        return false;
      }
      this.emptyValue = undefined;
      this._size--;
      this.touch();
      return true;
    }
    const [root, removed] = this.deleteNode(this.root, canonical, 0);
    if (!removed) {
      return false;
    }
    this.root = root;
    this._size--;
    this.touch();
    return true;
  }

  /** O(L log σ) average: true when at least one key starts with `prefix`. */
  startsWith(prefix: string): boolean {
    const canonical = this.normalize(prefix, "prefix");
    if (canonical.length === 0) {
      return this._size > 0;
    }
    let node = this.root;
    let index = 0;
    while (node !== null) {
      const comparison = compareCodeUnits(canonical[index] as string, node.char);
      if (comparison < 0) {
        node = node.left;
      } else if (comparison > 0) {
        node = node.right;
      } else if (index === canonical.length - 1) {
        return node.value !== undefined || node.mid !== null;
      } else {
        index++;
        node = node.mid;
      }
    }
    return false;
  }

  /** O(L log σ) average: the longest stored key that is a prefix of `key`. */
  longestPrefix(key: string): [string, V] | undefined {
    const canonical = this.normalize(key);
    let best: [string, V] | undefined =
      this.emptyValue === undefined ? undefined : ["", this.emptyValue];
    let node = this.root;
    let index = 0;
    while (node !== null && index < canonical.length) {
      const comparison = compareCodeUnits(canonical[index] as string, node.char);
      if (comparison < 0) {
        node = node.left;
      } else if (comparison > 0) {
        node = node.right;
      } else {
        if (node.value !== undefined) {
          best = [canonical.slice(0, index + 1), node.value];
        }
        index++;
        node = node.mid;
      }
    }
    return best;
  }

  /** O(L log σ + k): locates the prefix node and walks the equal subtree in order. */
  protected override collectEntries(prefix: string): Array<[string, V]> {
    const entries: Array<[string, V]> = [];
    if (prefix.length === 0) {
      if (this.emptyValue !== undefined) {
        entries.push(["", this.emptyValue]);
      }
      this.collectFrom(this.root, "", entries);
      return entries;
    }

    let node = this.root;
    let index = 0;
    let base = "";
    while (node !== null && index < prefix.length) {
      const comparison = compareCodeUnits(prefix[index] as string, node.char);
      if (comparison < 0) {
        node = node.left;
      } else if (comparison > 0) {
        node = node.right;
      } else {
        base += node.char;
        index++;
        if (index === prefix.length) {
          if (node.value !== undefined) {
            entries.push([base, node.value]);
          }
          this.collectFrom(node.mid, base, entries);
          return entries;
        }
        node = node.mid;
      }
    }
    return entries;
  }

  /** O(1): drops the tree and the empty key. */
  override clear(): void {
    this.root = null;
    this.emptyValue = undefined;
    this._size = 0;
    this.touch();
  }

  /** O(n): checks the per-position BST bounds, pruned nodes, cycles, and the terminal count. */
  override validate(): true | string {
    const seen = new Set<TernaryNode<V>>();
    let terminals = this.emptyValue === undefined ? 0 : 1;
    const visit = (
      node: TernaryNode<V> | null,
      lower: string | null,
      upper: string | null,
    ): true | string => {
      if (node === null) {
        return true;
      }
      if (seen.has(node)) {
        return "cycle or shared node detected";
      }
      seen.add(node);
      if (node.char.length !== 1) {
        return `node character ${JSON.stringify(node.char)} is not a single code unit`;
      }
      if (lower !== null && compareCodeUnits(node.char, lower) <= 0) {
        return "ternary search tree ordering is violated";
      }
      if (upper !== null && compareCodeUnits(node.char, upper) >= 0) {
        return "ternary search tree ordering is violated";
      }
      if (
        node.value === undefined &&
        node.left === null &&
        node.mid === null &&
        node.right === null
      ) {
        return "leaf node has no value";
      }
      if (node.value !== undefined) {
        terminals++;
      }
      const left = visit(node.left, lower, node.char);
      if (left !== true) {
        return left;
      }
      const mid = visit(node.mid, null, null);
      if (mid !== true) {
        return mid;
      }
      return visit(node.right, node.char, upper);
    };
    const result = visit(this.root, null, null);
    if (result !== true) {
      return result;
    }
    if (terminals !== this._size) {
      return `size ${this._size} does not match ${terminals} terminals`;
    }
    return true;
  }

  private insert(
    node: TernaryNode<V> | null,
    key: string,
    index: number,
    value: V,
  ): [TernaryNode<V>, boolean] {
    const char = key[index] as string;
    if (node === null) {
      const created: TernaryNode<V> = {
        char,
        value: undefined,
        left: null,
        mid: null,
        right: null,
      };
      if (index === key.length - 1) {
        created.value = value;
        return [created, true];
      }
      const [mid, added] = this.insert(null, key, index + 1, value);
      created.mid = mid;
      return [created, added];
    }

    const comparison = compareCodeUnits(char, node.char);
    if (comparison < 0) {
      const [left, added] = this.insert(node.left, key, index, value);
      node.left = left;
      return [node, added];
    }
    if (comparison > 0) {
      const [right, added] = this.insert(node.right, key, index, value);
      node.right = right;
      return [node, added];
    }
    if (index === key.length - 1) {
      const added = node.value === undefined;
      node.value = value;
      return [node, added];
    }
    const [mid, added] = this.insert(node.mid, key, index + 1, value);
    node.mid = mid;
    return [node, added];
  }

  private deleteNode(
    node: TernaryNode<V> | null,
    key: string,
    index: number,
  ): [TernaryNode<V> | null, boolean] {
    if (node === null) {
      return [null, false];
    }
    const comparison = compareCodeUnits(key[index] as string, node.char);
    let removed = false;
    if (comparison < 0) {
      const [left, removedLeft] = this.deleteNode(node.left, key, index);
      node.left = left;
      removed = removedLeft;
    } else if (comparison > 0) {
      const [right, removedRight] = this.deleteNode(node.right, key, index);
      node.right = right;
      removed = removedRight;
    } else if (index === key.length - 1) {
      if (node.value === undefined) {
        return [node, false];
      }
      node.value = undefined;
      removed = true;
    } else {
      const [mid, removedMid] = this.deleteNode(node.mid, key, index + 1);
      node.mid = mid;
      removed = removedMid;
    }
    if (!removed) {
      return [node, false];
    }
    if (
      node.value === undefined &&
      node.left === null &&
      node.mid === null &&
      node.right === null
    ) {
      return [null, true];
    }
    return [node, true];
  }

  private collectFrom(
    node: TernaryNode<V> | null,
    base: string,
    out: Array<[string, V]>,
  ): void {
    if (node === null) {
      return;
    }
    this.collectFrom(node.left, base, out);
    const key = base + node.char;
    if (node.value !== undefined) {
      out.push([key, node.value]);
    }
    this.collectFrom(node.mid, key, out);
    this.collectFrom(node.right, base, out);
  }

  static deserialize<V>(
    json: unknown,
    options?: TrieOptions,
  ): TernarySearchTrie<V> {
    const payload = readTrieEntries<V>(json, "TernarySearchTrie");
    const trie = new TernarySearchTrie<V>({ ...payload.options, ...options });
    loadTrieEntries(trie, payload.entries);
    return trie;
  }
}
