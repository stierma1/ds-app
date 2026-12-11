import { parseSerialized } from "../core/index.ts";
import {
  IntegerMapBase,
  isValidIntegerKey,
  readIntegerEntries,
  readSerializedBits,
} from "./common.ts";
import type { IntegerOptions } from "./types.ts";

/** One binary-trie node; leaves also participate in a sorted doubly linked list. */
class XNode {
  readonly level: number;
  readonly prefix: number;
  parent: XNode | null = null;
  left: XNode | null = null;
  right: XNode | null = null;
  first = -1;
  last = -1;
  key = -1;
  prev: XNode | null = null;
  next: XNode | null = null;

  constructor(level: number, prefix: number) {
    this.level = level;
    this.prefix = prefix;
  }
}

/**
 * x-fast trie over `[0, 2^bits)`: a binary trie whose nodes are indexed in one
 * hash table per level, with the leaves threaded in sorted order. A lookup
 * binary-searches the `bits + 1` levels for the deepest matching prefix, so
 * `get` is expected `O(1)`, predecessor/successor are expected
 * `O(log log U)`, and `set`/`delete` are expected `O(log U)` (one node per
 * level).
 */
export class XFastTrie<V = number>
  extends IntegerMapBase<V> {
  private _levels: Array<Map<number, XNode>>;
  private _root: XNode;
  private _head: XNode | null = null;
  private _tail: XNode | null = null;

  /** O(1); `options.bits` must be an integer in `[1, 32]`. */
  constructor(options: IntegerOptions) {
    super(options);
    this._root = new XNode(0, 0);
    this._levels = Array.from(
      { length: this._bits + 1 },
      () => new Map<number, XNode>(),
    );
    (this._levels[0] as Map<number, XNode>).set(0, this._root);
  }

  /** O(n log U): restores a serialized trie. */
  static deserialize<V>(json: unknown): XFastTrie<V> {
    const record = parseSerialized(json, "XFastTrie");
    const bits = readSerializedBits(record);
    const entries = readIntegerEntries<V>(record, bits);
    const trie = new XFastTrie<V>({ bits });
    for (const [key, value] of entries) {
      trie.set(key, value);
    }
    return trie;
  }

  protected override get serializationType(): string {
    return "XFastTrie";
  }

  /** O(1): prefix of `key` truncated to `level` bits. */
  private prefixAt(key: number, level: number): number {
    if (level === 0) {
      return 0;
    }
    return (key >>> (this._bits - level)) >>> 0;
  }

  /** Expected O(log log U): deepest existing node on `key`'s root-to-leaf path (binary search over the `bits + 1` levels). */
  private deepestNode(key: number): XNode {
    let low = 0;
    let high = this._bits;
    while (low < high) {
      const middle = (low + high + 1) >>> 1;
      const prefix = this.prefixAt(key, middle);
      if ((this._levels[middle] as Map<number, XNode>).has(prefix)) {
        low = middle;
      } else {
        high = middle - 1;
      }
    }
    const node = (this._levels[low] as Map<number, XNode>).get(
      this.prefixAt(key, low),
    );
    return node as XNode;
  }

  protected override insertKey(key: number): void {
    const predecessorKey = this.predecessorKey(key);
    const successorKey = this.successorKey(key);
    const leafLevel = this._levels[this._bits] as Map<number, XNode>;
    const predecessor = predecessorKey === undefined
      ? null
      : (leafLevel.get(predecessorKey) as XNode);
    const successor = successorKey === undefined
      ? null
      : (leafLevel.get(successorKey) as XNode);

    const path: XNode[] = [this._root];
    let parent = this._root;
    for (let level = 1; level <= this._bits; level++) {
      const prefix = this.prefixAt(key, level);
      const levelMap = this._levels[level] as Map<number, XNode>;
      let node = levelMap.get(prefix);
      if (node === undefined) {
        node = new XNode(level, prefix);
        node.parent = parent;
        if ((prefix & 1) === 0) {
          parent.left = node;
        } else {
          parent.right = node;
        }
        levelMap.set(prefix, node);
      }
      path.push(node);
      parent = node;
    }

    const leaf = parent;
    leaf.key = key;
    leaf.prev = predecessor;
    leaf.next = successor;
    if (predecessor === null) {
      this._head = leaf;
    } else {
      predecessor.next = leaf;
    }
    if (successor === null) {
      this._tail = leaf;
    } else {
      successor.prev = leaf;
    }

    for (const node of path) {
      if (node.first === -1 || key < node.first) {
        node.first = key;
      }
      if (node.last === -1 || key > node.last) {
        node.last = key;
      }
    }
  }

  protected override deleteKey(key: number): boolean {
    const leafMap = this._levels[this._bits] as Map<number, XNode>;
    const leaf = leafMap.get(key);
    if (leaf === undefined) {
      return false;
    }
    leafMap.delete(key);
    if (leaf.prev === null) {
      this._head = leaf.next;
    } else {
      leaf.prev.next = leaf.next;
    }
    if (leaf.next === null) {
      this._tail = leaf.prev;
    } else {
      leaf.next.prev = leaf.prev;
    }

    let child: XNode = leaf;
    let node = leaf.parent;
    let removing = true;
    while (node !== null) {
      if (removing) {
        if (child === node.left) {
          node.left = null;
        } else if (child === node.right) {
          node.right = null;
        }
      }
      if (node.left === null && node.right === null) {
        node.first = -1;
        node.last = -1;
        if (node.level > 0) {
          (this._levels[node.level] as Map<number, XNode>).delete(node.prefix);
        }
        removing = true;
      } else {
        node.first = node.left !== null ? node.left.first : (node.right as XNode).first;
        node.last = node.right !== null ? node.right.last : (node.left as XNode).last;
        removing = false;
      }
      child = node;
      node = node.parent;
    }
    return true;
  }

  protected override minKey(): number | undefined {
    return this._head === null ? undefined : this._head.key;
  }

  protected override maxKey(): number | undefined {
    return this._tail === null ? undefined : this._tail.key;
  }

  protected override predecessorKey(key: number): number | undefined {
    if (this._size === 0) {
      return undefined;
    }
    const leaf = (this._levels[this._bits] as Map<number, XNode>).get(key);
    if (leaf !== undefined) {
      return leaf.prev === null ? undefined : leaf.prev.key;
    }
    const node = this.deepestNode(key);
    if (node.first > key) {
      const firstLeaf = (this._levels[this._bits] as Map<number, XNode>).get(
        node.first,
      ) as XNode;
      return firstLeaf.prev === null ? undefined : firstLeaf.prev.key;
    }
    return node.last;
  }

  protected override successorKey(key: number): number | undefined {
    if (this._size === 0) {
      return undefined;
    }
    const leaf = (this._levels[this._bits] as Map<number, XNode>).get(key);
    if (leaf !== undefined) {
      return leaf.next === null ? undefined : leaf.next.key;
    }
    const node = this.deepestNode(key);
    if (node.last > key) {
      return node.first;
    }
    const lastLeaf = (this._levels[this._bits] as Map<number, XNode>).get(
      node.last,
    ) as XNode;
    return lastLeaf.next === null ? undefined : lastLeaf.next.key;
  }

  protected override collectKeys(limit: number): number[] {
    const keys: number[] = [];
    let leaf = this._head;
    while (leaf !== null && keys.length < limit) {
      keys.push(leaf.key);
      leaf = leaf.next;
    }
    return keys;
  }

  protected override clearStructure(): void {
    this._root = new XNode(0, 0);
    this._levels = Array.from(
      { length: this._bits + 1 },
      () => new Map<number, XNode>(),
    );
    (this._levels[0] as Map<number, XNode>).set(0, this._root);
    this._head = null;
    this._tail = null;
  }

  protected override validateStructure(): true | string {
    const rootMap = this._levels[0] as Map<number, XNode>;
    if (rootMap.size !== 1 || rootMap.get(0) !== this._root) {
      return "x-fast trie root table is inconsistent";
    }
    if (this._root.level !== 0 || this._root.prefix !== 0) {
      return "x-fast trie root has the wrong level or prefix";
    }

    const leafMap = this._levels[this._bits] as Map<number, XNode>;
    if (leafMap.size !== this._values.size) {
      return "x-fast trie leaf count does not match the value map";
    }

    let leaf = this._head;
    let previous: XNode | null = null;
    let index = 0;
    let previousKey = -1;
    while (leaf !== null) {
      if (index > this._values.size) {
        return "x-fast trie leaf list contains a cycle";
      }
      if (leaf.level !== this._bits) {
        return "x-fast trie leaf list contains an internal node";
      }
      if (!isValidIntegerKey(leaf.key, this._bits)) {
        return "x-fast trie leaf has an out-of-range key";
      }
      if (!this._values.has(leaf.key)) {
        return "x-fast trie leaf has no value";
      }
      if (leaf.key <= previousKey) {
        return "x-fast trie leaf list is not strictly increasing";
      }
      if (leaf.prev !== previous) {
        return "x-fast trie leaf back-link is wrong";
      }
      previous = leaf;
      previousKey = leaf.key;
      leaf = leaf.next;
      index++;
    }
    if (index !== this._values.size) {
      return "x-fast trie leaf list length does not match the value map";
    }
    if (this._tail !== previous) {
      return "x-fast trie tail pointer is wrong";
    }
    if (this._values.size === 0) {
      if (this._head !== null) {
        return "empty x-fast trie has a head pointer";
      }
    } else if (this._head === null) {
      return "non-empty x-fast trie has no head pointer";
    }

    for (let level = 0; level <= this._bits; level++) {
      const levelMap = this._levels[level] as Map<number, XNode>;
      for (const [prefix, node] of levelMap) {
        if (node.level !== level) {
          return "x-fast trie node is stored at the wrong level";
        }
        if (node.prefix !== prefix) {
          return "x-fast trie node prefix does not match its table key";
        }
        if (level === 0) {
          if (node.parent !== null) {
            return "x-fast trie root has a parent";
          }
        } else {
          const parent = (this._levels[level - 1] as Map<number, XNode>).get(
            prefix >>> 1,
          );
          if (parent === undefined || node.parent !== parent) {
            return "x-fast trie node parent link is wrong";
          }
          const expected = (prefix & 1) === 0 ? parent.left : parent.right;
          if (expected !== node) {
            return "x-fast trie parent does not point at its child";
          }
        }
        if (level === this._bits) {
          if (node.left !== null || node.right !== null) {
            return "x-fast trie leaf has children";
          }
          if (node.first !== node.key || node.last !== node.key) {
            return "x-fast trie leaf descendant bounds are wrong";
          }
          continue;
        }
        if (node.left === null && node.right === null) {
          if (!(level === 0 && this._values.size === 0)) {
            return "x-fast trie stores an empty internal node";
          }
          if (node.first !== -1 || node.last !== -1) {
            return "empty x-fast trie root has descendant bounds";
          }
          continue;
        }
        if (node.left !== null) {
          const child = (this._levels[level + 1] as Map<number, XNode>).get(
            prefix * 2,
          );
          if (child !== node.left) {
            return "x-fast trie left child is missing from its level table";
          }
        }
        if (node.right !== null) {
          const child = (this._levels[level + 1] as Map<number, XNode>).get(
            prefix * 2 + 1,
          );
          if (child !== node.right) {
            return "x-fast trie right child is missing from its level table";
          }
        }
        const first = node.left !== null ? node.left.first : (node.right as XNode).first;
        const last = node.right !== null ? node.right.last : (node.left as XNode).last;
        if (node.first !== first) {
          return "x-fast trie node minimum does not match its subtree";
        }
        if (node.last !== last) {
          return "x-fast trie node maximum does not match its subtree";
        }
      }
    }
    return true;
  }
}
