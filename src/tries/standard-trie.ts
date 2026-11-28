import { assertDefined } from "../core/index.ts";
import { compareCodeUnits, TrieBase } from "./base.ts";
import { mergeTrieOptions } from "./options.ts";
import { loadTrieEntries, readTrieEntries } from "./serialization.ts";
import type { TrieOptions } from "./types.ts";

interface StandardNode<V> {
  children: Map<string, StandardNode<V>>;
  value: V | undefined;
}

/**
 * One node per character. Lookup, insertion, and deletion walk the key one code unit at a time;
 * children are stored in a `Map`, so the representation is independent of the alphabet size.
 */
export class StandardTrie<V> extends TrieBase<V> {
  private readonly root: StandardNode<V> = {
    children: new Map(),
    value: undefined,
  };

  constructor(options?: TrieOptions) {
    super(options);
  }

  protected override get serializationType(): string {
    return "StandardTrie";
  }

  /** O(L): inserts or replaces the value for `key`. */
  set(key: string, value: V): this {
    const canonical = this.normalize(key);
    assertDefined(value, "value");
    let node = this.root;
    for (let index = 0; index < canonical.length; index++) {
      const char = canonical[index] as string;
      let child = node.children.get(char);
      if (child === undefined) {
        child = { children: new Map(), value: undefined };
        node.children.set(char, child);
      }
      node = child;
    }
    if (node.value === undefined) {
      this._size++;
    }
    node.value = value;
    this.touch();
    return this;
  }

  /** O(L): the value stored at `key`, or `undefined`. */
  get(key: string): V | undefined {
    return this.findNode(this.normalize(key))?.value;
  }

  /** O(L): membership test. */
  has(key: string): boolean {
    return this.get(key) !== undefined;
  }

  /** O(L): removes `key`, pruning nodes that no longer lead to any entry. */
  delete(key: string): boolean {
    const canonical = this.normalize(key);
    const path: Array<{ parent: StandardNode<V>; char: string; node: StandardNode<V> }> = [];
    let node = this.root;
    for (let index = 0; index < canonical.length; index++) {
      const char = canonical[index] as string;
      const child = node.children.get(char);
      if (child === undefined) {
        return false;
      }
      path.push({ parent: node, char, node: child });
      node = child;
    }
    if (node.value === undefined) {
      return false;
    }
    node.value = undefined;
    this._size--;
    for (let index = path.length - 1; index >= 0; index--) {
      const step = path[index] as { parent: StandardNode<V>; char: string; node: StandardNode<V> };
      if (step.node.value === undefined && step.node.children.size === 0) {
        step.parent.children.delete(step.char);
      } else {
        break;
      }
    }
    this.touch();
    return true;
  }

  /** O(L): true when at least one key starts with `prefix`. */
  startsWith(prefix: string): boolean {
    const canonical = this.normalize(prefix, "prefix");
    if (canonical.length === 0) {
      return this._size > 0;
    }
    return this.findNode(canonical) !== null;
  }

  /** O(L): the longest stored key that is a prefix of `key`. */
  longestPrefix(key: string): [string, V] | undefined {
    const canonical = this.normalize(key);
    let node = this.root;
    let best: [string, V] | undefined =
      node.value === undefined ? undefined : ["", node.value];
    for (let index = 0; index < canonical.length; index++) {
      const child = node.children.get(canonical[index] as string);
      if (child === undefined) {
        break;
      }
      node = child;
      if (node.value !== undefined) {
        best = [canonical.slice(0, index + 1), node.value];
      }
    }
    return best;
  }

  /** O(L + k): reaches the prefix node and walks its subtree in lexicographic order. */
  protected override collectEntries(prefix: string): Array<[string, V]> {
    const start = this.findNode(prefix);
    const entries: Array<[string, V]> = [];
    if (start === null) {
      return entries;
    }
    const stack: Array<{ node: StandardNode<V>; key: string }> = [
      { node: start, key: prefix },
    ];
    while (stack.length > 0) {
      const frame = stack.pop() as { node: StandardNode<V>; key: string };
      if (frame.node.value !== undefined) {
        entries.push([frame.key, frame.node.value]);
      }
      const chars = [...frame.node.children.keys()].sort(compareCodeUnits);
      for (let index = chars.length - 1; index >= 0; index--) {
        const char = chars[index] as string;
        stack.push({
          node: frame.node.children.get(char) as StandardNode<V>,
          key: frame.key + char,
        });
      }
    }
    return entries;
  }

  /** O(1): drops the root's children and terminal. */
  override clear(): void {
    this.root.children.clear();
    this.root.value = undefined;
    this._size = 0;
    this.touch();
  }

  /** O(n): checks labels, pruned leaves, the absence of cycles, and the cached size. */
  override validate(): true | string {
    const seen = new Set<StandardNode<V>>();
    const stack: Array<{ node: StandardNode<V>; key: string }> = [
      { node: this.root, key: "" },
    ];
    let terminals = 0;
    while (stack.length > 0) {
      const { node, key } = stack.pop() as { node: StandardNode<V>; key: string };
      if (seen.has(node)) {
        return "cycle or shared node detected";
      }
      seen.add(node);
      if (node !== this.root && node.value === undefined && node.children.size === 0) {
        return `node for ${JSON.stringify(key)} is a leaf without a value`;
      }
      if (node.value !== undefined) {
        terminals++;
      }
      for (const [char, child] of node.children) {
        if (char.length !== 1) {
          return `edge label ${JSON.stringify(char)} is not a single code unit`;
        }
        stack.push({ node: child, key: key + char });
      }
    }
    if (terminals !== this._size) {
      return `size ${this._size} does not match ${terminals} terminals`;
    }
    return true;
  }

  private findNode(key: string): StandardNode<V> | null {
    let node = this.root;
    for (let index = 0; index < key.length; index++) {
      const child = node.children.get(key[index] as string);
      if (child === undefined) {
        return null;
      }
      node = child;
    }
    return node;
  }

  static deserialize<V>(json: unknown, options?: TrieOptions): StandardTrie<V> {
    const payload = readTrieEntries<V>(json, "StandardTrie");
    const trie = new StandardTrie<V>(mergeTrieOptions(payload.options, options));
    loadTrieEntries(trie, payload.entries);
    return trie;
  }
}
