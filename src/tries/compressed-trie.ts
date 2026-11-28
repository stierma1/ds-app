import { assertDefined } from "../core/index.ts";
import { compareCodeUnits, TrieBase } from "./base.ts";
import { mergeTrieOptions } from "./options.ts";
import { loadTrieEntries, readTrieEntries } from "./serialization.ts";
import type { TrieOptions } from "./types.ts";

interface RadixNode<V> {
  /** Edge label from the parent; the root's label is the empty string. */
  label: string;
  children: Map<string, RadixNode<V>>;
  value: V | undefined;
}

/**
 * Path-compressed trie: maximal single-child chains collapse into one edge whose label is a
 * substring. Each node stores the labels of its outgoing edges, keyed by the label's first code
 * unit.
 */
export class CompressedTrie<V> extends TrieBase<V> {
  private readonly root: RadixNode<V> = {
    label: "",
    children: new Map(),
    value: undefined,
  };

  constructor(options?: TrieOptions) {
    super(options);
  }

  protected override get serializationType(): string {
    return "CompressedTrie";
  }

  /** O(L): inserts or replaces `key`, splitting an edge when the key ends inside one. */
  set(key: string, value: V): this {
    const canonical = this.normalize(key);
    assertDefined(value, "value");
    let node = this.root;
    let position = 0;
    while (position < canonical.length) {
      const char = canonical[position] as string;
      const child = node.children.get(char);
      if (child === undefined) {
        node.children.set(char, {
          label: canonical.slice(position),
          children: new Map(),
          value,
        });
        this._size++;
        this.touch();
        return this;
      }

      let common = 0;
      const limit = Math.min(child.label.length, canonical.length - position);
      while (
        common < limit &&
        child.label[common] === canonical[position + common]
      ) {
        common++;
      }

      if (common === child.label.length) {
        position += common;
        node = child;
        continue;
      }

      const split: RadixNode<V> = {
        label: child.label.slice(0, common),
        children: new Map(),
        value: undefined,
      };
      child.label = child.label.slice(common);
      split.children.set(child.label[0] as string, child);
      node.children.set(char, split);

      if (position + common === canonical.length) {
        split.value = value;
        this._size++;
      } else {
        const suffix = canonical.slice(position + common);
        split.children.set(suffix[0] as string, {
          label: suffix,
          children: new Map(),
          value,
        });
        this._size++;
      }
      this.touch();
      return this;
    }

    if (node.value === undefined) {
      this._size++;
    }
    node.value = value;
    this.touch();
    return this;
  }

  /** O(L): exact lookup. */
  get(key: string): V | undefined {
    return this.findNode(this.normalize(key))?.value;
  }

  /** O(L): membership test. */
  has(key: string): boolean {
    return this.get(key) !== undefined;
  }

  /** O(L): deletes the key and merges or removes redundant nodes. */
  delete(key: string): boolean {
    const canonical = this.normalize(key);
    const removed = this.deleteFrom(this.root, canonical, 0);
    if (!removed) {
      return false;
    }
    this._size--;
    this.touch();
    return true;
  }

  /** O(L): true when at least one key starts with `prefix`, including a prefix ending mid-edge. */
  startsWith(prefix: string): boolean {
    const canonical = this.normalize(prefix, "prefix");
    if (canonical.length === 0) {
      return this._size > 0;
    }
    let node = this.root;
    let position = 0;
    while (position < canonical.length) {
      const child = node.children.get(canonical[position] as string);
      if (child === undefined) {
        return false;
      }
      const rest = canonical.slice(position);
      if (rest.length < child.label.length) {
        return child.label.startsWith(rest);
      }
      if (!child.label.startsWith(rest.slice(0, child.label.length))) {
        return false;
      }
      position += child.label.length;
      node = child;
    }
    return true;
  }

  /** O(L): the longest stored key that is a prefix of `key`. */
  longestPrefix(key: string): [string, V] | undefined {
    const canonical = this.normalize(key);
    let node = this.root;
    let position = 0;
    let best: [string, V] | undefined =
      node.value === undefined ? undefined : ["", node.value];
    while (position < canonical.length) {
      const child = node.children.get(canonical[position] as string);
      if (child === undefined) {
        break;
      }
      const rest = canonical.slice(position);
      if (!child.label.startsWith(rest.slice(0, child.label.length))) {
        break;
      }
      if (rest.length < child.label.length) {
        break;
      }
      position += child.label.length;
      node = child;
      if (node.value !== undefined) {
        best = [canonical.slice(0, position), node.value];
      }
    }
    return best;
  }

  /** O(L + k): descends to `prefix`, then walks the subtree in lexicographic order. */
  protected override collectEntries(prefix: string): Array<[string, V]> {
    const entries: Array<[string, V]> = [];
    let node = this.root;
    let position = 0;
    while (position < prefix.length) {
      const child = node.children.get(prefix[position] as string);
      if (child === undefined) {
        return entries;
      }
      const rest = prefix.slice(position);
      if (rest.length < child.label.length) {
        if (!child.label.startsWith(rest)) {
          return entries;
        }
        this.collect(child, prefix + child.label.slice(rest.length), entries);
        return entries;
      }
      if (!child.label.startsWith(rest.slice(0, child.label.length))) {
        return entries;
      }
      position += child.label.length;
      node = child;
    }
    this.collect(node, prefix, entries);
    return entries;
  }

  /** O(1): drops every edge from the root. */
  override clear(): void {
    this.root.children.clear();
    this.root.value = undefined;
    this._size = 0;
    this.touch();
  }

  /** O(n): checks edge labels, path compression, terminal counts, and cycles. */
  override validate(): true | string {
    const seen = new Set<RadixNode<V>>();
    const stack: Array<{ node: RadixNode<V>; key: string; isRoot: boolean }> = [
      { node: this.root, key: "", isRoot: true },
    ];
    let terminals = 0;
    while (stack.length > 0) {
      const { node, key, isRoot } = stack.pop() as {
        node: RadixNode<V>;
        key: string;
        isRoot: boolean;
      };
      if (seen.has(node)) {
        return "cycle or shared node detected";
      }
      seen.add(node);
      if (node.value !== undefined) {
        terminals++;
      }
      if (!isRoot) {
        if (node.label.length === 0) {
          return `node for ${JSON.stringify(key)} has an empty edge label`;
        }
        if (node.value === undefined && node.children.size === 0) {
          return `node for ${JSON.stringify(key)} is a leaf without a value`;
        }
        if (node.value === undefined && node.children.size === 1) {
          return `node for ${JSON.stringify(key)} is redundant and should be compressed`;
        }
      }
      for (const [char, child] of node.children) {
        if (child.label[0] !== char) {
          return `edge key ${JSON.stringify(char)} does not match label ${JSON.stringify(child.label)}`;
        }
        stack.push({ node: child, key: key + child.label, isRoot: false });
      }
    }
    if (terminals !== this._size) {
      return `size ${this._size} does not match ${terminals} terminals`;
    }
    return true;
  }

  private collect(
    node: RadixNode<V>,
    key: string,
    out: Array<[string, V]>,
  ): void {
    const stack: Array<{ node: RadixNode<V>; key: string }> = [{ node, key }];
    while (stack.length > 0) {
      const frame = stack.pop() as { node: RadixNode<V>; key: string };
      if (frame.node.value !== undefined) {
        out.push([frame.key, frame.node.value]);
      }
      const labels = [...frame.node.children.keys()].sort(compareCodeUnits);
      for (let index = labels.length - 1; index >= 0; index--) {
        const char = labels[index] as string;
        const child = frame.node.children.get(char) as RadixNode<V>;
        stack.push({ node: child, key: frame.key + child.label });
      }
    }
  }

  private findNode(key: string): RadixNode<V> | null {
    let node = this.root;
    let position = 0;
    while (position < key.length) {
      const child = node.children.get(key[position] as string);
      if (child === undefined || !key.startsWith(child.label, position)) {
        return null;
      }
      position += child.label.length;
      node = child;
    }
    return node;
  }

  private deleteFrom(node: RadixNode<V>, key: string, position: number): boolean {
    let current = node;
    let cursor = position;
    const path: Array<{ parent: RadixNode<V>; char: string; child: RadixNode<V> }> = [];
    while (cursor < key.length) {
      const char = key[cursor] as string;
      const child = current.children.get(char);
      if (child === undefined || !key.startsWith(child.label, cursor)) {
        return false;
      }
      path.push({ parent: current, char, child });
      cursor += child.label.length;
      current = child;
    }
    if (current.value === undefined) {
      return false;
    }
    current.value = undefined;
    for (let index = path.length - 1; index >= 0; index--) {
      const step = path[index] as {
        parent: RadixNode<V>;
        char: string;
        child: RadixNode<V>;
      };
      const child = step.child;
      if (child.value !== undefined || child.children.size > 1) {
        break;
      }
      if (child.children.size === 0) {
        step.parent.children.delete(step.char);
      } else {
        const only = child.children.values().next().value as RadixNode<V>;
        only.label = child.label + only.label;
        step.parent.children.set(step.char, only);
      }
    }
    return true;
  }

  static deserialize<V>(json: unknown, options?: TrieOptions): CompressedTrie<V> {
    const payload = readTrieEntries<V>(json, "CompressedTrie");
    const trie = new CompressedTrie<V>(mergeTrieOptions(payload.options, options));
    loadTrieEntries(trie, payload.entries);
    return trie;
  }
}
