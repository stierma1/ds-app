import { assertDefined } from "../core/index.ts";
import { compareCodeUnits, TrieBase } from "./base.ts";
import { mergeTrieOptions } from "./options.ts";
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
    if (this.root === null) {
      this.root = this.createChain(canonical, 0, value);
      this._size++;
      this.touch();
      return this;
    }
    let node = this.root;
    let index = 0;
    while (true) {
      const comparison = compareCodeUnits(canonical[index] as string, node.char);
      if (comparison < 0) {
        if (node.left === null) {
          node.left = this.createChain(canonical, index, value);
          this._size++;
          break;
        }
        node = node.left;
      } else if (comparison > 0) {
        if (node.right === null) {
          node.right = this.createChain(canonical, index, value);
          this._size++;
          break;
        }
        node = node.right;
      } else if (index === canonical.length - 1) {
        if (node.value === undefined) {
          this._size++;
        }
        node.value = value;
        break;
      } else {
        if (node.mid === null) {
          node.mid = this.createChain(canonical, index + 1, value);
          this._size++;
          break;
        }
        index++;
        node = node.mid;
      }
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
    if (this.root === null) {
      return false;
    }
    const path: Array<{ parent: TernaryNode<V>; slot: "left" | "mid" | "right" }> = [];
    let node: TernaryNode<V> | null = this.root;
    let index = 0;
    let terminal: TernaryNode<V> | null = null;
    while (node !== null) {
      const comparison = compareCodeUnits(canonical[index] as string, node.char);
      if (comparison < 0) {
        if (node.left === null) {
          return false;
        }
        path.push({ parent: node, slot: "left" });
        node = node.left;
      } else if (comparison > 0) {
        if (node.right === null) {
          return false;
        }
        path.push({ parent: node, slot: "right" });
        node = node.right;
      } else if (index === canonical.length - 1) {
        terminal = node.value === undefined ? null : node;
        break;
      } else {
        if (node.mid === null) {
          return false;
        }
        path.push({ parent: node, slot: "mid" });
        index++;
        node = node.mid;
      }
    }
    if (terminal === null) {
      return false;
    }
    terminal.value = undefined;
    let current = terminal;
    let step = path.length - 1;
    while (true) {
      if (current.value !== undefined || current.mid !== null) {
        break;
      }
      const link =
        step >= 0
          ? (path[step] as {
              parent: TernaryNode<V>;
              slot: "left" | "mid" | "right";
            })
          : null;
      if (link === null) {
        this.root =
          current.left === null && current.right === null
            ? null
            : this.removePositionNode(current);
        break;
      }
      if (current.left === null && current.right === null) {
        link.parent[link.slot] = null;
        current = link.parent;
        step--;
        continue;
      }
      link.parent[link.slot] = this.removePositionNode(current);
      break;
    }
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

  /** O(n): checks BST bounds, pruned/dead nodes, cycles, and the terminal count. */
  override validate(): true | string {
    let terminals = this.emptyValue === undefined ? 0 : 1;
    const seen = new Set<TernaryNode<V>>();
    const order: Array<{
      node: TernaryNode<V>;
      left: TernaryNode<V> | null;
      mid: TernaryNode<V> | null;
      right: TernaryNode<V> | null;
    }> = [];
    const stack: Array<{
      node: TernaryNode<V>;
      lower: string | null;
      upper: string | null;
    }> = this.root === null ? [] : [{ node: this.root, lower: null, upper: null }];

    while (stack.length > 0) {
      const frame = stack.pop() as {
        node: TernaryNode<V>;
        lower: string | null;
        upper: string | null;
      };
      const node = frame.node;
      if (seen.has(node)) {
        return "cycle or shared node detected";
      }
      seen.add(node);
      if (node.char.length !== 1) {
        return `node character ${JSON.stringify(node.char)} is not a single code unit`;
      }
      if (frame.lower !== null && compareCodeUnits(node.char, frame.lower) <= 0) {
        return "ternary search tree ordering is violated";
      }
      if (frame.upper !== null && compareCodeUnits(node.char, frame.upper) >= 0) {
        return "ternary search tree ordering is violated";
      }
      if (this.isEmptyNode(node)) {
        return "leaf node has no value";
      }
      if (node.value === undefined && node.mid === null) {
        return "node without a value has no continuation";
      }
      if (node.value !== undefined) {
        terminals++;
      }
      order.push({
        node,
        left: node.left,
        mid: node.mid,
        right: node.right,
      });
      if (node.right !== null) {
        stack.push({ node: node.right, lower: node.char, upper: frame.upper });
      }
      if (node.mid !== null) {
        stack.push({ node: node.mid, lower: null, upper: null });
      }
      if (node.left !== null) {
        stack.push({ node: node.left, lower: frame.lower, upper: node.char });
      }
    }

    const hasTerminal = new Map<TernaryNode<V>, boolean>();
    for (let index = order.length - 1; index >= 0; index--) {
      const entry = order[index] as {
        node: TernaryNode<V>;
        left: TernaryNode<V> | null;
        mid: TernaryNode<V> | null;
        right: TernaryNode<V> | null;
      };
      const live =
        entry.node.value !== undefined ||
        (entry.left !== null && hasTerminal.get(entry.left) === true) ||
        (entry.mid !== null && hasTerminal.get(entry.mid) === true) ||
        (entry.right !== null && hasTerminal.get(entry.right) === true);
      if (!live) {
        return "node has no terminal value in its subtree";
      }
      hasTerminal.set(entry.node, live);
    }

    if (terminals !== this._size) {
      return `size ${this._size} does not match ${terminals} terminals`;
    }
    return true;
  }

  private createChain(key: string, index: number, value: V): TernaryNode<V> {
    const first: TernaryNode<V> = {
      char: key[index] as string,
      value: undefined,
      left: null,
      mid: null,
      right: null,
    };
    let current = first;
    for (let position = index + 1; position < key.length; position++) {
      const next: TernaryNode<V> = {
        char: key[position] as string,
        value: undefined,
        left: null,
        mid: null,
        right: null,
      };
      current.mid = next;
      current = next;
    }
    current.value = value;
    return first;
  }

  private isEmptyNode(node: TernaryNode<V>): boolean {
    return (
      node.value === undefined &&
      node.left === null &&
      node.mid === null &&
      node.right === null
    );
  }

  /**
   * Removes a node that has no value and no mid child by splicing one of its BST children into
   * place. Such a node is only a pivot at its key position, so the successor preserves ordering.
   */
  private removePositionNode(node: TernaryNode<V>): TernaryNode<V> {
    if (node.left === null) {
      return node.right as TernaryNode<V>;
    }
    if (node.right === null) {
      return node.left;
    }
    let successorParent = node;
    let successor = node.right;
    while (successor.left !== null) {
      successorParent = successor;
      successor = successor.left;
    }
    if (successorParent !== node) {
      successorParent.left = successor.right;
      successor.right = node.right;
    }
    successor.left = node.left;
    return successor;
  }

  private collectFrom(
    node: TernaryNode<V> | null,
    base: string,
    out: Array<[string, V]>,
  ): void {
    if (node === null) {
      return;
    }
    type Action =
      | { kind: "visit"; node: TernaryNode<V> | null }
      | { kind: "emit"; node: TernaryNode<V> }
      | { kind: "push"; char: string }
      | { kind: "pop" };
    const path = base === "" ? [] : base.split("");
    const actions: Action[] = [{ kind: "visit", node }];
    while (actions.length > 0) {
      const action = actions.pop() as Action;
      if (action.kind === "visit") {
        const current = action.node;
        if (current === null) {
          continue;
        }
        actions.push({ kind: "visit", node: current.right });
        actions.push({ kind: "pop" });
        actions.push({ kind: "visit", node: current.mid });
        actions.push({ kind: "push", char: current.char });
        actions.push({ kind: "emit", node: current });
        actions.push({ kind: "visit", node: current.left });
      } else if (action.kind === "emit") {
        if (action.node.value !== undefined) {
          out.push([
            path.join("") + action.node.char,
            action.node.value,
          ]);
        }
      } else if (action.kind === "push") {
        path.push(action.char);
      } else {
        path.pop();
      }
    }
  }

  static deserialize<V>(
    json: unknown,
    options?: TrieOptions,
  ): TernarySearchTrie<V> {
    const payload = readTrieEntries<V>(json, "TernarySearchTrie");
    const trie = new TernarySearchTrie<V>(mergeTrieOptions(payload.options, options));
    loadTrieEntries(trie, payload.entries);
    return trie;
  }
}
