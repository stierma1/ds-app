import { ContainerBase, UnsupportedError } from "../core/index.ts";
import { compareCodeUnits } from "./base.ts";
import {
  assertAlphabet,
  foldTrieKey,
  mergeTrieOptions,
  resolveTrieOptions,
} from "./options.ts";
import type { ResolvedTrieOptions } from "./options.ts";
import { readTrieEntries, serializeTrieEntries } from "./serialization.ts";
import type {
  MultiPatternIndex,
  PatternMatch,
  TrieAlphabet,
  TrieOptions,
} from "./types.ts";

interface AhoOutput<V> {
  pattern: string;
  value: V;
  order: number;
}

interface AhoNode<V> {
  children: Map<string, AhoNode<V>>;
  fail: AhoNode<V> | null;
  outputLink: AhoNode<V> | null;
  outputs: Array<AhoOutput<V>>;
  depth: number;
}

/**
 * Aho-Corasick multi-pattern index. `add` builds a trie of patterns, `build` computes failure and
 * output links breadth-first, and `search` scans the text once, reporting every match including
 * overlaps. Matches are sorted by start position, then by pattern length, then by insertion order.
 */
export class AhoCorasick<V>
  extends ContainerBase<[string, V]>
  implements MultiPatternIndex<V>
{
  readonly alphabet: TrieAlphabet;
  readonly caseSensitive: boolean;
  private readonly options: ResolvedTrieOptions;
  private readonly root: AhoNode<V> = {
    children: new Map(),
    fail: null,
    outputLink: null,
    outputs: [],
    depth: 0,
  };
  private readonly outputs: Array<{ pattern: string; value: V }> = [];
  private built = false;

  constructor(options?: TrieOptions) {
    super();
    this.options = resolveTrieOptions(options);
    this.alphabet = this.options.alphabet;
    this.caseSensitive = this.options.caseSensitive;
  }

  /** O(|pattern|): adds one pattern; invalidates a previously built automaton. */
  add(pattern: string, value: V): this {
    if (typeof pattern !== "string") {
      throw new TypeError("pattern must be a string");
    }
    if (value === undefined) {
      throw new TypeError("value must not be undefined");
    }
    const canonical = this.caseSensitive ? pattern : foldTrieKey(pattern);
    assertAlphabet(canonical, this.alphabet, "pattern");
    let node = this.root;
    for (const symbol of canonical) {
      let child = node.children.get(symbol);
      if (child === undefined) {
        child = {
          children: new Map(),
          fail: null,
          outputLink: null,
          outputs: [],
          depth: node.depth + 1,
        };
        node.children.set(symbol, child);
      }
      node = child;
    }
    node.outputs.push({ pattern, value, order: this.outputs.length });
    this.outputs.push({ pattern, value });
    this._size++;
    this.built = false;
    this.touch();
    return this;
  }

  /** O(total pattern length): computes failure and output links. Idempotent. */
  build(): void {
    this.root.fail = this.root;
    this.root.outputLink = null;
    const queue: Array<AhoNode<V>> = [];

    for (const child of this.root.children.values()) {
      child.fail = this.root;
      child.outputLink = this.root.outputs.length > 0 ? this.root : null;
      queue.push(child);
    }

    let head = 0;
    while (head < queue.length) {
      const node = queue[head++] as AhoNode<V>;
      for (const [symbol, child] of node.children) {
        let fallback = node.fail as AhoNode<V>;
        while (fallback !== this.root && !fallback.children.has(symbol)) {
          fallback = fallback.fail as AhoNode<V>;
        }
        const candidate = fallback.children.get(symbol);
        child.fail = candidate !== undefined && candidate !== child ? candidate : this.root;
        child.outputLink =
          (child.fail as AhoNode<V>).outputs.length > 0
            ? (child.fail as AhoNode<V>)
            : (child.fail as AhoNode<V>).outputLink;
        queue.push(child);
      }
    }
    this.built = true;
  }

  /**
   * O(|text| + matches): reports every occurrence, including overlaps. Matches are bucketed by
   * start position during the scan, so no separate comparison sort is needed.
   */
  search(text: string): Array<PatternMatch<V>> {
    if (typeof text !== "string") {
      throw new TypeError("text must be a string");
    }
    if (!this.built) {
      throw new UnsupportedError("AhoCorasick must be built before search");
    }
    const canonical = this.caseSensitive ? text : foldTrieKey(text);
    assertAlphabet(canonical, this.alphabet, "text");

    const buckets: Array<Array<PatternMatch<V>> | undefined> = new Array(
      text.length + 1,
    );
    const emit = (node: AhoNode<V>, position: number): void => {
      let current: AhoNode<V> | null = node;
      while (current !== null) {
        for (const output of current.outputs) {
          const start = position - output.pattern.length;
          const bucket = buckets[start];
          const match = { start, end: position, value: output.value };
          if (bucket === undefined) {
            buckets[start] = [match];
          } else {
            bucket.push(match);
          }
        }
        current = current.outputLink;
      }
    };

    emit(this.root, 0);
    let state = this.root;
    let position = 0;
    for (const symbol of canonical) {
      while (state !== this.root && !state.children.has(symbol)) {
        state = state.fail as AhoNode<V>;
      }
      const next = state.children.get(symbol);
      state = next === undefined ? this.root : next;
      position += symbol.length;
      emit(state, position);
    }

    const found: Array<PatternMatch<V>> = [];
    for (let start = 0; start < buckets.length; start++) {
      const bucket = buckets[start];
      if (bucket !== undefined) {
        for (const match of bucket) {
          found.push(match);
        }
      }
    }
    return found;
  }

  /** O(n log n): patterns in lexicographic order, with insertion order breaking ties. */
  override toArray(): Array<[string, V]> {
    const entries = this.outputs.map((output, order) => ({
      entry: [output.pattern, output.value] as [string, V],
      order,
    }));
    entries.sort(
      (a, b) => compareCodeUnits(a.entry[0], b.entry[0]) || a.order - b.order,
    );
    return entries.map((item) => item.entry);
  }

  override [Symbol.iterator](): IterableIterator<[string, V]> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): drops every pattern and the automaton links. */
  override clear(): void {
    this.root.children.clear();
    this.root.outputs.length = 0;
    this.outputs.length = 0;
    this.root.fail = null;
    this.root.outputLink = null;
    this.built = false;
    this._size = 0;
    this.touch();
  }

  /** O(n): checks trie edges and, once built, every failure and output link. */
  override validate(): true | string {
    const seen = new Set<AhoNode<V>>();
    const queue: Array<{
      node: AhoNode<V>;
      parent: AhoNode<V> | null;
      symbol: string | null;
    }> = [{ node: this.root, parent: null, symbol: null }];
    let seenOutputs = 0;
    let head = 0;
    while (head < queue.length) {
      const { node, parent, symbol } = queue[head++] as {
        node: AhoNode<V>;
        parent: AhoNode<V> | null;
        symbol: string | null;
      };
      if (seen.has(node)) {
        return "cycle or shared node detected";
      }
      seen.add(node);
      if (node.depth !== (parent === null ? 0 : parent.depth + 1)) {
        return "node depth is inconsistent";
      }
      for (const output of node.outputs) {
        if (output.value === undefined) {
          return `pattern ${JSON.stringify(output.pattern)} has an undefined value`;
        }
        if (output.order < 0 || output.order >= this.outputs.length) {
          return "output order is out of range";
        }
        const stored = this.outputs[output.order] as { pattern: string; value: V };
        if (
          stored.pattern !== output.pattern ||
          stored.value !== output.value
        ) {
          return "output does not match its insertion record";
        }
        seenOutputs++;
      }
      for (const [edge, child] of node.children) {
        if (edge.length === 0) {
          return "edge label is empty";
        }
        queue.push({ node: child, parent: node, symbol: edge });
      }
    }
    if (seenOutputs !== this._size) {
      return `size ${this._size} does not match ${seenOutputs} outputs`;
    }
    if (!this.built) {
      return true;
    }
    if (this.root.fail !== this.root) {
      return "root failure link is not self-referential";
    }
    if (this.root.outputLink !== null) {
      return "root output link must be null";
    }
    for (let index = 1; index < queue.length; index++) {
      const { node, parent, symbol } = queue[index] as {
        node: AhoNode<V>;
        parent: AhoNode<V>;
        symbol: string;
      };
      let fallback = parent.fail as AhoNode<V>;
      while (fallback !== this.root && !fallback.children.has(symbol)) {
        fallback = fallback.fail as AhoNode<V>;
      }
      const candidate = fallback.children.get(symbol);
      const expected =
        candidate !== undefined && candidate !== node ? candidate : this.root;
      if (node.fail !== expected) {
        return "failure link is incorrect";
      }
      const expectedLink =
        expected.outputs.length > 0 ? expected : expected.outputLink;
      if (node.outputLink !== expectedLink) {
        return "output link is incorrect";
      }
    }
    return true;
  }

  /** O(n): serializes patterns in insertion order with the normalization options. */
  override serialize(): string {
    return serializeTrieEntries(
      "AhoCorasick",
      this.outputs.map((output) => [output.pattern, output.value] as const),
      { alphabet: this.alphabet, caseSensitive: this.caseSensitive },
    );
  }

  static deserialize<V>(json: unknown, options?: TrieOptions): AhoCorasick<V> {
    const payload = readTrieEntries<V>(json, "AhoCorasick");
    const automaton = new AhoCorasick<V>(mergeTrieOptions(payload.options, options));
    for (const [pattern, value] of payload.entries) {
      try {
        automaton.add(pattern, value);
      } catch (error) {
        if (error instanceof RangeError) {
          throw new TypeError(error.message);
        }
        throw error;
      }
    }
    automaton.build();
    return automaton;
  }
}
