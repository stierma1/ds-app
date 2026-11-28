import { ContainerBase } from "../core/index.ts";
import { normalizeTrieKey, resolveTrieOptions } from "./options.ts";
import type { ResolvedTrieOptions } from "./options.ts";
import { serializeTrieEntries } from "./serialization.ts";
import type { Trie, TrieAlphabet, TrieOptions } from "./types.ts";

/**
 * Shared container plumbing for every string trie: option resolution, key normalization,
 * lexicographic snapshot iteration, serialization, and the common `Trie` surface.
 *
 * Subclasses only implement the concrete `set/get/has/delete/startsWith/longestPrefix`
 * operations plus `collectEntries(prefix)`, which must return the matching entries in
 * lexicographic order.
 */
export abstract class TrieBase<V>
  extends ContainerBase<[string, V]>
  implements Trie<V>
{
  readonly alphabet: TrieAlphabet;
  readonly caseSensitive: boolean;
  protected readonly options: ResolvedTrieOptions;

  protected constructor(options?: TrieOptions) {
    super();
    this.options = resolveTrieOptions(options);
    this.alphabet = this.options.alphabet;
    this.caseSensitive = this.options.caseSensitive;
  }

  /** Serialized `type` tag used by `serialize` and the static `deserialize` factories. */
  protected abstract get serializationType(): string;

  /** O(L): canonicalizes a key argument for this trie's options. */
  protected normalize(key: string, name = "key"): string {
    return normalizeTrieKey(key, this.options, name);
  }

  /**
   * Collects the entries whose canonical keys start with the already-normalized `prefix`, in
   * lexicographic order. Every implementation must return a fresh array.
   */
  protected abstract collectEntries(prefix: string): Array<[string, V]>;

  abstract set(key: string, value: V): this;
  abstract get(key: string): V | undefined;
  abstract has(key: string): boolean;
  abstract delete(key: string): boolean;
  abstract startsWith(prefix: string): boolean;
  abstract longestPrefix(key: string): [string, V] | undefined;

  /** Keys under `prefix` in lexicographic order, materialized as a snapshot. */
  keys(prefix = ""): IterableIterator<string> {
    const canonical = this.normalize(prefix, "prefix");
    return this.snapshotIterator(
      this.collectEntries(canonical).map((entry) => entry[0]),
    );
  }

  /** Values under `prefix` in lexicographic key order. */
  values(prefix = ""): IterableIterator<V> {
    const canonical = this.normalize(prefix, "prefix");
    return this.snapshotIterator(
      this.collectEntries(canonical).map((entry) => entry[1]),
    );
  }

  /** Entries under `prefix` in lexicographic key order. */
  entries(prefix = ""): IterableIterator<[string, V]> {
    const canonical = this.normalize(prefix, "prefix");
    return this.snapshotIterator(this.collectEntries(canonical));
  }

  /** O(n): every entry in lexicographic key order. */
  override toArray(): Array<[string, V]> {
    return this.collectEntries("");
  }

  /** Same as `entries()`. */
  override [Symbol.iterator](): IterableIterator<[string, V]> {
    return this.entries();
  }

  /** O(n): serializes the sorted entries together with the normalization options. */
  serialize(): string {
    return serializeTrieEntries(this.serializationType, this.toArray(), {
      alphabet: this.alphabet,
      caseSensitive: this.caseSensitive,
    });
  }

  abstract override clear(): void;
  abstract override validate(): true | string;
}

/** O(1): code-unit lexicographic comparison used by every child ordering. */
export function compareCodeUnits(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}
