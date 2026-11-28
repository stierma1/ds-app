import { assertDefined } from "../core/index.ts";
import { compareCodeUnits, TrieBase } from "./base.ts";
import { mergeTrieOptions } from "./options.ts";
import { loadTrieEntries, readTrieEntries } from "./serialization.ts";
import type { TrieOptions } from "./types.ts";

const FREE = -1;
const ROOT_CHECK = -2;
const UNSET_BASE = -1;

/**
 * Double-array trie. Transitions are stored as `base[state] + symbol`; each used slot's `check`
 * entry names its parent state. The alphabet is compacted to the distinct code units actually
 * inserted, so the arrays stay small for binary, alphabetic, and mixed Unicode inputs alike.
 *
 * Deletion returns unused states to a free list. Insertion reuses a free state whenever the target
 * slot is free, including for a node's first child; when a new child collides with an occupied
 * slot, the node's whole child block is relocated into a free region if one fits, or at the tail
 * of the arrays otherwise.
 */
export class DoubleArrayTrie<V> extends TrieBase<V> {
  private base: number[] = [UNSET_BASE];
  private check: number[] = [ROOT_CHECK];
  private terminal: boolean[] = [false];
  private nodeValues: Array<V | undefined> = [undefined];
  private children: Array<Set<number> | undefined> = [new Set()];
  private readonly symbols = new Map<string, number>();
  private readonly chars: string[] = [""];
  private freeList: number[] = [];
  private readonly freePositions = new Map<number, number>();

  constructor(options?: TrieOptions) {
    super(options);
  }

  protected override get serializationType(): string {
    return "DoubleArrayTrie";
  }

  /** Amortized O(L + σ): inserts or replaces `key`, relocating a conflicting child block as needed. */
  set(key: string, value: V): this {
    const canonical = this.normalize(key);
    assertDefined(value, "value");
    let state = 0;
    for (let index = 0; index < canonical.length; index++) {
      const symbol = this.symbolFor(canonical[index] as string);
      let next = this.transition(state, symbol);
      if (next === -1) {
        next = this.addTransition(state, symbol);
        (this.children[state] as Set<number>).add(symbol);
      }
      state = next;
    }
    if (!this.terminal[state]) {
      this.terminal[state] = true;
      this._size++;
    }
    this.nodeValues[state] = value;
    this.touch();
    return this;
  }

  /** O(L): follows `base`/`check` transitions. */
  get(key: string): V | undefined {
    const state = this.walkState(this.normalize(key));
    return state === -1 || !this.terminal[state] ? undefined : this.nodeValues[state];
  }

  /** O(L): membership test. */
  has(key: string): boolean {
    const state = this.walkState(this.normalize(key));
    return state !== -1 && this.terminal[state] === true;
  }

  /** Amortized O(L + σ): removes `key` and returns empty states to the free list. */
  delete(key: string): boolean {
    const canonical = this.normalize(key);
    const state = this.findState(canonical);
    if (state === -1 || !this.terminal[state]) {
      return false;
    }
    this.terminal[state] = false;
    this.nodeValues[state] = undefined;
    this._size--;

    let current = state;
    while (
      current !== 0 &&
      !this.terminal[current] &&
      (this.children[current] as Set<number>).size === 0
    ) {
      const parent = this.check[current] as number;
      const symbol = current - (this.base[parent] as number);
      (this.children[parent] as Set<number>).delete(symbol);
      this.freeIndex(current);
      current = parent;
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
    let state = 0;
    for (let index = 0; index < canonical.length; index++) {
      const symbol = this.symbols.get(canonical[index] as string);
      if (symbol === undefined) {
        return false;
      }
      const next = this.transition(state, symbol);
      if (next === -1) {
        return false;
      }
      state = next;
    }
    return true;
  }

  /** O(L): the longest stored key that is a prefix of `key`. */
  longestPrefix(key: string): [string, V] | undefined {
    const canonical = this.normalize(key);
    let state = 0;
    let best: [string, V] | undefined =
      this.terminal[0] === true ? ["", this.nodeValues[0] as V] : undefined;
    for (let index = 0; index < canonical.length; index++) {
      const symbol = this.symbols.get(canonical[index] as string);
      if (symbol === undefined) {
        break;
      }
      const next = this.transition(state, symbol);
      if (next === -1) {
        break;
      }
      state = next;
      if (this.terminal[state]) {
        best = [canonical.slice(0, index + 1), this.nodeValues[state] as V];
      }
    }
    return best;
  }

  /** O(L + k): descends to the prefix state and enumerates children in character order. */
  protected override collectEntries(prefix: string): Array<[string, V]> {
    const state = this.walkState(prefix);
    const entries: Array<[string, V]> = [];
    if (state === -1) {
      return entries;
    }
    const stack: Array<{ state: number; key: string }> = [{ state, key: prefix }];
    while (stack.length > 0) {
      const frame = stack.pop() as { state: number; key: string };
      const current = frame.state;
      if (this.terminal[current]) {
        entries.push([frame.key, this.nodeValues[current] as V]);
      }
      const symbols = [...(this.children[current] as Set<number>)].sort((a, b) =>
        compareCodeUnits(this.chars[a] as string, this.chars[b] as string),
      );
      for (let index = symbols.length - 1; index >= 0; index--) {
        const symbol = symbols[index] as number;
        stack.push({
          state: (this.base[current] as number) + symbol,
          key: frame.key + (this.chars[symbol] as string),
        });
      }
    }
    return entries;
  }

  /** O(1): reinitializes the root state. */
  override clear(): void {
    this.base = [UNSET_BASE];
    this.check = [ROOT_CHECK];
    this.terminal = [false];
    this.nodeValues = [undefined];
    this.children = [new Set()];
    this.symbols.clear();
    this.chars.length = 1;
    this.freeList = [];
    this.freePositions.clear();
    this._size = 0;
    this.touch();
  }

  /** O(states + transitions): checks `base`/`check`, reachability, terminals, and symbols. */
  override validate(): true | string {
    if (
      this.base.length !== this.check.length ||
      this.check.length !== this.terminal.length ||
      this.check.length !== this.nodeValues.length ||
      this.check.length !== this.children.length
    ) {
      return "double-array columns have different lengths";
    }
    if (this.check[0] !== ROOT_CHECK) {
      return "root state is not marked as the root";
    }

    const seen = new Set<number>();
    const stack: number[] = [0];
    let terminals = 0;
    while (stack.length > 0) {
      const state = stack.pop() as number;
      if (seen.has(state)) {
        return "cycle or shared state detected";
      }
      seen.add(state);
      if (this.terminal[state]) {
        if (this.nodeValues[state] === undefined) {
          return `terminal state ${state} has an undefined value`;
        }
        terminals++;
      } else if (this.nodeValues[state] !== undefined) {
        return `non-terminal state ${state} has a value`;
      }
      const symbols = this.children[state];
      if (symbols === undefined) {
        return `used state ${state} has no child set`;
      }
      if (state !== 0 && !this.terminal[state] && symbols.size === 0) {
        return `state ${state} is a leaf without a value`;
      }
      for (const symbol of symbols) {
        if (!Number.isInteger(symbol) || symbol < 1 || symbol >= this.chars.length) {
          return `state ${state} has an invalid symbol ${String(symbol)}`;
        }
        const next = (this.base[state] as number) + symbol;
        if (next <= 0 || next >= this.check.length) {
          return `state ${state} transition lies outside the arrays`;
        }
        if (this.check[next] !== state) {
          return `state ${state} points at a slot owned by another state`;
        }
        stack.push(next);
      }
    }

    for (let index = 1; index < this.check.length; index++) {
      if (this.check[index] === FREE) {
        continue;
      }
      if (!seen.has(index)) {
        return `state ${index} is unreachable from the root`;
      }
      const parent = this.check[index] as number;
      if (parent < 0 || parent >= this.check.length) {
        return `state ${index} has an invalid parent`;
      }
      const symbol = index - (this.base[parent] as number);
      const siblings = this.children[parent];
      if (siblings === undefined || !siblings.has(symbol)) {
        return `state ${index} is not listed by its parent`;
      }
    }

    const seenChars = new Set<string>();
    for (let symbol = 1; symbol < this.chars.length; symbol++) {
      const char = this.chars[symbol] as string;
      if (seenChars.has(char)) {
        return `duplicate alphabet symbol ${JSON.stringify(char)}`;
      }
      seenChars.add(char);
      if (this.symbols.get(char) !== symbol) {
        return `alphabet map is inconsistent for ${JSON.stringify(char)}`;
      }
    }
    if (terminals !== this._size) {
      return `size ${this._size} does not match ${terminals} terminals`;
    }
    return true;
  }

  private walkState(key: string): number {
    let state = 0;
    for (let index = 0; index < key.length; index++) {
      const symbol = this.symbols.get(key[index] as string);
      if (symbol === undefined) {
        return -1;
      }
      const next = this.transition(state, symbol);
      if (next === -1) {
        return -1;
      }
      state = next;
    }
    return state;
  }

  private findState(key: string): number {
    const state = this.walkState(key);
    return state !== -1 && this.terminal[state] ? state : -1;
  }

  private transition(state: number, symbol: number): number {
    const base = this.base[state] as number;
    if (base === UNSET_BASE) {
      return -1;
    }
    const next = base + symbol;
    if (next <= 0 || next >= this.check.length) {
      return -1;
    }
    return this.check[next] === state ? next : -1;
  }

  private symbolFor(char: string): number {
    const existing = this.symbols.get(char);
    if (existing !== undefined) {
      return existing;
    }
    const symbol = this.chars.length;
    this.chars.push(char);
    this.symbols.set(char, symbol);
    return symbol;
  }

  private addTransition(state: number, symbol: number): number {
    if (this.base[state] === UNSET_BASE) {
      const slot = this.allocateSlotAtLeast(symbol);
      this.base[state] = slot - symbol;
      this.useSlot(slot, state);
      return slot;
    }

    const current = (this.base[state] as number) + symbol;
    if (current > 0 && current < this.check.length && this.check[current] === FREE) {
      this.useSlot(current, state);
      return current;
    }

    const oldBase = this.base[state] as number;
    const symbols = this.children[state] as Set<number>;
    const codes = [...symbols, symbol];
    const oldIndices = new Set<number>();
    for (const code of symbols) {
      oldIndices.add(oldBase + code);
    }
    const newBase = this.findRebase(codes, oldIndices);
    for (const code of symbols) {
      this.moveState(oldBase + code, newBase + code);
    }
    this.base[state] = newBase;
    const slot = newBase + symbol;
    this.useSlot(slot, state);
    return slot;
  }

  private findRebase(codes: readonly number[], oldIndices: ReadonlySet<number>): number {
    const sorted = [...codes].sort((a, b) => a - b);
    const minimum = sorted[0] as number;
    for (let index = this.freeList.length - 1; index >= 0; index--) {
      const slot = this.freeList[index] as number;
      if (slot < minimum || this.check[slot] !== FREE) {
        continue;
      }
      const candidate = slot - minimum;
      if (candidate >= 0 && this.candidateFits(candidate, sorted, oldIndices)) {
        this.removeFreeSlot(slot);
        return candidate;
      }
    }
    return this.check.length;
  }

  private candidateFits(
    base: number,
    codes: readonly number[],
    oldIndices: ReadonlySet<number>,
  ): boolean {
    for (const code of codes) {
      const index = base + code;
      if (index <= 0 || oldIndices.has(index)) {
        return false;
      }
      if (index < this.check.length && this.check[index] !== FREE) {
        return false;
      }
    }
    return true;
  }

  private allocateSlotAtLeast(minimum: number): number {
    for (let index = this.freeList.length - 1; index >= 0; index--) {
      const slot = this.freeList[index] as number;
      if (slot >= minimum && this.check[slot] === FREE) {
        this.removeFreeSlot(slot);
        return slot;
      }
    }
    const slot = Math.max(minimum, this.check.length);
    this.ensureCapacity(slot);
    return slot;
  }

  private useSlot(slot: number, parent: number): void {
    this.removeFreeSlot(slot);
    this.ensureCapacity(slot);
    this.check[slot] = parent;
    this.base[slot] = UNSET_BASE;
    this.terminal[slot] = false;
    this.nodeValues[slot] = undefined;
    this.children[slot] = new Set();
  }

  private moveState(oldIndex: number, newIndex: number): void {
    this.ensureCapacity(newIndex);
    this.removeFreeSlot(newIndex);
    const base = this.base[oldIndex] as number;
    const terminal = this.terminal[oldIndex] as boolean;
    const value = this.nodeValues[oldIndex];
    const symbols = this.children[oldIndex] as Set<number>;
    this.base[newIndex] = base;
    this.check[newIndex] = this.check[oldIndex] as number;
    this.terminal[newIndex] = terminal;
    this.nodeValues[newIndex] = value;
    this.children[newIndex] = symbols;
    if (base !== UNSET_BASE) {
      for (const symbol of symbols) {
        this.check[base + symbol] = newIndex;
      }
    }
    this.freeIndex(oldIndex);
  }

  private freeIndex(index: number): void {
    if (this.freePositions.has(index)) {
      return;
    }
    this.base[index] = UNSET_BASE;
    this.check[index] = FREE;
    this.terminal[index] = false;
    this.nodeValues[index] = undefined;
    this.children[index] = undefined;
    this.freePositions.set(index, this.freeList.length);
    this.freeList.push(index);
  }

  private removeFreeSlot(index: number): void {
    const position = this.freePositions.get(index);
    if (position === undefined) {
      return;
    }
    const last = this.freeList.pop() as number;
    if (position < this.freeList.length) {
      this.freeList[position] = last;
      this.freePositions.set(last, position);
    }
    this.freePositions.delete(index);
  }

  private ensureCapacity(index: number): void {
    while (this.check.length <= index) {
      this.base.push(UNSET_BASE);
      this.check.push(FREE);
      this.terminal.push(false);
      this.nodeValues.push(undefined);
      this.children.push(undefined);
    }
  }

  static deserialize<V>(json: unknown, options?: TrieOptions): DoubleArrayTrie<V> {
    const payload = readTrieEntries<V>(json, "DoubleArrayTrie");
    const trie = new DoubleArrayTrie<V>(mergeTrieOptions(payload.options, options));
    loadTrieEntries(trie, payload.entries);
    return trie;
  }
}
