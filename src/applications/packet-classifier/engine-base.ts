import type {
  CompiledRule,
  NormalizedPacket,
  PacketStructure,
  RuleEntry,
} from "./types.ts";

/**
 * Internal contract implemented by every classification engine.
 *
 * Engines own a map of the compiled rules they hold. Dynamic engines update their layout on every
 * insert/delete; static engines mark the layout dirty and rebuild it lazily before the next lookup
 * (`set-pruning-trie`, `grid-of-tries`, `hicuts`, `hypercuts`, and `bit-vector`). `validate()`
 * defers layout checks while a static layout is dirty, matching the lazy-rebuild contract of the
 * IP router's compact engines.
 */
export interface ClassificationEngine<V> {
  readonly structure: PacketStructure;
  readonly size: number;
  insert(rule: CompiledRule<V>): void;
  delete(id: string): boolean;
  lookup(packet: NormalizedPacket): RuleEntry<V> | undefined;
  clear(): void;
  rebuild(rules: Iterable<CompiledRule<V>>): void;
  validate(): true | string;
}

/**
 * Shared rule bookkeeping for all engines. The base stores the canonical `id -> compiled rule`
 * map so replacement, deletion, snapshots, and validation have one implementation; subclasses
 * provide only their structure-specific layout and query.
 *
 * Performance of the base:
 * - `insert`/`delete`: O(1) map work plus O(subclass update) when the engine is dynamic, or O(1)
 *   dirty-bit work when the engine is static.
 * - `lookup`: O(subclass query), with one lazy O(subclass build) when a static engine is dirty.
 * - `rebuild`: O(number of rules + layout build).
 */
export abstract class EngineBase<V> implements ClassificationEngine<V> {
  abstract readonly structure: PacketStructure;
  protected readonly _rules = new Map<string, CompiledRule<V>>();
  protected _size = 0;
  protected dirty = false;

  /** Static engines have no incremental layout and rebuild from the rule map when needed. */
  protected get isStatic(): boolean {
    return false;
  }

  get size(): number {
    return this._size;
  }

  /**
   * O(1) bookkeeping plus the engine's update cost. Replacing an existing id keeps its rule
   * count and replaces both the canonical map entry and the engine layout entry.
   */
  insert(rule: CompiledRule<V>): void {
    const existing = this._rules.get(rule.entry.id);
    if (existing !== undefined) {
      this._rules.set(rule.entry.id, rule);
      if (this.isStatic) {
        this.dirty = true;
        return;
      }
      this.deleteRule(existing);
      this.insertRule(rule);
      return;
    }
    this._rules.set(rule.entry.id, rule);
    this._size++;
    if (this.isStatic) {
      this.dirty = true;
      return;
    }
    this.insertRule(rule);
  }

  /** O(1) bookkeeping plus the engine's delete cost; false when the id is absent. */
  delete(id: string): boolean {
    const existing = this._rules.get(id);
    if (existing === undefined) {
      return false;
    }
    this._rules.delete(id);
    this._size--;
    if (this.isStatic) {
      this.dirty = true;
      return true;
    }
    this.deleteRule(existing);
    return true;
  }

  /** O(engine query); static engines rebuild once when a prior update left the layout dirty. */
  lookup(packet: NormalizedPacket): RuleEntry<V> | undefined {
    if (this.isStatic && this.dirty) {
      this.buildLayout();
      this.dirty = false;
    }
    return this.lookupRule(packet)?.entry;
  }

  /** O(rules + layout build): discards the layout and rebuilds it from `rules`. */
  rebuild(rules: Iterable<CompiledRule<V>>): void {
    this._rules.clear();
    this._size = 0;
    for (const rule of rules) {
      this._rules.set(rule.entry.id, rule);
      this._size++;
    }
    if (this.isStatic) {
      this.buildLayout();
      this.dirty = false;
      return;
    }
    this.clearLayout();
    for (const rule of this._rules.values()) {
      this.insertRule(rule);
    }
  }

  /** O(engine clear); static engines become dirty and rebuild an empty layout on next lookup. */
  clear(): void {
    this._rules.clear();
    this._size = 0;
    this.clearLayout();
    this.dirty = this.isStatic;
  }

  /**
   * O(rules + layout validate): checks the canonical map and, when the layout is clean or the
   * engine is dynamic, the structure-specific invariants. A dirty static layout is valid by
   * construction of its rule map; its rebuilt layout is checked by the next lookup and validate.
   */
  validate(): true | string {
    if (this._size !== this._rules.size) {
      return `size ${this._size} does not match ${this._rules.size} stored rules`;
    }
    for (const [key, rule] of this._rules) {
      if (key !== rule.entry.id) {
        return `rule key ${key} does not match rule id ${rule.entry.id}`;
      }
      if (rule.lo.length !== 5 || rule.hi.length !== 5 || rule.prefixes.length !== 5) {
        return `rule ${key} does not have five field intervals`;
      }
    }
    if (this.isStatic && this.dirty) {
      return true;
    }
    return this.validateLayout();
  }

  /** Dynamic engines override to maintain a layout entry per inserted rule. */
  protected insertRule(_rule: CompiledRule<V>): void {}

  /** Dynamic engines override to remove a layout entry per deleted rule. */
  protected deleteRule(_rule: CompiledRule<V>): void {}

  /** Structure-specific query over the authoritative rule map and built layout. */
  protected abstract lookupRule(packet: NormalizedPacket): CompiledRule<V> | undefined;

  /** Rebuild a static layout from the authoritative rule map. */
  protected buildLayout(): void {}

  /** Discard layout state on clear/rebuild. */
  protected abstract clearLayout(): void;

  /** Structure-specific validation over the built layout. */
  protected abstract validateLayout(): true | string;
}
