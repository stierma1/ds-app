import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import { BitVectorEngine } from "./bit-vector.ts";
import { DecisionTreeEngine } from "./decision-tree.ts";
import type { ClassificationEngine } from "./engine-base.ts";
import {
  assertPacketFamily,
  assertRuleId,
  compileRule,
  fieldWidths,
  normalizePacket,
} from "./fields.ts";
import { GridOfTriesEngine } from "./grid-of-tries.ts";
import { HierarchicalTrieEngine } from "./hierarchical-trie.ts";
import { SetPruningTrieEngine } from "./set-pruning-trie.ts";
import { TupleSpaceEngine } from "./tuple-space.ts";
import {
  DEFAULT_PACKET_STRUCTURE,
  type ClassifierDeserializeOptions,
  type ClassifierOptions,
  type CompiledRule,
  type Packet,
  type PacketFamily,
  type PacketStructure,
  type PortSpec,
  type ProtocolSpec,
  type RuleEntry,
  type RuleInput,
} from "./types.ts";

const STRUCTURES: readonly PacketStructure[] = [
  "hierarchical-trie",
  "set-pruning-trie",
  "grid-of-tries",
  "tuple-space",
  "hicuts",
  "hypercuts",
  "bit-vector",
];

/** O(1): validates an engine name and narrows its type. */
export function assertPacketStructure(
  value: unknown,
): asserts value is PacketStructure {
  if (!STRUCTURES.includes(value as PacketStructure)) {
    throw new TypeError(
      `structure must be one of ${STRUCTURES.join(", ")}`,
    );
  }
}

interface ResolvedClassifierOptions {
  readonly family: PacketFamily;
  readonly structure: PacketStructure;
  readonly widths: number[];
  readonly binth: number;
  readonly maxDepth: number;
  readonly maxCuts: number;
  readonly maxChildren: number;
  readonly spfac: number;
}

function resolveOptions(options: ClassifierOptions): ResolvedClassifierOptions {
  if (
    options === null ||
    typeof options !== "object" ||
    Array.isArray(options)
  ) {
    throw new TypeError("Classifier options must be an object");
  }
  const family = options.family ?? "ipv4";
  assertPacketFamily(family);
  const structure = options.structure ?? DEFAULT_PACKET_STRUCTURE;
  assertPacketStructure(structure);
  const binth = options.binth ?? 8;
  if (!Number.isInteger(binth) || binth < 1) {
    throw new RangeError("binth must be a positive integer");
  }
  const maxDepth = options.maxDepth ?? 16;
  if (!Number.isInteger(maxDepth) || maxDepth < 1) {
    throw new RangeError("maxDepth must be a positive integer");
  }
  const maxCuts = options.maxCuts ?? 6;
  if (!Number.isInteger(maxCuts) || maxCuts < 2) {
    throw new RangeError("maxCuts must be an integer of at least 2");
  }
  const maxChildren = options.maxChildren ?? 16;
  if (!Number.isInteger(maxChildren) || maxChildren < 2) {
    throw new RangeError("maxChildren must be an integer of at least 2");
  }
  const spfac = options.spfac ?? 4;
  if (typeof spfac !== "number" || !Number.isFinite(spfac) || spfac <= 0) {
    throw new RangeError("spfac must be a positive finite number");
  }
  return {
    family,
    structure,
    widths: fieldWidths(family),
    binth,
    maxDepth,
    maxCuts,
    maxChildren,
    spfac,
  };
}

function createEngine<V>(
  resolved: ResolvedClassifierOptions,
): ClassificationEngine<V> {
  switch (resolved.structure) {
    case "hierarchical-trie":
      return new HierarchicalTrieEngine<V>(resolved.widths);
    case "set-pruning-trie":
      return new SetPruningTrieEngine<V>(resolved.widths);
    case "grid-of-tries":
      return new GridOfTriesEngine<V>(resolved.widths);
    case "tuple-space":
      return new TupleSpaceEngine<V>(resolved.widths);
    case "hicuts":
      return new DecisionTreeEngine<V>("hicuts", resolved.widths, {
        binth: resolved.binth,
        maxDepth: resolved.maxDepth,
        maxCuts: resolved.maxCuts,
        maxChildren: resolved.maxChildren,
        spfac: resolved.spfac,
      });
    case "hypercuts":
      return new DecisionTreeEngine<V>("hypercuts", resolved.widths, {
        binth: resolved.binth,
        maxDepth: resolved.maxDepth,
        maxCuts: resolved.maxCuts,
        maxChildren: resolved.maxChildren,
        spfac: resolved.spfac,
      });
    case "bit-vector":
      return new BitVectorEngine<V>(resolved.widths);
    default:
      throw new TypeError(`unknown packet structure ${String(resolved.structure)}`);
  }
}

/**
 * A stateful multi-dimensional packet-classification solver.
 *
 * The classifier owns the authoritative `id -> rule` map in insertion order. `addRule` validates
 * and compiles a five-tuple rule (canonical CIDR prefixes, normalized ports and protocol), then
 * feeds it to the selected engine. `classify` returns the highest-priority rule whose every field
 * covers the packet; equal priorities are broken by earlier insertion. Rules are replaced by id
 * and can be removed by id.
 *
 * Performance of the solver (`N` rules, `T` distinct prefix tuples, `d = 5`, `W` field widths):
 *
 * | Structure | Lookup | Add/remove | Build/space |
 * |-----------|--------|------------|-------------|
 * | `tuple-space` (default) | O(T) hash probes + bucket scan | O(variants) expected, incremental | O(total variants) entries |
 * | `hierarchical-trie` | O(W^d) backtracking worst case | O(d·W) per variant, incremental | O(nodes) |
 * | `set-pruning-trie` | O(d·W), no backtracking | O(1) dirty; O(build) lazy rebuild | O(N^d·W) worst |
 * | `grid-of-tries` | O(W_src·W_dst + candidates) | O(1) dirty; O(build) lazy rebuild | O(N·W) |
 * | `bit-vector` | O(d·log N + d·N/32) words | O(1) dirty; O(build) lazy rebuild | O(d·N²/32) bits |
 * | `hicuts` / `hypercuts` | tree depth + ≤binth scan | O(1) dirty; O(build) lazy rebuild | rule-set dependent |
 *
 * Public container operations are O(N) snapshots: iteration is fail-fast, `toArray` is ordered by
 * insertion sequence, and `validate()` checks both the canonical rule map and the engine layout.
 * `build()`/`rebuild()` eagerly builds a static layout from the canonical map; dynamic engines
 * rebuild by replaying insertions. Serialization stores family, structure, resolved options, and
 * the rules; internal layouts are rebuilt on deserialize.
 */
export class Classifier<V = string> extends ContainerBase<RuleEntry<V>> {
  /** Address family fixed at construction. */
  readonly family: PacketFamily;
  /** Classification engine selected at construction. */
  readonly structure: PacketStructure;
  /** Fixed per-field widths `[src, dst, sport, dport, proto]`. */
  readonly widths: readonly number[];

  private readonly engine: ClassificationEngine<V>;
  private readonly rules = new Map<string, CompiledRule<V>>();
  private nextSeq = 0;
  private nextAutoId = 0;
  private readonly optionValues: ResolvedClassifierOptions;

  constructor(options: ClassifierOptions = {}) {
    super();
    this.optionValues = resolveOptions(options);
    this.family = this.optionValues.family;
    this.structure = this.optionValues.structure;
    this.widths = this.optionValues.widths;
    this.engine = createEngine<V>(this.optionValues);
  }

  /**
   * O(engine insert): validates, canonicalizes, and installs a rule. If `input.id` names an
   * existing rule, its priority/fields/action are replaced while its insertion sequence is kept.
   * Without an id, a unique `rule-<n>` id is generated.
   */
  addRule(input: RuleInput<V>): this {
    if (
      input === null ||
      typeof input !== "object" ||
      Array.isArray(input)
    ) {
      throw new TypeError("rule must be an object");
    }
    let id: string;
    let existing: CompiledRule<V> | undefined;
    if (input.id !== undefined) {
      assertRuleId(input.id);
      id = input.id;
      existing = this.rules.get(id);
    } else {
      do {
        id = `rule-${this.nextAutoId++}`;
      } while (this.rules.has(id));
    }
    const seq = existing === undefined ? this.nextSeq++ : existing.seq;
    const compiled = compileRule(input, this.family, id, seq);
    const existed = existing !== undefined;
    this.rules.set(id, compiled);
    this.engine.insert(compiled);
    if (!existed) {
      this._size++;
    }
    this.touch();
    return this;
  }

  /** O(k · engine insert): adds rules in order. */
  addRules(inputs: Iterable<RuleInput<V>>): this {
    for (const input of inputs) {
      this.addRule(input);
    }
    return this;
  }

  /** O(engine delete): removes a rule by id; returns whether it existed. */
  deleteRule(id: string): boolean {
    assertRuleId(id);
    const existing = this.rules.get(id);
    if (existing === undefined) {
      return false;
    }
    this.rules.delete(id);
    this.engine.delete(id);
    this._size--;
    this.touch();
    return true;
  }

  /** Alias for `deleteRule`. */
  removeRule(id: string): boolean {
    return this.deleteRule(id);
  }

  /** Alias for `deleteRule`, matching Map-like ergonomics. */
  delete(id: string): boolean {
    return this.deleteRule(id);
  }

  /** Alias for `deleteRule`. */
  remove(id: string): boolean {
    return this.deleteRule(id);
  }

  /** O(1): exact rule lookup by id. */
  getRule(id: string): RuleEntry<V> | undefined {
    assertRuleId(id);
    return this.rules.get(id)?.entry;
  }

  /** O(1): whether a rule id is installed. */
  hasRule(id: string): boolean {
    return typeof id === "string" && id.length > 0 && this.rules.has(id);
  }

  /**
   * O(engine lookup): classifies one packet and returns the winning rule, or `undefined` when no
   * installed rule covers all five fields. Complexities are listed on {@link Classifier}.
   */
  classify(packet: Packet): RuleEntry<V> | undefined {
    const normalized = normalizePacket(packet, this.family);
    return this.engine.lookup(normalized);
  }

  /** Alias for `classify`. */
  lookup(packet: Packet): RuleEntry<V> | undefined {
    return this.classify(packet);
  }

  /** Alias for `classify`. */
  match(packet: Packet): RuleEntry<V> | undefined {
    return this.classify(packet);
  }

  /**
   * O(rules + engine build): eagerly builds the engine layout from the canonical map. Static
   * engines normally build lazily on the next lookup; this makes the cost explicit.
   */
  build(): this {
    this.engine.rebuild(this.rules.values());
    return this;
  }

  /** Alias for `build`. */
  rebuild(): this {
    return this.build();
  }

  /** O(n): snapshot of rules in insertion order. */
  override toArray(): RuleEntry<V>[] {
    return [...this.rules.values()]
      .sort((left, right) => left.seq - right.seq)
      .map((rule) => rule.entry);
  }

  /** O(n log n) to sort the snapshot, then fail-fast iteration. */
  entries(): IterableIterator<RuleEntry<V>> {
    return this.snapshotIterator(this.toArray());
  }

  /** Same as `entries()`. */
  override [Symbol.iterator](): IterableIterator<RuleEntry<V>> {
    return this.entries();
  }

  /** O(1) map clear plus O(engine clear); static engines become dirty for an empty rebuild. */
  override clear(): void {
    this.rules.clear();
    this._size = 0;
    this.nextSeq = 0;
    this.nextAutoId = 0;
    this.engine.clear();
    this.touch();
  }

  /**
   * O(N + layout validate) without rebuilding: verifies every canonical rule, mask/interval
   * consistency, engine size agreement, and then the engine's own invariants.
   */
  override validate(): true | string {
    if (this._size !== this.rules.size) {
      return `size ${this._size} does not match ${this.rules.size} rules`;
    }
    for (const [id, rule] of this.rules) {
      const entry = rule.entry;
      if (id !== entry.id) {
        return `rule key ${id} does not match rule id ${entry.id}`;
      }
      if (!Number.isFinite(entry.priority)) {
        return `rule ${id} has a non-finite priority`;
      }
      if (rule.lo.length !== 5 || rule.hi.length !== 5 || rule.prefixes.length !== 5) {
        return `rule ${id} does not have five compiled fields`;
      }
      for (let field = 0; field < 5; field++) {
        const lo = rule.lo[field] as bigint;
        const hi = rule.hi[field] as bigint;
        const width = this.widths[field] as number;
        if (lo < 0n || hi >= (1n << BigInt(width)) || lo > hi) {
          return `rule ${id} has an invalid interval in field ${field}`;
        }
        if ((rule.prefixes[field] as readonly unknown[]).length === 0) {
          return `rule ${id} has no prefix decomposition in field ${field}`;
        }
      }
      if (
        entry.sport.length !== 2 ||
        entry.dport.length !== 2 ||
        entry.sport[0] > entry.sport[1] ||
        entry.dport[0] > entry.dport[1]
      ) {
        return `rule ${id} has invalid port ranges`;
      }
      if (entry.action === undefined) {
        return `rule ${id} has an undefined action`;
      }
    }
    if (this.engine.size !== this.rules.size) {
      return `engine size ${this.engine.size} does not match ${this.rules.size} rules`;
    }
    return this.engine.validate();
  }

  /** O(n): serializes family, structure, resolved engine options, and rules in insertion order. */
  override serialize(): string {
    const payload: Array<Record<string, unknown>> = [];
    for (const rule of [...this.rules.values()].sort((a, b) => a.seq - b.seq)) {
      if (rule.entry.action === undefined) {
        throw new TypeError(`rule ${rule.entry.id} has an undefined action`);
      }
      payload.push({
        id: rule.entry.id,
        priority: rule.entry.priority,
        src: rule.entry.src,
        dst: rule.entry.dst,
        sport: [...rule.entry.sport],
        dport: [...rule.entry.dport],
        proto: rule.entry.proto,
        action: rule.entry.action,
      });
    }
    return serializeRecord("Classifier", {
      family: this.family,
      structure: this.structure,
      options: {
        binth: this.optionValues.binth,
        maxDepth: this.optionValues.maxDepth,
        maxCuts: this.optionValues.maxCuts,
        maxChildren: this.optionValues.maxChildren,
        spfac: this.optionValues.spfac,
      },
      rules: payload,
    });
  }

  /**
   * O(n · engine insert): rebuilds a classifier from `serialize()`. The serialized family is
   * authoritative; an explicit `family` option must match it. A `structure` override reselects
   * the engine for the same rules, which is how callers compare engines on one rule set.
   */
  static deserialize<V = string>(
    json: unknown,
    options: ClassifierDeserializeOptions = {},
  ): Classifier<V> {
    if (
      options === null ||
      typeof options !== "object" ||
      Array.isArray(options)
    ) {
      throw new TypeError("deserialize options must be an object");
    }
    const record = parseSerialized(json, "Classifier");
    const family = readString(record, "family");
    assertPacketFamily(family);
    const structure = readString(record, "structure");
    assertPacketStructure(structure);
    if (options.family !== undefined && options.family !== family) {
      throw new TypeError(
        "serialized family does not match the requested family",
      );
    }
    const rawOptions = readObject(record.options, "options");
    const merged: ClassifierOptions = {
      family,
      structure: options.structure ?? structure,
      binth: options.binth ?? optionalInteger(rawOptions, "binth"),
      maxDepth: options.maxDepth ?? optionalInteger(rawOptions, "maxDepth"),
      maxCuts: options.maxCuts ?? optionalInteger(rawOptions, "maxCuts"),
      maxChildren:
        options.maxChildren ?? optionalInteger(rawOptions, "maxChildren"),
      spfac: options.spfac ?? optionalNumber(rawOptions, "spfac"),
    };
    const classifier = new Classifier<V>(merged);
    const rawRules = readArray(record, "rules");
    const seen = new Set<string>();
    for (let index = 0; index < rawRules.length; index++) {
      const item = readObject(rawRules[index], `rules[${index}]`);
      const id = readString(item, "id");
      if (seen.has(id)) {
        throw new TypeError(`serialized rules contain duplicate id ${id}`);
      }
      seen.add(id);
      const priority = readNumber(item, "priority");
      const src = readString(item, "src");
      const dst = readString(item, "dst");
      if (item.sport === undefined || item.dport === undefined || item.proto === undefined) {
        throw new TypeError(
          `rules[${index}] must include sport, dport, and proto`,
        );
      }
      const action = readValue<V>(item.action, `rules[${index}].action`);
      classifier.addRule({
        id,
        priority,
        src,
        dst,
        sport: item.sport as PortSpec,
        dport: item.dport as PortSpec,
        proto: item.proto as ProtocolSpec,
        action,
      });
    }
    const validation = classifier.validate();
    if (validation !== true) {
      throw new TypeError(`Invalid Classifier payload: ${validation}`);
    }
    return classifier;
  }
}

function optionalNumber(
  record: Record<string, unknown>,
  key: string,
): number | undefined {
  if (record[key] === undefined) {
    return undefined;
  }
  return readNumber(record, key);
}

function optionalInteger(
  record: Record<string, unknown>,
  key: string,
): number | undefined {
  const value = optionalNumber(record, key);
  if (value === undefined) {
    return undefined;
  }
  if (!Number.isInteger(value)) {
    throw new TypeError(`options.${key} must be an integer`);
  }
  return value;
}


