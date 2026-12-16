import { HashMap } from "../../hash-tables/index.ts";
import { EngineBase } from "./engine-base.ts";
import {
  fieldWidths,
  forEachRuleVariant,
  isBetterRule,
  packetPrefixKey,
  packetMatchesRule,
  prefixKey,
} from "./fields.ts";
import type {
  CompiledRule,
  NormalizedPacket,
  PacketStructure,
} from "./types.ts";

interface TupleTable<V> {
  readonly lengths: readonly number[];
  readonly table: HashMap<string, CompiledRule<V>[]>;
}

/**
 * Tuple space search — the update-friendly engine.
 *
 * Every rule field is expanded into a disjoint list of dyadic prefixes (`src`, `dst`, `sport`,
 * `dport`, `proto`). A rule variant is grouped by its tuple of five prefix lengths, and each
 * distinct tuple owns a `HashMap` keyed by the masked prefix values. Inserting or deleting a rule
 * touches only the hash buckets for that rule's variants; lookups probe one hash table per
 * distinct tuple and scan the (usually tiny) bucket at the matching key.
 *
 * Performance (`N` rules, `T` distinct tuples, `V` average rule variants, `b` average bucket):
 * - Lookup: O(T) expected hash probes + O(total matching bucket entries) = O(T + b) expected,
 *   independent of N when tuples are few. Real rule sets have tens to hundreds of tuples.
 * - Insert/delete: O(V) expected hash operations, O(1) layout work for a single-prefix rule;
 *   range expansion can make V up to O(W^2) for a rule with two arbitrary port ranges.
 * - Space: O(total variants) entries plus one hash table per distinct tuple.
 * - Rebuild: O(total variants).
 *
 * Range-to-prefix expansion is what makes updates O(1) hash probes for exact or CIDR rules; the
 * tuple tables are deliberately kept independent so a single rule update never rebuilds anything.
 */
export class TupleSpaceEngine<V> extends EngineBase<V> {
  readonly structure: PacketStructure = "tuple-space";
  private readonly widths: readonly number[];
  private readonly tables = new Map<string, TupleTable<V>>();

  constructor(widths: readonly number[]) {
    super();
    this.widths = widths.slice();
  }

  protected override insertRule(rule: CompiledRule<V>): void {
    forEachRuleVariant(rule, (prefixes) => {
      const tupleKey = this.tupleKeyOfPrefixes(prefixes);
      let tuple = this.tables.get(tupleKey);
      if (tuple === undefined) {
        tuple = {
          lengths: prefixes.map((prefix) => prefix.length),
          table: new HashMap<string, CompiledRule<V>[]>(),
        };
        this.tables.set(tupleKey, tuple);
      }
      const key = this.keyOfPrefixes(prefixes);
      const bucket = tuple.table.get(key);
      if (bucket === undefined) {
        tuple.table.set(key, [rule]);
      } else {
        bucket.push(rule);
      }
    });
  }

  protected override deleteRule(rule: CompiledRule<V>): void {
    forEachRuleVariant(rule, (prefixes) => {
      const tupleKey = this.tupleKeyOfPrefixes(prefixes);
      const tuple = this.tables.get(tupleKey);
      if (tuple === undefined) {
        return;
      }
      const key = this.keyOfPrefixes(prefixes);
      const bucket = tuple.table.get(key);
      if (bucket === undefined) {
        return;
      }
      const kept = bucket.filter((entry) => entry.entry.id !== rule.entry.id);
      if (kept.length === 0) {
        tuple.table.delete(key);
      } else if (kept.length !== bucket.length) {
        tuple.table.set(key, kept);
      }
      if (tuple.table.size === 0) {
        this.tables.delete(tupleKey);
      }
    });
  }

  protected override lookupRule(
    packet: NormalizedPacket,
  ): CompiledRule<V> | undefined {
    let best: CompiledRule<V> | undefined;
    for (const tuple of this.tables.values()) {
      const key = this.keyOfPacket(packet, tuple.lengths);
      const bucket = tuple.table.get(key);
      if (bucket === undefined) {
        continue;
      }
      for (const rule of bucket) {
        // The tuple key already implies every field prefix matches; the full interval check
        // guards against any malformed layout while staying O(d) per candidate.
        if (
          packetMatchesRule(rule, packet) &&
          isBetterRule(rule, best)
        ) {
          best = rule;
        }
      }
    }
    return best;
  }

  protected override clearLayout(): void {
    this.tables.clear();
  }

  protected override validateLayout(): true | string {
    const seen = new Set<string>();
    for (const [tupleKey, tuple] of this.tables) {
      if (tuple.lengths.length !== 5) {
        return `tuple ${tupleKey} does not have five field lengths`;
      }
      for (let field = 0; field < 5; field++) {
        const length = tuple.lengths[field] as number;
        if (!Number.isInteger(length) || length < 0 || length > (this.widths[field] as number)) {
          return `tuple ${tupleKey} has invalid field length ${length}`;
        }
      }
      if (tupleKey !== tuple.lengths.join(",")) {
        return `tuple key ${tupleKey} does not match its lengths`;
      }
      const tableResult = tuple.table.validate();
      if (tableResult !== true) {
        return `tuple ${tupleKey}: ${tableResult}`;
      }
      if (tuple.table.size === 0) {
        return `tuple ${tupleKey} has an empty hash table`;
      }
      for (const [key, bucket] of tuple.table) {
        if (bucket.length === 0) {
          return `tuple ${tupleKey} has an empty bucket at ${key}`;
        }
        const ids = new Set<string>();
        for (const rule of bucket) {
          const id = rule.entry.id;
          if (this._rules.get(id) !== rule) {
            return `tuple ${tupleKey} references unknown rule ${id}`;
          }
          if (ids.has(id)) {
            return `tuple ${tupleKey} contains duplicate rule ${id} at ${key}`;
          }
          ids.add(id);
          seen.add(id);
        }
      }
    }
    if (seen.size !== this._rules.size) {
      return `tuple tables cover ${seen.size} of ${this._rules.size} rules`;
    }
    return true;
  }

  private tupleKeyOfPrefixes(prefixes: readonly { length: number }[]): string {
    return prefixes.map((prefix) => prefix.length).join(",");
  }

  private keyOfPrefixes(
    prefixes: readonly { start: bigint; length: number }[],
  ): string {
    const parts = new Array<string>(5);
    for (let field = 0; field < 5; field++) {
      parts[field] = prefixKey(
        prefixes[field] as { start: bigint; length: number },
        this.widths[field] as number,
      );
    }
    return parts.join("|");
  }

  private keyOfPacket(
    packet: NormalizedPacket,
    lengths: readonly number[],
  ): string {
    const parts = new Array<string>(5);
    for (let field = 0; field < 5; field++) {
      parts[field] = packetPrefixKey(
        packet.coords[field] as bigint,
        this.widths[field] as number,
        lengths[field] as number,
      );
    }
    return parts.join("|");
  }
}

/** Helper used by the classifier factory and tests to derive tuple widths. */
export function tupleWidthsForFamily(family: "ipv4" | "ipv6"): number[] {
  return fieldWidths(family);
}
