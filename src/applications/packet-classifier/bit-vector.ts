import { BitSet } from "../../sets/index.ts";
import { IntervalTree } from "../../interval-trees/index.ts";
import { EngineBase } from "./engine-base.ts";
import { compareRulePrecedence, packetMatchesRule } from "./fields.ts";
import type {
  CompiledRule,
  NormalizedPacket,
  PacketStructure,
} from "./types.ts";

interface FieldIndex<V> {
  readonly boundaries: readonly bigint[];
  readonly bitsets: readonly BitSet[];
  /** IntervalTree is used for coordinate widths that fit exactly in a JS number (≤32 bits). */
  readonly tree: IntervalTree<number> | null;
  readonly width: number;
}

/**
 * Bit-vector classification (the bitmap-intersection scheme).
 *
 * Rules are sorted by precedence (highest priority, then insertion order). For each field, the
 * rule boundaries split the field axis into elementary intervals; each interval stores an
 * `N`-bit `BitSet` of the rule indices covering it. A lookup binary-searches (or stabs an
 * `IntervalTree` for numeric-safe widths) one interval per field, intersects the five Bitsets
 * word-parallel, and takes the lowest set bit.
 *
 * Performance (`N` rules, `d = 5` fields, `L` elementary intervals per field, `w = 32` bits):
 * - Lookup: O(d·log L) interval lookups + O(d·N/w) word operations for the ANDs, plus O(N/w)
 *   to find the first set bit. This is cache-friendly and predictable for moderate N.
 * - Build/rebuild: O(d·N·L/32) bit operations and O(d·N·L/32) bits of memory worst case; in
 *   practice L is bounded by the number of distinct rule boundaries (≤ 2N+2 per field), so
 *   space is O(d·N²/w) bits.
 * - Update: static. Any insert/delete marks the vectors dirty and forces an O(build) rebuild
 *   before the next lookup; use tuple-space for high update rates.
 *
 * `IntervalTree` (Part 17) answers the per-field interval lookup for IPv4 and the 16/8-bit
 * port/protocol fields; IPv6 address fields use a bigint binary search because IntervalTree
 * coordinates are JS numbers.
 */
export class BitVectorEngine<V> extends EngineBase<V> {
  readonly structure: PacketStructure = "bit-vector";
  private readonly widths: readonly number[];
  private orderedRules: CompiledRule<V>[] = [];
  private fields: FieldIndex<V>[] = [];

  constructor(widths: readonly number[]) {
    super();
    this.widths = widths.slice();
  }

  protected override get isStatic(): boolean {
    return true;
  }

  protected override buildLayout(): void {
    const rules = [...this._rules.values()].sort(compareRulePrecedence);
    this.orderedRules = rules;
    this.fields = [];
    const count = rules.length;
    if (count === 0) {
      return;
    }
    for (let field = 0; field < 5; field++) {
      const width = this.widths[field] as number;
      const max = 1n << BigInt(width);
      const boundarySet = new Set<bigint>([0n, max]);
      for (const rule of rules) {
        boundarySet.add(rule.lo[field] as bigint);
        boundarySet.add((rule.hi[field] as bigint) + 1n);
      }
      const boundaries = [...boundarySet].sort((a, b) =>
        a < b ? -1 : a > b ? 1 : 0,
      );
      const boundaryIndex = new Map<bigint, number>();
      for (let index = 0; index < boundaries.length; index++) {
        boundaryIndex.set(boundaries[index] as bigint, index);
      }
      const segmentCount = boundaries.length - 1;
      const bitsets = new Array<BitSet>(segmentCount);
      for (let segment = 0; segment < segmentCount; segment++) {
        bitsets[segment] = new BitSet(count);
      }
      for (let ruleIndex = 0; ruleIndex < count; ruleIndex++) {
        const rule = rules[ruleIndex] as CompiledRule<V>;
        const start = boundaryIndex.get(rule.lo[field] as bigint) as number;
        const endBoundary = boundaryIndex.get(
          (rule.hi[field] as bigint) + 1n,
        ) as number;
        for (let segment = start; segment < endBoundary; segment++) {
          (bitsets[segment] as BitSet).add(ruleIndex);
        }
      }
      let tree: IntervalTree<number> | null = null;
      if (width <= 32) {
        tree = new IntervalTree<number>();
        for (let segment = 0; segment < segmentCount; segment++) {
          tree.insert(
            {
              lo: Number(boundaries[segment] as bigint),
              hi: Number((boundaries[segment + 1] as bigint) - 1n),
            },
            segment,
          );
        }
      }
      this.fields.push({ boundaries, bitsets, tree, width });
    }
  }

  protected override lookupRule(
    packet: NormalizedPacket,
  ): CompiledRule<V> | undefined {
    if (this.orderedRules.length === 0) {
      return undefined;
    }
    let intersection: BitSet | null = null;
    for (let field = 0; field < 5; field++) {
      const index = this.fields[field] as FieldIndex<V>;
      const segment = this.locateSegment(
        index,
        packet.coords[field] as bigint,
      );
      if (segment === undefined) {
        return undefined;
      }
      const bits = index.bitsets[segment] as BitSet;
      if (intersection === null) {
        intersection = bits;
      } else {
        intersection = intersection.intersection(bits);
      }
      if (intersection.size === 0) {
        return undefined;
      }
    }
    const first = (intersection as BitSet).toArray()[0];
    if (first === undefined) {
      return undefined;
    }
    const winner = this.orderedRules[first];
    // The vectors encode intervals directly, so the winner is guaranteed to match. Keep the
    // explicit check to catch any stale layout during development and validation.
    if (winner === undefined || !packetMatchesRule(winner, packet)) {
      return undefined;
    }
    return winner;
  }

  protected override clearLayout(): void {
    this.orderedRules = [];
    this.fields = [];
  }

  protected override validateLayout(): true | string {
    if (this.orderedRules.length !== this._rules.size) {
      return `ordered rule count ${this.orderedRules.length} does not match ${this._rules.size}`;
    }
    for (let index = 0; index < this.orderedRules.length; index++) {
      const rule = this.orderedRules[index] as CompiledRule<V>;
      if (this._rules.get(rule.entry.id) !== rule) {
        return `ordered rule ${rule.entry.id} is not in the authoritative map`;
      }
      if (
        index > 0 &&
        compareRulePrecedence(
          this.orderedRules[index - 1] as CompiledRule<V>,
          rule,
        ) >= 0
      ) {
        return "ordered rules are not sorted by precedence";
      }
    }
    if (this.orderedRules.length === 0) {
      return this.fields.length === 0 ? true : "empty layout has field indexes";
    }
    if (this.fields.length !== 5) {
      return `expected five field indexes, found ${this.fields.length}`;
    }
    for (let field = 0; field < 5; field++) {
      const index = this.fields[field] as FieldIndex<V>;
      if (index.width !== this.widths[field]) {
        return `field ${field} width mismatch`;
      }
      if (index.boundaries.length < 2) {
        return `field ${field} has too few boundaries`;
      }
      for (let i = 1; i < index.boundaries.length; i++) {
        if ((index.boundaries[i - 1] as bigint) >= (index.boundaries[i] as bigint)) {
          return `field ${field} boundaries are not strictly increasing`;
        }
      }
      if (index.bitsets.length !== index.boundaries.length - 1) {
        return `field ${field} bitset count does not match boundaries`;
      }
      for (let segment = 0; segment < index.bitsets.length; segment++) {
        const result = (index.bitsets[segment] as BitSet).validate();
        if (result !== true) {
          return `field ${field} segment ${segment}: ${result}`;
        }
      }
      if (index.tree !== null) {
        const result = index.tree.validate();
        if (result !== true) {
          return `field ${field} interval tree: ${result}`;
        }
      }
      for (let ruleIndex = 0; ruleIndex < this.orderedRules.length; ruleIndex++) {
        const rule = this.orderedRules[ruleIndex] as CompiledRule<V>;
        const segment = this.binarySearch(
          index.boundaries,
          rule.lo[field] as bigint,
        );
        if (segment === undefined) {
          return `field ${field} cannot locate rule ${rule.entry.id}`;
        }
        if (!(index.bitsets[segment] as BitSet).has(ruleIndex)) {
          return `field ${field} segment ${segment} misses rule ${rule.entry.id}`;
        }
      }
    }
    return true;
  }

  private locateSegment(
    index: FieldIndex<V>,
    coord: bigint,
  ): number | undefined {
    if (index.tree !== null) {
      const found = index.tree.stab(Number(coord));
      return found.length === 0 ? undefined : (found[0] as number);
    }
    return this.binarySearch(index.boundaries, coord);
  }

  private binarySearch(
    boundaries: readonly bigint[],
    coord: bigint,
  ): number | undefined {
    let low = 0;
    let high = boundaries.length;
    while (low < high) {
      const mid = (low + high) >> 1;
      if ((boundaries[mid] as bigint) <= coord) {
        low = mid + 1;
      } else {
        high = mid;
      }
    }
    const segment = low - 1;
    if (segment < 0 || segment >= boundaries.length - 1) {
      return undefined;
    }
    return segment;
  }
}
