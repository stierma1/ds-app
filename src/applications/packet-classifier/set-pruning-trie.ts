import { EngineBase } from "./engine-base.ts";
import {
  bitOf,
  collectRuleVariants,
  isBetterRule,
  packetMatchesRule,
} from "./fields.ts";
import type {
  CompiledRule,
  NormalizedPacket,
  PacketStructure,
} from "./types.ts";
import type { RuleVariant } from "./fields.ts";

class SetPruneNode<V> {
  readonly children: [SetPruneNode<V> | undefined, SetPruneNode<V> | undefined] =
    [undefined, undefined];
  /** Variants whose prefix for this node's field ends exactly at this node. */
  readonly local: RuleVariant<V>[] = [];
  /** Inherited + local rules organized by the next field. */
  next: SetPruneNode<V> | null = null;
}

/**
 * Set-pruning trie — the static query-optimized prefix engine.
 *
 * It starts from the same nested per-field tries as the hierarchical trie, but every node's
 * next-field trie is built from the accumulated annotations of its ancestors as well as its own.
 * When a lookup descends to the deepest existing node along the packet's bit path in a field, that
 * node's next-field trie already contains every rule whose current-field prefix was an ancestor of
 * the packet, so the search never backtracks between fields.
 *
 * To limit replication further, a node with no local annotations shares its parent's next-field
 * trie instead of rebuilding an identical copy, and the builder orders fields so fields with the
 * fewest distinct prefixes are processed first. That ordering is invisible to lookups (the
 * classifier checks every field) but keeps the accumulated rule sets small on realistic rule
 * sets where protocol and ports have far fewer distinct values than addresses.
 *
 * Performance (`W = 32/32/16/16/8` bits for IPv4, `N` rules, `V` variants):
 * - Lookup: O(sum of field widths) = O(d · W) node visits, no backtracking. At the last field the
 *   trie path is scanned for all shorter prefixes. This is the fastest prefix-trie lookup.
 * - Build/rebuild: O(total replicated variant copies) time and space. Worst-case space is
 *   O(N^d · W) in adversarial nested-prefix rule sets (and O(N · d · W) for disjoint prefixes);
 *   the next-field tries replicate inherited rules for every branching ancestor.
 * - Update: static. Insert/delete marks the layout dirty; the next lookup rebuilds the whole
 *   set-pruning layout. Use tuple-space or hierarchical-trie for frequent updates.
 */
export class SetPruningTrieEngine<V> extends EngineBase<V> {
  readonly structure: PacketStructure = "set-pruning-trie";
  private readonly widths: readonly number[];
  private root: SetPruneNode<V> | null = null;
  /**
   * Dimension order used for the nested tries. `precedence` does not matter for correctness, so
   * the builder processes fields with the fewest distinct prefixes first; this keeps the
   * accumulated annotation sets small for fields with many wildcards or repeated values.
   */
  private order: number[] = [0, 1, 2, 3, 4];

  constructor(widths: readonly number[]) {
    super();
    this.widths = widths.slice();
  }

  protected override get isStatic(): boolean {
    return true;
  }

  protected override buildLayout(): void {
    const variants = collectRuleVariants(this._rules.values());
    if (variants.length === 0) {
      this.root = null;
      return;
    }
    const counts: number[] = [];
    for (let field = 0; field < 5; field++) {
      const seen = new Set<string>();
      for (const variant of variants) {
        const prefix = variant.prefixes[field] as {
          readonly start: bigint;
          readonly length: number;
        };
        seen.add(`${prefix.start.toString(16)}/${prefix.length}`);
      }
      counts.push(seen.size);
    }
    this.order = [0, 1, 2, 3, 4].sort((a, b) => {
      const byCount = (counts[a] as number) - (counts[b] as number);
      return byCount !== 0 ? byCount : a - b;
    });
    this.root = this.buildDimension(0, variants);
  }

  protected override lookupRule(
    packet: NormalizedPacket,
  ): CompiledRule<V> | undefined {
    if (this.root === null) {
      return undefined;
    }
    return this.queryDimension(this.root, 0, packet, undefined);
  }

  protected override clearLayout(): void {
    this.root = null;
  }

  protected override validateLayout(): true | string {
    if (this.root === null) {
      return this._rules.size === 0 ? true : "empty layout still has rules";
    }
    if (this.order.length !== 5 || new Set(this.order).size !== 5) {
      return "field order is not a permutation of the five fields";
    }
    const visited = new Set<SetPruneNode<V>>();
    const seenRules = new Set<string>();
    let error: string | null = null;
    const walk = (node: SetPruneNode<V>, field: number, depth: number): void => {
      if (error !== null || visited.has(node)) {
        return;
      }
      visited.add(node);
      const width = this.widths[this.order[field] as number] as number;
      if (depth > width) {
        error = `field ${field} node exceeds width ${width}`;
        return;
      }
      for (const variant of node.local) {
        const id = variant.rule.entry.id;
        if (this._rules.get(id) !== variant.rule) {
          error = `node references unknown rule ${id}`;
          return;
        }
        const prefix = variant.prefixes[this.order[field] as number];
        if (prefix === undefined || prefix.length !== depth) {
          error = `node at depth ${depth} stores an incompatible prefix for rule ${id}`;
          return;
        }
        seenRules.add(id);
      }
      if (field < 4 && node.next !== null) {
        walk(node.next, field + 1, 0);
        if (error !== null) {
          return;
        }
      }
      for (let bit = 0; bit < 2; bit++) {
        const child = node.children[bit];
        if (child !== undefined) {
          if (depth === width) {
            error = `field ${field} trie has a child below its width`;
            return;
          }
          walk(child, field, depth + 1);
          if (error !== null) {
            return;
          }
        }
      }
    };
    walk(this.root, 0, 0);
    if (error !== null) {
      return error;
    }
    if (seenRules.size !== this._rules.size) {
      return `set-pruning trie stores ${seenRules.size} of ${this._rules.size} rules`;
    }
    return true;
  }

  private buildDimension(
    dim: number,
    variants: readonly RuleVariant<V>[],
  ): SetPruneNode<V> {
    const root = new SetPruneNode<V>();
    const field = this.order[dim] as number;
    const width = this.widths[field] as number;
    for (const variant of variants) {
      const prefix = variant.prefixes[field] as {
        readonly start: bigint;
        readonly length: number;
      };
      let node = root;
      for (let depth = 0; depth < prefix.length; depth++) {
        const bit = bitOf(prefix.start, width, depth);
        let child = node.children[bit];
        if (child === undefined) {
          child = new SetPruneNode<V>();
          node.children[bit] = child;
        }
        node = child;
      }
      node.local.push(variant);
    }
    const annotate = (
      node: SetPruneNode<V>,
      parentAccum: readonly RuleVariant<V>[],
      parentNext: SetPruneNode<V> | null,
    ): void => {
      const accumulated =
        node.local.length === 0
          ? parentAccum
          : [...parentAccum, ...node.local];
      if (dim < 4) {
        if (accumulated.length === 0) {
          node.next = null;
        } else if (node.local.length === 0 && parentNext !== null) {
          node.next = parentNext;
        } else {
          node.next = this.buildDimension(dim + 1, accumulated);
        }
      }
      for (let bit = 0; bit < 2; bit++) {
        const child = node.children[bit];
        if (child !== undefined) {
          annotate(child, accumulated, node.next);
        }
      }
    };
    annotate(root, [], null);
    return root;
  }

  private queryDimension(
    root: SetPruneNode<V>,
    field: number,
    packet: NormalizedPacket,
    best: CompiledRule<V> | undefined,
  ): CompiledRule<V> | undefined {
    const physicalField = this.order[field] as number;
    const width = this.widths[physicalField] as number;
    const coord = packet.coords[physicalField] as bigint;
    let node: SetPruneNode<V> = root;
    if (field === 4) {
      // The last dimension has no nested next-trie; check every local bucket along the packet
      // path so all shorter protocol prefixes are considered.
      for (let depth = 0; depth <= width; depth++) {
        for (const variant of node.local) {
          if (
            packetMatchesRule(variant.rule, packet) &&
            isBetterRule(variant.rule, best)
          ) {
            best = variant.rule;
          }
        }
        if (depth === width) {
          break;
        }
        const child = node.children[bitOf(coord, width, depth)];
        if (child === undefined) {
          break;
        }
        node = child;
      }
      return best;
    }
    let deepest = node;
    for (let depth = 0; depth < width; depth++) {
      const child = node.children[bitOf(coord, width, depth)];
      if (child === undefined) {
        break;
      }
      node = child;
      deepest = node;
    }
    if (deepest.next === null) {
      return best;
    }
    return this.queryDimension(deepest.next, field + 1, packet, best);
  }
}
