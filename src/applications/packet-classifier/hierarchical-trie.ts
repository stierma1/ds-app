import { EngineBase } from "./engine-base.ts";
import {
  bitOf,
  forEachRuleVariant,
  isBetterRule,
  packetMatchesRule,
} from "./fields.ts";
import type {
  CompiledRule,
  NormalizedPacket,
  PacketStructure,
  Prefix,
} from "./types.ts";

class HierNode<V> {
  readonly children: [HierNode<V> | undefined, HierNode<V> | undefined] = [
    undefined,
    undefined,
  ];
  /** Root of the next field's trie for rules whose current-field prefix ends here. */
  next: HierNode<V> | null = null;
  /** Terminal bucket for the last field (proto). */
  rules: Map<string, CompiledRule<V>> | null = null;
}

function isEmptyNode<V>(node: HierNode<V>): boolean {
  return (
    node.children[0] === undefined &&
    node.children[1] === undefined &&
    node.next === null &&
    node.rules === null
  );
}

/**
 * Hierarchical (backtracking) trie over the five packet fields.
 *
 * A rule variant is stored at the path matching its prefix in field 0, followed by a nested trie
 * on field 1 at the endpoint, and so on through field 4. Lookup walks the packet path in the
 * first-field trie; at every node on that path it recursively queries the next-field trie for
 * rules whose earlier prefix ends exactly there. The last field checks the terminal bucket at
 * every node on its path so shorter (or wildcard) prefixes still apply.
 *
 * Performance (`W = 32/32/16/16/8` bits per field for IPv4, `N` rules, `V` variants):
 * - Lookup: O(W_src · W_dst · W_sport · W_dport · W_proto) node visits in the worst case
 *   (backtracking through every combination of matched ancestor prefixes); in practice large
 *   prefix subtrees prune quickly and the divisor is much smaller. Each node visit is O(1).
 * - Insert/delete: O(d · W) per variant, i.e. O(V · d · W) for a rule with expanded ranges,
 *   fully dynamic with no rebuilds.
 * - Space: O(total variant prefix nodes) and each rule is stored once per variant; no set
 *   pruning duplication. Validation walks the whole nested structure in O(nodes).
 *
 * The grid-of-tries and set-pruning engines remove the backtracking at different memory costs.
 */
export class HierarchicalTrieEngine<V> extends EngineBase<V> {
  readonly structure: PacketStructure = "hierarchical-trie";
  private readonly widths: readonly number[];
  private root = new HierNode<V>();

  constructor(widths: readonly number[]) {
    super();
    this.widths = widths.slice();
  }

  protected override insertRule(rule: CompiledRule<V>): void {
    forEachRuleVariant(rule, (prefixes) => {
      this.insertVariant(rule, prefixes);
    });
  }

  protected override deleteRule(rule: CompiledRule<V>): void {
    forEachRuleVariant(rule, (prefixes) => {
      this.removeVariant(this.root, 0, prefixes, rule.entry.id);
    });
  }

  protected override lookupRule(
    packet: NormalizedPacket,
  ): CompiledRule<V> | undefined {
    return this.searchField(this.root, 0, packet, undefined);
  }

  protected override clearLayout(): void {
    this.root = new HierNode<V>();
  }

  protected override validateLayout(): true | string {
    const seen = new Set<string>();
    let error: string | null = null;
    const walk = (node: HierNode<V>, field: number, depth: number): void => {
      if (error !== null) {
        return;
      }
      const width = this.widths[field] as number;
      if (depth > width) {
        error = `field ${field} trie exceeds width ${width}`;
        return;
      }
      if (field === 4) {
        if (node.next !== null) {
          error = "last-field trie has a next-field pointer";
          return;
        }
        if (node.rules !== null) {
          for (const [id, rule] of node.rules) {
            if (id !== rule.entry.id) {
              error = `terminal key ${id} does not match rule id ${rule.entry.id}`;
              return;
            }
            if (this._rules.get(id) !== rule) {
              error = `terminal references unknown rule ${id}`;
              return;
            }
            seen.add(id);
          }
        }
      } else {
        if (node.rules !== null) {
          error = `field ${field} node unexpectedly carries terminal rules`;
          return;
        }
        if (node.next !== null) {
          walk(node.next, field + 1, 0);
          if (error !== null) {
            return;
          }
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
    if (seen.size !== this._rules.size) {
      return `trie stores ${seen.size} of ${this._rules.size} rules`;
    }
    return true;
  }

  private insertVariant(
    rule: CompiledRule<V>,
    prefixes: readonly Prefix[],
  ): void {
    let node = this.root;
    for (let field = 0; field < 5; field++) {
      const prefix = prefixes[field] as Prefix;
      const width = this.widths[field] as number;
      for (let depth = 0; depth < prefix.length; depth++) {
        const bit = bitOf(prefix.start, width, depth);
        let child = node.children[bit];
        if (child === undefined) {
          child = new HierNode<V>();
          node.children[bit] = child;
        }
        node = child;
      }
      if (field < 4) {
        if (node.next === null) {
          node.next = new HierNode<V>();
        }
        node = node.next;
      } else {
        if (node.rules === null) {
          node.rules = new Map<string, CompiledRule<V>>();
        }
        node.rules.set(rule.entry.id, rule);
      }
    }
  }

  private removeVariant(
    start: HierNode<V>,
    field: number,
    prefixes: readonly Prefix[],
    id: string,
  ): boolean {
    const prefix = prefixes[field] as Prefix;
    const width = this.widths[field] as number;
    let node = start;
    const path: Array<{
      parent: HierNode<V>;
      bit: 0 | 1;
      node: HierNode<V>;
    }> = [];
    for (let depth = 0; depth < prefix.length; depth++) {
      const bit = bitOf(prefix.start, width, depth);
      const child = node.children[bit];
      if (child === undefined) {
        return false;
      }
      path.push({ parent: node, bit, node: child });
      node = child;
    }
    let changed = false;
    if (field === 4) {
      if (node.rules !== null && node.rules.delete(id)) {
        changed = true;
        if (node.rules.size === 0) {
          node.rules = null;
        }
      }
    } else if (node.next !== null) {
      if (this.removeVariant(node.next, field + 1, prefixes, id)) {
        changed = true;
        if (isEmptyNode(node.next)) {
          node.next = null;
        }
      }
    }
    if (!changed) {
      return false;
    }
    // Prune now-empty nodes back up this field's path. An empty field root (prefix length 0) is
    // detached by its caller, which checks `next` after this returns.
    let current = node;
    for (let index = path.length - 1; index >= 0; index--) {
      if (!isEmptyNode(current)) {
        break;
      }
      const step = path[index] as {
        parent: HierNode<V>;
        bit: 0 | 1;
        node: HierNode<V>;
      };
      step.parent.children[step.bit] = undefined;
      current = step.parent;
    }
    return true;
  }

  private searchField(
    node: HierNode<V>,
    field: number,
    packet: NormalizedPacket,
    best: CompiledRule<V> | undefined,
  ): CompiledRule<V> | undefined {
    let current: HierNode<V> | undefined = node;
    const width = this.widths[field] as number;
    const coord = packet.coords[field] as bigint;
    for (let depth = 0; depth <= width && current !== undefined; depth++) {
      if (field === 4) {
        if (current.rules !== null) {
          for (const rule of current.rules.values()) {
            if (
              packetMatchesRule(rule, packet) &&
              isBetterRule(rule, best)
            ) {
              best = rule;
            }
          }
        }
      } else if (current.next !== null) {
        best = this.searchField(current.next, field + 1, packet, best);
      }
      if (depth === width) {
        break;
      }
      current = current.children[bitOf(coord, width, depth)];
    }
    return best;
  }
}
