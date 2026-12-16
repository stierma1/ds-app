import { EngineBase } from "./engine-base.ts";
import { bitOf, isBetterRule, packetMatchesRule } from "./fields.ts";
import type {
  CompiledRule,
  NormalizedPacket,
  PacketStructure,
  Prefix,
} from "./types.ts";

class GotSrcNode<V> {
  readonly children: [GotSrcNode<V> | undefined, GotSrcNode<V> | undefined] = [
    undefined,
    undefined,
  ];
  dstRoot: GotDstNode<V> | null = null;
}

class GotDstNode<V> {
  readonly children: [GotDstNode<V> | undefined, GotDstNode<V> | undefined] = [
    undefined,
    undefined,
  ];
  rules: Map<string, CompiledRule<V>> | null = null;
}

/**
 * Grid-of-tries — the 2-dimensional source/destination prefix engine.
 *
 * Rules are stored once: in the source-prefix trie node matching their `src`, with a destination
 * trie containing rules whose `dst` prefix ends at each destination node. The remaining three
 * fields are checked when a candidate bucket is visited, which keeps the engine correct for full
 * five-tuple rules while retaining the compact storage of the 2D grid.
 *
 * The textbook grid-of-tries uses precomputed switch pointers to drop the 2D lookup to O(W) when
 * each destination node carries the single highest-priority rule (dominance pruning). Here a
 * node may hold several rules that differ in ports/protocol, so every matching destination node
 * must be inspected; the traversal is written without switch pointers to make that complete.
 *
 * Performance (`W_src`, `W_dst` address widths, `N` rules, `C` candidates inspected):
 * - Lookup: O(W_src · W_dst + C) in the worst case (each source ancestor's destination trie is
 *   walked once); the source path is pruned to the packet bits and destination tries are usually
 *   shallow, so real lookups are closer to the number of matching source prefixes times a small
 *   destination path. Each visited bucket scans its matching rules and checks the remaining
 *   fields in O(d).
 * - Build/rebuild: O(N · (W_src + W_dst)) nodes and time; each rule is stored once, so space is
 *   O(N · W) like a 2-dimensional hierarchical trie, never set-pruned copies.
 * - Update: static. Insert/delete marks the layout dirty; the next lookup rebuilds it in O(N · W).
 */
export class GridOfTriesEngine<V> extends EngineBase<V> {
  readonly structure: PacketStructure = "grid-of-tries";
  private readonly widths: readonly number[];
  private root = new GotSrcNode<V>();

  constructor(widths: readonly number[]) {
    super();
    this.widths = widths.slice();
  }

  protected override get isStatic(): boolean {
    return true;
  }

  protected override buildLayout(): void {
    this.root = new GotSrcNode<V>();
    for (const rule of this._rules.values()) {
      this.insertIntoTrie(rule);
    }
  }

  protected override lookupRule(
    packet: NormalizedPacket,
  ): CompiledRule<V> | undefined {
    let best: CompiledRule<V> | undefined;
    const srcWidth = this.widths[0] as number;
    const srcCoord = packet.coords[0] as bigint;
    let srcNode: GotSrcNode<V> | undefined = this.root;
    for (let depth = 0; depth <= srcWidth && srcNode !== undefined; depth++) {
      if (srcNode.dstRoot !== null) {
        best = this.searchDestination(
          srcNode.dstRoot,
          packet,
          best,
        );
      }
      if (depth === srcWidth) {
        break;
      }
      srcNode = srcNode.children[bitOf(srcCoord, srcWidth, depth)];
    }
    return best;
  }

  protected override clearLayout(): void {
    this.root = new GotSrcNode<V>();
  }

  protected override validateLayout(): true | string {
    const seen = new Set<string>();
    let error: string | null = null;
    const walkDst = (node: GotDstNode<V>, depth: number): void => {
      if (error !== null) {
        return;
      }
      const width = this.widths[1] as number;
      if (depth > width) {
        error = `destination trie exceeds width ${width}`;
        return;
      }
      if (node.rules !== null) {
        for (const [id, rule] of node.rules) {
          if (id !== rule.entry.id) {
            error = `destination key ${id} does not match rule ${rule.entry.id}`;
            return;
          }
          if (this._rules.get(id) !== rule) {
            error = `destination trie references unknown rule ${id}`;
            return;
          }
          if (seen.has(id)) {
            error = `rule ${id} is stored more than once in the grid`;
            return;
          }
          seen.add(id);
        }
      }
      for (let bit = 0; bit < 2; bit++) {
        const child = node.children[bit];
        if (child !== undefined) {
          if (depth === width) {
            error = "destination trie has a child below its width";
            return;
          }
          walkDst(child, depth + 1);
          if (error !== null) {
            return;
          }
        }
      }
    };
    const walkSrc = (node: GotSrcNode<V>, depth: number): void => {
      if (error !== null) {
        return;
      }
      const width = this.widths[0] as number;
      if (depth > width) {
        error = `source trie exceeds width ${width}`;
        return;
      }
      if (node.dstRoot !== null) {
        walkDst(node.dstRoot, 0);
        if (error !== null) {
          return;
        }
      }
      for (let bit = 0; bit < 2; bit++) {
        const child = node.children[bit];
        if (child !== undefined) {
          if (depth === width) {
            error = "source trie has a child below its width";
            return;
          }
          walkSrc(child, depth + 1);
          if (error !== null) {
            return;
          }
        }
      }
    };
    walkSrc(this.root, 0);
    if (error !== null) {
      return error;
    }
    if (seen.size !== this._rules.size) {
      return `grid stores ${seen.size} of ${this._rules.size} rules`;
    }
    return true;
  }

  private insertIntoTrie(rule: CompiledRule<V>): void {
    const srcWidth = this.widths[0] as number;
    const dstWidth = this.widths[1] as number;
    const srcPrefix = rule.prefixes[0]?.[0] as Prefix;
    const dstPrefix = rule.prefixes[1]?.[0] as Prefix;
    let srcNode = this.root;
    for (let depth = 0; depth < srcPrefix.length; depth++) {
      const bit = bitOf(srcPrefix.start, srcWidth, depth);
      let child = srcNode.children[bit];
      if (child === undefined) {
        child = new GotSrcNode<V>();
        srcNode.children[bit] = child;
      }
      srcNode = child;
    }
    if (srcNode.dstRoot === null) {
      srcNode.dstRoot = new GotDstNode<V>();
    }
    let dstNode = srcNode.dstRoot;
    for (let depth = 0; depth < dstPrefix.length; depth++) {
      const bit = bitOf(dstPrefix.start, dstWidth, depth);
      let child = dstNode.children[bit];
      if (child === undefined) {
        child = new GotDstNode<V>();
        dstNode.children[bit] = child;
      }
      dstNode = child;
    }
    if (dstNode.rules === null) {
      dstNode.rules = new Map<string, CompiledRule<V>>();
    }
    dstNode.rules.set(rule.entry.id, rule);
  }

  private searchDestination(
    root: GotDstNode<V>,
    packet: NormalizedPacket,
    best: CompiledRule<V> | undefined,
  ): CompiledRule<V> | undefined {
    const width = this.widths[1] as number;
    const coord = packet.coords[1] as bigint;
    let node: GotDstNode<V> | undefined = root;
    for (let depth = 0; depth <= width && node !== undefined; depth++) {
      if (node.rules !== null) {
        for (const rule of node.rules.values()) {
          if (
            packetMatchesRule(rule, packet) &&
            isBetterRule(rule, best)
          ) {
            best = rule;
          }
        }
      }
      if (depth === width) {
        break;
      }
      node = node.children[bitOf(coord, width, depth)];
    }
    return best;
  }
}
