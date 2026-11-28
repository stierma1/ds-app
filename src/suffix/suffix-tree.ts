import { SuffixBase } from "./base.ts";
import { mergeSuffixOptions } from "./options.ts";
import { asPayloadError, readSuffixPayload } from "./serialization.ts";
import type { SuffixOptions } from "./types.ts";

interface SuffixNode {
  start: number;
  end: number;
  leaf: boolean;
  children: Map<number, SuffixNode>;
  suffixLink: SuffixNode | null;
  leafStart: number;
  leafCount: number;
}

interface Frame {
  node: SuffixNode;
  depth: number;
  keys: number[];
  index: number;
  count: number;
  hash1: number;
  hash2: number;
}

/**
 * Ukkonen suffix tree over the text plus a unique smallest sentinel. Edge labels are
 * `[start, end]` ranges into the encoded text, so no substring is copied. Every node caches its
 * subtree leaf count, which makes `count` `O(m)`.
 */
export class SuffixTree extends SuffixBase {
  private root!: SuffixNode;
  private leafEnd = -1;
  private activeNode!: SuffixNode;
  private activeEdge = 0;
  private activeLength = 0;
  private remaining = 0;

  constructor(text: string, options?: SuffixOptions) {
    super(options);
    this.initialize(text);
  }

  protected override get serializationType(): string {
    return "SuffixTree";
  }

  /** O(m): true when the text contains `pattern`. */
  override contains(pattern: string): boolean {
    this.assertPattern(pattern);
    return this.findNode(pattern) !== null;
  }

  /** O(m): number of occurrences, read from the matched node's cached subtree leaf count. */
  override count(pattern: string): number {
    this.assertPattern(pattern);
    const node = this.findNode(pattern);
    return node === null ? 0 : node.leafCount;
  }

  /** O(m + k log k): occurrence starts in ascending order. */
  override search(pattern: string): number[] {
    this.assertPattern(pattern);
    const node = this.findNode(pattern);
    if (node === null) {
      return [];
    }
    const sentinelStart = this.codes.length - 1;
    const starts: number[] = [];
    const stack: SuffixNode[] = [node];
    while (stack.length > 0) {
      const current = stack.pop() as SuffixNode;
      if (current.leaf) {
        if (current.leafStart !== sentinelStart) {
          starts.push(current.leafStart);
        }
      } else {
        for (const child of current.children.values()) {
          stack.push(child);
        }
      }
    }
    starts.sort((left, right) => left - right);
    return starts;
  }

  /**
   * O(n) for a constant alphabet, O(n log σ) for a general alphabet; the RMQ is built lazily.
   */
  protected override rebuild(): void {
    const root = this.createNode(0, -1, false);
    root.suffixLink = root;
    this.root = root;
    this.leafEnd = -1;
    this.activeNode = root;
    this.activeEdge = 0;
    this.activeLength = 0;
    this.remaining = 0;
    for (let position = 0; position < this.codes.length; position++) {
      this.extend(position);
    }
    this.loadSuffixArray(this.finish());
  }

  /** O(n log n): checks the shared suffix/LCP invariants plus every tree edge, leaf count, and link. */
  override validate(): true | string {
    const shared = super.validate();
    if (shared !== true) {
      return shared;
    }
    if (this.root === undefined) {
      return "missing root";
    }
    if (this.root.suffixLink !== this.root) {
      return "root suffix link must point to the root";
    }
    const total = this.codes.length;

    const BASE1 = 911382323;
    const BASE2 = 972663749;
    const powers1 = new Int32Array(total + 1);
    const powers2 = new Int32Array(total + 1);
    const prefix1 = new Int32Array(total + 1);
    const prefix2 = new Int32Array(total + 1);
    powers1[0] = 1;
    powers2[0] = 1;
    for (let index = 1; index <= total; index++) {
      powers1[index] = Math.imul(powers1[index - 1] as number, BASE1);
      powers2[index] = Math.imul(powers2[index - 1] as number, BASE2);
    }
    for (let index = 0; index < total; index++) {
      const code = this.codes[index] as number;
      prefix1[index + 1] =
        (Math.imul(prefix1[index] as number, BASE1) + code) | 0;
      prefix2[index + 1] =
        (Math.imul(prefix2[index] as number, BASE2) + code) | 0;
    }
    const rangeHash = (
      prefix: Int32Array,
      powers: Int32Array,
      start: number,
      end: number,
    ): number =>
      ((prefix[end + 1] as number) -
        Math.imul(prefix[start] as number, powers[end - start + 1] as number)) |
      0;

    const seen = new Set<SuffixNode>();
    const depths = new Map<SuffixNode, number>();
    const leafStarts = new Uint8Array(total);
    let leaves = 0;
    const stack: Frame[] = [this.makeFrame(this.root, 0)];

    while (stack.length > 0) {
      const frame = stack[stack.length - 1] as Frame;
      const node = frame.node;
      if (!seen.has(node)) {
        seen.add(node);
        depths.set(node, frame.depth);
        if (node !== this.root) {
          if (
            !Number.isInteger(node.start) ||
            node.start < 0 ||
            node.start >= total
          ) {
            return "edge start is out of range";
          }
          if (this.edgeLength(node) <= 0) {
            return "edge label is empty";
          }
          if (node.end >= 0 && (node.end < node.start || node.end >= total)) {
            return "edge end is out of range";
          }
        }
        if (node !== this.root && !node.leaf) {
          if (node.suffixLink === null) {
            return "internal node is missing a suffix link";
          }
          if (node.suffixLink.leaf) {
            return "suffix link must point to an internal node";
          }
        }
      }

      if (node.leaf) {
        if (node.children.size !== 0) {
          return "leaf has children";
        }
        if (frame.index > 0) {
          return "leaf was expanded";
        }
        if (node.leafStart < 0 || node.leafStart >= total) {
          return "leaf suffix start is out of range";
        }
        if (leafStarts[node.leafStart] === 1) {
          return "two leaves start at the same suffix";
        }
        leafStarts[node.leafStart] = 1;
        leaves++;
        if (node.leafCount !== 1) {
          return "leaf count is not one";
        }
        if (frame.depth !== total - node.leafStart) {
          return "leaf depth does not match its suffix start";
        }
        if (
          frame.hash1 !== rangeHash(prefix1, powers1, node.leafStart, total - 1) ||
          frame.hash2 !== rangeHash(prefix2, powers2, node.leafStart, total - 1)
        ) {
          return "leaf path does not match the text";
        }
        stack.pop();
        if (stack.length > 0) {
          (stack[stack.length - 1] as Frame).count++;
        }
        continue;
      }

      if (node !== this.root && node.children.size < 2) {
        return "internal node has fewer than two children";
      }
      if (frame.index < frame.keys.length) {
        const key = frame.keys[frame.index++] as number;
        const child = node.children.get(key) as SuffixNode;
        if ((this.codes[child.start] as number) !== key) {
          return "child key does not match its edge label";
        }
        const length = this.edgeLength(child);
        const end = child.start + length - 1;
        const childFrame = this.makeFrame(child, frame.depth + length);
        childFrame.hash1 =
          (Math.imul(frame.hash1, powers1[length] as number) +
            rangeHash(prefix1, powers1, child.start, end)) |
          0;
        childFrame.hash2 =
          (Math.imul(frame.hash2, powers2[length] as number) +
            rangeHash(prefix2, powers2, child.start, end)) |
          0;
        stack.push(childFrame);
        continue;
      }
      if (node.leafCount !== frame.count) {
        return "leaf count does not match the subtree";
      }
      stack.pop();
      if (stack.length > 0) {
        (stack[stack.length - 1] as Frame).count += frame.count;
      }
    }

    for (const node of seen) {
      if (node === this.root || node.leaf) {
        continue;
      }
      const link = node.suffixLink;
      if (link === null) {
        return "internal node is missing a suffix link";
      }
      const linkDepth = depths.get(link);
      if (linkDepth === undefined) {
        return "suffix link points outside the tree";
      }
      const nodeDepth = depths.get(node) as number;
      if (linkDepth !== nodeDepth - 1) {
        return "suffix link does not point to the proper suffix";
      }
    }

    if (leaves !== total) {
      return `tree has ${leaves} leaves, expected ${total}`;
    }
    return true;
  }

  static deserialize(json: unknown, options?: SuffixOptions): SuffixTree {
    const payload = readSuffixPayload(json, "SuffixTree");
    try {
      return new SuffixTree(
        payload.text,
        mergeSuffixOptions(payload.options, options),
      );
    } catch (error) {
      throw asPayloadError(error);
    }
  }

  /** Amortized O(1): one extension step, with O(n) total work over the whole build. */
  private extend(position: number): void {
    this.leafEnd = position;
    this.remaining++;
    let lastNewNode: SuffixNode | null = null;

    while (this.remaining > 0) {
      if (this.activeLength === 0) {
        this.activeEdge = position;
      }
      const edgeChar = this.codes[this.activeEdge] as number;
      const next = this.activeNode.children.get(edgeChar);

      if (next === undefined) {
        this.activeNode.children.set(
          edgeChar,
          this.createNode(position, -1, true),
        );
        if (lastNewNode !== null) {
          lastNewNode.suffixLink = this.activeNode;
        }
        lastNewNode = null;
      } else {
        const edgeLength = this.edgeLength(next);
        if (this.activeLength >= edgeLength) {
          this.activeEdge += edgeLength;
          this.activeLength -= edgeLength;
          this.activeNode = next;
          continue;
        }
        const nextChar = this.codes[next.start + this.activeLength] as number;
        const currentChar = this.codes[position] as number;
        if (nextChar === currentChar) {
          if (lastNewNode !== null && this.activeNode !== this.root) {
            lastNewNode.suffixLink = this.activeNode;
            lastNewNode = null;
          }
          this.activeLength++;
          break;
        }

        const internal = this.createNode(
          next.start,
          next.start + this.activeLength - 1,
          false,
        );
        internal.suffixLink = this.root;
        next.start += this.activeLength;
        internal.children.set(this.codes[next.start] as number, next);
        this.activeNode.children.set(edgeChar, internal);
        internal.children.set(
          this.codes[position] as number,
          this.createNode(position, -1, true),
        );
        if (lastNewNode !== null) {
          lastNewNode.suffixLink = internal;
        }
        lastNewNode = internal;
      }

      this.remaining--;
      if (this.activeNode === this.root && this.activeLength > 0) {
        this.activeLength--;
        this.activeEdge = position - this.remaining + 1;
      } else if (this.activeNode !== this.root) {
        this.activeNode = this.activeNode.suffixLink ?? this.root;
      }
    }
  }

  /** O(n): derives leaf suffix starts and iterates leaves in suffix-array order. */
  private finish(): Int32Array {
    const total = this.codes.length;
    const order: number[] = [];
    const stack: Frame[] = [this.makeFrame(this.root, 0)];

    while (stack.length > 0) {
      const frame = stack[stack.length - 1] as Frame;
      const node = frame.node;
      if (node.leaf) {
        node.leafStart = total - frame.depth;
        node.leafCount = 1;
        order.push(node.leafStart);
        stack.pop();
        if (stack.length > 0) {
          (stack[stack.length - 1] as Frame).count++;
        }
        continue;
      }
      if (frame.index < frame.keys.length) {
        const key = frame.keys[frame.index++] as number;
        const child = node.children.get(key) as SuffixNode;
        stack.push(this.makeFrame(child, frame.depth + this.edgeLength(child)));
        continue;
      }
      node.leafCount = frame.count;
      stack.pop();
      if (stack.length > 0) {
        (stack[stack.length - 1] as Frame).count += frame.count;
      }
    }

    const sentinelStart = total - 1;
    const filtered: number[] = [];
    for (const start of order) {
      if (start !== sentinelStart) {
        filtered.push(start);
      }
    }
    return Int32Array.from(filtered);
  }

  private makeFrame(node: SuffixNode, depth: number): Frame {
    return {
      node,
      depth,
      keys: node.leaf ? [] : [...node.children.keys()].sort((left, right) => left - right),
      index: 0,
      count: 0,
      hash1: 0,
      hash2: 0,
    };
  }

  private createNode(start: number, end: number, leaf: boolean): SuffixNode {
    return {
      start,
      end,
      leaf,
      children: new Map(),
      suffixLink: null,
      leafStart: -1,
      leafCount: 0,
    };
  }

  private edgeLength(node: SuffixNode): number {
    return node.leaf
      ? this.leafEnd - node.start + 1
      : node.end - node.start + 1;
  }

  /** O(m): follows `pattern` from the root, possibly ending inside an edge. */
  private findNode(pattern: string): SuffixNode | null {
    let node = this.root;
    let position = 0;
    while (position < pattern.length) {
      const edgeChar = this.charToCode[pattern.charCodeAt(position)] as number;
      if (edgeChar === 0) {
        return null;
      }
      const child = node.children.get(edgeChar);
      if (child === undefined) {
        return null;
      }
      const length = this.edgeLength(child);
      const available = Math.min(length, pattern.length - position);
      for (let offset = 0; offset < available; offset++) {
        const patternCode = this.charToCode[
          pattern.charCodeAt(position + offset)
        ] as number;
        if (
          patternCode === 0 ||
          (this.codes[child.start + offset] as number) !== patternCode
        ) {
          return null;
        }
      }
      position += available;
      node = child;
    }
    return node;
  }
}
