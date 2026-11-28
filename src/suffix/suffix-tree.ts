import { SuffixBase } from "./base.ts";
import { readSuffixPayload } from "./serialization.ts";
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
}

/**
 * Ukkonen suffix tree over the text plus a unique smallest sentinel. Edge labels are
 * `[start, end]` ranges into the encoded text, so no substring is copied. Leaves carry cached
 * counts, which makes `count` `O(m)`.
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

  /** O(n): true when the text contains `pattern`. */
  override contains(pattern: string): boolean {
    this.assertPattern(pattern);
    return this.findNode(pattern) !== null;
  }

  /** O(m): number of occurrences, read from the matched node's cached leaf count. */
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

  /** O(n): rebuilds the suffix tree from `_text` with Ukkonen's algorithm. */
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

  /** O(n): checks the shared suffix/LCP invariants plus every tree edge and leaf count. */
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
    const seen = new Set<SuffixNode>();
    const leafStarts = new Uint8Array(total);
    let leaves = 0;
    const stack: Frame[] = [this.makeFrame(this.root, 0)];

    while (stack.length > 0) {
      const frame = stack[stack.length - 1] as Frame;
      const node = frame.node;
      if (!seen.has(node)) {
        seen.add(node);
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
        stack.push(this.makeFrame(child, frame.depth + this.edgeLength(child)));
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

    if (leaves !== total) {
      return `tree has ${leaves} leaves, expected ${total}`;
    }
    return true;
  }

  static deserialize(json: unknown, options?: SuffixOptions): SuffixTree {
    const payload = readSuffixPayload(json, "SuffixTree");
    return new SuffixTree(payload.text, { ...payload.options, ...options });
  }

  /** O(1): one extension of Ukkonen's implicit suffix tree. */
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
