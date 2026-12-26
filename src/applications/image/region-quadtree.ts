import {
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../../core/index.ts";
import {
  mortonCellBounds,
  mortonCode,
} from "../../quadtrees/index.ts";
import { UnionFind } from "../../sets/index.ts";
import type { Bounds } from "../../core/index.ts";
import { BinaryImage } from "./binary-image.ts";
import {
  exactLog2,
  nextPowerOfTwo,
  readBit,
  readConnectivity,
  requireDimensions,
  requireInteger,
} from "./helpers.ts";
import { LabelImage } from "./labels.ts";
import { LinearQuadtreeImage } from "./linear-quadtree.ts";
import type {
  Bit,
  ComponentOptions,
  QuadtreeBlock,
  QuadtreeLeaf,
} from "./types.ts";

interface QtNode {
  readonly leaf: boolean;
  readonly value: Bit;
  readonly children?: readonly QtNode[];
}

function leafNode(value: Bit): QtNode {
  return { leaf: true, value };
}

function mergeChildren(children: readonly QtNode[]): QtNode {
  const first = children[0] as QtNode;
  if (
    first.leaf &&
    (children[1] as QtNode).leaf &&
    (children[2] as QtNode).leaf &&
    (children[3] as QtNode).leaf &&
    (children[1] as QtNode).value === first.value &&
    (children[2] as QtNode).value === first.value &&
    (children[3] as QtNode).value === first.value
  ) {
    return leafNode(first.value);
  }
  return { leaf: false, value: 0, children };
}

function buildNode(
  width: number,
  height: number,
  bits: Uint8Array,
  x: number,
  y: number,
  size: number,
): QtNode {
  if (x >= width || y >= height) {
    return leafNode(0);
  }
  if (size === 1) {
    return leafNode((bits[y * width + x] as number) as Bit);
  }
  const half = size >> 1;
  return mergeChildren([
    buildNode(width, height, bits, x, y, half),
    buildNode(width, height, bits, x + half, y, half),
    buildNode(width, height, bits, x, y + half, half),
    buildNode(width, height, bits, x + half, y + half, half),
  ]);
}

interface TreeSummary {
  nodes: number;
  leaves: number;
  blackLeaves: number;
  blackArea: number;
  depth: number;
}

function summarizeNode(
  node: QtNode,
  depth: number,
  size: number,
): TreeSummary {
  if (node.leaf) {
    const black = node.value === 1;
    return {
      nodes: 1,
      leaves: 1,
      blackLeaves: black ? 1 : 0,
      blackArea: black ? size * size : 0,
      depth,
    };
  }
  let nodes = 1;
  let leaves = 0;
  let blackLeaves = 0;
  let blackArea = 0;
  let maxDepth = depth;
  const half = size >> 1;
  for (const child of node.children as readonly QtNode[]) {
    const summary = summarizeNode(child, depth + 1, half);
    nodes += summary.nodes;
    leaves += summary.leaves;
    blackLeaves += summary.blackLeaves;
    blackArea += summary.blackArea;
    if (summary.depth > maxDepth) {
      maxDepth = summary.depth;
    }
  }
  return { nodes, leaves, blackLeaves, blackArea, depth: maxDepth };
}

function paintRect(
  node: QtNode,
  nx: number,
  ny: number,
  ns: number,
  rx1: number,
  ry1: number,
  rx2: number,
  ry2: number,
  value: Bit,
): QtNode {
  if (rx2 <= nx || rx1 >= nx + ns || ry2 <= ny || ry1 >= ny + ns) {
    return node;
  }
  if (rx1 <= nx && nx + ns <= rx2 && ry1 <= ny && ny + ns <= ry2) {
    return leafNode(value);
  }
  if (ns === 1) {
    return leafNode(value);
  }
  const half = ns >> 1;
  const existing = node.leaf
    ? [node, node, node, node]
    : (node.children as readonly QtNode[]);
  return mergeChildren([
    paintRect(existing[0] as QtNode, nx, ny, half, rx1, ry1, rx2, ry2, value),
    paintRect(existing[1] as QtNode, nx + half, ny, half, rx1, ry1, rx2, ry2, value),
    paintRect(existing[2] as QtNode, nx, ny + half, half, rx1, ry1, rx2, ry2, value),
    paintRect(
      existing[3] as QtNode,
      nx + half,
      ny + half,
      half,
      rx1,
      ry1,
      rx2,
      ry2,
      value,
    ),
  ]);
}

type BoolOperation = "or" | "and" | "xor" | "diff";

function applyBool(a: Bit, b: Bit, operation: BoolOperation): Bit {
  switch (operation) {
    case "or":
      return (a | b) as Bit;
    case "and":
      return (a & b) as Bit;
    case "xor":
      return (a ^ b) as Bit;
    case "diff":
      return (a & (1 - b)) as Bit;
  }
}

function combineNodes(
  a: QtNode,
  b: QtNode,
  operation: BoolOperation,
  x: number,
  y: number,
  size: number,
): QtNode {
  if (a.leaf && b.leaf) {
    return leafNode(applyBool(a.value, b.value, operation));
  }
  if (operation === "or") {
    if (a.leaf && a.value === 1) return leafNode(1);
    if (b.leaf && b.value === 1) return leafNode(1);
    if (a.leaf) return b;
    if (b.leaf) return a;
  } else if (operation === "and") {
    if (a.leaf && a.value === 0) return leafNode(0);
    if (b.leaf && b.value === 0) return leafNode(0);
    if (a.leaf) return b;
    if (b.leaf) return a;
  } else if (operation === "diff") {
    if (a.leaf && a.value === 0) return leafNode(0);
    if (b.leaf && b.value === 1) return leafNode(0);
    if (b.leaf) return a;
  } else if (operation === "xor") {
    if (a.leaf && a.value === 0) return b;
    if (b.leaf && b.value === 0) return a;
  }
  const half = size >> 1;
  const aChildren = a.leaf ? null : (a.children as readonly QtNode[]);
  const bChildren = b.leaf ? null : (b.children as readonly QtNode[]);
  const children: QtNode[] = new Array<QtNode>(4);
  for (let index = 0; index < 4; index++) {
    const childX = x + (index & 1) * half;
    const childY = y + ((index >> 1) & 1) * half;
    children[index] = combineNodes(
      aChildren === null ? a : (aChildren[index] as QtNode),
      bChildren === null ? b : (bChildren[index] as QtNode),
      operation,
      childX,
      childY,
      half,
    );
  }
  return mergeChildren(children);
}

function complementNode(
  node: QtNode | null,
  x: number,
  y: number,
  size: number,
  width: number,
  height: number,
): QtNode {
  if (x >= width || y >= height) {
    return leafNode(0);
  }
  if (x + size <= width && y + size <= height) {
    if (node === null || node.leaf) {
      const value: Bit = node === null ? 0 : node.value;
      return leafNode((1 - value) as Bit);
    }
    const half = size >> 1;
    const children = node.children as readonly QtNode[];
    return mergeChildren([
      complementNode(children[0] as QtNode, x, y, half, width, height),
      complementNode(children[1] as QtNode, x + half, y, half, width, height),
      complementNode(children[2] as QtNode, x, y + half, half, width, height),
      complementNode(
        children[3] as QtNode,
        x + half,
        y + half,
        half,
        width,
        height,
      ),
    ]);
  }
  if (size === 1) {
    const value: Bit = node === null ? 0 : node.value;
    return leafNode((1 - value) as Bit);
  }
  const half = size >> 1;
  const children = node !== null && !node.leaf
    ? (node.children as readonly QtNode[])
    : null;
  const child = (index: number): QtNode | null =>
    children === null ? node : (children[index] as QtNode);
  return mergeChildren([
    complementNode(child(0), x, y, half, width, height),
    complementNode(child(1), x + half, y, half, width, height),
    complementNode(child(2), x, y + half, half, width, height),
    complementNode(child(3), x + half, y + half, half, width, height),
  ]);
}

interface LocatedLeaf {
  readonly node: QtNode;
  readonly x: number;
  readonly y: number;
  readonly size: number;
}

function collectBlackLeaves(
  node: QtNode,
  x: number,
  y: number,
  size: number,
  out: LocatedLeaf[],
): void {
  if (node.leaf) {
    if (node.value === 1) {
      out.push({ node, x, y, size });
    }
    return;
  }
  const half = size >> 1;
  const children = node.children as readonly QtNode[];
  collectBlackLeaves(children[0] as QtNode, x, y, half, out);
  collectBlackLeaves(children[1] as QtNode, x + half, y, half, out);
  collectBlackLeaves(children[2] as QtNode, x, y + half, half, out);
  collectBlackLeaves(children[3] as QtNode, x + half, y + half, half, out);
}

function collectLeavesInRect(
  node: QtNode,
  nx: number,
  ny: number,
  ns: number,
  qx1: number,
  qy1: number,
  qx2: number,
  qy2: number,
  out: QtNode[],
): void {
  if (qx2 <= nx || qx1 >= nx + ns || qy2 <= ny || qy1 >= ny + ns) {
    return;
  }
  if (node.leaf) {
    if (node.value === 1) {
      out.push(node);
    }
    return;
  }
  const half = ns >> 1;
  const children = node.children as readonly QtNode[];
  collectLeavesInRect(children[0] as QtNode, nx, ny, half, qx1, qy1, qx2, qy2, out);
  collectLeavesInRect(
    children[1] as QtNode,
    nx + half,
    ny,
    half,
    qx1,
    qy1,
    qx2,
    qy2,
    out,
  );
  collectLeavesInRect(
    children[2] as QtNode,
    nx,
    ny + half,
    half,
    qx1,
    qy1,
    qx2,
    qy2,
    out,
  );
  collectLeavesInRect(
    children[3] as QtNode,
    nx + half,
    ny + half,
    half,
    qx1,
    qy1,
    qx2,
    qy2,
    out,
  );
}

/**
 * Canonical raster region quadtree over the smallest power-of-two square covering a `width ×
 * height` image. Pixels outside the image frame are implicit background and never split a block
 * that stays zero; a block is one leaf exactly when all its pixels agree. Blocks are addressed by
 * Part 18 Morton codes, and boolean operations walk both trees in lockstep without descending
 * blocks that are uniform in both.
 */
export class RegionQuadtree {
  readonly width: number;
  readonly height: number;
  readonly paddedSize: number;
  readonly levels: number;
  readonly bounds: Bounds;
  private root: QtNode;
  private _nodeCount = 0;
  private _leafCount = 0;
  private _blackLeaves = 0;
  private _blackArea = 0;
  private _maxDepth = 0;

  /** O(blocks · levels + W·H): builds an all-zero tree and optionally paints aligned blocks. */
  constructor(width: number, height: number, blocks?: Iterable<QuadtreeBlock>) {
    requireDimensions(width, height);
    this.width = width;
    this.height = height;
    this.paddedSize = nextPowerOfTwo(Math.max(width, height));
    this.levels = exactLog2(this.paddedSize);
    this.bounds = { min: [0, 0], max: [this.paddedSize, this.paddedSize] };
    this.root = leafNode(0);
    if (blocks !== undefined) {
      if (
        blocks === null ||
        typeof blocks !== "object" ||
        typeof (blocks as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("blocks must be an iterable of quadtree blocks");
      }
      for (const block of blocks) {
        this.paintBlock(block, true);
      }
    }
    this.refreshSummary();
  }

  private static fromRoot(
    width: number,
    height: number,
    root: QtNode,
  ): RegionQuadtree {
    const tree = new RegionQuadtree(width, height);
    tree.root = root;
    tree.refreshSummary();
    return tree;
  }

  /** O(W·H): builds the canonical tree for a dense binary image. */
  static fromBinaryImage(image: BinaryImage): RegionQuadtree {
    if (!(image instanceof BinaryImage)) {
      throw new TypeError("image must be a BinaryImage");
    }
    const width = image.width;
    const height = image.height;
    const paddedSize = nextPowerOfTwo(Math.max(width, height));
    const bits = image.toBits();
    const root = buildNode(width, height, bits, 0, 0, paddedSize);
    return RegionQuadtree.fromRoot(width, height, root);
  }

  /** O(blocks · levels): builds a canonical tree from aligned power-of-two blocks. */
  static fromBlocks(
    width: number,
    height: number,
    blocks: Iterable<QuadtreeBlock>,
  ): RegionQuadtree {
    return new RegionQuadtree(width, height, blocks);
  }

  /** O(W·H): restores a tree from its serialized positive leaves. */
  static deserialize(json: unknown): RegionQuadtree {
    const record = parseSerialized(json, "RegionQuadtree");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    requireDimensions(width, height);
    const rawBlocks = readArray(record, "blocks");
    const blocks: QuadtreeBlock[] = [];
    for (let index = 0; index < rawBlocks.length; index++) {
      const raw = rawBlocks[index];
      if (!Array.isArray(raw) || raw.length !== 3) {
        throw new TypeError(`blocks[${index}] must be [x, y, size]`);
      }
      const x = raw[0];
      const y = raw[1];
      const size = raw[2];
      if (
        typeof x !== "number" ||
        typeof y !== "number" ||
        typeof size !== "number" ||
        !Number.isInteger(x) ||
        !Number.isInteger(y) ||
        !Number.isInteger(size)
      ) {
        throw new TypeError(`blocks[${index}] coordinates must be integers`);
      }
      blocks.push({ x, y, size, value: 1 });
    }
    return new RegionQuadtree(width, height, blocks);
  }

  /** O(nodes): total nodes (leaves plus internal nodes). */
  get nodeCount(): number {
    return this._nodeCount;
  }

  /** O(1): number of leaves. */
  get leafCount(): number {
    return this._leafCount;
  }

  /** O(1): number of leaves holding foreground value 1. */
  get blackLeaves(): number {
    return this._blackLeaves;
  }

  /** O(1): number of foreground pixels represented by black leaves. */
  get blackArea(): number {
    return this._blackArea;
  }

  /** O(1): deepest occupied leaf depth (0 for a uniform image). */
  get depth(): number {
    return this._maxDepth;
  }

  private paintBlock(block: QuadtreeBlock, validateBounds: boolean): void {
    if (block === null || typeof block !== "object" || Array.isArray(block)) {
      throw new TypeError("quadtree block must be an object");
    }
    const { x, y, size } = block;
    if (
      !Number.isInteger(x) ||
      !Number.isInteger(y) ||
      !Number.isInteger(size) ||
      size < 1
    ) {
      throw new RangeError("block x, y, and size must be integers with size >= 1");
    }
    if ((size & (size - 1)) !== 0) {
      throw new RangeError("block size must be a power of two");
    }
    if (x % size !== 0 || y % size !== 0) {
      throw new RangeError("block must be aligned to its size");
    }
    if (
      x < 0 ||
      y < 0 ||
      x + size > this.paddedSize ||
      y + size > this.paddedSize
    ) {
      throw new RangeError("block lies outside the padded quadtree square");
    }
    const value = block.value === undefined ? 1 : readBit(block.value, "block value");
    if (
      validateBounds &&
      value === 1 &&
      (x + size > this.width || y + size > this.height)
    ) {
      throw new RangeError("foreground block must lie inside the image frame");
    }
    this.root = paintRect(
      this.root,
      0,
      0,
      this.paddedSize,
      x,
      y,
      x + size,
      y + size,
      value,
    );
  }

  private refreshSummary(): void {
    const summary = summarizeNode(this.root, 0, this.paddedSize);
    this._nodeCount = summary.nodes;
    this._leafCount = summary.leaves;
    this._blackLeaves = summary.blackLeaves;
    this._blackArea = summary.blackArea;
    this._maxDepth = summary.depth;
  }

  /** O(levels): 0/1 pixel value at `(x, y)`, or undefined outside the image. */
  get(x: number, y: number): Bit | undefined {
    requireInteger(x, "x");
    requireInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      return undefined;
    }
    let node = this.root;
    let originX = 0;
    let originY = 0;
    let size = this.paddedSize;
    while (!node.leaf) {
      const half = size >> 1;
      let index = 0;
      if (x >= originX + half) {
        index |= 1;
        originX += half;
      }
      if (y >= originY + half) {
        index |= 2;
        originY += half;
      }
      size = half;
      node = (node.children as readonly QtNode[])[index] as QtNode;
    }
    return node.value;
  }

  /** O(leaves): all leaves in ascending Morton-code order, with shared Morton addresses. */
  leaves(): QuadtreeLeaf[] {
    const out: QuadtreeLeaf[] = [];
    const visit = (
      node: QtNode,
      x: number,
      y: number,
      size: number,
      level: number,
    ): void => {
      if (node.leaf) {
        out.push({
          x,
          y,
          size,
          level,
          code: mortonCode([x, y], this.bounds, this.levels),
          prefix: level === 0 ? 0n : mortonCode([x, y], this.bounds, level),
          value: node.value,
        });
        return;
      }
      const half = size >> 1;
      const children = node.children as readonly QtNode[];
      visit(children[0] as QtNode, x, y, half, level + 1);
      visit(children[1] as QtNode, x + half, y, half, level + 1);
      visit(children[2] as QtNode, x, y + half, half, level + 1);
      visit(children[3] as QtNode, x + half, y + half, half, level + 1);
    };
    visit(this.root, 0, 0, this.paddedSize, 0);
    return out;
  }

  /** O(W·H): materializes the image as a dense binary image. */
  toBinaryImage(): BinaryImage {
    const bits = new Uint8Array(this.width * this.height);
    const black: LocatedLeaf[] = [];
    collectBlackLeaves(this.root, 0, 0, this.paddedSize, black);
    for (const leaf of black) {
      const maxY = Math.min(leaf.y + leaf.size, this.height);
      const maxX = Math.min(leaf.x + leaf.size, this.width);
      for (let y = leaf.y; y < maxY; y++) {
        const offset = y * this.width;
        bits.fill(1, offset + leaf.x, offset + maxX);
      }
    }
    return new BinaryImage(this.width, this.height, bits);
  }

  /** O(leaves): compact Morton-coded representation storing only black leaves. */
  toLinearQuadtree(): LinearQuadtreeImage {
    return LinearQuadtreeImage.fromRegionQuadtree(this);
  }

  private requireSame(other: RegionQuadtree): void {
    if (!(other instanceof RegionQuadtree)) {
      throw new TypeError("operand must be a RegionQuadtree");
    }
    if (other.width !== this.width || other.height !== this.height) {
      throw new RangeError("region quadtrees must have the same dimensions");
    }
  }

  private combine(other: RegionQuadtree, operation: BoolOperation): RegionQuadtree {
    this.requireSame(other);
    const root = combineNodes(
      this.root,
      other.root,
      operation,
      0,
      0,
      this.paddedSize,
    );
    return RegionQuadtree.fromRoot(this.width, this.height, root);
  }

  /** O(nodes of both trees): pixel-wise OR. */
  union(other: RegionQuadtree): RegionQuadtree {
    return this.combine(other, "or");
  }

  /** Alias for {@link union}. */
  or(other: RegionQuadtree): RegionQuadtree {
    return this.union(other);
  }

  /** O(nodes of both trees): pixel-wise AND. */
  intersection(other: RegionQuadtree): RegionQuadtree {
    return this.combine(other, "and");
  }

  /** Alias for {@link intersection}. */
  and(other: RegionQuadtree): RegionQuadtree {
    return this.intersection(other);
  }

  /** O(nodes of both trees): pixel-wise XOR. */
  xor(other: RegionQuadtree): RegionQuadtree {
    return this.combine(other, "xor");
  }

  /** O(nodes of both trees): `this AND NOT other`. */
  difference(other: RegionQuadtree): RegionQuadtree {
    return this.combine(other, "diff");
  }

  /** O(nodes + boundary): complement inside the image frame, keeping padding background. */
  not(): RegionQuadtree {
    const root = complementNode(
      this.root,
      0,
      0,
      this.paddedSize,
      this.width,
      this.height,
    );
    return RegionQuadtree.fromRoot(this.width, this.height, root);
  }

  /** Alias for {@link not}. */
  complement(): RegionQuadtree {
    return this.not();
  }

  /** O(leaves · levels): shifts foreground blocks by `(dx, dy)`, clipping to the frame. */
  translate(dx: number, dy: number): RegionQuadtree {
    requireInteger(dx, "dx");
    requireInteger(dy, "dy");
    const black: LocatedLeaf[] = [];
    collectBlackLeaves(this.root, 0, 0, this.paddedSize, black);
    let root = leafNode(0);
    for (const leaf of black) {
      const x1 = Math.max(0, leaf.x + dx);
      const y1 = Math.max(0, leaf.y + dy);
      const x2 = Math.min(this.width, leaf.x + dx + leaf.size);
      const y2 = Math.min(this.height, leaf.y + dy + leaf.size);
      if (x2 <= x1 || y2 <= y1) {
        continue;
      }
      root = paintRect(
        root,
        0,
        0,
        this.paddedSize,
        x1,
        y1,
        x2,
        y2,
        1,
      );
    }
    return RegionQuadtree.fromRoot(this.width, this.height, root);
  }

  /** O(leaves · levels): rotates 90 degrees, swapping dimensions. */
  rotate90(clockwise = true): RegionQuadtree {
    if (typeof clockwise !== "boolean") {
      throw new TypeError("clockwise must be a boolean");
    }
    const black: LocatedLeaf[] = [];
    collectBlackLeaves(this.root, 0, 0, this.paddedSize, black);
    const newWidth = this.height;
    const newHeight = this.width;
    const blocks: QuadtreeBlock[] = black.map((leaf) => ({
      x: clockwise ? this.height - leaf.y - leaf.size : leaf.y,
      y: clockwise ? leaf.x : this.width - leaf.x - leaf.size,
      size: leaf.size,
      value: 1 as const,
    }));
    return RegionQuadtree.fromBlocks(newWidth, newHeight, blocks);
  }

  /** O(leaves · levels): mirrors left to right. */
  flipHorizontal(): RegionQuadtree {
    const black: LocatedLeaf[] = [];
    collectBlackLeaves(this.root, 0, 0, this.paddedSize, black);
    const blocks: QuadtreeBlock[] = black.map((leaf) => ({
      x: this.width - leaf.x - leaf.size,
      y: leaf.y,
      size: leaf.size,
      value: 1 as const,
    }));
    return RegionQuadtree.fromBlocks(this.width, this.height, blocks);
  }

  /** O(leaves · levels): mirrors top to bottom. */
  flipVertical(): RegionQuadtree {
    const black: LocatedLeaf[] = [];
    collectBlackLeaves(this.root, 0, 0, this.paddedSize, black);
    const blocks: QuadtreeBlock[] = black.map((leaf) => ({
      x: leaf.x,
      y: this.height - leaf.y - leaf.size,
      size: leaf.size,
      value: 1 as const,
    }));
    return RegionQuadtree.fromBlocks(this.width, this.height, blocks);
  }

  /**
   * O(leaves · levels + k·α): connected-component labeling by walking black leaves and finding
   * adjacent leaves through the shared tree hierarchy.
   */
  connectedComponents(options?: ComponentOptions): LabelImage {
    const connectivity = readConnectivity(options?.connectivity, 4);
    const black: LocatedLeaf[] = [];
    collectBlackLeaves(this.root, 0, 0, this.paddedSize, black);
    const final = new Int32Array(this.width * this.height);
    if (black.length === 0) {
      return new LabelImage(this.width, this.height, final);
    }
    const indexByNode = new Map<QtNode, number>();
    for (let index = 0; index < black.length; index++) {
      indexByNode.set((black[index] as LocatedLeaf).node, index + 1);
    }
    const unionFind = new UnionFind<number>();
    for (let label = 1; label <= black.length; label++) {
      unionFind.makeSet(label);
    }
    const expand = connectivity === 8 ? 1 : 0;
    const found: QtNode[] = [];
    for (let index = 0; index < black.length; index++) {
      const leaf = black[index] as LocatedLeaf;
      const label = index + 1;
      found.length = 0;
      collectLeavesInRect(
        this.root,
        0,
        0,
        this.paddedSize,
        leaf.x + leaf.size,
        leaf.y - expand,
        leaf.x + leaf.size + 1,
        leaf.y + leaf.size + expand,
        found,
      );
      collectLeavesInRect(
        this.root,
        0,
        0,
        this.paddedSize,
        leaf.x - expand,
        leaf.y + leaf.size,
        leaf.x + leaf.size + expand,
        leaf.y + leaf.size + 1,
        found,
      );
      for (const neighbor of found) {
        const neighborLabel = indexByNode.get(neighbor);
        if (
          neighborLabel !== undefined &&
          neighborLabel !== label &&
          !unionFind.connected(label, neighborLabel)
        ) {
          unionFind.union(label, neighborLabel);
        }
      }
    }
    const rootToLabel = new Map<number, number>();
    let count = 0;
    for (let index = 0; index < black.length; index++) {
      const leaf = black[index] as LocatedLeaf;
      const root = unionFind.find(index + 1);
      let finalLabel = rootToLabel.get(root);
      if (finalLabel === undefined) {
        count++;
        finalLabel = count;
        rootToLabel.set(root, finalLabel);
      }
      for (let y = leaf.y; y < leaf.y + leaf.size; y++) {
        const offset = y * this.width;
        final.fill(finalLabel, offset + leaf.x, offset + leaf.x + leaf.size);
      }
    }
    return new LabelImage(this.width, this.height, final);
  }

  /** O(leaves): true when both trees represent the same canonical leaf partition. */
  equals(other: RegionQuadtree): boolean {
    if (
      !(other instanceof RegionQuadtree) ||
      other.width !== this.width ||
      other.height !== this.height
    ) {
      return false;
    }
    const left = this.leaves();
    const right = other.leaves();
    if (left.length !== right.length) {
      return false;
    }
    for (let index = 0; index < left.length; index++) {
      const a = left[index] as QuadtreeLeaf;
      const b = right[index] as QuadtreeLeaf;
      if (
        a.x !== b.x ||
        a.y !== b.y ||
        a.size !== b.size ||
        a.value !== b.value
      ) {
        return false;
      }
    }
    return true;
  }

  /** O(nodes): checks tree shape, canonical merging, black leaf bounds, and cached summaries. */
  validate(): true | string {
    const check = (
      node: QtNode,
      x: number,
      y: number,
      size: number,
    ): string | null => {
      if (node === null || typeof node !== "object") {
        return "quadtree node is missing";
      }
      if (node.leaf) {
        if (node.value !== 0 && node.value !== 1) {
          return "leaf value is not 0 or 1";
        }
        if (node.value === 1 && (x + size > this.width || y + size > this.height)) {
          return "foreground leaf extends outside the image frame";
        }
        if (x + size > this.paddedSize || y + size > this.paddedSize) {
          return "leaf extends outside the padded square";
        }
        return null;
      }
      if (!Array.isArray(node.children) || node.children.length !== 4) {
        return "internal node must have four children";
      }
      const first = node.children[0] as QtNode;
      if (
        first.leaf &&
        (node.children[1] as QtNode).leaf &&
        (node.children[2] as QtNode).leaf &&
        (node.children[3] as QtNode).leaf &&
        (node.children[1] as QtNode).value === first.value &&
        (node.children[2] as QtNode).value === first.value &&
        (node.children[3] as QtNode).value === first.value
      ) {
        return "internal node with equal leaf children should be merged";
      }
      const half = size >> 1;
      const childChecks: Array<[QtNode, number, number]> = [
        [node.children[0] as QtNode, x, y],
        [node.children[1] as QtNode, x + half, y],
        [node.children[2] as QtNode, x, y + half],
        [node.children[3] as QtNode, x + half, y + half],
      ];
      for (const [child, childX, childY] of childChecks) {
        const result = check(child, childX, childY, half);
        if (result !== null) {
          return result;
        }
      }
      return null;
    };
    const structural = check(this.root, 0, 0, this.paddedSize);
    if (structural !== null) {
      return structural;
    }
    const summary = summarizeNode(this.root, 0, this.paddedSize);
    if (summary.nodes !== this._nodeCount) {
      return "node count does not match tree";
    }
    if (summary.leaves !== this._leafCount) {
      return "leaf count does not match tree";
    }
    if (summary.blackLeaves !== this._blackLeaves) {
      return "black leaf count does not match tree";
    }
    if (summary.blackArea !== this._blackArea) {
      return "black area does not match tree";
    }
    if (summary.depth !== this._maxDepth) {
      return "depth does not match tree";
    }
    return true;
  }

  /** O(leaves): serializes dimensions and the positive leaf blocks. */
  serialize(): string {
    const blocks: Array<[number, number, number]> = [];
    const black: LocatedLeaf[] = [];
    collectBlackLeaves(this.root, 0, 0, this.paddedSize, black);
    for (const leaf of black) {
      blocks.push([leaf.x, leaf.y, leaf.size]);
    }
    return serializeRecord("RegionQuadtree", {
      width: this.width,
      height: this.height,
      blocks,
    });
  }
}

/** O(1): Morton bounds helper re-exported for callers that decode leaf prefixes. */
export function quadtreeBlockBounds(
  level: number,
  code: bigint,
  paddedSize: number,
): Bounds {
  return mortonCellBounds(
    code,
    { min: [0, 0], max: [paddedSize, paddedSize] },
    level,
  );
}
