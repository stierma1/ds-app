import type { ConsecutiveTree, PQTreeOptions } from "./types.ts";

const EMPTY = 0;
const FULL = 1;
const PARTIAL = 2;

type Status = typeof EMPTY | typeof FULL | typeof PARTIAL;

interface StatusRecord {
  status: Status;
  aligned: boolean;
}

interface LeafNode {
  kind: "leaf";
  element: number;
}

interface BranchNode {
  kind: "P" | "Q";
  children: PQNode[];
}

type PQNode = LeafNode | BranchNode;

type StatusCache = Map<PQNode, StatusRecord>;

function leaf(element: number): LeafNode {
  return { kind: "leaf", element };
}

function makeP(
  children: PQNode[],
  cache: StatusCache,
  status: Status,
): PQNode {
  if (children.length === 1) {
    return children[0] as PQNode;
  }
  const node: BranchNode = { kind: "P", children };
  cache.set(node, { status, aligned: true });
  return node;
}

function makeQ(
  children: PQNode[],
  cache: StatusCache,
  status: Status,
  aligned: boolean,
): PQNode {
  if (children.length === 1) {
    return children[0] as PQNode;
  }
  const node: BranchNode = { kind: "Q", children };
  cache.set(node, { status, aligned });
  return node;
}

function readStatus(cache: StatusCache, node: PQNode): StatusRecord {
  const record = cache.get(node);
  if (record === undefined) {
    throw new Error("missing reduction status");
  }
  return record;
}

/**
 * Reverses a subtree's frontier: child order and every child's own order.
 * Iterative, so arbitrarily deep trees do not overflow the call stack.
 */
function deepReverse(root: PQNode): void {
  const stack: PQNode[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as PQNode;
    if (node.kind === "leaf") {
      continue;
    }
    node.children.reverse();
    for (const child of node.children) {
      stack.push(child);
    }
  }
}

function isPartial(cache: StatusCache, node: PQNode): boolean {
  return readStatus(cache, node).status === PARTIAL;
}

/**
 * Restricts a partial subtree so that its element subset is adjacent to the
 * requested side. Returns the sequence of children that the caller should
 * splice into its new ordered structure. Partial descendants are expanded in
 * place with an explicit stack, so a long chain of partial nodes does not
 * recurse once per level.
 */
function simplifyPartial(
  node: PQNode,
  cache: StatusCache,
  left: boolean,
  right: boolean,
): PQNode[] {
  if (left === right) {
    throw new Error("exactly one side must be selected");
  }
  const output: PQNode[] = [];
  // Each entry is either a finished piece (`expand === false`) or a partial
  // node whose replacement sequence still has to be produced.
  const work: Array<{ node: PQNode; expand: boolean }> = [
    { node, expand: true },
  ];
  while (work.length > 0) {
    const item = work.pop() as { node: PQNode; expand: boolean };
    const current = item.node;
    if (!item.expand || current.kind === "leaf") {
      output.push(current);
      continue;
    }
    const sequence: Array<{ node: PQNode; expand: boolean }> = [];
    if (current.kind === "Q") {
      for (const child of current.children) {
        sequence.push({ node: child, expand: isPartial(cache, child) });
      }
    } else {
      const empty: PQNode[] = [];
      const full: PQNode[] = [];
      const partial: PQNode[] = [];
      for (const child of current.children) {
        const status = readStatus(cache, child).status;
        if (status === EMPTY) {
          empty.push(child);
        } else if (status === FULL) {
          full.push(child);
        } else {
          partial.push(child);
        }
      }
      const emptyBlock = empty.length > 0 ? [makeP(empty, cache, EMPTY)] : [];
      const fullBlock = full.length > 0 ? [makeP(full, cache, FULL)] : [];
      const middle = partial.map((child) => ({ node: child, expand: true }));
      const first = right ? emptyBlock : fullBlock;
      const last = right ? fullBlock : emptyBlock;
      for (const piece of first) {
        sequence.push({ node: piece, expand: false });
      }
      sequence.push(...middle);
      for (const piece of last) {
        sequence.push({ node: piece, expand: false });
      }
    }
    for (let index = sequence.length - 1; index >= 0; index--) {
      work.push(sequence[index] as { node: PQNode; expand: boolean });
    }
  }
  return output;
}

/**
 * Applies the reduction templates bottom-up over the whole tree with an
 * explicit post-order stack (no recursion), returning the new root.
 */
function reduceTree(
  root: PQNode,
  inSubset: Uint8Array,
  cache: StatusCache,
): PQNode {
  if (root.kind === "leaf") {
    const status = inSubset[root.element] === 1 ? FULL : EMPTY;
    cache.set(root, { status, aligned: true });
    return root;
  }
  const frames: Array<{ node: BranchNode; index: number }> = [
    { node: root, index: 0 },
  ];
  let result: PQNode = root;
  while (frames.length > 0) {
    const frame = frames[frames.length - 1] as { node: BranchNode; index: number };
    if (frame.index < frame.node.children.length) {
      const child = frame.node.children[frame.index] as PQNode;
      if (child.kind === "leaf") {
        const status = inSubset[child.element] === 1 ? FULL : EMPTY;
        cache.set(child, { status, aligned: true });
        frame.index++;
      } else {
        frames.push({ node: child, index: 0 });
      }
      continue;
    }
    frames.pop();
    const replacement = finishBranch(frame.node, cache).node;
    const parent = frames[frames.length - 1];
    if (parent === undefined) {
      result = replacement;
    } else {
      parent.node.children[parent.index] = replacement;
      parent.index++;
    }
  }
  return result;
}

/**
 * Classifies a branch node whose children are already reduced and applies the
 * P or Q template. Throws `Error("impossible")` when no permutation remains.
 */
function finishBranch(
  node: BranchNode,
  cache: StatusCache,
): { node: PQNode; status: Status; aligned: boolean } {
  const children = node.children;
  if (children.length === 1) {
    const only = children[0] as PQNode;
    const record = readStatus(cache, only);
    return { node: only, status: record.status, aligned: record.aligned };
  }

  const empty: PQNode[] = [];
  const full: PQNode[] = [];
  const partialAligned: PQNode[] = [];
  const partialUnaligned: PQNode[] = [];
  for (const child of node.children) {
    const record = readStatus(cache, child);
    if (record.status === EMPTY) {
      empty.push(child);
    } else if (record.status === FULL) {
      full.push(child);
    } else if (record.aligned) {
      partialAligned.push(child);
    } else {
      partialUnaligned.push(child);
    }
  }

  const total = node.children.length;

  if (node.kind === "P") {
    if (
      partialAligned.length > 2 ||
      (partialUnaligned.length >= 1 && empty.length !== total - 1)
    ) {
      throw new Error("impossible");
    }
    if (full.length === total) {
      cache.set(node, { status: FULL, aligned: true });
      return { node, status: FULL, aligned: true };
    }
    if (empty.length === total) {
      cache.set(node, { status: EMPTY, aligned: true });
      return { node, status: EMPTY, aligned: true };
    }
    if (partialUnaligned.length === 1) {
      cache.set(node, { status: PARTIAL, aligned: false });
      return { node, status: PARTIAL, aligned: false };
    }
    if (
      partialAligned.length === 1 &&
      empty.length === total - 1
    ) {
      node.children = [...empty, ...partialAligned];
      cache.set(node, { status: PARTIAL, aligned: true });
      return { node, status: PARTIAL, aligned: true };
    }

    const next: PQNode[] = [...empty];
    if (partialAligned.length < 2) {
      const pieces: PQNode[] = [];
      if (partialAligned.length === 1) {
        pieces.push(
          ...simplifyPartial(partialAligned[0] as PQNode, cache, false, true),
        );
      }
      if (full.length > 0) {
        pieces.push(makeP(full, cache, FULL));
      }
      next.push(makeQ(pieces, cache, PARTIAL, true));
      node.children = next;
      cache.set(node, { status: PARTIAL, aligned: true });
      return { node, status: PARTIAL, aligned: true };
    }

    const second = partialAligned[1] as PQNode;
    deepReverse(second);
    const pieces: PQNode[] = [
      ...simplifyPartial(partialAligned[0] as PQNode, cache, false, true),
    ];
    if (full.length > 0) {
      pieces.push(makeP(full, cache, FULL));
    }
    pieces.push(...simplifyPartial(second, cache, true, false));
    next.push(makeQ(pieces, cache, PARTIAL, false));
    node.children = next;
    cache.set(node, { status: PARTIAL, aligned: false });
    return { node, status: PARTIAL, aligned: false };
  }

  // Q node: children already have a fixed order (up to reversal).
  const last = node.children[total - 1] as PQNode;
  const lastRecord = readStatus(cache, last);
  if (
    lastRecord.status === EMPTY ||
    (lastRecord.status === PARTIAL &&
      lastRecord.aligned &&
      full.length === total - 1)
  ) {
    node.children.reverse();
  }

  if (
    partialAligned.length > 2 ||
    (partialUnaligned.length >= 1 && empty.length !== total - 1)
  ) {
    throw new Error("impossible");
  }
  if (full.length === total) {
    cache.set(node, { status: FULL, aligned: true });
    return { node, status: FULL, aligned: true };
  }
  if (empty.length === total) {
    cache.set(node, { status: EMPTY, aligned: true });
    return { node, status: EMPTY, aligned: true };
  }
  if (partialUnaligned.length === 1) {
    cache.set(node, { status: PARTIAL, aligned: false });
    return { node, status: PARTIAL, aligned: false };
  }
  if (partialAligned.length === 1 && empty.length === total - 1) {
    const aligned =
      (partialAligned[0] as PQNode) ===
      (node.children[node.children.length - 1] as PQNode);
    cache.set(node, { status: PARTIAL, aligned });
    return { node, status: PARTIAL, aligned };
  }

  const next: PQNode[] = [];
  let seenNonEmpty = false;
  let seenRightEnd = false;
  for (const child of node.children) {
    const record = readStatus(cache, child);
    if (record.status === EMPTY) {
      next.push(child);
      if (seenNonEmpty) {
        seenRightEnd = true;
      }
      continue;
    }
    if (seenRightEnd) {
      throw new Error("impossible");
    }
    if (record.status === PARTIAL) {
      if (seenNonEmpty && record.aligned) {
        deepReverse(child);
        seenRightEnd = true;
        next.push(...simplifyPartial(child, cache, true, false));
      } else if (seenNonEmpty && !record.aligned) {
        throw new Error("impossible");
      } else if (!seenNonEmpty && !record.aligned) {
        throw new Error("impossible");
      } else {
        next.push(...simplifyPartial(child, cache, false, true));
      }
    } else {
      next.push(child);
    }
    seenNonEmpty = true;
  }
  node.children = next;
  const aligned = !seenRightEnd;
  cache.set(node, { status: PARTIAL, aligned });
  return { node, status: PARTIAL, aligned };
}

/** Collapses single-child nodes and turns two-child Q nodes into P nodes (iterative). */
function canonicalize(root: PQNode): PQNode {
  if (root.kind === "leaf") {
    return root;
  }
  const replace = (node: PQNode): PQNode => {
    if (node.kind === "leaf") {
      return node;
    }
    if (node.children.length === 1) {
      return node.children[0] as PQNode;
    }
    if (node.kind === "Q" && node.children.length === 2) {
      return { kind: "P", children: node.children };
    }
    return node;
  };
  const frames: Array<{ node: BranchNode; index: number }> = [
    { node: root, index: 0 },
  ];
  let result: PQNode = root;
  while (frames.length > 0) {
    const frame = frames[frames.length - 1] as { node: BranchNode; index: number };
    if (frame.index < frame.node.children.length) {
      const child = frame.node.children[frame.index] as PQNode;
      if (child.kind === "leaf") {
        frame.index++;
      } else {
        frames.push({ node: child, index: 0 });
      }
      continue;
    }
    frames.pop();
    const replacement = replace(frame.node);
    const parent = frames[frames.length - 1];
    if (parent === undefined) {
      result = replacement;
    } else {
      parent.node.children[parent.index] = replacement;
      parent.index++;
    }
  }
  return result;
}

/** Appends the frontier of `root` (left to right) to `output`, iteratively. */
function collectLeaves(root: PQNode, output: number[]): void {
  const stack: PQNode[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as PQNode;
    if (node.kind === "leaf") {
      output.push(node.element);
      continue;
    }
    for (let index = node.children.length - 1; index >= 0; index--) {
      stack.push(node.children[index] as PQNode);
    }
  }
}

function factorial(value: number): bigint {
  let result = 1n;
  for (let factor = 2; factor <= value; factor++) {
    result *= BigInt(factor);
  }
  return result;
}

/**
 * Number of frontiers: the product of `k!` over P nodes with `k` children and
 * `2` over Q nodes. Iterative, so arbitrarily deep trees are fine.
 */
function countFrontiers(root: PQNode): bigint {
  let result = 1n;
  const stack: PQNode[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as PQNode;
    if (node.kind === "leaf") {
      continue;
    }
    if (node.kind === "P") {
      result *= factorial(node.children.length);
    } else if (node.children.length > 1) {
      result *= 2n;
    }
    for (const child of node.children) {
      stack.push(child);
    }
  }
  return result;
}

/** Checks node kinds, child counts, and element ranges/uniqueness (iterative). */
function validateTree(
  root: PQNode,
  universe: number,
  seen: Uint8Array,
): true | string {
  const stack: PQNode[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as PQNode;
    if (node.kind === "leaf") {
      if (
        !Number.isInteger(node.element) ||
        node.element < 0 ||
        node.element >= universe
      ) {
        return `leaf element ${node.element} is out of range`;
      }
      if (seen[node.element] === 1) {
        return `element ${node.element} appears more than once`;
      }
      seen[node.element] = 1;
      continue;
    }
    if (node.kind === "P") {
      if (node.children.length < 2) {
        return "P node has fewer than two children";
      }
    } else if (node.kind === "Q") {
      if (node.children.length < 3) {
        return "Q node has fewer than three children";
      }
    } else {
      return `unknown node kind ${String((node as { kind: unknown }).kind)}`;
    }
    for (let index = node.children.length - 1; index >= 0; index--) {
      stack.push(node.children[index] as PQNode);
    }
  }
  return true;
}

export class PQTree implements ConsecutiveTree {
  readonly universe: number;
  readonly kind = "pq" as const;

  private _root: PQNode | null;
  private _null = false;
  private _constraints: number[][] = [];
  private _count: bigint | null = null;

  constructor(universe: number, options?: PQTreeOptions) {
    if (typeof universe !== "number" || !Number.isInteger(universe)) {
      throw new TypeError("universe must be an integer");
    }
    if (universe < 0) {
      throw new RangeError("universe must be non-negative");
    }
    this.universe = universe;

    const fixed = options?.fixedExtreme;
    if (fixed !== undefined) {
      if (!Number.isInteger(fixed) || fixed < 0 || fixed >= universe) {
        throw new RangeError("fixedExtreme must be an element of the universe");
      }
    }

    if (universe === 0) {
      this._root = null;
      return;
    }
    if (universe === 1) {
      this._root = leaf(0);
      return;
    }
    if (fixed === undefined) {
      this._root = {
        kind: "P",
        children: Array.from({ length: universe }, (_, element) => leaf(element)),
      };
      return;
    }
    const others: PQNode[] = [];
    for (let element = 0; element < universe; element++) {
      if (element !== fixed) {
        others.push(leaf(element));
      }
    }
    const block: PQNode =
      others.length === 1
        ? (others[0] as PQNode)
        : { kind: "P", children: others };
    this._root = { kind: "P", children: [leaf(fixed), block] };
  }

  get permutationCount(): bigint {
    if (this._null) {
      return 0n;
    }
    if (this._root === null) {
      return 1n;
    }
    if (this._count === null) {
      this._count = countFrontiers(this._root);
    }
    return this._count;
  }

  reduce(subset: Iterable<number>): boolean {
    // Arguments are validated before anything else, also on a null tree.
    const inSubset = new Uint8Array(this.universe);
    let count = 0;
    const chosen: number[] = [];
    for (const element of subset) {
      this.assertElement(element);
      if (inSubset[element] !== 1) {
        inSubset[element] = 1;
        count++;
        chosen.push(element);
      }
    }
    if (this._null) {
      return false;
    }
    // Empty, singleton, and universal subsets are consecutive in every order.
    if (count <= 1 || count === this.universe) {
      return true;
    }

    const root = this._root as PQNode;
    const cache: StatusCache = new Map();
    try {
      this._root = canonicalize(reduceTree(root, inSubset, cache));
    } catch (error) {
      if (error instanceof Error && error.message === "impossible") {
        this._null = true;
        this._root = null;
        this._count = 0n;
        return false;
      }
      throw error;
    }
    this._constraints.push(chosen);
    this._count = null;
    return true;
  }

  frontier(): number[] {
    if (this._null || this._root === null) {
      return [];
    }
    const output: number[] = [];
    collectLeaves(this._root, output);
    return output;
  }

  isNull(): boolean {
    return this._null;
  }

  validate(): true | string {
    if (this._null) {
      return true;
    }
    if (this.universe === 0) {
      return true;
    }
    if (this._root === null) {
      return "tree has no root";
    }
    const seen = new Uint8Array(this.universe);
    const result = validateTree(this._root, this.universe, seen);
    if (result !== true) {
      return result;
    }
    for (let element = 0; element < this.universe; element++) {
      if (seen[element] !== 1) {
        return `element ${element} is missing from the tree`;
      }
    }

    const order = this.frontier();
    if (order.length !== this.universe) {
      return "frontier length does not match the universe";
    }
    const position = new Int32Array(this.universe);
    for (let index = 0; index < order.length; index++) {
      position[order[index] as number] = index;
    }
    for (const constraint of this._constraints) {
      let lo = Number.POSITIVE_INFINITY;
      let hi = Number.NEGATIVE_INFINITY;
      for (const element of constraint) {
        const at = position[element] as number;
        lo = Math.min(lo, at);
        hi = Math.max(hi, at);
      }
      if (hi - lo + 1 !== constraint.length) {
        return "a previous reduction is not consecutive in the frontier";
      }
    }
    return true;
  }

  private assertElement(element: number): void {
    if (typeof element !== "number" || !Number.isInteger(element)) {
      throw new TypeError("subset elements must be integers");
    }
    if (element < 0 || element >= this.universe) {
      throw new RangeError("subset element is out of range");
    }
  }
}
