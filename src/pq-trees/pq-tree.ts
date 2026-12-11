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

/** Reverses a subtree's frontier: child order and every child's own order. */
function deepReverse(node: PQNode): void {
  if (node.kind === "leaf") {
    return;
  }
  for (const child of node.children) {
    deepReverse(child);
  }
  node.children.reverse();
}

function isPartial(cache: StatusCache, node: PQNode): boolean {
  return readStatus(cache, node).status === PARTIAL;
}

/**
 * Restricts a partial subtree so that its element subset is adjacent to the
 * requested side. Returns the sequence of children that the caller should
 * splice into its new ordered structure.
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
  if (node.kind === "leaf") {
    return [node];
  }
  if (node.kind === "Q") {
    const output: PQNode[] = [];
    for (const child of node.children) {
      if (isPartial(cache, child)) {
        output.push(...simplifyPartial(child, cache, left, right));
      } else {
        output.push(child);
      }
    }
    return output;
  }
  const empty: PQNode[] = [];
  const full: PQNode[] = [];
  let partial: PQNode[] = [];
  for (const child of node.children) {
    const status = readStatus(cache, child).status;
    if (status === EMPTY) {
      empty.push(child);
    } else if (status === FULL) {
      full.push(child);
    } else {
      partial = simplifyPartial(child, cache, left, right);
    }
  }
  const emptyBlock = empty.length > 0 ? [makeP(empty, cache, EMPTY)] : [];
  const fullBlock = full.length > 0 ? [makeP(full, cache, FULL)] : [];
  return right
    ? [...emptyBlock, ...partial, ...fullBlock]
    : [...fullBlock, ...partial, ...emptyBlock];
}

function reduceNode(
  node: PQNode,
  inSubset: Uint8Array,
  cache: StatusCache,
): { node: PQNode; status: Status; aligned: boolean } {
  if (node.kind === "leaf") {
    const status = inSubset[node.element] === 1 ? FULL : EMPTY;
    cache.set(node, { status, aligned: true });
    return { node, status, aligned: true };
  }

  const children: PQNode[] = [];
  for (const child of node.children) {
    const result = reduceNode(child, inSubset, cache);
    children.push(result.node);
  }
  node.children = children;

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

function canonicalize(node: PQNode): PQNode {
  if (node.kind === "leaf") {
    return node;
  }
  node.children = node.children.map(canonicalize);
  if (node.children.length === 1) {
    return node.children[0] as PQNode;
  }
  if (node.kind === "Q" && node.children.length === 2) {
    return { kind: "P", children: node.children };
  }
  return node;
}

function collectLeaves(node: PQNode, output: number[]): void {
  if (node.kind === "leaf") {
    output.push(node.element);
    return;
  }
  for (const child of node.children) {
    collectLeaves(child, output);
  }
}

function factorial(value: number): bigint {
  let result = 1n;
  for (let factor = 2; factor <= value; factor++) {
    result *= BigInt(factor);
  }
  return result;
}

function countFrontiers(node: PQNode): bigint {
  if (node.kind === "leaf") {
    return 1n;
  }
  let result = 1n;
  for (const child of node.children) {
    result *= countFrontiers(child);
  }
  if (node.kind === "P") {
    return result * factorial(node.children.length);
  }
  return node.children.length > 1 ? result * 2n : result;
}

function validateTree(
  node: PQNode,
  universe: number,
  seen: Uint8Array,
): true | string {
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
    return true;
  }
  if (node.kind === "P") {
    if (node.children.length < 2) {
      return "P node has fewer than two children";
    }
  } else if (node.children.length < 3) {
    return "Q node has fewer than three children";
  }
  for (const child of node.children) {
    const result = validateTree(child, universe, seen);
    if (result !== true) {
      return result;
    }
  }
  return true;
}

/**
 * Booth-Lueker PQ tree: the frontier is a linear order; P nodes allow any
 * permutation of their children, Q nodes allow only reversal. A sequence of
 * `reduce` calls keeps exactly the permutations in which each supplied subset
 * is consecutive.
 */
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
    if (this._null) {
      return false;
    }
    if (this.universe === 0) {
      for (const element of subset) {
        this.assertElement(element);
      }
      return true;
    }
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
    if (count === 0 || count === this.universe) {
      return true;
    }

    const root = this._root as PQNode;
    const cache: StatusCache = new Map();
    try {
      const result = reduceNode(root, inSubset, cache);
      this._root = canonicalize(result.node);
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
