import type { Graph, Edge } from "../graphs/index.ts";
import { PlanarGraph } from "../pslg/index.ts";

import type { PlanarityResult } from "./types.ts";

type EdgeKey = string;

function edgeKey(from: number, to: number): EdgeKey {
  return `${from},${to}`;
}

function edgeSource(key: EdgeKey): number {
  return Number.parseInt(key.slice(0, key.indexOf(",")), 10);
}

function edgeTarget(key: EdgeKey): number {
  return Number.parseInt(key.slice(key.indexOf(",") + 1), 10);
}

class Interval {
  low: EdgeKey | null;
  high: EdgeKey | null;

  constructor(low: EdgeKey | null = null, high: EdgeKey | null = null) {
    this.low = low;
    this.high = high;
  }

  empty(): boolean {
    return this.low === null && this.high === null;
  }

  copy(): Interval {
    return new Interval(this.low, this.high);
  }

  conflicting(edge: EdgeKey, lowpoints: Map<EdgeKey, number>): boolean {
    return (
      this.high !== null &&
      (lowpoints.get(this.high) as number) > (lowpoints.get(edge) as number)
    );
  }
}

class ConflictPair {
  left: Interval;
  right: Interval;

  constructor(left = new Interval(), right = new Interval()) {
    this.left = left;
    this.right = right;
  }

  swap(): void {
    const temporary = this.left;
    this.left = this.right;
    this.right = temporary;
  }

  lowest(lowpoints: Map<EdgeKey, number>): number {
    if (this.left.empty()) {
      return lowpoints.get(this.right.low as EdgeKey) as number;
    }
    if (this.right.empty()) {
      return lowpoints.get(this.left.low as EdgeKey) as number;
    }
    return Math.min(
      lowpoints.get(this.left.low as EdgeKey) as number,
      lowpoints.get(this.right.low as EdgeKey) as number,
    );
  }
}

function topOfStack(stack: ConflictPair[]): ConflictPair | undefined {
  return stack.length === 0 ? undefined : stack[stack.length - 1];
}

/**
 * Cyclic neighbour order in counterclockwise direction. Each vertex keeps a
 * circular doubly linked list keyed by neighbour, so every insertion is O(1)
 * expected (an array `indexOf` + `splice` would cost O(deg) per insertion and
 * Θ(deg²) on a high-degree vertex).
 */
class RotationBuilder {
  private readonly after: Array<Map<number, number>>;
  private readonly before: Array<Map<number, number>>;
  private readonly leftmost: Array<number | null>;

  constructor(vertexCount: number) {
    this.after = Array.from({ length: vertexCount }, () => new Map());
    this.before = Array.from({ length: vertexCount }, () => new Map());
    this.leftmost = new Array<number | null>(vertexCount).fill(null);
  }

  /** Mirrors `add_half_edge(..., cw=leftmost)`: inserts counterclockwise after it. */
  addFirst(vertex: number, neighbour: number): void {
    const after = this.after[vertex] as Map<number, number>;
    if (after.size === 0) {
      after.set(neighbour, neighbour);
      (this.before[vertex] as Map<number, number>).set(neighbour, neighbour);
      this.leftmost[vertex] = neighbour;
      return;
    }
    this.insertAfter(vertex, this.leftmost[vertex] as number, neighbour);
    this.leftmost[vertex] = neighbour;
  }

  /** `cw=reference` in the reference implementation. */
  insertAfter(vertex: number, reference: number, neighbour: number): void {
    const after = this.after[vertex] as Map<number, number>;
    const before = this.before[vertex] as Map<number, number>;
    const successor = after.get(reference);
    if (successor === undefined) {
      throw new Error("invalid rotation reference");
    }
    after.set(reference, neighbour);
    before.set(neighbour, reference);
    after.set(neighbour, successor);
    before.set(successor, neighbour);
    if (this.leftmost[vertex] === reference) {
      this.leftmost[vertex] = neighbour;
    }
  }

  /** `ccw=reference` in the reference implementation. */
  insertBefore(vertex: number, reference: number, neighbour: number): void {
    const before = this.before[vertex] as Map<number, number>;
    const predecessor = before.get(reference);
    if (predecessor === undefined) {
      throw new Error("invalid rotation reference");
    }
    const after = this.after[vertex] as Map<number, number>;
    after.set(predecessor, neighbour);
    before.set(neighbour, predecessor);
    after.set(neighbour, reference);
    before.set(reference, neighbour);
  }

  /** The cyclic orders as arrays, in O(V + E). */
  orders(): number[][] {
    const result: number[][] = [];
    for (let vertex = 0; vertex < this.after.length; vertex++) {
      const after = this.after[vertex] as Map<number, number>;
      const order: number[] = [];
      const start = this.leftmost[vertex];
      if (start !== null) {
        let current = start;
        do {
          order.push(current);
          current = after.get(current) as number;
        } while (current !== start && order.length <= after.size);
      }
      result.push(order);
    }
    return result;
  }
}

interface PlanarityState {
  vertexCount: number;
  adjacency: number[][];
  height: Array<number | null>;
  lowpoints: Map<EdgeKey, number>;
  lowpoints2: Map<EdgeKey, number>;
  nestingDepth: Map<EdgeKey, number>;
  parentEdge: Array<EdgeKey | null>;
  outgoing: number[][];
  oriented: Set<EdgeKey>;
  roots: number[];
  ordered: number[][];
  stack: ConflictPair[];
  stackBottom: Map<EdgeKey, ConflictPair | undefined>;
  lowpointEdge: Map<EdgeKey, EdgeKey>;
  ref: Map<EdgeKey, EdgeKey | null>;
  side: Map<EdgeKey, number>;
  leftReference: Array<number | null>;
  rightReference: Array<number | null>;
}

function getReference(state: PlanarityState, key: EdgeKey): EdgeKey | null {
  return state.ref.get(key) ?? null;
}

interface DfsFrame {
  vertex: number;
  index: number;
  pending: EdgeKey | null;
}

/** Applies the post-child work for an oriented edge (nesting depth + lowpoints). */
function finishOrientedEdge(
  state: PlanarityState,
  vertex: number,
  edge: EdgeKey,
): void {
  let nesting = 2 * (state.lowpoints.get(edge) as number);
  if (
    (state.lowpoints2.get(edge) as number) <
    (state.height[vertex] as number)
  ) {
    nesting += 1;
  }
  state.nestingDepth.set(edge, nesting);

  const parent = state.parentEdge[vertex];
  if (parent !== null) {
    const low = state.lowpoints.get(edge) as number;
    const low2 = state.lowpoints2.get(edge) as number;
    const parentLow = state.lowpoints.get(parent) as number;
    if (low < parentLow) {
      state.lowpoints2.set(parent, Math.min(parentLow, low2));
      state.lowpoints.set(parent, low);
    } else if (low > parentLow) {
      state.lowpoints2.set(
        parent,
        Math.min(state.lowpoints2.get(parent) as number, low),
      );
    } else {
      state.lowpoints2.set(
        parent,
        Math.min(state.lowpoints2.get(parent) as number, low2),
      );
    }
  }
}

function orientDepthFirst(state: PlanarityState, root: number): void {
  const stack: DfsFrame[] = [{ vertex: root, index: 0, pending: null }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1] as DfsFrame;
    const adjacency = state.adjacency[frame.vertex] as number[];
    if (frame.index >= adjacency.length) {
      stack.pop();
      const parentFrame = stack[stack.length - 1];
      if (parentFrame !== undefined && parentFrame.pending !== null) {
        const pending = parentFrame.pending;
        parentFrame.pending = null;
        finishOrientedEdge(state, parentFrame.vertex, pending);
      }
      continue;
    }

    const next = adjacency[frame.index] as number;
    frame.index++;
    const edge = edgeKey(frame.vertex, next);
    if (state.oriented.has(edge) || state.oriented.has(edgeKey(next, frame.vertex))) {
      continue;
    }
    state.oriented.add(edge);
    (state.outgoing[frame.vertex] as number[]).push(next);
    state.lowpoints.set(edge, state.height[frame.vertex] as number);
    state.lowpoints2.set(edge, state.height[frame.vertex] as number);
    if (state.height[next] === null) {
      state.parentEdge[next] = edge;
      state.height[next] = (state.height[frame.vertex] as number) + 1;
      frame.pending = edge;
      stack.push({ vertex: next, index: 0, pending: null });
    } else {
      state.lowpoints.set(edge, state.height[next] as number);
      finishOrientedEdge(state, frame.vertex, edge);
    }
  }
}

function addConstraints(
  state: PlanarityState,
  edge: EdgeKey,
  parent: EdgeKey,
): boolean {
  const pair = new ConflictPair();
  const { stack, lowpoints } = state;

  while (stack.length > 0) {
    const current = stack.pop() as ConflictPair;
    if (!current.left.empty()) {
      current.swap();
    }
    if (!current.left.empty()) {
      return false;
    }
    const rightLow = current.right.low as EdgeKey;
    if ((lowpoints.get(rightLow) as number) > (lowpoints.get(parent) as number)) {
      if (pair.right.empty()) {
        pair.right = current.right.copy();
      } else if (pair.right.low !== null) {
        state.ref.set(pair.right.low, current.right.high);
      }
      pair.right.low = current.right.low;
    } else if (current.right.low !== null) {
      state.ref.set(current.right.low, state.lowpointEdge.get(parent) as EdgeKey);
    }
    if (topOfStack(stack) === state.stackBottom.get(edge)) {
      break;
    }
  }

  while (true) {
    const top = topOfStack(stack);
    if (top === undefined) {
      break;
    }
    if (
      !top.left.conflicting(edge, lowpoints) &&
      !top.right.conflicting(edge, lowpoints)
    ) {
      break;
    }
    const current = stack.pop() as ConflictPair;
    if (current.right.conflicting(edge, lowpoints)) {
      current.swap();
    }
    if (current.right.conflicting(edge, lowpoints)) {
      return false;
    }
    if (pair.right.low !== null) {
      state.ref.set(pair.right.low, current.right.high);
    }
    if (current.right.low !== null) {
      pair.right.low = current.right.low;
    }
    if (pair.left.empty()) {
      pair.left = current.left.copy();
    } else if (pair.left.low !== null) {
      state.ref.set(pair.left.low, current.left.high);
    }
    pair.left.low = current.left.low;
  }

  if (!(pair.left.empty() && pair.right.empty())) {
    stack.push(pair);
  }
  return true;
}

function removeBackEdges(state: PlanarityState, edge: EdgeKey): void {
  const parent = edgeSource(edge);
  const { stack, lowpoints } = state;
  const parentHeight = state.height[parent] as number;

  while (
    stack.length > 0 &&
    (topOfStack(stack) as ConflictPair).lowest(lowpoints) === parentHeight
  ) {
    const pair = stack.pop() as ConflictPair;
    if (pair.left.low !== null) {
      state.side.set(pair.left.low, -1);
    }
  }

  if (stack.length > 0) {
    const pair = stack.pop() as ConflictPair;
    while (pair.left.high !== null && edgeTarget(pair.left.high) === parent) {
      pair.left.high = getReference(state, pair.left.high);
    }
    if (pair.left.high === null && pair.left.low !== null) {
      state.ref.set(pair.left.low, pair.right.low);
      state.side.set(pair.left.low, -1);
      pair.left.low = null;
    }
    while (pair.right.high !== null && edgeTarget(pair.right.high) === parent) {
      pair.right.high = getReference(state, pair.right.high);
    }
    if (pair.right.high === null && pair.right.low !== null) {
      state.ref.set(pair.right.low, pair.left.low);
      state.side.set(pair.right.low, -1);
      pair.right.low = null;
    }
    stack.push(pair);
  }

  if ((lowpoints.get(edge) as number) < parentHeight) {
    const top = topOfStack(stack);
    const left = top?.left.high ?? null;
    const right = top?.right.high ?? null;
    if (
      left !== null &&
      (right === null ||
        (lowpoints.get(left) as number) > (lowpoints.get(right) as number))
    ) {
      state.ref.set(edge, left);
    } else {
      state.ref.set(edge, right);
    }
  }
}

function processTestingEdge(
  state: PlanarityState,
  vertex: number,
  edge: EdgeKey,
): boolean {
  if ((state.lowpoints.get(edge) as number) >= (state.height[vertex] as number)) {
    return true;
  }
  const ordered = state.ordered[vertex] as number[];
  if (edgeTarget(edge) === (ordered[0] as number)) {
    const parent = state.parentEdge[vertex];
    if (parent !== null) {
      state.lowpointEdge.set(parent, state.lowpointEdge.get(edge) as EdgeKey);
    }
    return true;
  }
  const parent = state.parentEdge[vertex];
  return parent === null || addConstraints(state, edge, parent);
}

function testDepthFirst(state: PlanarityState, root: number): boolean {
  const stack: DfsFrame[] = [{ vertex: root, index: 0, pending: null }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1] as DfsFrame;
    const ordered = state.ordered[frame.vertex] as number[];
    if (frame.index >= ordered.length) {
      const parent = state.parentEdge[frame.vertex];
      if (parent !== null) {
        removeBackEdges(state, parent);
      }
      stack.pop();
      const parentFrame = stack[stack.length - 1];
      if (parentFrame !== undefined && parentFrame.pending !== null) {
        const pending = parentFrame.pending;
        parentFrame.pending = null;
        if (!processTestingEdge(state, parentFrame.vertex, pending)) {
          return false;
        }
      }
      continue;
    }

    const next = ordered[frame.index] as number;
    frame.index++;
    const edge = edgeKey(frame.vertex, next);
    state.stackBottom.set(edge, topOfStack(state.stack));
    if (edge === state.parentEdge[next]) {
      frame.pending = edge;
      stack.push({ vertex: next, index: 0, pending: null });
      continue;
    }
    state.lowpointEdge.set(edge, edge);
    state.stack.push(new ConflictPair(new Interval(), new Interval(edge, edge)));
    if (!processTestingEdge(state, frame.vertex, edge)) {
      return false;
    }
  }
  return true;
}

function resolveSign(state: PlanarityState, edge: EdgeKey): number {
  const traversal: EdgeKey[] = [edge];
  const oldReference = new Map<EdgeKey, EdgeKey | null>();
  while (traversal.length > 0) {
    const current = traversal.pop() as EdgeKey;
    const reference = getReference(state, current);
    if (reference !== null) {
      traversal.push(current);
      traversal.push(reference);
      oldReference.set(current, reference);
      state.ref.set(current, null);
    } else {
      const old = oldReference.get(current) ?? null;
      const factor = old === null ? 1 : (state.side.get(old) ?? 1);
      state.side.set(current, (state.side.get(current) ?? 1) * factor);
    }
  }
  return state.side.get(edge) ?? 1;
}

function embedDepthFirst(
  state: PlanarityState,
  root: number,
  rotation: RotationBuilder,
): void {
  const stack: DfsFrame[] = [{ vertex: root, index: 0, pending: null }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1] as DfsFrame;
    const ordered = state.ordered[frame.vertex] as number[];
    if (frame.index >= ordered.length) {
      stack.pop();
      continue;
    }
    const next = ordered[frame.index] as number;
    frame.index++;
    const edge = edgeKey(frame.vertex, next);
    if (edge === state.parentEdge[next]) {
      rotation.addFirst(next, frame.vertex);
      state.leftReference[frame.vertex] = next;
      state.rightReference[frame.vertex] = next;
      stack.push({ vertex: next, index: 0, pending: null });
    } else if ((state.side.get(edge) ?? 1) === 1) {
      rotation.insertBefore(
        next,
        state.rightReference[next] as number,
        frame.vertex,
      );
    } else {
      rotation.insertAfter(
        next,
        state.leftReference[next] as number,
        frame.vertex,
      );
      state.leftReference[next] = frame.vertex;
    }
  }
}

/** Runs the left-right planarity test and returns a rotation system, or null. */
function runPlanarity(
  vertexCount: number,
  edges: ReadonlyArray<readonly [number, number]>,
): number[][] | null {
  if (vertexCount > 2 && edges.length > 3 * vertexCount - 6) {
    return null;
  }
  const adjacency: number[][] = Array.from({ length: vertexCount }, () => []);
  for (const [from, to] of edges) {
    if (from === to) {
      continue;
    }
    (adjacency[from] as number[]).push(to);
    (adjacency[to] as number[]).push(from);
  }

  const state: PlanarityState = {
    vertexCount,
    adjacency,
    height: new Array<number | null>(vertexCount).fill(null),
    lowpoints: new Map(),
    lowpoints2: new Map(),
    nestingDepth: new Map(),
    parentEdge: new Array<EdgeKey | null>(vertexCount).fill(null),
    outgoing: Array.from({ length: vertexCount }, () => []),
    oriented: new Set(),
    roots: [],
    ordered: Array.from({ length: vertexCount }, () => []),
    stack: [],
    stackBottom: new Map(),
    lowpointEdge: new Map(),
    ref: new Map(),
    side: new Map(),
    leftReference: new Array<number | null>(vertexCount).fill(null),
    rightReference: new Array<number | null>(vertexCount).fill(null),
  };

  for (let vertex = 0; vertex < vertexCount; vertex++) {
    if (state.height[vertex] === null) {
      state.height[vertex] = 0;
      state.roots.push(vertex);
      orientDepthFirst(state, vertex);
    }
  }

  for (let vertex = 0; vertex < vertexCount; vertex++) {
    state.ordered[vertex] = (state.outgoing[vertex] as number[]).slice().sort(
      (left, right) =>
        (state.nestingDepth.get(edgeKey(vertex, left)) as number) -
        (state.nestingDepth.get(edgeKey(vertex, right)) as number),
    );
  }

  for (const root of state.roots) {
    if (!testDepthFirst(state, root)) {
      return null;
    }
  }

  for (const edge of state.oriented) {
    const depth = state.nestingDepth.get(edge) as number;
    state.nestingDepth.set(edge, resolveSign(state, edge) * depth);
  }

  for (let vertex = 0; vertex < vertexCount; vertex++) {
    state.ordered[vertex] = (state.outgoing[vertex] as number[]).slice().sort(
      (left, right) =>
        (state.nestingDepth.get(edgeKey(vertex, left)) as number) -
        (state.nestingDepth.get(edgeKey(vertex, right)) as number),
    );
  }

  const rotation = new RotationBuilder(vertexCount);
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    let previous: number | null = null;
    for (const neighbour of state.ordered[vertex] as number[]) {
      if (previous === null) {
        rotation.addFirst(vertex, neighbour);
      } else {
        rotation.insertBefore(vertex, previous, neighbour);
      }
      previous = neighbour;
    }
  }
  for (const root of state.roots) {
    embedDepthFirst(state, root, rotation);
  }
  return rotation.orders();
}

const OBSTRUCTION_EDGE_LIMIT = 500;

/**
 * Tests planarity with the left-right algorithm of Brandes: O((V + E) log V)
 * (the log factor is the nesting-depth sort) after rejecting
 * simple graphs with E > 3V − 6. The graph is treated as undirected;
 * self-loops and parallel edges are ignored. A planar result carries the
 * rotation system as a `PlanarGraph`; a non-planar result carries a minimal
 * Kuratowski subdivision (found by greedy edge deletion) when the simple graph
 * has at most 500 edges.
 */
export function testPlanarity(graph: Graph): PlanarityResult {
  const vertices = [...graph.vertices()];
  const index = new Map<string | number, number>();
  for (let position = 0; position < vertices.length; position++) {
    index.set(vertices[position] as string | number, position);
  }

  const pairs: Array<[number, number]> = [];
  const originals = new Map<string, Edge>();
  const seen = new Set<string>();
  for (const edge of graph.edges()) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined || from === to) {
      continue;
    }
    const lo = from < to ? from : to;
    const hi = from < to ? to : from;
    const key = edgeKey(lo, hi);
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    pairs.push([lo, hi]);
    originals.set(key, edge);
  }

  const rotation = runPlanarity(vertices.length, pairs);
  if (rotation === null) {
    const obstruction =
      pairs.length <= OBSTRUCTION_EDGE_LIMIT
        ? extractObstruction(vertices.length, pairs, originals)
        : undefined;
    return obstruction === undefined
      ? { planar: false }
      : { planar: false, obstruction };
  }

  const embedding = PlanarGraph.fromRotationSystem(vertices.length, rotation);
  return { planar: true, embedding };
}

function isPlanarSimple(
  vertexCount: number,
  edges: ReadonlyArray<readonly [number, number]>,
): boolean {
  return runPlanarity(vertexCount, edges) !== null;
}

function extractObstruction(
  vertexCount: number,
  pairs: ReadonlyArray<readonly [number, number]>,
  originals: Map<string, Edge>,
): Edge[] | undefined {
  const remaining: Array<[number, number]> = pairs.map(([a, b]) => [a, b]);
  for (const pair of pairs) {
    const at = remaining.findIndex(
      (candidate) => candidate[0] === pair[0] && candidate[1] === pair[1],
    );
    if (at < 0) {
      continue;
    }
    const [removed] = remaining.splice(at, 1);
    if (!isPlanarSimple(vertexCount, remaining)) {
      continue;
    }
    remaining.splice(at, 0, removed as [number, number]);
  }
  if (remaining.length === 0) {
    return undefined;
  }
  const result: Edge[] = [];
  for (const pair of remaining) {
    const edge = originals.get(edgeKey(pair[0], pair[1]));
    if (edge !== undefined) {
      result.push(edge);
    }
  }
  return result;
}
