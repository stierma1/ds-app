import type {
  BowTieCategory,
  BowTieResult,
  HitsOptions,
  HitsPage,
  HitsResult,
  PageId,
  PageRankOptions,
  PageRankResult,
  RankedPage,
} from "./types.ts";

/**
 * Minimal view of a {@link WebGraph} needed by the streaming algorithms.
 * All indices are dense internal page numbers in `[0, order)`.
 */
export interface WebGraphAlgorithmView {
  readonly pageCount: number;
  pageAt(index: number): PageId | undefined;
  indexOf(page: PageId): number | undefined;
  outDegreeAt(index: number): number;
  successorIndicesAt(index: number): IterableIterator<number>;
  forEachSuccessorIndex(
    index: number,
    visit: (target: number) => void,
  ): void;
}

/** Strongly connected components and condensation data of a web graph. */
export interface Condensation {
  readonly n: number;
  readonly componentOf: Int32Array;
  readonly components: number[][];
  readonly componentAdjacency: number[][];
  readonly componentReverse: number[][];
  readonly preorder: Int32Array;
  readonly postorder: Int32Array;
  readonly rank: Int32Array;
  readonly componentCount: number;
}

/**
 * Iterative Tarjan SCC directly over the compressed successor iterators.
 *
 * Performance: O(n + m) time and O(n + m) space. No recursion, so a million-page chain cannot
 * overflow the JavaScript call stack. Components are produced sink-first by Tarjan's algorithm;
 * continuation components therefore have a strictly smaller id than every component with an edge
 * into them, which yields a topological rank in O(1) per component without a separate Kahn pass.
 */
export function buildCondensation(graph: WebGraphAlgorithmView): Condensation {
  const n = graph.pageCount;
  const discovery = new Int32Array(n);
  discovery.fill(-1);
  const low = new Int32Array(n);
  const componentOf = new Int32Array(n);
  componentOf.fill(-1);
  const onStack = new Uint8Array(n);
  const stack: number[] = [];
  const components: number[][] = [];
  const frames: Array<{ vertex: number; iterator: Iterator<number> }> = [];
  let timer = 0;

  for (let root = 0; root < n; root++) {
    if (discovery[root] !== -1) {
      continue;
    }
    discovery[root] = timer;
    low[root] = timer;
    timer++;
    stack.push(root);
    onStack[root] = 1;
    frames.push({
      vertex: root,
      iterator: graph.successorIndicesAt(root),
    });
    while (frames.length > 0) {
      const frame = frames[frames.length - 1] as {
        vertex: number;
        iterator: Iterator<number>;
      };
      const next = frame.iterator.next();
      if (!next.done) {
        const target = next.value;
        if (discovery[target] === -1) {
          discovery[target] = timer;
          low[target] = timer;
          timer++;
          stack.push(target);
          onStack[target] = 1;
          frames.push({
            vertex: target,
            iterator: graph.successorIndicesAt(target),
          });
        } else if (onStack[target] === 1 && discovery[target] < low[frame.vertex]) {
          low[frame.vertex] = discovery[target];
        }
        continue;
      }
      frames.pop();
      const vertex = frame.vertex;
      if (frames.length > 0) {
        const parent = (frames[frames.length - 1] as { vertex: number }).vertex;
        if (low[vertex] < low[parent]) {
          low[parent] = low[vertex];
        }
      }
      if (low[vertex] === discovery[vertex]) {
        const component: number[] = [];
        const id = components.length;
        while (true) {
          const member = stack.pop() as number;
          onStack[member] = 0;
          componentOf[member] = id;
          component.push(member);
          if (member === vertex) {
            break;
          }
        }
        components.push(component);
      }
    }
  }

  const componentCount = components.length;
  const componentAdjacency: number[][] = [];
  const componentReverse: number[][] = [];
  for (let id = 0; id < componentCount; id++) {
    componentAdjacency.push([]);
    componentReverse.push([]);
  }
  for (let source = 0; source < n; source++) {
    const fromComponent = componentOf[source] as number;
    graph.forEachSuccessorIndex(source, (target) => {
      const toComponent = componentOf[target] as number;
      if (fromComponent !== toComponent) {
        (componentAdjacency[fromComponent] as number[]).push(toComponent);
        (componentReverse[toComponent] as number[]).push(fromComponent);
      }
    });
  }

  // Tarjan pops sinks first: an edge cu -> cv implies id(cu) > id(cv). Reverse the ids so the
  // rank increases along every condensation edge.
  const rank = new Int32Array(componentCount);
  for (let id = 0; id < componentCount; id++) {
    rank[id] = componentCount - 1 - id;
  }

  // DFS intervals on the condensation DAG answer ancestor/descendant tests in O(1).
  const preorder = new Int32Array(componentCount);
  preorder.fill(-1);
  const postorder = new Int32Array(componentCount);
  postorder.fill(-1);
  let clock = 0;
  const dfsFrames: Array<{ vertex: number; next: number }> = [];
  for (let root = 0; root < componentCount; root++) {
    if (preorder[root] !== -1) {
      continue;
    }
    preorder[root] = clock++;
    dfsFrames.push({ vertex: root, next: 0 });
    while (dfsFrames.length > 0) {
      const frame = dfsFrames[dfsFrames.length - 1] as {
        vertex: number;
        next: number;
      };
      const edges = componentAdjacency[frame.vertex] as number[];
      if (frame.next < edges.length) {
        const target = edges[frame.next++] as number;
        if (preorder[target] === -1) {
          preorder[target] = clock++;
          dfsFrames.push({ vertex: target, next: 0 });
        }
        continue;
      }
      postorder[frame.vertex] = clock++;
      dfsFrames.pop();
    }
  }

  return {
    n,
    componentOf,
    components,
    componentAdjacency,
    componentReverse,
    preorder,
    postorder,
    rank,
    componentCount,
  };
}

/**
 * Reachability oracle over the condensation DAG.
 *
 * Performance:
 * - Same SCC: O(1).
 * - Condensation-DAG DFS ancestor/descendant pair or reverse topological pair: O(1).
 * - Remaining pairs: BFS bounded to components whose topological rank lies between the endpoints;
 *   worst O(C + E_c), usually far smaller. The visited array is reused across queries, so a query
 *   does not allocate O(C) memory.
 */
export class ReachabilityIndex {
  readonly condensation: Condensation;
  private readonly mark: Int32Array;
  private stamp = 0;

  constructor(condensation: Condensation) {
    this.condensation = condensation;
    this.mark = new Int32Array(condensation.componentCount);
  }

  reachable(source: number, target: number): boolean {
    const c = this.condensation;
    if (source === target) {
      return true;
    }
    const from = c.componentOf[source] as number;
    const to = c.componentOf[target] as number;
    if (from === to) {
      return true;
    }
    if (c.rank[from]! >= c.rank[to]!) {
      return false;
    }
    const preFrom = c.preorder[from]!;
    const postFrom = c.postorder[from]!;
    const preTo = c.preorder[to]!;
    const postTo = c.postorder[to]!;
    if (preFrom <= preTo && postTo <= postFrom) {
      return true;
    }
    if (preTo <= preFrom && postFrom <= postTo) {
      return false;
    }

    this.stamp = (this.stamp + 1) | 0;
    if (this.stamp <= 0) {
      this.mark.fill(0);
      this.stamp = 1;
    }
    const stamp = this.stamp;
    const limit = c.rank[to]!;
    const queue: number[] = [from];
    this.mark[from] = stamp;
    for (let head = 0; head < queue.length; head++) {
      const current = queue[head] as number;
      const neighbors = c.componentAdjacency[current] as number[];
      for (let index = 0; index < neighbors.length; index++) {
        const next = neighbors[index] as number;
        if (c.rank[next]! > limit) {
          continue;
        }
        if (next === to) {
          return true;
        }
        if (this.mark[next] !== stamp) {
          this.mark[next] = stamp;
          queue.push(next);
        }
      }
    }
    return false;
  }
}

/** Directed BFS in dense internal indices; returns visited pages in BFS order. */
export function bfsPages(
  graph: WebGraphAlgorithmView,
  start: number,
): PageId[] {
  const visited = new Uint8Array(graph.pageCount);
  const queue: number[] = [start];
  visited[start] = 1;
  const result: PageId[] = [];
  const push = (target: number): void => {
    if (visited[target] === 0) {
      visited[target] = 1;
      queue.push(target);
    }
  };
  for (let head = 0; head < queue.length; head++) {
    const vertex = queue[head] as number;
    result.push(graph.pageAt(vertex) as PageId);
    graph.forEachSuccessorIndex(vertex, push);
  }
  return result;
}

/** Directed preorder DFS in dense internal indices; iterative, ascending neighbor order. */
export function dfsPages(
  graph: WebGraphAlgorithmView,
  start: number,
): PageId[] {
  const visited = new Uint8Array(graph.pageCount);
  const stack: number[] = [start];
  visited[start] = 1;
  const result: PageId[] = [];
  while (stack.length > 0) {
    const vertex = stack.pop() as number;
    result.push(graph.pageAt(vertex) as PageId);
    let neighbors: number[];
    if (typeof graph.successorIndicesAt === "function") {
      neighbors = [...graph.successorIndicesAt(vertex)];
    } else {
      neighbors = [];
      graph.forEachSuccessorIndex(vertex, (target) => neighbors.push(target));
    }
    for (let index = neighbors.length - 1; index >= 0; index--) {
      const next = neighbors[index] as number;
      if (visited[next] === 0) {
        visited[next] = 1;
        stack.push(next);
      }
    }
  }
  return result;
}

function assertTolerance(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new RangeError(`${name} must be a non-negative finite number`);
  }
  return value;
}

function assertIterations(value: unknown): number {
  if (!Number.isInteger(value) || (value as number) < 1) {
    throw new RangeError("maxIterations must be a positive integer");
  }
  return value as number;
}

function isPageRankResult(value: unknown): value is PageRankResult {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as PageRankResult).rankOf === "function" &&
    (value as PageRankResult).ranks instanceof Float64Array
  );
}

function normalizeVector(vector: Float64Array, n: number): void {
  let sum = 0;
  for (let index = 0; index < n; index++) {
    const value = vector[index] as number;
    if (!Number.isFinite(value) || value < 0) {
      throw new RangeError("warmStart ranks must be finite and non-negative");
    }
    sum += value;
  }
  if (sum <= 0) {
    throw new RangeError("warmStart ranks must have a positive sum");
  }
  for (let index = 0; index < n; index++) {
    vector[index] = (vector[index] as number) / sum;
  }
}

function buildPageRankResult(
  graph: WebGraphAlgorithmView,
  ranks: Float64Array,
  iterations: number,
  converged: boolean,
  residual: number,
): PageRankResult {
  const n = graph.pageCount;
  const orderedIndices = new Array<number>(n);
  for (let index = 0; index < n; index++) {
    orderedIndices[index] = index;
  }
  return {
    ranks,
    iterations,
    converged,
    residual,
    rankOf(page: PageId): number | undefined {
      const index = graph.indexOf(page);
      return index === undefined ? undefined : ranks[index];
    },
    top(k = 10): RankedPage[] {
      if (!Number.isInteger(k) || k < 0) {
        throw new RangeError("k must be a non-negative integer");
      }
      const count = Math.min(k, n);
      orderedIndices.sort(
        (left, right) =>
          (ranks[right] as number) - (ranks[left] as number) || left - right,
      );
      const result: RankedPage[] = [];
      for (let index = 0; index < count; index++) {
        const dense = orderedIndices[index] as number;
        result.push({
          page: graph.pageAt(dense) as PageId,
          rank: ranks[dense] as number,
        });
      }
      return result;
    },
  };
}

/**
 * PageRank by power iteration over streaming compressed adjacency.
 *
 * Performance: each iteration is O(n + m) time (one pass for dangling mass, one streaming pass
 * over successors) and O(n) memory for two dense vectors. Cold start typically needs 50-100
 * iterations to 1e-9; a warm start from a previous solve needs far fewer after small updates.
 * The graph's delta links are included transparently, without a rebuild.
 */
export function computePageRank(
  graph: WebGraphAlgorithmView,
  options: PageRankOptions = {},
): PageRankResult {
  if (
    options === null ||
    typeof options !== "object" ||
    Array.isArray(options)
  ) {
    throw new TypeError("pageRank options must be an object");
  }
  const damping = options.damping ?? 0.85;
  if (
    typeof damping !== "number" ||
    !Number.isFinite(damping) ||
    damping < 0 ||
    damping >= 1
  ) {
    throw new RangeError("damping must be a finite number in [0, 1)");
  }
  const tolerance = assertTolerance(options.tolerance ?? 1e-9, "tolerance");
  const maxIterations = assertIterations(options.maxIterations ?? 100);
  const n = graph.pageCount;
  if (n === 0) {
    return buildPageRankResult(graph, new Float64Array(0), 0, true, 0);
  }

  let ranks: Float64Array;
  if (options.warmStart === undefined) {
    ranks = new Float64Array(n);
    ranks.fill(1 / n);
  } else {
    const warm = options.warmStart;
    ranks = new Float64Array(n);
    if (isPageRankResult(warm)) {
      if (warm.ranks.length !== n) {
        throw new RangeError("warmStart length does not match the page count");
      }
      for (let index = 0; index < n; index++) {
        ranks[index] = warm.ranks[index] as number;
      }
    } else if (warm instanceof Map) {
      for (const [page, rank] of warm) {
        const index = graph.indexOf(page);
        if (index === undefined) {
          throw new RangeError("warmStart contains an unknown page");
        }
        ranks[index] = rank;
      }
    } else if (
      warm !== null &&
      typeof warm === "object" &&
      typeof (warm as ArrayLike<number>).length === "number"
    ) {
      if ((warm as ArrayLike<number>).length !== n) {
        throw new RangeError("warmStart length does not match the page count");
      }
      for (let index = 0; index < n; index++) {
        ranks[index] = (warm as ArrayLike<number>)[index] as number;
      }
    } else {
      throw new TypeError("warmStart must be a PageRankResult, array, or Map");
    }
    normalizeVector(ranks, n);
  }

  let next: Float64Array = new Float64Array(n);
  let iterations = 0;
  let converged = false;
  let residual = Number.POSITIVE_INFINITY;
  let contribution = 0;
  const accumulate = (target: number): void => {
    next[target] = (next[target] as number) + contribution;
  };

  while (iterations < maxIterations) {
    let dangling = 0;
    for (let vertex = 0; vertex < n; vertex++) {
      if (graph.outDegreeAt(vertex) === 0) {
        dangling += ranks[vertex] as number;
      }
    }
    const base = (1 - damping) / n + (damping * dangling) / n;
    next.fill(base);
    for (let vertex = 0; vertex < n; vertex++) {
      const degree = graph.outDegreeAt(vertex);
      if (degree === 0) {
        continue;
      }
      contribution = (damping * (ranks[vertex] as number)) / degree;
      graph.forEachSuccessorIndex(vertex, accumulate);
    }
    residual = 0;
    for (let vertex = 0; vertex < n; vertex++) {
      residual += Math.abs((next[vertex] as number) - (ranks[vertex] as number));
    }
    const scratch = ranks;
    ranks = next;
    next = scratch;
    iterations++;
    if (residual <= tolerance) {
      converged = true;
      break;
    }
  }
  return buildPageRankResult(
    graph,
    ranks,
    iterations,
    converged,
    residual,
  );
}

/**
 * HITS hub/authority iteration. Edges are streamed from the graph into local dense arrays for the
 * active subgraph (all pages by default, or seeds plus their in/out neighbors).
 *
 * Performance: O(s + m_s) per iteration, where `s` is the active page count and `m_s` the active
 * subgraph edges; memory is O(n) for the returned dense score vectors plus O(s + m_s) for the
 * local subgraph. Warm starts reuse previous scores.
 */
export function computeHits(
  graph: WebGraphAlgorithmView,
  options: HitsOptions = {},
): HitsResult {
  if (
    options === null ||
    typeof options !== "object" ||
    Array.isArray(options)
  ) {
    throw new TypeError("hits options must be an object");
  }
  const tolerance = assertTolerance(options.tolerance ?? 1e-9, "tolerance");
  const maxIterations = assertIterations(options.maxIterations ?? 100);
  const n = graph.pageCount;

  let activeList: number[];
  if (options.seeds === undefined) {
    activeList = new Array<number>(n);
    for (let index = 0; index < n; index++) {
      activeList[index] = index;
    }
  } else {
    if (
      options.seeds === null ||
      typeof (options.seeds as { [Symbol.iterator]?: unknown })[
        Symbol.iterator
      ] !== "function"
    ) {
      throw new TypeError("seeds must be an iterable of page IDs");
    }
    const seedSet = new Set<number>();
    for (const page of options.seeds) {
      const index = graph.indexOf(page);
      if (index === undefined) {
        throw new RangeError("seeds contain an unknown page");
      }
      seedSet.add(index);
    }
    const selected = new Set<number>(seedSet);
    if (options.expand !== false) {
      for (const seed of seedSet) {
        graph.forEachSuccessorIndex(seed, (target) => selected.add(target));
      }
      for (let source = 0; source < n; source++) {
        graph.forEachSuccessorIndex(source, (target) => {
          if (seedSet.has(target)) {
            selected.add(source);
          }
        });
      }
    }
    activeList = [...selected].sort((left, right) => left - right);
  }
  const activeCount = activeList.length;
  const localIndex = new Int32Array(n);
  localIndex.fill(-1);
  for (let local = 0; local < activeCount; local++) {
    localIndex[activeList[local] as number] = local;
  }
  const localOut: number[][] = [];
  for (let local = 0; local < activeCount; local++) {
    const row: number[] = [];
    graph.forEachSuccessorIndex(activeList[local] as number, (target) => {
      const neighbor = localIndex[target] as number;
      if (neighbor >= 0) {
        row.push(neighbor);
      }
    });
    localOut.push(row);
  }

  const authorities = new Float64Array(activeCount);
  const hubs = new Float64Array(activeCount);
  const nextAuthorities = new Float64Array(activeCount);
  const nextHubs = new Float64Array(activeCount);
  if (options.warmStart !== undefined) {
    const warm = options.warmStart;
    if (
      warm === null ||
      typeof warm !== "object" ||
      !("authorities" in warm) ||
      !("hubs" in warm)
    ) {
      throw new TypeError("warmStart must provide authorities and hubs");
    }
    const warmAuthorities = warm.authorities;
    const warmHubs = warm.hubs;
    if (
      warmAuthorities === null ||
      typeof warmAuthorities !== "object" ||
      warmHubs === null ||
      typeof warmHubs !== "object" ||
      warmAuthorities.length !== n ||
      warmHubs.length !== n
    ) {
      throw new RangeError("warmStart vectors must have length equal to the page count");
    }
    for (let local = 0; local < activeCount; local++) {
      const dense = activeList[local] as number;
      const authority = warmAuthorities[dense] as number;
      const hub = warmHubs[dense] as number;
      if (
        !Number.isFinite(authority) ||
        authority < 0 ||
        !Number.isFinite(hub) ||
        hub < 0
      ) {
        throw new RangeError("warmStart scores must be finite and non-negative");
      }
      authorities[local] = authority;
      hubs[local] = hub;
    }
    normalizeL2(authorities);
    normalizeL2(hubs);
    if (normL2(hubs) === 0) {
      hubs.fill(1 / Math.sqrt(activeCount));
    }
  } else {
    hubs.fill(activeCount === 0 ? 0 : 1 / Math.sqrt(activeCount));
  }

  let iterations = 0;
  let converged = activeCount === 0;
  let residual = activeCount === 0 ? 0 : Number.POSITIVE_INFINITY;
  while (activeCount > 0 && iterations < maxIterations) {
    nextAuthorities.fill(0);
    for (let source = 0; source < activeCount; source++) {
      const hub = hubs[source] as number;
      if (hub === 0) {
        continue;
      }
      const row = localOut[source] as number[];
      for (let index = 0; index < row.length; index++) {
        const target = row[index] as number;
        nextAuthorities[target] = (nextAuthorities[target] as number) + hub;
      }
    }
    normalizeL2(nextAuthorities);

    nextHubs.fill(0);
    for (let source = 0; source < activeCount; source++) {
      const row = localOut[source] as number[];
      let sum = 0;
      for (let index = 0; index < row.length; index++) {
        sum += nextAuthorities[row[index] as number] as number;
      }
      nextHubs[source] = sum;
    }
    normalizeL2(nextHubs);

    residual = 0;
    for (let local = 0; local < activeCount; local++) {
      residual +=
        Math.abs((nextAuthorities[local] as number) - (authorities[local] as number)) +
        Math.abs((nextHubs[local] as number) - (hubs[local] as number));
    }
    authorities.set(nextAuthorities);
    hubs.set(nextHubs);
    iterations++;
    if (residual <= tolerance) {
      converged = true;
      break;
    }
  }

  const denseAuthorities = new Float64Array(n);
  const denseHubs = new Float64Array(n);
  for (let local = 0; local < activeCount; local++) {
    const dense = activeList[local] as number;
    denseAuthorities[dense] = authorities[local] as number;
    denseHubs[dense] = hubs[local] as number;
  }

  const buildTop = (vector: Float64Array) => (k = 10): HitsPage[] => {
    if (!Number.isInteger(k) || k < 0) {
      throw new RangeError("k must be a non-negative integer");
    }
    const order = activeList.slice();
    order.sort(
      (left, right) =>
        (vector[right] as number) - (vector[left] as number) || left - right,
    );
    const count = Math.min(k, order.length);
    const result: HitsPage[] = [];
    for (let index = 0; index < count; index++) {
      const dense = order[index] as number;
      result.push({
        page: graph.pageAt(dense) as PageId,
        score: vector[dense] as number,
      });
    }
    return result;
  };

  return {
    authorities: denseAuthorities,
    hubs: denseHubs,
    iterations,
    converged,
    residual,
    activeCount,
    authorityOf(page: PageId): number | undefined {
      const index = graph.indexOf(page);
      return index === undefined ? undefined : denseAuthorities[index];
    },
    hubOf(page: PageId): number | undefined {
      const index = graph.indexOf(page);
      return index === undefined ? undefined : denseHubs[index];
    },
    topAuthorities: buildTop(denseAuthorities),
    topHubs: buildTop(denseHubs),
  };
}

function normL2(vector: Float64Array): number {
  let sum = 0;
  for (let index = 0; index < vector.length; index++) {
    const value = vector[index] as number;
    sum += value * value;
  }
  return Math.sqrt(sum);
}

function normalizeL2(vector: Float64Array): void {
  const norm = normL2(vector);
  if (norm === 0) {
    return;
  }
  for (let index = 0; index < vector.length; index++) {
    vector[index] = (vector[index] as number) / norm;
  }
}

function reachFrom(
  adjacency: readonly number[][],
  starts: readonly number[],
  skip = -1,
): Uint8Array {
  const count = adjacency.length;
  const seen = new Uint8Array(count);
  const queue: number[] = [];
  for (const start of starts) {
    if (start !== skip && seen[start] === 0) {
      seen[start] = 1;
      queue.push(start);
    }
  }
  for (let head = 0; head < queue.length; head++) {
    const current = queue[head] as number;
    const neighbors = adjacency[current] as number[];
    for (let index = 0; index < neighbors.length; index++) {
      const next = neighbors[index] as number;
      if (next === skip || seen[next] === 1) {
        continue;
      }
      seen[next] = 1;
      queue.push(next);
    }
  }
  return seen;
}

const CATEGORY_NAMES: readonly BowTieCategory[] = [
  "core",
  "in",
  "out",
  "tubes",
  "tendrils",
];

/**
 * Bow-tie decomposition over the SCC condensation.
 *
 * Performance: O(n + m) to build the condensation plus O(C + E_c) reachability passes over the
 * condensation DAG, where C is the SCC count and E_c the condensation edge count (at most m).
 */
export function bowTieFromCondensation(
  graph: WebGraphAlgorithmView,
  condensation: Condensation,
): BowTieResult {
  const { componentCount, componentAdjacency, componentReverse, components, componentOf } =
    condensation;
  const counts: Record<BowTieCategory, number> = {
    core: 0,
    in: 0,
    out: 0,
    tubes: 0,
    tendrils: 0,
  };
  const pagesByCategory: Record<BowTieCategory, PageId[]> = {
    core: [],
    in: [],
    out: [],
    tubes: [],
    tendrils: [],
  };
  const map = new Map<PageId, BowTieCategory>();
  if (componentCount === 0) {
    return {
      core: [],
      sccCount: 0,
      counts,
      categoryOf(page: PageId): BowTieCategory | undefined {
        return map.get(page);
      },
      pages(category: BowTieCategory): PageId[] {
        assertCategory(category);
        return pagesByCategory[category].slice();
      },
      toMap(): Map<PageId, BowTieCategory> {
        return new Map(map);
      },
    };
  }

  let coreComponent = 0;
  let coreSize = -1;
  for (let id = 0; id < componentCount; id++) {
    const size = (components[id] as number[]).length;
    if (size > coreSize) {
      coreSize = size;
      coreComponent = id;
    }
  }
  const fromCore = reachFrom(componentAdjacency, [coreComponent]);
  const toCore = reachFrom(componentReverse, [coreComponent]);
  const categories = new Int8Array(componentCount);
  categories.fill(-1);
  const inComponents: number[] = [];
  const outComponents: number[] = [];
  for (let id = 0; id < componentCount; id++) {
    if (id === coreComponent) {
      categories[id] = 0;
    } else if (toCore[id] === 1 && fromCore[id] === 0) {
      categories[id] = 1;
      inComponents.push(id);
    } else if (fromCore[id] === 1 && toCore[id] === 0) {
      categories[id] = 2;
      outComponents.push(id);
    }
  }
  const fromIn = reachFrom(componentAdjacency, inComponents, coreComponent);
  const toOut = reachFrom(componentReverse, outComponents, coreComponent);
  for (let id = 0; id < componentCount; id++) {
    if (categories[id] !== -1) {
      continue;
    }
    categories[id] = fromIn[id] === 1 && toOut[id] === 1 ? 3 : 4;
  }

  for (let dense = 0; dense < condensation.n; dense++) {
    const category = categories[componentOf[dense] as number] as number;
    const name = CATEGORY_NAMES[category] as BowTieCategory;
    const page = graph.pageAt(dense) as PageId;
    counts[name]++;
    (pagesByCategory[name] as PageId[]).push(page);
    map.set(page, name);
  }

  return {
    core: [...(components[coreComponent] as number[])]
      .sort((left, right) => left - right)
      .map((dense) => graph.pageAt(dense) as PageId),
    sccCount: componentCount,
    counts,
    categoryOf(page: PageId): BowTieCategory | undefined {
      return map.get(page);
    },
    pages(category: BowTieCategory): PageId[] {
      assertCategory(category);
      return pagesByCategory[category].slice();
    },
    toMap(): Map<PageId, BowTieCategory> {
      return new Map(map);
    },
  };
}

function assertCategory(value: unknown): asserts value is BowTieCategory {
  if (!CATEGORY_NAMES.includes(value as BowTieCategory)) {
    throw new TypeError(
      `category must be one of ${CATEGORY_NAMES.join(", ")}`,
    );
  }
}
