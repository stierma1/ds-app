import {
  assertInteger,
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { DynamicConnectivity } from "../../dynamic-graphs/index.ts";
import { AdjacencyList } from "../../graphs/index.ts";
import { EliasFanoSequence } from "../../succinct/index.ts";
import {
  bfsPages,
  bowTieFromCondensation,
  buildCondensation,
  computeHits,
  computePageRank,
  dfsPages,
  ReachabilityIndex,
  type Condensation,
  type WebGraphAlgorithmView,
} from "./algorithms.ts";
import { CrawlFrontier } from "./crawl.ts";
import type {
  BowTieResult,
  CrawlOptions,
  HitsOptions,
  HitsResult,
  PageId,
  PageRankOptions,
  PageRankResult,
  WebGraphDeserializeOptions,
  WebGraphEdgeInput,
  WebGraphOptions,
  WebGraphOrder,
} from "./types.ts";

const ORDERS: readonly WebGraphOrder[] = ["insertion", "url", "sorted"];
const EMPTY: readonly number[] = [];

/** O(1): validates an ordering name and narrows its type. */
export function assertWebGraphOrder(
  value: unknown,
): asserts value is WebGraphOrder {
  if (!ORDERS.includes(value as WebGraphOrder)) {
    throw new TypeError(`order must be one of ${ORDERS.join(", ")}`);
  }
}

/** O(1): page keys are non-empty strings or safe integer numbers. */
export function assertPageId(value: unknown, name = "page"): asserts value is PageId {
  if (typeof value === "string") {
    if (value.length === 0) {
      throw new TypeError(`${name} must not be an empty string`);
    }
    return;
  }
  if (typeof value === "number") {
    if (!Number.isSafeInteger(value)) {
      throw new TypeError(`${name} must be a safe integer or non-empty string`);
    }
    return;
  }
  throw new TypeError(`${name} must be a string or safe integer`);
}

interface ResolvedOptions {
  readonly order: WebGraphOrder;
  readonly autoMerge: boolean;
  readonly deltaLimit: number;
}

function resolveOptions(options: WebGraphOptions): ResolvedOptions {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("WebGraph options must be an object");
  }
  const order = options.order ?? "insertion";
  assertWebGraphOrder(order);
  const autoMerge = options.autoMerge ?? true;
  if (typeof autoMerge !== "boolean") {
    throw new TypeError("autoMerge must be a boolean");
  }
  const deltaLimit = options.deltaLimit ?? 4096;
  if (
    deltaLimit !== Number.POSITIVE_INFINITY &&
    (typeof deltaLimit !== "number" ||
      !Number.isInteger(deltaLimit) ||
      deltaLimit < 1)
  ) {
    throw new RangeError("deltaLimit must be a positive integer or Infinity");
  }
  if (options.pages !== undefined) {
    assertIterable(options.pages, "pages");
  }
  return { order, autoMerge, deltaLimit };
}

function assertIterable(value: unknown, name: string): void {
  if (
    value === null ||
    typeof value !== "object" ||
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== "function"
  ) {
    throw new TypeError(`${name} must be an iterable`);
  }
}

function compareStrings(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function compareUrls(left: PageId, right: PageId): number {
  const text = compareStrings(String(left), String(right));
  if (text !== 0) {
    return text;
  }
  if (typeof left === typeof right) {
    return 0;
  }
  return typeof left === "number" ? -1 : 1;
}

function compareSorted(left: PageId, right: PageId): number {
  if (typeof left === "number" && typeof right === "number") {
    return left - right;
  }
  if (typeof left === "number") {
    return -1;
  }
  if (typeof right === "number") {
    return 1;
  }
  return compareStrings(left as string, right as string);
}

function orderPages(pages: Iterable<PageId>, order: WebGraphOrder): PageId[] {
  const unique: PageId[] = [];
  const seen = new Set<PageId>();
  for (const page of pages) {
    assertPageId(page);
    if (!seen.has(page)) {
      seen.add(page);
      unique.push(page);
    }
  }
  if (order === "url") {
    unique.sort(compareUrls);
  } else if (order === "sorted") {
    unique.sort(compareSorted);
  }
  return unique;
}

function parseEdgeInput(
  entry: WebGraphEdgeInput,
  index: number,
): [PageId, PageId] {
  if (Array.isArray(entry)) {
    if (entry.length !== 2) {
      throw new TypeError(`edges[${index}] must be a [from, to] pair`);
    }
    assertPageId(entry[0], `edges[${index}][0]`);
    assertPageId(entry[1], `edges[${index}][1]`);
    return [entry[0] as PageId, entry[1] as PageId];
  }
  if (entry === null || typeof entry !== "object") {
    throw new TypeError(`edges[${index}] must be a pair or { from, to }`);
  }
  const value = entry as { from?: unknown; to?: unknown };
  assertPageId(value.from, `edges[${index}].from`);
  assertPageId(value.to, `edges[${index}].to`);
  return [value.from, value.to];
}

/**
 * Stateful dynamic web-graph solver.
 *
 * The solver maps external page keys (URL strings or numeric page IDs) to dense internal numbers
 * and keeps the authoritative graph in two layers:
 *
 * 1. **Compressed base.** One sorted successor list per page, encoded as a Part 26
 *    `EliasFanoSequence` over the dense page universe. Each list uses about
 *    `2 + log(n / deg)` bits per successor, so `bitsPerEdge()` reports the actual compressed
 *    footprint. Random membership is an O(log(n / deg)) `lowerBound`, and streaming a page's
 *    successors is O(deg).
 * 2. **Uncompressed delta.** Link insertions and deletions go into Part 3 directed
 *    `AdjacencyList` objects (`deltaSize()` entries). `flush()` folds them into a fresh compressed
 *    base in O(n + m + delta) time; when `autoMerge` is enabled the fold happens automatically at
 *    `deltaLimit` pending entries. Reads transparently merge base and delta.
 *
 * Derived state is cached lazily: the SCC condensation, topological-interval reachability oracle,
 * and latest PageRank/HITS results. Any link or page mutation invalidates those caches in O(1).
 * Connectivity under link changes is delegated to Part 29's `DynamicConnectivity` over the
 * underlying undirected graph, so the solver maintains that structure incrementally rather than
 * recomputing components.
 *
 * Performance summary of the solver (`n` pages, `m` links, `d` pending delta entries):
 *
 * | Operation | Cost |
 * |-----------|------|
 * | `addEdge` / `deleteEdge` | O(log(n/deg)) base probe expected + O(1) delta update + O(log n) connectivity update |
 * | `hasEdge` | O(log(n/deg)) expected |
 * | `successors` / successor streaming | O(deg + d_v) (delta rows are small) |
 * | `outDegree` | O(1) |
 * | `flush` | O(n + m + d), amortized rebuild |
 * | `bitsPerEdge` | O(1) |
 * | BFS / DFS | O(n + m) |
 * | SCC / condensation (cached) | O(n + m) first call, O(n) to copy pages afterwards |
 * | `reachable` | O(1) for SCC/interval/topological answers; bounded BFS O(C + E_c) worst case |
 * | PageRank | O(n + m) per iteration, O(n) space; warm starts reduce iterations |
 * | HITS | O(s + m_s) per iteration over the active subgraph, O(n) result vectors |
 * | `connected` / `componentSize` | O(log n) amortized / O(log n) via the dynamic forest |
 * | `validate` | O(n + m + d) |
 *
 * Container semantics: `size` is the page count, iteration yields pages in dense numbering order,
 * `toArray()` snapshots that order, and live page iterators fail fast on mutation. `serialize()`
 * writes the current logical graph (base plus pending delta) and rebuilds a compressed base on
 * `deserialize()`.
 */
export class WebGraph
  extends ContainerBase<PageId>
  implements WebGraphAlgorithmView
{
  /** Dense numbering policy selected at construction. */
  readonly order: WebGraphOrder;
  /** Whether delta updates merge automatically at `deltaLimit`. */
  readonly autoMerge: boolean;
  /** Pending delta entry threshold; may be `Infinity`. */
  readonly deltaLimit: number;

  private readonly _pages: PageId[] = [];
  private readonly _index = new Map<PageId, number>();
  private _baseSequences: Array<EliasFanoSequence | undefined> = [];
  private _baseEdges = 0;
  private _baseBits = 0;
  private _pendingAdds = new AdjacencyList<unknown, unknown>(true);
  private _pendingDeletes = new AdjacencyList<unknown, unknown>(true);
  private _edgeCount = 0;
  private _connectivity: DynamicConnectivity;
  private _condensationCache?: Condensation;
  private _reachabilityCache?: ReachabilityIndex;
  private _lastRanksCache?: PageRankResult;
  private _lastHitsCache?: HitsResult;

  constructor(options: WebGraphOptions = {}) {
    super();
    const resolved = resolveOptions(options);
    this.order = resolved.order;
    this.autoMerge = resolved.autoMerge;
    this.deltaLimit = resolved.deltaLimit;
    this._connectivity = new DynamicConnectivity();
    if (options.pages !== undefined) {
      for (const page of options.pages) {
        this.addPage(page);
      }
    }
  }

  /**
   * O(pages + edges log edges + shared-encoding build): constructs a graph from an edge iterable.
   * Duplicate links are collapsed into a simple directed graph. `order: "url"` sorts pages
   * lexicographically before numbering, which is what makes nearby pages have nearby dense IDs and
   * gives Elias-Fano its best gaps.
   */
  static fromEdgeList(
    edges: Iterable<WebGraphEdgeInput>,
    options: WebGraphOptions = {},
  ): WebGraph {
    const resolved = resolveOptions(options);
    assertIterable(edges, "edges");
    const encountered: PageId[] = [];
    if (options.pages !== undefined) {
      for (const page of options.pages) {
        assertPageId(page);
        encountered.push(page);
      }
    }
    const pairs: Array<[PageId, PageId]> = [];
    let edgeIndex = 0;
    for (const entry of edges) {
      const pair = parseEdgeInput(entry, edgeIndex++);
      pairs.push(pair);
      encountered.push(pair[0], pair[1]);
    }
    const pages = orderPages(encountered, resolved.order);
    return WebGraph.buildFromPages(pages, pairs, resolved);
  }

  private static buildFromPages(
    pages: PageId[],
    pairs: Array<[PageId, PageId]>,
    resolved: ResolvedOptions,
  ): WebGraph {
    const graph = new WebGraph({
      order: resolved.order,
      autoMerge: resolved.autoMerge,
      deltaLimit: resolved.deltaLimit,
      pages,
    });
    const n = graph._pages.length;
    const rows: Array<number[] | undefined> = new Array(n);
    for (const [fromPage, toPage] of pairs) {
      const from = graph._index.get(fromPage);
      const to = graph._index.get(toPage);
      if (from === undefined || to === undefined) {
        throw new TypeError("edge endpoint is not a listed page");
      }
      let row = rows[from];
      if (row === undefined) {
        row = [];
        rows[from] = row;
      }
      row.push(to);
    }
    const sequences: Array<EliasFanoSequence | undefined> = new Array(n);
    let baseEdges = 0;
    let baseBits = 0;
    for (let source = 0; source < n; source++) {
      const row = rows[source];
      if (row === undefined) {
        continue;
      }
      row.sort((left, right) => left - right);
      let write = 0;
      for (let read = 0; read < row.length; read++) {
        const value = row[read] as number;
        if (write === 0 || row[write - 1] !== value) {
          row[write++] = value;
        }
      }
      row.length = write;
      if (row.length === 0) {
        continue;
      }
      const sequence = EliasFanoSequence.fromSequence(row, n);
      sequences[source] = sequence;
      baseEdges += row.length;
      baseBits += sequence.bitSize;
      for (let index = 0; index < row.length; index++) {
        graph._connectivity.addEdge(source, row[index] as number);
      }
    }
    graph._baseSequences = sequences;
    graph._baseEdges = baseEdges;
    graph._baseBits = baseBits;
    graph._edgeCount = baseEdges;
    return graph;
  }

  /** O(1): number of pages in the graph (same as Container `size`). */
  get pageCount(): number {
    return this._pages.length;
  }

  /** O(1): number of logical links, including pending delta updates. */
  get edgeCount(): number {
    return this._edgeCount;
  }

  /** O(1): compressed base bits divided by compressed base links, or 0 when base is empty. */
  bitsPerEdge(): number {
    return this._baseEdges === 0 ? 0 : this._baseBits / this._baseEdges;
  }

  /** O(1): total bits used by the Elias-Fano base successor lists. */
  get baseBitSize(): number {
    return this._baseBits;
  }

  /** O(1): buffered delta entries (additions plus deletions). */
  get deltaSize(): number {
    return this._pendingAdds.size + this._pendingDeletes.size;
  }

  /** O(1): latest cached PageRank result, if any since the last mutation. */
  latestRanks(): PageRankResult | undefined {
    return this._lastRanksCache;
  }

  /** O(1): latest cached HITS result, if any since the last mutation. */
  latestHits(): HitsResult | undefined {
    return this._lastHitsCache;
  }

  /** O(1) expected: registers a page; returns false if it already exists. */
  addPage(page: PageId): boolean {
    assertPageId(page);
    if (this._index.has(page)) {
      return false;
    }
    const index = this._pages.length;
    this._pages.push(page);
    this._index.set(page, index);
    this._baseSequences.push(undefined);
    this._connectivity.addVertex(index);
    this._size = this._pages.length;
    this.invalidateDerived();
    this.touch();
    return true;
  }

  /** Alias for `addPage`, matching graph terminology. */
  addVertex(page: PageId): boolean {
    return this.addPage(page);
  }

  /** O(1) expected: whether a page exists. */
  hasPage(page: PageId): boolean {
    assertPageId(page);
    return this._index.has(page);
  }

  /** Alias for `hasPage`. */
  hasVertex(page: PageId): boolean {
    return this.hasPage(page);
  }

  /** O(1) expected: dense internal number for a page, or undefined. */
  indexOf(page: PageId): number | undefined {
    assertPageId(page);
    return this._index.get(page);
  }

  /** O(1): page at a dense internal number, or undefined outside [0, pageCount). */
  pageAt(index: number): PageId | undefined {
    assertInteger(index, "index");
    return index < 0 || index >= this._pages.length
      ? undefined
      : this._pages[index];
  }

  /**
   * O(log(n/deg)) expected: whether link `from -> to` exists. Missing pages return false without
   * creating them. Checks pending deletions/additions before probing the compressed base.
   */
  hasEdge(fromPage: PageId, toPage: PageId): boolean {
    assertPageId(fromPage, "from");
    assertPageId(toPage, "to");
    const from = this._index.get(fromPage);
    const to = this._index.get(toPage);
    if (from === undefined || to === undefined) {
      return false;
    }
    const base = this.baseHasEdge(from, to);
    if (base) {
      return !(
        this._pendingDeletes.hasVertex(from) &&
        this._pendingDeletes.hasEdge(from, to)
      );
    }
    return (
      this._pendingAdds.hasVertex(from) && this._pendingAdds.hasEdge(from, to)
    );
  }

  /**
   * O(log(n/deg)) expected + O(1) delta write + O(log n) dynamic connectivity update: inserts a
   * link, creating missing endpoints. Returns false when the link already existed. May trigger a
   * `flush()` when the delta threshold is reached.
   */
  addEdge(fromPage: PageId, toPage: PageId): boolean {
    assertPageId(fromPage, "from");
    assertPageId(toPage, "to");
    const from = this.ensurePage(fromPage);
    const to = this.ensurePage(toPage);
    if (this.baseHasEdge(from, to)) {
      if (
        this._pendingDeletes.hasVertex(from) &&
        this._pendingDeletes.hasEdge(from, to)
      ) {
        this._pendingDeletes.removeEdge(from, to);
        this._edgeCount++;
        this._connectivity.addEdge(from, to);
        this.invalidateDerived();
        this.touch();
        this.maybeAutoMerge();
        return true;
      }
      return false;
    }
    if (
      this._pendingAdds.hasVertex(from) &&
      this._pendingAdds.hasEdge(from, to)
    ) {
      return false;
    }
    this._pendingAdds.addEdge(from, to);
    this._edgeCount++;
    this._connectivity.addEdge(from, to);
    this.invalidateDerived();
    this.touch();
    this.maybeAutoMerge();
    return true;
  }

  /**
   * O(log(n/deg)) expected + O(1) delta write + O(log n) dynamic connectivity update: removes a
   * link. Returns false when it was absent.
   */
  deleteEdge(fromPage: PageId, toPage: PageId): boolean {
    assertPageId(fromPage, "from");
    assertPageId(toPage, "to");
    const from = this._index.get(fromPage);
    const to = this._index.get(toPage);
    if (from === undefined || to === undefined) {
      return false;
    }
    if (this.baseHasEdge(from, to)) {
      if (
        this._pendingDeletes.hasVertex(from) &&
        this._pendingDeletes.hasEdge(from, to)
      ) {
        return false;
      }
      this._pendingDeletes.addEdge(from, to);
      this._edgeCount--;
      this._connectivity.removeEdge(from, to);
      this.invalidateDerived();
      this.touch();
      this.maybeAutoMerge();
      return true;
    }
    if (
      this._pendingAdds.hasVertex(from) &&
      this._pendingAdds.hasEdge(from, to)
    ) {
      this._pendingAdds.removeEdge(from, to);
      this._edgeCount--;
      this._connectivity.removeEdge(from, to);
      this.invalidateDerived();
      this.touch();
      this.maybeAutoMerge();
      return true;
    }
    return false;
  }

  /** Alias for `deleteEdge`. */
  removeEdge(fromPage: PageId, toPage: PageId): boolean {
    return this.deleteEdge(fromPage, toPage);
  }

  /**
   * O(1): logical out-degree, combining the compressed base list length with pending deltas.
   * Throws RangeError for an unknown page.
   */
  outDegree(page: PageId): number {
    assertPageId(page);
    const index = this._index.get(page);
    if (index === undefined) {
      throw new RangeError("page is not in the graph");
    }
    return this.outDegreeAt(index);
  }

  /** O(1): out-degree of dense page `index`. */
  outDegreeAt(index: number): number {
    if (index < 0 || index >= this._pages.length) {
      throw new RangeError("page index is out of range");
    }
    const base = this._baseSequences[index];
    const baseDegree = base === undefined ? 0 : base.length;
    const deleted = this._pendingDeletes.hasVertex(index)
      ? this._pendingDeletes.outDegree(index)
      : 0;
    const added = this._pendingAdds.hasVertex(index)
      ? this._pendingAdds.outDegree(index)
      : 0;
    return baseDegree - deleted + added;
  }

  /**
   * O(deg + d_v): snapshot of a page's successors as external page IDs in dense-number order.
   * Combining the sorted Elias-Fano base with pending delta rows keeps the output sorted.
   */
  successors(page: PageId): IterableIterator<PageId> {
    assertPageId(page);
    const index = this._index.get(page);
    if (index === undefined) {
      throw new RangeError("page is not in the graph");
    }
    const values: PageId[] = [];
    this.forEachSuccessorIndex(index, (target) => {
      values.push(this._pages[target] as PageId);
    });
    return this.snapshotIterator(values);
  }

  /** Alias for `successors`. */
  neighbors(page: PageId): IterableIterator<PageId> {
    return this.successors(page);
  }

  /** O(deg + d_v): sorted dense successor indices for internal algorithm use. */
  successorIndicesAt(index: number): IterableIterator<number> {
    const values: number[] = [];
    this.forEachSuccessorIndex(index, (target) => values.push(target));
    return values.values();
  }

  /**
   * O(deg + d_v): streaming successor traversal without materializing a list. This is the hot path
   * for PageRank, HITS, SCC, and BFS/DFS.
   */
  forEachSuccessorIndex(
    index: number,
    visit: (target: number) => void,
  ): void {
    if (index < 0 || index >= this._pages.length) {
      throw new RangeError("page index is out of range");
    }
    const sequence = this._baseSequences[index];
    const baseLength = sequence === undefined ? 0 : sequence.length;
    const additions = this.sortedDelta(this._pendingAdds, index);
    const deletions = this.sortedDelta(this._pendingDeletes, index);
    let baseCursor = 0;
    let addCursor = 0;
    let deleteCursor = 0;
    let baseValue: number | undefined;

    while (true) {
      while (baseValue === undefined && baseCursor < baseLength) {
        const value = (sequence as EliasFanoSequence).get(baseCursor++);
        while (
          deleteCursor < deletions.length &&
          (deletions[deleteCursor] as number) < value
        ) {
          deleteCursor++;
        }
        if (
          deleteCursor < deletions.length &&
          deletions[deleteCursor] === value
        ) {
          deleteCursor++;
          continue;
        }
        baseValue = value;
      }
      const addValue =
        addCursor < additions.length
          ? (additions[addCursor] as number)
          : undefined;
      if (baseValue === undefined && addValue === undefined) {
        break;
      }
      if (baseValue === undefined) {
        visit(addValue as number);
        addCursor++;
      } else if (addValue === undefined || baseValue < addValue) {
        visit(baseValue);
        baseValue = undefined;
      } else if (addValue < baseValue) {
        visit(addValue);
        addCursor++;
      } else {
        // Defensive: invariants forbid an edge from being both base and pending addition.
        visit(baseValue);
        baseValue = undefined;
        addCursor++;
      }
    }
  }

  /** O(n + m + d): returns a snapshot of pages in dense numbering order. */
  override toArray(): PageId[] {
    return [...this._pages];
  }

  /** O(n): fail-fast snapshot iterator over pages. */
  pages(): IterableIterator<PageId> {
    return this.snapshotIterator([...this._pages]);
  }

  /** Same as `pages()`, satisfying Container. */
  override [Symbol.iterator](): IterableIterator<PageId> {
    return this.pages();
  }

  /** O(n + m): snapshot of logical links as `[from, to]` pairs in dense order. */
  edges(): IterableIterator<readonly [PageId, PageId]> {
    const result: Array<readonly [PageId, PageId]> = [];
    for (let source = 0; source < this._pages.length; source++) {
      this.forEachSuccessorIndex(source, (target) => {
        result.push([
          this._pages[source] as PageId,
          this._pages[target] as PageId,
        ]);
      });
    }
    return this.snapshotIterator(result);
  }

  /**
   * O(n + m + d): folds all pending additions/deletions into a fresh compressed Elias-Fano base
   * and clears the delta. Logical graph state and cached derived indexes remain unchanged.
   */
  flush(): this {
    if (this.deltaSize === 0) {
      return this;
    }
    const n = this._pages.length;
    const sequences: Array<EliasFanoSequence | undefined> = new Array(n);
    let baseEdges = 0;
    let baseBits = 0;
    const row: number[] = [];
    for (let source = 0; source < n; source++) {
      row.length = 0;
      this.forEachSuccessorIndex(source, (target) => row.push(target));
      if (row.length === 0) {
        continue;
      }
      const sequence = EliasFanoSequence.fromSequence(row, n);
      sequences[source] = sequence;
      baseEdges += row.length;
      baseBits += sequence.bitSize;
    }
    this._baseSequences = sequences;
    this._baseEdges = baseEdges;
    this._baseBits = baseBits;
    this._pendingAdds = new AdjacencyList<unknown, unknown>(true);
    this._pendingDeletes = new AdjacencyList<unknown, unknown>(true);
    return this;
  }

  /** Alias for `flush`. */
  compact(): this {
    return this.flush();
  }

  /**
   * O(n + m) first call, O(n) to map component pages afterwards: Tarjan SCC over the compressed
   * successor streams. Components are emitted in Tarjan's reverse-topological order.
   */
  stronglyConnectedComponents(): PageId[][] {
    const condensation = this.ensureCondensation();
    return condensation.components.map((component) =>
      component.map((dense) => this._pages[dense] as PageId),
    );
  }

  /**
   * O(1) when the SCC/interval/topological labels decide the query; bounded BFS O(C + E_c) worst
   * case on the condensation DAG. The condensation is built once in O(n + m) and cached until the
   * next link/page mutation invalidates it in O(1).
   */
  reachable(fromPage: PageId, toPage: PageId): boolean {
    assertPageId(fromPage, "from");
    assertPageId(toPage, "to");
    const from = this._index.get(fromPage);
    const to = this._index.get(toPage);
    if (from === undefined || to === undefined) {
      return false;
    }
    if (from === to) {
      return true;
    }
    if (this._reachabilityCache === undefined) {
      this._reachabilityCache = new ReachabilityIndex(this.ensureCondensation());
    }
    return this._reachabilityCache.reachable(from, to);
  }

  /** O(V_reached + E_reached): iterative directed breadth-first search in BFS order. */
  bfs(startPage: PageId): PageId[] {
    assertPageId(startPage, "start");
    const start = this._index.get(startPage);
    if (start === undefined) {
      throw new RangeError("start page is not in the graph");
    }
    return bfsPages(this, start);
  }

  /** O(V_reached + E_reached): iterative directed preorder depth-first search. */
  dfs(startPage: PageId): PageId[] {
    assertPageId(startPage, "start");
    const start = this._index.get(startPage);
    if (start === undefined) {
      throw new RangeError("start page is not in the graph");
    }
    return dfsPages(this, start);
  }

  /**
   * O(n + m) first call (condensation, cached until mutation), O(n) page mapping each call:
   * standard bow-tie decomposition into core, in, out, tubes, and tendrils.
   */
  bowTie(): BowTieResult {
    return bowTieFromCondensation(this, this.ensureCondensation());
  }

  /**
   * O(n + m) per iteration, O(n) memory; power iteration with dangling-node redistribution.
   * Caches the result as the graph's latest ranks unless the graph later mutates.
   */
  pageRank(options: PageRankOptions = {}): PageRankResult {
    const result = computePageRank(this, options);
    this._lastRanksCache = result;
    return result;
  }

  /**
   * O(s + m_s) per iteration over the active subgraph, O(n) score vectors. Caches the result as
   * the graph's latest HITS scores until the next mutation.
   */
  hits(options: HitsOptions = {}): HitsResult {
    const result = computeHits(this, options);
    this._lastHitsCache = result;
    return result;
  }

  /**
   * O(log n) amortized: undirected connectivity under the underlying link set, delegated to
   * Part 29's `DynamicConnectivity` spanning-forest structure. Unknown pages return false.
   */
  connected(fromPage: PageId, toPage: PageId): boolean {
    assertPageId(fromPage, "from");
    assertPageId(toPage, "to");
    const from = this._index.get(fromPage);
    const to = this._index.get(toPage);
    if (from === undefined || to === undefined) {
      return false;
    }
    return this._connectivity.connected(from, to);
  }

  /** O(1): number of undirected connected components maintained by `DynamicConnectivity`. */
  get componentCount(): number {
    return this._connectivity.componentCount;
  }

  /** O(log n) amortized: size of the undirected component containing `page`. */
  componentSize(page: PageId): number {
    assertPageId(page);
    const index = this._index.get(page);
    if (index === undefined) {
      throw new RangeError("page is not in the graph");
    }
    return this._connectivity.componentSize(index);
  }

  /**
   * O(m) once for the rank snapshot + O(s + m_s) iterations: creates a crawl frontier backed by a
   * Part 24 `BloomFilter` for visited URLs and a Part 6 `BinaryHeap` ordered by descending rank.
   */
  crawl(options: CrawlOptions = {}): CrawlFrontier {
    return new CrawlFrontier(this, options);
  }

  /** O(1): clears base, delta, connectivity, and caches. */
  override clear(): void {
    this._pages.length = 0;
    this._index.clear();
    this._baseSequences = [];
    this._baseEdges = 0;
    this._baseBits = 0;
    this._pendingAdds = new AdjacencyList<unknown, unknown>(true);
    this._pendingDeletes = new AdjacencyList<unknown, unknown>(true);
    this._edgeCount = 0;
    this._connectivity = new DynamicConnectivity();
    this._condensationCache = undefined;
    this._reachabilityCache = undefined;
    this._lastRanksCache = undefined;
    this._lastHitsCache = undefined;
    this._size = 0;
    this.touch();
  }

  /**
   * O(n + m + d): checks page numbering, Elias-Fano validity, base/delta disjointness, logical
   * edge count, and the delegated connectivity structure.
   */
  override validate(): true | string {
    const n = this._pages.length;
    if (this._size !== n) {
      return `size ${this._size} does not match ${n} pages`;
    }
    if (this._index.size !== n) {
      return "page index size does not match page array";
    }
    for (let index = 0; index < n; index++) {
      const page = this._pages[index] as PageId;
      if (this._index.get(page) !== index) {
        return `page index disagrees with page at position ${index}`;
      }
    }
    if (this._baseSequences.length !== n) {
      return "base sequence array does not match page count";
    }
    let baseEdges = 0;
    let baseBits = 0;
    for (let index = 0; index < n; index++) {
      const sequence = this._baseSequences[index];
      if (sequence === undefined) {
        continue;
      }
      const status = sequence.validate();
      if (status !== true) {
        return `base sequence ${index}: ${status}`;
      }
      if (sequence.length > 0 && (sequence.get(sequence.length - 1) as number) >= n) {
        return `base sequence ${index} contains an out-of-range target`;
      }
      baseEdges += sequence.length;
      baseBits += sequence.bitSize;
    }
    if (baseEdges !== this._baseEdges) {
      return `base edge count ${this._baseEdges} does not match sequences (${baseEdges})`;
    }
    if (baseBits !== this._baseBits) {
      return "base bit count does not match sequences";
    }
    const addsStatus = this._pendingAdds.validate();
    if (addsStatus !== true) {
      return `pending additions: ${addsStatus}`;
    }
    const deletesStatus = this._pendingDeletes.validate();
    if (deletesStatus !== true) {
      return `pending deletions: ${deletesStatus}`;
    }
    for (const edge of this._pendingAdds.edges()) {
      const from = edge.from as number;
      const to = edge.to as number;
      if (from < 0 || from >= n || to < 0 || to >= n) {
        return "pending addition names an out-of-range page";
      }
      if (this.baseHasEdge(from, to)) {
        return "pending addition duplicates a base edge";
      }
    }
    for (const edge of this._pendingDeletes.edges()) {
      const from = edge.from as number;
      const to = edge.to as number;
      if (from < 0 || from >= n || to < 0 || to >= n) {
        return "pending deletion names an out-of-range page";
      }
      if (!this.baseHasEdge(from, to)) {
        return "pending deletion is not a base edge";
      }
    }
    const expectedEdges =
      this._baseEdges - this._pendingDeletes.size + this._pendingAdds.size;
    if (this._edgeCount !== expectedEdges) {
      return `edge count ${this._edgeCount} does not match base/delta (${expectedEdges})`;
    }
    if (this._connectivity.order !== n) {
      return "connectivity structure does not have one vertex per page";
    }
    const connectivityStatus = this._connectivity.validate();
    if (connectivityStatus !== true) {
      return `connectivity: ${connectivityStatus}`;
    }
    return true;
  }

  /** O(n + m): serializes numbering policy, delta options, pages in dense order, and links. */
  override serialize(): string {
    const edges: Array<[PageId, PageId]> = [];
    for (let source = 0; source < this._pages.length; source++) {
      this.forEachSuccessorIndex(source, (target) => {
        edges.push([
          this._pages[source] as PageId,
          this._pages[target] as PageId,
        ]);
      });
    }
    return serializeRecord("WebGraph", {
      order: this.order,
      autoMerge: this.autoMerge,
      deltaLimit:
        this.deltaLimit === Number.POSITIVE_INFINITY ? null : this.deltaLimit,
      pages: [...this._pages],
      edges,
    });
  }

  /**
   * O(n + m + edges log edges): rebuilds a compressed graph from `serialize()`. Serialized page
   * order is preserved unless an explicit `order` override is supplied.
   */
  static deserialize(
    json: unknown,
    options: WebGraphDeserializeOptions = {},
  ): WebGraph {
    if (
      options === null ||
      typeof options !== "object" ||
      Array.isArray(options)
    ) {
      throw new TypeError("deserialize options must be an object");
    }
    const record = parseSerialized(json, "WebGraph");
    const storedOrder = readString(record, "order");
    assertWebGraphOrder(storedOrder);
    const order = options.order ?? storedOrder;
    assertWebGraphOrder(order);
    const storedAutoMerge = record.autoMerge;
    if (typeof storedAutoMerge !== "boolean") {
      throw new TypeError("autoMerge must be a boolean");
    }
    const autoMerge = options.autoMerge ?? storedAutoMerge;
    if (typeof autoMerge !== "boolean") {
      throw new TypeError("autoMerge must be a boolean");
    }
    let storedDeltaLimit: number;
    if (record.deltaLimit === null) {
      storedDeltaLimit = Number.POSITIVE_INFINITY;
    } else {
      storedDeltaLimit = readInteger(record, "deltaLimit");
    }
    if (
      storedDeltaLimit !== Number.POSITIVE_INFINITY &&
      storedDeltaLimit < 1
    ) {
      throw new TypeError("deltaLimit must be positive");
    }
    const deltaLimit = options.deltaLimit ?? storedDeltaLimit;
    if (
      deltaLimit !== Number.POSITIVE_INFINITY &&
      (!Number.isInteger(deltaLimit) || deltaLimit < 1)
    ) {
      throw new TypeError("deltaLimit must be a positive integer or Infinity");
    }
    const rawPages = readArray(record, "pages");
    const pages: PageId[] = [];
    const seenPages = new Set<PageId>();
    for (let index = 0; index < rawPages.length; index++) {
      const page = rawPages[index];
      assertPageId(page, `pages[${index}]`);
      if (seenPages.has(page)) {
        throw new TypeError(`serialized pages contain duplicate ${String(page)}`);
      }
      seenPages.add(page);
      pages.push(page);
    }
    if (options.order !== undefined) {
      pages.splice(0, pages.length, ...orderPages(pages, order));
    }
    const rawEdges = readArray(record, "edges");
    const pairs: Array<[PageId, PageId]> = [];
    const seenEdges = new Map<PageId, Set<PageId>>();
    for (let index = 0; index < rawEdges.length; index++) {
      const entry = rawEdges[index];
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError(`edges[${index}] must be a [from, to] pair`);
      }
      assertPageId(entry[0], `edges[${index}][0]`);
      assertPageId(entry[1], `edges[${index}][1]`);
      const from = entry[0] as PageId;
      const to = entry[1] as PageId;
      if (!seenPages.has(from) || !seenPages.has(to)) {
        throw new TypeError(`edges[${index}] names an unlisted page`);
      }
      let targets = seenEdges.get(from);
      if (targets === undefined) {
        targets = new Set();
        seenEdges.set(from, targets);
      }
      if (targets.has(to)) {
        throw new TypeError(`serialized edges contain duplicate link ${index}`);
      }
      targets.add(to);
      pairs.push([from, to]);
    }
    const graph = WebGraph.buildFromPages(pages, pairs, {
      order,
      autoMerge,
      deltaLimit,
    });
    const status = graph.validate();
    if (status !== true) {
      throw new TypeError(`Invalid WebGraph payload: ${status}`);
    }
    return graph;
  }

  private ensureCondensation(): Condensation {
    if (this._condensationCache === undefined) {
      this._condensationCache = buildCondensation(this);
    }
    return this._condensationCache;
  }

  private invalidateDerived(): void {
    this._condensationCache = undefined;
    this._reachabilityCache = undefined;
    this._lastRanksCache = undefined;
    this._lastHitsCache = undefined;
  }

  private ensurePage(page: PageId): number {
    const existing = this._index.get(page);
    if (existing !== undefined) {
      return existing;
    }
    this.addPage(page);
    return this._pages.length - 1;
  }

  private baseHasEdge(from: number, to: number): boolean {
    const sequence = this._baseSequences[from];
    if (sequence === undefined) {
      return false;
    }
    const index = sequence.lowerBound(to);
    return index < sequence.length && sequence.get(index) === to;
  }

  private sortedDelta(
    graph: AdjacencyList<unknown, unknown>,
    source: number,
  ): readonly number[] {
    if (!graph.hasVertex(source)) {
      return EMPTY;
    }
    const values: number[] = [];
    for (const target of graph.neighbors(source)) {
      values.push(target as number);
    }
    if (values.length > 1) {
      values.sort((left, right) => left - right);
    }
    return values;
  }

  private maybeAutoMerge(): void {
    if (
      this.autoMerge &&
      this.deltaLimit !== Number.POSITIVE_INFINITY &&
      this.deltaSize >= this.deltaLimit
    ) {
      this.flush();
    }
  }
}
