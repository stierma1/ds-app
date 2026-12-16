import { BinaryHeap } from "../../heaps/index.ts";
import { BloomFilter } from "../../sets/index.ts";
import type { PageId, CrawlOptions, PageRankResult } from "./types.ts";
import type { WebGraph } from "./web-graph.ts";

interface FrontierEntry {
  readonly page: PageId;
  readonly priority: number;
  readonly seq: number;
}

function assertCrawlPage(value: unknown, name = "page"): asserts value is PageId {
  if (typeof value === "string") {
    if (value.length === 0) {
      throw new TypeError(`${name} must not be an empty string`);
    }
    return;
  }
  if (typeof value === "number" && Number.isSafeInteger(value)) {
    return;
  }
  throw new TypeError(`${name} must be a string or safe integer`);
}

function tokenFor(page: PageId): string {
  return typeof page === "string" ? `s:${page}` : `n:${page}`;
}

function isPageRankResult(value: unknown): value is PageRankResult {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as PageRankResult).rankOf === "function" &&
    (value as PageRankResult).ranks instanceof Float64Array
  );
}

/**
 * Crawl frontier backed by the repository's Part 24 Bloom filter and Part 6 binary heap.
 *
 * - The Bloom filter records visited page tokens in O(k) time per lookup/insert and fixed memory
 *   (`bits` bits), so checks do not grow with the crawl. False positives may skip a URL; false
 *   negatives are impossible.
 * - The frontier is a min-heap over inverted rank keys, so `peek`/`pop` return the highest-ranked
 *   queued page in O(1)/O(log q) for `q` queued pages. Ties are broken by insertion order.
 *
 * All methods are O(1) expected except `enqueue`/`next`/`peek` O(log q) and `expand` O(deg). The
 * rank snapshot is taken once at construction (or supplied via `options.scores`) so crawling does
 * not recompute PageRank per popped URL.
 */
export class CrawlFrontier {
  /** The shared Bloom filter used as the visited set. */
  readonly filter: BloomFilter;

  private readonly _graph: WebGraph;
  private readonly _scores: PageRankResult | ReadonlyMap<PageId, number>;
  private readonly _heap: BinaryHeap<FrontierEntry>;
  private readonly _queued = new Set<PageId>();
  private _sequence = 0;

  constructor(graph: WebGraph, options: CrawlOptions = {}) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("crawl options must be an object");
    }
    this._graph = graph;
    const filterOptions: { bits?: number; hashes?: number; seed?: number } = {};
    if (options.bits !== undefined) {
      filterOptions.bits = options.bits;
    }
    if (options.hashes !== undefined) {
      filterOptions.hashes = options.hashes;
    }
    if (options.seed !== undefined) {
      filterOptions.seed = options.seed;
    }
    this.filter = new BloomFilter(filterOptions);
    if (options.scores !== undefined) {
      if (
        isPageRankResult(options.scores) ||
        options.scores instanceof Map ||
        (options.scores !== null && typeof options.scores === "object")
      ) {
        this._scores = options.scores;
      } else {
        throw new TypeError("scores must be a PageRankResult or Map");
      }
    } else {
      this._scores = graph.latestRanks() ?? graph.pageRank();
    }
    this._heap = new BinaryHeap<FrontierEntry>((left, right) => {
      if (left.priority !== right.priority) {
        return right.priority - left.priority;
      }
      return left.seq - right.seq;
    });
  }

  /** O(1): number of queued frontier entries. */
  get size(): number {
    return this._heap.size;
  }

  /** O(1): whether the frontier is empty. */
  isEmpty(): boolean {
    return this._heap.isEmpty();
  }

  /** O(1): number of `markVisited`/popped additions to the Bloom filter. */
  get visitedCount(): number {
    return this.filter.size;
  }

  /** O(1): estimated Bloom-filter false-positive rate. */
  get falsePositiveRate(): number {
    return this.filter.falsePositiveRate;
  }

  /** O(k) expected: marks a page as visited; returns true if the filter changed. */
  markVisited(page: PageId): boolean {
    assertCrawlPage(page);
    const token = tokenFor(page);
    if (this.filter.has(token)) {
      return false;
    }
    this.filter.add(token);
    return true;
  }

  /** O(k) expected: Bloom-filter membership test for a visited page token. */
  isVisited(page: PageId): boolean {
    assertCrawlPage(page);
    return this.filter.has(tokenFor(page));
  }

  /**
   * O(log q) expected: inserts a page into the frontier with its rank unless a custom priority is
   * supplied. Visited or already-queued pages are skipped and return false.
   */
  enqueue(page: PageId, priority?: number): boolean {
    assertCrawlPage(page);
    if (this._queued.has(page) || this.isVisited(page)) {
      return false;
    }
    const value = priority ?? this.scoreOf(page);
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new RangeError("priority must be a finite number");
    }
    this._heap.push({
      page,
      priority: value,
      seq: this._sequence++,
    });
    this._queued.add(page);
    return true;
  }

  /** O(1): highest-priority queued page without removing it. */
  peek(): PageId | undefined {
    return this._heap.peek()?.page;
  }

  /**
   * O(log q) expected: removes and returns the highest-priority page, marking it visited in the
   * Bloom filter. Returns undefined when the frontier is empty.
   */
  next(): PageId | undefined {
    const entry = this._heap.pop();
    if (entry === undefined) {
      return undefined;
    }
    this._queued.delete(entry.page);
    this.markVisited(entry.page);
    return entry.page;
  }

  /**
   * O(deg · log q) expected: enqueues every unvisited successor of a page from the current rank
   * snapshot. Returns the number of newly queued links; unknown pages return 0.
   */
  expand(page: PageId): number {
    assertCrawlPage(page);
    if (!this._graph.hasPage(page)) {
      return 0;
    }
    let added = 0;
    for (const successor of this._graph.successors(page)) {
      if (this.enqueue(successor)) {
        added++;
      }
    }
    return added;
  }

  /** O(n): clears the visited filter and frontier heap. */
  clear(): void {
    this.filter.clear();
    this._heap.clear();
    this._queued.clear();
    this._sequence = 0;
  }

  /** O(n + q): checks the Bloom filter, the heap, and queued-page bookkeeping. */
  validate(): true | string {
    const filterStatus = this.filter.validate();
    if (filterStatus !== true) {
      return `filter: ${filterStatus}`;
    }
    const heapStatus = this._heap.validate();
    if (heapStatus !== true) {
      return `heap: ${heapStatus}`;
    }
    if (this._heap.size !== this._queued.size) {
      return "queued page set does not match frontier size";
    }
    for (const entry of this._heap) {
      if (!this._queued.has(entry.page)) {
        return "frontier contains a page missing from the queued set";
      }
      if (this.isVisited(entry.page)) {
        return "frontier contains a page already marked visited";
      }
    }
    return true;
  }

  private scoreOf(page: PageId): number {
    if (isPageRankResult(this._scores)) {
      return this._scores.rankOf(page) ?? 0;
    }
    return (this._scores as ReadonlyMap<PageId, number>).get(page) ?? 0;
  }
}
