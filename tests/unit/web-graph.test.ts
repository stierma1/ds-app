import test from "node:test";
import assert from "node:assert/strict";
import {
  ConcurrentModificationError,
  WebGraph,
  CrawlFrontier,
  bowTie,
  hits,
  pageRank,
} from "../../src/index.ts";
import type {
  BowTieCategory,
  PageId,
  WebGraphEdgeInput,
} from "../../src/applications/web-graph/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomInt(random: () => number, limit: number): number {
  return Math.floor(random() * limit);
}

function sortedSuccessors(
  model: ReadonlyMap<PageId, Set<PageId>>,
  page: PageId,
  order: readonly PageId[],
): PageId[] {
  const targets = model.get(page) ?? new Set();
  return order.filter((candidate) =>
    typeof candidate === "number"
      ? targets.has(candidate)
      : targets.has(candidate),
  );
}

function referencePageRank(
  pages: readonly PageId[],
  model: ReadonlyMap<PageId, Set<PageId>>,
  damping: number,
  iterations: number,
): number[] {
  const n = pages.length;
  let ranks = new Array<number>(n).fill(1 / n);
  for (let iteration = 0; iteration < iterations; iteration++) {
    let dangling = 0;
    for (let index = 0; index < n; index++) {
      if ((model.get(pages[index] as PageId)?.size ?? 0) === 0) {
        dangling += ranks[index] as number;
      }
    }
    const next = new Array<number>(n).fill((1 - damping) / n + (damping * dangling) / n);
    for (let index = 0; index < n; index++) {
      const targets = model.get(pages[index] as PageId);
      if (targets === undefined || targets.size === 0) {
        continue;
      }
      const share = (damping * (ranks[index] as number)) / targets.size;
      for (let target = 0; target < n; target++) {
        if (targets.has(pages[target] as PageId)) {
          next[target] = (next[target] as number) + share;
        }
      }
    }
    ranks = next;
  }
  return ranks;
}

function referenceHits(
  pages: readonly PageId[],
  model: ReadonlyMap<PageId, Set<PageId>>,
  iterations: number,
): { authorities: number[]; hubs: number[] } {
  const n = pages.length;
  let authorities = new Array<number>(n).fill(0);
  let hubs = new Array<number>(n).fill(n === 0 ? 0 : 1 / Math.sqrt(n));
  for (let iteration = 0; iteration < iterations; iteration++) {
    const nextAuthorities = new Array<number>(n).fill(0);
    for (let source = 0; source < n; source++) {
      const targets = model.get(pages[source] as PageId);
      if (targets === undefined) {
        continue;
      }
      for (let target = 0; target < n; target++) {
        if (targets.has(pages[target] as PageId)) {
          nextAuthorities[target] =
            (nextAuthorities[target] as number) + (hubs[source] as number);
        }
      }
    }
    let norm = Math.sqrt(
      nextAuthorities.reduce((sum, value) => sum + value * value, 0),
    );
    if (norm > 0) {
      authorities = nextAuthorities.map((value) => value / norm);
    } else {
      authorities = nextAuthorities;
    }
    const nextHubs = new Array<number>(n).fill(0);
    for (let source = 0; source < n; source++) {
      const targets = model.get(pages[source] as PageId);
      if (targets === undefined) {
        continue;
      }
      let sum = 0;
      for (let target = 0; target < n; target++) {
        if (targets.has(pages[target] as PageId)) {
          sum += authorities[target] as number;
        }
      }
      nextHubs[source] = sum;
    }
    norm = Math.sqrt(nextHubs.reduce((sum, value) => sum + value * value, 0));
    hubs = norm > 0 ? nextHubs.map((value) => value / norm) : nextHubs;
  }
  return { authorities, hubs };
}

test("A3 example: compressed graph, PageRank, buffered update, reachability", () => {
  const edges: Array<[number, number]> = [
    [1, 2],
    [2, 3],
    [3, 1],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 4],
  ];
  const graph = WebGraph.fromEdgeList(edges, { order: "url" });
  assert.equal(graph.pageCount, 6);
  assert.equal(graph.edgeCount, 7);
  assert.equal(graph.size, 6);
  assert.ok(graph.bitsPerEdge() > 0);
  assert.equal(graph.validate(), true);

  const ranks = pageRank(graph, { damping: 0.85, tolerance: 1e-9 });
  assert.equal(ranks.converged, true);
  assert.ok(ranks.iterations > 0);
  assert.equal(ranks.ranks.length, 6);
  const dense = referencePageRank(graph.toArray(), new Map(
    graph.toArray().map((page) => [
      page,
      new Set([...graph.successors(page)]),
    ]),
  ), 0.85, 500);
  for (let index = 0; index < 6; index++) {
    assert.ok(
      Math.abs((ranks.ranks[index] as number) - (dense[index] as number)) < 1e-8,
    );
  }

  assert.equal(graph.addEdge(4, 1), true);
  assert.equal(graph.addEdge(4, 1), false);
  assert.equal(graph.deltaSize, 1);
  assert.equal(graph.hasEdge(4, 1), true);
  const ranks2 = pageRank(graph, { warmStart: ranks, tolerance: 1e-9 });
  assert.equal(ranks2.converged, true);
  const cold2 = pageRank(graph, { tolerance: 1e-9 });
  assert.ok(ranks2.iterations <= cold2.iterations);
  assert.notEqual(ranks2.rankOf(1), ranks.rankOf(1));
  assert.equal(graph.reachable(4, 1), true);
  assert.equal(graph.validate(), true);
});

test("url and sorted numbering order pages densely", () => {
  const graph = WebGraph.fromEdgeList(
    [
      ["https://b.example", "https://a.example"],
      ["https://a.example", "https://c.example"],
      ["https://c.example", "https://b.example"],
    ],
    { order: "url" },
  );
  assert.deepEqual(graph.toArray(), [
    "https://a.example",
    "https://b.example",
    "https://c.example",
  ]);
  assert.equal(graph.order, "url");
  assert.equal(graph.indexOf("https://b.example"), 1);

  const numeric = WebGraph.fromEdgeList(
    [
      [10, 2],
      [2, 7],
    ],
    { order: "sorted", pages: [30] },
  );
  assert.deepEqual(numeric.toArray(), [2, 7, 10, 30]);
  assert.equal(numeric.edgeCount, 2);
  assert.equal(numeric.validate(), true);
});

test("compressed adjacency matches a reference model through updates and flushes", () => {
  const random = seeded(0xa301);
  const pageCount = 60;
  const pages = Array.from({ length: pageCount }, (_, index) => `p${index}`);
  const graph = new WebGraph({
    order: "url",
    autoMerge: false,
    pages,
  });
  const model = new Map<PageId, Set<PageId>>();
  for (const page of pages) {
    model.set(page, new Set());
  }
  let edgeCount = 0;
  const allPages = graph.toArray();

  for (let step = 0; step < 700; step++) {
    const from = allPages[randomInt(random, allPages.length)] as PageId;
    const to = allPages[randomInt(random, allPages.length)] as PageId;
    if (random() < 0.62) {
      const expected = !model.get(from)!.has(to);
      assert.equal(graph.addEdge(from, to), expected, `add step ${step}`);
      if (expected) {
        model.get(from)!.add(to);
        edgeCount++;
      }
    } else {
      const expected = model.get(from)!.has(to);
      assert.equal(graph.deleteEdge(from, to), expected, `delete step ${step}`);
      if (expected) {
        model.get(from)!.delete(to);
        edgeCount--;
      }
    }
    if (step % 53 === 0) {
      graph.flush();
    }
    if (step % 7 === 0) {
      const checkFrom = allPages[randomInt(random, allPages.length)] as PageId;
      const checkTo = allPages[randomInt(random, allPages.length)] as PageId;
      assert.equal(graph.hasEdge(checkFrom, checkTo), model.get(checkFrom)!.has(checkTo));
    }
    if (step % 29 === 0) {
      assert.equal(graph.edgeCount, edgeCount);
      assert.equal(graph.outDegree(from), model.get(from)!.size);
      assert.deepEqual(
        [...graph.successors(from)],
        sortedSuccessors(model, from, allPages),
      );
      assert.equal(graph.validate(), true, `invalid at step ${step}: ${graph.validate()}`);
    }
  }
  graph.flush();
  assert.equal(graph.deltaSize, 0);
  assert.equal(graph.validate(), true);
  const serialized = graph.serialize();
  const restored = WebGraph.deserialize(serialized);
  assert.deepEqual(restored.toArray(), graph.toArray());
  for (const from of allPages) {
    assert.deepEqual(
      [...restored.successors(from)],
      sortedSuccessors(model, from, allPages),
    );
  }
  assert.equal(restored.validate(), true);
});

test("auto merge compacts at the delta limit and preserves logical state", () => {
  const graph = WebGraph.fromEdgeList(
    [
      ["a", "b"],
      ["b", "c"],
    ],
    { autoMerge: true, deltaLimit: 3 },
  );
  graph.addEdge("c", "d");
  graph.addEdge("d", "a");
  assert.equal(graph.deltaSize, 2);
  assert.equal(graph.bitsPerEdge() > 0, true);
  const beforeBits = graph.baseBitSize;
  graph.addEdge("a", "c");
  assert.equal(graph.deltaSize, 0);
  assert.equal(graph.edgeCount, 5);
  assert.ok(graph.baseBitSize >= beforeBits);
  assert.equal(graph.hasEdge("a", "c"), true);
  assert.deepEqual([...graph.successors("a")], ["b", "c"]);
  assert.equal(graph.validate(), true);

  graph.deleteEdge("a", "b");
  graph.addPage("e");
  graph.addEdge("e", "d");
  assert.equal(graph.validate(), true);
  graph.flush();
  assert.equal(graph.hasEdge("a", "b"), false);
  assert.equal(graph.hasEdge("e", "d"), true);
  assert.equal(graph.outDegree("e"), 1);
  assert.equal(graph.validate(), true);
});

test("compression ratio improves with clustered successor lists", () => {
  const n = 1200;
  const edges: Array<[number, number]> = [];
  for (let page = 0; page < n; page++) {
    for (let offset = 1; offset <= 12; offset++) {
      edges.push([page, (page + offset) % n]);
    }
  }
  const graph = WebGraph.fromEdgeList(edges, { order: "sorted" });
  assert.equal(graph.pageCount, n);
  assert.equal(graph.edgeCount, n * 12);
  assert.ok(graph.bitsPerEdge() > 0);
  assert.ok(
    graph.bitsPerEdge() < 40,
    `expected compressed ratio below 40 bits/edge, got ${graph.bitsPerEdge()}`,
  );
  assert.equal(graph.validate(), true);
});

test("PageRank handles dangling pages, damping zero, warm starts, and result helpers", () => {
  const graph = WebGraph.fromEdgeList(
    [
      ["a", "b"],
      ["b", "a"],
      ["b", "c"],
    ],
    { order: "insertion" },
  );
  const result = graph.pageRank({ damping: 0.85, tolerance: 1e-12 });
  const pages = graph.toArray();
  const model = new Map(
    pages.map((page) => [page, new Set([...graph.successors(page)])]),
  );
  const reference = referencePageRank(pages, model, 0.85, result.iterations + 1);
  for (let index = 0; index < pages.length; index++) {
    assert.ok(
      Math.abs((result.ranks[index] as number) - (reference[index] as number)) < 1e-9,
    );
  }
  assert.equal(result.rankOf("missing"), undefined);
  assert.equal(result.rankOf("a"), result.ranks[0]);
  const top = result.top(2);
  assert.equal(top.length, 2);
  assert.ok((top[0]?.rank ?? 0) >= (top[1]?.rank ?? 0));

  const uniform = pageRank(graph, { damping: 0 });
  for (const rank of uniform.ranks) {
    assert.ok(Math.abs(rank - 1 / 3) < 1e-12);
  }
  const mapWarm = pageRank(graph, {
    warmStart: new Map([
      ["a", 1],
      ["b", 1],
      ["c", 1],
    ]),
    tolerance: 1e-9,
  });
  assert.equal(mapWarm.converged, true);
  const arrayWarm = pageRank(graph, {
    warmStart: [0.2, 0.5, 0.3],
    tolerance: 1e-9,
  });
  assert.equal(arrayWarm.converged, true);

  const empty = new WebGraph();
  const emptyResult = pageRank(empty);
  assert.equal(emptyResult.ranks.length, 0);
  assert.equal(emptyResult.iterations, 0);
  assert.equal(emptyResult.converged, true);
  assert.deepEqual(emptyResult.top(), []);
});

test("HITS matches a dense reference and supports focused seed subgraphs", () => {
  const graph = WebGraph.fromEdgeList(
    [
      ["a", "b"],
      ["a", "c"],
      ["b", "c"],
      ["c", "a"],
      ["d", "c"],
    ],
    { order: "insertion" },
  );
  const pages = graph.toArray();
  const model = new Map(
    pages.map((page) => [page, new Set([...graph.successors(page)])]),
  );
  const result = hits(graph, { tolerance: 1e-12, maxIterations: 200 });
  assert.equal(result.converged, true);
  assert.equal(result.activeCount, 4);
  const reference = referenceHits(pages, model, result.iterations + 1);
  for (let index = 0; index < pages.length; index++) {
    assert.ok(
      Math.abs((result.authorities[index] as number) - (reference.authorities[index] as number)) <
        1e-8,
    );
    assert.ok(
      Math.abs((result.hubs[index] as number) - (reference.hubs[index] as number)) < 1e-8,
    );
  }
  assert.equal(result.authorityOf("missing"), undefined);
  assert.equal(result.hubOf("a"), result.hubs[0]);
  assert.equal(result.topHubs(2).length, 2);
  assert.equal(result.topAuthorities(2).length, 2);

  const focused = graph.hits({
    seeds: ["c"],
    tolerance: 1e-12,
    maxIterations: 200,
  });
  // Seed c plus out-neighbor a and in-neighbor b, d => all four pages are active.
  assert.equal(focused.activeCount, 4);
  const warm = graph.hits({
    warmStart: focused,
    tolerance: 1e-12,
    maxIterations: 200,
  });
  assert.equal(warm.converged, true);
  assert.ok(warm.iterations <= focused.iterations + 1);
});

test("SCC, reachability, BFS, and DFS match naive traversal and invalidate on updates", () => {
  const random = seeded(0xa303);
  const pages = Array.from({ length: 22 }, (_, index) => `p${index}`);
  const edgeList: Array<[string, string]> = [];
  const model = new Map<PageId, Set<PageId>>();
  for (const page of pages) {
    model.set(page, new Set());
  }
  for (let step = 0; step < 70; step++) {
    const from = pages[randomInt(random, pages.length)] as string;
    const to = pages[randomInt(random, pages.length)] as string;
    if (!model.get(from)!.has(to)) {
      model.get(from)!.add(to);
      edgeList.push([from, to]);
    }
  }
  const graph = WebGraph.fromEdgeList(edgeList, { order: "sorted" });
  const orderedPages = graph.toArray();

  const referenceReachable = (from: PageId, to: PageId): boolean => {
    const seen = new Set<PageId>([from]);
    const stack = [from];
    while (stack.length > 0) {
      const current = stack.pop() as PageId;
      for (const next of model.get(current) ?? []) {
        if (next === to) {
          return true;
        }
        if (!seen.has(next)) {
          seen.add(next);
          stack.push(next);
        }
      }
    }
    return from === to;
  };

  for (const from of orderedPages) {
    for (const to of orderedPages) {
      assert.equal(
        graph.reachable(from, to),
        referenceReachable(from, to),
        `${String(from)} -> ${String(to)}`,
      );
    }
  }
  assert.equal(graph.reachable("missing", "p0"), false);

  const components = graph.stronglyConnectedComponents();
  assert.equal(
    components.reduce((sum, component) => sum + component.length, 0),
    pages.length,
  );
  for (const component of components) {
    for (const from of component) {
      for (const to of component) {
        assert.equal(graph.reachable(from, to), true);
      }
    }
  }

  const start = "p0";
  const bfsOrder = graph.bfs(start);
  const seen = new Set<PageId>([start]);
  const queue: PageId[] = [start];
  const expectedBfs: PageId[] = [];
  while (queue.length > 0) {
    const current = queue.shift() as PageId;
    expectedBfs.push(current);
    for (const candidate of orderedPages) {
      if ((model.get(current) ?? new Set()).has(candidate) && !seen.has(candidate)) {
        seen.add(candidate);
        queue.push(candidate);
      }
    }
  }
  assert.deepEqual(bfsOrder, expectedBfs);
  const dfsOrder = graph.dfs(start);
  assert.equal(dfsOrder[0], start);
  assert.equal(new Set(dfsOrder).size, dfsOrder.length);

  let falsePair: [PageId, PageId] | undefined;
  for (const from of orderedPages) {
    for (const to of orderedPages) {
      if (!referenceReachable(from, to)) {
        falsePair = [from, to];
        break;
      }
    }
    if (falsePair !== undefined) {
      break;
    }
  }
  assert.ok(falsePair);
  assert.equal(graph.reachable(falsePair[0], falsePair[1]), false);
  graph.addEdge(falsePair[0], falsePair[1]);
  assert.equal(graph.reachable(falsePair[0], falsePair[1]), true);
  graph.flush();
  assert.equal(graph.reachable(falsePair[0], falsePair[1]), true);
  assert.equal(graph.validate(), true);
});

test("bow-tie decomposition classifies core, in, out, tubes, and tendrils", () => {
  const named = WebGraph.fromEdgeList(
    [
      ["in", "core-a"],
      ["core-a", "core-b"],
      ["core-b", "core-a"],
      ["core-b", "out"],
      ["in", "tube-a"],
      ["tube-a", "tube-b"],
      ["tube-b", "out"],
      ["tendril-a", "tendril-b"],
    ],
    { order: "insertion" },
  );
  const result = bowTie(named);
  assert.equal(result.sccCount, 7);
  assert.deepEqual(result.core, ["core-a", "core-b"]);
  const expected: Record<string, BowTieCategory> = {
    "core-a": "core",
    "core-b": "core",
    in: "in",
    out: "out",
    "tube-a": "tubes",
    "tube-b": "tubes",
    "tendril-a": "tendrils",
    "tendril-b": "tendrils",
  };
  for (const [page, category] of Object.entries(expected)) {
    assert.equal(result.categoryOf(page), category, page);
    assert.equal(named.bowTie().categoryOf(page), category, page);
  }
  assert.deepEqual(result.counts, {
    core: 2,
    in: 1,
    out: 1,
    tubes: 2,
    tendrils: 2,
  });
  assert.deepEqual([...result.pages("core")].sort(), ["core-a", "core-b"]);
  assert.equal(result.toMap().size, 8);
  assert.equal(result.categoryOf("missing"), undefined);
  assert.throws(() => result.pages("bad" as BowTieCategory), TypeError);
  assert.equal(named.validate(), true);
  assert.equal(new WebGraph().bowTie().sccCount, 0);
});

test("connectivity delegates to dynamic-graphs and follows directed link changes", () => {
  const graph = WebGraph.fromEdgeList(
    [
      ["a", "b"],
      ["b", "c"],
      ["d", "a"],
    ],
    { order: "insertion" },
  );
  assert.equal(graph.connected("d", "c"), true);
  assert.equal(graph.componentCount, 1);
  assert.equal(graph.componentSize("a"), 4);
  assert.equal(graph.connected("missing", "a"), false);

  assert.equal(graph.deleteEdge("d", "a"), true);
  assert.equal(graph.connected("d", "c"), false);
  assert.equal(graph.connected("a", "c"), true);
  assert.equal(graph.componentCount, 2);
  assert.equal(graph.componentSize("d"), 1);

  assert.equal(graph.addEdge("a", "a"), true);
  assert.equal(graph.edgeCount, 3);
  assert.equal(graph.connected("a", "a"), true);
  assert.equal(graph.deleteEdge("a", "a"), true);
  assert.equal(graph.connected("a", "c"), true);

  graph.addPage("e");
  assert.equal(graph.componentCount, 3);
  assert.equal(graph.componentSize("e"), 1);
  graph.addEdge("e", "d");
  assert.equal(graph.connected("e", "a"), false);
  assert.equal(graph.componentCount, 2);
  assert.equal(graph.componentSize("e"), 2);
  assert.equal(graph.validate(), true);
});

test("crawl frontier uses Bloom filter and ranked binary heap", () => {
  const graph = WebGraph.fromEdgeList(
    [
      ["a", "b"],
      ["a", "c"],
      ["b", "c"],
    ],
    { order: "insertion" },
  );
  const frontier = new CrawlFrontier(graph, {
    bits: 512,
    hashes: 3,
    scores: new Map<PageId, number>([
      ["a", 0.2],
      ["b", 0.9],
      ["c", 0.5],
    ]),
  });
  assert.equal(frontier.enqueue("a"), true);
  assert.equal(frontier.enqueue("b"), true);
  assert.equal(frontier.enqueue("c"), true);
  assert.equal(frontier.enqueue("b"), false);
  assert.equal(frontier.size, 3);
  assert.equal(frontier.peek(), "b");
  assert.equal(frontier.next(), "b");
  assert.equal(frontier.isVisited("b"), true);
  assert.equal(frontier.markVisited("b"), false);
  assert.equal(frontier.enqueue("b"), false);
  assert.equal(frontier.next(), "c");
  assert.equal(frontier.next(), "a");
  assert.equal(frontier.next(), undefined);
  assert.equal(frontier.isEmpty(), true);
  assert.equal(frontier.visitedCount, 3);
  assert.ok(frontier.falsePositiveRate >= 0);
  assert.equal(frontier.validate(), true);

  const second = new CrawlFrontier(graph, {
    bits: 256,
    scores: new Map<PageId, number>([
      ["a", 1],
      ["b", 2],
      ["c", 3],
    ]),
  });
  assert.equal(second.expand("a"), 2);
  assert.equal(second.size, 2);
  assert.equal(second.peek(), "c");
  assert.equal(second.expand("unknown"), 0);
  second.clear();
  assert.equal(second.size, 0);
  assert.equal(second.visitedCount, 0);

  graph.pageRank();
  const fromRanks = graph.crawl({ bits: 256 });
  assert.equal(fromRanks.enqueue("a"), true);
  assert.equal(fromRanks.enqueue("b"), true);
  assert.equal(fromRanks.validate(), true);
});

test("container surface, serialization options, and invalid input", () => {
  const graph = new WebGraph({ pages: ["a", "b"] });
  assert.equal(graph.isEmpty(), false);
  assert.equal(graph.size, 2);
  assert.deepEqual(graph.toArray(), ["a", "b"]);
  const iterator = graph[Symbol.iterator]();
  assert.equal(iterator.next().value, "a");
  graph.addPage("c");
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  graph.addEdge("a", "b");
  graph.deleteEdge("a", "b");
  graph.addEdge("b", "c");
  assert.equal(graph.deltaSize, 1);

  const serialized = graph.serialize();
  const restored = WebGraph.deserialize(serialized);
  assert.deepEqual(restored.toArray(), ["a", "b", "c"]);
  assert.equal(restored.hasEdge("a", "b"), false);
  assert.equal(restored.hasEdge("b", "c"), true);
  assert.equal(restored.deltaSize, 0);
  assert.equal(restored.validate(), true);

  const sorted = WebGraph.deserialize(serialized, { order: "sorted" });
  assert.deepEqual(sorted.toArray(), ["a", "b", "c"]);
  assert.equal(sorted.hasEdge("b", "c"), true);

  const unlimited = WebGraph.fromEdgeList([["a", "b"]], {
    deltaLimit: Number.POSITIVE_INFINITY,
    autoMerge: false,
  });
  const restoredUnlimited = WebGraph.deserialize(unlimited.serialize());
  assert.equal(restoredUnlimited.deltaLimit, Number.POSITIVE_INFINITY);
  assert.equal(restoredUnlimited.autoMerge, false);

  graph.clear();
  assert.equal(graph.size, 0);
  assert.equal(graph.pageCount, 0);
  assert.equal(graph.edgeCount, 0);
  assert.equal(graph.isEmpty(), true);
  assert.equal(graph.validate(), true);

  assert.throws(() => new WebGraph({ order: "random" as never }), TypeError);
  assert.throws(() => new WebGraph({ deltaLimit: 0 }), RangeError);
  assert.throws(() => new WebGraph({ autoMerge: "yes" as never }), TypeError);
  assert.throws(() => new WebGraph({ pages: 5 as never }), TypeError);
  assert.throws(() => WebGraph.fromEdgeList([[1] as never]), TypeError);
  assert.throws(() => WebGraph.fromEdgeList([{ from: 1 } as never]), TypeError);
  assert.throws(() => graph.addPage(""), TypeError);
  assert.throws(() => graph.addPage(1.5), TypeError);
  assert.throws(() => graph.addEdge("", "a"), TypeError);
  assert.throws(() => graph.outDegree("missing"), RangeError);
  assert.throws(() => graph.bfs("missing"), RangeError);
  assert.throws(() => graph.dfs("missing"), RangeError);
  assert.throws(() => graph.componentSize("missing"), RangeError);
  assert.throws(() => graph.successors("missing"), RangeError);
  assert.throws(() => pageRank(graph, { damping: 1 }), RangeError);
  assert.throws(() => pageRank(graph, { tolerance: -1 }), RangeError);
  assert.throws(() => pageRank(graph, { maxIterations: 0 }), RangeError);
  assert.throws(
    () => pageRank(unlimited, { warmStart: [1] }),
    RangeError,
  );
  assert.throws(
    () => pageRank(unlimited, { warmStart: new Map([["x", 1]]) }),
    RangeError,
  );
  assert.throws(() => hits(unlimited, { maxIterations: 0 }), RangeError);
  assert.throws(() => hits(unlimited, { seeds: ["missing"] }), RangeError);
  assert.throws(
    () => hits(unlimited, { warmStart: { authorities: [1], hubs: [1] } }),
    RangeError,
  );
  assert.throws(() => new CrawlFrontier(unlimited, { bits: 0 }), TypeError);
  assert.throws(() => graph.crawl().enqueue(""), TypeError);

  assert.throws(
    () =>
      WebGraph.deserialize({
        type: "WebGraph",
        version: 1,
        order: "insertion",
        autoMerge: true,
        deltaLimit: 10,
        pages: ["a"],
        edges: [["a", "missing"]],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      WebGraph.deserialize({
        type: "WebGraph",
        version: 1,
        order: "insertion",
        autoMerge: true,
        deltaLimit: 10,
        pages: ["a", "a"],
        edges: [],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      WebGraph.deserialize({
        type: "WebGraph",
        version: 1,
        order: "insertion",
        autoMerge: true,
        deltaLimit: 10,
        pages: ["a", "b"],
        edges: [
          ["a", "b"],
          ["a", "b"],
        ],
      }),
    TypeError,
  );
});
