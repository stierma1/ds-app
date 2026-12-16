import {
  WebGraph,
  bowTie,
  hits,
  pageRank,
} from "../src/applications/web-graph/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const pageCount = Number(process.argv[2] ?? 12_000);
const linksPerPage = Number(process.argv[3] ?? 8);
const random = seeded(0x0a3);

const edges: Array<[number, number]> = [];
for (let page = 0; page < pageCount; page++) {
  for (let offset = 0; offset < linksPerPage; offset++) {
    // Lexicographic URL order makes numeric page ids close to link targets, like a real crawl.
    const distance = 1 + Math.floor(random() * Math.max(2, pageCount * 0.08));
    const target = (page + distance) % pageCount;
    if (target !== page) {
      edges.push([page, target]);
    }
  }
}

console.log(
  `Web graph benchmark: ${pageCount} pages, ${edges.length} directed links`,
);

let graph: WebGraph | undefined;
const buildMs = milliseconds(() => {
  graph = WebGraph.fromEdgeList(edges, { order: "sorted", deltaLimit: 4096 });
});
const g = graph as WebGraph;
console.log(
  `build: ${buildMs.toFixed(1)} ms, ${g.bitsPerEdge().toFixed(2)} bits/edge, base ${(
    g.baseBitSize / 8 / 1024
  ).toFixed(1)} KiB`,
);

let checksum = 0;
const scanMs = milliseconds(() => {
  for (let page = 0; page < g.pageCount; page++) {
    const dense = g.indexOf(page) as number;
    g.forEachSuccessorIndex(dense, (target) => {
      checksum += target & 1;
    });
  }
});
console.log(
  `successor scan: ${scanMs.toFixed(1)} ms, ${Math.round(
    g.edgeCount / (scanMs / 1000),
  ).toLocaleString("en-US")} links/s (checksum ${checksum})`,
);

const sccMs = milliseconds(() => {
  const components = g.stronglyConnectedComponents();
  if (components.length === 0) {
    throw new Error("unreachable");
  }
});
console.log(`SCC + condensation: ${sccMs.toFixed(1)} ms`);

const bowTieMs = milliseconds(() => {
  bowTie(g);
});
console.log(`bow-tie decomposition: ${bowTieMs.toFixed(1)} ms`);

const reachQueries = 20_000;
let reachableCount = 0;
const reachMs = milliseconds(() => {
  for (let query = 0; query < reachQueries; query++) {
    const from = Math.floor(random() * g.pageCount);
    const to = Math.floor(random() * g.pageCount);
    if (g.reachable(from, to)) {
      reachableCount++;
    }
  }
});
console.log(
  `reachability: ${reachQueries.toLocaleString("en-US")} queries in ${reachMs.toFixed(
    1,
  )} ms (${reachableCount.toLocaleString("en-US")} true)`,
);

const ranks = pageRank(g, { damping: 0.85, tolerance: 1e-8, maxIterations: 100 });
console.log(
  `PageRank: ${ranks.iterations} iterations, converged=${ranks.converged}, residual=${ranks.residual.toExponential(2)}`,
);

const hitsMs = milliseconds(() => {
  hits(g, { tolerance: 1e-6, maxIterations: 15 });
});
console.log(`HITS: 15-iteration cap in ${hitsMs.toFixed(1)} ms`);

const updateCount = 5000;
const updatePages = Math.min(g.pageCount, 4000);
const updateMs = milliseconds(() => {
  for (let step = 0; step < updateCount; step++) {
    const from = Math.floor(random() * updatePages);
    const to = Math.floor(random() * g.pageCount);
    if (step % 3 === 0) {
      if (!g.hasEdge(from, to)) {
        g.addEdge(from, to);
      }
    } else if (g.hasEdge(from, to)) {
      g.deleteEdge(from, to);
    }
  }
});
console.log(
  `link updates: ${updateCount.toLocaleString("en-US")} ops in ${updateMs.toFixed(
    1,
  )} ms (${Math.round(updateCount / (updateMs / 1000)).toLocaleString("en-US")}/s), delta=${g.deltaSize}`,
);

const flushMs = milliseconds(() => {
  g.flush();
});
console.log(
  `delta merge: ${flushMs.toFixed(1)} ms, ${g.bitsPerEdge().toFixed(2)} bits/edge after merge, valid=${g.validate()}`,
);
