import { AdjacencyList, dijkstra } from "../src/graphs/index.ts";
import type { Graph } from "../src/graphs/index.ts";
import {
  buildSpanner,
  landmarkOracle,
  ThorupZwickOracle,
} from "../src/distance-oracles/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function randomInt(random: () => number, min: number, max: number): number {
  return min + Math.floor(random() * (max - min + 1));
}

function connectedGraph(
  order: number,
  extraProbability: number,
  seed: number,
): Graph {
  const random = seeded(seed);
  const graph = new AdjacencyList(false);
  for (let vertex = 0; vertex < order; vertex++) {
    graph.addVertex(vertex);
  }
  for (let vertex = 0; vertex + 1 < order; vertex++) {
    graph.addEdge(vertex, vertex + 1, randomInt(random, 1, 10));
  }
  for (let from = 0; from < order; from++) {
    for (let to = from + 2; to < order; to++) {
      if (random() < extraProbability) {
        graph.addEdge(from, to, randomInt(random, 1, 25));
      }
    }
  }
  return graph;
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function spannerStretchWithin(
  graph: Graph,
  edges: ReturnType<typeof buildSpanner>,
  stretch: number,
  samples: number,
  random: () => number,
): boolean {
  const spanner = new AdjacencyList(false);
  for (const vertex of graph.vertices()) {
    spanner.addVertex(vertex);
  }
  for (const edge of edges) {
    spanner.addEdge(edge.from, edge.to, edge.weight);
  }
  const order = graph.order;
  for (let sample = 0; sample < samples; sample++) {
    const source = randomInt(random, 0, order - 1);
    const truth = dijkstra(graph, source);
    const approximate = dijkstra(spanner, source);
    for (let target = 0; target < order; target += 7) {
      const exact = truth.get(target) as number;
      const actual = approximate.get(target) as number;
      if (exact === Number.POSITIVE_INFINITY) {
        continue;
      }
      if (actual > stretch * exact + 1e-9) {
        return false;
      }
    }
  }
  return true;
}

function run(): void {
  console.log("\nPart 36 distance-oracles");
  const random = seeded(0x36_00_36);

  {
    const graph = connectedGraph(400, 0.02, 0x361);
    const rows: Record<string, string>[] = [];
    for (const k of [1, 2, 3, 4]) {
      let oracle: ThorupZwickOracle | undefined;
      const buildMs = milliseconds(() => {
        oracle = new ThorupZwickOracle(graph, { k, rng: 36 + k });
      });
      if (oracle === undefined) {
        continue;
      }
      let sink = 0;
      const queryMs = milliseconds(() => {
        for (let query = 0; query < 20_000; query++) {
          sink += oracle!.distance(
            randomInt(random, 0, 399),
            randomInt(random, 0, 399),
          );
        }
      });
      rows.push({
        k: String(k),
        "build ms": buildMs.toFixed(2),
        "query us": ((queryMs / 20_000) * 1000).toFixed(3),
        "space pairs": String(oracle.spaceEstimate),
        "sink": String(Math.round(sink)),
      });
    }
    console.log("\nThorup-Zwick oracle, n=400, m~" + graph.size);
    console.table(rows);
  }

  {
    const graph = connectedGraph(120, 0.12, 0x362);
    const rows: Record<string, string>[] = [];
    for (const k of [2, 3]) {
      const greedyStart = performance.now();
      const greedy = buildSpanner(graph, k, { algorithm: "greedy" });
      const greedyMs = performance.now() - greedyStart;
      const baswanaStart = performance.now();
      const baswana = buildSpanner(graph, k, {
        algorithm: "baswana-sen",
        rng: 360 + k,
      });
      const baswanaMs = performance.now() - baswanaStart;
      rows.push({
        k: String(k),
        "greedy ms": greedyMs.toFixed(2),
        "greedy edges": String(greedy.length),
        "baswana ms": baswanaMs.toFixed(2),
        "baswana edges": String(baswana.length),
        stretch: spannerStretchWithin(graph, baswana, 2 * k - 1, 20, random)
          ? "ok"
          : "FAILED",
      });
    }
    console.log("\nSpanners, n=120, m=" + graph.size);
    console.table(rows);
  }

  {
    const graph = connectedGraph(2_000, 0.003, 0x363);
    const rows: Record<string, string>[] = [];
    for (const landmarks of [2, 4, 8, 16]) {
      const chosen: number[] = [];
      for (let index = 0; index < landmarks; index++) {
        chosen.push(Math.floor((index + 0.5) * (graph.order / landmarks)));
      }
      let oracle: ReturnType<typeof landmarkOracle> | undefined;
      const buildMs = milliseconds(() => {
        oracle = landmarkOracle(graph, chosen);
      });
      if (oracle === undefined) {
        continue;
      }
      let sink = 0;
      const queryMs = milliseconds(() => {
        for (let query = 0; query < 20_000; query++) {
          sink += oracle!.distance(
            randomInt(random, 0, graph.order - 1),
            randomInt(random, 0, graph.order - 1),
          );
        }
      });
      rows.push({
        landmarks: String(landmarks),
        "build ms": buildMs.toFixed(2),
        "query us": ((queryMs / 20_000) * 1_000).toFixed(3),
        "space": String(oracle.spaceEstimate),
        sink: String(Math.round(sink)),
      });
    }
    console.log("\nLandmark bounds, n=2000, m=" + graph.size);
    console.table(rows);
  }
}

run();
