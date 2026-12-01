import { PlanarGraph, buildTrapezoidalMap } from "../src/index.ts";
import type { Point } from "../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function makeGrid(size: number): PlanarGraph {
  const graph = new PlanarGraph();
  const ids: number[][] = [];
  for (let y = 0; y < size; y++) {
    ids.push([]);
    for (let x = 0; x < size; x++) {
      ids[y].push(graph.addVertex(x, y));
    }
  }
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (x + 1 < size) {
        graph.addEdge(ids[y][x] as number, ids[y][x + 1] as number);
      }
      if (y + 1 < size) {
        graph.addEdge(ids[y][x] as number, ids[y + 1][x] as number);
      }
    }
  }
  return graph;
}

function gridSegments(size: number): Array<[Point, Point]> {
  const segments: Array<[Point, Point]> = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (x + 1 < size) {
        segments.push([
          [x, y],
          [x + 1, y],
        ]);
      }
      if (y + 1 < size) {
        segments.push([
          [x, y],
          [x, y + 1],
        ]);
      }
    }
  }
  return segments;
}

function run(size: number): void {
  const random = seeded(size * 7919);
  const queries: Point[] = [];
  for (let index = 0; index < 1_000; index++) {
    queries.push([
      random() * (size - 1),
      random() * (size - 1),
    ]);
  }

  const graph = makeGrid(size);
  if (graph.validate() !== true) {
    throw new Error("grid failed validation");
  }
  if (boundedFaces(graph) !== (size - 1) * (size - 1)) {
    throw new Error("unexpected grid face count");
  }

  const naiveMs = milliseconds(() => {
    for (const query of queries) {
      graph.locate(query);
    }
  });

  const buildLocationMs = milliseconds(() => {
    graph.buildLocation({ rng: size });
  });
  const indexedMs = milliseconds(() => {
    for (const query of queries) {
      graph.locate(query);
    }
  });

  const triangulateMs = milliseconds(() => {
    const result = graph.triangulate();
    if (result.validate() !== true) {
      throw new Error("triangulation failed validation");
    }
  });

  const trapezoid = buildTrapezoidalMap(gridSegments(size), { rng: size });
  if (trapezoid.validate() !== true) {
    throw new Error("trapezoidal map failed validation");
  }
  const trapezoidMs = milliseconds(() => {
    for (const query of queries) {
      trapezoid.locate(query);
    }
  });

  const overlay = makeGrid(Math.max(2, Math.floor(size / 2)));
  const overlayMs = milliseconds(() => {
    const result = graph.overlay(overlay);
    if (result.validate() !== true) {
      throw new Error("overlay failed validation");
    }
  });

  console.table([
    {
      "grid size": `${size}x${size}`,
      "vertices": graph.vertexCount,
      "edges": graph.halfEdgeCount / 2,
      "faces": graph.faceCount,
      "locate naive ms": naiveMs.toFixed(1),
      "buildLocation ms": buildLocationMs.toFixed(1),
      "locate built ms": indexedMs.toFixed(1),
      "triangulate ms": triangulateMs.toFixed(1),
      "trapezoid locate ms": trapezoidMs.toFixed(1),
      "overlay ms": overlayMs.toFixed(1),
    },
  ]);
}

function boundedFaces(graph: PlanarGraph): number {
  return graph.faceCount - 1;
}

run(20);
run(40);
