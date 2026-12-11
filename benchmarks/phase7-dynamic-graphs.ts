import {
  DecrementalForestConnectivity,
  DynamicAPSP,
  DynamicConnectivity,
  DynamicMSF,
  IncrementalConnectivity,
  IncrementalSSSP,
} from "../src/index.ts";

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

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function run(): void {
  const random = seeded(0x29_be_ef);
  let sink = 0;

  console.log("\nPart 29 dynamic graphs");

  {
    const count = 5_000;
    const graph = new IncrementalConnectivity();
    for (let vertex = 0; vertex < count; vertex++) {
      graph.addVertex(vertex);
    }
    const addMs = milliseconds(() => {
      for (let edge = 0; edge < 20_000; edge++) {
        graph.addEdge(
          randomInt(random, 0, count - 1),
          randomInt(random, 0, count - 1),
        );
      }
    });
    const queryMs = milliseconds(() => {
      for (let query = 0; query < 100_000; query++) {
        sink += graph.connected(
          randomInt(random, 0, count - 1),
          randomInt(random, 0, count - 1),
        )
          ? 1
          : 0;
      }
    });
    const validateMs = milliseconds(() => {
      if (graph.validate() !== true) {
        throw new Error("IncrementalConnectivity failed validation");
      }
    });
    console.log(`\nIncrementalConnectivity n=${count}, 20k adds, 100k queries, sink=${sink % 7}`);
    console.table([
      {
        "add ms": addMs.toFixed(1),
        "query ms": queryMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
        components: graph.componentCount,
      },
    ]);
  }

  {
    const count = 1_500;
    const graph = new DecrementalForestConnectivity();
    const edges: Array<[number, number]> = [];
    for (let vertex = 0; vertex < count; vertex++) {
      graph.addVertex(vertex);
    }
    for (let edge = 0; edge < 8_000; edge++) {
      const from = randomInt(random, 0, count - 1);
      const to = randomInt(random, 0, count - 1);
      if (from === to) {
        continue;
      }
      graph.addEdge(from, to);
      edges.push([from, to]);
    }
    const deleteMs = milliseconds(() => {
      for (let deletion = 0; deletion < 1_500; deletion++) {
        const index = randomInt(random, 0, edges.length - 1);
        const [from, to] = edges[index];
        graph.removeEdge(from, to);
      }
    });
    const queryMs = milliseconds(() => {
      for (let query = 0; query < 50_000; query++) {
        sink += graph.connected(
          randomInt(random, 0, count - 1),
          randomInt(random, 0, count - 1),
        )
          ? 1
          : 0;
      }
    });
    const validateMs = milliseconds(() => {
      if (graph.validate() !== true) {
        throw new Error("DecrementalForestConnectivity failed validation");
      }
    });
    console.log(`\nDecrementalForestConnectivity n=${count}, 1.5k deletes, 50k queries, sink=${sink % 7}`);
    console.table([
      {
        "delete ms": deleteMs.toFixed(1),
        "query ms": queryMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
        components: graph.componentCount,
      },
    ]);
  }

  {
    const count = 1_000;
    const graph = new DynamicConnectivity();
    const edges: Array<[number, number]> = [];
    for (let vertex = 0; vertex < count; vertex++) {
      graph.addVertex(vertex);
    }
    const addMs = milliseconds(() => {
      for (let edge = 0; edge < 6_000; edge++) {
        const from = randomInt(random, 0, count - 1);
        const to = randomInt(random, 0, count - 1);
        if (from === to) {
          continue;
        }
        graph.addEdge(from, to);
        edges.push([from, to]);
      }
    });
    const removeMs = milliseconds(() => {
      for (let deletion = 0; deletion < 2_000; deletion++) {
        const index = randomInt(random, 0, edges.length - 1);
        const [from, to] = edges[index];
        graph.removeEdge(from, to);
      }
    });
    const queryMs = milliseconds(() => {
      for (let query = 0; query < 50_000; query++) {
        sink += graph.connected(
          randomInt(random, 0, count - 1),
          randomInt(random, 0, count - 1),
        )
          ? 1
          : 0;
      }
    });
    const validateMs = milliseconds(() => {
      if (graph.validate() !== true) {
        throw new Error("DynamicConnectivity failed validation");
      }
    });
    console.log(`\nDynamicConnectivity n=${count}, 6k adds, 2k deletes, 50k queries, sink=${sink % 7}`);
    console.table([
      {
        "add ms": addMs.toFixed(1),
        "remove ms": removeMs.toFixed(1),
        "query ms": queryMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
        components: graph.componentCount,
      },
    ]);
  }

  {
    const count = 800;
    const graph = new DynamicMSF();
    const edges: Array<[number, number]> = [];
    for (let vertex = 0; vertex < count; vertex++) {
      graph.addVertex(vertex);
    }
    const addMs = milliseconds(() => {
      for (let edge = 0; edge < 4_000; edge++) {
        const from = randomInt(random, 0, count - 1);
        const to = randomInt(random, 0, count - 1);
        if (from === to) {
          continue;
        }
        graph.addEdge(from, to, randomInt(random, 1, 1_000));
        edges.push([from, to]);
      }
    });
    const removeMs = milliseconds(() => {
      for (let deletion = 0; deletion < 1_000; deletion++) {
        const index = randomInt(random, 0, edges.length - 1);
        const [from, to] = edges[index];
        graph.removeEdge(from, to);
      }
    });
    const forestMs = milliseconds(() => {
      for (const edge of graph.forestEdges()) {
        sink += edge.weight;
      }
    });
    const validateMs = milliseconds(() => {
      if (graph.validate() !== true) {
        throw new Error("DynamicMSF failed validation");
      }
    });
    console.log(`\nDynamicMSF n=${count}, 4k adds, 1k deletes, sink=${sink % 7}`);
    console.table([
      {
        "add ms": addMs.toFixed(1),
        "remove ms": removeMs.toFixed(1),
        "forest scan ms": forestMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
        weight: graph.weight,
      },
    ]);
  }

  {
    const count = 140;
    const graph = new IncrementalSSSP();
    for (let vertex = 0; vertex < count; vertex++) {
      graph.addVertex(vertex);
    }
    let insertMs = 0;
    let queryMs = 0;
    for (let edge = 0; edge < 500; edge++) {
      const from = randomInt(random, 0, count - 1);
      const to = randomInt(random, 0, count - 1);
      if (from === to) {
        continue;
      }
      insertMs += milliseconds(() => {
        graph.addEdge(from, to, randomInt(random, 1, 50));
      });
      if (edge % 25 === 0) {
        queryMs += milliseconds(() => {
          for (let query = 0; query < 2_000; query++) {
            const distance = graph.distance(
              randomInt(random, 0, count - 1),
              randomInt(random, 0, count - 1),
            );
            if (Number.isFinite(distance)) {
              sink += distance % 3;
            }
          }
        });
      }
    }
    const validateMs = milliseconds(() => {
      if (graph.validate() !== true) {
        throw new Error("IncrementalSSSP failed validation");
      }
    });
    console.log(`\nIncrementalSSSP n=${count}, 500 inserts, 40k queries, sink=${sink % 7}`);
    console.table([
      {
        "insert ms": insertMs.toFixed(1),
        "query ms": queryMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
      },
    ]);
  }

  {
    const count = 90;
    const graph = new DynamicAPSP();
    for (let vertex = 0; vertex < count; vertex++) {
      graph.addVertex(vertex);
    }
    const active: Array<[number, number]> = [];
    const updateMs = milliseconds(() => {
      for (let step = 0; step < 240; step++) {
        if (step % 4 !== 3 || active.length === 0) {
          const from = randomInt(random, 0, count - 1);
          const to = randomInt(random, 0, count - 1);
          if (from === to) {
            continue;
          }
          graph.addEdge(from, to, randomInt(random, 1, 30));
          active.push([from, to]);
        } else {
          const index = randomInt(random, 0, active.length - 1);
          const [from, to] = active[index];
          graph.removeEdge(from, to);
        }
      }
    });
    const rebuildMs = milliseconds(() => {
      const distance = graph.distance(0, count - 1);
      if (Number.isFinite(distance)) {
        sink += distance % 3;
      }
    });
    const queryMs = milliseconds(() => {
      for (let query = 0; query < 20_000; query++) {
        const distance = graph.distance(
          randomInt(random, 0, count - 1),
          randomInt(random, 0, count - 1),
        );
        if (Number.isFinite(distance)) {
          sink += distance % 3;
        }
      }
    });
    console.log(`\nDynamicAPSP n=${count}, 240 updates, 20k queries, sink=${sink % 7}`);
    console.table([
      {
        "updates ms": updateMs.toFixed(1),
        "deferred rebuild ms": rebuildMs.toFixed(1),
        "query ms": queryMs.toFixed(1),
      },
    ]);
  }
}

run();
