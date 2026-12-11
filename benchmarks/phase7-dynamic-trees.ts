import {
  EulerTourTree,
  LinkCutTree,
  TopTree,
} from "../src/index.ts";
import type { DynamicTreeOptions, NodeId } from "../src/index.ts";

const options: DynamicTreeOptions<number, number> = {
  measure: (value) => value,
  combine: (a, b) => a + b,
  identity: 0,
  inverse: (value) => -value,
  apply: (aggregate, delta, count) => aggregate + delta * count,
  compose: (first, second) => first + second,
};

/** A non-invertible monoid: subtree aggregates use the per-node virtual splay trees. */
const minOptions: DynamicTreeOptions<number, number> = {
  measure: (value) => value,
  combine: (a, b) => Math.min(a, b),
  identity: Infinity,
  apply: (aggregate, delta) => aggregate + delta,
  compose: (first, second) => first + second,
};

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

interface Build {
  ids: NodeId[];
  buildMs: number;
}

function buildChain(
  forest: {
    makeNode(value: number): NodeId;
    link(child: NodeId, parent: NodeId): boolean;
  },
  count: number,
): Build {
  const ids: NodeId[] = [];
  let previous: NodeId | undefined;
  const buildMs = milliseconds(() => {
    for (let index = 0; index < count; index++) {
      const node = forest.makeNode(1);
      ids.push(node);
      if (previous !== undefined) {
        forest.link(node, previous);
      }
      previous = node;
    }
  });
  return { ids, buildMs };
}

function randomPair(random: () => number, ids: readonly NodeId[]): [NodeId, NodeId] {
  return [
    ids[Math.floor(random() * ids.length)] as NodeId,
    ids[Math.floor(random() * ids.length)] as NodeId,
  ];
}

function run(): void {
  const count = 20_000;
  const queries = 2_000;
  const random = seeded(0x25_0007);
  console.log(`\nPart 25 dynamic trees, n = ${count}, ${queries} queries per operation`);

  const rows: Array<Record<string, string | number>> = [];

  const lct = new LinkCutTree<number, number>(options);
  const lctBuild = buildChain(lct, count);
  const lctPairs = Array.from({ length: queries }, () => randomPair(random, lctBuild.ids));
  const lctPathMs = milliseconds(() => {
    for (const [a, b] of lctPairs) {
      lct.pathAggregate(a, b);
    }
  });
  const lctLcaMs = milliseconds(() => {
    for (const [a, b] of lctPairs) {
      lct.lca(a, b);
    }
  });
  const lctSubtreeMs = milliseconds(() => {
    for (const [a] of lctPairs) {
      lct.subtreeAggregate(a);
      lct.subtreeSize(a);
    }
  });
  const lctEvertMs = milliseconds(() => {
    for (const [a] of lctPairs) {
      lct.evert(a);
    }
  });
  if (lct.validate() !== true) {
    throw new Error("LinkCutTree failed validation");
  }
  rows.push({
    structure: "LinkCutTree",
    "build ms": lctBuild.buildMs.toFixed(1),
    "path ms": lctPathMs.toFixed(1),
    "lca ms": lctLcaMs.toFixed(1),
    "subtree ms": lctSubtreeMs.toFixed(1),
    "reroot ms": lctEvertMs.toFixed(1),
    validate: String(lct.validate()),
  });

  const ett = new EulerTourTree<number, number>({ ...options, seed: 17 });
  const ettBuild = buildChain(ett, count);
  const ettPairs = Array.from({ length: queries }, () => randomPair(random, ettBuild.ids));
  const ettSubtreeMs = milliseconds(() => {
    for (const [a] of ettPairs) {
      ett.subtreeAggregate(a);
      ett.subtreeSize(a);
    }
  });
  const ettRerootMs = milliseconds(() => {
    for (const [a] of ettPairs) {
      ett.reroot(a);
    }
  });
  if (ett.validate() !== true) {
    throw new Error("EulerTourTree failed validation");
  }
  rows.push({
    structure: "EulerTourTree",
    "build ms": ettBuild.buildMs.toFixed(1),
    "path ms": "-",
    "lca ms": "-",
    "subtree ms": ettSubtreeMs.toFixed(1),
    "reroot ms": ettRerootMs.toFixed(1),
    validate: String(ett.validate()),
  });

  const top = new TopTree<number, number>(options);
  const topBuild = buildChain(top, count);
  const topPairs = Array.from({ length: queries }, () => randomPair(random, topBuild.ids));
  const topPathMs = milliseconds(() => {
    for (const [a, b] of topPairs) {
      top.pathAggregate(a, b);
    }
  });
  const topSubtreeMs = milliseconds(() => {
    for (const [a] of topPairs) {
      top.subtreeAggregate(a);
      top.subtreeSize(a);
    }
  });
  const topUpdateMs = milliseconds(() => {
    for (const [a, b] of topPairs) {
      top.pathUpdate(a, b, 1);
    }
  });
  if (top.validate() !== true) {
    throw new Error("TopTree failed validation");
  }
  rows.push({
    structure: "TopTree",
    "build ms": topBuild.buildMs.toFixed(1),
    "path ms": topPathMs.toFixed(1),
    "lca ms": "-",
    "subtree ms": topSubtreeMs.toFixed(1),
    "reroot ms": topUpdateMs.toFixed(1) + " (update)",
    validate: String(top.validate()),
  });

  const minTop = new TopTree<number, number>(minOptions);
  const minBuild = buildChain(minTop, count);
  const minPairs = Array.from({ length: queries }, () => randomPair(random, minBuild.ids));
  const minPathMs = milliseconds(() => {
    for (const [a, b] of minPairs) {
      minTop.pathAggregate(a, b);
    }
  });
  const minSubtreeMs = milliseconds(() => {
    for (const [a] of minPairs) {
      minTop.subtreeAggregate(a);
      minTop.subtreeSize(a);
    }
  });
  const minUpdateMs = milliseconds(() => {
    for (const [a, b] of minPairs) {
      minTop.pathUpdate(a, b, 1);
    }
  });
  if (minTop.validate() !== true) {
    throw new Error("TopTree (min) failed validation");
  }
  rows.push({
    structure: "TopTree (min, no inverse)",
    "build ms": minBuild.buildMs.toFixed(1),
    "path ms": minPathMs.toFixed(1),
    "lca ms": "-",
    "subtree ms": minSubtreeMs.toFixed(1),
    "reroot ms": minUpdateMs.toFixed(1) + " (update)",
    validate: String(minTop.validate()),
  });

  console.table(rows);
}

run();
