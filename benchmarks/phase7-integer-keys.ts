import {
  FusionTree,
  IntegerPriorityQueue,
  VanEmdeBoasTree,
  XFastTrie,
  YFastTrie,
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
  const random = seeded(0x27_0007);
  console.log("\nPart 27 integer keys");

  const bits = 20;
  const universe = 2 ** bits;
  const count = 100_000;
  const keys: number[] = [];
  const keySet = new Set<number>();
  while (keys.length < count) {
    const key = randomInt(random, 0, universe - 1);
    if (!keySet.has(key)) {
      keySet.add(key);
      keys.push(key);
    }
  }
  const probes = Array.from({ length: 100_000 }, () =>
    randomInt(random, 0, universe - 1));
  let sink = 0;

  for (const [name, MapType] of [
    ["VanEmdeBoasTree", VanEmdeBoasTree],
    ["XFastTrie", XFastTrie],
    ["YFastTrie", YFastTrie],
  ] as const) {
    let map!: VanEmdeBoasTree<string> | XFastTrie<string> | YFastTrie<string>;
    const buildMs = milliseconds(() => {
      map = new MapType<string>({ bits });
      for (let index = 0; index < keys.length; index++) {
        map.set(keys[index] as number, `v${index}`);
      }
    });
    const getMs = milliseconds(() => {
      for (const key of probes) {
        sink += map.get(key) === undefined ? 0 : 1;
      }
    });
    const predecessorMs = milliseconds(() => {
      for (const key of probes) {
        sink += map.predecessor(key)?.[0] ?? 0;
      }
    });
    const successorMs = milliseconds(() => {
      for (const key of probes) {
        sink += map.successor(key)?.[0] ?? 0;
      }
    });
    const validateMs = milliseconds(() => {
      if (map.validate() !== true) {
        throw new Error(`${name} failed validation`);
      }
    });
    const deleteMs = milliseconds(() => {
      for (let index = 0; index < keys.length; index += 2) {
        sink += map.delete(keys[index] as number) ? 1 : 0;
      }
    });
    console.log(`\n${name} n=${count}, U=2^${bits}, 100k get/pred/succ probes, sink=${sink % 7}`);
    console.table([
      {
        "build ms": buildMs.toFixed(1),
        "get ms": getMs.toFixed(1),
        "pred ms": predecessorMs.toFixed(1),
        "succ ms": successorMs.toFixed(1),
        "delete half ms": deleteMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
      },
    ]);
  }

  const sample = keys.slice(0, 50_000);
  let fusion!: FusionTree<string>;
  const fusionBuildMs = milliseconds(() => {
    fusion = FusionTree.fromEntries(
      sample.map((key, index): [number, string] => [key, `v${index}`]),
      { bits },
    );
  });
  const fusionGetMs = milliseconds(() => {
    for (const key of probes) {
      sink += fusion.get(key) === undefined ? 0 : 1;
    }
  });
  const fusionPredMs = milliseconds(() => {
    for (const key of probes) {
      sink += fusion.predecessor(key)?.[0] ?? 0;
    }
  });
  console.log(`\nFusionTree n=${sample.length}, static reference, sink=${sink % 7}`);
  console.table([
    {
      "build ms": fusionBuildMs.toFixed(1),
      "get ms": fusionGetMs.toFixed(1),
      "pred ms": fusionPredMs.toFixed(1),
    },
  ]);

  const queueCount = 200_000;
  let queue!: IntegerPriorityQueue;
  const queueBuildMs = milliseconds(() => {
    queue = new IntegerPriorityQueue({ bits });
    for (let index = 0; index < queueCount; index++) {
      queue.push(randomInt(random, 0, universe - 1));
    }
  });
  const decreaseMs = milliseconds(() => {
    for (let index = 0; index < 5_000; index++) {
      const key = randomInt(random, 1, universe - 1);
      sink += queue.decreaseKey(key, key - 1) ? 1 : 0;
    }
  });
  const popMs = milliseconds(() => {
    while (queue.pop() !== undefined) {
      sink++;
    }
  });
  console.log(`\nIntegerPriorityQueue ${queueCount} pushes, sink=${sink % 7}`);
  console.table([
    {
      "build ms": queueBuildMs.toFixed(1),
      "decrease 5k ms": decreaseMs.toFixed(1),
      "pop all ms": popMs.toFixed(1),
    },
  ]);
}

run();
