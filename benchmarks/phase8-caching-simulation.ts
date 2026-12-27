import {
  ARCCache,
  ClockCache,
  LFUCache,
  LRUCache,
  Simulation,
  simulateMM1,
} from "../src/applications/caching-simulation/index.ts";
import type { CachePolicy } from "../src/applications/caching-simulation/index.ts";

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

function makeTrace(
  length: number,
  capacity: number,
  seed: number,
): string[] {
  const random = seeded(seed);
  const universe = Math.max(16, capacity * 8);
  const trace: string[] = [];
  for (let index = 0; index < length; index++) {
    if (index % 5000 >= 4850) {
      // Short scan burst.
      trace.push(`s${index}`);
    } else {
      const key = Math.floor(Math.pow(random(), 2.2) * universe);
      trace.push(`k${key}`);
    }
  }
  return trace;
}

function runPolicy<K>(
  policy: CachePolicy,
  trace: readonly K[],
  capacity: number,
): { elapsed: number; hitRate: number; evictions: number; valid: boolean } {
  const cache = policy === "lru"
    ? new LRUCache<K, K>({ capacity })
    : policy === "lfu"
      ? new LFUCache<K, K>({ capacity })
      : policy === "arc"
        ? new ARCCache<K, K>({ capacity })
        : new ClockCache<K, K>({ capacity });
  const elapsed = milliseconds(() => {
    for (const key of trace) {
      if (cache.get(key) === undefined) {
        cache.set(key, key);
      }
    }
  });
  const stats = cache.stats();
  return {
    elapsed,
    hitRate: stats.hitRate,
    evictions: stats.evictions,
    valid: cache.validate() === true,
  };
}

function makeEventTimes(
  count: number,
  mode: "smooth" | "bursty",
  seed: number,
): number[] {
  const random = seeded(seed);
  const times: number[] = [];
  if (mode === "smooth") {
    let time = 0;
    for (let index = 0; index < count; index++) {
      time += -Math.log(1 - random()) * 0.5;
      times.push(time);
    }
  } else {
    for (let index = 0; index < count; index++) {
      const wave = Math.floor(index / 500) * 10;
      times.push(wave + Math.pow(random(), 3) * 10);
    }
    times.sort((left, right) => left - right);
  }
  return times;
}

const requestCount = Math.max(1000, Number(process.argv[2] ?? 200_000));
const capacity = Math.max(8, Number(process.argv[3] ?? 1024));
const eventCount = Math.max(100, Number(process.argv[4] ?? 50_000));

console.log(
  `Caching-simulation benchmark: ${requestCount} requests, capacity=${capacity}, ${eventCount} events per event-list run`,
);

const trace = makeTrace(requestCount, capacity, 0xa15);
console.log("--- caches (trace replay) ---");
for (const policy of ["lru", "lfu", "arc", "clock"] as const) {
  const result = runPolicy(policy, trace, capacity);
  const rate = result.elapsed > 0
    ? requestCount / (result.elapsed / 1000)
    : Number.POSITIVE_INFINITY;
  console.log(
    `${policy.padEnd(6)} hitRate=${result.hitRate.toFixed(4)} evictions=${String(result.evictions).padStart(7)} ${result.elapsed.toFixed(1)}ms (${(rate / 1e6).toFixed(2)} Mreq/s) valid=${result.valid}`,
  );
}

console.log("--- event lists under simulation ---");
for (const eventList of ["calendar-queue", "timing-wheel", "binary-heap"] as const) {
  for (const mode of ["smooth", "bursty", "cancel-heavy"] as const) {
    const times = makeEventTimes(
      eventCount,
      mode === "bursty" ? "bursty" : "smooth",
      0xb15,
    );
    const simulation = new Simulation({ eventList, seed: 7 });
    let processed = 0;
    const elapsed = milliseconds(() => {
      for (let index = 0; index < times.length; index++) {
        const time = times[index] as number;
        const id = simulation.schedule(time, () => {
          processed++;
        });
        if (mode === "cancel-heavy" && index % 5 < 3) {
          simulation.cancel(id);
        }
      }
      simulation.run();
    });
    const rate = elapsed > 0
      ? processed / (elapsed / 1000)
      : Number.POSITIVE_INFINITY;
    console.log(
      `${eventList.padEnd(15)} ${mode.padEnd(12)} processed=${String(processed).padStart(7)} ${elapsed.toFixed(1)}ms (${(rate / 1e6).toFixed(2)} Mev/s) valid=${simulation.validate() === true}`,
    );
  }
}

console.log("--- M/M/1 queue model ---");
const queueElapsed = milliseconds(() => {
  const result = simulateMM1({
    arrivalRate: 0.7,
    serviceRate: 1,
    seed: 7,
    until: 50_000,
  });
  const analytic = result.analytic;
  console.log(
    `M/M/1 arrivals=${result.arrivals} served=${result.served} L=${result.queueLength.mean.toFixed(4)} (theory ${analytic.meanSystem.toFixed(4)}) util=${result.utilization.mean.toFixed(4)} (theory ${analytic.utilization.toFixed(4)}) valid=${result.simulation.validate() === true}`,
  );
});
console.log(`queue model wall time: ${queueElapsed.toFixed(1)}ms`);
