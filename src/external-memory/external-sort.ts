import { resolveComparator } from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import { resolveExternalOptions, TransferCounter } from "./util.ts";
import type { BlockStore, ExternalOptions } from "./types.ts";

interface Decoration<T> {
  readonly value: T;
  readonly index: number;
}

/**
 * Stable external merge sort. The input is cut into runs of at most `M`
 * elements, each run is sorted in memory, and the runs are merged
 * `floor(M / B)` at a time until one run remains. Every run read and output
 * write is counted through the block store, so the measured transfers follow
 * `O((n / B) log_{M/B}(n / B))`.
 *
 * Ties are resolved by original position, matching a stable in-memory sort with
 * the same comparator.
 */
export function externalSort<T>(
  values: Iterable<T>,
  compare: Comparator<T>,
  options: ExternalOptions | BlockStore,
): T[] {
  const comparator = resolveComparator(compare);
  const store = resolveExternalOptions(options).store;
  const input = Array.from(values);
  const decorated: Decoration<T>[] = input.map((value, index) => ({
    value,
    index,
  }));
  const order = (left: Decoration<T>, right: Decoration<T>): number =>
    comparator(left.value, right.value) || left.index - right.index;
  const transfers = new TransferCounter(store);
  const blockSize = store.blockSize;
  const memorySize = Math.max(store.blockSize, store.memorySize);
  const blockCount = (length: number): number =>
    length === 0 ? 0 : Math.ceil(length / blockSize);

  if (decorated.length <= memorySize) {
    transfers.read(blockCount(decorated.length));
    decorated.sort(order);
    transfers.write(blockCount(decorated.length));
    return decorated.map((entry) => entry.value);
  }

  let runs: Decoration<T>[][] = [];
  for (let start = 0; start < decorated.length; start += memorySize) {
    const run = decorated.slice(start, start + memorySize);
    transfers.read(blockCount(run.length));
    run.sort(order);
    transfers.write(blockCount(run.length));
    runs.push(run);
  }

  const fanIn = Math.max(2, Math.floor(memorySize / blockSize));
  while (runs.length > 1) {
    const merged: Decoration<T>[][] = [];
    for (let start = 0; start < runs.length; start += fanIn) {
      const group = runs.slice(start, start + fanIn);
      const total = group.reduce((sum, run) => sum + run.length, 0);
      transfers.read(blockCount(total));
      const output = mergeRuns(group, order);
      transfers.write(blockCount(total));
      merged.push(output);
    }
    runs = merged;
  }
  return (runs[0] ?? []).map((entry) => entry.value);
}

function mergeRuns<T>(
  runs: ReadonlyArray<ReadonlyArray<Decoration<T>>>,
  compare: (left: Decoration<T>, right: Decoration<T>) => number,
): Decoration<T>[] {
  if (runs.length === 1) {
    return (runs[0] as ReadonlyArray<Decoration<T>>).slice();
  }
  const positions = new Array<number>(runs.length).fill(0);
  let total = 0;
  for (const run of runs) {
    total += run.length;
  }
  const output: Decoration<T>[] = new Array<Decoration<T>>(total);
  for (let index = 0; index < total; index++) {
    let best = -1;
    for (let run = 0; run < runs.length; run++) {
      const position = positions[run] as number;
      const source = runs[run] as ReadonlyArray<Decoration<T>>;
      if (position >= source.length) {
        continue;
      }
      if (
        best < 0 ||
        compare(
          source[position] as Decoration<T>,
          (runs[best] as ReadonlyArray<Decoration<T>>)[
            positions[best] as number
          ] as Decoration<T>,
        ) < 0
      ) {
        best = run;
      }
    }
    const source = runs[best] as ReadonlyArray<Decoration<T>>;
    const position = positions[best] as number;
    output[index] = source[position] as Decoration<T>;
    positions[best] = position + 1;
  }
  return output;
}
