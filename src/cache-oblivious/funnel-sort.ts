import { resolveComparator } from "../core/index.ts";
import type { Comparator } from "../core/index.ts";

const INSERTION_THRESHOLD = 16;

function insertionSort<T>(
  values: T[],
  lo: number,
  hi: number,
  compare: Comparator<T>,
): void {
  for (let index = lo + 1; index < hi; index++) {
    const value = values[index] as T;
    let position = index - 1;
    while (position >= lo && compare(values[position] as T, value) > 0) {
      values[position + 1] = values[position] as T;
      position--;
    }
    values[position + 1] = value;
  }
}

function mergeRuns<T>(
  values: T[],
  lo: number,
  hi: number,
  runs: ReadonlyArray<{ readonly start: number; readonly end: number }>,
  compare: Comparator<T>,
): void {
  const positions = runs.map((run) => run.start);
  const heap: number[] = [];
  const less = (left: number, right: number): boolean => {
    const order = compare(
      values[positions[left] as number] as T,
      values[positions[right] as number] as T,
    );
    return order < 0 || (order === 0 && left < right);
  };
  const siftUp = (index: number): void => {
    let current = index;
    while (current > 0) {
      const parent = (current - 1) >> 1;
      if (!less(heap[current] as number, heap[parent] as number)) {
        break;
      }
      const temporary = heap[current] as number;
      heap[current] = heap[parent] as number;
      heap[parent] = temporary;
      current = parent;
    }
  };
  const siftDown = (index: number): void => {
    let current = index;
    while (true) {
      const left = current * 2 + 1;
      if (left >= heap.length) {
        break;
      }
      const right = left + 1;
      let smallest = left;
      if (right < heap.length && less(heap[right] as number, heap[left] as number)) {
        smallest = right;
      }
      if (!less(heap[smallest] as number, heap[current] as number)) {
        break;
      }
      const temporary = heap[current] as number;
      heap[current] = heap[smallest] as number;
      heap[smallest] = temporary;
      current = smallest;
    }
  };
  for (let run = 0; run < runs.length; run++) {
    if (positions[run] < runs[run].end) {
      heap.push(run);
      siftUp(heap.length - 1);
    }
  }
  const temporary: T[] = new Array(hi - lo);
  let written = 0;
  while (heap.length > 0) {
    const run = heap[0] as number;
    temporary[written++] = values[positions[run]] as T;
    positions[run]++;
    if (positions[run] >= runs[run].end) {
      const last = heap.pop() as number;
      if (heap.length > 0) {
        heap[0] = last;
        siftDown(0);
      }
    } else {
      siftDown(0);
    }
  }
  for (let index = 0; index < temporary.length; index++) {
    values[lo + index] = temporary[index] as T;
  }
}

function sortRange<T>(
  values: T[],
  lo: number,
  hi: number,
  compare: Comparator<T>,
): void {
  const count = hi - lo;
  if (count <= 1) {
    return;
  }
  if (count <= INSERTION_THRESHOLD) {
    insertionSort(values, lo, hi, compare);
    return;
  }
  const branching = Math.max(2, Math.floor(Math.sqrt(count)));
  const chunk = Math.ceil(count / branching);
  const runs: Array<{ start: number; end: number }> = [];
  for (let start = lo; start < hi; start += chunk) {
    const end = Math.min(start + chunk, hi);
    sortRange(values, start, end, compare);
    runs.push({ start, end });
  }
  mergeRuns(values, lo, hi, runs, compare);
}

/**
 * Funnel sort: splits the input into `k ≈ sqrt(n)` contiguous runs, sorts each
 * recursively, and merges them with a `k`-way tournament (a loser tree). The
 * branching factor is chosen without reference to any cache parameter, and the
 * recursion produces the funnel shape of the ideal-cache algorithm.
 *
 * O(n log n) comparisons in the worst case; matches `Array.prototype.sort` with
 * the same comparator and is stable for equal keys. The input is not mutated.
 */
export function funnelSort<T>(
  values: ArrayLike<T>,
  compare?: Comparator<T>,
): T[] {
  const resolved = resolveComparator(compare);
  const result: T[] = new Array(values.length);
  for (let index = 0; index < values.length; index++) {
    result[index] = values[index] as T;
  }
  sortRange(result, 0, result.length, resolved);
  return result;
}
