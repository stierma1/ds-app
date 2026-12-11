import { resolveComparator } from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import type { SimulatedBlockModel } from "./block-model.ts";
import type { FunnelSortOptions } from "./types.ts";

/** Sub-arrays at most this long are insertion-sorted. */
const BASE_CASE = 16;

/** Block-model address spaces: the working array, funnel buffers, and the merge output. */
const WORK_REGION = 0;
const BUFFER_REGION = 1;
const OUTPUT_REGION = 2;

interface SortContext<T> {
  readonly compare: Comparator<T>;
  readonly model: SimulatedBlockModel | undefined;
  readonly work: T[];
  readonly output: T[];
}

function insertionSort<T>(context: SortContext<T>, lo: number, hi: number): void {
  const { work, compare, model } = context;
  for (let index = lo + 1; index < hi; index++) {
    model?.access(index, WORK_REGION);
    const value = work[index] as T;
    let position = index - 1;
    while (position >= lo) {
      model?.access(position, WORK_REGION);
      if (compare(work[position] as T, value) <= 0) {
        break;
      }
      work[position + 1] = work[position] as T;
      position--;
    }
    work[position + 1] = value;
  }
}

/**
 * A lazy `k`-funnel: a complete binary tree of two-way mergers over `k` sorted
 * runs. Every edge between two mergers carries a buffer; following the van Emde
 * Boas split of a subtree with `2^h` leaves into a top tree of height
 * `ceil(h/2)` and bottom trees, the buffers on the split edges hold
 * `ceil(2^(1.5 h))` elements, and all buffers are laid out recursively (top
 * tree, then each bottom buffer followed by its bottom tree). A merger fills its
 * output buffer completely before returning, refilling an input buffer only
 * when it runs dry, so a `k`-funnel costs `O(k + (m/B) log_{M/B} k)` transfers
 * to merge `m` elements under the tall-cache assumption.
 */
class Funnel<T> {
  private readonly leafBase: number;
  private readonly bufferStart: Int32Array;
  private readonly bufferCapacity: Int32Array;
  private readonly head: Int32Array;
  private readonly tail: Int32Array;
  private readonly finished: Uint8Array;
  private readonly buffers: T[];
  private readonly runPosition: Int32Array;
  private readonly runEnd: Int32Array;

  private readonly context: SortContext<T>;

  constructor(
    context: SortContext<T>,
    runs: ReadonlyArray<readonly [number, number]>,
  ) {
    this.context = context;
    let leaves = 2;
    let height = 1;
    while (leaves < runs.length) {
      leaves *= 2;
      height++;
    }
    this.leafBase = leaves - 1;
    const internal = leaves - 1;
    this.bufferStart = new Int32Array(internal);
    this.bufferCapacity = new Int32Array(internal);
    this.head = new Int32Array(internal);
    this.tail = new Int32Array(internal);
    this.finished = new Uint8Array(internal);
    this.runPosition = new Int32Array(leaves);
    this.runEnd = new Int32Array(leaves);
    for (let run = 0; run < runs.length; run++) {
      const [start, end] = runs[run] as readonly [number, number];
      this.runPosition[run] = start;
      this.runEnd[run] = end;
    }
    let offset = 0;
    const layout = (node: number, levels: number): void => {
      if (levels <= 1) {
        return;
      }
      const top = Math.ceil(levels / 2);
      const bottom = levels - top;
      layout(node, top);
      const size = Math.ceil(2 ** (1.5 * levels));
      const width = 2 ** top;
      const first = (node + 1) * width - 1;
      for (let index = 0; index < width; index++) {
        const root = first + index;
        this.bufferStart[root] = offset;
        this.bufferCapacity[root] = size;
        offset += size;
        layout(root, bottom);
      }
    };
    layout(0, height);
    this.buffers = new Array(offset);
  }

  /** Merges every run into `context.output[lo..)`. */
  run(lo: number): void {
    this.fill(0, lo);
  }

  /** True when `child` (internal node or leaf run) has an element ready. */
  private ready(child: number): boolean {
    if (child >= this.leafBase) {
      const run = child - this.leafBase;
      return (this.runPosition[run] as number) < (this.runEnd[run] as number);
    }
    if ((this.head[child] as number) < (this.tail[child] as number)) {
      return true;
    }
    if (this.finished[child] === 1) {
      return false;
    }
    this.head[child] = 0;
    this.tail[child] = 0;
    this.fill(child, 0);
    return (this.tail[child] as number) > 0;
  }

  private peek(child: number): T {
    const model = this.context.model;
    if (child >= this.leafBase) {
      const position = this.runPosition[child - this.leafBase] as number;
      model?.access(position, WORK_REGION);
      return this.context.work[position] as T;
    }
    const address = (this.bufferStart[child] as number) + (this.head[child] as number);
    model?.access(address, BUFFER_REGION);
    return this.buffers[address] as T;
  }

  private advance(child: number): void {
    if (child >= this.leafBase) {
      this.runPosition[child - this.leafBase]++;
    } else {
      this.head[child]++;
    }
  }

  /**
   * Fills `node`'s output: its buffer for an inner merger (until full or the
   * inputs are exhausted), or `context.output` from `outputStart` for the root.
   */
  private fill(node: number, outputStart: number): void {
    const { compare, model, output } = this.context;
    const left = 2 * node + 1;
    const right = left + 1;
    const isRoot = node === 0;
    const capacity = isRoot ? Number.POSITIVE_INFINITY : (this.bufferCapacity[node] as number);
    const base = isRoot ? outputStart : (this.bufferStart[node] as number);
    let written = isRoot ? 0 : (this.tail[node] as number);
    while (written < capacity) {
      const leftReady = this.ready(left);
      const rightReady = this.ready(right);
      let source: number;
      if (leftReady && rightReady) {
        // Ties go left, which keeps the merge stable.
        source = compare(this.peek(left), this.peek(right)) <= 0 ? left : right;
      } else if (leftReady) {
        source = left;
      } else if (rightReady) {
        source = right;
      } else {
        if (!isRoot) {
          this.finished[node] = 1;
        }
        break;
      }
      const value = this.peek(source);
      this.advance(source);
      if (isRoot) {
        model?.access(base + written, OUTPUT_REGION);
        output[base + written] = value;
      } else {
        model?.access(base + written, BUFFER_REGION);
        this.buffers[base + written] = value;
      }
      written++;
    }
    if (!isRoot) {
      this.tail[node] = written;
    }
  }
}

function sortRange<T>(context: SortContext<T>, lo: number, hi: number): void {
  const count = hi - lo;
  if (count <= BASE_CASE) {
    insertionSort(context, lo, hi);
    return;
  }
  // n^(1/3) runs of n^(2/3) elements, merged by an n^(1/3)-funnel.
  const runCount = Math.max(2, Math.ceil(Math.cbrt(count)));
  const runLength = Math.ceil(count / runCount);
  const runs: Array<[number, number]> = [];
  for (let start = lo; start < hi; start += runLength) {
    const end = Math.min(start + runLength, hi);
    sortRange(context, start, end);
    runs.push([start, end]);
  }
  new Funnel(context, runs).run(lo);
  const { work, output, model } = context;
  for (let index = lo; index < hi; index++) {
    model?.access(index, OUTPUT_REGION);
    model?.access(index, WORK_REGION);
    work[index] = output[index] as T;
  }
}

/**
 * Lazy funnel sort (Frigo, Leiserson, Prokop, and Ramachandran; lazy form by
 * Brodal and Fagerberg): splits the input into `n^(1/3)` contiguous runs of
 * `n^(2/3)` elements, sorts each recursively, and merges them with an
 * `n^(1/3)`-funnel (see {@link Funnel}). No cache parameter is consulted; the
 * sort makes `O((n/B) log_{M/B}(n/B))` memory transfers under the tall-cache
 * assumption and `O(n log n)` comparisons.
 *
 * Stable, and matches `Array.prototype.sort` with the same comparator. The
 * input is not mutated; a throwing comparator propagates its error. An optional
 * `blockModel` is told about every element access of the working array, the
 * funnel buffers, and the merge output (as separate address regions).
 */
export function funnelSort<T>(
  values: ArrayLike<T>,
  compare?: Comparator<T>,
  options: FunnelSortOptions = {},
): T[] {
  const resolved = resolveComparator(compare);
  const model = options.blockModel;
  const work: T[] = new Array(values.length);
  for (let index = 0; index < values.length; index++) {
    model?.access(index, WORK_REGION);
    work[index] = values[index] as T;
  }
  const context: SortContext<T> = {
    compare: resolved,
    model,
    work,
    output: new Array(values.length),
  };
  sortRange(context, 0, work.length);
  return work;
}
