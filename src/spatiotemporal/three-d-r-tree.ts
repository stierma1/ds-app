import {
  assertDefined,
  assertInteger,
} from "../core/container.ts";
import type { Bounds, Point } from "../core/index.ts";
import {
  pointInBounds,
  validateBounds,
  validatePoint,
} from "../spatial/geometry.ts";
import { RTree } from "../r-trees/index.ts";
import {
  checkTime,
  resolveTrajectoryOptions,
} from "./geometry.ts";
import type { ResolvedCapacity } from "./geometry.ts";
import type {
  Sample,
  ThreeDRTreeOptions,
  TrajectoryIndex,
} from "./types.ts";

interface TrajectoryEntry<T> {
  id: number;
  value: T;
  samples: Sample[];
  boxes: Bounds[];
  seq: number;
}

function cloneSample(sample: Sample): Sample {
  return {
    time: sample.time,
    position: sample.position.map((coordinate) => coordinate),
  };
}

/** O(s): validates samples and returns a time-ordered defensive copy. */
function normalizeSamples(
  samples: readonly Sample[],
  dimensions: number,
): Sample[] {
  if (!Array.isArray(samples)) {
    throw new TypeError("samples must be an array");
  }
  if (samples.length === 0) {
    throw new RangeError("a trajectory needs at least one sample");
  }
  const copy: Sample[] = [];
  for (let index = 0; index < samples.length; index++) {
    const sample = samples[index];
    if (sample === null || typeof sample !== "object") {
      throw new TypeError(`samples[${index}] must be an object`);
    }
    copy.push({
      time: checkTime(sample.time, `samples[${index}].time`),
      position: validatePoint(
        sample.position,
        dimensions,
        `samples[${index}].position`,
      ),
    });
  }
  copy.sort((left, right) => left.time - right.time);
  return copy;
}

/** O(s·d): consecutive sample segment boxes in (space, time). */
function trajectoryBoxes(samples: readonly Sample[], dimensions: number): Bounds[] {
  const boxes: Bounds[] = [];
  if (samples.length === 1) {
    const sample = samples[0] as Sample;
    boxes.push({
      min: [...sample.position.map((value) => value), sample.time],
      max: [...sample.position.map((value) => value), sample.time],
    });
    return boxes;
  }
  for (let index = 1; index < samples.length; index++) {
    const previous = samples[index - 1] as Sample;
    const current = samples[index] as Sample;
    const min = new Array<number>(dimensions + 1);
    const max = new Array<number>(dimensions + 1);
    for (let axis = 0; axis < dimensions; axis++) {
      const first = previous.position[axis] as number;
      const second = current.position[axis] as number;
      min[axis] = Math.min(first, second);
      max[axis] = Math.max(first, second);
    }
    min[dimensions] = Math.min(previous.time, current.time);
    max[dimensions] = Math.max(previous.time, current.time);
    boxes.push({ min, max });
  }
  return boxes;
}

/** O(log s): position at `time`, or `undefined` outside the sampled range. */
function positionOnTrajectory(
  samples: readonly Sample[],
  time: number,
): Point | undefined {
  const first = samples[0] as Sample;
  const last = samples[samples.length - 1] as Sample;
  if (time < first.time || time > last.time) {
    return undefined;
  }
  let low = 0;
  let high = samples.length - 1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    const sample = samples[middle] as Sample;
    if (sample.time === time) {
      return sample.position;
    }
    if (sample.time < time) {
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  const before = samples[high] as Sample;
  const after = samples[low] as Sample;
  const span = after.time - before.time;
  if (span === 0) {
    return before.position;
  }
  const ratio = (time - before.time) / span;
  const position = new Array<number>(before.position.length);
  for (let axis = 0; axis < before.position.length; axis++) {
    position[axis] =
      (before.position[axis] as number) +
      ((after.position[axis] as number) - (before.position[axis] as number)) *
        ratio;
  }
  return position;
}

/** O(d): true when two boxes have identical corners. */
function boxesEqual(left: Bounds, right: Bounds): boolean {
  if (
    left.min.length !== right.min.length ||
    left.max.length !== right.max.length
  ) {
    return false;
  }
  for (let axis = 0; axis < left.min.length; axis++) {
    if (
      (left.min[axis] as number) !== (right.min[axis] as number) ||
      (left.max[axis] as number) !== (right.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * 3D R-tree over stored trajectories. Every consecutive pair of samples becomes
 * a box in (space, time), so range queries are exact segment-box intersection
 * tests answered by the Part 20 R-tree. No position is defined before the first
 * sample or after the last.
 */
export class ThreeDRTree<T> implements TrajectoryIndex<T> {
  protected readonly _options: ResolvedCapacity;
  protected readonly _tree: RTree<number>;
  protected _entries = new Map<number, TrajectoryEntry<T>>();
  protected _size = 0;
  protected _nextSeq = 0;

  constructor(options: ThreeDRTreeOptions) {
    this._options = resolveTrajectoryOptions(options, "ThreeDRTree");
    this._tree = new RTree<number>({
      dimensions: this._options.dimensions + 1,
      maxEntries: this._options.maxEntries,
      minEntries: this._options.minEntries,
      split: "quadratic",
    });
  }

  /** O(1): number of stored trajectories. */
  get size(): number {
    return this._size;
  }

  /** O(1): number of spatial coordinates. */
  get dimensions(): number {
    return this._options.dimensions;
  }

  /** O(s log n) average: stores one trajectory and its segment boxes. */
  insert(id: number, value: T, samples: Sample[]): void {
    assertInteger(id, "id");
    assertDefined(value, "value");
    if (this._entries.has(id)) {
      throw new RangeError(`trajectory ${id} is already indexed`);
    }
    const ordered = normalizeSamples(samples, this._options.dimensions);
    const boxes = trajectoryBoxes(ordered, this._options.dimensions);
    for (const box of boxes) {
      this._tree.insert(box, id);
    }
    this._entries.set(id, {
      id,
      value,
      samples: ordered,
      boxes,
      seq: this._nextSeq++,
    });
    this._size++;
  }

  /** O(s log n) average: removes one trajectory and its segment boxes. */
  delete(id: number): boolean {
    assertInteger(id, "id");
    const entry = this._entries.get(id);
    if (entry === undefined) {
      return false;
    }
    for (const box of entry.boxes) {
      this._tree.delete(box, id);
    }
    this._entries.delete(id);
    this._size--;
    return true;
  }

  /** O(log n + k) average: trajectories whose position is inside `bounds` at `time`. */
  searchAt(bounds: Bounds, time: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const at = checkTime(time, "time");
    const box: Bounds = {
      min: [...query.min, at],
      max: [...query.max, at],
    };
    const candidates = this._tree.search(box);
    const found: TrajectoryEntry<T>[] = [];
    const seen = new Set<number>();
    for (const id of candidates) {
      if (seen.has(id)) {
        continue;
      }
      seen.add(id);
      const entry = this._entries.get(id);
      if (entry === undefined) {
        continue;
      }
      const position = positionOnTrajectory(entry.samples, at);
      if (position !== undefined && pointInBounds(position, query)) {
        found.push(entry);
      }
    }
    found.sort((left, right) => left.seq - right.seq);
    return found.map((entry) => entry.value);
  }

  /**
   * O(log n + k) average: trajectories with a segment box intersecting the
   * query box at some time in `[from, to]`.
   */
  searchDuring(bounds: Bounds, from: number, to: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const start = checkTime(from, "from");
    const end = checkTime(to, "to");
    if (start > end) {
      throw new RangeError("from must not exceed to");
    }
    if (start === end) {
      return this.searchAt(bounds, start);
    }
    const box: Bounds = {
      min: [...query.min, start],
      max: [...query.max, end],
    };
    const candidates = this._tree.search(box);
    const found: TrajectoryEntry<T>[] = [];
    const seen = new Set<number>();
    for (const id of candidates) {
      if (seen.has(id)) {
        continue;
      }
      seen.add(id);
      const entry = this._entries.get(id);
      if (entry !== undefined) {
        found.push(entry);
      }
    }
    found.sort((left, right) => left.seq - right.seq);
    return found.map((entry) => entry.value);
  }

  /** O(s): a defensive copy of a stored trajectory, or `undefined`. */
  trajectory(id: number): Sample[] | undefined {
    assertInteger(id, "id");
    const entry = this._entries.get(id);
    if (entry === undefined) {
      return undefined;
    }
    return entry.samples.map(cloneSample);
  }

  /** O(n log n): checks the tree, the sample order, and every segment box. */
  validate(): true | string {
    const tree = this._tree.validate();
    if (tree !== true) {
      return `r-tree invalid: ${tree}`;
    }
    if (this._size !== this._entries.size) {
      return `size is ${this._size} but ${this._entries.size} trajectories are registered`;
    }
    let boxCount = 0;
    for (const entry of this._entries.values()) {
      if (entry.samples.length === 0) {
        return `trajectory ${entry.id} has no samples`;
      }
      let previous = Number.NEGATIVE_INFINITY;
      for (const sample of entry.samples) {
        if (!Number.isFinite(sample.time) || sample.time < previous) {
          return `trajectory ${entry.id} has unordered samples`;
        }
        previous = sample.time;
        if (sample.position.length !== this._options.dimensions) {
          return `trajectory ${entry.id} has a sample with the wrong dimension`;
        }
        for (const coordinate of sample.position) {
          if (!Number.isFinite(coordinate)) {
            return `trajectory ${entry.id} has a non-finite coordinate`;
          }
        }
      }
      const expected = trajectoryBoxes(entry.samples, this._options.dimensions);
      if (expected.length !== entry.boxes.length) {
        return `trajectory ${entry.id} has an inconsistent segment count`;
      }
      for (let index = 0; index < expected.length; index++) {
        if (!boxesEqual(expected[index] as Bounds, entry.boxes[index] as Bounds)) {
          return `trajectory ${entry.id} has an inconsistent segment box`;
        }
      }
      boxCount += entry.boxes.length;
    }
    if (boxCount !== this._tree.size) {
      return `r-tree holds ${this._tree.size} segments but ${boxCount} are expected`;
    }
    return true;
  }
}
