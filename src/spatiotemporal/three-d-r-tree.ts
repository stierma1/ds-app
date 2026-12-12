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

/** One segment stored in the R-tree: samples `index` and `index + 1` of trajectory `id`. */
interface SegmentRef {
  id: number;
  index: number;
}

interface TrajectoryEntry<T> {
  id: number;
  value: T;
  samples: Sample[];
  boxes: Bounds[];
  segments: SegmentRef[];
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

/** O(d): position on the segment `a`–`b` at a time strictly inside its span. */
function interpolate(a: Sample, b: Sample, time: number): number[] {
  const ratio = (time - a.time) / (b.time - a.time);
  const position = new Array<number>(a.position.length);
  for (let axis = 0; axis < a.position.length; axis++) {
    position[axis] =
      (a.position[axis] as number) +
      ((b.position[axis] as number) - (a.position[axis] as number)) * ratio;
  }
  return position;
}

/**
 * O(d): true when the segment from `a` to `b` (consecutive samples, or one
 * sample twice) is inside the closed box at some time in `[from, to]`. A segment
 * whose samples share a timestamp is an instantaneous jump and covers every
 * point between them at that time. Sample positions are tested exactly, and a
 * single query time uses the same interpolation as the stored polyline.
 */
function segmentHits(
  a: Sample,
  b: Sample,
  query: Bounds,
  from: number,
  to: number,
): boolean {
  const start = Math.max(from, a.time);
  const end = Math.min(to, b.time);
  if (start > end) {
    return false;
  }
  if (start === a.time && pointInBounds(a.position, query)) {
    return true;
  }
  if (end === b.time && pointInBounds(b.position, query)) {
    return true;
  }
  const span = b.time - a.time;
  if (span > 0) {
    if (start === end) {
      return pointInBounds(interpolate(a, b, start), query);
    }
    if (start !== a.time && pointInBounds(interpolate(a, b, start), query)) {
      return true;
    }
    if (end !== b.time && pointInBounds(interpolate(a, b, end), query)) {
      return true;
    }
  }
  // Parameter u in [0, 1] along the segment; every constraint is linear in u.
  let low = span > 0 ? (start - a.time) / span : 0;
  let high = span > 0 ? (end - a.time) / span : 1;
  for (let axis = 0; axis < a.position.length; axis++) {
    const origin = a.position[axis] as number;
    const slope = (b.position[axis] as number) - origin;
    const min = query.min[axis] as number;
    const max = query.max[axis] as number;
    if (slope === 0) {
      if (origin < min || origin > max) {
        return false;
      }
      continue;
    }
    const first = (min - origin) / slope;
    const second = (max - origin) / slope;
    low = Math.max(low, Math.min(first, second));
    high = Math.min(high, Math.max(first, second));
    if (low > high) {
      return false;
    }
  }
  return low <= high;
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
 * a box in (space, time) in a Part 20 R-tree; the R-tree finds candidate
 * segments and each candidate is then tested exactly against the query box and
 * time interval. No position is defined before the first sample or after the
 * last.
 */
export class ThreeDRTree<T> implements TrajectoryIndex<T> {
  protected readonly _options: ResolvedCapacity;
  protected readonly _tree: RTree<SegmentRef>;
  protected _entries = new Map<number, TrajectoryEntry<T>>();
  protected _size = 0;
  protected _nextSeq = 0;

  constructor(options: ThreeDRTreeOptions) {
    this._options = resolveTrajectoryOptions(options, "ThreeDRTree");
    this._tree = new RTree<SegmentRef>({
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
    const segments = boxes.map((_, index) => ({ id, index }));
    for (let index = 0; index < boxes.length; index++) {
      this._tree.insert(boxes[index] as Bounds, segments[index] as SegmentRef);
    }
    this._entries.set(id, {
      id,
      value,
      samples: ordered,
      boxes,
      segments,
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
    for (let index = 0; index < entry.boxes.length; index++) {
      this._tree.delete(entry.boxes[index] as Bounds, entry.segments[index]);
    }
    this._entries.delete(id);
    this._size--;
    return true;
  }

  /**
   * O(log n + k) average: trajectories whose position is inside `bounds` at
   * `time`. Every segment containing `time` counts, so samples sharing a
   * timestamp (an instantaneous jump) are all reported.
   */
  searchAt(bounds: Bounds, time: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const at = checkTime(time, "time");
    return this.collect(query, at, at);
  }

  /**
   * O(log n + k) average, O(n) worst: trajectories whose polyline is inside
   * `bounds` at some time in the closed interval `[from, to]`. Candidate
   * segment boxes come from the R-tree and are confirmed by an exact
   * segment-versus-box test.
   */
  searchDuring(bounds: Bounds, from: number, to: number): T[] {
    const query = validateBounds(bounds, this._options.dimensions);
    const start = checkTime(from, "from");
    const end = checkTime(to, "to");
    if (start > end) {
      throw new RangeError("from must not exceed to");
    }
    return this.collect(query, start, end);
  }

  private collect(query: Bounds, from: number, to: number): T[] {
    const box: Bounds = {
      min: [...query.min, from],
      max: [...query.max, to],
    };
    const found: TrajectoryEntry<T>[] = [];
    const seen = new Set<number>();
    for (const segment of this._tree.search(box)) {
      if (seen.has(segment.id)) {
        continue;
      }
      const entry = this._entries.get(segment.id);
      if (entry === undefined) {
        continue;
      }
      const first = entry.samples[segment.index] as Sample;
      const second = (entry.samples[segment.index + 1] ?? first) as Sample;
      if (segmentHits(first, second, query, from, to)) {
        seen.add(segment.id);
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
      if (entry.segments.length !== expected.length) {
        return `trajectory ${entry.id} has an inconsistent segment list`;
      }
      for (let index = 0; index < expected.length; index++) {
        if (!boxesEqual(expected[index] as Bounds, entry.boxes[index] as Bounds)) {
          return `trajectory ${entry.id} has an inconsistent segment box`;
        }
        const segment = entry.segments[index] as SegmentRef;
        if (segment.id !== entry.id || segment.index !== index) {
          return `trajectory ${entry.id} has an inconsistent segment reference`;
        }
      }
      boxCount += entry.boxes.length;
    }
    if (boxCount !== this._tree.size) {
      return `r-tree holds ${this._tree.size} segments but ${boxCount} are expected`;
    }
    for (const segment of this._tree) {
      if (this._entries.get(segment.id)?.segments[segment.index] !== segment) {
        return `r-tree holds a stale segment of trajectory ${segment.id}`;
      }
    }
    return true;
  }
}
