import { KineticSortedList } from "../../kinetic/index.ts";
import { readAabb, readVec3 } from "./math.ts";
import type {
  KineticSweepEntry,
  KineticSweepOptions,
} from "./types.ts";

interface EndpointInfo {
  readonly bodyId: string;
  readonly seq: number;
  readonly isStart: boolean;
}

interface BodyEndpoints {
  readonly seq: number;
  readonly handles: number[][];
}

/**
 * Exact axis sweep over linearly moving AABBs using three Part 31 `KineticSortedList`
 * instances (one per axis).
 *
 * Each box contributes a start and an end endpoint per axis, each with the linear trajectory
 * `[coordinate + velocity * t]`. The kinetic sorted lists process crossing events exactly as time
 * advances, so `advance(t)` costs O(events · log n) total (each swap reschedules O(1) certificates)
 * instead of re-sorting; `pairs()` scans the maintained endpoint order in O(n + axis overlaps) and
 * intersects the per-axis pair sets. This is the right broad phase when trajectories are known in
 * advance and events are sparse; for discrete frames with small motion, sweep-and-prune's
 * insertion sort has a similar amortized cost and simpler incremental updates.
 */
export class KineticSweep {
  private readonly listOptions: { readonly dimensions: number; readonly degree: number; readonly epsilon: number };
  private lists: KineticSortedList<EndpointInfo>[];
  private readonly endpoints: Array<Map<number, EndpointInfo>> = [
    new Map(),
    new Map(),
    new Map(),
  ];
  private readonly bodies = new Map<string, BodyEndpoints>();
  private _nextSeq = 0;
  private _now = 0;

  /** O(1): creates three one-dimensional kinetic sorted lists. */
  constructor(options: KineticSweepOptions = {}) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("KineticSweep options must be an object");
    }
    const epsilon = options.epsilon ?? 1e-9;
    if (typeof epsilon !== "number" || !Number.isFinite(epsilon) || epsilon <= 0) {
      throw new RangeError("epsilon must be a positive finite number");
    }
    this.listOptions = { dimensions: 1, degree: 1, epsilon };
    this.lists = this.createLists();
  }

  private createLists(): KineticSortedList<EndpointInfo>[] {
    return [
      new KineticSortedList<EndpointInfo>(this.listOptions),
      new KineticSortedList<EndpointInfo>(this.listOptions),
      new KineticSortedList<EndpointInfo>(this.listOptions),
    ];
  }

  /** O(1): number of bodies in the sweep. */
  get size(): number {
    return this.bodies.size;
  }

  /** O(1): current kinetic time. */
  get now(): number {
    return this._now;
  }

  /** O(1): certificates with a finite event time across all three axes. */
  get pendingEvents(): number {
    let total = 0;
    for (const list of this.lists) total += list.pendingEvents;
    return total;
  }

  /** O(1): events processed across all three axes so far. */
  get processedEvents(): number {
    let total = 0;
    for (const list of this.lists) total += list.processedEvents;
    return total;
  }

  /**
   * O(n) at insert (array insertion in each kinetic list; certificate work is O(1)):
   * inserts a box at the current time with constant velocity.
   */
  insert(input: KineticSweepEntry): void {
    if (input === null || typeof input !== "object" || Array.isArray(input)) {
      throw new TypeError("KineticSweep entry must be an object");
    }
    const id = input.id;
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError("entry id must be a non-empty string");
    }
    if (this.bodies.has(id)) {
      throw new RangeError(`body ${id} already exists in the kinetic sweep`);
    }
    const aabb = readAabb(input.aabb);
    const velocity = readVec3(input.velocity, "velocity");
    const seq = this._nextSeq++;
    const handles: number[][] = [];
    for (let axis = 0; axis < 3; axis++) {
      const startInfo: EndpointInfo = { bodyId: id, seq, isStart: true };
      const endInfo: EndpointInfo = { bodyId: id, seq, isStart: false };
      // Kinetic lists keep absolute time; shift the intercept so endpoints equal the supplied AABB
      // at the sweep's current time even when bodies are inserted after an advance.
      const startHandle = (this.lists[axis] as KineticSortedList<EndpointInfo>).insert(
        startInfo,
        [[
          (aabb.min[axis] as number) - (velocity[axis] as number) * this._now,
          velocity[axis] as number,
        ]],
      );
      const endHandle = (this.lists[axis] as KineticSortedList<EndpointInfo>).insert(
        endInfo,
        [[
          (aabb.max[axis] as number) - (velocity[axis] as number) * this._now,
          velocity[axis] as number,
        ]],
      );
      (this.endpoints[axis] as Map<number, EndpointInfo>).set(startHandle, startInfo);
      (this.endpoints[axis] as Map<number, EndpointInfo>).set(endHandle, endInfo);
      handles.push([startHandle, endHandle]);
    }
    this.bodies.set(id, { seq, handles });
  }

  /**
   * O(n) array removal in each kinetic list (certificates repaired in O(1)); returns false when
   * `id` is unknown.
   */
  delete(id: string): boolean {
    const record = this.bodies.get(id);
    if (record === undefined) {
      return false;
    }
    for (let axis = 0; axis < 3; axis++) {
      const list = this.lists[axis] as KineticSortedList<EndpointInfo>;
      const [startHandle, endHandle] = record.handles[axis] as [number, number];
      list.delete(startHandle);
      list.delete(endHandle);
      (this.endpoints[axis] as Map<number, EndpointInfo>).delete(startHandle);
      (this.endpoints[axis] as Map<number, EndpointInfo>).delete(endHandle);
    }
    this.bodies.delete(id);
    return true;
  }

  /**
   * O(events · log n) amortized: processes every endpoint crossing in `(now, t]` exactly across all
   * three axes and returns the number of swaps actually applied.
   */
  advance(t: number): number {
    if (typeof t !== "number" || !Number.isFinite(t)) {
      throw new TypeError("time must be a finite number");
    }
    if (t < this._now) {
      throw new RangeError("time cannot move backwards");
    }
    let processed = 0;
    for (const list of this.lists) {
      processed += list.advance(t);
    }
    this._now = t;
    return processed;
  }

  /**
   * O(n + axis overlaps + p log p): overlapping box pairs at the current time, derived by scanning
   * the kinetic endpoint orders and intersecting the per-axis overlap sets. Pairs are `[earlier,
   * later]` by insertion order.
   */
  pairs(): Array<[string, string]> {
    const perAxis: Array<Map<string, [number, number]>> = [];
    for (let axis = 0; axis < 3; axis++) {
      const list = this.lists[axis] as KineticSortedList<EndpointInfo>;
      const infoById = this.endpoints[axis] as Map<number, EndpointInfo>;
      const active = new Map<string, number>();
      const found = new Map<string, [number, number]>();
      for (const handle of list.order()) {
        const info = infoById.get(handle);
        if (info === undefined) continue;
        if (info.isStart) {
          for (const [otherId, otherSeq] of active) {
            if (otherId === info.bodyId) continue;
            const key = info.seq < otherSeq
              ? `${info.seq}:${otherSeq}`
              : `${otherSeq}:${info.seq}`;
            if (!found.has(key)) {
              found.set(
                key,
                info.seq < otherSeq ? [info.seq, otherSeq] : [otherSeq, info.seq],
              );
            }
          }
          active.set(info.bodyId, info.seq);
        } else {
          active.delete(info.bodyId);
        }
      }
      perAxis.push(found);
    }
    const first = perAxis[0] as Map<string, [number, number]>;
    const second = perAxis[1] as Map<string, [number, number]>;
    const third = perAxis[2] as Map<string, [number, number]>;
    const idBySeq = new Map<number, string>();
    for (const [id, record] of this.bodies) {
      idBySeq.set(record.seq, id);
    }
    const result: Array<[string, string]> = [];
    for (const [key, pair] of first) {
      if (!second.has(key) || !third.has(key)) continue;
      const idA = idBySeq.get(pair[0]);
      const idB = idBySeq.get(pair[1]);
      if (idA !== undefined && idB !== undefined) {
        result.push([idA, idB]);
      }
    }
    result.sort((a, b) => {
      const seqA = this.bodies.get(a[0])?.seq ?? 0;
      const seqB = this.bodies.get(b[0])?.seq ?? 0;
      return seqA - seqB || (this.bodies.get(a[1])?.seq ?? 0) - (this.bodies.get(b[1])?.seq ?? 0);
    });
    return result;
  }

  /** Alias for {@link pairs}. */
  candidatePairs(): Array<[string, string]> {
    return this.pairs();
  }

  /** O(1): discards every body and resets kinetic time to zero. */
  clear(): void {
    this.lists = this.createLists();
    for (let axis = 0; axis < 3; axis++) {
      (this.endpoints[axis] as Map<number, EndpointInfo>).clear();
    }
    this.bodies.clear();
    this._nextSeq = 0;
    this._now = 0;
  }

  /** O(n): checks endpoint counts, certificate structures, and kinetic list invariants. */
  validate(): true | string {
    for (let axis = 0; axis < 3; axis++) {
      const list = this.lists[axis] as KineticSortedList<EndpointInfo>;
      const check = list.validate();
      if (check !== true) {
        return `kinetic axis ${axis}: ${check}`;
      }
      if (list.size !== this.bodies.size * 2) {
        return `kinetic axis ${axis} holds ${list.size} endpoints for ${this.bodies.size} bodies`;
      }
      if ((this.endpoints[axis] as Map<number, EndpointInfo>).size !== list.size) {
        return `kinetic axis ${axis} endpoint map is out of sync`;
      }
    }
    return true;
  }
}
