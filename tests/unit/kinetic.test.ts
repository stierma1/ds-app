import test from "node:test";
import assert from "node:assert/strict";

import {
  KineticConvexHull,
  KineticHeap,
  KineticSortedList,
  KineticTournament,
} from "../../src/index.ts";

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

function randomCoefficient(random: () => number, max = 20): number {
  return Math.round((random() * 2 - 1) * max * 1e6) / 1e6;
}

function positionAt(
  trajectory: [number[], number[]],
  dimension: number,
  t: number,
): number {
  const polynomial = trajectory[dimension] as number[];
  let value = 0;
  for (let index = polynomial.length - 1; index >= 0; index--) {
    value = value * t + (polynomial[index] as number);
  }
  return value;
}

function referenceOrder(
  ids: readonly number[],
  trajectories: Map<number, [number[], number[]]>,
  t: number,
): number[] {
  return [...ids].sort((left, right) => {
    const difference =
      positionAt(trajectories.get(left) as [number[], number[]], 0, t) -
      positionAt(trajectories.get(right) as [number[], number[]], 0, t);
    return difference !== 0 ? difference : left - right;
  });
}

function referenceMax(
  ids: readonly number[],
  trajectories: Map<number, [number[], number[]]>,
  t: number,
): number | undefined {
  let best: number | undefined;
  let bestPosition = Number.NEGATIVE_INFINITY;
  for (const id of ids) {
    const value = positionAt(
      trajectories.get(id) as [number[], number[]],
      0,
      t,
    );
    if (value > bestPosition || (value === bestPosition && (best === undefined || id > best))) {
      bestPosition = value;
      best = id;
    }
  }
  return best;
}

function cross(
  origin: number[],
  first: number[],
  second: number[],
): number {
  return (
    (first[0] as number - (origin[0] as number)) *
      (second[1] as number - (origin[1] as number)) -
    (first[1] as number - (origin[1] as number)) *
      (second[0] as number - (origin[0] as number))
  );
}

function referenceHull(
  ids: readonly number[],
  trajectories: Map<number, [number[], number[]]>,
  t: number,
): number[] {
  const positions = new Map<number, number[]>();
  for (const id of ids) {
    const trajectory = trajectories.get(id) as [number[], number[]];
    positions.set(id, [
      positionAt(trajectory, 0, t),
      positionAt(trajectory, 1, t),
    ]);
  }
  const sorted = [...ids].sort((left, right) => {
    const leftPoint = positions.get(left) as number[];
    const rightPoint = positions.get(right) as number[];
    return (
      (leftPoint[0] as number) - (rightPoint[0] as number) ||
      (leftPoint[1] as number) - (rightPoint[1] as number) ||
      left - right
    );
  });
  if (sorted.length <= 1) {
    return sorted;
  }
  const lower: number[] = [];
  for (const id of sorted) {
    while (
      lower.length >= 2 &&
      cross(
        positions.get(lower[lower.length - 2] as number) as number[],
        positions.get(lower[lower.length - 1] as number) as number[],
        positions.get(id) as number[],
      ) <= 0
    ) {
      lower.pop();
    }
    lower.push(id);
  }
  const upper: number[] = [];
  for (let index = sorted.length - 1; index >= 0; index--) {
    const id = sorted[index] as number;
    while (
      upper.length >= 2 &&
      cross(
        positions.get(upper[upper.length - 2] as number) as number[],
        positions.get(upper[upper.length - 1] as number) as number[],
        positions.get(id) as number[],
      ) <= 0
    ) {
      upper.pop();
    }
    upper.push(id);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

test("KineticSortedList reproduces the documented example", () => {
  const list = new KineticSortedList<string>({ dimensions: 1 });
  const a = list.insert("a", [[0, 1]]);
  const b = list.insert("b", [[5, -1]]);
  assert.deepEqual(list.order(), [a, b]);
  assert.equal(list.nextEventTime(), 2.5);
  assert.equal(list.advance(3), 1);
  assert.deepEqual(list.order(), [b, a]);
  assert.equal(list.validate(), true);
  assert.equal(list.size, 2);
  assert.equal(list.pendingEvents, 0);
  assert.equal(list.processedEvents, 1);
  assert.equal(list.now, 3);
});

test("KineticSortedList differential-tests movement, ties, and flight plans", () => {
  const random = seeded(0x31_0001);
  for (let trial = 0; trial < 60; trial++) {
    const list = new KineticSortedList<number>({ dimensions: 1 });
    const trajectories = new Map<number, [number[], number[]]>();
    const count = randomInt(random, 1, 14);
    for (let index = 0; index < count; index++) {
      const trajectory: [number[], number[]] = [
        [randomCoefficient(random), randomCoefficient(random, 8)],
        [0],
      ];
      trajectories.set(index, trajectory);
      list.insert(index, [trajectory[0]]);
    }
    for (let step = 0; step < 10; step++) {
      if (random() < 0.2 && trajectories.size > 0) {
        const live = [...trajectories.keys()];
        const id = live[randomInt(random, 0, live.length - 1)] as number;
        if (random() < 0.5) {
          assert.equal(list.delete(id), true);
          trajectories.delete(id);
        } else {
          const trajectory: [number[], number[]] = [
            [randomCoefficient(random), randomCoefficient(random, 8)],
            [0],
          ];
          trajectories.set(id, trajectory);
          list.setTrajectory(id, [trajectory[0]]);
        }
        if (trajectories.size === 0) {
          continue;
        }
      }
      const target = list.now + random() * 4;
      list.advance(target);
      const ids = [...trajectories.keys()];
      assert.deepEqual(
        list.order(),
        referenceOrder(ids, trajectories, list.now),
        `trial ${trial} step ${step}`,
      );
      assert.equal(list.validate(), true, `trial ${trial} step ${step}`);
    }
  }
});

test("KineticSortedList solves higher-degree certificates", () => {
  const list = new KineticSortedList<string>({ dimensions: 1, degree: 3 });
  const a = list.insert("cubic", [[0, -3, 0, 1]]);
  const b = list.insert("zero", [[0]]);
  assert.deepEqual(list.order(), [a, b]);
  assert.equal(list.validate(), true);
  assert.ok(Math.abs(list.nextEventTime() - Math.sqrt(3)) < 1e-9);
  assert.equal(list.advance(2), 1);
  assert.deepEqual(list.order(), [b, a]);
  assert.equal(list.advance(5), 0);
  assert.deepEqual(list.order(), [b, a]);
  assert.equal(list.validate(), true);
});

test("KineticSortedList handles simultaneous crossings deterministically", () => {
  const list = new KineticSortedList<string>({ dimensions: 1 });
  list.insert("a", [[0, 1]]);
  list.insert("b", [[0, 1]]);
  list.insert("c", [[-10, 1]]);
  list.insert("d", [[10, -1]]);
  assert.equal(list.validate(), true);
  const processed = list.advance(100);
  assert.ok(processed >= 1);
  assert.deepEqual(list.order(), [3, 2, 0, 1]);
  assert.equal(list.validate(), true);
});

test("KineticSortedList reports iteration boundaries and argument errors", () => {
  assert.throws(() => new KineticSortedList({ dimensions: 0 }), RangeError);
  assert.throws(() => new KineticSortedList({ dimensions: 1, degree: 0 }), RangeError);
  assert.throws(
    () => new KineticSortedList({ dimensions: 1, epsilon: 0 }),
    RangeError,
  );
  const list = new KineticSortedList<number>({ dimensions: 2 });
  const id = list.insert(1, [[1, 2], [3]]);
  assert.deepEqual(list.positionAt(id, 2), [5, 3]);
  assert.throws(() => list.positionAt(id, Number.NaN), TypeError);
  assert.throws(() => list.positionAt(id + 1, 0), RangeError);
  assert.throws(() => list.positionAt(0.5, 0), TypeError);
  assert.throws(() => list.insert(2, [[1]]), RangeError);
  assert.throws(() => list.insert(2, [[1, 2, 3], [0]]), RangeError);
  assert.throws(() => list.setTrajectory(id, [[1, 2, 3], [0]]), RangeError);
  assert.throws(() => list.setTrajectory(id + 1, [[0], [0]]), RangeError);
  assert.throws(() => list.insert(undefined as never, [[0], [0]]), TypeError);
  assert.equal(list.delete(id), true);
  assert.equal(list.delete(id), false);
  list.advance(5);
  assert.throws(() => list.advance(4), RangeError);
});

test("KineticSortedList validate detects stale order and missing certificates", () => {
  const list = new KineticSortedList<string>({ dimensions: 1 });
  list.insert("a", [[0, 1]]);
  list.insert("b", [[5, -1]]);
  assert.equal(list.validate(), true);
  const raw = list as unknown as { _order: number[] };
  const original = [...raw._order];
  const first = raw._order[0] as number;
  raw._order[0] = raw._order[1] as number;
  raw._order[1] = first;
  assert.notEqual(list.validate(), true);
  raw._order.splice(0, raw._order.length, ...original);
  assert.equal(list.validate(), true);
  const events = (list as unknown as {
    _events: { cancel(key: string): void };
  })._events;
  events.cancel("s:0:1");
  assert.match(String(list.validate()), /certificate|certificates/);
});

test("KineticTournament differential-tests the maximum", () => {
  const random = seeded(0x31_0002);
  for (let trial = 0; trial < 60; trial++) {
    const tournament = new KineticTournament<number>({ dimensions: 1 });
    const trajectories = new Map<number, [number[], number[]]>();
    let next = 0;
    for (let step = 0; step < 30; step++) {
      const live = [...trajectories.keys()];
      const action = random();
      if (live.length === 0 || action < 0.55) {
        const trajectory: [number[], number[]] = [
          [randomCoefficient(random), randomCoefficient(random, 8)],
          [0],
        ];
        trajectories.set(next, trajectory);
        tournament.insert(next, [trajectory[0]]);
        next++;
      } else if (action < 0.78) {
        const id = live[randomInt(random, 0, live.length - 1)] as number;
        assert.equal(tournament.delete(id), true);
        trajectories.delete(id);
      } else {
        const id = live[randomInt(random, 0, live.length - 1)] as number;
        const trajectory: [number[], number[]] = [
          [randomCoefficient(random), randomCoefficient(random, 8)],
          [0],
        ];
        trajectories.set(id, trajectory);
        tournament.setTrajectory(id, [trajectory[0]]);
      }
      if (step % 3 === 0) {
        tournament.advance(tournament.now + random() * 4);
        const ids = [...trajectories.keys()];
        assert.equal(
          tournament.max(),
          referenceMax(ids, trajectories, tournament.now),
          `trial ${trial} step ${step}`,
        );
        assert.equal(tournament.validate(), true, `trial ${trial} step ${step}`);
      }
    }
  }
});

test("KineticTournament breaks exact ties by ascending id in the right-limit", () => {
  const tournament = new KineticTournament<string>({ dimensions: 1 });
  tournament.insert("low", [[0, 1]]);
  tournament.insert("high", [[0, 1]]);
  assert.equal(tournament.max(), 1);
  assert.equal(tournament.validate(), true);
  tournament.advance(10);
  assert.equal(tournament.max(), 1);
  assert.equal(tournament.validate(), true);
});

test("KineticTournament validate detects a corrupted winner and missing event", () => {
  const tournament = new KineticTournament<number>({ dimensions: 1 });
  for (let id = 0; id < 8; id++) {
    tournament.insert(id, [[id, -id]]);
  }
  assert.equal(tournament.validate(), true);
  const raw = tournament as unknown as { _tree: number[] };
  const original = [...raw._tree];
  raw._tree[1] = 0;
  assert.notEqual(tournament.validate(), true);
  raw._tree.splice(0, raw._tree.length, ...original);
  assert.equal(tournament.validate(), true);
  const events = (tournament as unknown as {
    _events: { cancel(key: string): void };
  })._events;
  for (const key of [...(tournament as unknown as {
    _events: { keys(): IterableIterator<string> };
  })._events.keys()]) {
    events.cancel(key);
  }
  assert.notEqual(tournament.validate(), true);
});

test("KineticHeap differential-tests the maximum and repairs locally", () => {
  const random = seeded(0x31_0003);
  for (let trial = 0; trial < 60; trial++) {
    const heap = new KineticHeap<number>({ dimensions: 1 });
    const trajectories = new Map<number, [number[], number[]]>();
    let next = 0;
    for (let step = 0; step < 35; step++) {
      const live = [...trajectories.keys()];
      const action = random();
      if (live.length === 0 || action < 0.55) {
        const trajectory: [number[], number[]] = [
          [randomCoefficient(random), randomCoefficient(random, 8)],
          [0],
        ];
        trajectories.set(next, trajectory);
        heap.insert(next, [trajectory[0]]);
        next++;
      } else if (action < 0.78) {
        const id = live[randomInt(random, 0, live.length - 1)] as number;
        assert.equal(heap.delete(id), true);
        trajectories.delete(id);
      } else {
        const id = live[randomInt(random, 0, live.length - 1)] as number;
        const trajectory: [number[], number[]] = [
          [randomCoefficient(random), randomCoefficient(random, 8)],
          [0],
        ];
        trajectories.set(id, trajectory);
        heap.setTrajectory(id, [trajectory[0]]);
      }
      if (step % 3 === 0) {
        heap.advance(heap.now + random() * 4);
        const ids = [...trajectories.keys()];
        assert.equal(
          heap.max(),
          referenceMax(ids, trajectories, heap.now),
          `trial ${trial} step ${step}`,
        );
        assert.equal(heap.validate(), true, `trial ${trial} step ${step}`);
      }
    }
  }
});

test("KineticHeap handles duplicates and detects corruption", () => {
  const heap = new KineticHeap<string>({ dimensions: 1 });
  heap.insert("a", [[0, 1]]);
  heap.insert("b", [[0, 1]]);
  heap.insert("c", [[-5, 2]]);
  assert.equal(heap.max(), 1);
  assert.equal(heap.advance(3), 0);
  assert.equal(heap.max(), 1);
  assert.equal(heap.validate(), true);
  const raw = heap as unknown as { _heap: number[] };
  const first = raw._heap[0] as number;
  raw._heap[0] = raw._heap[1] as number;
  raw._heap[1] = first;
  assert.notEqual(heap.validate(), true);
});

test("KineticConvexHull differential-tests the hull", () => {
  const random = seeded(0x31_0004);
  for (let trial = 0; trial < 40; trial++) {
    const hull = new KineticConvexHull<number>({ dimensions: 2 });
    const trajectories = new Map<number, [number[], number[]]>();
    const count = randomInt(random, 1, 12);
    for (let index = 0; index < count; index++) {
      const trajectory: [number[], number[]] = [
        [randomCoefficient(random), randomCoefficient(random, 6)],
        [randomCoefficient(random), randomCoefficient(random, 6)],
      ];
      trajectories.set(index, trajectory);
      hull.insert(index, [trajectory[0], trajectory[1]]);
    }
    for (let step = 0; step < 8; step++) {
      if (random() < 0.15 && trajectories.size > 1) {
        const live = [...trajectories.keys()];
        const id = live[randomInt(random, 0, live.length - 1)] as number;
        const trajectory: [number[], number[]] = [
          [randomCoefficient(random), randomCoefficient(random, 6)],
          [randomCoefficient(random), randomCoefficient(random, 6)],
        ];
        trajectories.set(id, trajectory);
        hull.setTrajectory(id, [trajectory[0], trajectory[1]]);
      }
      hull.advance(hull.now + random() * 3);
      const ids = [...trajectories.keys()];
      assert.deepEqual(
        hull.hull(),
        referenceHull(ids, trajectories, hull.now),
        `trial ${trial} step ${step}`,
      );
      assert.equal(hull.validate(), true, `trial ${trial} step ${step}`);
    }
  }
});

test("KineticConvexHull handles collinear, duplicate, and degenerate motion", () => {
  const hull = new KineticConvexHull<string>({ dimensions: 2 });
  hull.insert("a", [[0, 1], [0, 1]]);
  hull.insert("b", [[1, 1], [1, 1]]);
  hull.insert("c", [[2, 1], [2, 1]]);
  hull.insert("d", [[1, 1], [1, 1]]);
  assert.deepEqual(hull.hull(), [0, 2]);
  assert.equal(hull.validate(), true);
  assert.equal(hull.advance(1), 0);
  assert.equal(hull.validate(), true);
  const single = new KineticConvexHull<number>({ dimensions: 2 });
  single.insert(0, [[0], [0]]);
  assert.deepEqual(single.hull(), [0]);
  single.delete(0);
  assert.deepEqual(single.hull(), []);
  assert.equal(single.validate(), true);
  assert.throws(() => new KineticConvexHull({ dimensions: 1 }), RangeError);
});

test("KineticConvexHull validate detects a corrupted hull and missing event", () => {
  const hull = new KineticConvexHull<number>({ dimensions: 2 });
  for (let id = 0; id < 6; id++) {
    const angle = (id / 6) * Math.PI * 2;
    hull.insert(id, [
      [Math.cos(angle), Math.sin(angle) * 0.5],
      [Math.sin(angle), Math.cos(angle) * 0.5],
    ]);
  }
  assert.equal(hull.validate(), true);
  const raw = hull as unknown as { _hull: number[] };
  const original = [...raw._hull];
  const first = raw._hull[0] as number;
  raw._hull[0] = raw._hull[1] as number;
  raw._hull[1] = first;
  assert.notEqual(hull.validate(), true);
  raw._hull.splice(0, raw._hull.length, ...original);
  assert.equal(hull.validate(), true);
  const events = (hull as unknown as {
    _events: { keys(): IterableIterator<string>; cancel(key: string): void };
  })._events;
  const keys = [...events.keys()];
  if (keys.length > 0) {
    events.cancel(keys[0] as string);
    assert.notEqual(hull.validate(), true);
  }
});

test("every kinetic structure rejects malformed trajectories and shared options", () => {
  for (const structure of [
    new KineticSortedList<number>({ dimensions: 1 }),
    new KineticTournament<number>({ dimensions: 1 }),
    new KineticHeap<number>({ dimensions: 1 }),
  ]) {
    assert.throws(() => structure.insert(1, []), RangeError);
    assert.throws(() => structure.insert(1, [[Number.NaN]]), TypeError);
    assert.throws(() => structure.insert(1, [[1, 2, 3]]), RangeError);
    const id = structure.insert(1, [[1, 2]]);
    assert.equal(id, 0);
  }
});

test("BUG: quadratic certificate roots lose precision to cancellation", () => {
  // a(t) = 1 - 1e8·t + t² crosses zero at t ≈ 1e-8; the textbook quadratic
  // formula returned 7.45e-9 and the real crossing was never processed.
  const list = new KineticSortedList<string>({ dimensions: 1, degree: 2 });
  const a = list.insert("a", [[1, -1e8, 1]]);
  const b = list.insert("b", [[0]]);
  assert.deepEqual(list.order(), [b, a]);
  list.advance(1e-7);
  assert.deepEqual(list.order(), [a, b]);
  assert.equal(list.validate(), true);
  // A vanishing leading coefficient must not turn the root at t ≈ 1 into 0.
  const tiny = new KineticSortedList<string>({ dimensions: 1, degree: 2 });
  const c = tiny.insert("c", [[1, -1, 1e-20]]);
  const d = tiny.insert("d", [[0]]);
  assert.ok(Math.abs(tiny.nextEventTime() - 1) < 1e-12);
  tiny.advance(2);
  assert.deepEqual(tiny.order(), [c, d]);
});

test("BUG: a quadratic crossing computed too early is dropped for good", () => {
  // The roots are about -8.1e5 and 0.2973209803934; the textbook formula put
  // the small one at 0.29732098036539, where the order had not changed yet,
  // and the certificate was then rescheduled past the real crossing.
  const list = new KineticSortedList<string>({ dimensions: 1, degree: 2 });
  const a = list.insert("a", [[-20760.727860033512, 0.27694845106452703, 0.09385485500097275]]);
  const b = list.insert("b", [[-45.6251482013613, -69672.21996746957, 0.0076291150553151965]]);
  assert.deepEqual(list.order(), [a, b]);
  assert.ok(Math.abs(list.nextEventTime() - 0.29732098039339) < 1e-12);
  assert.equal(list.advance(1), 1);
  assert.deepEqual(list.order(), [b, a]);
  assert.equal(list.validate(), true);
});

test("BUG: comparisons near a tangency use a 1e-12 window instead of the real sign", () => {
  // At t = 0.5 - 1e-7, a(t) = (t - 0.5)² = 1e-14 > 0 = b(t).
  const list = new KineticSortedList<string>({ dimensions: 1, degree: 2 });
  const b = list.insert("b", [[0]]);
  const a = list.insert("a", [[0.25, -1, 1]]);
  list.advance(0.5 - 1e-7);
  assert.deepEqual(list.order(), [b, a]);
  assert.equal(list.validate(), true);
  // Inserting at that time must not lock in the wrong order forever.
  const late = new KineticSortedList<string>({ dimensions: 1, degree: 2 });
  late.advance(0.5 - 1e-7);
  const lb = late.insert("b", [[0]]);
  const la = late.insert("a", [[0.25, -1, 1]]);
  assert.deepEqual(late.order(), [lb, la]);
  late.advance(10);
  assert.deepEqual(late.order(), [lb, la]);
});

test("BUG: higher-degree roots in a wide bracket are bisected only 90 times", () => {
  // a(t) = 1e-30·t³ - 1 crosses zero at t = 1e10; it was scheduled at
  // 1e10 + 86, so at 1e10 + 50 the order was stale.
  const list = new KineticSortedList<string>({ dimensions: 1, degree: 3 });
  const a = list.insert("a", [[-1, 0, 0, 1e-30]]);
  const b = list.insert("b", [[0]]);
  list.advance(1e10 + 50);
  assert.deepEqual(list.order(), [b, a]);
  assert.equal(list.validate(), true);
});

test("BUG: hull keeps a different duplicate than a from-scratch build", () => {
  // Points 2 and 4 share a trajectory. Which duplicate survived depended on
  // whether the vertex was reached on the lower or the upper chain.
  const hull = new KineticConvexHull<number>({ dimensions: 2, degree: 2 });
  const trajectories: [number[], number[]][] = [
    [[-3, 0.5, -0.25], [2.5, -2.75, -0.5]],
    [[9.25, 0.5], [-4.25, -1.25]],
    [[7.5, 3], [-2.25]],
    [[-2.75, -1.5, -0.5], [-3.5]],
    [[7.5, 3], [-2.25]],
  ];
  trajectories.forEach((trajectory, id) => hull.insert(id, trajectory));
  for (const t of [0.5, 0.8550391907338053, 2, 5]) {
    hull.advance(t);
    assert.equal(hull.validate(), true, `t=${t}`);
    assert.ok(!hull.hull().includes(4), `t=${t}: ${hull.hull()}`);
  }
});

test("BUG: tournament capacity never shrinks after deletions", () => {
  const tournament = new KineticTournament<number>({ dimensions: 1 });
  const ids: number[] = [];
  for (let index = 0; index < 1024; index++) {
    ids.push(tournament.insert(index, [[index, (index % 7) - 3]]));
  }
  for (const id of ids.slice(4)) {
    tournament.delete(id);
  }
  const raw = tournament as unknown as { _capacity: number; _tree: number[] };
  assert.ok(raw._capacity <= 16, `capacity ${raw._capacity} for 4 objects`);
  assert.ok(raw._tree.length <= 64);
  assert.equal(tournament.validate(), true);
  tournament.advance(100);
  assert.equal(tournament.validate(), true);
});

test("BUG: validate throws instead of reporting a stray id", () => {
  const tournament = new KineticTournament<number>({ dimensions: 1 });
  tournament.insert(1, [[0, 1]]);
  tournament.insert(2, [[1, 0]]);
  tournament.insert(3, [[2, -1]]);
  const rawTournament = tournament as unknown as { _tree: number[]; _base: number };
  rawTournament._tree[rawTournament._base + 3] = 99;
  assert.match(String(tournament.validate()), /99/);
  const hull = new KineticConvexHull<number>({ dimensions: 2 });
  for (let id = 0; id < 4; id++) {
    hull.insert(id, [[id % 2, 1], [id >> 1, 0]]);
  }
  (hull as unknown as { _hull: number[] })._hull[1] = 99;
  assert.match(String(hull.validate()), /99/);
});

test("BUG: rescheduled certificates leave stale event-queue entries forever", () => {
  const list = new KineticSortedList<string>({ dimensions: 1 });
  list.insert("a", [[0, 1]]);
  const b = list.insert("b", [[1e9, 0]]);
  for (let round = 0; round < 5000; round++) {
    list.setTrajectory(b, [[1e9 + round, 0]]);
  }
  const queue = (list as unknown as { _events: { _heap: unknown[] } })._events;
  assert.equal(list.pendingEvents, 1);
  assert.ok(queue._heap.length <= 64, `${queue._heap.length} heap entries`);
  assert.equal(list.validate(), true);
});
