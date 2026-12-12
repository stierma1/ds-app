import test from "node:test";
import assert from "node:assert/strict";

import type { Bounds, Point } from "../../src/core/index.ts";
import {
  HistoricalRTree,
  TPRStarTree,
  TPRTree,
  ThreeDRTree,
} from "../../src/spatiotemporal/index.ts";
import type { Sample } from "../../src/spatiotemporal/index.ts";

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

function randomBetween(random: () => number, min: number, max: number): number {
  return min + random() * (max - min);
}

function pointIn(point: Point, bounds: Bounds): boolean {
  for (let axis = 0; axis < point.length; axis++) {
    if (
      (point[axis] as number) < (bounds.min[axis] as number) ||
      (point[axis] as number) > (bounds.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

function add(a: Point, b: Point, scale = 1): number[] {
  return a.map((value, axis) => value + (b[axis] as number) * scale);
}

function distance(a: Point, b: Point): number {
  let sum = 0;
  for (let axis = 0; axis < a.length; axis++) {
    const difference = (a[axis] as number) - (b[axis] as number);
    sum += difference * difference;
  }
  return Math.sqrt(sum);
}

/** Independent brute-force time-interval intersection for one moving point. */
function bruteMotionIntersects(
  position: Point,
  velocity: Point,
  anchor: number,
  bounds: Bounds,
  from: number,
  to: number,
): boolean {
  let low = from;
  let high = to;
  for (let axis = 0; axis < position.length; axis++) {
    const base =
      (position[axis] as number) - (velocity[axis] as number) * anchor;
    const slope = velocity[axis] as number;
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    if (slope === 0) {
      if (base < min || base > max) {
        return false;
      }
      continue;
    }
    const first = (min - base) / slope;
    const second = (max - base) / slope;
    low = Math.max(low, Math.min(first, second));
    high = Math.min(high, Math.max(first, second));
    if (low > high) {
      return false;
    }
  }
  return low <= high;
}

interface ModelObject<T> {
  value: T;
  position: number[];
  velocity: number[];
  seq: number;
}

function bruteSearchAt<T>(
  model: Map<number, ModelObject<T>>,
  bounds: Bounds,
  anchor: number,
  time: number,
): T[] {
  const found: Array<{ value: T; seq: number }> = [];
  for (const object of model.values()) {
    if (pointIn(add(object.position, object.velocity, time - anchor), bounds)) {
      found.push({ value: object.value, seq: object.seq });
    }
  }
  found.sort((left, right) => left.seq - right.seq);
  return found.map((entry) => entry.value);
}

function bruteSearchDuring<T>(
  model: Map<number, ModelObject<T>>,
  bounds: Bounds,
  anchor: number,
  from: number,
  to: number,
): T[] {
  const found: Array<{ value: T; seq: number }> = [];
  for (const object of model.values()) {
    if (
      bruteMotionIntersects(
        object.position,
        object.velocity,
        anchor,
        bounds,
        from,
        to,
      )
    ) {
      found.push({ value: object.value, seq: object.seq });
    }
  }
  found.sort((left, right) => left.seq - right.seq);
  return found.map((entry) => entry.value);
}

function bruteNearest<T>(
  model: Map<number, ModelObject<T>>,
  point: Point,
  anchor: number,
  time: number,
  k: number,
): T[] {
  const found: Array<{ value: T; distance: number; seq: number }> = [];
  for (const object of model.values()) {
    found.push({
      value: object.value,
      distance: distance(point, add(object.position, object.velocity, time - anchor)),
      seq: object.seq,
    });
  }
  found.sort(
    (left, right) => left.distance - right.distance || left.seq - right.seq,
  );
  return found.slice(0, k).map((entry) => entry.value);
}

for (const [name, create] of [
  ["TPRTree", () => new TPRTree<string>({ dimensions: 2, horizon: 10, maxEntries: 4 })],
  ["TPRStarTree", () => new TPRStarTree<string>({ dimensions: 2, horizon: 10, maxEntries: 4 })],
] as const) {
  test(`${name} differential-tests motion queries after random updates`, () => {
    const random = seeded(0x33_0001);
    const tree = create();
    const model = new Map<number, ModelObject<string>>();
    let anchor = 0;
    let nextId = 0;

    const check = () => {
      assert.equal(tree.validate(), true, "validate");
      assert.equal(tree.size, model.size);
      assert.equal(tree.now, anchor);
      for (let query = 0; query < 12; query++) {
        const time = anchor + randomBetween(random, 0, 18);
        const bounds: Bounds = {
          min: [randomBetween(random, -20, 5), randomBetween(random, -20, 5)],
          max: [randomBetween(random, 6, 25), randomBetween(random, 6, 25)],
        };
        assert.deepEqual(
          tree.searchAt(bounds, time),
          bruteSearchAt(model, bounds, anchor, time),
          `searchAt(${time})`,
        );
        const from = Math.max(anchor, time - randomBetween(random, 0, 8));
        const to = Math.max(from, time + randomBetween(random, 0, 4));
        assert.deepEqual(
          tree.searchDuring(bounds, from, to),
          bruteSearchDuring(model, bounds, anchor, from, to),
          `searchDuring(${from}, ${to})`,
        );
        const k = randomInt(random, 0, 5);
        const point = [
          randomBetween(random, -20, 20),
          randomBetween(random, -20, 20),
        ];
        assert.deepEqual(
          tree.nearestAt(point, time, k).map((result) => result.value),
          bruteNearest(model, point, anchor, time, k),
          `nearestAt(${time}, ${k})`,
        );
      }
    };

    for (let step = 0; step < 180; step++) {
      const action = random();
      if (action < 0.42 || model.size === 0) {
        const id = nextId++;
        const position = [
          randomBetween(random, -15, 15),
          randomBetween(random, -15, 15),
        ];
        const velocity = [
          randomBetween(random, -2, 2),
          randomBetween(random, -2, 2),
        ];
        tree.insert(id, `v${id}`, position, velocity);
        model.set(id, {
          value: `v${id}`,
          position,
          velocity,
          seq: id,
        });
      } else if (action < 0.78) {
        const ids = [...model.keys()];
        const id = ids[randomInt(random, 0, ids.length - 1)] as number;
        const object = model.get(id) as ModelObject<string>;
        const position = [
          randomBetween(random, -15, 15),
          randomBetween(random, -15, 15),
        ];
        const velocity = [
          randomBetween(random, -2, 2),
          randomBetween(random, -2, 2),
        ];
        assert.equal(tree.update(id, position, velocity), true);
        object.position = position;
        object.velocity = velocity;
      } else if (action < 0.9) {
        const ids = [...model.keys()];
        const id = ids[randomInt(random, 0, ids.length - 1)] as number;
        assert.equal(tree.delete(id), true);
        model.delete(id);
      } else {
        const delta = randomBetween(random, 0, 4);
        if (delta > 0) {
          tree.advance(anchor + delta);
          anchor += delta;
          for (const object of model.values()) {
            object.position = add(object.position, object.velocity, delta);
          }
        }
      }
      check();
    }
  });
}

test("TPRTree and TPRStarTree reject invalid operations and detect corruption", () => {
  for (const tree of [
    new TPRTree<number>({ dimensions: 2, horizon: 5, maxEntries: 3 }),
    new TPRStarTree<number>({ dimensions: 2, horizon: 5, maxEntries: 3 }),
  ]) {
    assert.throws(() => tree.insert(1, 1, [0], [0]), RangeError);
    tree.insert(1, 1, [0, 0], [1, 0]);
    assert.throws(() => tree.insert(1, 1, [0, 0], [0, 0]), RangeError);
    assert.equal(tree.update(99, [0, 0], [0, 0]), false);
    assert.equal(tree.delete(99), false);
    assert.throws(
      () => tree.searchAt({ min: [-1, -1], max: [1, 1] }, -1),
      RangeError,
    );
  }
  const tree = new TPRTree<number>({ dimensions: 2, horizon: 5, maxEntries: 3 });
  for (let id = 0; id < 20; id++) {
    tree.insert(id, id, [id, 0], [0, 0]);
  }
  assert.equal(tree.validate(), true);
  const root = (tree as unknown as { root: { bounds: { min: number[] } } }).root;
  root.bounds.min[0] -= 3;
  assert.notEqual(tree.validate(), true);
});

test("TPRTree advance tightens boxes and handles leave-and-reenter windows", () => {
  const tree = new TPRTree<string>({ dimensions: 1, horizon: 5, maxEntries: 4 });
  tree.insert(1, "car", [0], [2]);
  tree.insert(2, "bike", [100], [0]);
  const window: Bounds = { min: [8], max: [12] };
  assert.deepEqual(tree.searchAt(window, 5), ["car"]);
  assert.deepEqual(tree.searchAt(window, 10), []);
  tree.advance(6);
  assert.equal(tree.now, 6);
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.searchAt(window, 6), ["car"]);
  assert.deepEqual(tree.searchAt(window, 7), []);
  assert.throws(() => tree.searchAt(window, 4), RangeError);
  assert.deepEqual(tree.searchDuring(window, 6, 7), ["car"]);
  assert.deepEqual(tree.searchDuring(window, 7, 8), []);
  assert.throws(() => tree.advance(5), RangeError);
  assert.throws(() => tree.searchAt(window, 5), RangeError);
  assert.throws(() => tree.nearestAt([0], 5), RangeError);
});

test("HistoricalRTree answers past versions after updates and deletions", () => {
  const tree = new HistoricalRTree<string>({
    dimensions: 2,
    horizon: 10,
    maxEntries: 3,
  });
  tree.insert(1, "car", [0, 0], [1, 0]);
  tree.insert(2, "bike", [10, 10], [0, 0]);
  tree.advance(5);
  assert.equal(tree.validate(), true);
  tree.update(1, [5, 0], [0, 1]);
  tree.advance(10);
  tree.update(1, [8, 5], [0, 0]);
  tree.delete(2);
  assert.equal(tree.validate(), true);

  const atTwo: Bounds = { min: [1, -1], max: [3, 1] };
  assert.deepEqual(tree.searchAt(atTwo, 2), ["car"]);
  assert.deepEqual(tree.searchAt({ min: [4, 0], max: [6, 2] }, 6), ["car"]);
  assert.deepEqual(tree.searchAt({ min: [7, 4], max: [9, 6] }, 11), ["car"]);
  assert.deepEqual(tree.searchAt({ min: [9, 9], max: [11, 11] }, 2), ["bike"]);
  assert.deepEqual(tree.searchAt({ min: [9, 9], max: [11, 11] }, 11), []);
  assert.deepEqual(tree.nearestAt([0, 0], 2, 1).map((result) => result.value), [
    "car",
  ]);
  assert.deepEqual(tree.searchDuring({ min: [0, -1], max: [3, 1] }, 1, 3), [
    "car",
  ]);
  assert.deepEqual(tree.searchDuring({ min: [4, 0], max: [6, 2] }, 5, 7), [
    "car",
  ]);
  assert.throws(() => tree.searchAt({ min: [0, 0], max: [1, 1] }, -1), RangeError);

  const versions = (tree as unknown as {
    _versions: Array<{ time: number; root: unknown }>;
  })._versions;
  tree.advance(20);
  assert.equal(versions.length, 4);
  assert.equal(versions[2]?.root, versions[3]?.root);
  versions[2]!.time = 99;
  assert.notEqual(tree.validate(), true);
});

test("ThreeDRTree matches exact positions and segment-box intersection scans", () => {
  const tree = new ThreeDRTree<string>({ dimensions: 2, maxEntries: 3 });
  const car: Sample[] = [
    { time: 0, position: [0, 0] },
    { time: 10, position: [10, 0] },
  ];
  const bike: Sample[] = [
    { time: 0, position: [10, 10] },
    { time: 10, position: [10, 0] },
  ];
  tree.insert(1, "car", car);
  tree.insert(2, "bike", [...bike].reverse());
  assert.equal(tree.validate(), true);
  assert.equal(tree.size, 2);
  assert.deepEqual(tree.trajectory(1), car);

  assert.deepEqual(tree.searchAt({ min: [4, -1], max: [6, 1] }, 5), ["car"]);
  assert.deepEqual(tree.searchAt({ min: [9, 4], max: [11, 6] }, 5), ["bike"]);
  assert.deepEqual(tree.searchAt({ min: [4, -1], max: [6, 1] }, 5.5), ["car"]);
  assert.deepEqual(tree.searchDuring({ min: [4, -1], max: [6, 1] }, 4, 6), [
    "car",
  ]);
  assert.deepEqual(
    tree.searchDuring({ min: [0, -1], max: [9, 1] }, 0, 10),
    ["car"],
  );
  assert.deepEqual(tree.searchDuring({ min: [50, 50], max: [60, 60] }, 0, 10), []);

  const copy = tree.trajectory(1) as Sample[];
  (copy[0]!.position as number[])[0] = 99;
  assert.deepEqual(tree.trajectory(1), car);

  assert.equal(tree.delete(1), true);
  assert.equal(tree.trajectory(1), undefined);
  assert.deepEqual(tree.searchAt({ min: [4, -1], max: [6, 1] }, 5), []);
  assert.equal(tree.delete(99), false);
  assert.throws(() => tree.insert(1, "x", []), RangeError);
  assert.throws(() => tree.insert(3, "x", [{ time: 0, position: [0] }]), RangeError);
  assert.throws(() => tree.insert(2, "dup", car), RangeError);
  assert.throws(
    () => tree.searchDuring({ min: [0, 0], max: [1, 1] }, 2, 1),
    RangeError,
  );
  assert.equal(tree.validate(), true);

  const entry = (tree as unknown as {
    _entries: Map<number, { boxes: Bounds[] }>;
  })._entries.get(2);
  (entry!.boxes[0]!.min as number[])[0] += 100;  assert.notEqual(tree.validate(), true);
});

test("spatiotemporal option validation", () => {
  assert.throws(() => new TPRTree({ dimensions: 0 }), RangeError);
  assert.throws(() => new TPRTree({ dimensions: 1, horizon: -1 }), RangeError);
  assert.throws(
    () => new HistoricalRTree({ dimensions: 1, maxEntries: 2, minEntries: 2 }),
    RangeError,
  );
  assert.throws(() => new ThreeDRTree({ dimensions: 1, maxEntries: 1 }), RangeError);
});

/** Counts calls to a (private) prototype method while `run` executes. */
function countCalls(prototype: object, method: string, run: () => void): number {
  const target = prototype as Record<string, (...args: unknown[]) => unknown>;
  const original = target[method];
  assert.equal(typeof original, "function", `${method} exists`);
  let calls = 0;
  target[method] = function (this: unknown, ...args: unknown[]) {
    calls++;
    return (original as (...args: unknown[]) => unknown).apply(this, args);
  };
  try {
    run();
  } finally {
    target[method] = original as (...args: unknown[]) => unknown;
  }
  return calls;
}

test("BUG: TPRTree.update relocates the object so queries stay logarithmic", () => {
  const random = seeded(0x33_b001);
  const tree = new TPRTree<number>({ dimensions: 2, horizon: 10 });
  const count = 1500;
  for (let id = 0; id < count; id++) {
    tree.insert(
      id,
      id,
      [randomBetween(random, 0, 1000), randomBetween(random, 0, 1000)],
      [randomBetween(random, -1, 1), randomBetween(random, -1, 1)],
    );
  }
  const queries = () => {
    const local = seeded(0x33_b002);
    for (let query = 0; query < 40; query++) {
      const x = randomBetween(local, 0, 990);
      const y = randomBetween(local, 0, 990);
      tree.searchAt({ min: [x, y], max: [x + 10, y + 10] }, 0);
    }
  };
  const before = countCalls(TPRTree.prototype, "collectSearchAt", queries);
  for (let id = 0; id < count; id++) {
    tree.update(
      id,
      [randomBetween(random, 0, 1000), randomBetween(random, 0, 1000)],
      [randomBetween(random, -1, 1), randomBetween(random, -1, 1)],
    );
  }
  assert.equal(tree.validate(), true);
  const after = countCalls(TPRTree.prototype, "collectSearchAt", queries);
  assert.ok(after <= 3 * before, `visits grew from ${before} to ${after}`);
});

test("BUG: TPRTree.searchDuring reports an exact hit at from after a large advance", () => {
  const random = seeded(0x33_b003);
  let misses = 0;
  for (let trial = 0; trial < 300; trial++) {
    const tree = new TPRTree<number>({ dimensions: 2, horizon: 5 });
    const now = random() * 1e6;
    tree.advance(now);
    const position = [random() * 100, random() * 100];
    const velocity = [random() * 2 - 1, random() * 2 - 1];
    tree.insert(1, 1, position, velocity);
    const time = now + random() * 10;
    const at = add(position, velocity, time - now);
    const bounds: Bounds = { min: at, max: at };
    assert.deepEqual(tree.searchAt(bounds, time), [1]);
    if (tree.searchDuring(bounds, time, time + 1).length !== 1) {
      misses++;
    }
    if (tree.searchDuring(bounds, time, time).length !== 1) {
      misses++;
    }
  }
  assert.equal(misses, 0);
});

test("BUG: moving-object update validates its arguments before the id lookup", () => {
  for (const tree of [
    new TPRTree<number>({ dimensions: 2 }),
    new HistoricalRTree<number>({ dimensions: 2 }),
  ]) {
    assert.throws(() => tree.update(7, [Number.NaN, 0], [0, 0]), TypeError);
    assert.throws(() => tree.update(7, [0], [0, 0]), RangeError);
    assert.throws(() => tree.update(7, [0, 0], [0, 0], Number.POSITIVE_INFINITY), TypeError);
  }
});

test("BUG: HistoricalRTree delete and update do not scan every leaf", () => {
  const random = seeded(0x33_b004);
  const tree = new HistoricalRTree<number>({ dimensions: 2, horizon: 10 });
  const count = 3000;
  for (let id = 0; id < count; id++) {
    tree.insert(
      id,
      id,
      [randomBetween(random, 0, 1000), randomBetween(random, 0, 1000)],
      [randomBetween(random, -1, 1), randomBetween(random, -1, 1)],
    );
  }
  const original = Array.prototype.findIndex;
  let scans = 0;
  Array.prototype.findIndex = function (this: unknown[], ...args) {
    scans++;
    return original.apply(this, args as Parameters<typeof original>);
  } as typeof original;
  try {
    for (let id = 0; id < 100; id++) {
      tree.update(id, [randomBetween(random, 0, 1000), randomBetween(random, 0, 1000)], [0, 0]);
      tree.delete(count - 1 - id);
    }
  } finally {
    Array.prototype.findIndex = original;
  }
  assert.equal(tree.validate(), true);
  assert.ok(scans / 200 < 40, `${scans / 200} leaf scans per operation`);
});

test("BUG: HistoricalRTree tightens boxes as time advances, like the TPR-tree", () => {
  // Same workload on both trees: objects updated after a long advance. Before
  // the fix the HR-tree kept every box anchored at time zero, so its boxes grew
  // with absolute time and a small query visited several times more nodes.
  const visits = (create: () => TPRTree<number> | HistoricalRTree<number>, proto: object) => {
    const random = seeded(0x33_b005);
    const tree = create();
    const motion = (): [number[], number[]] => [
      [randomBetween(random, 0, 1000), randomBetween(random, 0, 1000)],
      [randomBetween(random, -1, 1), randomBetween(random, -1, 1)],
    ];
    for (let id = 0; id < 800; id++) {
      tree.insert(id, id, ...motion());
    }
    tree.advance(1000);
    for (let id = 0; id < 800; id++) {
      tree.update(id, ...motion());
    }
    assert.equal(tree.validate(), true);
    return countCalls(proto, "collectSearchAt", () => {
      const local = seeded(0x33_b006);
      for (let query = 0; query < 40; query++) {
        const x = randomBetween(local, 0, 990);
        const y = randomBetween(local, 0, 990);
        tree.searchAt({ min: [x, y], max: [x + 10, y + 10] }, 1000);
      }
    });
  };
  const tpr = visits(() => new TPRTree<number>({ dimensions: 2, horizon: 10 }), TPRTree.prototype);
  const hr = visits(
    () => new HistoricalRTree<number>({ dimensions: 2, horizon: 10 }),
    HistoricalRTree.prototype,
  );
  assert.ok(hr <= 1.5 * tpr, `HR visits ${hr}, TPR visits ${tpr}`);
});

test("BUG: HistoricalRTree.searchDuring walks the trees instead of every record", () => {
  const random = seeded(0x33_b007);
  const tree = new HistoricalRTree<number>({ dimensions: 2, horizon: 10 });
  for (let id = 0; id < 4000; id++) {
    tree.insert(
      id,
      id,
      [randomBetween(random, 0, 1000), randomBetween(random, 0, 1000)],
      [0, 0],
    );
  }
  tree.advance(1);
  tree.update(0, [500, 500], [0, 0]);
  const box = (local: () => number): Bounds => {
    const x = randomBetween(local, 0, 990);
    const y = randomBetween(local, 0, 990);
    return { min: [x, y], max: [x + 5, y + 5] };
  };
  // Warm up both paths before timing.
  tree.searchAt(box(random), 0.5);
  tree.searchDuring(box(random), 0, 2);
  let local = seeded(1);
  let start = performance.now();
  for (let query = 0; query < 100; query++) {
    tree.searchAt(box(local), 0.5);
  }
  const point = performance.now() - start;
  local = seeded(1);
  start = performance.now();
  for (let query = 0; query < 100; query++) {
    tree.searchDuring(box(local), 0, 2);
  }
  const interval = performance.now() - start;
  assert.ok(interval < 25 * point + 5, `searchDuring ${interval}ms vs searchAt ${point}ms`);
});

test("BUG: HistoricalRTree.searchDuring ignores a superseded version at its end time", () => {
  const tree = new HistoricalRTree<string>({ dimensions: 1 });
  tree.insert(1, "gone", [0], [1]);
  tree.insert(2, "turns", [0], [1]);
  tree.advance(5);
  tree.delete(1);
  tree.update(2, [4], [0]);
  const box: Bounds = { min: [5], max: [6] };
  assert.deepEqual(tree.searchAt(box, 5), []);
  assert.deepEqual(tree.searchAt({ min: [0], max: [4.99] }, 4.99), ["gone", "turns"]);
  assert.deepEqual(tree.searchDuring(box, 0, 5), []);
  assert.deepEqual(tree.searchDuring(box, 0, 10), []);
  assert.equal(tree.validate(), true);
});

test("BUG: ThreeDRTree.searchDuring tests the segment, not its bounding box", () => {
  const tree = new ThreeDRTree<string>({ dimensions: 2 });
  tree.insert(1, "diagonal", [
    { time: 0, position: [0, 0] },
    { time: 10, position: [10, 10] },
  ]);
  assert.deepEqual(tree.searchDuring({ min: [8, 0], max: [10, 2] }, 0, 10), []);
  assert.deepEqual(tree.searchDuring({ min: [4, 4], max: [6, 6] }, 0, 10), ["diagonal"]);
  assert.deepEqual(tree.searchDuring({ min: [4, 4], max: [6, 6] }, 7, 10), []);
  assert.deepEqual(tree.searchDuring({ min: [10, 10], max: [11, 11] }, 10, 12), ["diagonal"]);
});

test("BUG: ThreeDRTree.searchAt reports every sample that shares a timestamp", () => {
  const tree = new ThreeDRTree<string>({ dimensions: 1 });
  tree.insert(1, "jump", [
    { time: 0, position: [0] },
    { time: 5, position: [0] },
    { time: 5, position: [10] },
    { time: 10, position: [10] },
  ]);
  tree.insert(2, "burst", [
    { time: 3, position: [7] },
    { time: 3, position: [8] },
    { time: 3, position: [9] },
  ]);
  assert.deepEqual(tree.searchAt({ min: [9], max: [11] }, 5), ["jump"]);
  assert.deepEqual(tree.searchAt({ min: [-1], max: [1] }, 5), ["jump"]);
  assert.deepEqual(tree.searchAt({ min: [7], max: [7] }, 3), ["burst"]);
  assert.deepEqual(tree.searchAt({ min: [9], max: [9] }, 3), ["burst"]);
  assert.deepEqual(tree.searchAt({ min: [-1], max: [1] }, 6), []);
  assert.deepEqual(tree.searchDuring({ min: [9], max: [9] }, 3, 3), ["burst"]);
});

test("HistoricalRTree and ThreeDRTree validate detects tampered nodes and segments", () => {
  const random = seeded(0x33_c001);
  const history = new HistoricalRTree<number>({ dimensions: 2, horizon: 4, maxEntries: 3 });
  for (let id = 0; id < 30; id++) {
    history.insert(id, id, [randomBetween(random, -9, 9), randomBetween(random, -9, 9)], [0.3, -0.7]);
    if (id % 7 === 0) {
      history.advance(history.now + 1.1);
    }
  }
  history.update(3, [1, 1], [0.1, 0.2], history.now + 0.5);
  assert.equal(history.validate(), true);
  const root = (history as unknown as {
    _root: { anchor: number; bounds: { min: number[] } };
  })._root;
  root.bounds.min[0] = (root.bounds.min[0] as number) + 0.25;
  assert.notEqual(history.validate(), true);
  root.bounds.min[0] = (root.bounds.min[0] as number) - 0.25;
  assert.equal(history.validate(), true);
  const anchor = root.anchor;
  (root as { anchor: number }).anchor = history.now + 1;
  assert.notEqual(history.validate(), true);
  (root as { anchor: number }).anchor = anchor;
  assert.equal(history.validate(), true);

  const trajectories = new ThreeDRTree<number>({ dimensions: 1, maxEntries: 3 });
  for (let id = 0; id < 10; id++) {
    trajectories.insert(id, id, [
      { time: id, position: [id] },
      { time: id + 2, position: [id + 1] },
    ]);
  }
  assert.equal(trajectories.validate(), true);
  const entry = (trajectories as unknown as {
    _entries: Map<number, { segments: Array<{ index: number }> }>;
  })._entries.get(4);
  entry!.segments[0]!.index = 5;
  assert.notEqual(trajectories.validate(), true);
});
