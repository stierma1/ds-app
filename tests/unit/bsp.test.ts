import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";

import {
  BSPTree,
  classifyPolygon,
  normalizePolygon,
} from "../../src/index.ts";
import type {
  BSPOptions,
  Classification,
  Plane,
  Point,
  Polygon,
  SplitterStrategy,
} from "../../src/index.ts";

function cross(a: Point, b: Point, c: Point): number[] {
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  return [
    (u[1] as number) * (v[2] as number) - (u[2] as number) * (v[1] as number),
    (u[2] as number) * (v[0] as number) - (u[0] as number) * (v[2] as number),
    (u[0] as number) * (v[1] as number) - (u[1] as number) * (v[0] as number),
  ];
}

function dot(a: Point, b: Point): number {
  return (a[0] as number) * (b[0] as number) +
    (a[1] as number) * (b[1] as number) +
    (a[2] as number) * (b[2] as number);
}

function makePolygon(vertices: number[][], normal: number[]): Polygon {
  const winding = cross(vertices[0] as Point, vertices[1] as Point, vertices[2] as Point);
  const ordered = dot(winding, normal) < 0 ? [...vertices].reverse() : vertices;
  const offset = -dot(normal, ordered[0] as Point);
  return { vertices: ordered, plane: { normal, offset } };
}

function makeCube(
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
): Array<[Polygon, string]> {
  return [
    [makePolygon([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]], [-1, 0, 0]), "x0"],
    [makePolygon([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1, 0, 0]), "x1"],
    [makePolygon([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0, -1, 0]), "y0"],
    [makePolygon([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]], [0, 1, 0]), "y1"],
    [makePolygon([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], [0, 0, -1]), "z0"],
    [makePolygon([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0, 0, 1]), "z1"],
  ];
}

function treePairs(tree: BSPTree<string>): Array<[Polygon, string]> {
  return (tree as unknown as {
    _collectPairs(): Array<[Polygon, string]>;
  })._collectPairs();
}

function meshVolume(tree: BSPTree<string>): number {
  let sum = 0;
  for (const [polygon] of treePairs(tree)) {
    for (let index = 1; index < polygon.vertices.length - 1; index++) {
      const a = polygon.vertices[0] as Point;
      const b = polygon.vertices[index] as Point;
      const c = polygon.vertices[index + 1] as Point;
      sum +=
        ((a[0] as number) *
          ((b[1] as number) * (c[2] as number) -
            (b[2] as number) * (c[1] as number)) -
          (a[1] as number) *
            ((b[0] as number) * (c[2] as number) -
              (b[2] as number) * (c[0] as number)) +
          (a[2] as number) *
            ((b[0] as number) * (c[1] as number) -
              (b[1] as number) * (c[0] as number))) /
        6;
    }
  }
  return Math.abs(sum);
}

test("BSPTree builds an empty and a single-plane partition", () => {
  const tree = new BSPTree<string>();
  assert.equal(tree.size, 0);
  assert.equal(tree.dimensions, 0);
  assert.equal(tree.height, 0);
  assert.equal(tree.splitCount, 0);
  assert.deepEqual(tree.toArray(), []);
  assert.equal(tree.classify([0, 0, 0]), 0);
  assert.deepEqual(tree.query([0, 0, 0]), []);
  assert.deepEqual(tree.traverse([0, 0, 1]), []);
  assert.equal(tree.validate(), true);

  const planePolygon = makePolygon(
    [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
    [0, 0, 1],
  );
  tree.insert(planePolygon, "plane");
  assert.equal(tree.size, 1);
  assert.equal(tree.dimensions, 3);
  assert.equal(tree.height, 1);
  assert.equal(tree.classify([0, 0, 0]), 0);
  assert.equal(tree.classify([0, 0, 2]), 1);
  assert.equal(tree.classify([0, 0, -2]), -1);
  assert.deepEqual(tree.toArray(), ["plane"]);
  assert.deepEqual(tree.traverse([0, 0, 2]), ["plane"]);
  assert.equal(tree.validate(), true);
});

test("BSPTree classifies every polygon against a plane", () => {
  const plane: Plane = { normal: [1, 0, 0], offset: 0 };
  const front = makePolygon(
    [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]],
    [1, 0, 0],
  );
  const back = makePolygon(
    [[-1, -1, -1], [-1, 1, -1], [-1, 1, 1], [-1, -1, 1]],
    [-1, 0, 0],
  );
  const coplanar = makePolygon(
    [[0, -1, -1], [0, 1, -1], [0, 1, 1], [0, -1, 1]],
    [1, 0, 0],
  );
  const spanning = makePolygon(
    [[-2, -1, -1], [2, -1, -1], [2, 1, 1], [-2, 1, 1]],
    [0, 0, 1],
  );

  assert.equal(classifyPolygon(front, plane, 1e-9), "front");
  assert.equal(classifyPolygon(back, plane, 1e-9), "back");
  assert.equal(classifyPolygon(coplanar, plane, 1e-9), "coplanar");
  assert.equal(classifyPolygon(spanning, plane, 1e-9), "spanning");

  const expected: Record<Classification, Classification> = {
    front: "front",
    back: "back",
    coplanar: "coplanar",
    spanning: "spanning",
  };
  assert.equal(expected.spanning, "spanning");
});

test("BSPTree splits spanning polygons and deletes all fragments", () => {
  const tree = new BSPTree<string>({ splitter: "first" });
  const horizontal = makePolygon(
    [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]],
    [0, 0, 1],
  );
  const vertical = makePolygon(
    [[0, -2, -2], [0, 2, -2], [0, 2, 2], [0, -2, 2]],
    [1, 0, 0],
  );
  tree.build([
    [horizontal, "horizontal"],
    [vertical, "vertical"],
  ]);

  assert.equal(tree.size, 2);
  assert.equal(tree.splitCount, 1);
  assert.equal(tree.validate(), true);
  const traversal = tree.traverse([10, 0, 0], "front-to-back");
  assert.equal(traversal.length, 3);
  assert.equal(traversal.filter((value) => value === "vertical").length, 2);

  assert.equal(tree.delete("vertical"), true);
  assert.equal(tree.delete("vertical"), false);
  assert.equal(tree.size, 1);
  assert.equal(tree.splitCount, 0);
  assert.deepEqual(tree.toArray(), ["horizontal"]);
  assert.equal(tree.validate(), true);
});

test("BSPTree traversal orders are exact reverses for every splitter", () => {
  const strategies: SplitterStrategy[] = [
    "first",
    "random",
    "best",
    "longest",
  ];
  const entries: Array<[Polygon, string]> = [
    ...makeCube(0, 0, 0, 1, 1, 1),
    ...makeCube(0.5, 0.5, 0.5, 1.5, 1.5, 1.5),
    [makePolygon(
      [[-1, -1, 0.75], [2, -1, 0.75], [2, 2, 0.75], [-1, 2, 0.75]],
      [0, 0, 1],
    ), "slice"],
  ];
  const viewers: Point[] = [
    [10, 10, 10],
    [-5, 2, -3],
    [0.5, 0.5, 0.5],
  ];

  for (const splitter of strategies) {
    const tree = new BSPTree<string>({ splitter, rng: 7 });
    tree.build(entries);
    assert.equal(tree.validate(), true, `${splitter}: validate`);
    for (const viewer of viewers) {
      const front = tree.traverse(viewer, "front-to-back");
      const back = tree.traverse(viewer, "back-to-front");
      assert.deepEqual(
        [...back].reverse(),
        front,
        `${splitter}: traversal reverse at ${JSON.stringify(viewer)}`,
      );
    }
  }
});

test("BSPTree clips a polygon to a closed cube", () => {
  const tree = new BSPTree<string>();
  tree.build(makeCube(0, 0, 0, 1, 1, 1));
  const rectangle = makePolygon(
    [[-1, -1, 0.5], [2, -1, 0.5], [2, 2, 0.5], [-1, 2, 0.5]],
    [0, 0, 1],
  );
  const clipped = tree.clip(rectangle);
  assert.equal(clipped.length, 1);
  for (const vertex of (clipped[0] as Polygon).vertices) {
    assert.ok((vertex[0] as number) >= -1e-9 && (vertex[0] as number) <= 1 + 1e-9);
    assert.ok((vertex[1] as number) >= -1e-9 && (vertex[1] as number) <= 1 + 1e-9);
    assert.equal(vertex[2], 0.5);
  }
  assert.equal(tree.validate(), true);

  const boundary = makePolygon(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
    [0, 0, -1],
  );
  assert.equal(tree.clip(boundary).length, 1);

  const outside = makePolygon(
    [[2, 2, 2], [3, 2, 2], [3, 3, 2], [2, 3, 2]],
    [0, 0, 1],
  );
  assert.deepEqual(tree.clip(outside), []);

  const empty = new BSPTree<string>();
  assert.deepEqual(empty.clip(rectangle), []);
});

test("BSPTree CSG operations match overlapping cubes", () => {
  const left = new BSPTree<string>();
  left.build(makeCube(0, 0, 0, 1, 1, 1));
  const right = new BSPTree<string>();
  right.build(makeCube(0.5, 0.5, 0.5, 1.5, 1.5, 1.5));

  const leftBefore = left.serialize();
  const rightBefore = right.serialize();

  const union = left.union(right);
  const intersection = left.intersect(right);
  const difference = left.difference(right);
  const reverseDifference = right.difference(left);

  assert.equal(union.validate(), true);
  assert.equal(intersection.validate(), true);
  assert.equal(difference.validate(), true);
  assert.equal(reverseDifference.validate(), true);

  const close = (actual: number, expected: number): void => {
    assert.ok(
      Math.abs(actual - expected) < 1e-6,
      `${actual} != ${expected}`,
    );
  };
  close(meshVolume(union), 1.875);
  close(meshVolume(intersection), 0.125);
  close(meshVolume(difference), 0.875);
  close(meshVolume(reverseDifference), 0.875);

  assert.equal(left.serialize(), leftBefore);
  assert.equal(right.serialize(), rightBefore);
});

test("BSPTree serialization round-trips logical entries and split fragments", () => {
  const entries = makeCube(0, 0, 0, 1, 1, 1);
  entries.push([
    makePolygon(
      [[-1, -1, 0.25], [2, -1, 0.25], [2, 2, 0.25], [-1, 2, 0.25]],
      [0, 0, 1],
    ),
    "slice",
  ]);
  const tree = new BSPTree<string>({
    splitter: "best",
    epsilon: 1e-7,
    rng: 3,
  });
  tree.build(entries);

  const restored = BSPTree.deserialize<string>(tree.serialize(), { rng: 3 });
  assert.equal(restored.validate(), true);
  assert.equal(restored.epsilon, 1e-7);
  assert.equal(restored.splitter, "best");
  assert.equal(restored.dimensions, 3);
  assert.deepEqual(restored.toArray(), tree.toArray());
  assert.equal(restored.splitCount, tree.splitCount);
  for (const viewer of [
    [10, 10, 10],
    [-1, -1, -1],
    [0.5, 0.5, 0.5],
  ] as Point[]) {
    assert.deepEqual(
      restored.traverse(viewer, "front-to-back"),
      tree.traverse(viewer, "front-to-back"),
    );
  }

  tree.insert(
    makePolygon(
      [[2, -1, -1], [2, 1, -1], [2, 1, 1], [2, -1, 1]],
      [1, 0, 0],
    ),
    "extra",
  );
  assert.deepEqual(tree.toArray(), [
    ...entries.map(([, value]) => value),
    "extra",
  ]);
  assert.equal(tree.validate(), true);
  assert.equal(tree.delete("slice"), true);
  assert.equal(tree.validate(), true);
  assert.equal(tree.delete("extra"), true);
  assert.equal(tree.validate(), true);
});

test("BSPTree validation detects structural corruption", () => {
  const tree = new BSPTree<string>();
  tree.build(makeCube(0, 0, 0, 1, 1, 1));
  const internals = tree as unknown as {
    _root: {
      plane: Plane;
      entries: Array<{ polygon: Polygon }>;
      front: unknown;
      back: unknown;
    };
  };
  const root = internals._root;

  const originalNormal = [...root.plane.normal];
  root.plane.normal = root.plane.normal.map((value) => value * 2);
  assert.equal(
    typeof tree.validate(),
    "string",
    "an unnormalized plane is detected",
  );
  root.plane.normal = originalNormal;
  assert.equal(tree.validate(), true);

  const target = root.entries[0] as { polygon: Polygon };
  const originalVertex = target.polygon.vertices[0] as number[];
  const moved = [...originalVertex];
  moved[0] = (moved[0] as number) + 5;
  (target.polygon.vertices as number[][])[0] = moved;
  assert.equal(
    typeof tree.validate(),
    "string",
    "a misclassified polygon is detected",
  );
  (target.polygon.vertices as number[][])[0] = originalVertex;
  assert.equal(tree.validate(), true);

  const front = root.front;
  const back = root.back;
  root.front = back;
  root.back = front;
  assert.equal(
    typeof tree.validate(),
    "string",
    "a broken front/back link is detected",
  );

  root.front = front;
  root.back = back;
  assert.equal(tree.validate(), true);
});

test("BSPTree insert and delete match a linear model", () => {
  const tree = new BSPTree<string>({ splitter: "first" });
  const model: Array<{ value: string; active: boolean }> = [];
  const random = (() => {
    let state = 0x5eed >>> 0;
    return (): number => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 0x1_0000_0000;
    };
  })();

  for (let index = 0; index < 60; index++) {
    if (model.some((entry) => entry.active) && random() < 0.4) {
      const active = model.filter((entry) => entry.active);
      const target = active[Math.floor(random() * active.length)] as {
        value: string;
        active: boolean;
      };
      assert.equal(tree.delete(target.value), true);
      target.active = false;
    } else {
      const x = Math.floor(random() * 5);
      const y = Math.floor(random() * 5);
      const z = Math.floor(random() * 5);
      const value = `p-${index}`;
      tree.insert(
        makePolygon(
          [
            [x, y, z],
            [x + 1, y, z],
            [x + 1, y + 1, z],
            [x, y + 1, z],
          ],
          [0, 0, 1],
        ),
        value,
      );
      model.push({ value, active: true });
    }
    assert.equal(tree.validate(), true);
    assert.equal(tree.size, model.filter((entry) => entry.active).length);
    assert.deepEqual(
      tree.toArray(),
      model.filter((entry) => entry.active).map((entry) => entry.value),
    );
  }
});

test("BSPTree traverses a degenerate tree without recursion", () => {
  const count = 4_000;
  const entries: Array<[Polygon, number]> = [];
  for (let index = 0; index < count; index++) {
    entries.push([
      makePolygon(
        [
          [index, 0, 0],
          [index, 1, 0],
          [index, 1, 1],
          [index, 0, 1],
        ],
        [1, 0, 0],
      ),
      index,
    ]);
  }
  const tree = new BSPTree<number>({ splitter: "first" });
  tree.build(entries);
  assert.equal(tree.height, count);
  assert.equal(tree.validate(), true);
  assert.equal(tree.traverse([count + 10, 0, 0]).length, count);
  assert.equal(tree.traverse([count + 10, 0, 0], "front-to-back").length, count);
});

test("BSPTree rejects malformed polygons, options, and payloads", () => {
  const tree = new BSPTree<string>();
  assert.throws(() => new BSPTree<string>({ epsilon: -1 }), RangeError);
  assert.throws(
    () =>
      new BSPTree<string>({
        splitter: "unknown" as SplitterStrategy,
      }),
    TypeError,
  );
  assert.throws(
    () =>
      tree.build([
        [makePolygon([[0, 0], [1, 0], [0, 1]], [0, 0, 1]), "2d"],
      ]),
    RangeError,
  );
  assert.throws(
    () =>
      tree.build([
        [makePolygon([[0, 0, 0], [0, 1, 0], [1, 0, 0]], [0, 0, 0]), "zero"],
      ]),
    TypeError,
  );

  const valid = new BSPTree<string>();
  valid.build(makeCube(0, 0, 0, 1, 1, 1));
  const record = JSON.parse(valid.serialize()) as Record<string, unknown>;
  const broken = { ...record, epsilon: -1 };
  assert.throws(() => BSPTree.deserialize(broken), TypeError);
  const wrongVersion = { ...record, version: 99 };
  assert.throws(() => BSPTree.deserialize(wrongVersion), TypeError);
  const wrongType = { ...record, type: "Other" };
  assert.throws(() => BSPTree.deserialize(wrongType), TypeError);

  const malformedEntry = {
    ...record,
    entries: [[{ vertices: [[0, 0, 0]], plane: { normal: [0, 0, 1], offset: 0 } }, "x"]],
  };
  assert.throws(() => BSPTree.deserialize(malformedEntry), TypeError);
});

test("BSPTree build options are applied and validated before replacement", () => {
  const tree = new BSPTree<string>();
  tree.build(makeCube(0, 0, 0, 1, 1, 1));
  const before = tree.serialize();
  const options: BSPOptions = { splitter: "best", epsilon: 1e-6, rng: 1 };
  tree.build(makeCube(0, 0, 0, 2, 2, 2), options);
  assert.equal(tree.splitter, "best");
  assert.equal(tree.epsilon, 1e-6);
  assert.equal(tree.validate(), true);

  assert.throws(
    () => tree.build(makeCube(0, 0, 0, 1, 1, 1), { epsilon: -1 }),
    RangeError,
  );
  assert.equal(tree.splitter, "best");
  assert.equal(tree.epsilon, 1e-6);
  const after = tree.serialize();
  assert.equal(JSON.parse(after).epsilon, 1e-6);
  assert.notEqual(before, after);

  assert.throws(
    () =>
      tree.build([
        [makePolygon([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 0, 1]), "ok"],
        [makePolygon([[0, 0], [1, 0], [0, 1]], [0, 0, 1]), "bad"],
      ]),
    RangeError,
  );
  assert.equal(tree.serialize(), after);
});

test("normalizePolygon copies input and normalizes planes", () => {
  const source = {
    vertices: [
      [0, 0, 0.5],
      [2, 0, 0.5],
      [0, 2, 0.5],
    ],
    plane: { normal: [0, 0, 10], offset: -5 },
    data: { label: "test" },
  };
  const polygon = normalizePolygon(source, 3);
  const length = Math.hypot(...polygon.plane.normal);
  assert.ok(Math.abs(length - 1) < 1e-12);
  assert.equal(polygon.plane.offset, -0.5);
  assert.notEqual(polygon.vertices, source.vertices);
  assert.notEqual(polygon.plane.normal, source.plane.normal);
  assert.deepEqual(polygon.data, { label: "test" });
});

/* ---- Phase 6 BSP audit (2026-12-02): failing tests that demonstrate bugs ---- */

/**
 * Runs `run` while counting Array iterator creations (every `for...of`/spread over an array).
 * Throws once `limit` is exceeded so a non-terminating build fails fast instead of hanging.
 */
function withArrayIterationBudget<R>(limit: number, run: () => R): { result?: R; count: number; exceeded: boolean } {
  const proto = Array.prototype as unknown as Record<symbol, (this: unknown[]) => Iterator<unknown>>;
  const original = proto[Symbol.iterator] as (this: unknown[]) => Iterator<unknown>;
  let count = 0;
  const marker = new Error("array iteration budget exceeded");
  proto[Symbol.iterator] = function (this: unknown[]) {
    count++;
    if (count > limit) {
      throw marker;
    }
    return original.call(this);
  };
  try {
    const result = run();
    return { result, count, exceeded: false };
  } catch (error) {
    if (error === marker) {
      return { count, exceeded: true };
    }
    throw error;
  } finally {
    proto[Symbol.iterator] = original;
  }
}

/** Triangle whose plane is computed in floating point from its own vertices. */
function exactTriangle(a: number[], b: number[], c: number[]): Polygon {
  const n = cross(a, b, c);
  const length = Math.hypot(...n);
  const normal = n.map((value) => value / length);
  return { vertices: [a, b, c], plane: { normal, offset: -dot(normal, a) } };
}

/** Parallel triangles x = i (normal +x) in median-first order: a balanced tree of height ~log2 n. */
function balancedSlabs(count: number): BSPTree<number> {
  const order: Array<[Polygon, number]> = [];
  const visit = (lo: number, hi: number): void => {
    if (lo > hi) {
      return;
    }
    const mid = (lo + hi) >> 1;
    order.push([makePolygon([[mid, 0, 0], [mid, 1, 0], [mid, 0, 1]], [1, 0, 0]), mid]);
    visit(lo, mid - 1);
    visit(mid + 1, hi);
  };
  visit(0, count - 1);
  const tree = new BSPTree<number>({ splitter: "first" });
  tree.build(order);
  return tree;
}

/** Parallel triangles x = i in sorted order: a degenerate chain of height `count`. */
function chainSlabs(count: number): BSPTree<number> {
  const entries: Array<[Polygon, number]> = [];
  for (let index = 0; index < count; index++) {
    entries.push([makePolygon([[index, 0, 0], [index, 1, 0], [index, 0, 1]], [1, 0, 0]), index]);
  }
  const tree = new BSPTree<number>({ splitter: "first" });
  tree.build(entries);
  return tree;
}

test("BUG: build never terminates when epsilon is 0 and a polygon is coplanar only up to rounding", () => {
  // The plane is computed from the vertices; b and c sit 5.6e-17 off it. With the allowed
  // epsilon 0, _buildCore re-classifies the splitter against its own plane, gets "front",
  // and creates an endless chain of nodes with the same plane (bsp-tree.ts:940-957).
  const triangle = exactTriangle([0.1, 0.2, 0.3], [0.7, 0.15, 0.35], [0.3, 0.9, 0.05]);
  const tree = new BSPTree<string>({ epsilon: 0 });
  const run = withArrayIterationBudget(200_000, () => tree.build([[triangle, "t"]]));
  assert.equal(run.exceeded, false, `build of one triangle did not terminate (${run.count} array iterations, height ${tree.height})`);
  assert.equal(tree.height, 1);
  assert.equal(tree.validate(), true);
});

test("BUG: absolute epsilon — a rotated unit cube at 1e6 coordinates never finishes building", () => {
  // Same cube that builds with height 6 at scale 1..1e5. At 1e6 the rounding in
  // dot(normal, vertex) + offset exceeds the absolute 1e-9 tolerance (geometry.ts:200),
  // faces span their own planes, and build loops until the heap is exhausted.
  const ca = Math.cos(0.3);
  const sa = Math.sin(0.3);
  const cb = Math.cos(0.7);
  const sb = Math.sin(0.7);
  const rotate = (p: number[]): number[] => {
    const x = (p[0] as number) * ca - (p[1] as number) * sa;
    const y = (p[0] as number) * sa + (p[1] as number) * ca;
    const z = p[2] as number;
    return [x, y * cb - z * sb, y * sb + z * cb];
  };
  const scaled = (scale: number): Array<[Polygon, string]> =>
    makeCube(0, 0, 0, 1, 1, 1).map(([polygon, value]) => {
      const vertices = polygon.vertices.map((vertex) =>
        rotate(vertex as number[]).map((c, axis) => c * scale + scale * (3 + 2 * axis)),
      );
      const normal = rotate(polygon.plane.normal as number[]);
      return [{ vertices, plane: { normal, offset: -dot(normal, vertices[0] as Point) } }, value];
    });

  const reference = new BSPTree<string>();
  reference.build(scaled(1e5));
  assert.equal(reference.height, 6);

  const tree = new BSPTree<string>();
  const run = withArrayIterationBudget(200_000, () => tree.build(scaled(1e6)));
  assert.equal(run.exceeded, false, `build of a 6-face cube at 1e6 did not terminate (height reached ${tree.height})`);
  assert.equal(tree.height, 6);
  assert.equal(tree.validate(), true);
});

test("BUG: absolute epsilon — validate() rejects a tree built by insert() of a correctly-planed triangle at 1e8", () => {
  // The plane is computed from the vertices; at 1e8 the rounding of the signed distance is
  // ~1.5e-8 > 1e-9, so validate's classifyPolygon (bsp-tree.ts:805) calls it non-coplanar.
  const s = 1e8;
  const triangle = exactTriangle(
    [0.3 * s + 0.1, 0.7 * s, 0.2 * s],
    [0.9 * s, 0.1 * s + 0.3, 0.5 * s],
    [0.4 * s, 0.6 * s, 0.95 * s + 0.7],
  );
  const tree = new BSPTree<string>();
  tree.insert(triangle, "t");
  assert.equal(tree.validate(), true);
});

test("BUG: absolute epsilon — a cube scaled by 1e-10 collapses into one node and classify(center) is 0", () => {
  // At scale 1 the cube gives height 6 and classify(center) = -1. At 1e-10 every vertex is
  // within the absolute 1e-9 tolerance of every plane, so all faces are "coplanar" with the root.
  const s = 1e-10;
  const entries: Array<[Polygon, string]> = makeCube(0, 0, 0, s, s, s);
  const tree = new BSPTree<string>();
  tree.build(entries);
  assert.equal(tree.height, 6, "all six faces were stored at the root");
  assert.equal(tree.classify([s / 2, s / 2, s / 2]), -1, "cube center must be inside");
  assert.equal(tree.classify([3 * s, 3 * s, 3 * s]), 1, "far point must be outside");
});

test("BUG: polygons whose vertices are off their supporting plane are accepted", () => {
  // normalizePolygon (geometry.ts:124) never checks that vertices lie on `plane`. insert()
  // then stores a tree that validate() rejects, and build()/deserialize() loop forever.
  const warped: Polygon = {
    vertices: [[0, 0, 0], [1, 0, 0], [1, 1, 1e-3], [0, 1, 0]],
    plane: { normal: [0, 0, 1], offset: 0 },
  };
  const inserted = new BSPTree<string>();
  let insertThrew = false;
  try {
    inserted.insert(warped, "w");
  } catch {
    insertThrew = true;
  }
  assert.ok(insertThrew || inserted.validate() === true, `insert accepted it and validate() says: ${String(inserted.validate())}`);

  const good = new BSPTree<string>();
  good.build([[makePolygon([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 0, 1]), "q"]]);
  const record = JSON.parse(good.serialize()) as { entries: Array<[{ vertices: number[][] }, string]> };
  ((record.entries[0] as [{ vertices: number[][] }, string])[0].vertices[2] as number[])[2] = 1e-3;
  let threw = false;
  const run = withArrayIterationBudget(200_000, () => {
    try {
      BSPTree.deserialize<string>(record);
    } catch (error) {
      if (error instanceof TypeError || error instanceof RangeError) {
        threw = true;
        return;
      }
      throw error;
    }
  });
  assert.equal(run.exceeded, false, "deserialize of a corrupt (non-planar) payload did not terminate");
  assert.equal(threw, true, "a non-planar payload must be rejected");
});

test("BUG: intersect()/difference() results serialize un-inverted polygons, so a round trip gives the complement", () => {
  // _invert (bsp-tree.ts:1211) rewrites stored fragments but not LogicalEntry.polygon, which
  // serialize() (bsp-tree.ts:665) writes out.
  const left = new BSPTree<string>();
  left.build(makeCube(0, 0, 0, 1, 1, 1));
  const right = new BSPTree<string>();
  right.build(makeCube(0.5, 0.5, 0.5, 1.5, 1.5, 1.5));
  for (const [name, result] of [
    ["intersect", left.intersect(right)],
    ["difference", left.difference(right)],
  ] as const) {
    const restored = BSPTree.deserialize<string>(result.serialize());
    for (const point of [[0.75, 0.75, 0.75], [0.25, 0.25, 0.25], [3, 3, 3]] as Point[]) {
      assert.equal(
        restored.classify(point),
        result.classify(point),
        `${name}: round trip changed classify(${JSON.stringify(point)})`,
      );
    }
  }
});

test("BUG: validate() only checks the parent plane, so a polygon behind its grandparent plane passes", () => {
  // README invariant 3 / doc: "every stored polygon in a front subtree is on the front side of
  // each ancestor plane". validate() keeps only parentPlane (bsp-tree.ts:726-841).
  const tree = new BSPTree<string>({ splitter: "first" });
  tree.build([
    [makePolygon([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], [0, 0, 1]), "root"],
    [makePolygon([[0, -1, 1], [0, 1, 1], [0, 1, 2], [0, -1, 2]], [1, 0, 0]), "child"],
    [makePolygon([[1, -1, 1], [1, 1, 1], [1, 1, 2], [1, -1, 2]], [1, 0, 0]), "grandchild"],
  ]);
  assert.equal(tree.validate(), true);
  const root = (tree as unknown as {
    _root: { front: { front: { entries: Array<{ polygon: Polygon }> } } };
  })._root;
  const stored = root.front.front.entries[0] as { polygon: Polygon };
  // Move the grandchild below the root plane z = 0; it stays on x = 1 (front of its parent x = 0).
  stored.polygon.vertices = stored.polygon.vertices.map((vertex) => [
    vertex[0] as number,
    vertex[1] as number,
    (vertex[2] as number) - 3,
  ]);
  assert.equal(typeof tree.validate(), "string", "a polygon on the wrong side of the root plane was accepted");
});

test("BUG: query() scans every logical entry, O(n) instead of the documented O(log n) average", () => {
  // bsp-tree.ts:475-479 loops over this._entries after the root-to-leaf walk.
  const counts: number[] = [];
  for (const size of [256, 1024, 4096]) {
    const tree = balancedSlabs(size);
    assert.ok(tree.height <= 14);
    const has = Set.prototype.has;
    let calls = 0;
    Set.prototype.has = function (this: Set<unknown>, value: unknown): boolean {
      calls++;
      return has.call(this, value);
    };
    try {
      tree.query([size / 2 + 0.5, 0.2, 0.2]);
    } finally {
      Set.prototype.has = has;
    }
    counts.push(calls);
  }
  // A path of ~log2 n nodes should not need n membership checks.
  assert.ok((counts[2] as number) <= 64, `query probes per size 256/1024/4096: ${counts.join(", ")}`);
});

test("BUG: delete() walks the whole tree in _pruneEmpty, O(n) instead of the documented O(log n) average", () => {
  // _pruneEmpty (bsp-tree.ts:1124) post-orders every node and records each in a Map.
  const counts: number[] = [];
  for (const size of [256, 1024, 4096]) {
    const tree = balancedSlabs(size);
    const set = Map.prototype.set;
    let calls = 0;
    Map.prototype.set = function (this: Map<unknown, unknown>, key: unknown, value: unknown) {
      calls++;
      return set.call(this, key, value);
    };
    try {
      assert.equal(tree.delete(3), true);
    } finally {
      Map.prototype.set = set;
    }
    counts.push(calls);
  }
  assert.ok((counts[2] as number) <= 64, `nodes visited by one delete for size 256/1024/4096: ${counts.join(", ")}`);
});

test("BUG: deleted logical entries are never compacted, so _entries grows with history", () => {
  // delete() only flips `active` (bsp-tree.ts:364); _entries is reset only when size hits 0.
  // toArray, query, serialize and validate then cost O(total inserts ever).
  const tree = new BSPTree<number>();
  tree.insert(makePolygon([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [0, 0, 1]), -1);
  for (let index = 0; index < 2_000; index++) {
    tree.insert(makePolygon([[0, 0, index + 1], [1, 0, index + 1], [1, 1, index + 1]], [0, 0, 1]), index);
    assert.equal(tree.delete(index), true);
  }
  assert.equal(tree.size, 1);
  const entries = (tree as unknown as { _entries: unknown[] })._entries;
  assert.ok(entries.length <= 64, `size 1 but ${entries.length} logical entries retained`);
});

test("BUG: clip() and union() recurse once per tree level and overflow the stack on a degenerate tree", () => {
  // _clipPairsNode (bsp-tree.ts:1290) is recursive, while build/traverse use explicit stacks.
  // In-process overflow depth depends on JIT frame sizes (~3,000-4,000 levels by default), so
  // run a 1,500-deep chain in a child with a 100 KB stack: traverse (explicit stack) is the control.
  const script = `
import { BSPTree } from ${JSON.stringify(new URL("../../src/bsp/index.ts", import.meta.url).pathname)};
const tri = (x) => ({ vertices: [[x, 0, 0], [x, 1, 0], [x, 0, 1]], plane: { normal: [1, 0, 0], offset: -x } });
const n = 1500;
const tree = new BSPTree({ splitter: "first" });
tree.build(Array.from({ length: n }, (_, i) => [tri(i), i]));
const out = { height: tree.height, traverse: tree.traverse([n + 1, 0, 0]).length };
for (const op of ["clip", "union"]) {
  try {
    out[op] = op === "clip" ? tree.clip(tri(0.5)).length : tree.union(tree).validate();
  } catch (error) {
    out[op] = String(error && error.message);
  }
}
console.log(JSON.stringify(out));`;
  const child = spawnSync(
    process.execPath,
    ["--stack-size=100", "--input-type=module", "-e", script],
    { encoding: "utf8" },
  );
  assert.equal(child.status, 0, child.stderr);
  const out = JSON.parse(child.stdout.trim()) as Record<string, unknown>;
  assert.equal(out["height"], 1500);
  assert.equal(out["traverse"], 1500, "control: explicit-stack traversal works at this stack size");
  assert.equal(out["clip"], 1, `clip: ${String(out["clip"])}`);
  assert.equal(out["union"], true, `union: ${String(out["union"])}`);
});

test("BUG: clip() rebuilds the whole tree, Θ(n²) on a degenerate tree instead of O(n + k)", () => {
  // clip() calls _cloneForBoolean() (bsp-tree.ts:581), a full _buildCore of every fragment,
  // which is quadratic on a chain. Count array iterations (one per polygon classification).
  const counts: number[] = [];
  for (const size of [200, 400]) {
    const tree = chainSlabs(size);
    const probe = makePolygon([[0.5, 0, 0], [0.5, 1, 0], [0.5, 0, 1]], [1, 0, 0]);
    counts.push(withArrayIterationBudget(10_000_000, () => tree.clip(probe)).count);
  }
  const ratio = (counts[1] as number) / (counts[0] as number);
  assert.ok(ratio < 3, `clip work for n = 200/400: ${counts.join(", ")} (growth ×${ratio.toFixed(2)}; linear is ×2)`);
});

test("BUG: clip() and CSG consume the input tree's random source, changing its later builds", () => {
  // _cloneForBoolean/_optionsSnapshot (bsp-tree.ts:857-862) hand this._rng to the clone, whose
  // build draws from it. The doc says CSG never mutates its inputs; clip is a query.
  const entries: Array<[Polygon, string]> = [
    ...makeCube(0, 0, 0, 1, 1, 1),
    ...makeCube(0.3, 0.2, 0.1, 1.4, 1.3, 1.2).map(([p, v]) => [p, `b${v}`] as [Polygon, string]),
    ...makeCube(-0.5, 0.4, 0.2, 0.6, 0.9, 2).map(([p, v]) => [p, `c${v}`] as [Polygon, string]),
  ];
  const used = new BSPTree<string>({ splitter: "random", rng: 5 });
  const untouched = new BSPTree<string>({ splitter: "random", rng: 5 });
  used.build(entries);
  untouched.build(entries);
  const other = new BSPTree<string>();
  other.build(makeCube(0.5, 0.5, 0.5, 2, 2, 2));
  used.clip(makePolygon([[-1, -1, 0.5], [2, -1, 0.5], [2, 2, 0.5]], [0, 0, 1]));
  used.union(other);
  used.build(entries);
  untouched.build(entries);
  assert.equal(used.splitCount, untouched.splitCount, "rebuild after clip/union differs from an identical untouched tree");
  assert.deepEqual(used.traverse([3, 4, 5]), untouched.traverse([3, 4, 5]));
});

/** Signed volume enclosed by a tree's stored fragments, measured relative to `origin`. */
function signedVolumeAbout(tree: BSPTree<string>, origin: number[]): number {
  let sum = 0;
  for (const [polygon] of treePairs(tree)) {
    const v = polygon.vertices.map((vertex) => vertex.map((c, k) => c - (origin[k] as number)));
    for (let index = 1; index < v.length - 1; index++) {
      sum += dot(v[0] as Point, cross([0, 0, 0], v[index] as Point, v[index + 1] as Point)) / 6;
    }
  }
  return sum;
}

test("BUG: a wall through the origin whose offset is a rounding residue is rejected as non-planar", () => {
  // planeTolerance scaled by max(|offset|, |vertex|) only, so the origin vertex got a zero
  // tolerance and its distance (the -1.4e-17 offset residue) failed the planarity test.
  const angle = 0.0274;
  const normal = [Math.cos(angle), Math.sin(angle), 0];
  const along = [-Math.sin(angle) * 3, Math.cos(angle) * 3, 0];
  const vertices = [[along[0] as number, along[1] as number, 0], [along[0] as number, along[1] as number, 2], [0, 0, 2], [0, 0, 0]];
  const offset = -((normal[0] as number) * (vertices[0]![0] as number) + (normal[1] as number) * (vertices[0]![1] as number));
  assert.notEqual(offset, 0);
  const tree = new BSPTree<string>();
  tree.insert({ vertices, plane: { normal, offset } }, "wall");
  assert.equal(tree.validate(), true);
  const shifted = new BSPTree<string>();
  shifted.build([[{ vertices, plane: { normal, offset } }, "wall"], [makePolygon([[1, -1, 1], [1, 1, 1], [-1, 1, 1]], [0, 0, 1]), "floor"]]);
  assert.equal(shifted.validate(), true);
});

test("BUG: epsilon scales with coordinate magnitude, so unit cubes translated by 1e9 merge into one plane", () => {
  // A 1e-9 relative tolerance at |x| = 1e9 is 1 unit: every face of a unit cube was "coplanar".
  const shift = 1e9;
  const translate = (entries: Array<[Polygon, string]>): Array<[Polygon, string]> =>
    entries.map(([polygon, value]) => [{
      vertices: polygon.vertices.map((vertex) => vertex.map((c) => c + shift)),
      plane: { normal: polygon.plane.normal, offset: polygon.plane.offset - dot(polygon.plane.normal, [shift, shift, shift]) },
    }, value]);
  const build = (entries: Array<[Polygon, string]>): BSPTree<string> => {
    const tree = new BSPTree<string>();
    tree.build(translate(entries));
    return tree;
  };
  const a = build(makeCube(0, 0, 0, 1, 1, 1));
  const b = build(makeCube(2, 0, 0, 3, 1, 1));
  const c = build(makeCube(0.5, 0, 0, 1.5, 1, 1));
  assert.equal(a.classify([shift + 0.5, shift + 0.5, shift + 0.5]), -1);
  assert.equal(a.classify([shift + 1.5, shift + 0.5, shift + 0.5]), 1);
  const origin = [shift, shift, shift];
  assert.ok(Math.abs(signedVolumeAbout(a.union(b), origin) - 2) < 1e-6);
  assert.ok(Math.abs(signedVolumeAbout(a.intersect(c), origin) - 0.5) < 1e-6);
  assert.ok(Math.abs(signedVolumeAbout(a.difference(c), origin) - 0.5) < 1e-6);
});

test("BUG: a collinear (zero-area) polygon is accepted and vanishes when split, leaving an entry without fragments", () => {
  const wall = makePolygon([[0, 0, 0], [0, 1, 0], [0, 1, 1]], [1, 0, 0]);
  const segment: Polygon = { vertices: [[-1, 0.5, 0], [0, 0.5, 0], [1, 0.5, 0]], plane: { normal: [0, 0, 1], offset: 0 } };
  const point: Polygon = { vertices: [[2, 2, 0], [2, 2, 0], [2, 2, 0]], plane: { normal: [0, 0, 1], offset: 0 } };
  for (const degenerate of [segment, point]) {
    const built = new BSPTree<string>();
    assert.throws(() => built.build([[wall, "w"], [degenerate, "d"]]), TypeError);
    assert.equal(built.size, 0);
    const inserted = new BSPTree<string>();
    inserted.insert(wall, "w");
    assert.throws(() => inserted.insert(degenerate, "d"), TypeError);
    assert.equal(inserted.size, 1);
    assert.equal(inserted.validate(), true);
  }
});

test("BUG: build() with a misbehaving random source leaves a half-built tree", () => {
  const tree = new BSPTree<string>();
  tree.build(makeCube(0, 0, 0, 1, 1, 1));
  const before = tree.serialize();
  let calls = 0;
  const bad = { next: (): number => (++calls > 2 ? 5 : 0.3) };
  assert.throws(
    () => tree.build(makeCube(0, 0, 0, 2, 2, 2), { splitter: "random", rng: bad as unknown as number }),
    TypeError,
  );
  assert.equal(tree.validate(), true);
  assert.equal(tree.serialize(), before);
  assert.equal(tree.splitter, "first");
});

test("BUG: validate() misses a corrupted value index, reordered entries, and a fragment detached from the tree", () => {
  const index = new BSPTree<string>();
  index.build(makeCube(0, 0, 0, 1, 1, 1));
  (index as unknown as { _byValue: Map<string, unknown> })._byValue.delete("x0");
  assert.equal(typeof index.validate(), "string", "a value missing from the index (delete then fails) was accepted");

  const order = new BSPTree<string>();
  order.build(makeCube(0, 0, 0, 1, 1, 1));
  (order as unknown as { _entries: unknown[] })._entries.reverse();
  assert.equal(typeof order.validate(), "string", "entries out of insertion order were accepted");

  const detached = new BSPTree<string>();
  detached.build(makeCube(0, 0, 0, 1, 1, 1));
  type Stored = { node: { entries: unknown[] } | null };
  const internals = detached as unknown as { _entries: Array<{ fragments: Stored[] }>; _splitCount: number };
  const first = internals._entries[0]!.fragments[0]!;
  first.node!.entries.splice(first.node!.entries.indexOf(first), 1);
  const second = internals._entries[1]!.fragments;
  second.push({ ...second[0]! });
  assert.equal(typeof detached.validate(), "string");
  // Same corruption with the split counter adjusted so only the ownership check can see it.
  const hidden = new BSPTree<string>();
  hidden.build(makeCube(0, 0, 0, 1, 1, 1));
  const hiddenInternals = hidden as unknown as { _entries: Array<{ fragments: Stored[] }> };
  const extra = hiddenInternals._entries[2]!.fragments;
  extra.push({ ...extra[0]!, node: null });
  assert.equal(typeof hidden.validate(), "string", "a fragment that is not stored in the tree was accepted");
});

test("BUG: delete() is linear in coplanar fragments per node and in duplicate values", () => {
  // node.entries.indexOf/splice and bucket.splice(0, 1) make each delete O(m) on a floor of m
  // coplanar tiles or on m entries sharing one value: deleting them all is Θ(m²).
  const work = (size: number): number => {
    const tile = (i: number): Polygon => ({ vertices: [[i, 0, 0], [i + 1, 0, 0], [i + 1, 1, 0]], plane: { normal: [0, 0, 1], offset: 0 } });
    const slab = (i: number): Polygon => ({ vertices: [[0, 0, i], [1, 0, i], [1, 1, i]], plane: { normal: [0, 0, 1], offset: -i } });
    const floor = new BSPTree<number>();
    floor.build(Array.from({ length: size }, (_, i) => [tile(i), i] as [Polygon, number]));
    const same = new BSPTree<string>({ splitter: "random", rng: 3 });
    same.build(Array.from({ length: size }, (_, i) => [slab(i), "x"] as [Polygon, string]));
    const proto = Array.prototype as unknown as Record<string, (...args: unknown[]) => unknown>;
    const names = ["indexOf", "splice", "lastIndexOf", "includes", "findIndex", "filter", "slice", "shift", "unshift"];
    const originals = names.map((name) => proto[name]!);
    let total = 0;
    names.forEach((name, i) => {
      proto[name] = function (this: unknown[], ...args: unknown[]) {
        total += this.length;
        return originals[i]!.apply(this, args);
      };
    });
    try {
      for (let i = size - 1; i >= 0; i--) {
        floor.delete(i);
      }
      for (let i = 0; i < size; i++) {
        same.delete("x");
      }
    } finally {
      names.forEach((name, i) => {
        proto[name] = originals[i]!;
      });
    }
    assert.equal(floor.size + same.size, 0);
    return total;
  };
  const small = work(500);
  const large = work(2000);
  assert.ok(large <= 8 * Math.max(small, 2000), `array work for 500 / 2000 deletes: ${small} / ${large} (quadratic grows ×16)`);
});

test("BUG: deserialize() throws RangeError, not TypeError, for a payload vertex or normal of the wrong dimension", () => {
  const tree = new BSPTree<string>();
  tree.build(makeCube(0, 0, 0, 1, 1, 1));
  const payload = JSON.parse(tree.serialize()) as { dimensions: number; entries: Array<[{ vertices: number[][]; plane: { normal: number[] } }, string]> };
  const vertex = structuredClone(payload);
  vertex.entries[0]![0].vertices[0] = [0, 0];
  assert.throws(() => BSPTree.deserialize(vertex), TypeError);
  const normal = structuredClone(payload);
  normal.entries[0]![0].plane.normal = [1, 0];
  assert.throws(() => BSPTree.deserialize(normal), TypeError);
  const dimensions = structuredClone(payload);
  dimensions.dimensions = 4;
  assert.throws(() => BSPTree.deserialize(dimensions), TypeError);
});

/** Deterministic xorshift32 in [0, 1). */
function xorshift(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state ^= state << 13;
    state >>>= 0;
    state ^= state >>> 17;
    state ^= state << 5;
    state >>>= 0;
    return state / 4294967296;
  };
}

test("BSPTree CSG chains on integer boxes match exact volume, closure, and point membership", () => {
  // Integer boxes produce coplanar, touching, and nested faces. The exact volume is the number of
  // unit cells inside; closure is a zero area-weighted normal sum; classify is checked against
  // the composed membership predicate at random interior points.
  const random = xorshift(19);
  const int = (n: number): number => Math.floor(random() * n);
  const splitters: SplitterStrategy[] = ["first", "random", "best", "longest"];
  for (let trial = 0; trial < 40; trial++) {
    const splitter = splitters[trial % 4] as SplitterStrategy;
    const lo = [int(4), int(4), int(4)];
    const hi = lo.map((v) => v + 1 + int(3));
    let tree = new BSPTree<string>({ splitter, rng: trial });
    tree.build(makeCube(lo[0]!, lo[1]!, lo[2]!, hi[0]!, hi[1]!, hi[2]!));
    let inside = (p: number[]): boolean => p.every((v, k) => v > lo[k]! && v < hi[k]!);
    for (let step = 0; step < 3; step++) {
      const a = [int(5), int(5), int(5)];
      const b = a.map((v) => v + 1 + int(3));
      const other = new BSPTree<string>({ splitter, rng: trial + 100 });
      other.build(makeCube(a[0]!, a[1]!, a[2]!, b[0]!, b[1]!, b[2]!));
      const inOther = (p: number[]): boolean => p.every((v, k) => v > a[k]! && v < b[k]!);
      const previous = inside;
      const op = (["union", "intersect", "difference"] as const)[int(3)]!;
      tree = tree[op](other);
      inside = op === "union"
        ? (p) => previous(p) || inOther(p)
        : op === "intersect"
          ? (p) => previous(p) && inOther(p)
          : (p) => previous(p) && !inOther(p);
      let cells = 0;
      for (let x = 0; x < 9; x++) for (let y = 0; y < 9; y++) for (let z = 0; z < 9; z++) {
        if (inside([x + 0.5, y + 0.5, z + 0.5])) cells++;
      }
      const label = `trial ${trial} step ${step} ${splitter} ${op}`;
      assert.equal(tree.validate(), true, label);
      assert.ok(Math.abs(signedVolumeAbout(tree, [0, 0, 0]) - cells) < 1e-9, label);
      const closure = [0, 0, 0];
      for (const [polygon] of treePairs(tree)) {
        const v = polygon.vertices;
        for (let i = 1; i < v.length - 1; i++) {
          const c = cross(v[0] as Point, v[i] as Point, v[i + 1] as Point);
          for (let k = 0; k < 3; k++) closure[k]! += (c[k] as number) / 2;
        }
      }
      assert.ok(closure.every((value) => Math.abs(value) < 1e-9), `${label}: open surface ${closure.join(", ")}`);
      if (tree.size > 0) {
        for (let sample = 0; sample < 60; sample++) {
          const p = [random() * 9 - 0.5, random() * 9 - 0.5, random() * 9 - 0.5];
          assert.equal(tree.classify(p), inside(p) ? -1 : 1, `${label} at ${p.join(", ")}`);
        }
      }
    }
  }
});

test("BSPTree back-to-front traversal is a valid painter's order along random rays", () => {
  // For random triangles and viewers, every ray from the viewer must meet fragments in reverse
  // emission order: a nearer fragment is painted later.
  const random = xorshift(7);
  const sub = (a: Point, b: Point): number[] => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
  const vcross = (u: Point, v: Point): number[] => cross([0, 0, 0], u, v);
  const hit = (origin: Point, direction: Point, vertices: Point[]): number => {
    let best = Number.POSITIVE_INFINITY;
    for (let i = 1; i < vertices.length - 1; i++) {
      const e1 = sub(vertices[i]!, vertices[0]!);
      const e2 = sub(vertices[i + 1]!, vertices[0]!);
      const p = vcross(direction, e2);
      const det = dot(e1, p);
      if (Math.abs(det) < 1e-12) continue;
      const t0 = sub(origin, vertices[0]!);
      const u = dot(t0, p) / det;
      if (u < 1e-6 || u > 1 - 1e-6) continue;
      const q = vcross(t0, e1);
      const v = dot(direction, q) / det;
      if (v < 1e-6 || u + v > 1 - 1e-6) continue;
      const t = dot(e2, q) / det;
      if (t > 1e-9) best = Math.min(best, t);
    }
    return best;
  };
  for (const splitter of ["first", "random", "best", "longest"] as SplitterStrategy[]) {
    for (let trial = 0; trial < 3; trial++) {
      const entries: Array<[Polygon, number]> = [];
      for (let i = 0; i < 25; i++) {
        const c = [random() * 10, random() * 10, random() * 10];
        entries.push([exactTriangle(
          c.map((v) => v + (random() - 0.5) * 6),
          c.map((v) => v + (random() - 0.5) * 6),
          c.map((v) => v + (random() - 0.5) * 6),
        ), i]);
      }
      const tree = new BSPTree<number>({ splitter, rng: trial + 1 });
      tree.build(entries);
      // Relabel stored fragments with unique ids (test-only) so the order is per fragment.
      const fragments: Point[][] = [];
      type Node = { entries: Array<{ value: number; polygon: Polygon }>; front: Node | null; back: Node | null };
      const stack: Array<Node | null> = [(tree as unknown as { _root: Node })._root];
      while (stack.length > 0) {
        const node = stack.pop();
        if (node === null || node === undefined) continue;
        for (const stored of node.entries) {
          stored.value = fragments.length;
          fragments.push(stored.polygon.vertices);
        }
        stack.push(node.front, node.back);
      }
      for (let view = 0; view < 6; view++) {
        const eye = [random() * 30 - 10, random() * 30 - 10, random() * 30 - 10];
        const order = tree.traverse(eye, "back-to-front");
        const position = new Map(order.map((id, index) => [id, index]));
        for (let ray = 0; ray < 60; ray++) {
          const direction = sub([random() * 10, random() * 10, random() * 10], eye);
          const hits = fragments
            .map((vertices, id) => [hit(eye, direction, vertices), id] as [number, number])
            .filter(([t]) => t < Number.POSITIVE_INFINITY)
            .sort((x, y) => x[0] - y[0]);
          for (let i = 1; i < hits.length; i++) {
            if (hits[i]![0] - hits[i - 1]![0] < 1e-7) continue;
            assert.ok(
              position.get(hits[i - 1]![1])! > position.get(hits[i]![1])!,
              `${splitter}: fragment ${hits[i - 1]![1]} is nearer but painted before ${hits[i]![1]}`,
            );
          }
        }
      }
    }
  }
});
