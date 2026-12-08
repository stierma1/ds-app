import test from "node:test";
import assert from "node:assert/strict";

import {
  PlanarGraph,
  buildTrapezoidalMap,
} from "../../src/index.ts";
import type {
  FaceId,
  Point,
  TrapezoidalMap,
  VertexId,
} from "../../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function cycleLength(graph: PlanarGraph, start: number): number {
  let length = 0;
  let current = start;
  do {
    length++;
    current = graph.next(current);
  } while (current !== start && length < graph.halfEdgeCount + 1);
  return length;
}

function boundedFaceLengths(graph: PlanarGraph): number[] {
  const lengths: number[] = [];
  for (const face of graph.faces()) {
    if (face === graph.outerFace()) {
      continue;
    }
    let representative: number | undefined;
    for (const halfEdge of graph.halfEdges()) {
      if (graph.face(halfEdge) === face) {
        representative = halfEdge;
        break;
      }
    }
    assert.notEqual(representative, undefined);
    lengths.push(cycleLength(graph, representative as number));
  }
  return lengths;
}

function edgeCoordinateKeys(graph: PlanarGraph): Set<string> {
  const keys = new Set<string>();
  for (const halfEdge of graph.halfEdges()) {
    const source = graph.source(halfEdge);
    const target = graph.target(halfEdge);
    const points = (graph as unknown as {
      _vertices: Array<{ x: number; y: number }>;
    })._vertices;
    const first = points[source] as { x: number; y: number };
    const second = points[target] as { x: number; y: number };
    const left = `${first.x},${first.y}`;
    const right = `${second.x},${second.y}`;
    keys.add(left < right ? `${left}|${right}` : `${right}|${left}`);
  }
  return keys;
}

function coordinate(vertex: VertexId, graph: PlanarGraph): [number, number] {
  const points = (graph as unknown as {
    _vertices: Array<{ x: number; y: number }>;
  })._vertices;
  const record = points[vertex] as { x: number; y: number };
  return [record.x, record.y];
}

function makeTriangle(): PlanarGraph {
  const graph = new PlanarGraph();
  const a = graph.addVertex(0, 0);
  const b = graph.addVertex(1, 0);
  const c = graph.addVertex(0, 1);
  graph.addEdge(a, b);
  graph.addEdge(b, c);
  graph.addEdge(c, a);
  return graph;
}

test("PlanarGraph builds a consistent DCEL triangle", () => {
  const graph = new PlanarGraph();
  assert.equal(graph.faceCount, 1);
  assert.equal(graph.locate([0, 0]), undefined);
  const a = graph.addVertex(0, 0);
  const b = graph.addVertex(1, 0);
  const c = graph.addVertex(0, 1);
  const ab = graph.addEdge(a, b);
  graph.addEdge(b, c);
  graph.addEdge(c, a);

  assert.equal(graph.vertexCount, 3);
  assert.equal(graph.halfEdgeCount, 6);
  assert.equal(graph.faceCount, 2);
  assert.equal(graph.outerFace(), 0);
  assert.equal(graph.validate(), true);

  for (const halfEdge of graph.halfEdges()) {
    assert.equal(graph.twin(graph.twin(halfEdge)), halfEdge);
    assert.equal(graph.prev(graph.next(halfEdge)), halfEdge);
    assert.equal(graph.next(graph.prev(halfEdge)), halfEdge);
    assert.equal(graph.face(graph.next(halfEdge)), graph.face(halfEdge));
    assert.equal(graph.source(graph.twin(halfEdge)), graph.target(halfEdge));
    assert.equal(graph.target(graph.twin(halfEdge)), graph.source(halfEdge));
  }

  const incident = [...graph.incidentHalfEdges(a)];
  assert.ok(incident.includes(ab));
  assert.ok(incident.length >= 1);

  assert.equal(graph.locate([0.2, 0.2]), 1);
  assert.equal(graph.locate([2, 2]), graph.outerFace());
  assert.notEqual(graph.locate([0.5, 0]), undefined);
  assert.notEqual(graph.locate([0, 0]), undefined);
  assert.equal(graph.locationBuilt, false);
  graph.buildLocation({ rng: 11 });
  assert.equal(graph.locationBuilt, true);
  assert.equal(graph.locate([0.2, 0.2]), 1);
  assert.equal(graph.locate([2, 2]), graph.outerFace());
});

test("Euler's formula covers isolates, bridges, and disconnected components", () => {
  const graph = makeTriangle();
  const isolated = graph.addVertex(8, 8);
  const leaf = graph.addVertex(2, 0);
  graph.addEdge(1, leaf);
  assert.equal(graph.validate(), true);

  const second = new PlanarGraph();
  second.addVertex(5, 5);
  second.addVertex(6, 5);
  second.addVertex(5, 6);
  second.addEdge(0, 1);
  second.addEdge(1, 2);
  second.addEdge(2, 0);
  const overlay = graph.overlay(second);
  assert.equal(overlay.validate(), true);

  assert.equal(graph.removeVertex(isolated), true);
  assert.equal(graph.removeVertex(isolated), false);
  assert.equal(graph.validate(), true);
});

test("Nested disconnected components form holes and locate correctly", () => {
  const graph = new PlanarGraph();
  const outer = [
    graph.addVertex(0, 0),
    graph.addVertex(4, 0),
    graph.addVertex(4, 4),
    graph.addVertex(0, 4),
  ];
  for (let index = 0; index < outer.length; index++) {
    graph.addEdge(
      outer[index] as number,
      outer[(index + 1) % outer.length] as number,
    );
  }
  const inner = [
    graph.addVertex(1, 1),
    graph.addVertex(2, 1),
    graph.addVertex(2, 2),
    graph.addVertex(1, 2),
  ];
  for (let index = 0; index < inner.length; index++) {
    graph.addEdge(
      inner[index] as number,
      inner[(index + 1) % inner.length] as number,
    );
  }
  assert.equal(graph.validate(), true);
  const between = graph.locate([0.5, 0.5]);
  const centre = graph.locate([1.5, 1.5]);
  const outside = graph.locate([5, 5]);
  assert.notEqual(between, outside);
  assert.notEqual(centre, between);
  assert.notEqual(centre, outside);
  graph.buildLocation();
  assert.equal(graph.locate([0.5, 0.5]), between);
  assert.equal(graph.locate([1.5, 1.5]), centre);
  assert.equal(graph.locate([5, 5]), outside);
});

test("rejects self-loops, duplicates, crossings, and non-finite coordinates", () => {
  const graph = makeTriangle();
  assert.throws(() => graph.addEdge(0, 0), RangeError);
  assert.throws(() => graph.addEdge(0, 1), RangeError);
  assert.throws(() => graph.addVertex(Number.NaN, 0), TypeError);
  assert.throws(() => graph.addVertex(0, Number.POSITIVE_INFINITY), TypeError);

  const diamond = new PlanarGraph();
  const a = diamond.addVertex(0, 0);
  const b = diamond.addVertex(2, 0);
  const c = diamond.addVertex(1, 1);
  const d = diamond.addVertex(1, -1);
  diamond.addEdge(a, b);
  assert.throws(() => diamond.addEdge(c, d), RangeError);

  const spike = new PlanarGraph();
  const p = spike.addVertex(0, 0);
  const q = spike.addVertex(2, 0);
  spike.addEdge(p, q);
  const middle = spike.addVertex(1, 0);
  assert.throws(() => spike.addEdge(p, middle), RangeError);
});

test("randomized grid insertion and removal preserves every invariant", () => {
  const graph = new PlanarGraph();
  const ids: VertexId[][] = [];
  for (let y = 0; y < 4; y++) {
    ids.push([]);
    for (let x = 0; x < 4; x++) {
      ids[y].push(graph.addVertex(x, y));
    }
  }
  const edges: Array<[VertexId, VertexId]> = [];
  for (let y = 0; y < 4; y++) {
    for (let x = 0; x < 4; x++) {
      if (x < 3) {
        edges.push([ids[y][x] as number, ids[y][x + 1] as number]);
      }
      if (y < 3) {
        edges.push([ids[y][x] as number, ids[y + 1][x] as number]);
      }
    }
  }
  const random = seeded(12345);
  for (let index = edges.length - 1; index > 0; index--) {
    const swap = Math.floor(random() * (index + 1));
    [edges[index], edges[swap]] = [edges[swap], edges[index]];
  }
  for (const [u, v] of edges) {
    graph.addEdge(u, v);
    assert.equal(graph.validate(), true);
  }
  assert.equal(graph.faceCount, 10);
  const points: Point[] = [];
  for (let index = 0; index < 100; index++) {
    points.push([random() * 4, random() * 4]);
  }
  const before = points.map((point) => graph.locate(point));
  graph.buildLocation({ rng: 5 });
  const after = points.map((point) => graph.locate(point));
  assert.deepEqual(after, before);

  for (let step = 0; step < 30; step++) {
    const halfEdges = [...graph.halfEdges()];
    if (halfEdges.length === 0) {
      break;
    }
    const target = halfEdges[Math.floor(random() * halfEdges.length)] as number;
    assert.equal(graph.removeEdge(target), true);
    assert.equal(graph.validate(), true);
  }
  assert.equal(graph.locationBuilt, false);
});

test("triangulate produces only triangular bounded faces and keeps the boundary", () => {
  const graph = new PlanarGraph();
  const points = [
    [0, 0],
    [2, 0],
    [3, 1],
    [1, 2],
    [-1, 1],
  ];
  const ids = points.map(([x, y]) => graph.addVertex(x as number, y as number));
  for (let index = 0; index < ids.length; index++) {
    graph.addEdge(ids[index] as number, ids[(index + 1) % ids.length] as number);
  }
  const originalEdges = edgeCoordinateKeys(graph);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, graph.vertexCount);
  assert.ok(boundedFaceLengths(result).every((length) => length === 3));
  const resultEdges = edgeCoordinateKeys(result);
  for (const key of originalEdges) {
    assert.ok(resultEdges.has(key), `missing boundary edge ${key}`);
  }
});

test("triangulate bridges and triangulates faces with holes", () => {
  const graph = new PlanarGraph();
  const outer = [
    graph.addVertex(0, 0),
    graph.addVertex(4, 0),
    graph.addVertex(4, 4),
    graph.addVertex(0, 4),
  ];
  for (let index = 0; index < outer.length; index++) {
    graph.addEdge(
      outer[index] as number,
      outer[(index + 1) % outer.length] as number,
    );
  }
  const inner = [
    graph.addVertex(1.5, 1.5),
    graph.addVertex(1.5, 2.5),
    graph.addVertex(2.5, 2.5),
    graph.addVertex(2.5, 1.5),
  ];
  for (let index = 0; index < inner.length; index++) {
    graph.addEdge(
      inner[index] as number,
      inner[(index + 1) % inner.length] as number,
    );
  }
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.ok(boundedFaceLengths(result).every((length) => length === 3));
  assert.notEqual(result.locate([0.5, 0.5]), result.locate([2, 2]));
});

test("overlay handles disjoint, touching, crossing, and coincident edges", () => {
  const horizontal = new PlanarGraph();
  const a = horizontal.addVertex(0, 0);
  const b = horizontal.addVertex(2, 2);
  horizontal.addEdge(a, b);

  const crossing = new PlanarGraph();
  const c = crossing.addVertex(0, 2);
  const d = crossing.addVertex(2, 0);
  crossing.addEdge(c, d);

  const crossingOverlay = horizontal.overlay(crossing);
  assert.equal(crossingOverlay.validate(), true);
  assert.equal(crossingOverlay.vertexCount, 5);
  assert.equal(horizontal.vertexCount, 2);
  assert.equal(crossing.vertexCount, 2);

  const disjoint = new PlanarGraph();
  const e = disjoint.addVertex(5, 5);
  const f = disjoint.addVertex(6, 6);
  disjoint.addEdge(e, f);
  assert.equal(horizontal.overlay(disjoint).validate(), true);

  const touching = new PlanarGraph();
  const g = touching.addVertex(2, 2);
  const h = touching.addVertex(3, 1);
  touching.addEdge(g, h);
  assert.equal(horizontal.overlay(touching).validate(), true);

  const coincident = new PlanarGraph();
  const i = coincident.addVertex(0, 0);
  const j = coincident.addVertex(2, 2);
  coincident.addEdge(i, j);
  const coincidentOverlay = horizontal.overlay(coincident);
  assert.equal(coincidentOverlay.validate(), true);
  assert.equal(coincidentOverlay.vertexCount, 2);
  assert.equal(coincidentOverlay.halfEdgeCount, 2);

  const first = new PlanarGraph();
  const p = first.addVertex(0, 0);
  const q = first.addVertex(4, 0);
  const r = first.addVertex(2, 4);
  first.addEdge(p, q);
  first.addEdge(q, r);
  first.addEdge(r, p);
  const second = new PlanarGraph();
  const s = second.addVertex(0, 2);
  const t = second.addVertex(4, 2);
  const u = second.addVertex(2, -2);
  second.addEdge(s, t);
  second.addEdge(t, u);
  second.addEdge(u, s);
  const triangles = first.overlay(second);
  assert.equal(triangles.validate(), true);
  assert.ok(triangles.faceCount > first.faceCount);
  assert.equal(first.validate(), true);
  assert.equal(second.validate(), true);
});

test("validate detects a broken twin and a corrupted face cycle", () => {
  const brokenTwin = makeTriangle();
  const internals = brokenTwin as unknown as {
    _halfEdges: Array<{ twin: number }>;
  };
  (internals._halfEdges[0] as { twin: number }).twin = 99;
  assert.notEqual(brokenTwin.validate(), true);

  const brokenCycle = makeTriangle();
  const cycleInternals = brokenCycle as unknown as {
    _halfEdges: Array<{ next: number }>;
  };
  (cycleInternals._halfEdges[0] as { next: number }).next = 0;
  assert.notEqual(brokenCycle.validate(), true);
});

function directAboveBelow(
  segments: ReadonlyArray<readonly [[number, number], [number, number]]>,
  point: [number, number],
): { above: number | undefined; below: number | undefined } {
  let above: number | undefined;
  let below: number | undefined;
  let aboveY = Number.POSITIVE_INFINITY;
  let belowY = Number.NEGATIVE_INFINITY;
  const tolerance = 1e-9;
  for (let index = 0; index < segments.length; index++) {
    const [[ax, ay], [bx, by]] = segments[index] as readonly [
      [number, number],
      [number, number],
    ];
    if (ax === bx) {
      if (Math.abs(point[0] - ax) > tolerance) {
        continue;
      }
      const minY = Math.min(ay, by);
      const maxY = Math.max(ay, by);
      if (maxY < point[1] - tolerance) {
        if (maxY > belowY) {
          belowY = maxY;
          below = index;
        }
      } else if (minY > point[1] + tolerance) {
        if (minY < aboveY) {
          aboveY = minY;
          above = index;
        }
      }
      continue;
    }
    const minX = Math.min(ax, bx);
    const maxX = Math.max(ax, bx);
    if (point[0] < minX - tolerance || point[0] > maxX + tolerance) {
      continue;
    }
    const y = ay + ((point[0] - ax) * (by - ay)) / (bx - ax);
    if (y < point[1] - tolerance) {
      if (y > belowY) {
        belowY = y;
        below = index;
      }
    } else if (y > point[1] + tolerance) {
      if (y < aboveY) {
        aboveY = y;
        above = index;
      }
    }
  }
  return { above, below };
}

test("TrapezoidalMap matches a direct above/below scan", () => {
  const segments: Array<[[number, number], [number, number]]> = [
    [
      [0, 0],
      [1, 0],
    ],
    [
      [1, 0],
      [1, 1],
    ],
    [
      [1, 1],
      [2, 1],
    ],
    [
      [2, 1],
      [2, 2],
    ],
    [
      [2, 2],
      [3, 2],
    ],
    [
      [1, 0],
      [1, -1],
    ],
    [
      [2, 2],
      [2, 3],
    ],
  ];
  const map = buildTrapezoidalMap(segments, { rng: 7 });
  assert.equal(map.validate(), true);
  assert.equal(map.segmentCount, segments.length);
  const random = seeded(99);
  for (let index = 0; index < 200; index++) {
    const point: [number, number] = [
      -0.5 + random() * 4,
      -1.5 + random() * 4,
    ];
    const expected = directAboveBelow(segments, point);
    const actual = map.locate(point);
    assert.equal(actual.above, expected.above);
    assert.equal(actual.below, expected.below);
  }
  assert.deepEqual(map.locate([10, 10]), {
    above: undefined,
    below: undefined,
    trapezoid: 0,
  });

  const empty = buildTrapezoidalMap([]);
  assert.equal(empty.segmentCount, 0);
  assert.equal(empty.validate(), true);
  assert.equal(empty.locate([0, 0]).above, undefined);
});

test("TrapezoidalMap rejects crossings and overlaps", () => {
  assert.throws(
    () =>
      buildTrapezoidalMap([
        [
          [0, 0],
          [2, 2],
        ],
        [
          [0, 2],
          [2, 0],
        ],
      ]),
    RangeError,
  );
  assert.throws(
    () =>
      buildTrapezoidalMap([
        [
          [0, 0],
          [2, 0],
        ],
        [
          [1, 0],
          [3, 0],
        ],
      ]),
    RangeError,
  );
  assert.throws(
    () =>
      buildTrapezoidalMap([
        [
          [0, 0],
          [0, 0],
        ],
      ] as Array<[[number, number], [number, number]]>),
    RangeError,
  );
});

test("location rejects malformed arguments", () => {
  const graph = makeTriangle();
  assert.throws(() => graph.locate([0] as unknown as Point), TypeError);
  assert.throws(
    () => graph.locate([0, Number.NaN] as unknown as Point),
    TypeError,
  );
  assert.throws(
    () => graph.buildLocation({ rng: 1.5 }),
    TypeError,
  );
  assert.throws(
    () =>
      buildTrapezoidalMap(
        [[[0, 0], [1, 1]]] as Array<[[number, number], [number, number]]>,
      ).locate([Number.POSITIVE_INFINITY, 0]),
    TypeError,
  );
});

test("face handles remain well-formed after removals", () => {
  const graph = makeTriangle();
  const facesBefore = new Set<FaceId>(graph.faces());
  const edge = [...graph.halfEdges()].find(
    (halfEdge) =>
      graph.source(halfEdge) !== graph.target(halfEdge) &&
      coordinate(graph.source(halfEdge), graph)[1] === 0 &&
      coordinate(graph.target(halfEdge), graph)[1] === 0,
  );
  assert.notEqual(edge, undefined);
  assert.equal(graph.removeEdge(edge as number), true);
  assert.equal(graph.validate(), true);
  const facesAfter = new Set<FaceId>(graph.faces());
  assert.ok(facesBefore.size > facesAfter.size);
});

/* ---- Phase 6 mid-point audit (2026-12-01): failing tests that pin confirmed bugs ---- */

function auditPolygon(graph: PlanarGraph, points: Array<[number, number]>): number[] {
  const ids = points.map(([x, y]) => graph.addVertex(x, y));
  for (let index = 0; index < ids.length; index++) {
    graph.addEdge(ids[index] as number, ids[(index + 1) % ids.length] as number);
  }
  return ids;
}

test("BUG: triangulate fully triangulates a convex polygon with 40 vertices", () => {
  const graph = new PlanarGraph();
  const n = 40;
  const points: Array<[number, number]> = [];
  for (let i = 0; i < n; i++) {
    points.push([Math.cos((2 * Math.PI * i) / n), Math.sin((2 * Math.PI * i) / n)]);
  }
  auditPolygon(graph, points);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.equal(result.faceCount, n - 2 + 1);
  assert.equal(result.halfEdgeCount / 2, 2 * n - 3);
});

test("BUG: triangulate handles a triangle with two triangular holes", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[14, 43], [79, 16], [76, 50]]);
  auditPolygon(graph, [[52, 44], [51, 35], [58, 35]]);
  auditPolygon(graph, [[55, 47], [61, 38], [61, 42]]);
  assert.equal(graph.validate(), true);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  // 9 vertices, 2 holes: 9 - 2 + 2*2 = 11 triangles in the region, plus 1 per hole interior, plus the outer face.
  assert.equal(result.faceCount, 1 + 11 + 2);
});

test("BUG: triangulate tolerates an isolated vertex inside a face", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [10, 0], [10, 10], [0, 10]]);
  graph.addVertex(5, 5);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 5);
});

test("BUG: a small bounded face survives a far-away component", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1, 0], [0, 1]]);
  const p = graph.addVertex(1e6, 1e6);
  const q = graph.addVertex(1e6 + 1, 1e6);
  graph.addEdge(p, q);
  assert.equal(graph.faceCount, 2);
  assert.equal(graph.validate(), true);
  assert.notEqual(graph.locate([0.2, 0.2]), graph.outerFace());
});

test("BUG: a component close to its enclosing face's boundary is a hole of that face", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]);
  const inner = auditPolygon(graph, [[20, 0.00005], [10, 0.00005], [10, 10], [20, 10]]);
  assert.equal(graph.validate(), true);
  const big = graph.locate([500, 500]);
  const small = graph.locate([15, 5]);
  assert.notEqual(big, graph.outerFace());
  assert.notEqual(small, big, "point inside the inner square must not report the enclosing face");
  const outward = [...graph.incidentHalfEdges(inner[0] as number)]
    .map((e) => graph.twin(e))
    .find((e) => graph.face(e) !== small);
  assert.notEqual(outward, undefined);
  assert.equal(graph.face(outward as number), big);
});

test("BUG: overlay of two crossing segments at large coordinates succeeds", () => {
  const horizontal = new PlanarGraph();
  horizontal.addEdge(horizontal.addVertex(0, 5e6 + 0.3), horizontal.addVertex(1e7, 5e6 + 0.3));
  const vertical = new PlanarGraph();
  vertical.addEdge(vertical.addVertex(3333333.3, 0), vertical.addVertex(3333333.3, 1e7));
  const result = horizontal.overlay(vertical);
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 5);
  assert.equal(result.halfEdgeCount, 8);
});

test("BUG: TrapezoidalMap exposes trapezoidCount", () => {
  const map = buildTrapezoidalMap([[[0, 0], [2, 0]], [[1, 1], [3, 1]]]);
  // Cast until the documented `trapezoidCount` is added to the TrapezoidalMap interface.
  const count = (map as unknown as { trapezoidCount?: unknown }).trapezoidCount;
  assert.equal(typeof count, "number");
  assert.ok((count as number) > 0);
});

test("BUG: TrapezoidalMap trapezoid ids distinguish regions on and off slab boundaries", () => {
  const map = buildTrapezoidalMap([[[0, 0], [2, 0]], [[1, 1], [3, 1]]]);
  const aboveEverything = map.locate([2, 5]); // x = 2 is a slab boundary
  const belowEverything = map.locate([1.5, -5]);
  assert.equal(aboveEverything.below, 1);
  assert.equal(belowEverything.above, 0);
  assert.notEqual(aboveEverything.trapezoid, belowEverything.trapezoid);
});

/* ---- Phase 6 re-audit (2026-12-01): failing tests for regressions and still-open cases after the first fix round ---- */

function auditBoundedCycleLengths(graph: PlanarGraph): number[] {
  const seen = new Set<number>();
  const lengths: number[] = [];
  for (const start of graph.halfEdges()) {
    if (seen.has(start) || graph.face(start) === graph.outerFace()) {
      continue;
    }
    let length = 0;
    let current = start;
    do {
      seen.add(current);
      length++;
      current = graph.next(current);
    } while (current !== start);
    lengths.push(length);
  }
  return lengths;
}

test("BUG: TrapezoidalMap reports a segment ending on the query's slab boundary", () => {
  const map = buildTrapezoidalMap([[[0, 0], [2, 0]], [[1, 1], [3, 1]]]);
  assert.equal(map.locate([2, -5]).above, 0);
  const between = map.locate([2, 0.5]);
  assert.equal(between.below, 0);
  assert.equal(between.above, 1);
});

test("BUG: TrapezoidalMap reports a vertical segment on the query's x", () => {
  const map = buildTrapezoidalMap([[[0, 0], [2, 0]], [[1, 1], [1, 3]]]);
  assert.equal(map.locate([1, 5]).below, 1);
  assert.equal(map.locate([1, 0.5]).above, 1);
});

test("BUG: a small triangle is a bounded face", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1e-5, 0], [0, 1e-5]]);
  assert.equal(graph.faceCount, 2);
  assert.equal(graph.validate(), true);
  assert.notEqual(graph.locate([2e-6, 2e-6]), graph.outerFace());
});

test("BUG: triangulate leaves only triangles when an isolated vertex sits on a diagonal", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [10, 0], [10, 10], [0, 10]]);
  graph.addVertex(5, 5);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 5);
  assert.ok(auditBoundedCycleLengths(result).every((length) => length === 3));
});

test("BUG: overlay of two crossing segments near 6e6 succeeds", () => {
  const first = new PlanarGraph();
  first.addEdge(first.addVertex(5825672, 2457604), first.addVertex(1373243, 7187514));
  const second = new PlanarGraph();
  second.addEdge(second.addVertex(7320190, 567544), second.addVertex(5152327, 3287681));
  const result = first.overlay(second);
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 5);
  assert.equal(result.halfEdgeCount, 8);
});

test("BUG: a large component close to its enclosing face's boundary is a hole of that face", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1e6, 0], [1e6, 1e6], [0, 1e6]]);
  auditPolygon(graph, [[1000, 0.00005], [10, 0.00005], [10, 1000], [1000, 1000]]);
  assert.equal(graph.validate(), true);
  assert.notEqual(graph.locate([500, 500]), graph.locate([5e5, 5e5]));
});

test("BUG: triangulate and overlay accept every graph that addEdge accepted", () => {
  const graph = new PlanarGraph();
  graph.addEdge(graph.addVertex(0, 0), graph.addVertex(1e6, 0));
  graph.addEdge(graph.addVertex(10, 5e-5), graph.addVertex(20, 5e-5));
  assert.equal(graph.validate(), true);
  assert.doesNotThrow(() => graph.triangulate());
  assert.doesNotThrow(() => graph.overlay(new PlanarGraph()));
});

test("BUG: TrapezoidalMap ids outside every slab do not reuse an inner trapezoid id", () => {
  const map = buildTrapezoidalMap([[[0, 0], [2, 0]], [[1, 1], [3, 1]]]);
  const inside = map.locate([0.5, -1]);
  for (const point of [[10, 10], [-10, 10]] as Array<[number, number]>) {
    const outside = map.locate(point);
    assert.notEqual(outside.trapezoid, inside.trapezoid);
    assert.ok(outside.trapezoid < map.trapezoidCount);
  }
});

/* ---- Phase 6 re-audit round 3 (2026-12-01): failing tests for bugs found after the second fix round ---- */

test("BUG: a tiny segment inside a tiny triangle is a hole of that triangle", () => {
  const s = 1e-10;
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [6 * s, 3 * s], [3 * s, 5 * s]]);
  const p = graph.addVertex(3 * s, 2 * s);
  const q = graph.addVertex(5 * s, 3 * s);
  const segment = graph.addEdge(p, q);
  assert.equal(graph.validate(), true);
  const triangle = graph.locate([2 * s, 2.5 * s]);
  assert.notEqual(triangle, graph.outerFace());
  assert.equal(graph.face(segment), triangle);
  assert.equal(graph.face(graph.twin(segment)), triangle);
});

test("BUG: overlay keeps the crossing point of two tiny crossing segments", () => {
  const s = 1e-10;
  const first = new PlanarGraph();
  first.addEdge(first.addVertex(0, 0), first.addVertex(4 * s, 4 * s));
  const second = new PlanarGraph();
  second.addEdge(second.addVertex(0, 4 * s), second.addVertex(4 * s, 0));
  const result = first.overlay(second);
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 5);
  assert.equal(result.halfEdgeCount, 8);
});

test("BUG: overlay handles a T-junction at 1e-6 scale", () => {
  const s = 1e-6;
  const first = new PlanarGraph();
  first.addEdge(first.addVertex(5 * s, 4 * s), first.addVertex(1 * s, 3 * s));
  const second = new PlanarGraph();
  const origin = second.addVertex(0, 0);
  second.addEdge(second.addVertex(3 * s, 3 * s), origin);
  second.addEdge(second.addVertex(2 * s, 6 * s), origin);
  const result = first.overlay(second);
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 5);
  assert.equal(result.halfEdgeCount, 8);
});

test("BUG: triangulate does not pick a bridge that addEdge rejects as an overlap", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1e6, 0], [1e6, 1e6], [0, 1e6]]);
  auditPolygon(graph, [[2, 5e-5], [1, 5e-5], [1, 1], [2, 1]]);
  assert.equal(graph.validate(), true);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.ok(auditBoundedCycleLengths(result).every((length) => length === 3));
});

test("BUG: TrapezoidalMap accepts a segment that PlanarGraph accepts as an edge", () => {
  const graph = new PlanarGraph();
  graph.addEdge(graph.addVertex(0, 0), graph.addVertex(5e-10, 0));
  const map = buildTrapezoidalMap([[[0, 0], [5e-10, 0]]]);
  assert.equal(map.segmentCount, 1);
  assert.equal(map.locate([2.5e-10, 1e-10]).below, 0);
});

/* ---- Phase 6 re-audit round 4 (2026-12-02): failing tests for bugs found after the third fix round ---- */

test("BUG: overlay splits a tiny edge at the other graph's isolated vertex on it", () => {
  const s = 1e-10;
  const first = new PlanarGraph();
  first.addEdge(first.addVertex(1 * s, 2 * s), first.addVertex(4 * s, 5 * s));
  const second = new PlanarGraph();
  second.addVertex(2 * s, 3 * s); // lies on the interior of first's edge
  const result = first.overlay(second);
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 3);
  assert.equal(result.halfEdgeCount, 4);
});

function rayShootFace(graph: PlanarGraph, point: [number, number]): FaceId {
  // Brute force: the first edge hit by an upward ray; the face below it is the half-edge running
  // right-to-left (its left side faces down).
  let bestY = Number.POSITIVE_INFINITY;
  let face: FaceId = graph.outerFace();
  for (const halfEdge of graph.halfEdges()) {
    const [ax, ay] = coordinate(graph.source(halfEdge), graph);
    const [bx, by] = coordinate(graph.target(halfEdge), graph);
    if (!(ax > bx) || !(point[0] > bx && point[0] < ax)) {
      continue;
    }
    const y = ay + ((point[0] - ax) * (by - ay)) / (bx - ax);
    if (y > point[1] && y < bestY) {
      bestY = y;
      face = graph.face(halfEdge);
    }
  }
  return face;
}

test("hole assignment stays correct under random mutations of nested and disjoint components", () => {
  const random = seeded(2026);
  for (let round = 0; round < 20; round++) {
    const graph = new PlanarGraph();
    const ids = new Map<string, VertexId>();
    const vertex = (x: number, y: number): VertexId => {
      const key = `${x},${y}`;
      if (!ids.has(key)) {
        ids.set(key, graph.addVertex(x, y));
      }
      return ids.get(key) as VertexId;
    };
    const edges: Array<[VertexId, VertexId]> = [];
    const square = (x0: number, y0: number, x1: number, y1: number): void => {
      const corners = [vertex(x0, y0), vertex(x1, y0), vertex(x1, y1), vertex(x0, y1)];
      for (let index = 0; index < 4; index++) {
        edges.push([corners[index] as VertexId, corners[(index + 1) % 4] as VertexId]);
      }
    };
    for (const column of [0, 40]) {
      for (let depth = 0; depth < 5; depth++) {
        square(column + 2 * depth, 2 * depth, column + 30 - 2 * depth, 30 - 2 * depth);
      }
    }
    for (let index = 0; index < 3; index++) {
      square(80 + 3 * index, 0, 81 + 3 * index, 1);
    }
    edges.push([vertex(30, 0), vertex(40, 0)]);
    const live = new Map<string, number>();
    for (let step = 0; step < 60; step++) {
      const [u, v] = edges[Math.floor(random() * edges.length)] as [VertexId, VertexId];
      const key = u < v ? `${u}-${v}` : `${v}-${u}`;
      const existing = live.get(key);
      if (existing !== undefined) {
        graph.removeEdge(existing);
        live.delete(key);
      } else {
        live.set(key, graph.addEdge(u, v));
      }
      assert.equal(graph.validate(), true);
      for (const halfEdge of graph.halfEdges()) {
        const [ax, ay] = coordinate(graph.source(halfEdge), graph);
        const [bx, by] = coordinate(graph.target(halfEdge), graph);
        const length = Math.hypot(bx - ax, by - ay);
        const sample: [number, number] = [
          ax + 0.37 * (bx - ax) - ((by - ay) / length) * 1e-4,
          ay + 0.37 * (by - ay) + ((bx - ax) / length) * 1e-4,
        ];
        assert.equal(graph.face(halfEdge), rayShootFace(graph, sample));
      }
    }
  }
});

test("indexed locate matches the linear scan at 1e-10 scale", () => {
  const scale = 1e-10;
  const graph = new PlanarGraph();
  const size = 6;
  const id = (x: number, y: number): number => x * size + y;
  for (let x = 0; x < size; x++) {
    for (let y = 0; y < size; y++) {
      graph.addVertex(x * scale, y * scale);
    }
  }
  for (let x = 0; x < size; x++) {
    for (let y = 0; y < size; y++) {
      if (x + 1 < size) {
        graph.addEdge(id(x, y), id(x + 1, y));
      }
      if (y + 1 < size && (x + y) % 3 !== 0) {
        graph.addEdge(id(x, y), id(x, y + 1));
      }
    }
  }
  const random = seeded(77);
  const points: Array<[number, number]> = [];
  for (let index = 0; index < 200; index++) {
    points.push([random() * size * scale, random() * size * scale]);
  }
  const naive = points.map((point) => graph.locate(point));
  graph.buildLocation();
  const indexed = points.map((point) => graph.locate(point));
  assert.deepEqual(indexed, naive);
  for (const [index, point] of points.entries()) {
    assert.equal(naive[index], rayShootFace(graph, point));
  }
});

/* ---- Phase 6 Part 16 audit (2026-12-08): failing tests for bugs found in this round ---- */

test("BUG: TrapezoidalMap reports above/below for unit-size features translated by 1e9", () => {
  const o = 1e9;
  const map = buildTrapezoidalMap([
    [[o, o], [o + 10, o]],
    [[o, o + 5], [o + 10, o + 5]],
  ]);
  const location = map.locate([o + 3.3, o + 1]);
  assert.equal(location.below, 0);
  assert.equal(location.above, 1);
  // Slab-boundary scan path.
  const boundary = map.locate([o, o + 1]);
  assert.equal(boundary.below, 0);
  assert.equal(boundary.above, 1);
});

test("BUG: a long thin triangle accepted by addEdge is a bounded face", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1e6, 0], [5e5, 2e-8]]);
  assert.equal(graph.faceCount, 2);
  assert.equal(graph.validate(), true);
});

test("BUG: a component closer to its enclosing boundary than 1e-9 of its own extent is a hole of that face", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]);
  const gap = 1e-7;
  auditPolygon(graph, [[11, gap], [12, gap], [990, 1], [990, 990], [10, 990], [10, 1]]);
  assert.equal(graph.validate(), true);
  const inner = graph.locate([500, 500]);
  const big = graph.locate([500, 999.5]);
  assert.notEqual(inner, big);
  let checked = 0;
  for (const halfEdge of graph.halfEdges()) {
    if (graph.face(halfEdge) === inner) {
      checked++;
      assert.equal(graph.face(graph.twin(halfEdge)), big, `outside of half-edge ${halfEdge}`);
    }
  }
  assert.equal(checked, 6);
});

test("BUG: overlay and hole assignment keep tiny geometry distinct (no absolute floor)", () => {
  const s = 1e-15;
  const first = new PlanarGraph();
  first.addEdge(first.addVertex(0, 0), first.addVertex(4 * s, 4 * s));
  const second = new PlanarGraph();
  second.addEdge(second.addVertex(0, 4 * s), second.addVertex(4 * s, 0));
  const result = first.overlay(second);
  assert.equal(result.validate(), true);
  assert.equal(result.vertexCount, 5);
  assert.equal(result.halfEdgeCount, 8);

  const t = 1e-20;
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [10 * t, 0], [10 * t, 10 * t], [0, 10 * t]]);
  auditPolygon(graph, [[4 * t, 4 * t], [6 * t, 4 * t], [6 * t, 6 * t], [4 * t, 6 * t]]);
  assert.equal(graph.validate(), true);
  assert.notEqual(graph.locate([t, t]), graph.locate([5 * t, 5 * t]));
});

test("BUG: validate detects next links whose origin is not the edge's target", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1, 0], [0, 1]]);
  auditPolygon(graph, [[5, 0], [6, 0], [5, 1]]);
  assert.equal(graph.validate(), true);
  const records = (graph as unknown as {
    _halfEdges: Array<{ next: number; prev: number; face: number }>;
  })._halfEdges;
  // Two outer-face cycles x0 -> x1 -> x2 and y0 -> y1 -> y2; re-splice them into
  // x0 -> y1 -> x2 and y0 -> x1 -> y2. Every next/prev pair stays consistent, faces and
  // counts are unchanged, but next(e) no longer starts where e ends.
  const outerCycles: number[][] = [];
  const seen = new Set<number>();
  for (const start of graph.halfEdges()) {
    if (seen.has(start) || graph.face(start) !== graph.outerFace()) {
      continue;
    }
    const cycle: number[] = [];
    let current = start;
    do {
      seen.add(current);
      cycle.push(current);
      current = graph.next(current);
    } while (current !== start);
    outerCycles.push(cycle);
  }
  assert.equal(outerCycles.length, 2);
  const [x0, x1, x2] = outerCycles[0] as [number, number, number];
  const [y0, y1, y2] = outerCycles[1] as [number, number, number];
  const link = (from: number, to: number): void => {
    (records[from] as { next: number }).next = to;
    (records[to] as { prev: number }).prev = from;
  };
  link(x0, y1);
  link(y1, x2);
  link(y0, x1);
  link(x1, y2);
  assert.notEqual(graph.validate(), true);
});

test("BUG: TrapezoidalMap validate detects a slab that lost a spanning segment", () => {
  const map = buildTrapezoidalMap([[[0, 0], [4, 0]], [[1, 1], [3, 1]]]);
  assert.equal(map.validate(), true);
  const slabs = (map as unknown as { slabs: Array<{ spanning: number[] }> }).slabs;
  const slab = slabs.find((entry) => entry.spanning.length === 2) as { spanning: number[] };
  slab.spanning.pop();
  assert.notEqual(map.validate(), true);
});

test("BUG: triangulate splits a long thin rectangle accepted by addEdge into triangles", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [[0, 0], [1e6, 0], [1e6, 2e-8], [0, 2e-8]]);
  assert.equal(graph.validate(), true);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.equal(result.faceCount, 3);
  assert.ok(auditBoundedCycleLengths(result).every((length) => length === 3));
});

test("BUG: triangulate accepts a diagonal whose recomputed contact with a neighbouring edge is ulps off the shared vertex", () => {
  const graph = new PlanarGraph();
  auditPolygon(graph, [
    [58007470107.80147, -6201718265.503674],
    [5786060401.3632345, -75072251674.91656],
    [19761088498.709972, -56740693211.96772],
    [45933851255.56156, -23702593768.68297],
  ]);
  assert.equal(graph.validate(), true);
  const result = graph.triangulate();
  assert.equal(result.validate(), true);
  assert.equal(result.faceCount, 3);
  assert.ok(auditBoundedCycleLengths(result).every((length) => length === 3));
});
