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
