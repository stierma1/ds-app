import test from "node:test";
import assert from "node:assert/strict";
import {
  ConcurrentModificationError,
  SeededRandom,
} from "../../src/index.ts";
import {
  BSPVisibility,
  EditableMesh,
  GraphicsSolver,
  ParticleField,
  RayTracer,
  Scene,
  aabbIntersectsFrustum,
  boxMesh,
  cameraRay,
  meshFromTriangles,
  normalizeVec3,
  parseObj,
  quadMesh,
  rayAabbInterval,
  rayTriangleIntersection,
  readVec3,
  resolveCamera,
  resolveFrustum,
  resolveTransform,
  transformPoint,
} from "../../src/applications/graphics/index.ts";
import type {
  Camera,
  Mesh,
  MeshInput,
  Ray,
  RayHit,
  RayTraceOptions,
  SceneNode,
  Vec3,
  WorldTriangle,
} from "../../src/applications/graphics/index.ts";

function approx(actual: number, expected: number, epsilon = 1e-9): void {
  assert.ok(
    Math.abs(actual - expected) <= epsilon,
    `expected ${actual} to be within ${epsilon} of ${expected}`,
  );
}

function approxVec(actual: Vec3, expected: Vec3, epsilon = 1e-9): void {
  for (let axis = 0; axis < 3; axis++) {
    approx(actual[axis] as number, expected[axis] as number, epsilon);
  }
}

function triangleMesh(
  a: Vec3,
  b: Vec3,
  c: Vec3,
  options: { id?: string; materialId?: string } = {},
): MeshInput {
  return meshFromTriangles([[a, b, c]], options);
}

function bruteTrace(
  triangles: readonly WorldTriangle[],
  ray: Ray,
  options: { maxDistance?: number; cullBackfaces?: boolean } = {},
): RayHit | undefined {
  const origin = readVec3(ray.origin);
  const direction = normalizeVec3(readVec3(ray.direction));
  const maxDistance = options.maxDistance ?? Number.POSITIVE_INFINITY;
  let best: RayHit | undefined;
  for (const triangle of triangles) {
    const intersection = rayTriangleIntersection(
      origin,
      direction,
      triangle.a,
      triangle.b,
      triangle.c,
      { cullBackfaces: options.cullBackfaces ?? false },
    );
    if (intersection === null || intersection.t > maxDistance + 1e-12) {
      continue;
    }
    if (best === undefined || intersection.t < best.t - 1e-12) {
      best = {
        t: intersection.t,
        point: [
          origin[0] + direction[0] * intersection.t,
          origin[1] + direction[1] * intersection.t,
          origin[2] + direction[2] * intersection.t,
        ],
        normal: intersection.normal,
        u: intersection.u,
        v: intersection.v,
        frontFace: intersection.frontFace,
        triangle,
        triangleIndex: triangle.index,
        meshId: triangle.meshId,
        nodeId: triangle.nodeId,
        materialId: triangle.materialId,
      };
    }
  }
  return best;
}

function camera(position: Vec3, target: Vec3, extra: Partial<Camera> = {}): Camera {
  return { position, target, ...extra };
}

test("graphics math: transforms, ray/AABB, ray/triangle, and frustum planes", () => {
  const transform = resolveTransform({
    translate: [2, 3, 4],
    rotate: [0, 0, Math.PI / 2],
    scale: 2,
  });
  approxVec(transformPoint(transform, [1, 0, 0]), [2, 5, 4], 1e-9);
  approxVec(transformPoint(transform, [0, 1, 0]), [0, 3, 4], 1e-9);
  assert.deepEqual(transformPoint(resolveTransform(undefined), [1, 2, 3]), [1, 2, 3]);

  const interval = rayAabbInterval([0, 0, 5], [0, 0, -1], {
    min: [-1, -1, -1],
    max: [1, 1, 1],
  });
  assert.deepEqual(interval, [4, 6]);
  assert.equal(
    rayAabbInterval([0, 0, 5], [0, 1, 0], {
      min: [-1, -1, -1],
      max: [1, 1, 1],
    }),
    null,
  );

  const a: Vec3 = [-1, -1, 0];
  const b: Vec3 = [1, -1, 0];
  const c: Vec3 = [0, 1, 0];
  const front = rayTriangleIntersection([0, 0, 5], [0, 0, -1], a, b, c);
  assert.ok(front !== null);
  approx(front.t, 5);
  assert.equal(front.frontFace, true);
  approxVec(front.normal, [0, 0, 1]);
  assert.ok(front.u >= 0 && front.v >= 0 && front.u + front.v <= 1);
  const back = rayTriangleIntersection([0, 0, -5], [0, 0, 1], a, b, c);
  assert.ok(back !== null);
  approx(back.t, 5);
  assert.equal(back.frontFace, false);
  approxVec(back.normal, [0, 0, -1]);
  assert.equal(
    rayTriangleIntersection([0, 0, -5], [0, 0, 1], a, b, c, {
      cullBackfaces: true,
    }),
    null,
  );

  const view = camera([0, 0, 5], [0, 0, 0], { fovY: Math.PI / 2, aspect: 1, far: 20 });
  const resolved = resolveCamera(view);
  assert.equal(resolved.planes.length, 6);
  assert.equal(resolveFrustum(view).length, 6);
  assert.equal(
    aabbIntersectsFrustum(
      { min: [-1, -1, -1], max: [1, 1, 1] },
      resolved.planes,
    ),
    true,
  );
  assert.equal(
    aabbIntersectsFrustum(
      { min: [-1, -1, -30], max: [1, 1, -29] },
      resolved.planes,
    ),
    false,
  );
  assert.equal(
    aabbIntersectsFrustum(
      { min: [-1, -1, 19.5], max: [1, 1, 20.5] },
      resolved.planes,
    ),
    false,
  );
  const ray = cameraRay(view, 0, 0);
  approxVec(ray.direction, [0, 0, -1]);
});

test("Scene: hierarchy, instancing, bounds, culling, render order, and serialization", () => {
  const scene = new Scene();
  const mesh = boxMesh({ id: "box", size: 1, materialId: "basic" });
  const origin = scene.addMesh(mesh, { id: "origin", materialId: "basic" });
  const copy = scene.instance(origin, {
    id: "copy",
    transform: { translate: [3, 0, 0] },
  });
  const group = scene.addGroup({
    id: "group",
    transform: { translate: [0, 2, 0] },
  });
  scene.instance("box", {
    id: "grouped",
    parent: group,
    transform: { translate: [1, 0, 0] },
    materialId: "glow",
  });
  assert.equal(scene.size, 4);
  assert.equal(scene.hasNode("copy"), true);
  assert.equal(scene.getNode("origin")?.meshId, "box");
  assert.equal(scene.children(group).length, 1);
  assert.equal(scene.parent(copy), undefined);
  assert.equal(scene.parent("grouped")?.id, "group");
  assert.equal(scene.validate(), true);

  const bounds = scene.worldBounds();
  approxVec(bounds.min, [-0.5, -0.5, -0.5]);
  approxVec(bounds.max, [3.5, 2.5, 0.5]);
  const triangles = scene.worldTriangles();
  assert.equal(triangles.length, 36);
  const ids = new Set(triangles.map((triangle) => triangle.nodeId));
  assert.deepEqual([...ids].sort(), ["copy", "grouped", "origin"]);

  const cam = camera([0, 0, 10], [0, 0, 0], {
    fovY: Math.PI / 2,
    aspect: 1,
    near: 0.1,
    far: 100,
  });
  assert.equal(scene.cull(cam).length, 3);
  scene.setVisible("group", false);
  assert.equal(scene.cull(cam).length, 2);
  assert.equal(scene.validate(), true);
  scene.setVisible("group", true);
  const away = camera([10, 0, 0], [20, 0, 0], {
    fovY: 0.4,
    aspect: 1,
    near: 0.1,
    far: 100,
  });
  assert.equal(scene.cull(away).length, 0);

  const item = scene.renderOrder(cam, { order: "material" });
  assert.equal(item.length, 3);
  assert.equal(item[0]?.materialId, "basic");
  assert.equal(item[2]?.materialId, "glow");

  scene.setTransform("copy", { translate: [6, 0, 0] });
  approxVec(scene.worldBounds("copy").min, [5.5, -0.5, -0.5]);
  const iterator = scene[Symbol.iterator]();
  assert.equal(iterator.next().done, false);
  scene.setTransform("copy", { translate: [0, 0, 0] });
  assert.throws(() => iterator.next(), ConcurrentModificationError);

  const json = scene.serialize();
  const restored = Scene.deserialize(json);
  assert.equal(restored.size, 4);
  assert.equal(restored.validate(), true);
  approxVec(restored.worldBounds().max, [1.5, 2.5, 0.5]);
  assert.equal(restored.worldTriangles().length, 36);

  scene.remove("group");
  assert.equal(scene.size, 2);
  assert.equal(scene.hasNode("grouped"), false);
  assert.equal(scene.validate(), true);
  scene.clear();
  assert.equal(scene.isEmpty(), true);
  assert.equal(scene.validate(), true);

  const parsed = parseObj(
    "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n",
    { id: "quad", materialId: "m" },
  );
  assert.equal(parsed.vertices.length, 4);
  assert.equal(parsed.triangles.length, 2);
  assert.throws(() => scene.addMesh({ vertices: [[0, 0, 0]], triangles: [[0, 1, 2]] }), RangeError);
  assert.throws(() => scene.addMaterial({ id: "default" }), RangeError);
});

test("BSPVisibility: painter order and reverse order for overlapping parallel triangles", () => {
  const scene = new Scene();
  const triangle: MeshInput = triangleMesh(
    [-1, -1, 0],
    [1, -1, 0],
    [0, 1, 0],
    { id: "tri" },
  );
  scene.addMesh(triangle, { id: "near", transform: { translate: [0, 0, 0] } });
  scene.instance("near", { id: "far", transform: { translate: [0, 0, -1] } });
  const worlds = scene.worldTriangles();
  assert.equal(worlds.length, 2);

  const bsp = new BSPVisibility({ splitter: "best" });
  bsp.build(worlds);
  assert.equal(bsp.size, 2);
  assert.equal(bsp.validate(), true);
  const backToFront = bsp.order([0, 0, 5], "back-to-front");
  assert.deepEqual(
    backToFront.map((triangle) => triangle.nodeId),
    ["far", "near"],
  );
  const frontToBack = bsp.order([0, 0, 5], "front-to-back");
  assert.deepEqual(
    frontToBack.map((triangle) => triangle.nodeId),
    ["near", "far"],
  );
  const behind = bsp.order([0, 0, -5], "back-to-front");
  assert.deepEqual(
    behind.map((triangle) => triangle.nodeId),
    ["near", "far"],
  );
  assert.equal(bsp.splitCount, 0);
  assert.equal(bsp.height >= 1, true);
});

test("RayTracer: BVH/kd/brute agree with a brute reference, shadow rays, and refit", () => {
  const scene = new Scene();
  scene.addMesh(boxMesh({ id: "box", size: 2 }), {
    id: "box-node",
    materialId: "metal",
  });
  scene.instance("box-node", {
    id: "box-copy",
    transform: { translate: [3, 0, 0], scale: [1, 1, 2] },
    materialId: "glass",
  });
  const triangles = scene.worldTriangles();
  const random = new SeededRandom(0x6a11);
  const rays: Ray[] = [];
  for (let index = 0; index < 120; index++) {
    const origin: Vec3 = [
      (random.next() - 0.5) * 10,
      (random.next() - 0.5) * 10,
      5 + random.next() * 5,
    ];
    const target: Vec3 = [
      (random.next() - 0.5) * 6,
      (random.next() - 0.5) * 6,
      (random.next() - 0.5) * 3,
    ];
    rays.push({ origin, direction: [target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]] });
  }
  const tracers: RayTracer[] = [
    new RayTracer(scene, { accelerator: "bvh", build: "sah", leafSize: 2 }),
    new RayTracer(scene, { accelerator: "bvh", build: "median" }),
    new RayTracer(scene, { accelerator: "bvh", build: "lbvh" }),
    new RayTracer(scene, { accelerator: "kd", kdLeafSize: 2 }),
    new RayTracer(scene, { accelerator: "brute" }),
  ];
  for (const tracer of tracers) {
    assert.equal(tracer.validate(), true, `${tracer.accelerator}: ${tracer.validate()}`);
    for (const ray of rays) {
      const expected = bruteTrace(triangles, ray);
      const actual = tracer.trace(ray);
      if (expected === undefined) {
        assert.equal(actual, undefined, `${tracer.accelerator} false hit`);
      } else {
        assert.ok(actual !== undefined, `${tracer.accelerator} missed a hit`);
        approx(actual.t, expected.t, 1e-7);
        approxVec(actual.point, expected.point, 1e-7);
        assert.equal(actual.nodeId, expected.nodeId);
        assert.equal(actual.triangleIndex, expected.triangleIndex);
      }
      const shadow = tracer.traceShadow(ray, Infinity);
      const expectedShadow = bruteTrace(triangles, ray);
      assert.equal(shadow !== undefined, expectedShadow !== undefined);
      assert.equal(tracer.occluded(ray), expectedShadow !== undefined);
    }
  }

  const tracer = tracers[0] as RayTracer;
  const hit = tracer.trace({ origin: [0, 0, 5], direction: [0, 0, -1] });
  assert.ok(hit !== undefined);
  approx(hit.t, 4);
  approxVec(hit.point, [0, 0, 1]);
  approxVec(hit.normal, [0, 0, 1]);
  assert.equal(hit.frontFace, true);
  assert.equal(hit.nodeId, "box-node");
  assert.equal(hit.meshId, "box");
  assert.equal(hit.materialId, "metal");
  const copyHit = tracer.trace({ origin: [3, 0, 5], direction: [0, 0, -1] });
  assert.ok(copyHit !== undefined);
  approx(copyHit.t, 3);
  assert.equal(copyHit.nodeId, "box-copy");
  assert.equal(copyHit.materialId, "glass");
  assert.equal(
    tracer.trace(
      { origin: [0, 0, 5], direction: [0, 0, -1] },
      { maxDistance: 3 },
    ),
    undefined,
  );
  assert.equal(
    tracer.trace({ origin: [0, 0, 5], direction: [0, 0, -1] }, { ignoreNodeId: "box-node" })?.nodeId,
    undefined,
  );
  assert.equal(tracer.occluded({ origin: [0, 0, 5], direction: [0, 0, -1] }), true);
  assert.equal(tracer.occluded({ origin: [5, 5, 5], direction: [0, 0, -1] }), false);

  // Backface culling on a single triangle.
  const single = new Scene();
  single.addMesh(triangleMesh([-1, -1, 0], [1, -1, 0], [0, 1, 0]));
  const culling = new RayTracer(single, { accelerator: "bvh", cullBackfaces: true });
  assert.equal(culling.trace({ origin: [0, 0, 5], direction: [0, 0, -1] })?.frontFace, true);
  assert.equal(culling.trace({ origin: [0, 0, -5], direction: [0, 0, 1] }), undefined);

  // Refit moves the box without changing topology.
  scene.setTransform("box-node", { translate: [0, 0, -10] });
  assert.equal(tracer.isCurrent, false);
  tracer.refit();
  assert.equal(tracer.isCurrent, true);
  assert.equal(tracer.validate(), true);
  const moved = tracer.trace({ origin: [0, 0, 5], direction: [0, 0, -1] });
  assert.ok(moved !== undefined);
  approx(moved.t, 14);
  const kd = tracers[3] as RayTracer;
  kd.refit();
  assert.equal(kd.validate(), true);
  approx(kd.trace({ origin: [0, 0, 5], direction: [0, 0, -1] })?.t ?? 0, 14);
});

test("ParticleField: spatial hash neighbors match brute force and step rebuilds", () => {
  const field = new ParticleField({ diameter: 2 });
  const random = new SeededRandom(0x9a17);
  for (let index = 0; index < 70; index++) {
    field.add({
      id: `p${index}`,
      position: [
        (random.next() - 0.5) * 12,
        (random.next() - 0.5) * 12,
        (random.next() - 0.5) * 12,
      ],
      velocity: [random.next() - 0.5, random.next() - 0.5, random.next() - 0.5],
      data: index,
    });
  }
  assert.equal(field.size, 70);
  assert.equal(field.validate(), true);

  const reference = field.toArray();
  const queryPos: Vec3 = [0.25, -0.5, 1.5];
  const radius = 2.75;
  const expected = reference
    .map((particle) => ({
      id: particle.id,
      distance: Math.hypot(
        particle.position[0] - queryPos[0],
        particle.position[1] - queryPos[1],
        particle.position[2] - queryPos[2],
      ),
    }))
    .filter((entry) => entry.distance <= radius)
    .sort((a, b) => a.distance - b.distance || a.id.localeCompare(b.id));
  const actual = field.within(queryPos, radius);
  assert.deepEqual(
    actual.map((entry) => entry.particle.id).sort(),
    expected.map((entry) => entry.id).sort(),
  );
  for (const entry of actual) {
    const match = expected.find((candidate) => candidate.id === entry.particle.id);
    assert.ok(match !== undefined);
    approx(entry.distance, match.distance, 1e-9);
  }

  const selfNeighbors = field.neighbors("p0", 4);
  assert.equal(selfNeighbors.some((entry) => entry.particle.id === "p0"), false);
  const withSelf = field.neighbors("p0", 4, { includeSelf: true });
  assert.equal(withSelf.some((entry) => entry.particle.id === "p0"), true);

  const nearest = field.nearest(queryPos, 5);
  const bruteNearest = reference
    .map((particle) => ({
      id: particle.id,
      distance: Math.hypot(
        particle.position[0] - queryPos[0],
        particle.position[1] - queryPos[1],
        particle.position[2] - queryPos[2],
      ),
    }))
    .sort((a, b) => a.distance - b.distance || a.id.localeCompare(b.id))
    .slice(0, 5);
  assert.deepEqual(
    nearest.map((entry) => entry.particle.id),
    bruteNearest.map((entry) => entry.id),
  );

  const before = field.get("p1");
  assert.ok(before !== undefined);
  field.step(0.5);
  const after = field.get("p1");
  assert.ok(after !== undefined);
  approxVec(after.position, [
    before.position[0] + before.velocity[0] * 0.5,
    before.position[1] + before.velocity[1] * 0.5,
    before.position[2] + before.velocity[2] * 0.5,
  ]);
  field.move("p1", [20, 20, 20]);
  assert.deepEqual(field.get("p1")?.position, [20, 20, 20]);
  assert.equal(field.remove("p1"), true);
  assert.equal(field.remove("p1"), false);
  assert.equal(field.validate(), true);

  const restored = ParticleField.deserialize(field.serialize());
  assert.equal(restored.size, field.size);
  assert.equal(restored.validate(), true);
  assert.throws(() => field.add({ id: "p0", position: [0, 0, 0] }), RangeError);
  assert.throws(() => new ParticleField({ cellSize: 1, diameter: 2 }), RangeError);
});

test("EditableMesh: normals, Loop subdivision, planar graph, and decimation", () => {
  const box = new EditableMesh(boxMesh({ id: "box", size: 2 }));
  assert.equal(box.validate(), true);
  const normals = box.vertexNormals();
  assert.equal(normals.length, 8);
  for (const normal of normals) {
    approx(Math.hypot(normal[0], normal[1], normal[2]), 1, 1e-9);
  }

  const singleTriangle = new EditableMesh({
    vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    triangles: [[0, 1, 2]],
  });
  assert.deepEqual(singleTriangle.vertexNormals()[0], [0, 0, 1]);
  const subdividedTriangle = singleTriangle.loopSubdivide();
  assert.equal(subdividedTriangle.vertexCount, 6);
  assert.equal(subdividedTriangle.triangleCount, 4);
  approxVec(subdividedTriangle.vertices[0] as Vec3, [0.125, 0.125, 0]);
  approxVec(subdividedTriangle.vertices[3] as Vec3, [0.5, 0, 0]);
  assert.equal(subdividedTriangle.validate(), true);

  const subdividedBox = box.loopSubdivide();
  assert.equal(subdividedBox.vertexCount, 26);
  assert.equal(subdividedBox.triangleCount, 48);
  assert.equal(subdividedBox.validate(), true);

  const planar = new EditableMesh({
    vertices: [
      [0, 0, 0],
      [1, 0, 0],
      [1, 1, 0],
      [0, 1, 0],
    ],
    triangles: [
      [0, 1, 2],
      [0, 2, 3],
    ],
  });
  const graph = planar.toPlanarGraph();
  assert.equal(graph.vertexCount, 4);
  assert.equal(graph.halfEdgeCount, 10);
  assert.equal(graph.faceCount, 3);
  assert.equal(graph.validate(), true);
  const lifted = new EditableMesh({
    vertices: [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 1],
    ],
    triangles: [[0, 1, 2]],
  });
  assert.throws(() => lifted.toPlanarGraph(), RangeError);
  assert.throws(
    () =>
      new EditableMesh({
        vertices: [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        triangles: [[0, 1, 2]],
      }),
    RangeError,
  );

  // 5x5 grid: 25 vertices, 16 cells * 2 triangles = 32 triangles.
  const size = 5;
  const gridVertices: Vec3[] = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      gridVertices.push([x, y, Math.sin(x) * Math.cos(y) * 0.1]);
    }
  }
  const gridTriangles: [number, number, number][] = [];
  for (let y = 0; y < size - 1; y++) {
    for (let x = 0; x < size - 1; x++) {
      const v00 = y * size + x;
      const v10 = v00 + 1;
      const v01 = v00 + size;
      const v11 = v01 + 1;
      gridTriangles.push([v00, v10, v11], [v00, v11, v01]);
    }
  }
  const grid = new EditableMesh({ vertices: gridVertices, triangles: gridTriangles });
  assert.equal(grid.validate(), true);
  const decimated = grid.decimate({ targetTriangles: 16 });
  assert.equal(decimated.collapses > 0, true);
  assert.equal(decimated.mesh.triangleCount <= 16, true);
  assert.equal(decimated.mesh.triangleCount < grid.triangleCount, true);
  assert.equal(decimated.mesh.vertexCount < grid.vertexCount, true);
  assert.equal(decimated.mesh.validate(), true);
  assert.equal(decimated.vertexMap.length, grid.vertexCount);
  assert.equal(decimated.vertexMap.some((index) => index >= 0), true);
  assert.equal(decimated.vertexMap.some((index) => index === -1), true);
  for (const mapped of decimated.vertexMap) {
    assert.ok(mapped === -1 || (mapped >= 0 && mapped < decimated.mesh.vertexCount));
  }
  const oneCollapse = grid.decimate({ maxCollapses: 1 });
  assert.equal(oneCollapse.collapses, 1);
  assert.equal(oneCollapse.mesh.validate(), true);
  assert.equal(grid.decimate({ maxError: 0, targetTriangles: 0 }).collapses >= 0, true);
});

test("GraphicsSolver: stateful scene, caches, tracing, BSP, particles, mesh ops, serialization", () => {
  const solver = new GraphicsSolver({ accelerator: "bvh", build: "sah" });
  assert.equal(solver.isEmpty(), true);
  solver.addMaterial({ id: "wood", pipeline: 2 });
  solver.addMaterial({ id: "glass", pipeline: 1 });
  const origin = solver.addMesh(boxMesh({ id: "box", size: 2 }), {
    id: "origin",
    materialId: "wood",
  });
  solver.addMesh(quadMesh({ id: "quad" }), {
    id: "floor",
    transform: { translate: [5, 0, 0] },
  });
  solver.instance(origin, {
    id: "copy",
    transform: { translate: [3, 0, 0] },
    materialId: "glass",
  });
  solver.addGroup({ id: "group", transform: { translate: [0, 2, 0] } });
  assert.equal(solver.size, 4);
  assert.equal(solver.validate(), true);

  // Container surface and fail-fast iterator.
  const nodes: SceneNode[] = solver.toArray();
  assert.equal(nodes.length, 4);
  const iterator = solver[Symbol.iterator]();
  assert.equal(iterator.next().done, false);
  solver.setTransform("group", { translate: [0, 3, 0] });
  assert.throws(() => iterator.next(), ConcurrentModificationError);

  const cam = camera([0, 0, 10], [0, 0, 0], {
    fovY: Math.PI / 2,
    aspect: 1,
    near: 0.1,
    far: 100,
  });
  assert.equal(solver.cull(cam).length, 3);
  const ordered = solver.renderOrder(cam, { order: "material" });
  assert.equal(ordered[0]?.materialId, "glass");
  assert.equal(solver.worldTriangles().length, 26);

  const hit = solver.trace({ origin: [0, 0, 10], direction: [0, 0, -1] });
  assert.ok(hit !== undefined);
  approx(hit.t, 9);
  assert.equal(hit.nodeId, "origin");
  assert.equal(hit.materialId, "wood");
  const copyHit = solver.trace({ origin: [3, 0, 10], direction: [0, 0, -1] });
  assert.ok(copyHit !== undefined);
  approx(copyHit.t, 9);
  assert.equal(copyHit.nodeId, "copy");
  assert.equal(copyHit.materialId, "glass");
  assert.equal(solver.occluded({ origin: [0, 0, 10], direction: [0, 0, -1] }), true);
  assert.equal(solver.occluded({ origin: [10, 10, 10], direction: [0, 0, -1] }), false);

  const order = solver.visibility([0, 0, 10], "back-to-front");
  assert.equal(order.length, 26);
  const bspBack = solver.bspOrder([0, 0, 10], "back-to-front");
  assert.equal(bspBack.length, 26);
  const info = solver.bspInfo();
  assert.ok(info !== null);
  assert.equal(info.size, 26);

  // Move the copied box behind the original and refit.
  solver.setTransform("copy", { translate: [0, 0, -5] });
  solver.refitAccelerator();
  const farHit = solver.trace(
    { origin: [0, 0, 10], direction: [0, 0, -1] },
    { ignoreNodeId: "origin" },
  );
  assert.ok(farHit !== undefined);
  approx(farHit.t, 14);
  assert.equal(farHit.nodeId, "copy");

  // Particles integrated by the solver.
  solver.addParticle({ id: "a", position: [0, 0, 0], velocity: [1, 0, 0] });
  solver.addParticle({ id: "b", position: [1, 0, 0] });
  assert.equal(solver.particleNeighbors("a", 2).length, 1);
  solver.stepParticles(0.5);
  assert.equal(solver.nearestParticles([0.25, 0, 0], 1)[0]?.particle.id, "a");
  assert.equal(solver.particlesWithin([0, 0, 0], 3).length, 2);

  // Mesh operations on a separate grid mesh.
  const gridSize = 5;
  const gridVerts: Vec3[] = [];
  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      gridVerts.push([x, y, 0]);
    }
  }
  const gridTris: [number, number, number][] = [];
  for (let y = 0; y < gridSize - 1; y++) {
    for (let x = 0; x < gridSize - 1; x++) {
      const a = y * gridSize + x;
      const b = a + 1;
      const c = a + gridSize;
      const d = c + 1;
      gridTris.push([a, b, d], [a, d, c]);
    }
  }
  solver.addMesh(
    { id: "grid", vertices: gridVerts, triangles: gridTris },
    { id: "grid-node" },
  );
  const subdivided = solver.subdivideMesh("grid");
  assert.equal(subdivided.triangleCount, gridTris.length * 4);
  assert.equal(solver.mesh("grid")?.triangles.length, gridTris.length * 4);
  const decimated = solver.decimateMesh("grid", { targetTriangles: 24 });
  assert.equal(decimated.mesh.triangleCount <= 24, true);
  assert.equal(solver.mesh("grid")?.triangles.length, decimated.mesh.triangleCount);
  assert.equal(solver.validate(), true);

  // Serialization round-trip.
  const json = solver.serialize();
  const restored = GraphicsSolver.deserialize(json);
  assert.equal(restored.size, solver.size);
  assert.equal(restored.particles.size, solver.particles.size);
  assert.equal(restored.validate(), true);
  const restoredHit = restored.trace({ origin: [0, 0, 10], direction: [0, 0, -1] });
  assert.ok(restoredHit !== undefined);
  approx(restoredHit.t, 9);
  assert.equal(restoredHit.nodeId, "origin");
  assert.equal(
    restored.nearestParticles([0.25, 0, 0], 1)[0]?.particle.id,
    "a",
  );
  assert.equal(restored.meshes().length, 3);
  assert.throws(() => GraphicsSolver.deserialize("{}"), TypeError);

  solver.clear();
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.particles.isEmpty(), true);
  assert.equal(solver.validate(), true);
  assert.throws(() => new GraphicsSolver({ accelerator: "octree" as never }), RangeError);
});
