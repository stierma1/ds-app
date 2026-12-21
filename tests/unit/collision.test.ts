import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError } from "../../src/index.ts";
import {
  BvhBroadPhase,
  BruteBroadPhase,
  CollisionWorld,
  KineticSweep,
  OctreeBroadPhase,
  SpatialHashBroadPhase,
  SweepAndPruneBroadPhase,
  aabbIntersects,
  collideShapes,
  convexPenetration,
  gjkDistance,
  quatFromAxisAngle,
  triangleTriangleContact,
} from "../../src/applications/collision/index.ts";
import type {
  Aabb,
  BroadPhaseKind,
  CollisionSolverOptions,
  CollisionShape,
  Vec3,
} from "../../src/applications/collision/index.ts";

function approx(actual: number, expected: number, epsilon = 1e-6): void {
  assert.ok(
    Math.abs(actual - expected) <= epsilon,
    `expected ${actual} to be within ${epsilon} of ${expected}`,
  );
}

function approxVec(actual: readonly number[] | undefined, expected: readonly number[], epsilon = 1e-6): void {
  assert.ok(actual !== undefined);
  for (let index = 0; index < expected.length; index++) {
    approx(actual[index] as number, expected[index] as number, epsilon);
  }
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function boxAabb(center: Vec3, half: Vec3): Aabb {
  return {
    min: [center[0] - half[0], center[1] - half[1], center[2] - half[2]],
    max: [center[0] + half[0], center[1] + half[1], center[2] + half[2]],
  };
}

function brutePairs(entries: Array<{ id: string; seq: number; aabb: Aabb }>): Array<[string, string]> {
  const pairs: Array<[string, string]> = [];
  for (let i = 0; i < entries.length; i++) {
    for (let j = i + 1; j < entries.length; j++) {
      if (aabbIntersects((entries[i] as { aabb: Aabb }).aabb, (entries[j] as { aabb: Aabb }).aabb, 1e-9)) {
        pairs.push([
          (entries[i] as { id: string }).id,
          (entries[j] as { id: string }).id,
        ]);
      }
    }
  }
  return pairs;
}

const KINDS: readonly BroadPhaseKind[] = [
  "sweep-and-prune",
  "bvh",
  "spatial-hash",
  "octree",
  "brute",
];

test("collision shapes validate and reject malformed input", () => {
  assert.throws(() => new CollisionWorld({ broadPhase: "nope" as BroadPhaseKind }), TypeError);
  assert.throws(() => new CollisionWorld({ cellSize: 0 }), RangeError);
  assert.throws(() => new CollisionWorld({ tolerance: -1 }), RangeError);
  assert.throws(() => new CollisionWorld({ continuousIterations: 0 }), RangeError);
  assert.throws(() => new CollisionWorld({ bvhBuild: "bad" as "sah" }), TypeError);

  const world = new CollisionWorld();
  assert.throws(() => world.add({ shape: { type: "sphere", radius: 0 } }), RangeError);
  assert.throws(() => world.add({ shape: { type: "box", halfExtents: [1, 0, 1] } }), RangeError);
  assert.throws(() => world.add({ shape: { type: "degree" } as unknown as CollisionShape }), TypeError);
  assert.throws(
    () => world.add({ shape: { type: "mesh", vertices: [], triangles: [[0, 1, 2]] } }),
    RangeError,
  );
  const body = world.add({ id: "a", shape: { type: "sphere", radius: 1 } });
  assert.throws(() => world.add({ id: "a", shape: { type: "sphere", radius: 1 } }), RangeError);
  assert.equal(world.validate(), true);
  assert.equal(body.id, "a");
  assert.equal(body.aabb.min[0], -1);
  assert.throws(() => world.narrowPhase("a", "missing"), RangeError);
  assert.throws(() => world.step(-1), RangeError);
  assert.throws(() => world.timeOfImpact("a", "a", -1), RangeError);
});

test("all broad phases match the all-pairs AABB reference across edits", () => {
  const random = seeded(0x0a08);
  const entries: Array<{ id: string; seq: number; aabb: Aabb }> = [];
  for (let index = 0; index < 45; index++) {
    const center: Vec3 = [
      random() * 20 - 10,
      random() * 20 - 10,
      random() * 20 - 10,
    ];
    entries.push({
      id: `b${index}`,
      seq: index,
      aabb: boxAabb(center, [0.5 + random() * 2, 0.5 + random() * 2, 0.5 + random() * 2]),
    });
  }
  const expected = brutePairs(entries);
  const phases = [
    new SweepAndPruneBroadPhase(),
    new BvhBroadPhase({ build: "sah", leafSize: 2, rebuildInterval: 3, rebuildPairFactor: 2 }),
    new SpatialHashBroadPhase(),
    new OctreeBroadPhase({ octreeMaxDepth: 8, octreeLeafCapacity: 3 }),
    new BruteBroadPhase(),
  ];
  for (const phase of phases) {
    assert.deepEqual(phase.update(entries), expected, `${phase.kind} initial`);
    assert.equal(phase.validate(), true, `${phase.kind} validate`);
  }

  // Small coherent motion, removals, and insertions.
  for (let step = 0; step < 6; step++) {
    for (const entry of entries) {
      const dx = (random() - 0.5) * 0.5;
      const dy = (random() - 0.5) * 0.5;
      const dz = (random() - 0.5) * 0.5;
      entry.aabb = {
        min: [
          (entry.aabb.min[0] as number) + dx,
          (entry.aabb.min[1] as number) + dy,
          (entry.aabb.min[2] as number) + dz,
        ],
        max: [
          (entry.aabb.max[0] as number) + dx,
          (entry.aabb.max[1] as number) + dy,
          (entry.aabb.max[2] as number) + dz,
        ],
      };
    }
    if (step === 2) {
      entries.splice(3, 4);
      for (let index = 0; index < entries.length; index++) {
        (entries[index] as { seq: number }).seq = index;
      }
    }
    if (step === 4) {
      entries.push({
        id: "late",
        seq: entries.length,
        aabb: boxAabb([0, 0, 0], [3, 3, 3]),
      });
    }
    const reference = brutePairs(entries);
    for (const phase of phases) {
      assert.deepEqual(phase.update(entries), reference, `${phase.kind} step ${step}`);
      assert.equal(phase.validate(), true, `${phase.kind} validate step ${step}`);
    }
  }
  for (const phase of phases) {
    phase.clear();
    assert.equal(phase.validate(), true);
  }
});

test("sphere, box, capsule, triangle primitives give analytic contacts", () => {
  const id = [0, 0, 0, 1] as const;
  const sphereA: CollisionShape = { type: "sphere", radius: 1 };
  const sphereB: CollisionShape = { type: "sphere", radius: 2 };
  const overlap = collideShapes(sphereA, [0, 0, 0], id, sphereB, [2.5, 0, 0], id);
  assert.ok(overlap !== null);
  approx(overlap?.depth as number, 0.5);
  approxVec(overlap?.normal, [1, 0, 0]);
  assert.equal(collideShapes(sphereA, [0, 0, 0], id, sphereB, [3.01, 0, 0], id), null);
  const tangent = collideShapes(sphereA, [0, 0, 0], id, sphereB, [3, 0, 0], id);
  assert.ok(tangent !== null);
  approx(tangent?.depth as number, 0);

  const box: CollisionShape = { type: "box", halfExtents: [1, 1, 1] };
  const outside = collideShapes(sphereA, [0, 0, 0], id, box, [1.5, 0, 0], id);
  assert.ok(outside !== null);
  approx(outside?.depth as number, 0.5);
  approxVec(outside?.normal, [1, 0, 0]);
  assert.equal(collideShapes(sphereA, [0, 0, 0], id, box, [2.5, 0, 0], id), null);
  const inside = collideShapes(sphereA, [0.5, 0, 0], id, box, [0, 0, 0], id);
  assert.ok(inside !== null);
  approx(inside?.depth as number, 1.5);
  approxVec(inside?.normal, [-1, 0, 0]);
  const boxSphere = collideShapes(box, [1.5, 0, 0], id, sphereA, [0, 0, 0], id);
  assert.ok(boxSphere !== null);
  approxVec(boxSphere?.normal, [-1, 0, 0]);

  const boxB: CollisionShape = { type: "box", halfExtents: [1, 1, 1] };
  const boxes = collideShapes(box, [0, 0, 0], id, boxB, [1.5, 0, 0], id);
  assert.ok(boxes !== null);
  approx(boxes?.depth as number, 0.5);
  approxVec(boxes?.normal, [1, 0, 0]);
  assert.equal(collideShapes(box, [0, 0, 0], id, boxB, [2.01, 0, 0], id), null);

  const rotated = quatFromAxisAngle([0, 1, 0], Math.PI / 4);
  const rotatedBox = collideShapes(box, [0, 0, 0], rotated, boxB, [1.7, 0, 0], id);
  assert.ok(rotatedBox !== null);
  approx(rotatedBox?.depth as number, Math.SQRT2 + 1 - 1.7, 1e-5);
  assert.equal(collideShapes(box, [0, 0, 0], rotated, boxB, [2.5, 0, 0], id), null);

  const capsule: CollisionShape = { type: "capsule", radius: 0.5, halfHeight: 1 };
  const capsuleSphere = collideShapes(capsule, [0, 0, 0], id, sphereA, [1.2, 0, 0], id);
  assert.ok(capsuleSphere !== null);
  approx(capsuleSphere?.depth as number, 0.3);
  approxVec(capsuleSphere?.normal, [1, 0, 0]);
  const capsuleOther: CollisionShape = { type: "capsule", radius: 0.5, halfHeight: 1 };
  const capsuleCapsule = collideShapes(capsule, [0, 0, 0], id, capsuleOther, [0.5, 0, 0], id);
  assert.ok(capsuleCapsule !== null);
  approx(capsuleCapsule?.depth as number, 0.5);
  approxVec(capsuleCapsule?.normal, [1, 0, 0]);

  const triA = [[0, 0, 0], [2, 0, 0], [0, 2, 0]] as const;
  const triB = [[0.5, 0.5, -1], [0.5, 0.5, 1], [1, 0.5, 0]] as const;
  const triangle = collideShapes(
    { type: "triangle", vertices: triA },
    [0, 0, 0],
    id,
    { type: "triangle", vertices: triB },
    [0, 0, 0],
    id,
  );
  assert.ok(triangle !== null);
  assert.ok(Array.isArray(triangle?.normal));
  assert.equal(triangle?.depth, 0);
  const separateTriangles = triangleTriangleContact(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    [[0, 0, 2], [1, 0, 2], [0, 1, 2]],
  );
  assert.equal(separateTriangles, null);
});

test("GJK distance and EPA penetration agree with analytic convex cases", () => {
  const id = [0, 0, 0, 1] as const;
  const box: CollisionShape = { type: "box", halfExtents: [1, 1, 1] };
  const sphere: CollisionShape = { type: "sphere", radius: 1 };

  const separated = gjkDistance(sphere, [0, 0, 0], id, box, [3, 0, 0], id);
  assert.equal(separated.intersects, false);
  approx(separated.distance, 1);
  approx(separated.normal[0], 1);
  approx(separated.normal[1], 0);
  approx(separated.normal[2], 0);

  const spherePair = gjkDistance(sphere, [0, 0, 0], id, { type: "sphere", radius: 2 }, [5, 0, 0], id);
  approx(spherePair.distance, 2);
  const touching = gjkDistance(box, [0, 0, 0], id, box, [2, 0, 0], id);
  assert.equal(touching.intersects, true);
  approx(touching.distance, 0);

  const penetration = convexPenetration(box, [0, 0, 0], id, box, [1.5, 0, 0], id);
  assert.ok(penetration !== null);
  approx(penetration?.depth as number, 0.5);
  approxVec(penetration?.normal, [1, 0, 0]);
  approx(penetration?.point[0] as number, 0.75);

  const rotated = quatFromAxisAngle([0, 1, 0], Math.PI / 4);
  const rotatedPenetration = convexPenetration(box, [0, 0, 0], rotated, box, [1.7, 0, 0], id);
  assert.ok(rotatedPenetration !== null);
  approx(rotatedPenetration?.depth as number, Math.SQRT2 + 1 - 1.7, 1e-5);
  approxVec(rotatedPenetration?.normal, [1, 0, 0]);

  const spherePenetration = convexPenetration(sphere, [1.5, 0, 0], id, box, [0, 0, 0], id);
  assert.ok(spherePenetration !== null);
  approx(spherePenetration?.depth as number, 0.5);
  approxVec(spherePenetration?.normal, [-1, 0, 0]);

  const tetra: CollisionShape = {
    type: "convex",
    vertices: [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
  };
  const tetraPen = convexPenetration(tetra, [0, 0, 0], id, tetra, [0.4, 0.4, 0.4], id);
  assert.ok(tetraPen !== null);
  assert.ok((tetraPen?.depth as number) > 0);
  const distance = gjkDistance(tetra, [0, 0, 0], id, tetra, [10, 0, 0], id);
  assert.ok(distance.distance > 0 && Number.isFinite(distance.distance));
});

test("mesh narrow phase uses a per-mesh BVH and matches brute reference", () => {
  const mesh: CollisionShape = {
    type: "mesh",
    vertices: [
      [-1, -1, -1], [1, -1, -1], [0, 1, -1],
      [-1, -1, 1], [1, -1, 1], [0, 1, 1],
    ],
    triangles: [
      [0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1],
      [1, 4, 5], [1, 5, 2], [0, 2, 5], [0, 5, 3],
    ],
  };
  const id = [0, 0, 0, 1] as const;
  const world = new CollisionWorld();
  world.add({ id: "mesh", shape: mesh });
  world.add({ id: "sphere", shape: { type: "sphere", radius: 0.5 }, position: [0, 0, 1.2] });
  const solverContact = world.narrowPhase("mesh", "sphere");
  const bruteContact = collideShapes(
    mesh,
    [0, 0, 0],
    id,
    { type: "sphere", radius: 0.5 },
    [0, 0, 1.2],
    id,
  );
  assert.ok(solverContact !== null && bruteContact !== null);
  approx(solverContact?.depth as number, bruteContact?.depth as number, 1e-4);
  assert.ok((solverContact?.normal[2] as number) > 0.99);
  assert.equal(world.contacts().length, 1);
  assert.equal(world.validate(), true);

  world.setPosition("sphere", [0, 0, 5]);
  assert.equal(world.contacts().length, 0);
  assert.equal(world.validate(), true);
  world.setPosition("sphere", [0, 0, 1.2]);
  assert.equal(world.contacts().length, 1);

  world.add({
    id: "mesh2",
    shape: mesh,
    position: [0, 0, 1.5],
    rotation: quatFromAxisAngle([1, 0, 0], 0.4),
  });
  const meshContact = world.narrowPhase("mesh", "mesh2");
  const bruteMeshContact = collideShapes(
    mesh,
    [0, 0, 0],
    id,
    mesh,
    [0, 0, 1.5],
    quatFromAxisAngle([1, 0, 0], 0.4),
  );
  assert.equal(meshContact !== null, bruteMeshContact !== null);
  assert.equal(world.validate(), true);
});

test("continuous collision finds time of impact without tunneling", () => {
  const world = new CollisionWorld({ broadPhase: "sweep-and-prune" });
  const a = world.add({
    id: "a",
    shape: { type: "sphere", radius: 1 },
    position: [0, 0, 0],
    velocity: [1, 0, 0],
  });
  const b = world.add({
    id: "b",
    shape: { type: "box", halfExtents: [1, 1, 1] },
    position: [3, 0, 0],
  });
  const toi = world.timeOfImpact(a, b);
  assert.ok(toi !== null);
  approx(toi as number, 1, 1e-5);
  assert.equal(world.timeOfImpact(a, b, 0.5), null);
  const hit = world.sweepPair(a, b);
  assert.ok(hit !== null);
  assert.ok((hit?.normal[0] as number) > 0.99);
  const continuous = world.continuousContacts(2);
  assert.equal(continuous.length, 1);
  approx(continuous[0]?.time as number, 1, 1e-5);

  const overlapping = new CollisionWorld();
  overlapping.add({ id: "x", shape: { type: "sphere", radius: 1 } });
  overlapping.add({ id: "y", shape: { type: "sphere", radius: 1 }, position: [1, 0, 0] });
  assert.equal(overlapping.timeOfImpact("x", "y"), 0);

  const movingApart = new CollisionWorld();
  movingApart.add({ id: "x", shape: { type: "sphere", radius: 1 }, velocity: [-1, 0, 0] });
  movingApart.add({ id: "y", shape: { type: "sphere", radius: 1 }, position: [3, 0, 0] });
  assert.equal(movingApart.timeOfImpact("x", "y"), null);

  const thin = new CollisionWorld();
  thin.add({
    id: "fast",
    shape: { type: "sphere", radius: 0.1 },
    position: [0, 0, 0],
    velocity: [100, 0, 0],
  });
  thin.add({
    id: "wall",
    shape: { type: "box", halfExtents: [0.1, 5, 5] },
    position: [5, 0, 0],
  });
  const thinToi = thin.timeOfImpact("fast", "wall");
  assert.ok(thinToi !== null);
  approx(thinToi as number, 4.8 / 100, 1e-5);
  assert.equal(thin.continuousContacts(0.2).length, 1);
  thin.step(0.2);
  assert.equal(thin.contacts().length, 0);
});

test("KineticSweep maintains exact endpoint order and overlap pairs", () => {
  const sweep = new KineticSweep();
  sweep.insert({
    id: "a",
    aabb: { min: [-1, -1, -1], max: [1, 1, 1] },
    velocity: [1, 0, 0],
  });
  sweep.insert({
    id: "b",
    aabb: { min: [2, -1, -1], max: [4, 1, 1] },
    velocity: [0, 0, 0],
  });
  sweep.insert({
    id: "c",
    aabb: { min: [0, 5, 0], max: [1, 6, 1] },
    velocity: [0, 0, 0],
  });
  assert.equal(sweep.size, 3);
  assert.deepEqual(sweep.pairs(), []);
  const events = sweep.advance(3);
  assert.ok(events > 0);
  approx(sweep.now, 3);
  assert.deepEqual(sweep.pairs(), [["a", "b"]]);
  assert.equal(sweep.validate(), true);
  assert.equal(sweep.delete("b"), true);
  assert.equal(sweep.validate(), true);
  // Insert after time advanced: coordinates are interpreted at the current time.
  sweep.insert({
    id: "late",
    aabb: { min: [4, 0, 0], max: [6, 2, 2] },
    velocity: [0, 0, 0],
  });
  assert.deepEqual(sweep.pairs(), [["a", "late"]]);
  sweep.clear();
  assert.equal(sweep.size, 0);
  assert.equal(sweep.now, 0);
  assert.equal(sweep.validate(), true);

  const world = new CollisionWorld();
  world.add({
    id: "a",
    shape: { type: "box", halfExtents: [1, 1, 1] },
    velocity: [1, 0, 0],
  });
  world.add({
    id: "b",
    shape: { type: "box", halfExtents: [1, 1, 1] },
    position: [3, 0, 0],
  });
  assert.deepEqual(world.kineticPairs(0), []);
  assert.deepEqual(world.kineticPairs(2), [["a", "b"]]);
  assert.equal(world.createKineticSweep().size, 2);
});

test("CollisionSolver maintains state, caches, integration, queries, and serialization", () => {
  const world = new CollisionWorld({
    broadPhase: "bvh",
    bvhBuild: "sah",
    tolerance: 1e-9,
  });
  const a = world.add({
    id: "a",
    shape: { type: "sphere", radius: 1 },
    position: [0, 0, 0],
    velocity: [1, 0, 0],
  });
  const b = world.add({
    id: "b",
    shape: { type: "box", halfExtents: [1, 1, 1] },
    position: [0, 0, 0],
    isStatic: true,
  });
  assert.equal(world.size, 2);
  assert.equal(world.has("a"), true);
  assert.equal(world.get("a")?.id, "a");
  assert.equal(world.broadPhaseKind, "bvh");
  assert.equal(world.frame, 0);
  assert.equal(world.contacts().length, 1);
  assert.equal(world.candidateCount > 0, true);
  assert.equal(world.validate(), true);
  assert.deepEqual(world.query({ min: [-2, -2, -2], max: [2, 2, 2] }).map((body) => body.id), ["a", "b"]);

  // Iterator is fail-fast.
  const iterator = world[Symbol.iterator]();
  assert.equal(iterator.next().value?.id, "a");
  world.setVelocity(a, [2, 0, 0]);
  assert.throws(() => iterator.next(), ConcurrentModificationError);

  world.update(a, { position: [0, 0, 0], rotation: [0, 0, 0, 1] });
  world.setStatic(b, true);
  world.step(0.5);
  assert.equal(world.frame, 1);
  approx(world.time, 0.5);
  approx(world.get("a")?.position[0] as number, 1);
  approx(world.get("b")?.position[0] as number, 0);
  assert.equal(world.contacts().length, 1);
  assert.equal(world.validate(), true);

  world.step(0.5, { detectOnly: true });
  approx(world.get("a")?.position[0] as number, 1);
  assert.equal(world.frame, 2);

  const json = world.serialize();
  const restored = CollisionWorld.deserialize(json);
  assert.equal(restored.size, 2);
  assert.equal(restored.frame, 2);
  approx(restored.time, 0.5);
  assert.equal(restored.broadPhaseKind, "bvh");
  assert.equal(restored.validate(), true);
  assert.equal(restored.contacts().length, 1);
  assert.deepEqual(restored.toArray().map((body) => body.id), ["a", "b"]);

  assert.equal(world.remove(a), true);
  assert.equal(world.remove(a), false);
  assert.equal(world.validate(), true);
  world.clear();
  assert.equal(world.size, 0);
  assert.equal(world.frame, 0);
  assert.equal(world.validate(), true);
  assert.equal(world.contacts().length, 0);
});

test("solver contacts and candidates agree for every broad phase", () => {
  for (const broadPhase of KINDS) {
    const options: CollisionSolverOptions = { broadPhase };
    const world = new CollisionWorld(options);
    const random = seeded(0xc011);
    for (let index = 0; index < 24; index++) {
      world.add({
        id: `b${index}`,
        shape: {
          type: index % 3 === 0 ? "sphere" : index % 3 === 1 ? "box" : "capsule",
          ...(index % 3 === 0
            ? { radius: 0.4 + random() }
            : index % 3 === 1
              ? { halfExtents: [0.5 + random(), 0.5 + random(), 0.5 + random()] as Vec3 }
              : { radius: 0.4 + random() * 0.5, halfHeight: 0.5 + random() }),
        } as CollisionShape,
        position: [random() * 6 - 3, random() * 6 - 3, random() * 6 - 3],
        velocity: [random() - 0.5, random() - 0.5, random() - 0.5],
      });
    }
    assert.equal(world.validate(), true, broadPhase);
    const candidates = world.candidatePairs();
    assert.equal(candidates.length, world.candidateCount);
    const contacts = world.detect();
    assert.equal(world.validate(), true, `${broadPhase} contacts`);
    for (const contact of contacts) {
      assert.ok(contact.depth >= 0);
      assert.ok(Math.abs(Math.hypot(...contact.normal) - 1) < 1e-6);
    }
    world.step(1 / 60);
    assert.equal(world.validate(), true, `${broadPhase} step`);
  }
});
