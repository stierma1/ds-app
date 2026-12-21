import {
  CollisionSolver,
  collideShapes,
  convexPenetration,
  gjkDistance,
  quatFromAxisAngle,
} from "../src/applications/collision/index.ts";
import type {
  BroadPhaseKind,
  Vec3,
} from "../src/applications/collision/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const particleCount = Number(process.argv[2] ?? 10_000);
const random = seeded(0xa08);
const extent = 50;

console.log(`Collision benchmark: ${particleCount.toLocaleString("en-US")} particles`);

const phases: BroadPhaseKind[] = ["sweep-and-prune", "bvh", "spatial-hash", "octree", "brute"];
for (const broadPhase of phases) {
  if (broadPhase === "brute" && particleCount > 3000) {
    console.log("brute: skipped above 3,000 bodies");
    continue;
  }
  const solver = new CollisionSolver({ broadPhase, bvhBuild: "sah" });
  const phaseRandom = seeded(0xa08);
  const buildMs = milliseconds(() => {
    for (let index = 0; index < particleCount; index++) {
      solver.add({
        id: `p${index}`,
        shape: { type: "sphere", radius: 0.25 + phaseRandom() * 0.25 },
        position: [
          phaseRandom() * extent,
          phaseRandom() * extent,
          phaseRandom() * extent,
        ],
        velocity: [
          (phaseRandom() - 0.5) * 2,
          (phaseRandom() - 0.5) * 2,
          (phaseRandom() - 0.5) * 2,
        ],
      });
    }
  });
  const frames = 10;
  let pairs = 0;
  let contacts = 0;
  const stepMs = milliseconds(() => {
    for (let frame = 0; frame < frames; frame++) {
      solver.step(1 / 60);
      pairs = solver.candidateCount;
      contacts = solver.lastContactCount;
    }
  });
  console.log(
    `${broadPhase.padEnd(16)} build ${buildMs.toFixed(1)} ms, ${frames} frames ${stepMs.toFixed(
      1,
    )} ms (${(stepMs / frames).toFixed(2)} ms/frame), pairs=${pairs.toLocaleString("en-US")}, contacts=${contacts.toLocaleString("en-US")}, valid=${solver.validate()}`,
  );
}

// Narrow-phase cost on a dense stack of overlapping boxes.
const stack = new CollisionSolver({ broadPhase: "bvh" });
const grid = 8;
for (let x = 0; x < grid; x++) {
  for (let y = 0; y < grid; y++) {
    for (let z = 0; z < grid; z++) {
      stack.add({
        id: `b${x}-${y}-${z}`,
        shape: { type: "box", halfExtents: [0.6, 0.6, 0.6] },
        position: [x * 1.1, y * 1.1, z * 1.1],
      });
    }
  }
}
const stackMs = milliseconds(() => {
  stack.detect();
});
console.log(
  `narrow-phase stack: ${grid ** 3} boxes, ${stack.candidateCount.toLocaleString("en-US")} pairs, ${stack.lastContactCount.toLocaleString("en-US")} contacts in ${stackMs.toFixed(
    1,
  )} ms`,
);

// GJK/EPA and continuous queries.
const box = { type: "box", halfExtents: [1, 1, 1] } as const;
const quat = quatFromAxisAngle([0, 1, 0], 0.3);
const gjkIterations = 5_000;
let gjkChecksum = 0;
const gjkMs = milliseconds(() => {
  for (let index = 0; index < gjkIterations; index++) {
    gjkChecksum += gjkDistance(
      box,
      [0, 0, 0],
      [0, 0, 0, 1],
      box,
      [2.5 + (index % 10) * 0.1, 0, 0],
      quat,
    ).distance;
  }
});
console.log(
  `GJK distance: ${gjkIterations} queries in ${gjkMs.toFixed(1)} ms (${Math.round(
    gjkIterations / (gjkMs / 1000),
  ).toLocaleString("en-US")}/s, checksum=${gjkChecksum.toFixed(1)})`,
);

const epaIterations = 2_000;
let epaChecksum = 0;
const epaMs = milliseconds(() => {
  for (let index = 0; index < epaIterations; index++) {
    const result = convexPenetration(
      box,
      [0, 0, 0],
      quat,
      box,
      [1.5, 0, 0],
      [0, 0, 0, 1],
    );
    epaChecksum += result?.depth ?? 0;
  }
});
console.log(
  `EPA penetration: ${epaIterations} queries in ${epaMs.toFixed(
    1,
  )} ms (checksum=${epaChecksum.toFixed(1)})`,
);

// Continuous collision: fast projectiles against a static wall.
const continuous = new CollisionSolver({ broadPhase: "sweep-and-prune" });
continuous.add({
  id: "wall",
  shape: { type: "box", halfExtents: [0.5, extent / 2, extent / 2] },
  position: [extent / 2, 0, 0],
  isStatic: true,
});
const projectileCount = Math.min(particleCount, 2000);
for (let index = 0; index < projectileCount; index++) {
  continuous.add({
    id: `shot${index}`,
    shape: { type: "sphere", radius: 0.1 },
    position: [-(random() * 10), (random() - 0.5) * extent, (random() - 0.5) * extent],
    velocity: [50 + random() * 50, 0, 0],
  });
}
let continuousHits = 0;
const continuousMs = milliseconds(() => {
  continuousHits = continuous.continuousContacts(0.5).length;
});
console.log(
  `continuous sweep: ${projectileCount.toLocaleString("en-US")} projectiles in ${continuousMs.toFixed(
    1,
  )} ms, hits=${continuousHits.toLocaleString("en-US")}`,
);

const kineticWorld = new CollisionSolver({ broadPhase: "sweep-and-prune" });
kineticWorld.add({
  id: "wall",
  shape: { type: "box", halfExtents: [0.5, extent / 2, extent / 2] },
  position: [extent / 2, 0, 0],
  isStatic: true,
});
const kineticProjectiles = Math.min(projectileCount, 60);
for (let index = 0; index < kineticProjectiles; index++) {
  kineticWorld.add({
    id: `shot${index}`,
    shape: { type: "sphere", radius: 0.1 },
    position: [-(random() * 10), (random() - 0.5) * extent, (random() - 0.5) * extent],
    velocity: [50 + random() * 50, 0, 0],
  });
}
const kinetic = kineticWorld.createKineticSweep();
const kineticMs = milliseconds(() => {
  kinetic.advance(0.25);
  kinetic.pairs();
});
console.log(
  `kinetic sweep advance+pairs (${kineticProjectiles} projectiles): ${kineticMs.toFixed(1)} ms, events=${kinetic.processedEvents.toLocaleString("en-US")}, valid=${kinetic.validate()}`,
);

// Analytic primitive checksum in the particle cloud.
const sphere = { type: "sphere", radius: 1 } as const;
let primitiveChecksum = 0;
const primitiveMs = milliseconds(() => {
  for (let index = 0; index < 20_000; index++) {
    const point: Vec3 = [index % 5, (index >> 2) % 5, 0];
    primitiveChecksum += collideShapes(
      sphere,
      point,
      [0, 0, 0, 1],
      box,
      [point[0] + 1.4, point[1], point[2]],
      [0, 0, 0, 1],
    )?.depth ?? 0;
  }
});
console.log(
  `analytic primitives: 20,000 checks in ${primitiveMs.toFixed(1)} ms (checksum=${primitiveChecksum.toFixed(1)})`,
);
