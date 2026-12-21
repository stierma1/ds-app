import {
  EditableMesh,
  GraphicsSolver,
  RayTracer,
  Scene,
  boxMesh,
} from "../src/applications/graphics/index.ts";
import type {
  Camera,
  Ray,
  SceneNode,
  Vec3,
} from "../src/applications/graphics/index.ts";
import { SeededRandom } from "../src/core/index.ts";

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const boxCount = Number(process.argv[2] ?? 300);
const rayCount = Number(process.argv[3] ?? 3000);
const random = new SeededRandom(0x0a60);

const scene = new Scene();
scene.addMaterial({ id: "stone", pipeline: 1 });
scene.addMaterial({ id: "metal", pipeline: 2 });
const mesh = boxMesh({ id: "unit-box", size: 1, materialId: "stone" });
const root = scene.addMesh(mesh, { id: "box-0" });
const instances: SceneNode[] = [root];
for (let index = 1; index < boxCount; index++) {
  const node = scene.instance(root, {
    id: `box-${index}`,
    transform: {
      translate: [
        (random.next() - 0.5) * 60,
        (random.next() - 0.5) * 30,
        (random.next() - 0.5) * 60,
      ],
      rotate: [
        random.next() * Math.PI,
        random.next() * Math.PI,
        random.next() * Math.PI,
      ],
    },
    materialId: random.next() < 0.5 ? "stone" : "metal",
  });
  instances.push(node);
}

const camera: Camera = {
  position: [45, 25, 45],
  target: [0, 0, 0],
  fovY: Math.PI / 2.5,
  aspect: 16 / 9,
  near: 0.1,
  far: 250,
};

let triangles = 0;
const extractFirst = milliseconds(() => {
  triangles = scene.worldTriangles().length;
});
const extractCached = milliseconds(() => {
  scene.worldTriangles();
});
let culled = 0;
const cullMs = milliseconds(() => {
  culled = scene.cull(camera).length;
});
const orderMs = milliseconds(() => {
  scene.renderOrder(camera, { order: "material" });
});
console.log(
  `Scene: ${boxCount} instances, ${triangles} world triangles; extract=${extractFirst.toFixed(
    2,
  )} ms, cached=${extractCached.toFixed(2)} ms, cull(${culled})=${cullMs.toFixed(
    2,
  )} ms, order=${orderMs.toFixed(2)} ms, valid=${scene.validate() === true}`,
);

const tracers = [
  new RayTracer(scene, { accelerator: "bvh", build: "sah" }),
  new RayTracer(scene, { accelerator: "kd", kdLeafSize: 4 }),
];
const buildTimes = tracers.map((tracer) => {
  const elapsed = milliseconds(() => tracer.rebuild());
  return { accelerator: tracer.accelerator, elapsed };
});
const buildBrute = milliseconds(() => new RayTracer(scene, { accelerator: "brute" }));
console.log(
  `Ray tracer builds: ${buildTimes
    .map((entry) => `${entry.accelerator}=${entry.elapsed.toFixed(2)} ms`)
    .join(", ")}, brute=${buildBrute.toFixed(2)} ms`,
);

const rays: Ray[] = [];
for (let index = 0; index < rayCount; index++) {
  const origin: Vec3 = [
    camera.position[0] + (random.next() - 0.5) * 20,
    camera.position[1] + (random.next() - 0.5) * 20,
    camera.position[2] + (random.next() - 0.5) * 20,
  ];
  const target: Vec3 = [
    (random.next() - 0.5) * 40,
    (random.next() - 0.5) * 20,
    (random.next() - 0.5) * 40,
  ];
  rays.push({
    origin,
    direction: [
      target[0] - origin[0],
      target[1] - origin[1],
      target[2] - origin[2],
    ],
  });
}

for (const tracer of tracers) {
  let hits = 0;
  const elapsed = milliseconds(() => {
    for (const ray of rays) {
      if (tracer.trace(ray) !== undefined) hits++;
    }
  });
  const shadows = milliseconds(() => {
    for (const ray of rays) {
      tracer.occluded(ray);
    }
  });
  console.log(
    `${tracer.accelerator}: ${Math.round(rayCount / (elapsed / 1000)).toLocaleString(
      "en-US",
    )} primary rays/s (${hits} hits), ${Math.round(
      rayCount / (shadows / 1000),
    ).toLocaleString("en-US")} shadow rays/s, valid=${tracer.validate() === true}`,
  );
}
const bruteRays = rays.slice(0, Math.min(300, rayCount));
const bruteTracer = new RayTracer(scene, { accelerator: "brute" });
const bruteMs = milliseconds(() => {
  for (const ray of bruteRays) bruteTracer.trace(ray);
});
console.log(
  `brute: ${Math.round(bruteRays.length / (bruteMs / 1000)).toLocaleString(
    "en-US",
  )} rays/s`,
);

const animated = instances[1] as SceneNode;
const refitMs = milliseconds(() => {
  for (let step = 0; step < 20; step++) {
    scene.setTransform(animated, { translate: [step, step * 0.5, 0] });
    tracers[0]?.refit();
  }
});
console.log(
  `BVH refit: ${(refitMs / 20).toFixed(3)} ms/frame for ${triangles} triangles`,
);

const solver = new GraphicsSolver({ accelerator: "bvh", build: "sah", scene });
const bspBuild = milliseconds(() => {
  solver.buildBSP();
});
let ordered = 0;
const bspOrder = milliseconds(() => {
  ordered = solver.visibility(camera.position, "back-to-front").length;
});
console.log(
  `BSP: build=${bspBuild.toFixed(2)} ms, order(${ordered})=${bspOrder.toFixed(
    3,
  )} ms, valid=${solver.validate() === true}`,
);

const particleCount = 2000;
for (let index = 0; index < particleCount; index++) {
  solver.addParticle({
    position: [
      (random.next() - 0.5) * 20,
      (random.next() - 0.5) * 20,
      (random.next() - 0.5) * 20,
    ],
    velocity: [random.next() - 0.5, random.next() - 0.5, random.next() - 0.5],
  });
}
const particleBuild = milliseconds(() => {
  solver.particles.rebuild();
});
const particleQueries = 2000;
let neighborTotal = 0;
const particleQuery = milliseconds(() => {
  for (let index = 0; index < particleQueries; index++) {
    neighborTotal += solver
      .particlesWithin(
        [
          (random.next() - 0.5) * 20,
          (random.next() - 0.5) * 20,
          (random.next() - 0.5) * 20,
        ],
        1,
      )
      .length;
  }
});
const particleStep = milliseconds(() => {
  solver.stepParticles(1 / 60);
});
console.log(
  `Particles: ${particleCount} particles; rebuild=${particleBuild.toFixed(
    2,
  )} ms, ${particleQueries} queries=${particleQuery.toFixed(
    2,
  )} ms (${neighborTotal} neighbors), step=${particleStep.toFixed(2)} ms`,
);

const gridSize = 32;
const vertices: Vec3[] = [];
for (let y = 0; y < gridSize; y++) {
  for (let x = 0; x < gridSize; x++) {
    vertices.push([x, y, Math.sin(x * 0.2) * Math.cos(y * 0.2)]);
  }
}
const gridTriangles: [number, number, number][] = [];
for (let y = 0; y < gridSize - 1; y++) {
  for (let x = 0; x < gridSize - 1; x++) {
    const a = y * gridSize + x;
    const b = a + 1;
    const c = a + gridSize;
    const d = c + 1;
    gridTriangles.push([a, b, d], [a, d, c]);
  }
}
const grid = new EditableMesh({ vertices, triangles: gridTriangles });
const subdivideMs = milliseconds(() => {
  grid.loopSubdivide();
});
let decimatedTriangles = 0;
const decimateMs = milliseconds(() => {
  const result = grid.decimate({ targetTriangles: Math.floor(gridTriangles.length / 2) });
  decimatedTriangles = result.mesh.triangleCount;
});
console.log(
  `Mesh: ${grid.vertexCount} vertices, ${grid.triangleCount} triangles; subdivide=${subdivideMs.toFixed(
    2,
  )} ms, decimate->${decimatedTriangles}=${decimateMs.toFixed(2)} ms`,
);
