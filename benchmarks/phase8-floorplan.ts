import {
  CornerBlockList,
  FloorplanSolver,
  PolishExpression,
  SequencePair,
  validatePacking,
} from "../src/applications/floorplan/index.ts";
import type {
  FloorplanModuleInput,
  FloorplanNetInput,
} from "../src/applications/floorplan/index.ts";
import { SeededRandom } from "../src/core/index.ts";

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const moduleCount = Number(process.argv[2] ?? 49);
const iterations = Number(process.argv[3] ?? 5000);
const random = new SeededRandom(0x0a50);

const modules: FloorplanModuleInput[] = [];
for (let index = 0; index < moduleCount; index++) {
  const w = 5 + Math.floor(random.next() * 25);
  const h = 5 + Math.floor(random.next() * 25);
  modules.push({
    id: `m${index}`,
    w,
    h,
    soft: random.next() < 0.25,
    rotatable: random.next() < 0.5,
  });
}

const nets: FloorplanNetInput[] = [];
for (let index = 0; index < moduleCount * 2; index++) {
  const pinCount = 2 + Math.floor(random.next() * 3);
  const pins: string[] = [];
  while (pins.length < pinCount) {
    const pin = modules[Math.floor(random.next() * moduleCount)].id;
    if (!pins.includes(pin)) {
      pins.push(pin);
    }
  }
  nets.push({ id: `n${index}`, pins });
}

console.log(
  `Floorplan benchmark: ${moduleCount} modules, ${nets.length} nets, ${iterations} annealing iterations`,
);

const pair = SequencePair.initial(modules, { rng: 7 });
for (const decoder of ["veb", "ordered-map", "constraint-graph"] as const) {
  const starts = 25;
  let checksum = 0;
  const elapsed = milliseconds(() => {
    for (let index = 0; index < starts; index++) {
      const packing = pair.decode({ decoder });
      checksum += packing.area;
    }
  });
  const packing = pair.decode({ decoder });
  console.log(
    `sequence-pair decode [${decoder}]: ${(elapsed / starts).toFixed(
      3,
    )} ms/decode, area=${packing.area.toFixed(1)}, valid=${validatePacking(
      packing,
      modules,
    ) === true}, checksum=${checksum.toFixed(0)}`,
  );
}

const slicing = PolishExpression.initial(modules, { rng: 7 });
const slicingMs = milliseconds(() => {
  for (let index = 0; index < 50; index++) {
    slicing.decode();
  }
});
console.log(
  `slicing decode: ${(slicingMs / 50).toFixed(3)} ms/decode, area=${slicing
    .decode()
    .area.toFixed(1)}`,
);

const cbl = CornerBlockList.initial(modules, { rng: 7 });
const cblMs = milliseconds(() => {
  for (let index = 0; index < 50; index++) {
    cbl.decode();
  }
});
console.log(
  `corner-block decode: ${(cblMs / 50).toFixed(3)} ms/decode, area=${cbl
    .decode()
    .area.toFixed(1)}`,
);

for (const kind of ["sequence-pair", "slicing", "corner-block"] as const) {
  const solver = new FloorplanSolver({
    modules,
    nets,
    representation: kind,
    rng: 7,
    decoder: "veb",
    cost: { areaWeight: 1, wirelengthWeight: 0.5 },
  });
  const annealMs = milliseconds(() => {
    solver.anneal({ iterations, rng: 11 });
  });
  const evaluation = solver.evaluate();
  const valid = solver.validate();
  console.log(
    `${kind} anneal: ${annealMs.toFixed(
      1,
    )} ms, ${Math.round(iterations / (annealMs / 1000)).toLocaleString(
      "en-US",
    )} it/s, area=${evaluation.area.toFixed(
      1,
    )}, hpwl=${evaluation.hpwl.toFixed(1)}, cost=${evaluation.cost.toFixed(
      1,
    )}, valid=${valid === true}`,
  );
}
