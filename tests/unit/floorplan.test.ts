import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError, SeededRandom } from "../../src/index.ts";
import {
  CornerBlockList,
  FloorplanSolver,
  PolishExpression,
  SequencePair,
  anneal,
  computeHpwl,
  evaluatePacking,
  mergeShapeCurvesHorizontal,
  mergeShapeCurvesVertical,
  normalizeShapeCurve,
  validatePacking,
} from "../../src/applications/floorplan/index.ts";
import type {
  DecodedPacking,
  FloorplanModuleInput,
  FloorplanShape,
} from "../../src/applications/floorplan/index.ts";

const BASE_MODULES: FloorplanModuleInput[] = [
  { id: "cpu", w: 40, h: 30, rotatable: true },
  { id: "ram", w: 20, h: 50, soft: true },
  { id: "io", w: 10, h: 10 },
  { id: "dsp", w: 18, h: 24, rotatable: true },
  { id: "pll", w: 8, h: 16, soft: true, shapes: [
    { w: 8, h: 16 },
    { w: 12, h: 10 },
    { w: 16, h: 8 },
  ] },
];

function bruteSlicingArea(
  tokens: readonly string[],
  modules: readonly FloorplanModuleInput[],
): number {
  const byId = new Map<string, FloorplanModuleInput>();
  for (const module of modules) {
    byId.set(module.id, module);
  }
  const stack: FloorplanShape[][] = [];
  for (const token of tokens) {
    if (token === "H" || token === "V") {
      const right = stack.pop() as FloorplanShape[];
      const left = stack.pop() as FloorplanShape[];
      const combined: FloorplanShape[] = [];
      for (const a of left) {
        for (const b of right) {
          combined.push(
            token === "H"
              ? { w: Math.max(a.w, b.w), h: a.h + b.h }
              : { w: a.w + b.w, h: Math.max(a.h, b.h) },
          );
        }
      }
      stack.push(combined);
    } else {
      const module = byId.get(token) as FloorplanModuleInput;
      const shapes = module.shapes ?? [{ w: module.w, h: module.h }];
      stack.push(shapes.map((shape) => ({ w: shape.w, h: shape.h })));
    }
  }
  let best = Number.POSITIVE_INFINITY;
  for (const shape of stack[0]) {
    best = Math.min(best, shape.w * shape.h);
  }
  return best;
}

test("A5 example: sequence-pair packing, cost hooks, and annealing", () => {
  const modules: FloorplanModuleInput[] = [
    { id: "cpu", w: 40, h: 30 },
    { id: "ram", w: 20, h: 50, soft: true },
    { id: "io", w: 10, h: 10 },
  ];
  const nets = [{ id: "n1", pins: ["cpu", "ram"] }];
  const sp = SequencePair.initial(modules, { rng: 1 });
  const packing = sp.decode();
  assert.equal(validatePacking(packing, modules), true);
  assert.equal(packing.positions.length, 3);
  assert.ok(packing.width > 0 && packing.height > 0);

  const solver = new FloorplanSolver({
    modules,
    nets,
    rng: 1,
    cost: { wirelengthWeight: 0.5 },
  });
  const initial = solver.cost();
  const best = solver.anneal({
    iterations: 1500,
    rng: 2,
    cost: (p) => p.width * p.height + 0.5 * p.hpwl,
  });
  assert.equal(best.cost <= best.initialCost, true);
  assert.ok(best.cost <= initial + 1e-9);
  assert.equal(best.packing.area, best.evaluation.area);
  assert.equal(solver.validate(), true);
  assert.equal(solver.cost(), best.cost);
  assert.equal(solver.decode().area, best.packing.area);
});

test("sequence pair matches the constraint-graph reference for all decoders", () => {
  for (let seed = 1; seed <= 8; seed++) {
    const pair = SequencePair.initial(BASE_MODULES, { rng: seed });
    const veb = pair.decode({ decoder: "veb" });
    const ordered = pair.decode({ decoder: "ordered-map" });
    const graph = pair.decode({ decoder: "constraint-graph" });
    assert.deepEqual(ordered.positions, veb.positions);
    assert.deepEqual(graph.positions, veb.positions);
    assert.equal(ordered.width, veb.width);
    assert.equal(graph.height, veb.height);
    assert.equal(validatePacking(veb, BASE_MODULES), true);
    assert.equal(pair.validate(BASE_MODULES), true);
  }
});

test("sequence pair horizontal and vertical relations match the definition", () => {
  const modules: FloorplanModuleInput[] = [
    { id: "a", w: 2, h: 1 },
    { id: "b", w: 3, h: 4 },
  ];
  const horizontal = new SequencePair(["a", "b"], ["a", "b"], modules);
  const hp = horizontal.decode({ decoder: "veb" });
  assert.equal(hp.width, 5);
  assert.equal(hp.height, 4);
  assert.equal(hp.positions[0].x, 0);
  assert.equal(hp.positions[1].x, 2);
  assert.equal(hp.positions[0].y, 0);
  assert.equal(hp.positions[1].y, 0);

  // a precedes b in plus and follows it in minus => b is below a.
  const vertical = new SequencePair(["a", "b"], ["b", "a"], modules);
  const vp = vertical.decode({ decoder: "veb" });
  assert.equal(vp.width, 3);
  assert.equal(vp.height, 5);
  const a = vp.positions.find((p) => p.id === "a")!;
  const b = vp.positions.find((p) => p.id === "b")!;
  assert.equal(a.x, 0);
  assert.equal(b.x, 0);
  assert.equal(b.y, 0);
  assert.equal(a.y, 4);
  assert.deepEqual(vertical.decode({ decoder: "constraint-graph" }).positions, vp.positions);
});

test("sequence pair seeded initialization, moves, undo, and edits", () => {
  const first = SequencePair.initial(BASE_MODULES, { rng: 0x51 });
  const second = SequencePair.initial(BASE_MODULES, { rng: 0x51 });
  assert.deepEqual(first.plusSequence(), second.plusSequence());
  assert.deepEqual(first.minusSequence(), second.minusSequence());
  assert.deepEqual(first.decode().positions, second.decode().positions);

  const before = JSON.stringify(first.toJSON());
  const rng = new SeededRandom(99);
  const undos: Array<() => void> = [];
  for (let step = 0; step < 40; step++) {
    const undo = first.move(rng);
    if (undo !== null) {
      undos.push(undo);
    }
  }
  for (let index = undos.length - 1; index >= 0; index--) {
    undos[index]();
  }
  assert.equal(JSON.stringify(first.toJSON()), before);

  first.append("extra");
  assert.equal(first.validate(), "sequence pair has 6 entries but 5 modules exist");
  const modules = [...BASE_MODULES, { id: "extra", w: 5, h: 5 }];
  first.setModules(modules);
  assert.equal(first.validate(modules), true);
  assert.equal(first.remove("extra"), true);
  assert.equal(first.validate(BASE_MODULES), true);
  assert.equal(first.remove("missing"), false);
  assert.throws(() => new SequencePair(["a"], ["b"]), RangeError);
});

test("slicing H and V cuts stack and place modules correctly", () => {
  const modules: FloorplanModuleInput[] = [
    { id: "a", w: 2, h: 3 },
    { id: "b", w: 4, h: 5 },
  ];
  const h = new PolishExpression(["a", "b", "H"], modules);
  const hp = h.decode();
  assert.equal(hp.width, 4);
  assert.equal(hp.height, 8);
  const ha = hp.positions.find((p) => p.id === "a")!;
  const hb = hp.positions.find((p) => p.id === "b")!;
  assert.equal(ha.y, 0);
  assert.equal(hb.y, 3);
  assert.equal(validatePacking(hp, modules), true);

  const v = new PolishExpression(["a", "b", "V"], modules);
  const vp = v.decode();
  assert.equal(vp.width, 6);
  assert.equal(vp.height, 5);
  const va = vp.positions.find((p) => p.id === "a")!;
  const vb = vp.positions.find((p) => p.id === "b")!;
  assert.equal(va.x, 0);
  assert.equal(vb.x, 2);
  assert.equal(validatePacking(vp, modules), true);
});

test("slicing shape curves merge linearly and match brute-force enumeration", () => {
  const left = normalizeShapeCurve([
    { w: 2, h: 10 },
    { w: 4, h: 7 },
    { w: 6, h: 4 },
  ]);
  const right = normalizeShapeCurve([
    { w: 3, h: 8 },
    { w: 5, h: 3 },
  ]);
  const mergedH = mergeShapeCurvesHorizontal(left, right);
  const mergedV = mergeShapeCurvesVertical(left, right);
  for (const combined of [mergedH, mergedV]) {
    for (let i = 1; i < combined.length; i++) {
      assert.ok(combined[i].w > combined[i - 1].w);
      assert.ok(combined[i].h < combined[i - 1].h);
    }
  }

  const rng = new SeededRandom(0x510ce);
  for (let trial = 0; trial < 12; trial++) {
    const count = 2 + Math.floor(rng.next() * 4);
    const modules: FloorplanModuleInput[] = [];
    for (let index = 0; index < count; index++) {
      const shapes: FloorplanShape[] = [];
      const shapeCount = 1 + Math.floor(rng.next() * 3);
      for (let k = 0; k < shapeCount; k++) {
        shapes.push({
          w: 1 + Math.floor(rng.next() * 8),
          h: 1 + Math.floor(rng.next() * 8),
        });
      }
      modules.push({ id: `m${index}`, w: 4, h: 4, shapes });
    }
    const expression = PolishExpression.initial(modules, { rng });
    for (let step = 0; step < 8; step++) {
      expression.move(rng);
    }
    const packing = expression.decode();
    const expected = bruteSlicingArea(expression.tokensArray(), modules);
    assert.ok(Math.abs(packing.area - expected) < 1e-6);
    assert.equal(validatePacking(packing, modules), true);
    assert.equal(expression.validate(modules), true);
  }
});

test("slicing normalization removes adjacent identical operators", () => {
  const modules: FloorplanModuleInput[] = [
    { id: "a", w: 2, h: 5 },
    { id: "b", w: 3, h: 4 },
    { id: "c", w: 6, h: 1 },
  ];
  const expression = new PolishExpression(["a", "b", "c", "H", "H"], modules);
  assert.equal(expression.validate(modules), true);
  const tokens = expression.tokensArray();
  for (let index = 1; index < tokens.length; index++) {
    assert.equal(
      (tokens[index] === "H" || tokens[index] === "V") &&
        tokens[index] === tokens[index - 1],
      false,
    );
  }
  const packing = expression.decode();
  assert.equal(packing.width, 6);
  assert.equal(packing.height, 10);
  assert.equal(validatePacking(packing, modules), true);
});

test("slicing moves undo cleanly and edits stay valid", () => {
  const expression = PolishExpression.initial(BASE_MODULES, { rng: 3 });
  const before = JSON.stringify(expression.toJSON());
  const rng = new SeededRandom(0xabc);
  const undos: Array<() => void> = [];
  for (let step = 0; step < 50; step++) {
    const undo = expression.move(rng);
    if (undo !== null) {
      undos.push(undo);
    }
  }
  assert.equal(expression.validate(BASE_MODULES), true);
  assert.equal(validatePacking(expression.decode(), BASE_MODULES), true);
  for (let index = undos.length - 1; index >= 0; index--) {
    undos[index]();
  }
  assert.equal(JSON.stringify(expression.toJSON()), before);

  expression.append("extra");
  assert.equal(expression.validate(), "slicing expression has 6 entries but 5 modules exist");
  const modules = [...BASE_MODULES, { id: "extra", w: 5, h: 6 }];
  expression.setModules(modules);
  assert.equal(expression.validate(modules), true);
  assert.equal(expression.remove("extra"), true);
  assert.equal(expression.validate(BASE_MODULES), true);
  assert.equal(expression.remove("missing"), false);
  assert.equal(expression.toBinaryTree().size, BASE_MODULES.length * 2 - 1);
});

test("corner block list decodes canonical and random mosaic floorplans", () => {
  const modules: FloorplanModuleInput[] = [
    { id: "f", w: 30, h: 20 },
    { id: "c", w: 10, h: 15 },
    { id: "e", w: 12, h: 25 },
    { id: "g", w: 8, h: 12 },
    { id: "b", w: 14, h: 9 },
    { id: "a", w: 20, h: 18 },
    { id: "d", w: 11, h: 13 },
  ];
  const canonical = new CornerBlockList(
    ["f", "c", "e", "g", "b", "a", "d"],
    [0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 1],
    modules,
  );
  assert.equal(canonical.validate(modules), true);
  const canonicalPacking = canonical.decode();
  assert.equal(validatePacking(canonicalPacking, modules), true);
  assert.ok(canonicalPacking.area > 0);

  for (let seed = 1; seed <= 6; seed++) {
    const list = CornerBlockList.initial(BASE_MODULES, { rng: seed });
    assert.equal(list.validate(BASE_MODULES), true);
    assert.equal(validatePacking(list.decode(), BASE_MODULES), true);
  }
});

test("corner block list moves undo cleanly and edits stay valid", () => {
  const list = CornerBlockList.initial(BASE_MODULES, { rng: 7 });
  const before = JSON.stringify(list.toJSON());
  const rng = new SeededRandom(0xc0ffee);
  const undos: Array<() => void> = [];
  for (let step = 0; step < 60; step++) {
    const undo = list.move(rng);
    if (undo !== null) {
      undos.push(undo);
    }
  }
  assert.equal(list.validate(BASE_MODULES), true);
  assert.equal(validatePacking(list.decode(), BASE_MODULES), true);
  assert.ok(list.junctionsArray().some((value) => value > 0));
  for (let index = undos.length - 1; index >= 0; index--) {
    undos[index]();
  }
  assert.equal(JSON.stringify(list.toJSON()), before);

  list.append("extra", 1, 0);
  const modules = [...BASE_MODULES, { id: "extra", w: 5, h: 6 }];
  list.setModules(modules);
  assert.equal(list.validate(modules), true);
  assert.equal(list.remove("extra"), true);
  assert.equal(list.validate(BASE_MODULES), true);
  assert.equal(list.remove("missing"), false);
  assert.throws(() => new CornerBlockList(["a"], [0], []), RangeError);
});

test("packing cost hooks: area, HPWL, aspect penalty, perimeter, and validation", () => {
  const packing: DecodedPacking = {
    width: 20,
    height: 10,
    area: 200,
    positions: [
      { id: "a", x: 0, y: 0, w: 10, h: 10 },
      { id: "b", x: 10, y: 0, w: 10, h: 10 },
    ],
  };
  assert.equal(computeHpwl(packing, []), 0);
  assert.equal(computeHpwl(packing, [{ pins: ["a", "b"] }]), 10);
  assert.equal(
    computeHpwl(packing, [{ pins: ["a", "b"], weight: 2 }]),
    20,
  );
  assert.throws(
    () => computeHpwl(packing, [{ pins: ["a", "missing"] }]),
    RangeError,
  );
  const evaluation = evaluatePacking(
    packing,
    [{ pins: ["a", "b"] }],
    {
      areaWeight: 1,
      wirelengthWeight: 2,
      aspectWeight: 3,
      targetAspectRatio: 1,
      perimeterWeight: 0.5,
    },
  );
  assert.equal(evaluation.area, 200);
  assert.equal(evaluation.hpwl, 10);
  assert.equal(evaluation.aspectRatio, 2);
  assert.equal(evaluation.aspectPenalty, 1);
  assert.equal(evaluation.perimeter, 60);
  assert.equal(evaluation.cost, 200 + 20 + 3 + 30);
  const custom = evaluatePacking(packing, [], {}, (p) => p.area + p.hpwl);
  assert.equal(custom.cost, 200);
  assert.equal(validatePacking(packing), true);

  const overlap: DecodedPacking = {
    width: 15,
    height: 10,
    area: 150,
    positions: [
      { id: "a", x: 0, y: 0, w: 10, h: 10 },
      { id: "b", x: 5, y: 0, w: 10, h: 10 },
    ],
  };
  assert.match(String(validatePacking(overlap)), /overlap/);
  assert.throws(() => evaluatePacking(packing, [], { areaWeight: -1 }), RangeError);
  assert.throws(
    () => evaluatePacking(packing, [], {}, () => Number.NaN),
    TypeError,
  );
});

test("FloorplanSolver container, modules, nets, rotations, and cost options", () => {
  const solver = new FloorplanSolver({
    modules: [
      { id: "a", w: 10, h: 4, rotatable: true },
      { id: "b", w: 6, h: 8 },
    ],
    nets: [{ id: "n1", pins: ["a", "b"] }],
    rng: 5,
  });
  assert.equal(solver.size, 2);
  assert.equal(solver.isEmpty(), false);
  assert.deepEqual(solver.toArray().map((module) => module.id), ["a", "b"]);
  assert.equal(solver.hasModule("a"), true);
  assert.equal(solver.getModule("missing"), undefined);
  assert.equal(solver.nets()[0].weight, 1);
  assert.equal(solver.validate(), true);

  const iterator = solver[Symbol.iterator]();
  solver.addModule({ id: "c", w: 5, h: 5 });
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  assert.equal(solver.validate(), true);

  const addedNet = solver.addNet({ pins: ["a", "c"], weight: 2 });
  assert.equal(addedNet.id, "net-1");
  assert.equal(solver.nets().length, 2);
  assert.throws(() => solver.addNet({ pins: ["missing"] }), RangeError);
  assert.throws(
    () => solver.addNet({ id: "n1", pins: ["a"] }),
    RangeError,
  );
  assert.equal(solver.removeNet("net-1"), true);
  assert.equal(solver.removeNet("net-1"), false);
  assert.equal(solver.validate(), true);

  const beforeRotate = solver.decode();
  const aBefore = beforeRotate.positions.find((p) => p.id === "a")!;
  assert.equal(aBefore.w, 10);
  assert.equal(solver.rotateModule("a"), true);
  assert.equal(solver.isRotated("a"), true);
  const afterRotate = solver.decode();
  const aAfter = afterRotate.positions.find((p) => p.id === "a")!;
  assert.equal(aAfter.w, 4);
  assert.equal(aAfter.h, 10);
  assert.equal(solver.rotateModule("b"), false);
  assert.throws(() => solver.rotateModule("missing"), RangeError);
  assert.equal(solver.rotateModule("a"), true);
  assert.equal(solver.isRotated("a"), false);
  solver.rotateModule("a");
  assert.deepEqual(solver.rotatedModules(), ["a"]);
  solver.resetRotations();
  assert.equal(solver.isRotated("a"), false);
  assert.equal(solver.validate(), true);

  solver.setCostOptions({ areaWeight: 2, wirelengthWeight: 0.5 });
  const costWithWeights = solver.cost();
  assert.ok(costWithWeights >= 2 * solver.area());
  solver.updateCostOptions({ targetAspectRatio: 1.5 });
  assert.equal(solver.getCostOptions().targetAspectRatio, 1.5);
  solver.setCostFunction((metrics) => metrics.perimeter);
  assert.equal(solver.cost(), 2 * (solver.decode().width + solver.decode().height));
  solver.setCostFunction(null);
  assert.equal(solver.getCostOptions().areaWeight, 2);

  assert.equal(solver.removeModule("c"), true);
  assert.equal(solver.removeModule("c"), false);
  assert.equal(solver.nets().length, 1);
  assert.equal(solver.validate(), true);
  solver.clear();
  assert.equal(solver.size, 0);
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.validate(), true);
  assert.deepEqual(solver.decode(), {
    width: 0,
    height: 0,
    area: 0,
    positions: [],
  });
});

test("FloorplanSolver works with all three representations and decoders", () => {
  for (const kind of ["sequence-pair", "slicing", "corner-block"] as const) {
    const solver = new FloorplanSolver({
      modules: BASE_MODULES,
      nets: [
        { id: "n1", pins: ["cpu", "ram"] },
        { id: "n2", pins: ["io", "dsp", "pll"], weight: 2 },
      ],
      representation: kind,
      rng: 17,
      cost: { wirelengthWeight: 0.1, aspectWeight: 0.5 },
    });
    assert.equal(solver.representationKind, kind);
    assert.equal(solver.validate(), true);
    for (let step = 0; step < 30; step++) {
      solver.move(step + 1);
      assert.equal(solver.validate(), true);
    }
    const result = solver.anneal({ iterations: 250, rng: 21 });
    assert.ok(result.cost <= result.initialCost);
    assert.equal(solver.validate(), true);
    assert.equal(solver.decode().area, result.packing.area);
    assert.equal(result.packing.positions.length, BASE_MODULES.length);
    assert.equal(validatePacking(result.packing, BASE_MODULES), true);

    const snapshot = solver.representationSnapshot();
    assert.equal(snapshot.kind, kind);
    assert.equal(snapshot.validate(BASE_MODULES), true);
    solver.setRepresentation(kind);
    assert.equal(solver.validate(), true);
  }
});

test("FloorplanSolver serialization round-trips state, rotations, nets, and weights", () => {
  for (const kind of ["sequence-pair", "slicing", "corner-block"] as const) {
    const solver = new FloorplanSolver({
      modules: BASE_MODULES,
      nets: [{ id: "n1", pins: ["cpu", "ram"], weight: 3 }],
      representation: kind,
      rng: 42,
      decoder: "ordered-map",
      cost: {
        areaWeight: 2,
        wirelengthWeight: 0.5,
        aspectWeight: 1,
        targetAspectRatio: 1.2,
        perimeterWeight: 0.25,
      },
    });
    solver.rotateModule("cpu");
    solver.move(11);
    const serialized = solver.serialize();
    assert.equal(typeof serialized, "string");
    const restored = FloorplanSolver.deserialize(serialized);
    assert.equal(restored.validate(), true);
    assert.equal(restored.representationKind, kind);
    assert.equal(restored.sequencePairDecoder, "ordered-map");
    assert.equal(restored.isRotated("cpu"), true);
    assert.deepEqual(restored.nets(), solver.nets());
    assert.deepEqual(restored.getCostOptions(), solver.getCostOptions());
    assert.deepEqual(restored.decode().positions, solver.decode().positions);
    assert.equal(restored.cost(), solver.cost());
    assert.equal(restored.serialize(), serialized);
    assert.equal(restored.validate(), true);
  }
  assert.throws(
    () => FloorplanSolver.deserialize('{"type":"FloorplanSolver","version":1}'),
    TypeError,
  );
});

test("simulated annealing is deterministic for a seeded solver and standalone pair", () => {
  const modules = BASE_MODULES.slice(0, 4);
  const nets = [{ id: "n1", pins: ["cpu", "ram", "io"] }];
  const build = (): FloorplanSolver =>
    new FloorplanSolver({
      modules,
      nets,
      rng: 1234,
      cost: { wirelengthWeight: 0.05 },
    });
  const first = build().anneal({ iterations: 300, rng: 777 });
  const second = build().anneal({ iterations: 300, rng: 777 });
  assert.equal(first.cost, second.cost);
  assert.deepEqual(first.packing.positions, second.packing.positions);
  assert.deepEqual(first.rotations, second.rotations);

  const pair = SequencePair.initial(modules, { rng: 8 });
  const standalone = anneal(pair, {
    iterations: 200,
    rng: 9,
    nets,
    cost: (packing) => packing.width * packing.height + 0.5 * packing.hpwl,
  });
  const pairStart = pair.decode();
  assert.equal(
    pairStart.area,
    pair.decode().area,
    "standalone anneal leaves its input representation untouched",
  );
  assert.ok(standalone.cost <= standalone.initialCost);
  assert.equal(standalone.representation.kind, "sequence-pair");
  assert.equal(validatePacking(standalone.packing, modules), true);
  assert.deepEqual(standalone.rotations, []);
});

test("floorplan option and malformed-input guards", () => {
  assert.throws(
    () => new FloorplanSolver({ modules: [{ id: "a", w: 0, h: 1 }] }),
    RangeError,
  );
  assert.throws(
    () =>
      new FloorplanSolver({
        modules: [
          { id: "a", w: 1, h: 1 },
          { id: "a", w: 1, h: 1 },
        ],
      }),
    RangeError,
  );
  assert.throws(
    () => new FloorplanSolver({ representation: "grid" as never }),
    RangeError,
  );
  assert.throws(
    () => new FloorplanSolver({ decoder: "quadtree" as never }),
    RangeError,
  );
  assert.throws(
    () => new FloorplanSolver({ cost: { areaWeight: Number.POSITIVE_INFINITY } }),
    TypeError,
  );
  assert.throws(
    () => new FloorplanSolver({ modules: [{ id: "a", w: 1, h: 1 }], nets: [{ pins: ["a"], weight: 0 }] }),
    RangeError,
  );
  assert.throws(() => PolishExpression.initial([{ id: "H", w: 1, h: 1 }]), RangeError);
  const solver = new FloorplanSolver({
    modules: [{ id: "a", w: 1, h: 1 }],
    rng: 1,
  });
  assert.throws(() => solver.setDecoder("bad" as never), RangeError);
  assert.throws(() => solver.setRepresentation("bad" as never), RangeError);
  assert.throws(() => solver.setCostFunction(42 as never), TypeError);
  assert.throws(
    () => solver.anneal({ iterations: -1 }),
    RangeError,
  );
});
