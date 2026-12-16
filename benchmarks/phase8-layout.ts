import {
  LayoutSolver,
  findClosePairs,
} from "../src/applications/layout/index.ts";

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

const rectangleCount = Number(process.argv[2] ?? 5000);
const random = seeded(0x0a40);
const cells = Math.ceil(Math.sqrt(rectangleCount));
const gridSize = cells * 10;
const bounds = { x0: -1, y0: -1, x1: gridSize + 1, y1: gridSize + 1 };
const solver = new LayoutSolver({ bounds, layers: ["metal1", "metal2"] });

interface SyntheticRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const inputs: SyntheticRect[] = [];
for (let index = 0; index < rectangleCount; index++) {
  const col = index % cells;
  const row = Math.floor(index / cells);
  inputs.push({
    x: col * 10 + 1 + Math.floor(random() * 3),
    y: row * 10 + 1 + Math.floor(random() * 3),
    w: 2 + Math.floor(random() * 3),
    h: 2 + Math.floor(random() * 3),
  });
}

console.log(
  `Layout benchmark: ${rectangleCount} rectangles on a ${cells}x${cells} grid (${gridSize}x${gridSize})`,
);

let handles: ReturnType<LayoutSolver["insert"]>[] = [];
const insertMs = milliseconds(() => {
  handles = inputs.map((rect) => solver.insert(rect, { layer: "metal1" }));
});
console.log(
  `corner-stitch insert: ${insertMs.toFixed(1)} ms (${Math.round(
    rectangleCount / (insertMs / 1000),
  ).toLocaleString("en-US")} rect/s), tiles=${solver.plane("metal1")?.tileCount}`,
);

const locateQueries = 50_000;
let checksum = 0;
const locateMs = milliseconds(() => {
  for (let query = 0; query < locateQueries; query++) {
    const x = random() * gridSize;
    const y = random() * gridSize;
    const tile = solver.locate(x, y, "metal1");
    if (tile !== undefined && tile.solid) {
      checksum++;
    }
  }
});
console.log(
  `point locate: ${locateQueries.toLocaleString("en-US")} queries in ${locateMs.toFixed(
    1,
  )} ms (${Math.round(locateQueries / (locateMs / 1000)).toLocaleString("en-US")}/s, hits=${checksum})`,
);

const neighborCount = Math.min(rectangleCount, 2000);
const neighborMs = milliseconds(() => {
  for (let index = 0; index < neighborCount; index++) {
    solver.neighbors(handles[index]!, "right");
  }
});
console.log(`neighbor queries: ${neighborCount} in ${neighborMs.toFixed(1)} ms`);

const windowQueries = 2000;
let windowTiles = 0;
const interactiveWindowMs = milliseconds(() => {
  for (let query = 0; query < windowQueries; query++) {
    const x = random() * gridSize;
    const y = random() * gridSize;
    windowTiles += solver.window({ x, y, w: 25, h: 25 }, "metal1").length;
  }
});
console.log(
  `interactive window: ${windowQueries} queries in ${interactiveWindowMs.toFixed(
    1,
  )} ms (total tiles=${windowTiles.toLocaleString("en-US")})`,
);

let staticIndex: ReturnType<LayoutSolver["staticIndex"]> | undefined;
const staticBuildMs = milliseconds(() => {
  staticIndex = solver.staticIndex("metal1");
});
console.log(
  `STR index build: ${staticBuildMs.toFixed(1)} ms, height=${staticIndex!.height}, valid=${staticIndex!.validate()}`,
);

let staticRects = 0;
const staticWindowMs = milliseconds(() => {
  for (let query = 0; query < windowQueries; query++) {
    const x = random() * gridSize;
    const y = random() * gridSize;
    staticRects += solver.staticWindow({ x, y, w: 25, h: 25 }, "metal1").length;
  }
});
console.log(
  `static window: ${windowQueries} queries in ${staticWindowMs.toFixed(1)} ms (total rects=${staticRects.toLocaleString("en-US")})`,
);

const rects = solver.plane("metal1")!.toArray();
let spacingPairs = 0;
const spacingMs = milliseconds(() => {
  spacingPairs = findClosePairs(rects, { spacing: 0.5 }).length;
});
console.log(
  `interval-tree spacing sweep: ${spacingMs.toFixed(1)} ms, pairs=${spacingPairs}`,
);

// Half of the rectangles on a second layer, shifted slightly so cross-layer spacing finds pairs.
const secondMs = milliseconds(() => {
  for (let index = 0; index < Math.floor(rectangleCount / 2); index++) {
    const rect = inputs[index]!;
    solver.insert(
      { x: rect.x + 0.5, y: rect.y + 0.5, w: rect.w, h: rect.h },
      { layer: "metal2" },
    );
  }
});
console.log(`second layer insert: ${secondMs.toFixed(1)} ms`);

const crossQueries = 100;
let crossPairs = 0;
const crossMs = milliseconds(() => {
  for (let query = 0; query < crossQueries; query++) {
    crossPairs += solver.checkSpacingBetween("metal1", "metal2", 1).length;
  }
});
console.log(
  `cross-layer spacing: ${crossQueries} sweeps in ${crossMs.toFixed(
    1,
  )} ms (${crossPairs / crossQueries} pairs/sweep)`,
);

const editCount = Math.min(2000, rectangleCount);
const removeMs = milliseconds(() => {
  for (let index = 0; index < editCount; index++) {
    solver.remove(handles[index]!);
  }
});
const reinsertMs = milliseconds(() => {
  for (let index = 0; index < editCount; index++) {
    handles[index] = solver.insert(inputs[index]!, { layer: "metal1" });
  }
});
console.log(
  `edits: ${editCount} deletes in ${removeMs.toFixed(1)} ms (${Math.round(
    editCount / (removeMs / 1000),
  ).toLocaleString("en-US")}/s), ${editCount} reinserts in ${reinsertMs.toFixed(
    1,
  )} ms (${Math.round(editCount / (reinsertMs / 1000)).toLocaleString("en-US")}/s)`,
);

const validateMs = milliseconds(() => {
  if (solver.validate() !== true) {
    throw new Error("layout validation failed");
  }
});
console.log(`validate: ${validateMs.toFixed(1)} ms, total rectangles=${solver.size}`);
