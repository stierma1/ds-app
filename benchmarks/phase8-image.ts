import {
  BinaryImage,
  ImageSolver,
  reassembleImageTiles,
  splitImageIntoTiles,
  tileRaster,
} from "../src/applications/image/index.ts";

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

function makeImage(size: number, random: () => number): BinaryImage {
  const bits = new Uint8Array(size * size);
  const shapes = Math.max(8, Math.round(size / 8));
  for (let index = 0; index < shapes; index++) {
    const kind = index % 3;
    const x = Math.floor(random() * size);
    const y = Math.floor(random() * size);
    if (kind === 0) {
      const w = Math.floor(4 + random() * (size / 6));
      const h = Math.floor(4 + random() * (size / 6));
      for (let py = Math.max(0, y); py < Math.min(size, y + h); py++) {
        const row = py * size;
        for (let px = Math.max(0, x); px < Math.min(size, x + w); px++) {
          bits[row + px] = 1;
        }
      }
    } else if (kind === 1) {
      const radius = 3 + random() * (size / 12);
      const r2 = radius * radius;
      const minY = Math.max(0, Math.floor(y - radius));
      const maxY = Math.min(size - 1, Math.ceil(y + radius));
      const minX = Math.max(0, Math.floor(x - radius));
      const maxX = Math.min(size - 1, Math.ceil(x + radius));
      for (let py = minY; py <= maxY; py++) {
        for (let px = minX; px <= maxX; px++) {
          const dx = px - x;
          const dy = py - y;
          if (dx * dx + dy * dy <= r2) {
            bits[py * size + px] = 1;
          }
        }
      }
    } else {
      const length = Math.floor(8 + random() * (size / 4));
      const horizontal = random() < 0.5;
      for (let step = 0; step < length; step++) {
        const px = horizontal ? x + step : x;
        const py = horizontal ? y : y + step;
        if (px < size && py < size) {
          bits[py * size + px] = 1;
        }
      }
    }
  }
  return new BinaryImage(size, size, bits);
}

const size = Number(process.argv[2] ?? 1024);
const random = seeded(0x0a11);
console.log(`Image benchmark: ${size}×${size} synthetic shapes`);

const image = makeImage(size, random);
console.log(
  `image: ${image.count().toLocaleString("en-US")} set pixels of ${(size * size).toLocaleString("en-US")}`,
);

const quadtreeMs = milliseconds(() => {
  const tree = image.toQuadtree();
  console.log(
    `region quadtree: ${tree.nodeCount.toLocaleString("en-US")} nodes, ${tree.leafCount.toLocaleString("en-US")} leaves, depth=${tree.depth}, valid=${tree.validate()}`,
  );
});
console.log(`quadtree build: ${quadtreeMs.toFixed(1)} ms`);

const treeA = image.toQuadtree();
const shifted = image.translate(Math.floor(size / 17), Math.floor(size / 23));
const treeB = shifted.toQuadtree();
const booleanMs = milliseconds(() => {
  const union = treeA.union(treeB);
  const intersection = treeA.intersection(treeB);
  const xor = treeA.xor(treeB);
  const merged = union.toBinaryImage();
  console.log(
    `quadtree boolean: union=${union.nodeCount.toLocaleString("en-US")} nodes, intersection=${intersection.nodeCount.toLocaleString("en-US")} nodes, xor=${xor.nodeCount.toLocaleString("en-US")} nodes, result valid=${merged.validate()}`,
  );
});
console.log(`quadtree boolean ops: ${booleanMs.toFixed(1)} ms`);

const linearMs = milliseconds(() => {
  const linear = image.toLinearQuadtree();
  let checksum = 0;
  for (let index = 0; index < 10_000; index++) {
    checksum += linear.get(index % size, (index * 7) % size) as number;
  }
  console.log(
    `linear quadtree: ${linear.leafCount.toLocaleString("en-US")} black leaves, checksum=${checksum}, valid=${linear.validate()}`,
  );
});
console.log(`linear quadtree build + queries: ${linearMs.toFixed(1)} ms`);

const rleMs = milliseconds(() => {
  const rle = image.toRunLength();
  const moments = rle.moments();
  console.log(
    `run-length: ${rle.runCount.toLocaleString("en-US")} runs, area=${moments.area.toLocaleString("en-US")}, valid=${rle.validate()}`,
  );
});
console.log(`run-length encode + moments: ${rleMs.toFixed(1)} ms`);

for (const connectivity of [4, 8] as const) {
  const componentsMs = milliseconds(() => {
    const labels = image.connectedComponents({ connectivity });
    console.log(
      `components (${connectivity}-conn): ${labels.count.toLocaleString("en-US")} regions, valid=${labels.validate()}`,
    );
  });
  console.log(`connected components (${connectivity}): ${componentsMs.toFixed(1)} ms`);
}

const runLabelMs = milliseconds(() => {
  const labels = image.toRunLength().connectedComponents({ connectivity: 8 });
  console.log(
    `run-length components (8-conn): ${labels.count.toLocaleString("en-US")} regions`,
  );
});
console.log(`run-length connected components: ${runLabelMs.toFixed(1)} ms`);

const distanceMs = milliseconds(() => {
  const distances = image.distanceTransformFlat();
  console.log(
    `euclidean distance transform: ${distances.length.toLocaleString("en-US")} cells, max=${Math.max(...distances.subarray(0, 4096)).toFixed(2)}`,
  );
});
console.log(`euclidean distance transform: ${distanceMs.toFixed(1)} ms`);

const floodMs = milliseconds(() => {
  const report = image.floodFillReport(0, 0, { value: 1, connectivity: 4 });
  console.log(
    `flood fill: filled=${report.filled.toLocaleString("en-US")} pixels in ${report.spans.toLocaleString("en-US")} spans`,
  );
});
console.log(`scanline flood fill: ${floodMs.toFixed(1)} ms`);

for (const kernel of [3, 5] as const) {
  const morphologyMs = milliseconds(() => {
    const eroded = image.erode({ w: kernel, h: kernel });
    const dilated = image.dilate({ w: kernel, h: kernel });
    console.log(
      `${kernel}×${kernel} morphology: eroded=${eroded.count().toLocaleString("en-US")}, dilated=${dilated.count().toLocaleString("en-US")}`,
    );
  });
  console.log(`bitset erode + dilate (${kernel}×${kernel}): ${morphologyMs.toFixed(1)} ms`);
}

const tileSize = 128;
for (const order of ["row-major", "morton", "hilbert"] as const) {
  const tileMs = milliseconds(() => {
    const specs = tileRaster(size, size, { order, tileSize });
    console.log(`${order} tiles: ${specs.length.toLocaleString("en-US")} tiles`);
  });
  console.log(`tile ordering (${order}): ${tileMs.toFixed(2)} ms`);
}
const splitMs = milliseconds(() => {
  const tiles = splitImageIntoTiles(image, { order: "hilbert", tileSize });
  const restored = reassembleImageTiles(tiles, size, size);
  console.log(`tile split + reassemble: ${tiles.length} tiles, equal=${restored.equals(image)}`);
});
console.log(`tile slicing: ${splitMs.toFixed(1)} ms`);

const solver = new ImageSolver({ tileSize, tileOrder: "hilbert" });
solver.add("a", image);
solver.add("b", shifted);
const solverMs = milliseconds(() => {
  const union = solver.union("a", "b");
  const labels = solver.connectedComponents("a");
  const tiles = solver.tileImages("a");
  console.log(
    `solver: union valid=${union.validate()}, regions=${labels.count.toLocaleString("en-US")}, tile images=${tiles.length}, valid=${solver.validate()}`,
  );
});
console.log(`solver cached pipeline: ${solverMs.toFixed(1)} ms`);
