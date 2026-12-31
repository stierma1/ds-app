import test from "node:test";
import assert from "node:assert/strict";
import {
  DenseVoxelGrid,
  PinholeCamera,
  TSDFVolume,
  TriangleMesh,
  VoxelBlockHash,
  traverseVoxels,
} from "../../src/reconstruction/index.ts";
import { Raster } from "../../src/vision/raster.ts";
import { SE3 } from "../../src/vision/se3.ts";
import { SO3 } from "../../src/vision/so3.ts";

function planeDepth(
  width: number,
  height: number,
  camera: PinholeCamera,
  pose: SE3,
  zPlane: number,
): Raster {
  const data = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const ray = camera.ray(x, y);
      const world = pose.rotation.apply(ray);
      const origin = pose.translation;
      if (Math.abs(world[2]) < 1e-12) {
        continue;
      }
      const t = (zPlane - origin[2]) / world[2];
      const depth = t * ray[2];
      if (t > 0 && depth > 0) {
        data[y * width + x] = depth;
      }
    }
  }
  return Raster.from(width, height, data, { type: "float32" });
}

test("DenseVoxelGrid indexing, sampling, coordinate maps, validation, and serialization", () => {
  const grid = new DenseVoxelGrid({
    dimensions: [3, 4, 2],
    voxelSize: 0.5,
    origin: [1, 2, 3],
    channels: { density: "float32", label: "uint8" },
    fill: { label: 7 },
  });
  assert.deepEqual(grid.dimensions, [3, 4, 2]);
  assert.equal(grid.index(2, 1, 1), (1 * 4 + 1) * 3 + 2);
  assert.equal(grid.get("label", 0, 0, 0), 7);
  grid.set("density", 1, 2, 1, 4.25);
  assert.equal(grid.get("density", 1, 2, 1), 4.25);
  grid.set("density", 0, 0, 0, 1);
  grid.set("density", 1, 0, 0, 3);
  grid.set("density", 0, 1, 0, 5);
  grid.set("density", 1, 1, 0, 7);
  grid.set("density", 0, 0, 1, 9);
  grid.set("density", 1, 0, 1, 11);
  grid.set("density", 0, 1, 1, 13);
  grid.set("density", 1, 1, 1, 15);
  assert.ok(Math.abs(grid.sample("density", [1.25, 2.25, 3.25])! - 8) < 1e-9);
  assert.equal(grid.sample("density", [0, 0, 0]), undefined);

  assert.deepEqual(grid.voxelToWorld(2, 3, 1), [2, 3.5, 3.5]);
  assert.deepEqual(grid.worldToVoxel([2, 3.5, 3.5]), [2, 3, 1]);
  assert.equal(grid.validate(), true);
  assert.throws(() => grid.index(3, 0, 0), RangeError);
  assert.throws(() => grid.index(0.5, 0, 0), TypeError);
  assert.throws(() => grid.set("label", 0, 0, 0, 300), RangeError);
  assert.throws(() => grid.channel("missing"), RangeError);
  assert.throws(
    () => new DenseVoxelGrid({ dimensions: [2, 2, 2], voxelSize: 0, channels: { a: "float32" } }),
    RangeError,
  );
  assert.throws(
    () => new DenseVoxelGrid({ dimensions: [2, 2, 2], voxelSize: 1, channels: { a: "bad" as never } }),
    TypeError,
  );

  const restored = DenseVoxelGrid.deserialize(grid.serialize());
  assert.deepEqual(restored.channel("density"), grid.channel("density"));
  assert.deepEqual(restored.channel("label"), grid.channel("label"));
  assert.deepEqual(restored.origin, grid.origin);
  const parsed = JSON.parse(grid.serialize());
  assert.equal(parsed.type, "DenseVoxelGrid");
  assert.equal(parsed.version, 1);
  assert.throws(
    () => DenseVoxelGrid.deserialize({ type: "DenseVoxelGrid", version: 1, dimensions: [1, 1, 1] }),
    TypeError,
  );
  assert.throws(() => grid.sample("density", [Number.NaN, 2, 3]), TypeError);

  const corrupted = new DenseVoxelGrid({
    dimensions: [2, 2, 2],
    voxelSize: 1,
    channels: { a: "float32" },
  });
  corrupted.channel("a")[0] = Number.NaN;
  assert.notEqual(corrupted.validate(), true);
});

test("VoxelBlockHash allocates, samples across block borders, iterates sorted, evicts, and serializes", () => {
  const hash = new VoxelBlockHash({
    voxelSize: 1,
    blockSize: 4,
    channels: { value: "float32" },
  });
  assert.equal(hash.size, 0);
  assert.equal(hash.isEmpty(), true);
  for (let bz = -1; bz <= 1; bz++) {
    for (let by = -1; by <= 1; by++) {
      for (let bx = -1; bx <= 1; bx++) {
        const block = hash.allocate(bx, by, bz);
        const array = block.channel("value");
        for (let index = 0; index < array.length; index++) {
          array[index] = index + bx * 1000 + by * 100 + bz * 10;
        }
      }
    }
  }
  assert.equal(hash.size, 27);
  assert.equal(hash.allocate(0, 0, 0).key, hash.blockKey(0, 0, 0));
  assert.equal(hash.get(2, 0, 0), undefined);
  assert.throws(() => hash.allocate(2 ** 20, 0, 0), RangeError);
  assert.throws(() => hash.allocate(0.5, 0, 0), TypeError);

  const keys = hash.toArray().map((block) => block.key);
  assert.deepEqual(keys, [...keys].sort((a, b) => a - b));
  for (const block of hash) {
    assert.equal(block.key, hash.blockKey(...block.coordinates));
    assert.ok(Number.isSafeInteger(block.key));
  }

  const dense = new DenseVoxelGrid({
    dimensions: [12, 12, 12],
    voxelSize: 1,
    origin: [-3.5, -3.5, -3.5],
    channels: { value: "float32" },
  });
  for (let z = 0; z < 12; z++) {
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < 12; x++) {
        const vx = x - 4;
        const vy = y - 4;
        const vz = z - 4;
        const bx = Math.floor(vx / 4);
        const by = Math.floor(vy / 4);
        const bz = Math.floor(vz / 4);
        const block = hash.get(bx, by, bz)!;
        const lx = vx - bx * 4;
        const ly = vy - by * 4;
        const lz = vz - bz * 4;
        dense.set("value", x, y, z, block.channel("value")[(lz * 4 + ly) * 4 + lx]);
      }
    }
  }
  assert.equal(hash.voxel("value", [0.5, 0.5, 0.5]), dense.get("value", 4, 4, 4));
  let maxError = 0;
  for (let index = 0; index < 80; index++) {
    const world = [
      0.5 + (Math.sin(index * 1.7) * 0.5 + 0.5) * 6.5,
      0.5 + (Math.cos(index * 0.9) * 0.5 + 0.5) * 6.5,
      0.5 + (Math.sin(index * 2.3) * 0.5 + 0.5) * 6.5,
    ] as const;
    const a = hash.sample("value", world);
    const b = dense.sample("value", world);
    if (a === undefined || b === undefined) {
      throw new Error("unexpected undefined interior sample");
    }
    maxError = Math.max(maxError, Math.abs(a - b));
  }
  assert.ok(maxError < 1e-4);
  assert.equal(hash.sample("value", [100, 100, 100]), undefined);

  const box = hash.blocksInBox([-1, -1, -1], [0.5, 0.5, 0.5]);
  assert.ok(box.length > 0);
  const boxKeys = box.map((block) => block.key);
  assert.deepEqual(boxKeys, [...boxKeys].sort((a, b) => a - b));

  hash.touch(hash.get(0, 0, 0)!, 10);
  hash.touch(hash.get(1, 1, 1)!, 20);
  assert.equal(hash.evictOlderThan(15), 26);
  assert.equal(hash.size, 1);
  assert.equal(hash.get(1, 1, 1)?.lastTouched, 20);
  assert.equal(hash.free(1, 1, 1), true);
  assert.equal(hash.free(1, 1, 1), false);
  assert.equal(hash.validate(), true);

  const limited = new VoxelBlockHash({
    voxelSize: 1,
    blockSize: 2,
    channels: { value: "float32" },
    maxBlocks: 1,
  });
  limited.allocate(0, 0, 0);
  assert.throws(() => limited.allocate(1, 0, 0), RangeError);
  assert.equal(limited.size, 1);

  const restored = VoxelBlockHash.deserialize(hash.serialize());
  assert.equal(restored.size, hash.size);
  assert.equal(restored.validate(), true);
  assert.equal(restored.sample("value", [0.5, 0.5, 0.5]), hash.sample("value", [0.5, 0.5, 0.5]));
  const parsed = JSON.parse(hash.serialize());
  assert.equal(parsed.type, "VoxelBlockHash");
  assert.throws(
    () => VoxelBlockHash.deserialize({ type: "VoxelBlockHash", version: 1 }),
    TypeError,
  );
  const corrupted = new VoxelBlockHash({
    voxelSize: 1,
    channels: { value: "float32" },
  });
  const block = corrupted.allocate(0, 0, 0);
  (block as unknown as { key: number }).key = 123;
  assert.notEqual(corrupted.validate(), true);
});

test("traverseVoxels traverses axes, negatives, offsets, and ties deterministically", () => {
  const positive = [...traverseVoxels([0.5, 0.5, 0.5], [1, 0, 0], {
    voxelSize: 1,
    maxDistance: 2.5,
  })];
  assert.deepEqual(
    positive.map((step) => step.voxel),
    [
      [0, 0, 0],
      [1, 0, 0],
      [2, 0, 0],
      [3, 0, 0],
    ],
  );
  assert.equal(positive[0]!.tEnter, 0);
  assert.equal(positive[0]!.tExit, 0.5);
  assert.equal(positive[1]!.tEnter, 0.5);
  assert.equal(positive[3]!.tExit, 2.5);

  const negative = [...traverseVoxels([0.5, 0.5, 0.5], [-2, 0, 0], {
    voxelSize: 1,
    maxDistance: 1,
  })];
  assert.deepEqual(negative[0]!.voxel, [0, 0, 0]);
  assert.equal(negative[0]!.tExit, 0.25);
  assert.deepEqual(negative[1]!.voxel, [-1, 0, 0]);

  const offset = [...traverseVoxels([0, 0, 0], [0, 0, -4], {
    voxelSize: 1,
    minDistance: 0.1875,
    maxDistance: 0.375,
  })];
  assert.deepEqual(offset[0]!.voxel, [0, 0, -1]);
  assert.equal(offset[0]!.tEnter, 0.1875);
  assert.equal(offset[offset.length - 1]!.tExit, 0.375);

  const corner = [...traverseVoxels([-0.25, -0.25, 0.5], [1, 1, 0], {
    voxelSize: 1,
    maxDistance: 0.5,
  })];
  assert.deepEqual(
    corner.map((step) => step.voxel),
    [
      [-1, -1, 0],
      [0, -1, 0],
      [0, 0, 0],
    ],
  );
  assert.throws(() => [...traverseVoxels([0, 0, 0], [0, 0, 0], {
    voxelSize: 1,
    maxDistance: 1,
  })], RangeError);
  assert.throws(() => [...traverseVoxels([0, 0, 0], [1, 0, 0], {
    voxelSize: 1,
    maxDistance: 0.5,
    minDistance: 1,
  })], RangeError);
});

test("TSDFVolume integrates, raycasts, extracts points and a closed mesh, prunes, and serializes", () => {
  const width = 16;
  const height = 16;
  const camera = new PinholeCamera(
    { fx: 20, fy: 20, cx: 8, cy: 8 },
    { width, height },
  );
  const volume = new TSDFVolume({
    voxelSize: 0.1,
    truncation: 0.3,
    colors: true,
    maxWeight: 16,
    weighting: "depth-squared",
  });
  const color = new Raster({
    width,
    height,
    channels: 3,
    type: "uint8",
    data: new Uint8Array(width * height * 3).fill(200),
    copy: false,
  });
  const depth = planeDepth(width, height, camera, SE3.identity(), 1);
  const report = volume.integrate(depth, camera, SE3.identity(), { color });
  assert.ok(report.allocatedBlocks > 0);
  assert.ok(report.updatedVoxels > 0);
  assert.equal(report.evictedBlocks, 0);
  assert.equal(volume.frames, 1);
  assert.equal(volume.size, volume.blocks.size);
  assert.equal(volume.validate(), true);

  const nearSurface = volume.sdf([0, 0, 0.95]);
  assert.ok(nearSurface !== undefined && Math.abs(nearSurface) < 0.25);
  const gradient = volume.gradient([0, 0, 0.95]);
  assert.ok(gradient !== undefined);
  assert.ok(Math.abs(Math.abs(gradient[2]) - 1) < 0.2);

  const raycast = volume.raycast(camera, SE3.identity(), { width, height });
  assert.ok(raycast.hits > 0);
  const centerDepth = raycast.depth.get(8, 8);
  assert.ok(Number.isFinite(centerDepth));
  assert.ok(Math.abs(centerDepth - 1) < 0.05);
  assert.ok(raycast.color !== undefined);
  assert.ok(raycast.color.get(8, 8, 0) > 150);
  const normalZ = raycast.normals.get(8, 8, 2);
  assert.ok(Math.abs(normalZ + 1) < 0.2);

  const points = volume.extractPoints();
  assert.ok(points.size > 0);
  assert.equal(points.hasNormals, true);
  for (let index = 0; index < points.size; index++) {
    const normal = points.get(index).normal!;
    const length = Math.hypot(...normal);
    assert.ok(length === 0 || Math.abs(length - 1) < 1e-5);
  }

  const restored = TSDFVolume.deserialize(volume.serialize());
  assert.equal(restored.frames, volume.frames);
  assert.equal(restored.size, volume.size);
  assert.equal(restored.validate(), true);
  assert.ok(Math.abs(restored.sdf([0, 0, 0.95])! - nearSurface!) < 1e-6);
  const parsed = JSON.parse(volume.serialize());
  assert.equal(parsed.type, "TSDFVolume");
  assert.equal(parsed.blocks.length, volume.blocks.size);
  assert.throws(
    () => TSDFVolume.deserialize({ type: "TSDFVolume", version: 1 }),
    TypeError,
  );

  const corrupted = TSDFVolume.deserialize(volume.serialize());
  const firstBlock = corrupted.blocks.toArray()[0]!;
  firstBlock.channel("tsdf")[0] = 2;
  assert.notEqual(corrupted.validate(), true);

  const prunedCount = volume.prune(1000);
  assert.equal(prunedCount, restored.size);
  assert.equal(volume.size, 0);

  const closed = new TSDFVolume({ voxelSize: 0.1, truncation: 0.2 });
  const block = closed.blocks.allocate(0, 0, 0);
  const tsdf = block.channel("tsdf") as Float32Array;
  const weight = block.channel("weight") as Float32Array;
  weight.fill(1);
  for (let z = 0; z < 8; z++) {
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const worldX = (x + 0.5) * 0.1;
        const worldY = (y + 0.5) * 0.1;
        const worldZ = (z + 0.5) * 0.1;
        const distance = Math.hypot(worldX - 0.4, worldY - 0.4, worldZ - 0.4) - 0.25;
        tsdf[(z * 8 + y) * 8 + x] = Math.max(-1, Math.min(1, distance / 0.2));
      }
    }
  }
  const mesh = closed.extractMesh();
  assert.ok(mesh.faceCount > 0);
  assert.equal(mesh.isWatertight(), true);
  assert.equal(mesh.validate(), true);
  const edges = new Set<string>();
  for (let face = 0; face < mesh.faceCount; face++) {
    const a = mesh.indices[face * 3]!;
    const b = mesh.indices[face * 3 + 1]!;
    const c = mesh.indices[face * 3 + 2]!;
    for (const [u, v] of [
      [a, b],
      [b, c],
      [c, a],
    ] as const) {
      edges.add(u < v ? `${u},${v}` : `${v},${u}`);
    }
  }
  assert.equal(mesh.vertexCount - edges.size + mesh.faceCount, 2);
  const roundTripped = TriangleMesh.deserialize(mesh.serialize());
  assert.equal(roundTripped.faceCount, mesh.faceCount);
  assert.equal(roundTripped.isWatertight(), true);
});

test("TSDFVolume enforces maxBlocks eviction and rejects all-visible overflow without mutating", () => {
  const camera = new PinholeCamera(
    { fx: 20, fy: 20, cx: 8, cy: 8 },
    { width: 16, height: 16 },
  );
  const depth = planeDepth(16, 16, camera, SE3.identity(), 1);
  const tooSmall = new TSDFVolume({
    voxelSize: 0.1,
    truncation: 0.3,
    maxBlocks: 1,
  });
  assert.throws(
    () => tooSmall.integrate(depth, camera, SE3.identity()),
    RangeError,
  );
  assert.equal(tooSmall.size, 0);
  assert.equal(tooSmall.frames, 0);

  const probe = new TSDFVolume({ voxelSize: 0.1, truncation: 0.3 });
  const first = probe.integrate(depth, camera, SE3.identity());
  assert.ok(first.allocatedBlocks > 0);

  const bounded = new TSDFVolume({
    voxelSize: 0.1,
    truncation: 0.3,
    maxBlocks: first.allocatedBlocks,
  });
  bounded.integrate(depth, camera, SE3.identity());
  const pose = new SE3(SO3.identity(), [5, 0, 0]);
  const secondDepth = planeDepth(16, 16, camera, pose, 1);
  const second = bounded.integrate(secondDepth, camera, pose);
  assert.ok(second.evictedBlocks > 0);
  assert.ok(bounded.size <= first.allocatedBlocks);
  assert.equal(bounded.frames, 2);
});
