import test from "node:test";
import assert from "node:assert/strict";
import {
  PinholeCamera,
  PointCloud,
  readPly,
  writePly,
} from "../../src/reconstruction/index.ts";
import { Raster } from "../../src/vision/raster.ts";
import { SE3 } from "../../src/vision/se3.ts";
import { SO3 } from "../../src/vision/so3.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function angleDegrees(a: readonly number[], b: readonly number[]): number {
  const dot = a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const clamped = Math.max(-1, Math.min(1, Math.abs(dot)));
  return (Math.acos(clamped) * 180) / Math.PI;
}

test("PinholeCamera projection, back-projection, matrices, scaling, and serialization", () => {
  const camera = new PinholeCamera(
    { fx: 500, fy: 550, cx: 319.5, cy: 239.5, skew: 1.5 },
    { width: 640, height: 480 },
  );
  assert.equal(camera.skew, 1.5);
  const point = [1.2, -0.4, 3.5] as const;
  const projected = camera.project(point);
  assert.ok(projected !== undefined);
  const expectedX = (500 * point[0] + 1.5 * point[1]) / point[2] + 319.5;
  const expectedY = (550 * point[1]) / point[2] + 239.5;
  assert.ok(Math.abs(projected[0] - expectedX) < 1e-12);
  assert.ok(Math.abs(projected[1] - expectedY) < 1e-12);
  assert.equal(camera.project([1, 2, 0]), undefined);
  assert.equal(camera.project([1, 2, -1]), undefined);

  const local = camera.unproject(projected[0], projected[1], point[2]);
  assert.ok(Math.abs(local[0] - point[0]) < 1e-12);
  assert.ok(Math.abs(local[1] - point[1]) < 1e-12);
  assert.ok(Math.abs(local[2] - point[2]) < 1e-12);

  const normalized = camera.normalize(projected[0], projected[1]);
  assert.ok(Math.abs(normalized[0] - point[0] / point[2]) < 1e-12);
  assert.ok(Math.abs(normalized[1] - point[1] / point[2]) < 1e-12);
  const ray = camera.ray(projected[0], projected[1]);
  assert.ok(Math.abs(Math.hypot(ray[0], ray[1], ray[2]) - 1) < 1e-12);
  assert.ok(Math.abs(ray[0] - normalized[0] / Math.hypot(normalized[0], normalized[1], 1)) < 1e-12);

  const k = camera.matrix();
  assert.deepEqual(Array.from(k), [500, 1.5, 319.5, 0, 550, 239.5, 0, 0, 1]);
  const inverse = camera.inverseMatrix();
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      let sum = 0;
      for (let index = 0; index < 3; index++) {
        sum += k[row * 3 + index] * inverse[index * 3 + col];
      }
      assert.ok(Math.abs(sum - (row === col ? 1 : 0)) < 1e-12);
    }
  }

  const half = camera.scaled(0.5);
  assert.equal(half.fx, 250);
  assert.equal(half.fy, 275);
  assert.equal(half.skew, 0.75);
  assert.ok(Math.abs(half.cx - ((319.5 + 0.5) * 0.5 - 0.5)) < 1e-12);
  assert.ok(Math.abs(half.cy - ((239.5 + 0.5) * 0.5 - 0.5)) < 1e-12);
  assert.deepEqual([half.width, half.height], [320, 240]);

  assert.equal(camera.contains(0, 0), true);
  assert.equal(camera.contains(639, 479), true);
  assert.equal(camera.contains(640, 480), false);
  assert.equal(camera.contains(-1, 0), false);
  const sizeless = new PinholeCamera({ fx: 1, fy: 1, cx: 0, cy: 0 });
  assert.throws(() => sizeless.contains(0, 0), TypeError);

  assert.equal(camera.validate(), true);
  const restored = PinholeCamera.deserialize(camera.serialize());
  assert.deepEqual(restored.matrix(), camera.matrix());
  assert.equal(restored.width, 640);
  assert.equal(restored.height, 480);
  const parsed = JSON.parse(camera.serialize());
  assert.equal(parsed.type, "PinholeCamera");
  assert.equal(parsed.version, 1);
  assert.throws(() => new PinholeCamera({ fx: 0, fy: 1, cx: 0, cy: 0 }), RangeError);
  assert.throws(() => new PinholeCamera({ fx: 1, fy: NaN, cx: 0, cy: 0 }), TypeError);
  assert.throws(() => PinholeCamera.deserialize({ type: "PinholeCamera", version: 1, fx: 1 }), TypeError);
  assert.throws(() => PinholeCamera.deserialize({ type: "Other", version: 1 }), TypeError);
});

test("PointCloud columns, push, get, select, concat, transform, and bounds", () => {
  const cloud = new PointCloud({ normals: true, colors: true, attributes: ["intensity"] });
  assert.equal(cloud.size, 0);
  assert.equal(cloud.bounds(), undefined);
  assert.equal(cloud.centroid(), undefined);
  const index0 = cloud.push({
    position: [1, 2, 3],
    normal: [0, 1, 0],
    color: [10, 20, 30],
    attributes: { intensity: 0.5 },
  });
  assert.equal(index0, 0);
  const index1 = cloud.push({
    position: [-1, -2, -3],
    normal: [1, 0, 0],
    color: [200, 100, 50],
    attributes: { intensity: 1.5 },
  });
  assert.equal(index1, 1);
  assert.equal(cloud.size, 2);
  assert.equal(cloud.hasNormals, true);
  assert.equal(cloud.hasColors, true);
  assert.ok(cloud.positions instanceof Float32Array);
  assert.ok(cloud.normals instanceof Float32Array);
  assert.ok(cloud.colors instanceof Uint8Array);
  assert.equal(cloud.attribute("intensity")[1], 1.5);

  const record = cloud.get(0);
  assert.deepEqual(record, {
    position: [1, 2, 3],
    normal: [0, 1, 0],
    color: [10, 20, 30],
    attributes: { intensity: 0.5 },
  });
  assert.deepEqual(cloud.position(1), [-1, -2, -3]);
  assert.deepEqual(cloud.bounds(), { min: [-1, -2, -3], max: [1, 2, 3] });
  assert.deepEqual(cloud.centroid(), [0, 0, 0]);
  assert.deepEqual(Array.from(cloud), [cloud.get(0), cloud.get(1)]);
  assert.equal(cloud.toArray().length, 2);

  const selected = cloud.select([1, 0, 1]);
  assert.equal(selected.size, 3);
  assert.deepEqual(selected.position(0), [-1, -2, -3]);
  assert.deepEqual(selected.position(2), [-1, -2, -3]);
  assert.deepEqual(selected.get(1).normal, [0, 1, 0]);
  assert.equal(selected.attribute("intensity")[2], 1.5);

  const other = new PointCloud({ normals: true, colors: true, attributes: ["intensity"] });
  other.push({
    position: [4, 5, 6],
    normal: [0, 0, 1],
    color: [1, 2, 3],
    attributes: { intensity: 2 },
  });
  const joined = cloud.concat(other);
  assert.equal(joined.size, 3);
  assert.deepEqual(joined.position(2), [4, 5, 6]);
  assert.deepEqual(joined.get(2).color, [1, 2, 3]);
  assert.throws(() => cloud.concat(new PointCloud()), TypeError);

  const pose = new SE3(SO3.exp([0, 0, Math.PI / 2]), [10, 20, 30]);
  const transformed = cloud.transform(pose);
  assert.equal(transformed.size, 2);
  const p = transformed.position(0);
  assert.ok(Math.abs(p[0] - 8) < 1e-4);
  assert.ok(Math.abs(p[1] - 21) < 1e-4);
  assert.ok(Math.abs(p[2] - 33) < 1e-4);
  const n = transformed.get(0).normal!;
  assert.ok(Math.abs(n[0] + 1) < 1e-6);
  assert.ok(Math.abs(n[1] - 0) < 1e-6);
  assert.ok(Math.abs(n[2] - 0) < 1e-6);
  assert.deepEqual(transformed.get(0).color, [10, 20, 30]);

  assert.equal(cloud.validate(), true);
  assert.throws(() => cloud.push({ position: [NaN, 0, 0] }), TypeError);
  assert.throws(() => cloud.push({ position: [0, 0, 0], normal: [1, 1, 0] }), RangeError);
  assert.throws(() => cloud.push({ position: [0, 0, 0], color: [1, 2, 300] }), RangeError);
  assert.throws(() => cloud.get(2), RangeError);
  assert.throws(() => cloud.get(0.5), TypeError);
  assert.throws(() => cloud.select([2]), RangeError);
  assert.throws(() => cloud.attribute("missing"), RangeError);

  const roundTrip = PointCloud.deserialize(cloud.serialize());
  assert.equal(roundTrip.size, cloud.size);
  assert.deepEqual(roundTrip.toArray(), cloud.toArray());
  const serialized = JSON.parse(cloud.serialize());
  assert.equal(serialized.type, "PointCloud");
  assert.equal(serialized.version, 1);
  assert.deepEqual(serialized.positions, [1, 2, 3, -1, -2, -3]);
  assert.deepEqual(serialized.colors, [10, 20, 30, 200, 100, 50]);
  assert.throws(
    () => PointCloud.deserialize({ type: "PointCloud", version: 1, positions: [1, 2] }),
    TypeError,
  );
  assert.throws(
    () =>
      PointCloud.deserialize({
        type: "PointCloud",
        version: 1,
        positions: [1, 2, 3],
        colors: [1, 2, 300],
      }),
    TypeError,
  );

  cloud.clear();
  assert.equal(cloud.size, 0);
  assert.equal(cloud.isEmpty(), true);

  const corrupted = new PointCloud({ normals: true });
  corrupted.push({ position: [0, 0, 0], normal: [0, 1, 0] });
  corrupted.normals![0] = 2;
  assert.notEqual(corrupted.validate(), true);
  const badPosition = new PointCloud();
  badPosition.push({ position: [0, 0, 0] });
  badPosition.positions[0] = Number.NaN;
  assert.notEqual(badPosition.validate(), true);
});

test("PointCloud.fromArrays and fromDepth match direct back-projection", () => {
  const positions = new Float32Array([1, 2, 3, -1, 0, 2]);
  const normals = new Float32Array([0, 0, 1, 0, 0, -1]);
  const colors = new Uint8Array([1, 2, 3, 4, 5, 6]);
  const cloud = PointCloud.fromArrays(positions, { normals, colors, copy: false });
  assert.equal(cloud.size, 2);
  assert.equal(cloud.positions, positions);
  assert.equal(cloud.normals, normals);
  assert.equal(cloud.colors, colors);
  assert.throws(() => PointCloud.fromArrays(new Float32Array([1, 2])), RangeError);
  assert.throws(
    () => PointCloud.fromArrays(new Float32Array([1, 2, 3]), { normals: new Float32Array([1, 0, 0, 0]) }),
    RangeError,
  );
  assert.throws(
    () => PointCloud.fromArrays(new Float32Array([NaN, 0, 0])),
    TypeError,
  );

  const camera = new PinholeCamera({ fx: 2, fy: 3, cx: 1, cy: 1 });
  const depth = Raster.from(3, 2, [0, 2, 4, 0, 1, 0], { type: "float32" });
  const color = Raster.from(
    3,
    2,
    [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180],
    { channels: 3, type: "uint8" },
  );
  const pose = new SE3(SO3.identity(), [1, 2, 3]);
  const points = PointCloud.fromDepth(depth, camera, {
    color,
    pose,
    minDepth: 0.5,
    maxDepth: 5,
  });
  assert.equal(points.size, 3);
  assert.equal(points.hasNormals, false);
  assert.equal(points.hasColors, true);
  const expected: Array<[number, number, number, number, number, number, number]> = [
    [1, 0, 2, 40, 50, 60, 0],
    [2, 0, 4, 70, 80, 90, 0],
    [1, 1, 1, 130, 140, 150, 0],
  ];
  for (let index = 0; index < expected.length; index++) {
    const record = points.get(index);
    const local = camera.unproject(
      expected[index]![0],
      expected[index]![1],
      expected[index]![2],
    );
    const world = pose.apply(local);
    for (let axis = 0; axis < 3; axis++) {
      assert.ok(Math.abs(record.position[axis]! - world[axis]!) < 1e-5);
    }
    assert.deepEqual(record.color, [
      expected[index]![3],
      expected[index]![4],
      expected[index]![5],
    ]);
  }
});

test("voxelDownsample matches a naive per-voxel reduction and orders by voxel", () => {
  const random = seeded(11);
  const cloud = new PointCloud();
  for (let index = 0; index < 400; index++) {
    cloud.push({
      position: [
        (random() - 0.5) * 4,
        (random() - 0.5) * 4,
        (random() - 0.5) * 4,
      ],
    });
  }
  const voxelSize = 0.75;
  interface Bucket {
    vx: number;
    vy: number;
    vz: number;
    count: number;
    x: number;
    y: number;
    z: number;
    first: number;
  }
  const buckets = new Map<string, Bucket>();
  for (let index = 0; index < cloud.size; index++) {
    const [x, y, z] = cloud.position(index);
    const vx = Math.floor(x / voxelSize);
    const vy = Math.floor(y / voxelSize);
    const vz = Math.floor(z / voxelSize);
    const key = `${vx},${vy},${vz}`;
    const bucket = buckets.get(key);
    if (bucket === undefined) {
      buckets.set(key, { vx, vy, vz, count: 1, x, y, z, first: index });
    } else {
      bucket.count++;
      bucket.x += x;
      bucket.y += y;
      bucket.z += z;
    }
  }
  const expectedBuckets = Array.from(buckets.values()).sort(
    (a, b) => a.vx - b.vx || a.vy - b.vy || a.vz - b.vz,
  );
  const centroid = cloud.voxelDownsample(voxelSize);
  assert.equal(centroid.size, expectedBuckets.length);
  for (let index = 0; index < expectedBuckets.length; index++) {
    const bucket = expectedBuckets[index]!;
    const position = centroid.position(index);
    assert.ok(Math.abs(position[0] - bucket.x / bucket.count) < 1e-5);
    assert.ok(Math.abs(position[1] - bucket.y / bucket.count) < 1e-5);
    assert.ok(Math.abs(position[2] - bucket.z / bucket.count) < 1e-5);
  }
  const first = cloud.voxelDownsample(voxelSize, { reduce: "first" });
  for (let index = 0; index < expectedBuckets.length; index++) {
    assert.deepEqual(first.position(index), cloud.position(expectedBuckets[index]!.first));
  }
  const closest = cloud.voxelDownsample(voxelSize, { reduce: "closest-to-centroid" });
  assert.equal(closest.size, expectedBuckets.length);
  assert.throws(() => cloud.voxelDownsample(0), RangeError);
  assert.throws(() => cloud.voxelDownsample(1, { reduce: "bad" as never }), TypeError);
});

test("estimateNormals recovers analytic plane, sphere, and cylinder normals", () => {
  const plane = new PointCloud();
  for (let y = -5; y <= 5; y++) {
    for (let x = -5; x <= 5; x++) {
      plane.push({ position: [x * 0.1, y * 0.1, 0.25] });
    }
  }
  plane.estimateNormals({ k: 8 });
  assert.equal(plane.hasNormals, true);
  assert.equal(plane.validate(), true);
  for (let index = 0; index < plane.size; index++) {
    assert.ok(angleDegrees(plane.get(index).normal!, [0, 0, 1]) < 1);
  }

  const sphere = new PointCloud();
  const count = 1500;
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let index = 0; index < count; index++) {
    const y = 1 - (index / (count - 1)) * 2;
    const radius = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * index;
    sphere.push({ position: [Math.cos(theta) * radius, y, Math.sin(theta) * radius] });
  }
  sphere.estimateNormals({ k: 10 });
  for (let index = 0; index < sphere.size; index++) {
    const point = sphere.position(index);
    const normal = sphere.get(index).normal!;
    assert.ok(angleDegrees(normal, point) < 2.5);
  }
  sphere.orientNormals({ mst: { k: 10 } });
  for (let index = 0; index < sphere.size; index++) {
    const point = sphere.position(index);
    const normal = sphere.get(index).normal!;
    const dot = point[0] * normal[0] + point[1] * normal[1] + point[2] * normal[2];
    assert.ok(dot > 0, `inward normal at ${index}`);
  }

  const cylinder = new PointCloud();
  for (let ring = 0; ring < 21; ring++) {
    for (let step = 0; step < 60; step++) {
      const theta = (step / 60) * Math.PI * 2;
      cylinder.push({
        position: [ring * 0.05 - 0.5, Math.cos(theta), Math.sin(theta)],
      });
    }
  }
  cylinder.estimateNormals({ k: 10 });
  for (let index = 0; index < cylinder.size; index++) {
    const point = cylinder.position(index);
    const normal = cylinder.get(index).normal!;
    assert.ok(angleDegrees(normal, [0, point[1], point[2]]) < 1.5);
  }

  const collinear = new PointCloud();
  for (let index = 0; index < 6; index++) {
    collinear.push({ position: [index, index * 2, index * 3] });
  }
  collinear.estimateNormals({ k: 4 });
  for (let index = 0; index < collinear.size; index++) {
    const normal = collinear.get(index).normal!;
    assert.deepEqual(normal, [0, 0, 0]);
  }
});

test("orientNormals toward a point flips normals to face the viewpoint", () => {
  const cloud = new PointCloud({ normals: true });
  cloud.push({ position: [1, 0, 0], normal: [1, 0, 0] });
  cloud.push({ position: [-1, 0, 0], normal: [1, 0, 0] });
  cloud.push({ position: [0, 1, 0], normal: [0, 0, 1] });
  cloud.orientNormals({ toward: [0, 0, 0] });
  assert.deepEqual(cloud.get(0).normal, [-1, 0, 0]);
  assert.deepEqual(cloud.get(1).normal, [1, 0, 0]);
  assert.deepEqual(cloud.get(2).normal, [0, 0, 1]);
  assert.throws(() => new PointCloud().orientNormals({ toward: [0, 0, 0] }), TypeError);
  assert.throws(
    () => cloud.orientNormals({ toward: [0, 0, 0], mst: {} } as never),
    TypeError,
  );
});

test("removeStatisticalOutliers and removeRadiusOutliers match brute force", () => {
  const random = seeded(7);
  const cloud = new PointCloud();
  for (let index = 0; index < 60; index++) {
    cloud.push({
      position: [
        (random() - 0.5) * 2,
        (random() - 0.5) * 2,
        (random() - 0.5) * 2,
      ],
    });
  }
  cloud.push({ position: [10, 10, 10] });
  cloud.push({ position: [-12, 8, 9] });
  const k = 5;
  const distances = new Float64Array(cloud.size);
  for (let index = 0; index < cloud.size; index++) {
    const point = cloud.position(index);
    const others: number[] = [];
    for (let other = 0; other < cloud.size; other++) {
      if (other === index) {
        continue;
      }
      const q = cloud.position(other);
      others.push(
        Math.hypot(point[0] - q[0], point[1] - q[1], point[2] - q[2]),
      );
    }
    others.sort((a, b) => a - b);
    const take = others.slice(0, k);
    distances[index] =
      take.reduce((sum, value) => sum + value, 0) / take.length;
  }
  let mean = 0;
  for (const value of distances) mean += value;
  mean /= cloud.size;
  let variance = 0;
  for (const value of distances) variance += (value - mean) ** 2;
  variance /= cloud.size;
  const threshold = mean + 1.5 * Math.sqrt(variance);
  const expectedKept: number[] = [];
  for (let index = 0; index < cloud.size; index++) {
    if (distances[index]! <= threshold) expectedKept.push(index);
  }
  const statistical = cloud.removeStatisticalOutliers({ k, stdRatio: 1.5 });
  assert.deepEqual(Array.from(statistical.kept), expectedKept);
  assert.equal(statistical.cloud.size, expectedKept.length);
  assert.ok(!expectedKept.includes(cloud.size - 1));
  assert.ok(!expectedKept.includes(cloud.size - 2));

  const radiusKept: number[] = [];
  const radius = 0.75;
  for (let index = 0; index < cloud.size; index++) {
    const point = cloud.position(index);
    let neighbours = 0;
    for (let other = 0; other < cloud.size; other++) {
      if (other === index) continue;
      const q = cloud.position(other);
      if (Math.hypot(point[0] - q[0], point[1] - q[1], point[2] - q[2]) <= radius) {
        neighbours++;
      }
    }
    if (neighbours >= 3) radiusKept.push(index);
  }
  const radiusResult = cloud.removeRadiusOutliers(radius, 3);
  assert.deepEqual(Array.from(radiusResult.kept), radiusKept);
  assert.equal(radiusResult.cloud.size, radiusKept.length);
  assert.throws(() => cloud.removeRadiusOutliers(-1, 1), RangeError);
  assert.throws(() => cloud.removeRadiusOutliers(1, -1), RangeError);
  assert.throws(() => cloud.removeRadiusOutliers(1, 1.5), TypeError);
});

test("PLY reader and writer round-trip point clouds in both formats", () => {
  const cloud = new PointCloud({ normals: true, colors: true });
  cloud.push({
    position: [1.5, -2.25, 3],
    normal: [0, 1, 0],
    color: [255, 128, 0],
  });
  cloud.push({
    position: [-0.5, 0, 2],
    normal: [0, 0, -1],
    color: [0, 1, 2],
  });
  for (const format of ["ascii", "binary_little_endian"] as const) {
    const encoded = writePly(cloud, { format });
    if (format === "ascii") {
      assert.equal(typeof encoded, "string");
      assert.ok((encoded as string).startsWith("ply\n"));
    } else {
      assert.ok(encoded instanceof Uint8Array);
    }
    const decoded = readPly(encoded).cloud!;
    assert.equal(decoded.size, cloud.size);
    assert.equal(decoded.hasNormals, true);
    assert.equal(decoded.hasColors, true);
    assert.equal(decoded.validate(), true);
    for (let index = 0; index < cloud.size; index++) {
      assert.deepEqual(decoded.position(index), cloud.position(index));
      assert.deepEqual(decoded.get(index).normal, cloud.get(index).normal);
      assert.deepEqual(decoded.get(index).color, cloud.get(index).color);
    }
  }

  const plain = new PointCloud();
  plain.push({ position: [4, 5, 6] });
  const plainDecoded = readPly(writePly(plain) as string).cloud!;
  assert.equal(plainDecoded.hasNormals, false);
  assert.equal(plainDecoded.hasColors, false);
  assert.deepEqual(plainDecoded.position(0), [4, 5, 6]);

  const asciiWithFace = [
    "ply",
    "format ascii 1.0",
    "element vertex 3",
    "property float x",
    "property float y",
    "property float z",
    "element face 1",
    "property list uchar int vertex_indices",
    "end_header",
    "0 0 0",
    "1 0 0",
    "0 1 0",
    "3 0 1 2",
  ].join("\n");
  const faceDecoded = readPly(asciiWithFace).cloud!;
  assert.equal(faceDecoded.size, 3);

  assert.throws(() => readPly("not a ply file"), TypeError);
  assert.throws(() => readPly("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"), TypeError);
  assert.throws(
    () =>
      readPly(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2",
      ),
    TypeError,
  );
  assert.throws(() => writePly({} as never), TypeError);
  assert.throws(() => writePly(plain, { format: "bad" as never }), TypeError);
});
