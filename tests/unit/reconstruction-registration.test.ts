import test from "node:test";
import assert from "node:assert/strict";
import {
  PinholeCamera,
  PointCloud,
  RegistrationTarget,
  alignPoints,
  icp,
  projectiveIcp,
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

function ellipsoidPoints(
  count: number,
  seed: number,
  pose: SE3,
): { target: PointCloud; source: PointCloud } {
  const axes = [0.7, 0.5, 0.9] as const;
  const random = seeded(seed);
  const target = new PointCloud({ normals: true });
  const source = new PointCloud({ normals: true });
  const inverse = pose.inverse();
  for (let index = 0; index < count; index++) {
    const z = random() * 2 - 1;
    const angle = random() * Math.PI * 2;
    const radius = Math.sqrt(1 - z * z);
    const x = radius * Math.cos(angle);
    const y = radius * Math.sin(angle);
    const position = [axes[0] * x, axes[1] * y, axes[2] * z] as const;
    const rawNormal = [x / axes[0], y / axes[1], z / axes[2]] as const;
    const length = Math.hypot(
      rawNormal[0],
      rawNormal[1],
      rawNormal[2],
    );
    const normal = [
      rawNormal[0] / length,
      rawNormal[1] / length,
      rawNormal[2] / length,
    ] as const;
    target.push({ position, normal });
    source.push({
      position: inverse.apply(position),
      normal: inverse.rotation.apply(normal),
    });
  }
  return { target, source };
}

function ellipsoidCloud(
  count: number,
  seed: number,
): PointCloud {
  const cloud = new PointCloud({ normals: true });
  const random = seeded(seed);
  for (let index = 0; index < count; index++) {
    const z = random() * 2 - 1;
    const angle = random() * Math.PI * 2;
    const radius = Math.sqrt(1 - z * z);
    const x = radius * Math.cos(angle);
    const y = radius * Math.sin(angle);
    cloud.push({
      position: [0.7 * x, 0.5 * y, 0.9 * z],
      normal: [x / 0.7, y / 0.5, z / 0.9],
    });
  }
  cloud.estimateNormals({ k: 8 });
  return cloud;
}

test("RegistrationTarget builds an index, estimates normals, and validates", () => {
  const cloud = new PointCloud();
  const random = seeded(1);
  for (let index = 0; index < 100; index++) {
    cloud.push({
      position: [random() * 2 - 1, random() * 2 - 1, random() * 2 - 1],
    });
  }
  const target = new RegistrationTarget(cloud, {
    estimateNormals: { k: 10 },
    leafSize: 4,
  });
  assert.equal(target.cloud.size, cloud.size);
  assert.notEqual(target.cloud, cloud);
  assert.equal(target.hasNormals, true);
  assert.equal(cloud.hasNormals, false);
  assert.equal(target.validate(), true);
  const query = cloud.position(7);
  const nearest = target.nearest(query);
  assert.ok(nearest !== undefined);
  assert.ok(nearest.distanceSquared < 1e-12);
  const tied = new PointCloud();
  tied.push({ position: [1, 0, 0] });
  tied.push({ position: [-1, 0, 0] });
  assert.equal(new RegistrationTarget(tied).nearest([0, 0, 0])?.index, 0);
  assert.throws(() => new RegistrationTarget({} as PointCloud), TypeError);
  assert.throws(
    () => new RegistrationTarget(cloud, { leafSize: 0 }),
    RangeError,
  );
  assert.throws(
    () => new RegistrationTarget(cloud, { estimateNormals: { k: 0 } }),
    RangeError,
  );
  const empty = new RegistrationTarget(new PointCloud());
  assert.equal(empty.validate(), true);
  assert.equal(empty.nearest([0, 0, 0]), undefined);
});

test("alignPoints performs weighted Umeyama alignment with optional scale", () => {
  const pose = new SE3(SO3.fromAxisAngle([0.2, 0.7, 0.4], 0.3), [1, 2, 3]);
  const random = seeded(4);
  const source: number[] = [];
  const target: number[] = [];
  for (let index = 0; index < 40; index++) {
    const point = [random() * 2 - 1, random() * 2 - 1, random() * 2 - 1] as const;
    const transformed = pose.apply(point);
    source.push(...point);
    target.push(...transformed);
  }
  const result = alignPoints(source, target);
  assert.equal(result.status, "converged");
  assert.ok(result.pose.equals(pose, 1e-8));
  assert.equal(result.scale, 1);

  const weights = new Float64Array(40).fill(1);
  weights[0] = 0;
  const weighted = alignPoints(source, target, { weights });
  assert.equal(weighted.status, "converged");
  assert.ok(weighted.pose.equals(pose, 1e-6));

  const scaledTarget = target.map((value) => value * 2);
  const scaled = alignPoints(source, scaledTarget, { scale: true });
  assert.equal(scaled.status, "converged");
  assert.ok(Math.abs(scaled.scale - 2) < 1e-8);
  assert.ok(scaled.pose.rotation.equals(pose.rotation, 1e-8));
  assert.ok(
    Math.abs(scaled.pose.translation[0] - (2 * pose.translation[0])) < 1e-8,
  );

  assert.equal(alignPoints([], []).status, "degenerate");
  assert.equal(alignPoints([0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0]).status, "degenerate");
  assert.throws(() => alignPoints([0, 0], [0, 0]), RangeError);
  assert.throws(
    () => alignPoints([0, 0, 0], [0, 0, 0], { weights: [1, 2] }),
    RangeError,
  );
  assert.throws(
    () => alignPoints([0, 0, 0], [0, 0, 0], { weights: [-1] }),
    RangeError,
  );
});

test("icp recovers point-to-point and point-to-plane motions deterministically", () => {
  const pose = new SE3(SO3.fromAxisAngle([0.3, 0.5, 0.8], 0.15), [0.05, -0.03, 0.02]);
  const { target: targetCloud, source: sourceCloud } = ellipsoidPoints(600, 10, pose);
  const target = new RegistrationTarget(targetCloud);
  const pointToPoint = icp(sourceCloud, target, {
    method: "point-to-point",
    maxIterations: 100,
  });
  const pointToPlane = icp(sourceCloud, target, {
    method: "point-to-plane",
    maxIterations: 100,
  });
  assert.equal(pointToPoint.status, "converged");
  assert.equal(pointToPlane.status, "converged");
  assert.ok(pointToPoint.pose.equals(pose, 1e-4));
  assert.ok(pointToPlane.pose.equals(pose, 1e-4));
  assert.ok(pointToPoint.rmse < 1e-4);
  assert.ok(pointToPlane.rmse < 1e-4);
  assert.ok(pointToPlane.iterations <= pointToPoint.iterations);
  assert.equal(pointToPoint.information, undefined);
  assert.ok(pointToPlane.information instanceof Float64Array);
  assert.equal(pointToPlane.information.length, 36);
  assert.equal(pointToPlane.fitness, 1);
  const again = icp(sourceCloud, target, {
    method: "point-to-plane",
    maxIterations: 100,
  });
  assert.ok(again.pose.equals(pointToPlane.pose, 0));
  assert.equal(again.iterations, pointToPlane.iterations);
  assert.equal(again.correspondences, pointToPlane.correspondences);
});

test("icp handles trimming, robust kernels, schedule, reciprocal, and degeneracy", () => {
  const pose = new SE3(SO3.fromAxisAngle([0.2, 0.4, 0.7], 0.12), [0.04, -0.02, 0.03]);
  const { target: targetCloud, source: sourceCloud } = ellipsoidPoints(500, 20, pose);
  const target = new RegistrationTarget(targetCloud);
  const noisy = new PointCloud({ normals: true });
  for (let index = 0; index < sourceCloud.size; index++) {
    noisy.push(sourceCloud.get(index));
  }
  const random = seeded(99);
  for (let index = 0; index < 150; index++) {
    noisy.push({
      position: [random() * 4 - 2, random() * 4 - 2, random() * 4 - 2],
      normal: [1, 0, 0],
    });
  }
  const robust = icp(noisy, target, {
    method: "point-to-plane",
    trim: 0.75,
    robust: { kernel: "huber", scale: 0.05 },
    maxIterations: 80,
  });
  assert.equal(robust.status, "converged");
  assert.ok(robust.pose.equals(pose, 2e-2));

  const scheduled = icp(sourceCloud, target, {
    method: "point-to-point",
    schedule: [
      { voxelSize: 0.2, maxIterations: 30 },
      { voxelSize: 0.05, maxIterations: 30 },
    ],
  });
  assert.equal(scheduled.status, "converged");
  assert.ok(scheduled.pose.equals(pose, 5e-3));

  const sourceTarget = new RegistrationTarget(sourceCloud);
  const reciprocal = icp(sourceTarget, target, {
    method: "point-to-point",
    reciprocal: true,
    maxIterations: 100,
  });
  assert.equal(reciprocal.status, "converged");
  assert.ok(reciprocal.pose.equals(pose, 1e-4));
  assert.throws(
    () => icp(sourceCloud, target, { reciprocal: true }),
    TypeError,
  );

  const plane = new PointCloud({ normals: true });
  for (let x = 0; x < 8; x++) {
    for (let y = 0; y < 8; y++) {
      plane.push({ position: [x * 0.1, y * 0.1, 0], normal: [0, 0, 1] });
    }
  }
  const planeTarget = new RegistrationTarget(plane);
  const degenerate = icp(plane, planeTarget, {
    initial: new SE3(SO3.identity(), [0.1, 0.1, 0.1]),
  });
  assert.equal(degenerate.status, "degenerate");
  assert.ok(degenerate.pose.equals(new SE3(SO3.identity(), [0.1, 0.1, 0.1]), 0));

  assert.throws(() => icp(sourceCloud, target, { maxIterations: 0 }), RangeError);
  assert.throws(() => icp(sourceCloud, target, { trim: 0 }), RangeError);
  assert.throws(
    () => icp(sourceCloud, target, { robust: { kernel: "huber", scale: 0 } }),
    RangeError,
  );
  const plain = new PointCloud();
  plain.push({ position: [0, 0, 0] });
  const plainTarget = new RegistrationTarget(plain);
  assert.throws(
    () => icp(plain, plainTarget, { method: "point-to-plane" }),
    TypeError,
  );
});

function renderEllipsoid(
  width: number,
  height: number,
  camera: PinholeCamera,
  cameraPose: SE3,
): { depth: Raster; normals: Raster } {
  const axes = [0.7, 0.5, 0.9] as const;
  const center = [0, 0, 2.5] as const;
  const depth = new Raster({ width, height, channels: 1, type: "float32" });
  const normals = new Raster({ width, height, channels: 3, type: "float32" });
  const depthData = depth.data as Float32Array;
  const normalData = normals.data as Float32Array;
  depthData.fill(Number.NaN);
  const origin = cameraPose.apply([0, 0, 0]);
  const inverseR = cameraPose.rotation.inverse();
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const cameraRay = camera.ray(x, y);
      const direction = cameraPose.rotation.apply(cameraRay);
      const oc = [
        (origin[0] - center[0]) / axes[0],
        (origin[1] - center[1]) / axes[1],
        (origin[2] - center[2]) / axes[2],
      ];
      const od = [
        direction[0] / axes[0],
        direction[1] / axes[1],
        direction[2] / axes[2],
      ];
      const a = od[0] * od[0] + od[1] * od[1] + od[2] * od[2];
      const b = od[0] * oc[0] + od[1] * oc[1] + od[2] * oc[2];
      const c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - 1;
      const discriminant = b * b - a * c;
      if (discriminant <= 0) {
        continue;
      }
      const t = (-b - Math.sqrt(discriminant)) / a;
      if (!(t > 0)) {
        continue;
      }
      const world = [
        origin[0] + t * direction[0],
        origin[1] + t * direction[1],
        origin[2] + t * direction[2],
      ] as const;
      const local = cameraPose.inverse().apply(world);
      depthData[y * width + x] = local[2];
      const worldNormal = [
        (world[0] - center[0]) / (axes[0] * axes[0]),
        (world[1] - center[1]) / (axes[1] * axes[1]),
        (world[2] - center[2]) / (axes[2] * axes[2]),
      ] as const;
      const localNormal = inverseR.apply(worldNormal);
      const length = Math.hypot(localNormal[0], localNormal[1], localNormal[2]);
      const base = (y * width + x) * 3;
      normalData[base] = localNormal[0] / length;
      normalData[base + 1] = localNormal[1] / length;
      normalData[base + 2] = localNormal[2] / length;
    }
  }
  return { depth, normals };
}

test("projectiveIcp recovers a known motion from synthetic depth rasters", () => {
  const width = 240;
  const height = 180;
  const camera = new PinholeCamera(
    { fx: 200, fy: 200, cx: (width - 1) / 2, cy: (height - 1) / 2 },
    { width, height },
  );
  const modelPose = new SE3(SO3.fromAxisAngle([0, 1, 0], 0.1), [0.05, 0.02, 0]);
  const motion = new SE3(SO3.fromAxisAngle([0.2, 0.3, 1], 0.02), [0.01, -0.008, 0.004]);
  const framePose = modelPose.compose(motion);
  const model = renderEllipsoid(width, height, camera, modelPose);
  const frame = renderEllipsoid(width, height, camera, framePose);
  const result = projectiveIcp(
    { depth: frame.depth, camera },
    { depth: model.depth, normals: model.normals, camera, pose: modelPose },
    { initial: modelPose },
  );
  assert.equal(result.status === "degenerate", false);
  assert.notEqual(result.status, "breakdown");
  assert.ok(result.correspondences > 1000);
  assert.ok(result.pose.equals(framePose, 1e-2));
  const error = result.pose.inverse().compose(framePose).log();
  assert.ok(Math.hypot(error[3], error[4], error[5]) < 0.005);
  assert.ok(result.information instanceof Float64Array);
  assert.equal(result.information.length, 36);
  const identity = projectiveIcp(
    { depth: frame.depth, camera },
    { depth: model.depth, normals: model.normals, camera, pose: modelPose },
    { initial: framePose, levels: 1, iterations: [5] },
  );
  assert.ok(identity.pose.equals(framePose, 1e-2));

  const emptyDepth = new Raster({
    width: 8,
    height: 8,
    channels: 1,
    type: "float32",
  });
  (emptyDepth.data as Float32Array).fill(Number.NaN);
  const empty = projectiveIcp(
    { depth: emptyDepth, camera },
    { depth: model.depth, normals: model.normals, camera, pose: modelPose },
  );
  assert.equal(empty.status, "degenerate");

  assert.throws(
    () => projectiveIcp({ depth: frame.depth, camera: {} as PinholeCamera }, { depth: model.depth, normals: model.normals, camera, pose: modelPose }),
    TypeError,
  );
  assert.throws(
    () => projectiveIcp({ depth: frame.depth, camera }, { depth: model.depth, normals: model.normals, camera, pose: modelPose }, { levels: 2, iterations: [1] }),
    RangeError,
  );
});
