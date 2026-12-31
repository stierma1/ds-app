import { DenseMatrix, SVDFactorization } from "../../numeric/index.ts";
import { PinholeCamera } from "../../reconstruction/index.ts";
import type { PinholeIntrinsics } from "../../reconstruction/index.ts";
import { Raster, SE3, SO3 } from "../../vision/index.ts";
import {
  det3,
  invert3,
  multiply3,
  transpose3,
} from "./geometry.ts";
import { geometryResidual } from "./geometry.ts";
import type {
  CameraIntrinsics,
  GeometryResult,
  RectifiedPair,
  RectifyOptions,
} from "./types.ts";

function assertOptionsObject(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  return value as Record<string, unknown>;
}

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function cross(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize3(vector: [number, number, number]): [number, number, number] | undefined {
  const length = Math.hypot(vector[0], vector[1], vector[2]);
  if (!(length > 1e-15) || !Number.isFinite(length)) {
    return undefined;
  }
  return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function applyHomography(
  h: Float64Array,
  x: number,
  y: number,
): [number, number] | undefined {
  const w = (h[6] as number) * x + (h[7] as number) * y + (h[8] as number);
  if (Math.abs(w) <= 1e-15) {
    return undefined;
  }
  return [
    ((h[0] as number) * x + (h[1] as number) * y + (h[2] as number)) / w,
    ((h[3] as number) * x + (h[4] as number) * y + (h[5] as number)) / w,
  ];
}

function warpImage(
  source: Raster,
  homography: Float64Array,
  width: number,
  height: number,
): { image: Raster; valid: Raster } {
  const inverse = invert3(homography);
  if (inverse === undefined) {
    throw new RangeError("rectifying homography is singular");
  }
  const output = Raster.zeros(width, height, {
    channels: source.channels,
    type: "float32",
  });
  const valid = Raster.zeros(width, height, { channels: 1, type: "uint8" });
  const outputData = output.data;
  const validData = valid.data;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const denominator =
        (inverse[6] as number) * x +
        (inverse[7] as number) * y +
        (inverse[8] as number);
      if (Math.abs(denominator) <= 1e-15) {
        continue;
      }
      const sx =
        ((inverse[0] as number) * x +
          (inverse[1] as number) * y +
          (inverse[2] as number)) /
        denominator;
      const sy =
        ((inverse[3] as number) * x +
          (inverse[4] as number) * y +
          (inverse[5] as number)) /
        denominator;
      const inside =
        Number.isFinite(sx) &&
        Number.isFinite(sy) &&
        sx >= 0 &&
        sy >= 0 &&
        sx <= source.width - 1 &&
        sy <= source.height - 1;
      if (inside) {
        validData[y * width + x] = 1;
      }
      for (let channel = 0; channel < source.channels; channel++) {
        const value = source.sample(sx, sy, channel, {
          interpolation: "bilinear",
          border: "constant",
          borderValue: 0,
        });
        const finite = Number.isFinite(value) ? value : 0;
        outputData[
          y * width * source.channels + x * source.channels + channel
        ] = finite;
      }
    }
  }
  return { image: output, valid };
}

function inlierCoordinateRms(
  geometry: GeometryResult,
  homographyLeft: Float64Array,
  homographyRight: Float64Array,
): number {
  if (
    geometry.matches === undefined ||
    geometry.keypointA === undefined ||
    geometry.keypointB === undefined
  ) {
    return 0;
  }
  const matches = geometry.matches;
  const a = geometry.keypointA;
  const b = geometry.keypointB;
  let sum = 0;
  let count = 0;
  for (const index of geometry.inliers) {
    const qa = matches.queryIndex[index] as number;
    const tb = matches.trainIndex[index] as number;
    if (qa < 0 || qa >= a.size || tb < 0 || tb >= b.size) {
      continue;
    }
    const ka = a.get(qa);
    const kb = b.get(tb);
    const left = applyHomography(homographyLeft, ka.x, ka.y);
    const right = applyHomography(homographyRight, kb.x, kb.y);
    if (left === undefined || right === undefined) {
      continue;
    }
    const difference = left[1] - right[1];
    sum += difference * difference;
    count++;
  }
  if (count === 0) {
    return 0;
  }
  return Math.sqrt(sum / count);
}

function calibratedRectification(
  width: number,
  height: number,
  geometry: GeometryResult,
  rawIntrinsics: readonly [PinholeIntrinsics, PinholeIntrinsics],
): {
  homographyLeft: Float64Array;
  homographyRight: Float64Array;
  sharedIntrinsics: PinholeIntrinsics;
  cameraLeft: PinholeCamera;
  cameraRight: PinholeCamera;
  baseline: number;
  rotation: Float64Array;
  poseRight: SE3;
  originalLeftPose: SE3;
} {
  if (geometry.pose === undefined) {
    throw new RangeError("calibrated rectification requires a relative pose");
  }
  const leftCamera = new PinholeCamera(rawIntrinsics[0]);
  const rightCamera = new PinholeCamera(rawIntrinsics[1]);
  const rotationPose = geometry.pose.rotation.matrix();
  const translationPose = geometry.pose.translation;
  const baseline = Math.hypot(
    translationPose[0],
    translationPose[1],
    translationPose[2],
  );
  if (!(baseline > 1e-12)) {
    throw new RangeError("pose translation must be non-zero for rectification");
  }
  const r1: [number, number, number] = [
    translationPose[0] / baseline,
    translationPose[1] / baseline,
    translationPose[2] / baseline,
  ];
  const oldZ: [number, number, number] = [0, 0, 1];
  let r2 = normalize3(cross(oldZ, r1));
  if (r2 === undefined) {
    const oldY: [number, number, number] = [0, 1, 0];
    const dot = oldY[0] * r1[0] + oldY[1] * r1[1] + oldY[2] * r1[2];
    r2 = normalize3([
      oldY[0] - dot * r1[0],
      oldY[1] - dot * r1[1],
      oldY[2] - dot * r1[2],
    ]);
    if (r2 === undefined) {
      r2 = [0, 1, 0];
    }
  }
  const r3 = normalize3(cross(r1, r2));
  if (r3 === undefined) {
    throw new RangeError("cannot compute rectifying rotation");
  }
  const rectifying = new Float64Array([
    r1[0],
    r1[1],
    r1[2],
    r2[0],
    r2[1],
    r2[2],
    r3[0],
    r3[1],
    r3[2],
  ]);
  const sharedIntrinsics: PinholeIntrinsics = {
    fx: 0.5 * (leftCamera.fx + rightCamera.fx),
    fy: 0.5 * (leftCamera.fy + rightCamera.fy),
    cx: 0.5 * (leftCamera.cx + rightCamera.cx),
    cy: 0.5 * (leftCamera.cy + rightCamera.cy),
    skew: 0.5 * (leftCamera.skew + rightCamera.skew),
  };
  const newCamera = new PinholeCamera(sharedIntrinsics, { width, height });
  const kNew = newCamera.matrix();
  const kLeftInverse = leftCamera.inverseMatrix();
  const kRightInverse = rightCamera.inverseMatrix();
  const homographyLeft = multiply3(
    multiply3(kNew, rectifying),
    kLeftInverse,
  );
  const homographyRight = multiply3(
    multiply3(kNew, multiply3(rectifying, rotationPose)),
    kRightInverse,
  );
  const rightCameraPose = SE3.identity();
  const originalLeftPose = new SE3(
    SO3.fromMatrix(transpose3(rectifying), { project: true }),
    [0, 0, 0],
  );
  return {
    homographyLeft,
    homographyRight,
    sharedIntrinsics,
    cameraLeft: newCamera,
    cameraRight: newCamera,
    baseline,
    rotation: rectifying,
    poseRight: new SE3(SO3.identity(), [baseline, 0, 0]),
    originalLeftPose,
  };
}

function epipolarHomography(
  epipole: readonly [number, number, number],
  width: number,
  height: number,
): Float64Array {
  const [ex, ey, ew] = epipole;
  if (!Number.isFinite(ex) || !Number.isFinite(ey) || !Number.isFinite(ew)) {
    throw new RangeError("epipole is not finite");
  }
  const cx = (width - 1) / 2;
  const cy = (height - 1) / 2;
  let dx: number;
  let dy: number;
  let atInfinity = false;
  if (Math.abs(ew) <= 1e-10) {
    atInfinity = true;
    dx = ex;
    dy = ey;
  } else {
    dx = ex / ew - cx;
    dy = ey / ew - cy;
  }
  const distance = Math.hypot(dx, dy);
  if (!(distance > 1e-10) || !Number.isFinite(distance)) {
    throw new RangeError("epipole is degenerate for rectification");
  }
  const cos = dx / distance;
  const sin = dy / distance;
  const centering = new Float64Array([
    1,
    0,
    -cx,
    0,
    1,
    -cy,
    0,
    0,
    1,
  ]);
  const uncentering = new Float64Array([
    1,
    0,
    cx,
    0,
    1,
    cy,
    0,
    0,
    1,
  ]);
  const rotation = new Float64Array([
    cos,
    sin,
    0,
    -sin,
    cos,
    0,
    0,
    0,
    1,
  ]);
  let homography: Float64Array;
  if (atInfinity) {
    homography = multiply3(
      multiply3(uncentering, rotation),
      centering,
    );
  } else {
    const projective = new Float64Array([
      1,
      0,
      0,
      0,
      1,
      0,
      -1 / distance,
      0,
      1,
    ]);
    homography = multiply3(
      multiply3(uncentering, projective),
      multiply3(rotation, centering),
    );
  }
  let norm = 0;
  for (let index = 0; index < 9; index++) {
    norm += (homography[index] as number) ** 2;
  }
  norm = Math.sqrt(norm);
  if (!(norm > 0)) {
    throw new RangeError("cannot build rectifying homography");
  }
  for (let index = 0; index < 9; index++) {
    homography[index] = (homography[index] as number) / norm;
  }
  return homography;
}

function solveLinear3(
  matrix: Float64Array,
  rhs: Float64Array,
): Float64Array | undefined {
  const a = new Float64Array(matrix);
  const b = new Float64Array(rhs);
  for (let column = 0; column < 3; column++) {
    let pivotRow = column;
    let pivotMagnitude = Math.abs(a[column * 3 + column] as number);
    for (let row = column + 1; row < 3; row++) {
      const magnitude = Math.abs(a[row * 3 + column] as number);
      if (magnitude > pivotMagnitude) {
        pivotMagnitude = magnitude;
        pivotRow = row;
      }
    }
    if (!(pivotMagnitude > 1e-15) || !Number.isFinite(pivotMagnitude)) {
      return undefined;
    }
    if (pivotRow !== column) {
      for (let k = 0; k < 3; k++) {
        const temp = a[column * 3 + k] as number;
        a[column * 3 + k] = a[pivotRow * 3 + k] as number;
        a[pivotRow * 3 + k] = temp;
      }
      const tempRhs = b[column] as number;
      b[column] = b[pivotRow] as number;
      b[pivotRow] = tempRhs;
    }
    const pivot = a[column * 3 + column] as number;
    for (let row = column + 1; row < 3; row++) {
      const factor = (a[row * 3 + column] as number) / pivot;
      if (factor === 0) {
        continue;
      }
      for (let k = column; k < 3; k++) {
        a[row * 3 + k] =
          (a[row * 3 + k] as number) -
          factor * (a[column * 3 + k] as number);
      }
      b[row] = (b[row] as number) - factor * (b[column] as number);
    }
  }
  const result = new Float64Array(3);
  for (let row = 2; row >= 0; row--) {
    let sum = b[row] as number;
    for (let column = row + 1; column < 3; column++) {
      sum -= (a[row * 3 + column] as number) * (result[column] as number);
    }
    const diagonal = a[row * 3 + row] as number;
    if (!(Math.abs(diagonal) > 1e-15)) {
      return undefined;
    }
    result[row] = sum / diagonal;
  }
  return result;
}

function uncalibratedRectification(
  width: number,
  height: number,
  geometry: GeometryResult,
): {
  homographyLeft: Float64Array;
  homographyRight: Float64Array;
} {
  const fundamental = geometry.model;
  let svd: SVDFactorization;
  try {
    svd = new SVDFactorization(new DenseMatrix(3, 3, fundamental), {
      full: true,
    });
  } catch {
    throw new RangeError("fundamental matrix is degenerate");
  }
  const u = svd.u().toArray();
  const v = svd.v().toArray();
  const epipoleLeft: [number, number, number] = [
    v[2] as number,
    v[5] as number,
    v[8] as number,
  ];
  const epipoleRight: [number, number, number] = [
    u[2] as number,
    u[5] as number,
    u[8] as number,
  ];
  const homographyRight = epipolarHomography(epipoleRight, width, height);
  const inverseRight = invert3(homographyRight);
  if (inverseRight === undefined) {
    throw new RangeError("right rectifying homography is singular");
  }
  const rightNormalized = multiply3(transpose3(inverseRight), fundamental);
  const matrixA = new DenseMatrix(
    2,
    3,
    new Float64Array([
      rightNormalized[3] as number,
      rightNormalized[4] as number,
      rightNormalized[5] as number,
      rightNormalized[6] as number,
      rightNormalized[7] as number,
      rightNormalized[8] as number,
    ]),
  );
  let svdA: SVDFactorization;
  try {
    svdA = new SVDFactorization(matrixA, { full: true });
  } catch {
    throw new RangeError("fundamental matrix is degenerate");
  }
  const singular = svdA.singularValues();
  const s0 = singular[0] as number;
  const s1 = singular[1] as number;
  if (!(s0 > 1e-15) || !(s1 > 1e-15)) {
    throw new RangeError("fundamental matrix is degenerate");
  }
  const ua = svdA.u().toArray();
  const va = svdA.v().toArray();
  const m0: [number, number, number] = [
    va[2] as number,
    va[5] as number,
    va[8] as number,
  ];
  const pseudoinverseColumn = (
    target0: number,
    target1: number,
  ): [number, number, number] => {
    const c0 =
      (ua[0] as number) * target0 + (ua[2] as number) * target1;
    const c1 =
      (ua[1] as number) * target0 + (ua[3] as number) * target1;
    const k0 = c0 / s0;
    const k1 = c1 / s1;
    return [
      (va[0] as number) * k0 + (va[1] as number) * k1,
      (va[3] as number) * k0 + (va[4] as number) * k1,
      (va[6] as number) * k0 + (va[7] as number) * k1,
    ];
  };
  const m1 = pseudoinverseColumn(0, 1);
  const m2 = pseudoinverseColumn(-1, 0);
  const m = new Float64Array([
    m0[0],
    m1[0],
    m2[0],
    m0[1],
    m1[1],
    m2[1],
    m0[2],
    m1[2],
    m2[2],
  ]);
  const baseLeft = invert3(m);
  if (baseLeft === undefined) {
    throw new RangeError("left rectifying homography is singular");
  }
  // The first row of H_L is free while the epipolar line structure is fixed.
  // Choose it by least squares so rectified inlier x-coordinates match the
  // right image's rectified x-coordinates (minimizing horizontal disparity).
  const normal = new Float64Array(9);
  const rhs = new Float64Array(3);
  let equationCount = 0;
  const addEquation = (px: number, py: number, targetX: number): void => {
    const denominator =
      (baseLeft[6] as number) * px +
      (baseLeft[7] as number) * py +
      (baseLeft[8] as number);
    if (!(Math.abs(denominator) > 1e-9)) {
      return;
    }
    const rowX = px / denominator;
    const rowY = py / denominator;
    const rowW = 1 / denominator;
    const row = [rowX, rowY, rowW];
    for (let a = 0; a < 3; a++) {
      rhs[a] = (rhs[a] as number) + (row[a] as number) * targetX;
      for (let b = 0; b < 3; b++) {
        normal[a * 3 + b] =
          (normal[a * 3 + b] as number) +
          (row[a] as number) * (row[b] as number);
      }
    }
    equationCount++;
  };
  if (
    geometry.matches !== undefined &&
    geometry.keypointA !== undefined &&
    geometry.keypointB !== undefined
  ) {
    const matches = geometry.matches;
    const keypointA = geometry.keypointA;
    const keypointB = geometry.keypointB;
    for (const index of geometry.inliers) {
      const qa = matches.queryIndex[index] as number;
      const tb = matches.trainIndex[index] as number;
      if (
        qa < 0 ||
        qa >= keypointA.size ||
        tb < 0 ||
        tb >= keypointB.size
      ) {
        continue;
      }
      const ka = keypointA.get(qa);
      const kb = keypointB.get(tb);
      const rightPoint = applyHomography(homographyRight, kb.x, kb.y);
      if (rightPoint === undefined) {
        continue;
      }
      addEquation(ka.x, ka.y, rightPoint[0]);
    }
  }
  if (equationCount < 3) {
    // Fallback: keep the original image's horizontal framing.
    const columns = 4;
    const rows = 4;
    for (let row = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++) {
        const px = (column * (width - 1)) / (columns - 1);
        const py = (row * (height - 1)) / (rows - 1);
        addEquation(px, py, px);
      }
    }
  }
  for (let index = 0; index < 3; index++) {
    normal[index * 3 + index] =
      (normal[index * 3 + index] as number) + 1e-9;
  }
  const fitted = solveLinear3(normal, rhs);
  if (fitted !== undefined) {
    baseLeft[0] = fitted[0] as number;
    baseLeft[1] = fitted[1] as number;
    baseLeft[2] = fitted[2] as number;
  }
  let norm = 0;
  for (let index = 0; index < 9; index++) {
    norm += (baseLeft[index] as number) ** 2;
  }
  norm = Math.sqrt(norm);
  if (!(norm > 0) || !Number.isFinite(norm)) {
    throw new RangeError("cannot construct rectifying homographies");
  }
  for (let index = 0; index < 9; index++) {
    baseLeft[index] = (baseLeft[index] as number) / norm;
  }
  const testPoint: [number, number, number] = [width / 2, height / 2, 1];
  const mappedLeft = applyHomography(baseLeft, testPoint[0], testPoint[1]);
  const mappedRight = applyHomography(homographyRight, testPoint[0], testPoint[1]);
  if (
    mappedLeft === undefined ||
    mappedRight === undefined ||
    !Number.isFinite(mappedLeft[0]) ||
    !Number.isFinite(mappedLeft[1]) ||
    !Number.isFinite(mappedRight[0]) ||
    !Number.isFinite(mappedRight[1])
  ) {
    throw new RangeError("cannot construct rectifying homographies");
  }
  return { homographyLeft: baseLeft, homographyRight };
}

function validateGeometryValue(geometry: unknown): GeometryResult {
  if (
    geometry === null ||
    typeof geometry !== "object" ||
    Array.isArray(geometry)
  ) {
    throw new TypeError("geometry must be a GeometryResult");
  }
  const candidate = geometry as Partial<GeometryResult>;
  if (candidate.kind !== "homography" && candidate.kind !== "fundamental" && candidate.kind !== "essential") {
    throw new TypeError("geometry must carry a valid model kind");
  }
  if (!(candidate.model instanceof Float64Array) || candidate.model.length !== 9) {
    throw new TypeError("geometry.model must be a Float64Array of length 9");
  }
  if (candidate.inliers === undefined || candidate.matches === undefined) {
    // Rectification can still operate on model-only geometry, but validation is
    // strict enough to catch the common mistakes.
  }
  return geometry as GeometryResult;
}

/**
 * Rectifies an image pair either from a calibrated essential geometry
 * (Fusiello–Trucco–Verri, shared intrinsics) or from a fundamental matrix
 * (Hartley epipolar rectification). Returns warped float32 images, validity
 * masks, homographies, and the inlier vertical RMS error.
 */
export function rectify(
  left: Raster,
  right: Raster,
  geometry: GeometryResult,
  options: RectifyOptions = {},
): RectifiedPair {
  if (!(left instanceof Raster)) {
    throw new TypeError("left must be a Raster");
  }
  if (!(right instanceof Raster)) {
    throw new TypeError("right must be a Raster");
  }
  if (left.width !== right.width || left.height !== right.height) {
    throw new RangeError("left and right rasters must have the same size");
  }
  const input = assertOptionsObject(options);
  const geometryValue = validateGeometryValue(geometry);
  if (geometryValue.kind === "homography") {
    throw new RangeError("rectification requires a fundamental or essential model");
  }
  let intrinsics: [PinholeIntrinsics, PinholeIntrinsics] | undefined;
  const rawIntrinsics = input.intrinsics ?? geometryValue.intrinsics;
  if (rawIntrinsics !== undefined) {
    if (!Array.isArray(rawIntrinsics) || rawIntrinsics.length !== 2) {
      throw new TypeError("intrinsics must be a pair of camera intrinsics");
    }
    const leftCamera = new PinholeCamera(rawIntrinsics[0] as PinholeIntrinsics);
    const rightCamera = new PinholeCamera(rawIntrinsics[1] as PinholeIntrinsics);
    intrinsics = [
      {
        fx: leftCamera.fx,
        fy: leftCamera.fy,
        cx: leftCamera.cx,
        cy: leftCamera.cy,
        skew: leftCamera.skew,
      },
      {
        fx: rightCamera.fx,
        fy: rightCamera.fy,
        cx: rightCamera.cx,
        cy: rightCamera.cy,
        skew: rightCamera.skew,
      },
    ];
  }
  const width = left.width;
  const height = left.height;
  let homographyLeft: Float64Array;
  let homographyRight: Float64Array;
  let kind: "calibrated" | "uncalibrated";
  let cameraLeft: PinholeCamera | undefined;
  let cameraRight: PinholeCamera | undefined;
  let baseline: number | undefined;
  let leftRotation: Float64Array | undefined;
  let poseRight: SE3 | undefined;
  let originalLeftPose: SE3 | undefined;
  let sharedIntrinsics: PinholeIntrinsics | undefined;
  if (geometryValue.kind === "essential") {
    if (intrinsics === undefined) {
      throw new RangeError(
        "calibrated rectification requires intrinsics (options or geometry)",
      );
    }
    const result = calibratedRectification(
      width,
      height,
      geometryValue,
      intrinsics,
    );
    homographyLeft = result.homographyLeft;
    homographyRight = result.homographyRight;
    kind = "calibrated";
    cameraLeft = result.cameraLeft;
    cameraRight = result.cameraRight;
    baseline = result.baseline;
    leftRotation = result.rotation;
    poseRight = result.poseRight;
    originalLeftPose = result.originalLeftPose;
    sharedIntrinsics = result.sharedIntrinsics;
  } else {
    const result = uncalibratedRectification(width, height, geometryValue);
    homographyLeft = result.homographyLeft;
    homographyRight = result.homographyRight;
    kind = "uncalibrated";
    if (intrinsics !== undefined) {
      cameraLeft = new PinholeCamera(intrinsics[0], { width, height });
      cameraRight = new PinholeCamera(intrinsics[1], { width, height });
    }
  }
  const warpedLeft = warpImage(left, homographyLeft, width, height);
  const warpedRight = warpImage(right, homographyRight, width, height);
  const verticalError = inlierCoordinateRms(
    geometryValue,
    homographyLeft,
    homographyRight,
  );
  const intrinsicsOut =
    kind === "calibrated" && sharedIntrinsics !== undefined
      ? ([
          { ...sharedIntrinsics },
          { ...sharedIntrinsics },
        ] as [PinholeIntrinsics, PinholeIntrinsics])
      : intrinsics;
  const pair: RectifiedPair = {
    left: warpedLeft.image,
    right: warpedRight.image,
    leftImage: warpedLeft.image,
    rightImage: warpedRight.image,
    validityLeft: warpedLeft.valid,
    validityRight: warpedRight.valid,
    leftValid: warpedLeft.valid,
    rightValid: warpedRight.valid,
    homographyLeft,
    homographyRight,
    HLeft: homographyLeft,
    HRight: homographyRight,
    H_L: homographyLeft,
    H_R: homographyRight,
    homographyL: homographyLeft,
    homographyR: homographyRight,
    kind,
    verticalError,
    verticalRms: verticalError,
    width,
    height,
    intrinsics: intrinsicsOut,
    cameraLeft,
    cameraRight,
    baseline,
    leftRotation,
    poseRight,
    originalLeftPose,
  };
  return pair;
}

export { geometryResidual };
