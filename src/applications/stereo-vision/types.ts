import type { PinholeIntrinsics } from "../../reconstruction/index.ts";
import type { KeypointSet, ScaleSpacePyramid, ScaleSpaceOptions, DescribeOptions } from "../../vision/index.ts";

export type CameraIntrinsics = PinholeIntrinsics;

export type GeometryModel = "homography" | "fundamental" | "essential";

export type RansacSampler = "ransac" | "prosac";

export interface DetectOptions {
  maxKeypoints?: number;
  contrastThreshold?: number;
  edgeThreshold?: number;
  suppression?: "none" | "grid" | "adaptive";
  pyramid?: ScaleSpaceOptions;
}

export interface MatchOptions {
  index?: "hnsw" | "kd-forest" | "ivfpq" | "linear" | "mih";
  ratio?: number;
  crossCheck?: boolean;
  budget?: number;
  seed?: number;
}

export interface MatchStatistics {
  candidates: number;
  ratioSurvivors: number;
  crossCheckSurvivors: number;
  mutualSurvivors: number;
  kept: number;
  queries: number;
  distanceEvaluations: number;
  ratio: number;
  crossCheck: boolean;
  index: string;
}

export interface MatchRecord {
  queryIndex: number;
  trainIndex: number;
  distance: number;
  ratio: number;
}

export interface GeometryOptions {
  model: GeometryModel;
  sampler?: RansacSampler;
  threshold?: number;
  confidence?: number;
  maxIterations?: number;
  localOptimization?: boolean;
  seed?: number;
  intrinsics?: [CameraIntrinsics, CameraIntrinsics] | readonly [CameraIntrinsics, CameraIntrinsics];
}

export type GeometryStatus = "converged" | "degenerate" | "breakdown";

export interface GeometryResult {
  readonly kind: GeometryModel;
  readonly type: GeometryModel;
  readonly modelKind: GeometryModel;
  readonly model: Float64Array;
  readonly matrix: Float64Array;
  readonly inlierCount: number;
  readonly H?: Float64Array;
  readonly F?: Float64Array;
  readonly E?: Float64Array;
  readonly inliers: import("../../sets/index.ts").BitSet;
  readonly inlierRatio: number;
  readonly iterations: number;
  readonly rms: number;
  readonly residualRms: number;
  readonly status: GeometryStatus;
  readonly pose?: import("../../vision/index.ts").SE3;
  readonly matches?: import("./matching.ts").MatchSet;
  readonly keypointA?: KeypointSet;
  readonly keypointB?: KeypointSet;
  readonly intrinsics?: readonly [CameraIntrinsics, CameraIntrinsics];
  readonly points?: Float64Array;
  readonly refined?: boolean;
  readonly bundleIterations?: number;
}

export interface RectifyOptions {
  intrinsics?: readonly [CameraIntrinsics, CameraIntrinsics];
}

export interface RectifiedPair {
  readonly left: import("../../vision/index.ts").Raster;
  readonly right: import("../../vision/index.ts").Raster;
  readonly leftImage: import("../../vision/index.ts").Raster;
  readonly rightImage: import("../../vision/index.ts").Raster;
  readonly validityLeft: import("../../vision/index.ts").Raster;
  readonly validityRight: import("../../vision/index.ts").Raster;
  readonly leftValid: import("../../vision/index.ts").Raster;
  readonly rightValid: import("../../vision/index.ts").Raster;
  readonly homographyLeft: Float64Array;
  readonly homographyRight: Float64Array;
  readonly HLeft: Float64Array;
  readonly HRight: Float64Array;
  readonly H_L: Float64Array;
  readonly H_R: Float64Array;
  readonly homographyL: Float64Array;
  readonly homographyR: Float64Array;
  readonly kind: "calibrated" | "uncalibrated";
  readonly verticalError: number;
  readonly verticalRms: number;
  readonly width: number;
  readonly height: number;
  readonly intrinsics?: readonly [PinholeIntrinsics, PinholeIntrinsics];
  readonly cameraLeft?: import("../../reconstruction/index.ts").PinholeCamera;
  readonly cameraRight?: import("../../reconstruction/index.ts").PinholeCamera;
  readonly baseline?: number;
  readonly leftRotation?: Float64Array;
  readonly poseRight?: import("../../vision/index.ts").SE3;
  readonly originalLeftPose?: import("../../vision/index.ts").SE3;
}

export interface StereoOptions {
  method?: "block-sad" | "block-zncc" | "sgm" | "graph-cut" | "belief-propagation";
  minDisparity?: number;
  disparities?: number;
  cost?: "census" | "sad" | "zncc";
  window?: number;
  P1?: number;
  P2?: number;
  paths?: 4 | 8 | 16;
  uniqueness?: number;
  leftRightCheck?: boolean;
  speckleSize?: number;
  fillHoles?: boolean;
  adaptiveP2?: boolean;
  median?: boolean;
  confidence?: boolean;
  cycles?: number;
  levels?: number;
  iterations?: number;
}

export interface DisparityStats {
  readonly method: string;
  readonly cost: string;
  readonly width: number;
  readonly height: number;
  readonly disparities: number;
  readonly minDisparity: number;
  readonly validPixels: number;
  readonly invalidPixels: number;
  readonly density: number;
  readonly validRatio: number;
  readonly meanDisparity: number;
  readonly elapsedMs: number;
  readonly durationMs: number;
  readonly leftRightRejected: number;
  readonly speckleRejected: number;
  readonly filled: number;
}

export interface DisparityResult {
  readonly disparity: import("../../vision/index.ts").Raster;
  readonly confidence?: import("../../vision/index.ts").Raster;
  readonly stats: DisparityStats;
  readonly method: string;
  readonly cost: string;
}

export interface BundleAdjustOptions {
  iterations?: number;
  huber?: number;
}

export interface SolverView {
  readonly id: string;
  readonly image: import("../../vision/index.ts").Raster;
  readonly intrinsics?: CameraIntrinsics;
  readonly keypoints?: KeypointSet;
  readonly descriptors?: import("../../vision/index.ts").DescriptorMatrix | import("../../vision/index.ts").BinaryDescriptorSet;
  readonly pyramid?: ScaleSpacePyramid;
  readonly featureOptions?: DetectOptions & DescribeOptions;
}

export interface FuseOptions {
  voxelSize?: number;
  truncation?: number;
  baseline?: number;
  refine?: boolean;
}

export interface FuseResult {
  readonly mesh: import("../../reconstruction/index.ts").TriangleMesh;
  readonly volume: import("../../reconstruction/index.ts").TSDFVolume;
  readonly poses: Map<string, import("../../vision/index.ts").SE3>;
}
