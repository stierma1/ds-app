import type {
  BinaryDescriptorSet,
  DescribeOptions,
  DescriptorKind,
  DescriptorMatrix,
  KeypointSet,
  Raster,
  ScaleSpaceOptions,
} from "../../vision/index.ts";

export type MatcherDescriptor = DescriptorMatrix | BinaryDescriptorSet;

export interface FeatureOptions {
  maxDimension?: number;
  maxKeypoints?: number;
  contrastThreshold?: number;
  edgeThreshold?: number;
  suppression?: "none" | "grid" | "adaptive";
  kind?: DescriptorKind;
  seed?: number;
  pyramid?: ScaleSpaceOptions;
  describe?: DescribeOptions;
}

export interface ImageSignature {
  readonly id: string;
  readonly width: number;
  readonly height: number;
  readonly kind: DescriptorKind;
  readonly keypoints: KeypointSet;
  readonly descriptors: MatcherDescriptor;
}

export interface MatchOptions {
  index?: "hnsw" | "kd-forest" | "ivfpq" | "linear" | "mih";
  ratio?: number;
  crossCheck?: boolean;
  consistent?: boolean;
  maxAngleDelta?: number;
  maxScaleRatio?: number;
  budget?: number;
  seed?: number;
}

export interface VerifyOptions {
  method?: "homography" | "similarity" | "hough" | "none";
  threshold?: number;
  confidence?: number;
  maxIterations?: number;
  minInliers?: number;
  minInlierRatio?: number;
  coverageGrid?: number;
  houghBins?: [number, number, number, number];
  seed?: number;
}

export interface QueryOptions extends FeatureOptions, MatchOptions, VerifyOptions {
  topK?: number;
  candidates?: number;
  retrieval?: "auto" | "vocabulary" | "exhaustive";
  minQuality?: number;
  vocabulary?: {
    branching?: number;
    depth?: number;
    iterations?: number;
    sample?: number;
  };
}

export interface MatchScore {
  quality: number;
  inliers: number;
  matches: number;
  ratioMatches: number;
  mutualMatches: number;
  inlierRatio: number;
  coverage: number;
  residualRms: number;
}

export interface ImageMatch {
  id: string;
  verified: boolean;
  score: MatchScore;
  transform?: Float64Array;
  model?: "homography" | "similarity";
  inlierPairs?: { query: Int32Array; target: Int32Array };
}

export interface QueryStats {
  retrieval: "exhaustive" | "vocabulary";
  librarySize: number;
  candidatesEvaluated: number;
  queryKeypoints: number;
  distanceEvaluations: number;
  featureMs: number;
  matchMs: number;
  verifyMs: number;
  rankMs: number;
}

export interface QueryResult {
  matches: ImageMatch[];
  stats: QueryStats;
}

export type ImageRaster = Raster;
