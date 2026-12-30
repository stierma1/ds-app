import type { Container } from "../core/index.ts";
import type { BinaryDescriptorSet, DescriptorMatrix } from "./features.ts";

export type DescriptorMetric = "l2" | "l2squared" | "cosine" | "hamming";

export interface DescriptorMatch<T> {
  index: number;
  value: T;
  distance: number;
}

export interface DescriptorSearchOptions {
  k?: number;
  maxDistance?: number;
  budget?: number;
}

export interface DescriptorIndexStats {
  readonly distanceEvaluations: number;
  readonly queries: number;
}

export interface DescriptorIndex<T> extends Container<DescriptorMatch<T>> {
  readonly dimensions: number;
  readonly metric: DescriptorMetric;
  readonly exact: boolean;
  insert(descriptor: ArrayLike<number> | Uint32Array, value: T): number;
  build(
    descriptors: DescriptorMatrix | BinaryDescriptorSet,
    values?: Iterable<T>,
  ): void;
  delete(index: number): boolean;
  knn(
    query: ArrayLike<number> | Uint32Array,
    options?: DescriptorSearchOptions,
  ): DescriptorMatch<T>[];
  knnBatch(
    queries: DescriptorMatrix | BinaryDescriptorSet,
    options?: DescriptorSearchOptions,
  ): DescriptorMatch<T>[][];
  radius(
    query: ArrayLike<number> | Uint32Array,
    radius: number,
    options?: { budget?: number },
  ): DescriptorMatch<T>[];
  stats(): DescriptorIndexStats;
  resetStats(): void;
}

export interface LinearDescriptorIndexOptions {
  dimensions: number;
  metric?: DescriptorMetric;
}

export interface RandomizedKdForestOptions {
  dimensions: number;
  metric?: "l2" | "l2squared" | "cosine";
  trees?: number;
  leafSize?: number;
  topVarianceDims?: number;
  checks?: number;
  seed?: number;
}

export interface HNSWIndexOptions {
  dimensions: number;
  metric?: "l2" | "l2squared" | "cosine";
  M?: number;
  efConstruction?: number;
  efSearch?: number;
  seed?: number;
}

export interface IVFPQIndexOptions {
  dimensions: number;
  metric?: "l2" | "l2squared" | "cosine";
  nlist?: number;
  subquantizers?: number;
  bits?: number;
  nprobe?: number;
  rerank?: number;
  trainIterations?: number;
  seed?: number;
}

export interface MultiIndexHashOptions {
  bits: number;
  substrings?: number;
}

export interface VocabularyTreeOptions {
  branching: number;
  depth: number;
  metric?: "l2" | "hamming";
  seed?: number;
}
