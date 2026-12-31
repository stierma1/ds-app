export {
  ImageMatcher,
  ImageMatcher as ImageMatchingSolver,
  ImageMatcher as ImageMatching,
  ImageMatcher as ImageMatchSolver,
} from "./solver.ts";
export {
  extractImageSignature,
  validateSignature,
  cloneSignature,
} from "./features.ts";
export {
  compareSignatures,
  matchSignatures,
  resolveMatchOptions,
  resolveVerifyOptions,
} from "./matching.ts";
export { rankSignatures } from "./solver.ts";
export type {
  FeatureOptions,
  ImageSignature,
  MatcherDescriptor,
  MatchOptions,
  VerifyOptions,
  QueryOptions,
  MatchScore,
  ImageMatch,
  QueryStats,
  QueryResult,
} from "./types.ts";
