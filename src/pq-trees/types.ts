import type { Edge } from "../graphs/index.ts";
import type { PlanarGraph } from "../pslg/index.ts";

/**
 * Family of permutations over the universe `[0, universe)` that a PQ or PC
 * tree represents. The tree is not a `Container`: it represents a set of
 * orderings of the elements, not the elements themselves.
 */
export interface ConsecutiveTree {
  /** Number of elements in the universe. */
  readonly universe: number;
  /** Total number of admissible frontiers (linear permutations). */
  readonly permutationCount: bigint;
  /** `'pq'` for linear consecutiveness, `'pc'` for circular consecutiveness. */
  readonly kind: "pq" | "pc";
  /**
   * Restricts the represented permutations to those in which `subset` is
   * consecutive (circularly consecutive for PC trees). Returns `false` and
   * leaves the tree null when no permutation remains.
   */
  reduce(subset: Iterable<number>): boolean;
  /** One currently permitted permutation, or an empty array when the tree is null. */
  frontier(): number[];
  /** True once a reduction has shown that no permutation remains. */
  isNull(): boolean;
  /** Returns `true` or a description of the first invariant violation. */
  validate(): true | string;
}

/** Options for `PQTree`. `fixedExtreme` is used internally by `PCTree`. */
export interface PQTreeOptions {
  /**
   * Pins one element to an extreme of every frontier. This is an internal
   * construction detail: public callers should omit it.
   */
  fixedExtreme?: number;
}

/** Result of `testPlanarity`. */
export interface PlanarityResult {
  planar: boolean;
  /** Combinatorial embedding (rotation system, no meaningful coordinates). */
  embedding?: PlanarGraph;
  /** A Kuratowski subdivision when the graph is not planar (best effort). */
  obstruction?: Edge[];
}
