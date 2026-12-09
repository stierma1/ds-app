import type { AggregateOptions, DynamicTreeOptions } from "./types.ts";

/** Validated aggregate callbacks plus the equality used by `validate()`. */
export interface ResolvedAggregate<T, A> {
  measure: (value: T) => A;
  combine: (x: A, y: A) => A;
  identity: A;
  apply: ((aggregate: A, delta: A, count: number) => A) | undefined;
  equals: (x: A, y: A) => boolean;
  inverse: ((value: A) => A) | undefined;
}

/** O(1): validates the constructor options and freezes the resolved callbacks. */
export function resolveAggregate<T, A>(
  options: DynamicTreeOptions<T, A> | undefined,
  name: string,
): ResolvedAggregate<T, A> {
  if (options === undefined || options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires aggregate options`);
  }
  if (!("identity" in options)) {
    throw new TypeError(`${name}.identity is required`);
  }
  if (typeof options.measure !== "function") {
    throw new TypeError(`${name}.measure must be a function`);
  }
  if (typeof options.combine !== "function") {
    throw new TypeError(`${name}.combine must be a function`);
  }
  if (options.apply !== undefined && typeof options.apply !== "function") {
    throw new TypeError(`${name}.apply must be a function`);
  }
  if (options.equals !== undefined && typeof options.equals !== "function") {
    throw new TypeError(`${name}.equals must be a function`);
  }
  if (options.inverse !== undefined && typeof options.inverse !== "function") {
    throw new TypeError(`${name}.inverse must be a function`);
  }
  const equals = options.equals ?? Object.is;
  let inferredInverse: ((value: A) => A) | undefined;
  if (options.inverse === undefined && options.identity === 0) {
    try {
      const sample = options.combine as unknown as (
        x: number,
        y: number,
      ) => number;
      if (
        sample(0, 7) === 7 &&
        sample(1, 1) === 2 &&
        sample(2, 3) === 5 &&
        sample(-1, 1) === 0
      ) {
        inferredInverse = (value: A): A =>
          (-(value as unknown as number) as unknown as A);
      }
    } catch {
      inferredInverse = undefined;
    }
  }
  const inverse = options.inverse ?? inferredInverse;
  return {
    measure: options.measure,
    combine: options.combine,
    identity: options.identity,
    apply: options.apply,
    equals,
    inverse,
  };
}

/** O(1): combines three aggregates in sequence. */
export function combine3<A>(
  combine: (x: A, y: A) => A,
  identity: A,
  left: A,
  middle: A,
  right: A,
): A {
  return combine(combine(left, middle), right) as A;
}

/** O(k·apply): applies a chronological list of lazy deltas to one aggregate. */
export function applyDeltas<A>(
  apply: (aggregate: A, delta: A, count: number) => A,
  aggregate: A,
  deltas: readonly A[],
  count: number,
): A {
  let result = aggregate;
  for (const delta of deltas) {
    result = apply(result, delta, count);
  }
  return result;
}

/** O(1): the empty identity summary for an aggregate. */
export function emptyAggregate<A>(identity: A): A {
  return identity;
}
