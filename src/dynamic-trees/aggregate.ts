import type { DynamicTreeOptions } from "./types.ts";

/** Validated aggregate callbacks plus the equality used by `validate()`. */
export interface ResolvedAggregate<T, A> {
  measure: (value: T) => A;
  combine: (x: A, y: A) => A;
  identity: A;
  apply: ((aggregate: A, delta: A, count: number) => A) | undefined;
  compose: ((first: A, second: A) => A) | undefined;
  equals: (x: A, y: A) => boolean;
  inverse: ((value: A) => A) | undefined;
}

/** O(1): validates the constructor options and returns the resolved callbacks. */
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
  for (const key of ["apply", "compose", "equals", "inverse"] as const) {
    if (options[key] !== undefined && typeof options[key] !== "function") {
      throw new TypeError(`${name}.${key} must be a function`);
    }
  }
  if (options.compose !== undefined && options.apply === undefined) {
    throw new TypeError(`${name}.compose requires apply`);
  }
  return {
    measure: options.measure,
    combine: options.combine,
    identity: options.identity,
    apply: options.apply,
    compose: options.compose,
    equals: options.equals ?? sameValueZero,
    inverse: options.inverse,
  };
}

/** SameValueZero: `NaN` equals itself and `-0` equals `0` (a lazy scale can produce `-0`). */
function sameValueZero<A>(x: A, y: A): boolean {
  return x === y || (x !== x && y !== y);
}

/** O(1): combines three aggregates in sequence. */
export function combine3<A>(
  combine: (x: A, y: A) => A,
  left: A,
  middle: A,
  right: A,
): A {
  return combine(combine(left, middle), right);
}
