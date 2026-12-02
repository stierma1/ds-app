/**
 * Floating-point error budget used by `validate()` in the aggregate trees.
 *
 * A stored aggregate and the value `validate()` recomputes from the base values reach the same sum
 * through different sequences of additions, so with fractional data they can differ by rounding.
 * The budget records the total absolute magnitude (`mass`) of every number the structure has folded
 * in, plus the number of mutations. Each rounding error is at most `EPSILON` times an intermediate
 * value, and every intermediate value is bounded by `mass`, so the two results can differ by at most
 * about `EPSILON * mass * (operations + depth)`.
 *
 * When every number seen is a safe integer and `mass` stays within `Number.MAX_SAFE_INTEGER`, every
 * intermediate sum is exact, so the comparison is exact and any corruption is reported.
 */
export class NumericErrorBudget {
  private _mass = 0;
  private _operations = 0;
  private _integral = true;

  /** O(1): forgets every recorded number, as after a rebuild. */
  reset(): void {
    this._mass = 0;
    this._operations = 0;
    this._integral = true;
  }

  /**
   * O(1): records one folded number. `weight` is how many elements it is applied to, as for a lazy
   * range update. Non-numeric values are ignored.
   */
  record(value: unknown, weight = 1): void {
    if (typeof value !== "number") {
      return;
    }
    if (!Number.isSafeInteger(value)) {
      this._integral = false;
    }
    if (Number.isFinite(value)) {
      this._mass += Math.abs(value) * weight;
    }
  }

  /** O(1): counts one mutation; each can add one rounding step to a stored aggregate. */
  countOperation(): void {
    this._operations++;
  }

  /**
   * O(1): compares a stored aggregate with its recomputed value. Integer data that stayed within
   * the safe range compare exactly; otherwise the difference must fit the rounding budget for a
   * structure of the given `depth`. NaN equals NaN; other values use `Object.is`.
   */
  equal(expected: unknown, actual: unknown, depth: number): boolean {
    if (typeof expected !== "number" || typeof actual !== "number") {
      return Object.is(expected, actual);
    }
    if (expected === actual) {
      return true;
    }
    if (Number.isNaN(expected) || Number.isNaN(actual)) {
      return Number.isNaN(expected) && Number.isNaN(actual);
    }
    if (!Number.isFinite(expected) || !Number.isFinite(actual)) {
      return false;
    }
    if (
      this._integral &&
      this._mass <= Number.MAX_SAFE_INTEGER &&
      Number.isSafeInteger(expected) &&
      Number.isSafeInteger(actual)
    ) {
      return false;
    }
    const magnitude = Math.max(
      this._mass,
      Math.abs(expected),
      Math.abs(actual),
      Number.MIN_VALUE,
    );
    const steps = this._operations + depth + 2;
    return Math.abs(expected - actual) <= 4 * Number.EPSILON * steps * magnitude;
  }
}
