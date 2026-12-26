# Part 40 — Calculus: differentiation

**Module:** `ds-app/calculus` · **Source:** `src/calculus/` · **Status:**
differentiation layer implemented; integration/ODE layers proposed in
[`docs/proposals/40-calculus.md`](../proposals/40-calculus.md)

## Scope

Implemented:

- automatic differentiation: `Dual` and truncated `TaylorSeries` jets;
- finite differences: `FiniteDifferenceStencil`, `FiniteDifferencePlan`;
- extrapolation: `RichardsonTable`;
- spectral differentiation: `SpectralDerivative`;
- sampled calculus: `SampledCurve`, `CumulativeIntegral`.

## Common API

```ts
export type CalculusStatus =
  | 'converged' | 'maxIterations' | 'breakdown' | 'stagnated';

export interface DerivativeReport {
  readonly value: number | Float64Array;
  readonly derivative?: number | Float64Array;
  readonly step: number;
  readonly errorEstimate: number | null;
  readonly evaluations: number;
  readonly status: CalculusStatus;
}
```

All implemented structures are immutable after construction (except the
streaming append methods on `CumulativeIntegral`), validate their invariants,
and round-trip through `serialize()` / static `deserialize(json)` with the
core `{ type, version, ... }` envelope. Callbacks are never serialized.

## Automatic differentiation

| Type | Contract | Cost |
|------|----------|------|
| `Dual` | `(value, derivative?)`; arithmetic and elementary chain-rule methods; static helpers; `dualDerivative`/`evaluateDual`/`differentiateDual` | O(1) per operation |
| `TaylorSeries` | `(coefficients, center?)`; coefficients store `f^(k)(a)/k!`; `add`/`sub`/`mul`/`div`/`pow`, `derivative`, `integral`, `derivativeValues`, transcendental functions, `compose`, `shift` | O(d) linear, O(d²) product/quotient/composition |

`Dual` domain violations (division by zero, negative square root, log of a
non-positive value, inverse-trig outside its domain) throw `RangeError`.
`TaylorSeries` operations on two non-constant series with different centers
throw `RangeError`.

## Finite differences

| Type | Contract | Cost |
|------|----------|------|
| `FiniteDifferenceStencil` | `central`/`forward`/`backward`/`oneSided`/`fromOffsets`; `offsets`, `weights`, `derivativeOrder`, `accuracyOrder`, `nodePosition`; `apply(f, x, h?)` or `apply(values, index, h?)`; `scaled(h)` | construction O(s²·d); apply O(s) |
| `FiniteDifferencePlan` | uniform `spacing` (+ optional `size`/`start`/`periodic`) or explicit ascending `nodes`; `apply(values, out?)`, `applyInPlace`, `applyFunction`, `stencilAt` | apply O(n·s); explicit build O(n·s²·d) |

Stencil validation checks the moment conditions
`Σ w_i offset_i^k = k! δ_{k,d}` through degree `d + accuracyOrder - 1`.
Uniform nonperiodic plans select a clamped interior/boundary window per node;
boundary rows are explicit Fornberg one-sided/shifted stencils, not hidden
extrapolation. Periodic plans wrap grid indices modulo `n` and require at least
one full stencil width.

## Richardson tables

`RichardsonTable(valuesOrOptions?, optionsOrOrder?)` builds the triangular
table with base error order `order` (default 2) and refinement `factor`
(default 2, or inferred from `steps`). `get(row, column)` follows
`T[k][m] = T[k][m-1] + (T[k][m-1] - T[k-1][m-1]) / (r^(order·m) - 1)`.
`value`/`best`/`estimate`/`diagonal` is the final diagonal entry;
`diagonals` is all diagonal entries; `add(value, step?)` appends a refinement
level. `RichardsonTable.fromFunction`, `RichardsonTable.derivative`,
`richardsonExtrapolate`, and `richardsonDerivative` provide common entry
points.

## Spectral differentiation

`SpectralDerivative(size | nodes | options, optionsOrLow?, high?)`.
On `size` nodes it uses ascending Chebyshev-Gauss-Lobatto nodes on
`[low, high]` (default `[-1, 1]`), the barycentric Chebyshev differentiation
matrix scaled to the interval, and Clenshaw-Curtis integration weights.
Explicit ascending nodes use a stable general barycentric differentiation
matrix and moment-exact integration weights on the interval. `matrix`/
`differentiationMatrix`/`D` return an independent `DenseMatrix`; `apply`,
`differentiate`, `applyFunction`, `integrate`, and `integrateFunction` operate
on values or callbacks. Cost: build O(n²), apply O(n²), integrate O(n).

## Sampled curves and cumulative integrals

`SampledCurve(nodes, values)` (also `(values, spacing, start?)`,
`(values)`, or `{ nodes, values }`) stores ascending nodes and finite values.
`derivative(optionsOrPlan?)` returns a `SampledCurve` of derivatives using
`FiniteDifferencePlan`; `derivativeValues` returns the raw `Float64Array`;
`integral()`/`integral(method)`/`integral(low, high, method?)` use trapezoid
(default) or Simpson panels (with a cubic 3/8 panel for odd interval counts).
`CumulativeIntegral(nodes, values, options?)` or `(curve, options?)` stores
prefix integrals built by the same local rule; `range(i, j)` is O(1) prefix
subtraction, `integral(low, high)` is a coordinate query, and `extended`/`push`
support streaming histories.

Complexity: sampled derivative O(n·s), direct integral O(n), cumulative build
O(n), index range query O(1), coordinate query O(log n) plus local
interpolation.
