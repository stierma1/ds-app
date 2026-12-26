# Part 40 — Calculus: differentiation and integration

**Module:** `ds-app/calculus` · **Source:** `src/calculus/` · **Status:**
differentiation and integration layers implemented; ODE layer proposed in
[`docs/proposals/40-calculus.md`](../proposals/40-calculus.md)

## Scope

Implemented:

- automatic differentiation: `Dual` and truncated `TaylorSeries` jets;
- finite differences: `FiniteDifferenceStencil`, `FiniteDifferencePlan`;
- extrapolation: `RichardsonTable`;
- spectral differentiation: `SpectralDerivative`;
- sampled calculus: `SampledCurve`, `CumulativeIntegral`;
- integration: unified `QuadratureRule` implementations (`GaussLegendreRule`,
  `GaussKronrodRule`, `NewtonCotesRule`), `CompositeQuadrature`, `RombergTable`,
  `SampledIntegration`, and the existing heap-driven `AdaptiveQuadrature`.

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
streaming append methods on `CumulativeIntegral` and `SampledIntegration`),
validate their invariants, and round-trip through `serialize()` / static
`deserialize(json)` with the core `{ type, version, ... }` envelope. Callbacks
are never serialized.

Integration results use the Part 39 `QuadratureResult` shape:

```ts
export interface QuadratureResult {
  readonly value: number;
  readonly integral: number;
  readonly estimate: number;
  readonly error: number;
  readonly estimatedError: number;
  readonly status: 'converged' | 'maxIterations' | 'breakdown' | 'stagnated';
  readonly iterations: number;
  readonly refinements: number;
  readonly evaluations: number;
  readonly converged: boolean;
  readonly intervals: readonly QuadratureInterval[];
}
```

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

`SampledIntegration(curveOrNodes, valuesOrOptions?, options?)` wraps a
`SampledCurve` or `(nodes, values)` input with a recorded local rule
(`trapezoid` default or `simpson`) and grid assumptions. It exposes `integral`/
`integrate`/`definiteIntegral` overloads, `total`/`value`, `range(i, j)` O(1)
prefix queries, coordinate queries, `extended`/`push`, `assumptions`/
`gridAssumptions` (`{ ascending, uniform, spacing, method, panels }`), and
`validate`/`serialize`. Nonuniform ascending grids are supported; Simpson
panels use local interpolation weights on the supplied nodes.

## Quadrature rules and integration

`QuadratureRule` is the common contract for reusable node/weight tables on the
reference interval `[-1, 1]`: `order`, `n`, `nodeCount`, `exactDegree`, `nodes`,
`weights`, `apply(f, low, high)`, `validate()`, and `serialize()`. The existing
`numeric` `GaussLegendreRule` and `GaussKronrodRule` are re-exported from
`calculus` and share this surface, so `instanceof` checks and results are
identical across subpaths. `AdaptiveQuadrature`, `adaptiveQuadrature`,
`gaussLegendre`, `gaussKronrod`, and their rule factories are also re-exported
from `numeric` rather than forked.

| Type | Contract | Cost |
|------|----------|------|
| `QuadratureRule` | Common interface: `order`/`n`/`nodeCount`, `exactDegree`, `nodes`, `weights`, `apply`, `validate`, `serialize` | apply O(n) |
| `GaussLegendreRule` | Existing numeric rule of order `n ≤ 512`; exact degree `2n − 1`; `apply`, `evaluate`, `integrate` | apply O(n) |
| `GaussKronrodRule` | Existing numeric G7/K15 rule; exact degree 22; `evaluate` reports the embedded Gauss error; `apply` returns the Kronrod value | evaluate O(15) |
| `NewtonCotesRule` | Closed equispaced rule of order 1–10 on `[-1, 1]`; symmetric Vandermonde solve; exact degree `order` for odd order and `order − 1` for even order; `forOrder`/`fromOrder`, `apply`, `evaluate`, `integrate` | construction O(n²); apply O(n) |
| `CompositeQuadrature` | Fixed-budget rule plus equal `panels` (aliases `subdivisions`, `intervals`, `subintervals`, `panelCount`); accepts a rule instance, named rule (`gaussLegendre`, `gaussKronrod`, `newtonCotes`, `trapezoid`, `midpoint`, `simpson`, `simpson38`, `boole`), or options; `integrate`/`evaluate` report per-panel intervals and evaluations; `apply` returns the value | O(panels · rule nodes) |
| `RombergTable` | Repeated trapezoid levels (`2^k` panels by default factor 2) plus a `RichardsonTable` of order 2; `levels`/`maxLevels` default 8; optional `tolerance`/`absoluteTolerance`/`relativeTolerance` enable early stopping when consecutive diagonals agree; `value`/`best`/`integral`/`diagonal`, `get(row, column)`, `table`/`toArray`, `diagonals`, `trapezoids`/`firstColumn`, `steps`, `richardson`, `error`, `status`, `evaluations`, `validate`, serialization | up to r levels: O(r²) storage, O(2^r) evaluations (geometric reuse) |
| `AdaptiveQuadrature` | Re-exported from `numeric`; heap-driven worst-interval-first Gauss–Kronrod refinement with absolute/relative tolerances and interval/refinement/evaluation budgets | existing numeric cost: O(K) evaluations, O(log I) heap work per refinement |
| `SampledIntegration` | Sampled integration over ascending uniform or nonuniform nodes with trapezoid/Simpson local rules; records rule and grid assumptions; O(1) prefix range queries | direct pass O(n), high-order sampled panels O(n·nodes) |

Helper functions: `newtonCotesRule`, `newtonCotes` (rule/direct-integrate
overloads), `compositeQuadrature`, `compositeTrapezoid`, `compositeSimpson`,
`romberg`, `rombergTable`, `quadratureRule`, `isQuadratureRule`, and
`sampledIntegration`.

Validation and errors:

- Reversed bounds (`low > high`) throw `RangeError`; non-finite function values
  or states throw `TypeError`; zero-width intervals integrate to zero with no
  evaluations.
- `NewtonCotesRule` rejects non-integer orders (`TypeError`) and non-positive or
  orders above 10 (`RangeError`); validation checks node/weight counts, strictly
  ascending nodes, weight sum 2, and exact moments through `exactDegree`.
- `CompositeQuadrature` validation checks the wrapped rule and positive integer
  panel count; serialization supports the built-in Gauss–Legendre,
  Gauss–Kronrod, and Newton–Cotes rules and throws `TypeError` for unknown rule
  types.
- `RombergTable` validation checks bounds, positive refinement factor, finite
  trapezoid levels and steps, Richardson row count, and matching first-column
  entries. Without a tolerance option it computes all requested levels; with a
  tolerance it stops when the diagonal error `|T[k,k] − T[k−1,k−1]|` is within
  `max(absoluteTolerance, relativeTolerance · |T[k,k]|)`. Exhausting levels
  without meeting the test reports `status: 'maxIterations'`.
- `SampledIntegration` validation checks ascending nodes, finite matching
  values, the local rule name, and prefix consistency with `CumulativeIntegral`.
