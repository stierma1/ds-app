# Part 40 — Calculus: differentiation

**Module:** `ds-app/calculus` · **Builds on:** `core` and `numeric`

The differentiation layer of Part 40 turns numerical differentiation into
reusable data structures. Every object validates its own invariants and
supports deterministic JSON serialization except callbacks, which are never
stored.

## Scope implemented here

- **Automatic differentiation:** `Dual` carries a value and first derivative
  through the chain-rule operations; `TaylorSeries` is a truncated Taylor jet
  with arithmetic, calculus, transcendental functions, shifting, and
  composition.
- **Finite differences:** `FiniteDifferenceStencil` stores relative offsets,
  weights, derivative order, accuracy order, and node position; weights are
  computed with Fornberg's algorithm. `FiniteDifferencePlan` applies interior,
  explicit one-sided boundary, and optional periodic stencils to arrays on
  uniform or explicit ascending node grids.
- **Richardson extrapolation:** `RichardsonTable` stores the triangular
  refinement table, exposes the final diagonal as `value`, and can build point
  derivative tables from a finite-difference base.
- **Chebyshev spectral differentiation:** `SpectralDerivative` builds dense
  Chebyshev-Gauss-Lobatto collocation differentiation matrices (backed by
  `numeric`'s `DenseMatrix`) plus Clenshaw-Curtis integration weights, with
  interval scaling and explicit-node support.
- **Sampled calculus:** `SampledCurve` differentiates sampled data through a
  plan and integrates with trapezoid/Simpson panels; `CumulativeIntegral`
  stores prefix integrals for O(1) index-range queries and coordinate queries.

## API summary

### Automatic differentiation

```ts
import { Dual, TaylorSeries, dualDerivative } from 'ds-app/calculus';

const x = new Dual(2, 1);
x.mul(x).sin();              // value + derivative via chain rule
dualDerivative((t) => t.exp(), 1); // e

const jet = new TaylorSeries([1, 2, 3]); // 1 + 2(x-a) + 3(x-a)^2
jet.derivative().coefficients;             // [2, 6]
jet.integral(5).coefficients;              // [5, 1, 1, 1]
TaylorSeries.fromFunction((t) => t.sin(), 0, 6).derivativeValues();
```

`Dual` supports `+ - * /`, powers, roots, exponential, logarithms, circular and
hyperbolic functions and inverses, and absolute value (with the usual branch
caveat). `TaylorSeries` supports the same functions plus `compose`, `shift`,
`truncate`, `derivativeValue`, and `derivativeAt`.

### Finite differences

```ts
import {
  FiniteDifferenceStencil,
  FiniteDifferencePlan,
} from 'ds-app/calculus';

const central = FiniteDifferenceStencil.central(1, 2);
central.offsets;  // [-1, 0, 1]
central.weights;  // [-0.5, 0, 0.5]
central.apply(Math.sin, 1, 1e-4);

const plan = new FiniteDifferencePlan({
  spacing: 0.01,
  derivativeOrder: 2,
  accuracyOrder: 4,
});
plan.apply(values);          // new Float64Array
plan.apply(values, out);     // into destination
plan.applyInPlace(values);   // in place
```

Static constructors cover `central`, `forward`, `backward`, `oneSided`, and
`fromOffsets`/`forOffsets`. Plans accept a uniform `spacing` with an optional
`size`/`start`, `periodic: true`, or explicit ascending `nodes`. Boundary rows
use explicit Fornberg stencils fitted to available nodes.

### Richardson tables

```ts
import { RichardsonTable } from 'ds-app/calculus';

const table = new RichardsonTable([1.01, 1.0025, 1.000625], {
  order: 2,
  factor: 2,
});
table.value;        // extrapolated diagonal entry
table.get(2, 2);
table.toArray();

RichardsonTable.derivative(Math.sin, 1, { step: 0.1, levels: 6 }).value;
```

### Chebyshev spectral differentiation

```ts
import { SpectralDerivative } from 'ds-app/calculus';

const spectral = new SpectralDerivative(16);
spectral.nodes;                 // ascending Chebyshev-Lobatto nodes on [-1, 1]
spectral.matrix;                // DenseMatrix differentiation operator
spectral.applyFunction(Math.sin);
spectral.integrationWeights;
spectral.integrateFunction((x) => x * x);
```

Pass `{ low, high }` or `{ interval: [low, high] }` to scale to another
interval, or pass explicit ascending `nodes` to build the barycentric
operator on those collocation nodes.

### Sampled curves and cumulative integrals

```ts
import { SampledCurve, CumulativeIntegral } from 'ds-app/calculus';

const curve = new SampledCurve([0, 1, 2, 3, 4], [0, 1, 4, 9, 16]);
curve.derivative().values;
curve.integral();                           // trapezoid
curve.integral('simpson');
curve.integral(1, 3);                       // coordinate bounds

const cumulative = curve.cumulativeIntegral();
cumulative.range(1, 3);                     // O(1) prefix subtraction
cumulative.integral(1, 3);                  // coordinate bounds
```

`SampledCurve` also supports `new SampledCurve(values, spacing, start)` and
`SampledCurve.fromFunction`. `CumulativeIntegral` supports trapezoid and
Simpson local rules, coordinate queries, index ranges, and `extended`/`push`
for streaming histories.

## Complexity

| Operation | Cost |
|-----------|------|
| `Dual` arithmetic / elementary function | O(1) |
| `TaylorSeries` add/sub/derivative/integral | O(d) |
| `TaylorSeries` multiply/divide/compose | O(d²) |
| `FiniteDifferenceStencil` construction | O(s² · d) Fornberg; O(s) apply |
| `FiniteDifferencePlan.apply` | O(n · s) |
| `FiniteDifferencePlan` explicit-node construction | O(n · s² · d) |
| `RichardsonTable` construction / `add` | O(r²) |
| `SpectralDerivative` construction | O(n²) |
| `SpectralDerivative.apply` | O(n²) |
| `SampledCurve.derivative` | O(n · s) |
| `SampledCurve.integral` | O(n) |
| `CumulativeIntegral` build / index range query | O(n) / O(1) |

## Validation and serialization

`Dual`, `TaylorSeries`, `FiniteDifferenceStencil`, `FiniteDifferencePlan`,
`RichardsonTable`, `SpectralDerivative`, `SampledCurve`, and
`CumulativeIntegral` expose `validate(): true | string` and deterministic
`serialize()`/`deserialize(json)` round-trips. Stencil validation checks the
moment conditions required by its derivative and accuracy orders; spectra
validation checks row sums, exactness on `x`, and integration-weight sum;
sampled validation checks ascending nodes, matching values, and prefix
consistency with the local rule.
