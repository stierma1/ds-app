# Part 40 — Calculus: differentiation, integration, and ODEs

**Module:** `ds-app/calculus` · **Builds on:** `core` and `numeric`

The calculus layers of Part 40 turn numerical differentiation, integration,
and ordinary differential equations into reusable data structures. Every object
validates its own invariants and supports deterministic JSON serialization
except callbacks, which are never stored.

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
  stores prefix integrals for O(1) index-range queries and coordinate queries;
  `SampledIntegration` records the chosen sampled rule and grid assumptions.
- **Quadrature rules:** `GaussLegendreRule`, `GaussKronrodRule`, and
  `NewtonCotesRule` share the `QuadratureRule` contract (`order`, `n`,
  `exactDegree`, `nodes`, `weights`, `apply`, `validate`, serialization). The
  numeric Gauss–Legendre and Gauss–Kronrod rules and `AdaptiveQuadrature` are
  re-exported unchanged from `numeric` rather than reimplemented.
- **Composite and tabulated integration:** `CompositeQuadrature` applies one
  rule over equal panels with per-panel reports; `RombergTable` builds repeated
  trapezoid levels and a Richardson table with early stopping on diagonal
  agreement; `AdaptiveQuadrature` remains the heap-driven worst-interval-first
  plan for error-controlled black-box integration.
- **ODEs and Runge–Kutta data:** `ButcherTableau` stores stage times, the
  coefficient matrix, main/embedded weights, order metadata, and explicit or
  implicit flags, validates row consistency and rooted-tree order conditions,
  and round-trips through JSON. `RungeKuttaIntegrator` drives any explicit
  tableau (forward Euler, Heun, midpoint, RK4, Bogacki–Shampine 3(2),
  Dormand–Prince 5(4), Cash–Karp 5(4), Fehlberg 5(4)) with fixed steps or an
  embedded error estimate; `ImplicitRungeKutta` solves implicit Euler,
  implicit midpoint, and trapezoidal stages by Newton iteration with LU solves
  and optional analytic/finite-difference Jacobians. `ODEProblem` separates
  scalar/vector right-hand sides and parameters from the solver;
  `ODESolution` carries accepted times/states, status, step counts, dense
  output, event records, continuation, validation, and serialization.
- **Dense output, controllers, and events:** `DenseOutput` stores per-step
  normalized polynomials (Dormand–Prince quartic extension or cubic Hermite
  endpoint interpolation), evaluates `at`/`derivativeAt` in O(log steps +
  degree), and works for backward trajectories. `StepSizeController` exposes
  elementary, PI, and PID step policies with safety/min/max bounds and
  per-solve history. `EventDetector` filters scalar crossings by direction and
  terminal/record policy; `ODEEventRecord` reports time, state, identity,
  crossing direction, terminal flag, and residual.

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

### Quadrature rules and composite integration

```ts
import {
  GaussLegendreRule,
  GaussKronrodRule,
  NewtonCotesRule,
  CompositeQuadrature,
  RombergTable,
  AdaptiveQuadrature,
} from 'ds-app/calculus';

const legendre = new GaussLegendreRule(8);
legendre.apply(Math.sin, 0, Math.PI);      // number
legendre.exactDegree;                      // 15
legendre.validate();

const kronrod = new GaussKronrodRule();
kronrod.evaluate(Math.exp, 0, 1);          // { value, error, evaluations: 15 }
kronrod.apply(Math.exp, 0, 1);

const simpson = new NewtonCotesRule(3);    // closed nodes [-1, 0, 1]
simpson.exactDegree;                       // 3
const composite = new CompositeQuadrature({ rule: simpson, panels: 8 });
composite.integrate(Math.sin, 0, Math.PI); // report with per-panel intervals

const table = new RombergTable(Math.exp, 0, 1, { levels: 8 });
table.value;                               // extrapolated diagonal
table.table;                               // inspectable triangular table
table.richardson;                          // shared RichardsonTable

const adaptive = new AdaptiveQuadrature({ tolerance: 1e-12 });
adaptive.integrate((x) => 1 / (1 + x * x), 0, 1);
```

`QuadratureRule` implementations store nodes and weights on the reference
interval `[-1, 1]` and map them affinely onto `[low, high]`. `NewtonCotesRule`
supports closed rules of order 1 through 10; higher orders are rejected because
equispaced weights become ill-conditioned. `CompositeQuadrature` accepts a rule
instance, a named rule (`gaussLegendre`, `gaussKronrod`, `newtonCotes`,
`trapezoid`, `midpoint`, `simpson`, `simpson38`, `boole`), or options with
`panels` (aliases `subdivisions`, `intervals`). `RombergTable` defaults to eight
levels and stops early when a `tolerance`/`absoluteTolerance`/`relativeTolerance`
criterion is supplied and consecutive diagonals agree; without a tolerance it
computes the requested levels and reports convergence from the final diagonal
difference. Helper functions include `newtonCotesRule`/`newtonCotes`,
`compositeQuadrature`, `compositeTrapezoid`, `compositeSimpson`,
`romberg`/`rombergTable`, `quadratureRule`, and `isQuadratureRule`.

### Sampled integration

```ts
import { SampledCurve, SampledIntegration } from 'ds-app/calculus';

const curve = new SampledCurve([0, 0.5, 1.5, 2], [0, 0.25, 2.25, 4]);
const sampled = new SampledIntegration(curve, { method: 'simpson' });
sampled.integral();                 // total
sampled.integral(0.5, 1.5);         // coordinate range
sampled.range(1, 3);                // O(1) prefix subtraction
sampled.gridAssumptions;            // { ascending, uniform, spacing, method, panels }
sampled.validate();
```

`SampledIntegration` works on any ascending sample grid (uniform or nonuniform),
records the local rule and grid assumptions, and shares the prefix-integral
storage/range-query behavior of `CumulativeIntegral`. `SampledCurve` also
provides `sampledIntegration(options)` and `integration(options)` conveniences.

### ODE problems, tableaux, and solutions

```ts
import {
  ButcherTableau,
  ODEProblem,
  RungeKuttaIntegrator,
  ImplicitRungeKutta,
  EventDetector,
  StepSizeController,
  dormandPrinceTableau,
  implicitEulerTableau,
} from 'ds-app/calculus';

const tableau = dormandPrinceTableau(); // name, order=5, stages=7, c/a/b/bHat
tableau.validate();                     // true
const restored = ButcherTableau.deserialize(tableau.serialize());

const problem = new ODEProblem({
  f: (t, y) => y,            // scalar y: number, or vector y: Float64Array
  y0: 1,
  t0: 0,
  t1: 1,
  parameters: 1,
  jacobian: () => 1,         // optional analytic Jacobian
});

const solution = new RungeKuttaIntegrator(tableau, { tolerance: 1e-10 })
  .solve(problem);
solution.status;                // "converged"
solution.y;                     // final state (number or Float64Array)
solution.events;                // ODEEventRecord[]
solution.at(0.5);               // Float64Array via dense output
solution.derivativeAt(0.5);     // interpolated derivative
solution.validate();            // true
const json = solution.serialize();
const copy = ODESolution.deserialize(json);
const continued = solution.continue(2, { method: 'rk4', steps: 50 });

const implicit = new ImplicitRungeKutta(implicitEulerTableau(), { steps: 100 })
  .solve(problem);

const controller = new StepSizeController({ mode: 'pi', safety: 0.9 });
controller.factor(0.5, 5);      // pure step factor
controller.nextStep(0.1, 0.5, 5, true); // records accept/reject history

const event = new EventDetector({
  event: (t, y) => y - 2,
  name: 'reaches-two',
  direction: 'positive',
  terminal: true,
});
const stopped = solveODE(
  new ODEProblem({ f: (t, y) => y, y0: 1, t0: 0, t1: 1 }),
  { method: 'dormand-prince', tolerance: 1e-10, events: [event] },
);
stopped.terminationReason; // "event"
stopped.events[0];         // { t, y, name, direction, terminal, residual, ... }
```

Tableau factories and aliases: `forwardEulerTableau`/`eulerTableau`, `heunTableau`,
`midpointTableau`, `rk4Tableau`/`classicalRK4Tableau`,
`bogackiShampineTableau`/`bs23Tableau`, `dormandPrinceTableau`/`dopri5Tableau`,
`cashKarpTableau`, `fehlbergTableau`/`rkf45Tableau`, `implicitEulerTableau`,
`implicitMidpointTableau`, `trapezoidalTableau`/`lobattoIIIATableau`, plus
`ButcherTableau.fromName`/`tableauByName` and `BUTCHER_TABLEAUX`. Convenience
solvers include `solveODE`/`integrateODE`, `rk4Solve`, `dormandPrinceSolve`,
`bogackiShampineSolve`, `cashKarpSolve`, `fehlbergSolve`, `implicitEulerSolve`,
`implicitMidpointSolve`, and `trapezoidalSolve`. `ODEProblem` also accepts the
`(f, t0, y0, t1, options?)`, `(f, t0, y0, t1)` configuration object, and
array-before-time forms. `RungeKuttaIntegrator` and `ImplicitRungeKutta`
support `solve(problem, options?)` and numeric-style `integrate(f, t0, y0, t1,
options?)` calls. Custom tableaux can be built from `{ c, a, b, bHat, order }`
with missing `c` derived from the row sums of `a`.

Numeric-style options include `step`/`h`/`stepSize`, `steps`/`n`,
`initialStep`/`h0`, `relativeTolerance`/`rtol`, `absoluteTolerance`/`atol`,
`tolerance`, `maxStep`, `minStep`, `maxSteps`/`maxIterations`,
`maxRejectedSteps`, `safety`, `minScale`, `maxScale`, `controller`,
`events`, `denseOutputMethod` (`auto`, `hermite`, `dormand-prince`),
`eventTolerance`, `eventRootTolerance`, `initialEventPolicy`, `newtonTolerance`,
`newtonMaxIterations`, `jacobian`, and `parameters`. Adaptive pairs default to
adaptive stepping unless `steps` or `adaptive: false` selects fixed steps;
`adaptive: true` without embedded weights throws `RangeError`. Fixed plans clip
the final step to hit `t1`; budgets report `maxIterations`, unshrinkable steps
report `stagnated`, and failed implicit Newton solves report `breakdown`.
Terminal events report `status: "converged"` with `terminationReason: "event"`
and truncate the trajectory at the located root.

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
| `QuadratureRule.apply` | O(rule nodes) |
| `NewtonCotesRule` construction | O(n²) parity-symmetric Vandermonde solve |
| `CompositeQuadrature.integrate` | O(panels · rule nodes) |
| `RombergTable` up to `r` levels | O(r²) extrapolation storage; O(2^r) trapezoid evaluations |
| `SampledIntegration` build / range query | O(n) / O(1) |
| `ButcherTableau` construction / `validate` | O(s²) row checks plus rooted-tree order conditions up to order 5 |
| `RungeKuttaIntegrator` attempt | `s` field evaluations plus `O(s·n)` stage work; adaptive adds `O(n)` error norm |
| `ImplicitRungeKutta` Newton step | stage evaluations plus `O(n)` finite-difference Jacobian work per stage when analytic Jacobian omitted, `O((s·n)³)` dense LU solve per Newton update |
| `DenseOutput` query | `O(log steps + degree)` search and `O(n·degree)` polynomial evaluation |
| `StepSizeController` update | `O(1)` |
| `EventDetector` per accepted step | `O(events · n)` endpoint evaluations plus bracketed brent root location on dense output |

## Validation and serialization

`Dual`, `TaylorSeries`, `FiniteDifferenceStencil`, `FiniteDifferencePlan`,
`RichardsonTable`, `SpectralDerivative`, `SampledCurve`, `CumulativeIntegral`,
`NewtonCotesRule`, `CompositeQuadrature`, `RombergTable`,
`SampledIntegration`, `ButcherTableau`, `StepSizeController`, `DenseOutput`,
`ODESolution`, `ODEEventRecord`, `RungeKuttaIntegrator`, and
`ImplicitRungeKutta` expose `validate(): true | string` and deterministic
`serialize()`/`deserialize(json)` round-trips. `ODEProblem` and `EventDetector`
hold callbacks and throw `TypeError` from `serialize()`. Stencil validation checks the
moment conditions required by its derivative and accuracy orders; spectra
validation checks row sums, exactness on `x`, and integration-weight sum;
sampled validation checks ascending nodes, matching values, and prefix
consistency with the local rule; quadrature validation checks node/weight
counts, symmetry/order, and exactness moments up to `exactDegree`; composite
validation checks the wrapped rule and panel count; Romberg validation checks
trapezoid levels, Richardson rows, and diagonal consistency. `ButcherTableau`
validation checks matrix/weight shapes, `c_i = Σ_j a_ij` row consistency,
explicit/implicit flags, embedded weight lengths, and rooted-tree order
conditions up to order 5; `DenseOutput` validation checks monotone times,
coefficient shapes, and endpoint continuity; `ODESolution` validation checks
monotone accepted times, state dimensions, step counts, event times and
residuals, and dense-output agreement with stored states. The existing numeric
`GaussLegendreRule`, `GaussKronrodRule`, and `AdaptiveQuadrature` keep their
existing serialization formats.
