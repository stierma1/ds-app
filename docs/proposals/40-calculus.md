# Part 40 — Calculus: differentiation, integration, and ODE data structures

**Status:** differentiation and integration layers implemented in `ds-app/calculus`; ODE layer proposed · **Proposed module:**
`ds-app/calculus` · **Builds on:** `core` and `numeric`; intended to compose
with `heaps`, `graphs`, `interval-trees`, `spatial`, and `kinetic` · **Reuses:**
the quadrature rules and ODE kernels currently exposed from `ds-app/numeric`

This is a proposed extension beyond the Handbook's 38 structure parts and the
Part 39 `numeric` module. It is not a computer-algebra system or a replacement
for a full numerical suite. The aim is a small, dependency-free calculus layer:
reusable differentiation plans, quadrature rules and tables, sampled-curve
containers, and a Runge–Kutta/ODE layer built around tableaux, solution
objects, dense output, and event reports. Each structure should be justified by
more than one use, have an explicit accuracy contract, and compose with the
existing library.

Part 39 supplied the numerical kernel: dense and sparse matrices,
factorizations, FFT/spectral plans, polynomials, root finders, adaptive
quadrature, and ODE integrators. It stopped at solver-style result records and
one-shot entry points. Calculus adds the reusable objects around those
operations: a stencil is a precomputed linear operator on a grid, a quadrature
rule is a reusable node/weight table, a Butcher tableau is a serializable
description of a Runge–Kutta method, and an ODE solution carries dense output
and event history rather than only endpoint values. Preprocessing is the
expensive part; keeping the plan and the solution makes later queries cheap.

## Scope

**In scope for the module**

- Automatic differentiation for functions written against calculus arithmetic:
  dual numbers for first derivatives and truncated Taylor series/jets for
  higher-order derivatives.
- Numerical differentiation: finite-difference stencils and plans for sampled
  grids, Richardson extrapolation, Chebyshev spectral differentiation matrices,
  and calculus helpers over sampled curves.
- Integration: reusable quadrature rules (Gauss–Legendre, Gauss–Kronrod,
  Newton–Cotes), composite rules, Romberg tables, adaptive refinement, and
  sampled/cumulative integration with range queries.
- Differential equations: Butcher tableaux as data, explicit Runge–Kutta
  integrators (including RK4 and embedded adaptive pairs such as
  Dormand–Prince 5(4)), implicit methods, step-size controllers, ODE problems
  and solutions, dense output, and event detection.
- Scalar and vector initial-value problems; vector states use the same
  `Float64Array` conventions as Part 39's ODE layer.

**Deliberately out of scope initially**

- Symbolic algebra, expression trees, symbolic simplification, and closed-form
  integration. The module computes derivatives and integrals; it does not
  manipulate algebraic expressions.
- Automatic differentiation of arbitrary opaque JavaScript callbacks. AD
  requires a function written against the `Dual`/`TaylorSeries` API; finite
  differences and Richardson extrapolation handle ordinary black-box callbacks.
- Arbitrary-precision arithmetic, interval arithmetic, and certified
  forward-error bounds. Results report estimates, residuals, and status, not
  proofs.
- A full PDE framework, stochastic differential equations, differential-algebraic
  equations, delay differential equations, and general hybrid state machines
  beyond explicit event detection.
- A complete stiff-solver suite. Implicit Euler already exists in Part 39 and
  simple implicit Runge–Kutta methods are useful, but BDF/Radau production
  solvers, automatic stiffness switching, and nonlinear least-squares/optimal
  control are later additions.
- GPU, WebAssembly, shared-memory parallelism, out-of-core integration, and
  high-dimensional Monte Carlo/QMC integration in the first release.
- A SciPy or DifferentialEquations.jl-compatible surface. Public APIs describe
  the task ("differentiate this sampled curve", "solve this initial-value
  problem", "locate this event") rather than mirroring low-level kernels.

## Common contract

Calculus objects follow the library's conventions for validated construction,
typed errors, deterministic behavior, and `validate(): true | string`. Rules,
stencils, tableaux, and plans are immutable after construction and may be reused
across many calls. Stable representations (rules, stencils, tableaux, solution
histories) round-trip through JSON; callbacks and function-valued problems do
not serialize, and attempting to serialize one throws a `TypeError`.

The conventions below need to be fixed once, documented, and used everywhere:

| Convention | Proposed choice |
|------------|-----------------|
| Scalars and callbacks | IEEE-754 double precision (`number`). `RealFunction = (x: number) => number`; scalar vector fields use `(t: number, y: number) => number` and systems use `(t: number, y: Float64Array) => ArrayLike<number>`, matching Part 39's ODE conventions. |
| Intervals | Closed `[low, high]` with `low <= high`. Reversed integration bounds throw `RangeError`, matching Part 39's quadrature contract; callers swap bounds and negate when they need oriented integrals. `low === high` integrates to zero with no evaluations. |
| Time and direction | Initial-value problems integrate from `t0` to `t1`; backward integration (`t1 < t0`) is allowed and follows the existing `numeric` convention. `t0 === t1` returns the initial state with zero steps. |
| Grids and nodes | Nodes are stored in ascending order. Uniform-grid plans state the spacing explicitly; Chebyshev plans use collocation nodes; nonuniform data uses explicit-node or sampled-curve paths rather than an implicit uniform assumption. |
| Tolerances | Defaults scale with machine epsilon, interval width, and state magnitude; callers can override them. Integration and adaptive ODEs use `max(absoluteTolerance, relativeTolerance · scale)` style tests, and adaptive ODE error uses the same weighted RMS norm as Part 39. Every report records the estimate and which test passed. |
| Errors and status | Domain and shape violations throw immediately; non-finite function values or states throw `TypeError`. Budget exhaustion or an unshrinkable step returns an explicit status (`maxIterations`, `stagnated`, or `breakdown`), never silent success. |
| Reuse and aliasing | Rules, stencils, tableaux, and plans do not alias internal arrays: getters return copies or read-only views, and hot array APIs accept an optional destination array. Solver instances do not retain mutable per-solve state between runs. |
| Validation | `validate()` checks structural invariants: node/weight counts and symmetry, exactness moments of stencils and rules, Butcher tableau row/consistency conditions, monotone solution times, and dense-output endpoint continuity. Reconstruction and analytic checks belong in tests. |
| Determinism | All first-release structures are deterministic. Randomized quadrature or Monte Carlo extensions, if added later, take an optional seed and use the library's seeded PRNG. |

An illustrative common shape (names are provisional):

```ts
type RealFunction = (x: number) => number;
type ScalarField = (t: number, y: number) => number;
type VectorField = (t: number, y: Float64Array) => ArrayLike<number>;

type CalculusStatus =
  | "converged"
  | "maxIterations"
  | "breakdown"
  | "stagnated";

interface CalculusReport<T> {
  readonly value: T;
  readonly status: CalculusStatus;
  readonly iterations: number;
  readonly evaluations: number;
  readonly errorEstimate: number;
}
```

Derivative and integration reports are richer than a bare number:

```ts
interface DerivativeReport {
  readonly value: number | Float64Array;
  readonly step: number;
  readonly errorEstimate: number | null;
  readonly evaluations: number;
  readonly status: CalculusStatus;
}

interface ODESolution {
  readonly times: Float64Array;
  readonly states: readonly Float64Array[];
  readonly status: CalculusStatus;
  readonly steps: number;
  readonly acceptedSteps: number;
  readonly rejectedSteps: number;
  readonly events: readonly ODEEventRecord[];
  at(t: number, out?: Float64Array): Float64Array;
  derivativeAt(t: number, out?: Float64Array): Float64Array;
  validate(): true | string;
}
```

For exact forward-mode derivatives, `errorEstimate` is a rounding diagnostics
estimate rather than a certified bound. For numerical differentiation and
adaptive integration, it is the method's truncation/embedded estimate. A small
step or a small residual is not by itself a convergence proof; the report says
which test passed.

## Proposed data structures

### Differentiation, sampled curves, and automatic differentiation

The module separates black-box point derivatives from whole-grid operators.
`DerivativePlan`-style objects precompute stencil weights or transformation
matrices and reuse them across many calls; `Dual` and `TaylorSeries` carry
exact derivative information through code written against the calculus API.

| Type | Representation | Cost | Why it exists |
|------|----------------|------|---------------|
| `Dual` | Value plus one derivative, with arithmetic rules for the chain rule | O(1) per operation; one forward pass | Exact-to-rounding first derivatives for functions written against the `Dual` API; no step-size tuning, and clean composition with user code. |
| `TaylorSeries` | Truncated Taylor coefficients around a center, degree `d` | Multiplication O(d²) naive or FFT-backed through `numeric` for large `d`; derivative/integration O(d) | Higher-order derivatives and jet propagation; local polynomial extrapolation; distinct from a global power-basis `Polynomial`. |
| `FiniteDifferenceStencil` | Relative offsets, weights, and node position for a requested derivative order and accuracy order; forward, backward, central, and one-sided boundary forms | Construction solves a small Vandermonde/Fornberg system, O(s³) in stencil width `s`; apply O(s) per point | Makes the finite-difference coefficients inspectable and reusable; boundary rows are explicit rather than hidden extrapolation. |
| `FiniteDifferencePlan` | Grid spacing or explicit node coordinates plus interior, boundary, and optional periodic stencils; applies to arrays in place or into a destination | Apply O(n·s) for `n` nodes and width `s`; storage O(n) plus the small stencil set | Repeated differentiation of time series, simulation fields, and image rows without recomputing weights; uniform and periodic cases are testable specializations. |
| `RichardsonTable` | Triangular table of estimates indexed by refinement level | O(r²) storage and O(r) extrapolation work for `r` rows | Removes leading error terms for smooth problems; shared by point derivative estimates and Romberg integration, with the diagonal as the answer and off-diagonals as diagnostics. |
| `SpectralDerivative` | Chebyshev collocation nodes and a dense differentiation matrix built from `numeric`'s `ChebyshevSeries`/`DenseMatrix`; optional integration weights | Build O(n²); apply O(n²) as a matrix, with a transform-based path possible later | Spectral accuracy for smooth functions on floating-point grids; exposes boundary rows explicitly and reuses the existing Chebyshev representation. |
| `SampledCurve` | Ascending node array and value array, with methods that select a derivative plan or integration rule | Storage O(n); derivative O(n·s); integration O(n) for sampled rules | Treats measured or simulated data as a calculus object: derivative, definite integral, and cumulative integral over the same validated grid. |
| `CumulativeIntegral` | Prefix integrals over a validated grid plus the local rule that built them | Build O(n); range query O(1) by prefix subtraction; storage O(n) | Answers repeated "integral between these two samples" queries cheaply and gives streaming/online integration a concrete structure. |

Numerical differentiation should offer several methods because accuracy,
smoothness, and data availability differ:

| Method | Plan or API | Best use | Limitation |
|--------|-------------|----------|------------|
| Forward/backward finite difference | First-order one-sided stencil | Cheapest endpoint or one-sided estimate | O(h) truncation error; cancellation grows as `h` shrinks |
| Central finite difference | Symmetric interior stencil | Interior samples of smooth functions | Needs both neighbors; still reflects roundoff at tiny `h` |
| High-order finite difference | Fornberg/Vandermonde stencil plan | Accurate derivatives on structured grids and boundaries | Wide stencils amplify noise and roundoff; boundary stencils are larger |
| Richardson extrapolation | `RichardsonTable` over a base finite difference | Smooth black-box functions with a regular error expansion | Needs several evaluations and a smooth asymptotic regime; roundoff eventually dominates |
| Chebyshev spectral derivative | `SpectralDerivative` via DCT/Chebyshev matrices | Smooth nonperiodic functions and spectral operators | Global/dense; poor near discontinuities; node clustering affects conditioning |
| Dual/Taylor automatic differentiation | `Dual` and `TaylorSeries` | Derivatives of functions you control; high-order jets | Function must use calculus arithmetic rather than opaque native JavaScript operations; branches are not automatically differentiated |
| Complex step | Optional derivative helper (later) | Analytic functions with complex-aware callbacks | Requires complex-aware code; fails for non-holomorphic operations such as `abs`; not in the first release |
| Polynomial/Chebyshev exact calculus | Existing `numeric` `Polynomial` and `ChebyshevSeries` | Exact-ish polynomial derivative/integral and spectral approximation | Power-basis conditioning; not a replacement for black-box differentiation |

### Integration and quadrature structures

`QuadratureRule` is the shared contract for node/weight tables on a reference
interval. Existing Part 39 rules keep their names and behavior while gaining a
common query surface (`order`, `exactDegree`, `nodes`, `weights`, `apply`).
Adaptive refinement remains heap-driven: each interval carries an estimate and
an error estimate, and the worst interval is split first.

| Type | Representation | Cost | Why it exists |
|------|----------------|------|---------------|
| `QuadratureRule` and named rules | Immutable nodes and weights on a reference interval, an exactness degree, and an affine map to `[low, high]`; includes `GaussLegendreRule`, `GaussKronrodRule`, and `NewtonCotesRule` | Apply O(rule nodes) evaluations; map O(1) | Reusable integration tables across many intervals, integrands, and adaptive nodes; embedded pairs expose an error estimate. |
| `CompositeQuadrature` | A rule plus a panel subdivision policy and endpoint handling | O(panels · rule nodes) evaluations | Fixed-budget integration when smoothness is known and adaptive overhead is unnecessary; also handles sampled panels naturally. |
| `RombergTable` | Repeated trapezoid levels plus a `RichardsonTable` | Up to `r` levels; O(r²) extrapolation storage and geometrically growing panel evaluations | Simple high-accuracy integration for smooth integrands with an inspectable convergence table; exposes stops when diagonals agree. |
| `AdaptiveQuadrature` | Existing Part 39 plan: live intervals in a max-heap ordered by error estimate, with interval/refinement/evaluation budgets | O(K) evaluations and O(log I) heap work per refinement for `K` evaluations and `I` live intervals | Error-controlled integration of black-box functions; always refines the worst interval first and reports `maxIterations`/`stagnated` honestly. |
| `SampledIntegration` | Composite rule over a `SampledCurve`, including trapezoid/Simpson panels and nonuniform node support | O(n) for a direct pass; O(n·nodes) for high-order panels | Integrates measured samples without pretending they came from a callback; records the chosen rule and grid assumptions. |
| `CumulativeIntegral` | Prefix integrals over a grid, built by the local sampled rule | O(n) build; O(1) range query | Range integrals, cumulative totals, and streaming histories; avoids re-integrating from the start for every query. |

The proposed rule menu is:

| Method | Plan or API | Exactness / convergence | Best use | Limitation |
|--------|-------------|-------------------------|----------|------------|
| Gauss–Legendre | Existing `GaussLegendreRule`, generalized as `QuadratureRule` | Exact degree `2n − 1` for `n` nodes | Smooth integrands where fixed cost is acceptable | No built-in error estimate without an embedded rule |
| Gauss–Kronrod | Existing `GaussKronrodRule` (G7/K15) | Higher-order Kronrod rule with an embedded Gauss pair | Adaptive integration and embedded error estimates | Discontinuities and sharp peaks still need subdivision |
| Adaptive Gauss–Kronrod | Existing `AdaptiveQuadrature`, extended to reuse rule plans | Error estimate compared against absolute/relative tolerance | Default integration of black-box functions with tolerance control | Budget exhaustion reports a status; cannot certify non-smooth integrands |
| Composite Newton–Cotes | `NewtonCotesRule` plus `CompositeQuadrature` | Exact for polynomials up to the rule degree on each panel | Simple sampled/equispaced data and teaching references | High-order equispaced rules are unstable; low order converges slowly |
| Romberg | `RombergTable` | Richardson extrapolation of the trapezoid rule | Smooth integrands and convergence diagnostics | Assumes a regular asymptotic error expansion; endpoint singularities are slow |
| Tanh–sinh / double exponential | Later rule and plan | Exponential convergence for endpoint singularities | Integrals with algebraic/domain endpoint singularities | Many evaluations near endpoints; later addition |
| Product/iterated quadrature | Later multidimensional plan | Tensor products of 1D rules | Low-dimensional iterated integrals | Cost grows exponentially with dimension |
| Quasi-Monte Carlo / Monte Carlo | Later seeded plan | Statistical error estimates | Higher-dimensional integrals | Non-deterministic unless seeded; outside the first deterministic release |

### Differential equations and Runge–Kutta structures

Part 39 already ships fixed RK4, adaptive Dormand–Prince 5(4), and implicit
Euler for scalar and vector initial-value problems. Part 40 keeps those kernels
and adds the reusable data structures around them: a tableau describes a method,
a controller owns step-size policy, a solution owns dense output and events, and
a problem separates the right-hand side from the solver.

| Type | Representation | Cost | Why it exists |
|------|----------------|------|---------------|
| `ButcherTableau` | Stage times `c`, matrix `A`, weights `b`, optional embedded weights `bHat`/error coefficients, and explicit/implicit flag; validates consistency/order metadata | Storage O(s²) for `s` stages; step cost O(s·n) field evaluations; no extra work per solve | Makes Runge–Kutta methods serializable data rather than hard-coded loops; one generic integrator can run named tableaux and report their declared order. |
| `RungeKuttaIntegrator` | A `ButcherTableau` plus optional `StepSizeController` and solver options | `s` field evaluations per accepted attempt; O(n) per stage for state storage | Generic explicit and embedded Runge–Kutta integration. Named tableaux cover Euler, Heun, midpoint, RK4, Bogacki–Shampine, Dormand–Prince, Cash–Karp, and Fehlberg. |
| `ImplicitRungeKutta` | Implicit tableau plus Newton iteration using `numeric`'s `LUFactorization`/`QRFactorization`; optional analytic Jacobian | Per step: Newton iterations × stages × linear-solve cost; finite-difference Jacobian fallback | Stiff or constrained problems. Includes implicit Euler (existing), implicit midpoint, and trapezoidal rules; BDF/Radau are later additions. |
| `ODEProblem` | Right-hand side `f(t, y)`, interval `[t0, t1]`, scalar or vector initial state, optional Jacobian and parameters | O(n) storage; no solver state | Separates the mathematical problem from method choice so the same problem can be solved with RK4, an adaptive pair, or an implicit method; function callbacks are not serialized. |
| `StepSizeController` | Stateless/config plus per-solve controller state: previous error ratio, safety factor, min/max/scale bounds, accept/reject history | O(1) per attempted step | Keeps adaptivity policy separate from the tableau and deterministic across methods; supports elementary and PI/PID controllers. |
| `DenseOutput` | A per-step interpolant: a continuous Runge–Kutta extension when the method has one, otherwise cubic Hermite interpolation from endpoint states and slopes; indexed by step | Storage O(d·steps) for degree `d`; evaluation O(log steps + d) with direction-aware search | Gives `y(t)` and `y′(t)` between accepted steps for plotting, sampling, event location, and delayed queries without forcing the solver to take tiny steps. |
| `ODESolution` | Accepted times, states, step/error metadata, termination status, event records, and optional dense output | O(steps · n) memory; random access O(log steps + d) | The returned trajectory object; supports `at`, `derivativeAt`, continuation, serialization, and invariant validation. |
| `ODEEvent` / `EventDetector` | Scalar event function `g(t, y)` with direction policy (`any`, positive, or negative), terminal/record flag, and root bracket found on each accepted step | Event evaluations per accepted step plus root-finder iterations; root residual reported | Stops or records at collisions, thresholds, and zero crossings. Uses `numeric` root finders (`brent`, `newton`, etc.) on the dense-output interpolant. |
| `BoundaryValueProblem` | Later collocation/finite-difference discretization using banded/sparse matrices and Newton solves | Depends on mesh and solver | The natural next layer for two-point BVPs; not part of the first release. |

Planned tableau library (existing Part 39 integrators remain available and are
adapted to the same contract rather than reimplemented):

| Method | Order | Stages | Notes |
|--------|-------|--------|-------|
| Forward Euler | 1 | 1 | Explicit baseline and teaching reference |
| Heun (improved Euler) | 2 | 2 | Simple explicit predictor–corrector |
| Midpoint | 2 | 2 | Two-stage explicit method |
| Classical RK4 | 4 | 4 | Existing `RK4Integrator`; fixed step |
| Bogacki–Shampine 3(2) | 3(2) | 4 | Low-cost adaptive pair with embedded error estimate |
| Dormand–Prince 5(4) | 5(4) | 7 | Existing `DormandPrinceIntegrator`; default adaptive method; continuous extension |
| Cash–Karp 5(4) | 5(4) | 6 | Adaptive alternative with embedded pair |
| Fehlberg 5(4) | 5(4) | 6 | Classical adaptive pair |
| Implicit Euler | 1 | 1 (implicit) | Existing `ImplicitEulerIntegrator`; stiff baseline |
| Implicit midpoint | 2 | 1 (implicit) | A-stable one-stage implicit method |
| Trapezoidal (Lobatto IIIA) | 2 | 2 (implicit) | A-stable two-stage implicit method |
| Radau IIA / BDF | later | implicit | Stiff production solvers and automatic stiffness handling are later work |

ODE integration rules need to be explicit about edge cases:

- **Step acceptance and rejection.** Adaptive methods evaluate an embedded error
  estimate, accept or reject based on the weighted RMS test, and record both
  counts. Rejected attempts do not create solution points; dense output is
  built only from accepted steps. An unshrinkable step reports `stagnated`, and
  exhausting the step budget reports `maxIterations`.
- **Dense output accuracy.** Methods with a published continuous extension use
  it and record its order. Methods without one fall back to cubic Hermite
  interpolation using `(t_n, y_n, f(t_n, y_n))` and
  `(t_{n+1}, y_{n+1}, f(t_{n+1}, y_{n+1}))`; tests must check endpoint
  continuity and the lower interpolation order rather than promise full solver
  order between nodes.
- **Events.** An event is detected from a sign change of `g` across an accepted
  step (with direction filtering), then located on the dense-output interpolant
  using a bracketed root finder. Each `ODEEventRecord` reports `t`, `y`, event
  identity, direction, terminal flag, and `|g|` residual. Multiple events in one
  step are ordered by time; a terminal event truncates the solution at the
  located time. A tangent zero without a sign change is not invented as an
  event unless an explicit tangent policy is requested later.
- **Directions and endpoints.** Backward integration reverses time order and
  uses direction-aware dense lookups. Events at the initial time require an
  explicit policy so they are neither lost nor reported twice.

### Relationship to Part 39

Part 39 already exposes `GaussLegendreRule`, `GaussKronrodRule`,
`AdaptiveQuadrature`, `RK4Integrator`, `DormandPrinceIntegrator`, and
`ImplicitEulerIntegrator` from `ds-app/numeric`. Part 40 must not fork them.
Initially, `ds-app/calculus` imports and re-exports the existing rules and
integrators (or wraps them behind the new contracts) and layers the new
calculus objects on top:

| Part 39 piece | Part 40 treatment |
|---------------|-------------------|
| `quadrature.ts` Gauss rules and adaptive plan | Common `QuadratureRule` surface and `AdaptiveQuadrature` reuse; add composite rules, Romberg, and sampled integration without changing existing behavior |
| `ode.ts` RK4, Dormand–Prince, implicit Euler | Re-export/adapt under `ODEProblem`/`ODESolution`; add generic tableau-driven integration, dense output, controllers, and events; existing `ODEResult` stays supported |
| `Polynomial`, `ChebyshevSeries` calculus | Remain in `numeric`; `SpectralDerivative` builds on Chebyshev data; calculus does not duplicate polynomial arithmetic |
| Root finders (`brent`, `newton`, etc.) | Used by event location and step diagnostics |
| `DenseMatrix`, `LUFactorization`, `QRFactorization`, `BandedMatrix`, `SparseMatrix` | Used by spectral differentiation, implicit Newton solves, Jacobians, and later boundary-value/operator structures |
| `heaps` `BinaryHeap` | Drives adaptive quadrature interval refinement |

The dependency direction is one-way: `calculus` may import from `numeric`, but
`numeric` should not import `calculus`. If kernel files are later moved into
`calculus`, `numeric` keeps forwarding exports or shared internals move to a
neutral helper module so the public APIs remain compatible and acyclic. Tests
compare overlapping fixed and adaptive results against the current `numeric`
outputs to guarantee there is one numerical implementation.

## Suggested uses

These are the kinds of products the module makes possible. They are recipes that
compose calculus pieces with existing parts, not new modules.

| Idea | Calculus pieces | Existing parts | Sketch |
|------|-----------------|----------------|--------|
| Game physics and simulation | `ODEProblem`, `RungeKuttaIntegrator`, dense output, `EventDetector` | `applications/collision`, `r-trees`, `spatial`, `heaps` | Springs, projectiles, orbits, and bouncing bodies with time-of-impact events; query trajectories between frames and test continuous collision against spatial indexes |
| Control and robotics | ODE systems, implicit/RK methods, dense output, Jacobians | `numeric` factorizations/sparse solvers, `applications/collision` | Simulate linear and nonlinear plants, sample states at control ticks, stop at limit events, and later build shooting/BVP workflows |
| Stiff circuits, thermal, and chemical transients | Implicit Runge–Kutta/`ImplicitEulerIntegrator`, analytic Jacobians, adaptive stepping | `numeric` `BandedMatrix`/`SparseMatrix`, preconditioned CG/GMRES, `heaps` | RC networks, heat networks, and reaction kinetics with sparse Jacobians, threshold events, and step-size diagnostics |
| Signal and measurement calculus | `SampledCurve`, `FiniteDifferencePlan`, `SpectralDerivative`, `CumulativeIntegral` | `numeric` FFT/PSD/Chebyshev, `kinetic` for exact trajectories | Differentiate noisy or smooth measurements, compute cumulative energy/charge, compare finite-difference and spectral derivatives, and integrate over sample ranges |
| Smooth spectral and geometric operators | `SpectralDerivative`, Chebyshev integration weights, `RombergTable` | `numeric` `ChebyshevSeries`/`DenseMatrix`, `spatial`, `pslg` | Arc length, curvature, high-accuracy smooth integrals, and one-dimensional boundary/spectral operators; later extend to simple 1D PDE work |
| Parameter sweeps and sensitivities | `Dual`, `TaylorSeries`, ODE solutions | `numeric` decompositions/root finders, `core` PRNG for sampling | Differentiate objective functions and initial-condition sensitivities through code written against the calculus API, and compare against finite-difference estimates |
| Event-driven simulation and logging | `EventDetector`, `ODESolution`, dense output | `heaps` for next-event scheduling, `interval-trees` for indexing event histories | Hybrid threshold systems, production/consumption triggers, collision or contact events, and range queries over recorded event times |
| Teaching and verification | Reusable tableaux, dense output, convergence tables, reports | `numeric` root finders and polynomial calculus | Compare Euler/RK4/Dormand–Prince on the same problem, measure observed order, inspect Romberg or adaptive tables, and demonstrate error control honestly |

The common thread is reuse: one stencil plan differentiates many grid rows, one
quadrature rule integrates many intervals, one Butcher tableau drives many
solves, and one `ODESolution` answers many dense-output and event queries. That
is what keeps this a data-structures module rather than a bag of one-shot
functions.

## Validation, testing, and benchmarks

The library's test style should carry over, with numerical tolerances chosen
from the problem rather than hidden in matchers.

- **Reference implementations:** composite trapezoid/Simpson on fine grids,
  closed-form derivatives and integrals of polynomials, exponentials, and trig
  functions, exact RK4/tableau order conditions, and brute-force evaluations
  for small stencil/rule widths. Test production plans against them and against
  analytic identities.
- **Structural identities:** stencil moment conditions; derivative plans exact
  on polynomials of the declared degree; derivative of a cumulative integral
  recovers the original samples; integration of a derivative recovers net
  change; quadrature rules exact on low-degree polynomials; `RichardsonTable`
  extrapolation matches analytic error elimination; `RombergTable` diagonals
  agree with refined trapezoid values.
- **Runge–Kutta and ODE identities:** Butcher tableau consistency conditions
  (`c_i = Σ_j a_ij`), row-sum/order conditions checked up to each method's
  declared order, embedded weights matching the tableau, dense-output endpoint
  continuity, and derivative continuity where the method guarantees it. Use
  exact solutions (exponential decay, harmonic oscillator, logistic equation,
  two-body orbit) and manufactured solutions; test observed convergence order.
- **Events and edge cases:** sign changes at step endpoints, multiple events in
  one step, terminal vs nonterminal events, direction filters, repeated events,
  zero-length intervals, backward integration, rejected steps adjacent to an
  event, and dense-output queries just outside the trajectory range. Assert
  event residuals and bracketing, not just event counts.
- **Difficult inputs:** nonsmooth functions, cusps, endpoint singularities,
  sharp peaks, oscillatory integrands, stiff ODE systems, singular or nearly
  singular Jacobians, high dynamic range, and repeated event tangencies. Tests
  may assert an accurate estimate and status while acknowledging limited
  forward accuracy from conditioning or nonsmoothness.
- **No false success:** force refinement/iteration/step caps and require
  `maxIterations`; create an unshrinkable step and require `stagnated`; fail a
  Newton solve and require an explicit breakdown/iteration status; pass a
  non-finite callback result and require `TypeError`; corrupt a rule or tableau
  and confirm `validate()` detects it.
- **Determinism:** all first-release methods are deterministic. Optional
  randomized extensions use fixed seeds and are compared against fixed
  references on small inputs. Solver instances must reset state between solves
  and produce identical results when reused.
- **Performance:** benchmark stencil construction versus plan reuse on many
  grid rows, adaptive quadrature evaluation counts and heap overhead, RK
  evaluations per accepted step with accepted/rejected ratios, dense-output
  query cost, and cumulative-integral range-query throughput. Report the
  algorithm, order, dimensions, and tolerance with each measurement.

## Delivery order and open decisions

A sensible build order is:

1. Define the `calculus` contract, status/report helpers, `Dual`, and
   `TaylorSeries`; add `FiniteDifferenceStencil` and `FiniteDifferencePlan`,
   `RichardsonTable`, `SampledCurve`, and `CumulativeIntegral`. Re-export/adapt
   the existing `numeric` quadrature and ODE entry points so `ds-app/calculus`
   is usable without duplicating kernels.
2. Unify quadrature rules behind `QuadratureRule`, add `CompositeQuadrature`,
   `NewtonCotesRule`, `RombergTable`, and sampled integration; build
   `SpectralDerivative` on Chebyshev data.
3. Add the ODE structures: `ButcherTableau`, generic explicit
   `RungeKuttaIntegrator`, named RK4/Bogacki–Shampine/Dormand–Prince/Cash–Karp/
   Fehlberg tableaux, `ODEProblem`, `StepSizeController`, `ODESolution`, dense
   output, and `EventDetector`; then implicit midpoint/trapezoidal/implicit RK
   using `numeric` factorizations and add `validate()`/serialization.
4. Later additions: BDF/Radau stiff solvers, boundary-value problems, simple
   1D differential operators, multidimensional/iterated quadrature, tanh–sinh
   rules, reverse-mode tapes, complex-step derivatives, and optional seeded
   Monte Carlo/QMC integration.

Decisions worth making before code starts:

- **One module, one subpath.** Keep `ds-app/calculus` as one subpath with named
  exports and tree-shaking; split only if bundle measurements show a problem.
- **One implementation, two entry points.** Part 39's quadrature/ODE exports
  remain supported. Decide whether the new objects wrap those implementations
  or whether kernel files move into `calculus` with forwarding exports; either
  way the dependency direction stays `calculus → numeric`.
- **AD scope.** Start with scalar `Dual` and `TaylorSeries` jets. Reverse-mode
  tapes and gradients over large models are later; AD explicitly requires code
  written against the calculus API, while finite differences remain the
  black-box path.
- **Dense-output promise.** Specify which tableaux ship continuous extensions
  and make the Hermite fallback's lower order explicit; events and dense queries
  must not promise solver order between nodes when the method does not provide
  it.
- **Grid policy.** Start finite-difference plans on uniform grids (with
  periodic wraparound as a flag) and Chebyshev derivatives on collocation
  nodes; decide whether arbitrary nonuniform stencils are a first-release
  addition or a later one.
- **Stiffness policy.** Include simple implicit methods and explicit step
  diagnostics in the first release; leave automatic stiffness switching,
  BDF/Radau, and nonlinear boundary-value solvers for later rather than
  silently changing solver behavior.

A good initial cut is the calculus contract, dual/jet derivatives, finite-
difference stencils and plans, sampled curves with cumulative integration,
unified quadrature with composite/Romberg support, and tableau-driven explicit
Runge–Kutta with dense output and event detection. That covers the motivating
"differentiate, integrate, and solve with Runge–Kutta" workflows without
committing to the full stiff/PDE optimization tail.
