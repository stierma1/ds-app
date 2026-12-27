# applications/black-scholes-merton — A17 option pricing and Greeks solver

A17 Black-Scholes-Merton pricing for European calls and puts with a continuous
dividend yield, reporting price and Greeks without hand-differentiated
formulas. The module composes Part 39 `ChebyshevSeries` and `brent` with
Part 40 `TaylorSeries` and `Dual` automatic differentiation, and keeps a named
position book in a Part 8 `HashMap`.

```js
import {
  BlackScholesMertonSolver,
  blackScholesMerton,
  blackScholesMertonPrice,
  impliedVolatility,
} from 'ds-app/applications/black-scholes-merton';

const input = { spot: 100, strike: 100, rate: 0.05, volatility: 0.2, time: 1, type: 'call' };
const greeks = blackScholesMerton(input);
greeks.price;   // 10.450583572185...
greeks.delta;   // 0.636830651175...
greeks.gamma;   // 0.018762017345...
greeks.theta;   // -6.414027546438... per year
greeks.vega;    // 37.524034691693...
greeks.rho;     // 53.232481545374...
greeks.vanna;   // -0.281430260187...
greeks.volga;   // 9.850059106569...

blackScholesMertonPrice(input);                      // price only
impliedVolatility({ ...input, price: greeks.price }); // vol ≈ 0.2

const solver = new BlackScholesMertonSolver();
solver.addPosition('long-call', input, 2);
solver.addPosition('short-put', { ...input, strike: 90, type: 'put' }, -1);
solver.portfolioGreeks();  // quantity-weighted price, delta, gamma, theta, vega, rho, vanna, volga
solver.validate();         // true
```

## Inputs and aliases

`BlackScholesInput` accepts descriptive names and the conventional BSM symbols:

| Canonical | Aliases | Meaning |
|-----------|---------|---------|
| `spot` | `S`, `underlying` | Current underlying price (positive) |
| `strike` | `K` | Strike price (positive) |
| `rate` | `r` | Continuously compounded risk-free rate |
| `volatility` | `sigma` | Annualized volatility (non-negative; `0` allowed) |
| `time` | `T` | Time to maturity in years (non-negative) |
| `dividendYield` | `q` | Continuous dividend yield; defaults to `0` |
| `type` | `optionType`, `kind`, `right` | `"call"` or `"put"`; defaults to `"call"` |

`normalizeBlackScholesInput(input)` resolves aliases and validates the domain.
The pricing functions also accept the positional form
`(spot, strike, rate, volatility, time, { dividendYield?, type? })`.

## Pricing and Greeks

`blackScholesMerton(input)` returns an `OptionGreeks` record:

- `price`, `delta`, `gamma`, `theta`, `vega`, `rho` — the standard BSM Greeks;
  `theta` is `-∂V/∂T` per year and `vega` is per unit of volatility
  (1.00 = 100 vol points).
- `vanna` (`∂²V/(∂S∂σ)`) and `volga` (`∂²V/∂σ²`) — second-order sensitivities.
- `d1`, `d2`, `intrinsic`, `timeValue`, `forward`, `discountFactor`, and
  `dividendDiscount` — model diagnostics; `forward` is `S e^{-qT}`.

Aliases: `blackScholes`, `bsm`, `blackScholesMertonGreeks`, `bsmGreeks`,
`blackScholesMertonPrice`, `bsmPrice`. `putCallParity(input)` returns call and
put prices, their difference, and the parity expectation `S e^{-qT} - K e^{-rT}`.

Automatic differentiation: Delta and Gamma come from a second-order
`TaylorSeries` jet in `spot`; Vega and Volga from a second-order jet in
`volatility`; Theta and Rho from `Dual` passes in `time` and `rate`. The
standard normal CDF is evaluated with a cached degree-64 `ChebyshevSeries` on
`[-8, 8]` (maximum absolute error below `3e-14`) and saturates exactly outside
it. At `time = 0` the option returns its intrinsic value with step Delta; at
`volatility = 0` it returns the discounted forward intrinsic value with
deterministic Delta, Theta, and Rho.

## Implied volatility

`impliedVolatility(input, options?)` (aliases `impliedVol`,
`blackScholesImpliedVolatility`, `impliedVolatilityBlackScholes`) accepts a
BSM input object with `price`/`marketPrice`/`targetPrice`/`observedPrice`, or
the positional `(marketPrice, input, options?)` form. It checks the
no-arbitrage lower bound at `volatility = 0`, brackets the monotone price
function, and solves with Part 39 `brent`.

Options: `lower` (default `0`), `upper` (default `5`, expanded by doubling when
no explicit `upper` is given), `tolerance` (default `1e-12`), and
`maxIterations` (default `200`). The result contains `volatility`, `price`,
`targetPrice`, `residual`, `iterations`, `converged`, and `status`. Prices
below the lower bound, above the bracketed upper price, or with `time <= 0`
throw `RangeError`.

## Solver

`BlackScholesMertonSolver` (aliases `BlackScholesSolver`, `BlackScholesMerton`,
`OptionPricingSolver`) extends `ContainerBase<BlackScholesSolverEntry>` over a
Part 8 `HashMap<string, PositionRecord>`.

- `addPosition(id, input, quantity = 1)` / `add` — rejects duplicate ids.
- `setPosition(id, input, quantity = 1)` / `set` — inserts or replaces.
- `removePosition(id)` / `remove` / `delete`, `hasPosition(id)` / `has`.
- `input(id)`, `quantity(id)`, `position(id)`, `positionsSnapshot()`.
- `greeks(id)` / `valuation(id)`, `portfolioGreeks()` / `bookGreeks()`.
- `impliedVolatility(id, marketPrice, options?)`.
- `size`, `isEmpty`, `clear`, `toArray` (sorted by id), fail-fast iteration,
  `validate()`, `serialize()`, and `BlackScholesMertonSolver.deserialize(json)`.

Portfolio Greeks are quantity-weighted sums (`quantity` may be negative for
short positions), accumulated in sorted id order for determinism.

## Complexity

| Operation | Time | Space / notes |
|-----------|------|---------------|
| `normalCdf` | O(64) | Clenshaw recurrence over the cached series |
| Price | O(1) | Two CDF evaluations |
| Full Greeks | O(1) | Fixed-order `TaylorSeries` jets and `Dual` passes |
| Implied volatility | O(k) | One price evaluation per `brent` iteration |
| `addPosition` / `setPosition` / remove | Expected O(1) | `HashMap` |
| `portfolioGreeks` | O(n log n) | Sorted snapshot plus Greek evaluation per position |
| `validate` | O(n) | Recomputes each position |

## Errors

- `TypeError` — non-object input/options, missing required numeric fields,
  non-numeric types, or non-string position ids.
- `RangeError` — non-positive spot/strike, negative volatility/time, unknown
  option type, duplicate position id, unknown solver id, or an implied
  volatility price outside the valid bracket.

## Validation and benchmark

`tests/unit/black-scholes-merton.test.ts` verifies textbook values, closed-form
grid comparisons for all Greeks, put-call parity, CDF/PDF accuracy and
derivatives, degenerate limits, implied-volatility round trips, solver
aggregation/validation/serialization/fail-fast iteration, aliases, and error
paths. `npm run benchmark:black-scholes-merton` reports pricing and Greek
throughput, implied-volatility convergence, and portfolio aggregation timings.
