# A17 — Black-Scholes-Merton Option Pricing and Greeks

**Module:** `ds-app/applications/black-scholes-merton` · **Status:** implemented ·
**Builds on:** Part 8 (hash tables), Part 39 (numeric: `ChebyshevSeries`, `brent`), Part 40 (calculus: `Dual`, `TaylorSeries`)

## Use case

Price European call and put options under the Black-Scholes-Merton (BSM)
model and report their sensitivities ("the Greeks") for a single option or a
book of positions. The same quantities are used by traders to hedge, by risk
systems to aggregate exposure, and by model validation to invert market prices
for implied volatility. This application shows how the library's automatic
differentiation and numeric structures replace hand-differentiated formulas:
the option value is written once against abstract arithmetic, and the
structure machinery produces Delta, Gamma, Theta, Vega, Rho, Vanna, and Volga.

## Problem

For a European option with spot `S`, strike `K`, continuously compounded rate
`r`, dividend yield `q`, annualized volatility `σ`, and time to maturity `T`
(in years), the BSM value is

```text
d1 = (ln(S/K) + (r - q + σ²/2) T) / (σ √T)
d2 = d1 - σ √T
C  = S e^{-qT} Φ(d1) - K e^{-rT} Φ(d2)
P  = K e^{-rT} Φ(-d2) - S e^{-qT} Φ(-d1)
```

where `Φ` is the standard normal CDF. The Greeks are derivatives of `V`:
Delta `∂V/∂S`, Gamma `∂²V/∂S²`, Theta `-∂V/∂T`, Vega `∂V/∂σ`, Rho `∂V/∂r`,
plus the second-order cross terms Vanna `∂²V/(∂S∂σ)` and Volga `∂²V/∂σ²`.
The implementation must:

- evaluate `Φ` to near machine accuracy without a runtime dependency;
- evaluate the value once and obtain derivatives by propagating arithmetic
  rather than duplicating formulas;
- invert `C` or `P` for `σ` with a bracketed root finder;
- handle `T = 0` and `σ = 0` limits, dividends, aliases, and malformed input;
- aggregate position-weighted Greeks deterministically over a named book.

## How it is solved

### Normal distribution with a Chebyshev series

`Φ(x)` is evaluated by a Part 39 `ChebyshevSeries` of degree 64 fitted on
`[-8, 8]` and scaled by `x / 8`. The series coefficients are stored once and
evaluated in O(64) with the stable Clenshaw recurrence; outside the interval
the CDF saturates to `0` or `1`. The standard normal PDF is evaluated directly
from `exp(-x²/2) / √(2π)`. The CDF approximation has a maximum absolute error
near `2e-14` over the fitted interval, which is below the tolerance needed for
prices and Greeks at typical market parameters.

### Greeks by automatic differentiation

The pricing expression is written against the Part 40 arithmetic structures,
not differentiated by hand:

1. **Delta and Gamma.** A second-order `TaylorSeries` jet is created in `S`
   around the current spot. `ln`, `exp`, division, multiplication, and the
   CDF composition all propagate Taylor coefficients; differentiating the
   resulting series twice yields `price`, `Delta`, and `Gamma` in one pass.
   The CDF of a Taylor jet is built from the local derivatives of `Φ`
   (`Φ' = φ`, `Φ'' = -xφ`, higher orders from the probabilists' Hermite
   recurrence) and composed with the `d1`/`d2` jets via `TaylorSeries.compose`.
2. **Theta and Rho.** A Part 40 `Dual` carries `value + derivative · ε` in
   `T` and in `r` respectively. The forward-mode pass returns the derivative
   at the expansion point; Theta is `-dV/dT`, the standard calendar-time
   convention, and Rho is `dV/dr`.
3. **Vega and Volga.** A second-order `TaylorSeries` jet in `σ` evaluates the
   price as volatility varies, yielding `Vega` from the first derivative and
   `Volga` from the second. `Vanna = ∂Delta/∂σ` is evaluated from the
   closed-form `-e^{-qT} φ(d1) d2 / σ`, which is shared by calls and puts.

Degenerate limits are explicit: at `T = 0` the option is worth its intrinsic
value with step-function Delta; at `σ = 0` the payoff is the discounted
forward intrinsic value with deterministic Delta, Theta, and Rho. Both paths
return finite fields and report the limiting `d1`/`d2`.

### Implied volatility

The market price is a monotone function of volatility for a fixed option.
`impliedVolatility` normalizes the input (without requiring a volatility
field), checks the no-arbitrage lower bound at `σ = 0`, brackets the root on
`[lower, upper]` (expanding the upper bound if requested and needed), and
calls Part 39's derivative-free `brent` root finder. It accepts either
`{ ...input, price }`, aliases such as `marketPrice`, or the positional
`(marketPrice, input, options)` form, and returns the volatility, repriced
value, residual, iteration count, and convergence status.

### Position book

`BlackScholesMertonSolver` extends `ContainerBase` and stores named positions
in a Part 8 `HashMap`. Each position keeps the normalized input and a signed
quantity. `portfolioGreeks()` iterates positions in sorted id order and
accumulates quantity-weighted price and Greek exposures. `validate()` checks
the hash table and recomputes every position's Greeks; `serialize()` and
`deserialize()` round-trip the normalized positions while recomputing derived
Greeks on demand.

## Structures used

| Part | Structure | Role |
|------|-----------|------|
| 39 | `ChebyshevSeries` | Clenshaw evaluation of the standard normal CDF |
| 39 | `brent` | Bracketed implied-volatility inversion |
| 40 | `TaylorSeries` (jets) | Delta, Gamma, Vega, and Volga via forward Taylor arithmetic |
| 40 | `Dual` | Theta and Rho via forward-mode automatic differentiation |
| 8 | `HashMap` | Named position book in `BlackScholesMertonSolver` |
| Core | `ContainerBase`, serialization, error types | Container contract, validation, and JSON round-trip |

## Complexity summary

| Operation | Cost | Notes |
|-----------|------|-------|
| Normal CDF | O(64) | One Clenshaw pass over the cached series |
| Price only | O(1) | Closed-form with two CDF evaluations |
| Full Greeks | O(1) | Two fixed-order jets plus two dual passes |
| Implied volatility | O(iterations) | Brent iterations, each one price evaluation |
| Add/set/remove position | Expected O(1) | Part 8 `HashMap` |
| Portfolio Greeks | O(n log n) | Sorted snapshots plus one Greek pass per position |
| `validate()` | O(n) | Checks table and recomputes every position |

## Example

```js
import {
  BlackScholesMertonSolver,
  blackScholesMerton,
  impliedVolatility,
} from 'ds-app/applications/black-scholes-merton';

const call = {
  spot: 100,
  strike: 100,
  rate: 0.05,
  volatility: 0.2,
  time: 1,
  type: 'call',
};
const greeks = blackScholesMerton(call);
greeks.price;   // 10.450583572185...
greeks.delta;   // 0.636830651175...
greeks.gamma;   // 0.018762017345...
greeks.theta;   // -6.414027546438...  (per year)
greeks.vega;    // 37.524034691693...
greeks.rho;     // 53.232481545374...

impliedVolatility({ ...call, price: greeks.price }).volatility; // ≈ 0.2

const book = new BlackScholesMertonSolver();
book.addPosition('long-call', call, 2);
book.addPosition('short-put', { ...call, strike: 90, type: 'put' }, -1);
book.portfolioGreeks().delta;   // signed net delta
book.validate();                // true
```

## Validation and benchmark data

- `tests/unit/black-scholes-merton.test.ts` checks the textbook call and put
  values against high-precision references, compares every Greek against
  independent closed-form BSM formulas over a grid of spot, volatility, time,
  dividend, and call/put combinations, verifies put-call parity and the
  Chebyshev CDF/PDF against tabulated values and finite-difference CDF
  derivatives, exercises expiry and zero-volatility limits, round-trips
  implied volatility, and covers solver aggregation, validation, fail-fast
  iteration, serialization, aliases, and malformed inputs.
- `npm run benchmark:black-scholes-merton` prices and differentiates a seeded
  option universe (default 100,000 options), reports per-second throughput for
  price-only and full-Greek evaluation, measures implied-volatility convergence
  on sampled prices, and times repeated portfolio Greek aggregation for a
  512-position book. Pass the option count as the first argument to change the
  workload.
