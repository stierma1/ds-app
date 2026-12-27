/** European option exercise right. */
export type OptionType = "call" | "put";

/**
 * Input accepted by the A17 pricing functions. Descriptive names and the
 * conventional BSM symbols are both accepted; `spot`/`S`, `strike`/`K`,
 * `rate`/`r`, `volatility`/`sigma`, `time`/`T`, and `dividendYield`/`q` are
 * aliases. `time` is measured in years and `rate`, `volatility`, and
 * `dividendYield` are annualized decimals (for example `0.05` for 5%).
 */
export interface BlackScholesInput {
  /** Current underlying price `S`. */
  spot?: number;
  /** Strike price `K`. */
  strike?: number;
  /** Continuously compounded risk-free rate `r`. */
  rate?: number;
  /** Annualized lognormal volatility `sigma` (non-negative). */
  volatility?: number;
  /** Time to maturity `T` in years (non-negative). */
  time?: number;
  /** Continuous dividend yield `q`; defaults to 0. */
  dividendYield?: number;
  /** Exercise right; defaults to `"call"`. */
  type?: OptionType | string;
  /** Shorthand alias for `spot`. */
  S?: number;
  /** Shorthand alias for `strike`. */
  K?: number;
  /** Shorthand alias for `rate`. */
  r?: number;
  /** Shorthand alias for `volatility`. */
  sigma?: number;
  /** Shorthand alias for `time`. */
  T?: number;
  /** Shorthand alias for `dividendYield`. */
  q?: number;
  /** Alias for `spot`. */
  underlying?: number;
  /** Alias for `type`. */
  optionType?: OptionType | string;
  /** Alias for `type`. */
  kind?: OptionType | string;
  /** Alias for `type` (option right). */
  right?: OptionType | string;
}

/** Validated BSM parameters with aliases resolved and defaults applied. */
export interface NormalizedBlackScholesInput {
  readonly spot: number;
  readonly strike: number;
  readonly rate: number;
  readonly volatility: number;
  readonly time: number;
  readonly dividendYield: number;
  readonly type: OptionType;
}

/** Option price, first- and second-order sensitivities, and model diagnostics. */
export interface OptionGreeks {
  /** Discounted expected payoff under the risk-neutral measure. */
  readonly price: number;
  /** `∂V/∂S`: sensitivity to the underlying price. */
  readonly delta: number;
  /** `∂²V/∂S²`: curvature in the underlying price. */
  readonly gamma: number;
  /** `-∂V/∂T`: sensitivity to the passage of time, expressed per year. */
  readonly theta: number;
  /** `∂V/∂σ`: sensitivity to volatility, per unit (1.00 = 100 vol points). */
  readonly vega: number;
  /** `∂V/∂r`: sensitivity to the risk-free rate. */
  readonly rho: number;
  /** Cross derivative `∂²V/(∂S∂σ)`. */
  readonly vanna: number;
  /** Second derivative `∂²V/∂σ²`. */
  readonly volga: number;
  /** Log-moneyness term `d1 = (ln(S/K) + (r - q + σ²/2) T) / (σ √T)`. */
  readonly d1: number;
  /** `d2 = d1 - σ √T`. */
  readonly d2: number;
  /** Immediately exercisable value. */
  readonly intrinsic: number;
  /** `price - intrinsic`. */
  readonly timeValue: number;
  /** Forward price `S e^{-qT}` (the discounted spot leg). */
  readonly forward: number;
  /** Risk-free discount factor `e^{-rT}`. */
  readonly discountFactor: number;
  /** Dividend discount factor `e^{-qT}`. */
  readonly dividendDiscount: number;
}

/** Options accepted by {@link BlackScholesMertonSolver}. */
export interface BlackScholesSolverOptions {
  /** Initial hash-table capacity for positions; defaults to the HashMap default. */
  capacity?: number;
}

/** A stored position snapshot with its current valuation. */
export interface BlackScholesSolverEntry {
  readonly id: string;
  readonly quantity: number;
  readonly input: NormalizedBlackScholesInput;
  readonly greeks: OptionGreeks;
}

/** Aggregated first- and second-order sensitivities for a book of options. */
export interface PortfolioGreeks {
  readonly price: number;
  readonly delta: number;
  readonly gamma: number;
  readonly theta: number;
  readonly vega: number;
  readonly rho: number;
  readonly vanna: number;
  readonly volga: number;
  readonly positions: number;
}

/** Input for implied-volatility inversion: BSM parameters except volatility, plus the observed price. */
export interface ImpliedVolatilityInput extends BlackScholesInput {
  /** Observed market price of the European option. */
  price?: number;
  /** Alias for `price`. */
  marketPrice?: number;
  /** Alias for `price`. */
  targetPrice?: number;
  /** Alias for `price`. */
  observedPrice?: number;
}

/** Options for the Part 39 Brent implied-volatility solver. */
export interface ImpliedVolatilityOptions {
  /** Volatility bracket lower bound; defaults to 0. */
  lower?: number;
  /** Volatility bracket upper bound; defaults to 5 (500 vol points). */
  upper?: number;
  /** Root tolerance passed to `brent`; defaults to 1e-12. */
  tolerance?: number;
  /** Iteration budget passed to `brent`; defaults to 200. */
  maxIterations?: number;
}

/** Result of inverting the BSM price for volatility. */
export interface ImpliedVolatilityResult {
  readonly volatility: number;
  readonly price: number;
  readonly targetPrice: number;
  readonly residual: number;
  readonly iterations: number;
  readonly converged: boolean;
  readonly status: string;
}
