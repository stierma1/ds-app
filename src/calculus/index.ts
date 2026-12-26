export type {
  CalculusReport,
  CalculusStatus,
  DerivativeReport,
  RealFunction,
  ScalarField,
  VectorField,
} from "./support.ts";

export {
  Dual,
  differentiateDual,
  dual,
  dualDerivative,
  evaluateDual,
} from "./dual.ts";
export type { DualOperand } from "./dual.ts";

export {
  TaylorSeries,
  differentiateTaylor,
  taylorSeries,
} from "./taylor.ts";
export type {
  TaylorSeriesInput,
  TaylorSeriesOperand,
} from "./taylor.ts";

export {
  FiniteDifferencePlan,
  FiniteDifferenceStencil,
  fornbergWeights,
} from "./finite-difference.ts";
export type {
  FiniteDifferencePlanOptions,
  FiniteDifferenceSide,
  FiniteDifferenceStencilOptions,
} from "./finite-difference.ts";

export {
  RichardsonTable,
  richardson,
  richardsonDerivative,
  richardsonExtrapolate,
  richardsonTable,
} from "./richardson.ts";
export type {
  RichardsonDerivativeOptions,
  RichardsonTableOptions,
} from "./richardson.ts";

export {
  SpectralDerivative,
  chebyshevLobattoNodes,
} from "./spectral.ts";
export type { SpectralDerivativeOptions } from "./spectral.ts";

export {
  CumulativeIntegral,
  SampledCurve,
  SampledIntegration,
  sampledIntegration,
} from "./sampled.ts";
export type {
  SampledCurveDerivativeOptions,
  SampledIntegrationGrid,
  SampledIntegrationMethod,
  SampledIntegrationOptions,
} from "./sampled.ts";

export {
  AdaptiveQuadrature,
  CompositeQuadrature,
  GaussKronrodRule,
  GaussLegendreRule,
  NewtonCotesRule,
  RombergTable,
  adaptiveGaussKronrod,
  adaptiveQuadrature,
  compositeQuadrature,
  compositeSimpson,
  compositeTrapezoid,
  gaussKronrod,
  gaussKronrodRule,
  gaussLegendre,
  gaussLegendreRule,
  integrate,
  isQuadratureRule,
  newtonCotes,
  newtonCotesRule,
  quadrature,
  quadratureRule,
  romberg,
  rombergTable,
} from "./quadrature.ts";
export type {
  CompositeQuadratureOptions,
  NewtonCotesRuleOptions,
  QuadratureInterval,
  QuadratureOptions,
  QuadratureResult,
  QuadratureRule,
  QuadratureRuleEvaluation,
  RombergTableOptions,
} from "./quadrature.ts";
