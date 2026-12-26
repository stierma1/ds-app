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

export {
  BUTCHER_TABLEAUX,
  ButcherTableau,
  bogackiShampine32Tableau,
  bogackiShampineTableau,
  butcherTableau,
  bs23Tableau,
  cashKarpTableau,
  classicalRK4Tableau,
  dopri5Tableau,
  dormandPrince54Tableau,
  dormandPrinceTableau,
  eulerTableau,
  fehlbergTableau,
  forwardEulerTableau,
  heunTableau,
  implicitEulerTableau,
  implicitMidpointTableau,
  implicitTrapezoidalTableau,
  lobattoIIIATableau,
  midpointTableau,
  namedTableau,
  resolveTableau,
  rk4Tableau,
  rkf45Tableau,
  tableauByName,
  tableauFor,
  trapezoidalTableau,
} from "./tableau.ts";
export type { ButcherTableauOptions, ResolvedTableauFields } from "./tableau.ts";

export {
  DenseOutput,
  DORMAND_PRINCE_DENSE_P,
  dormandPrinceCoefficients,
  hermiteCoefficients,
  truncatePolynomial,
} from "./dense-output.ts";
export type { DenseOutputOptions } from "./dense-output.ts";

export {
  EventDetector,
  ODEEventRecord,
  classifyEventCrossing,
  normalizeEventDetector,
  normalizeEvents,
} from "./events.ts";
export type {
  ODEEvent,
  ODEEventCrossingDirection,
  ODEEventDirection,
  ODEEventDirectionInput,
  ODEEventFunction,
  ODEEventOptions,
  ODEEventRecordInit,
} from "./events.ts";

export {
  StepSizeController,
  stepSizeController,
} from "./step-size.ts";
export type {
  StepSizeControllerMode,
  StepSizeControllerModeInput,
  StepSizeControllerOptions,
  StepSizeControllerUpdate,
} from "./step-size.ts";

export {
  GenericRungeKuttaIntegrator,
  ImplicitRungeKutta,
  ImplicitRungeKuttaIntegrator,
  ODEProblem,
  ODESolution,
  RungeKuttaIntegrator,
  bogackiShampineSolve,
  bs23Solve,
  cashKarpSolve,
  classicalRK4Solve,
  dormandPrinceSolve,
  dopri5Solve,
  fehlbergSolve,
  implicitEulerSolve,
  implicitMidpointSolve,
  implicitRKSolve,
  integrateODE,
  ode,
  rk4Solve,
  rungeKutta,
  solveBogackiShampine,
  solveCashKarp,
  solveDormandPrince,
  solveFehlberg,
  solveIVP,
  solveImplicitEuler,
  solveImplicitMidpoint,
  solveImplicitRK,
  solveODE,
  solveRK4,
  solveTrapezoidal,
  solveWithTableau,
  trapezoidalSolve,
} from "./ode.ts";
export type {
  ODEDenseOutputMethod,
  ODEFunction,
  ODEInitialValue,
  ODEJacobianFunction,
  ODEJacobianValue,
  ODEProblemConfig,
  ODESolverOptions,
  ODEState,
  ODETerminationReason,
} from "./ode.ts";
