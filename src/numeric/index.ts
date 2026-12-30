export { BandedMatrix } from "./banded.ts";
export {
  CholeskyFactorization,
} from "./cholesky.ts";
export type { CholeskyOptions } from "./cholesky.ts";
export { Complex } from "./complex.ts";
export { ConvolutionPlan, convolve, correlate } from "./convolution.ts";
export type {
  ConvolutionCallOptions,
  ConvolutionMethod,
  ConvolutionMode,
  ConvolutionOptions,
} from "./convolution.ts";
export { DCTPlan, dct, idct } from "./dct.ts";
export type {
  DCTNormalization,
  DCTOptions,
  DCTType,
} from "./dct.ts";
export { DenseMatrix, DenseMatrixView, DenseVector } from "./dense.ts";
export {
  ConvergenceError,
  NotPositiveDefiniteError,
  NotSymmetricMatrixError,
  SingularMatrixError,
} from "./errors.ts";
export {
  GeneralizedEigen,
} from "./generalized-eigen.ts";
export type { GeneralizedEigenOptions } from "./generalized-eigen.ts";
export {
  KrylovSubspace,
} from "./krylov.ts";
export type {
  ComplexRitzPair,
  GmresState,
  KrylovMode,
  KrylovOptions,
  RealRitzPair,
  SolveStatus,
} from "./krylov.ts";
export {
  FFTPlan,
  fft,
  ifft,
  isPowerOfTwo,
  nextPowerOfTwo,
} from "./fft.ts";
export { FFTPlan2D } from "./fft-2d.ts";
export type {
  FFTNormalization,
  FFTPlan2DOptions,
  FFTPlan2DOutput,
} from "./fft-2d.ts";
export type {
  ComplexLike,
  FFTAlgorithm,
  FFTInput,
  FFTInputElement,
} from "./fft.ts";
export { LowRankMatrix } from "./low-rank.ts";
export type { FactorMatrixInput } from "./low-rank.ts";
export { LUFactorization } from "./lu.ts";
export type { LUOptions } from "./lu.ts";
export {
  PowerSpectralDensity,
  periodogram,
  powerSpectrumFrequencies,
  welch,
} from "./psd.ts";
export type {
  PSDDetrend,
  PSDOptions,
  PSDScaling,
  PSDWindow,
} from "./psd.ts";
export { QRFactorization } from "./qr.ts";
export { RealFFTPlan } from "./real-fft.ts";
export type { RealFFTOptions } from "./real-fft.ts";
export type { QROptions } from "./qr.ts";
export { SchurDecomposition } from "./schur.ts";
export type { SchurOptions } from "./schur.ts";
export {
  SparseMatrix,
  SparseMatrixBuilder,
} from "./sparse.ts";
export type { SparseFormat } from "./sparse.ts";
export {
  CirculantMatrix,
  DiagonalMatrix,
  HankelMatrix,
  PermutationMatrix,
  ToeplitzMatrix,
  VandermondeMatrix,
} from "./structured.ts";
export { ShortTimeFourierTransform, stft } from "./stft.ts";
export type { STFTOptions, STFTWindow } from "./stft.ts";
export { SVDFactorization } from "./svd.ts";
export type { SVDOptions } from "./svd.ts";
export {
  SymmetricEigen,
} from "./symmetric-eigen.ts";
export type {
  EigenvalueOrder,
  SymmetricEigenOptions,
} from "./symmetric-eigen.ts";
export {
  SymmetricMatrix,
} from "./symmetric.ts";
export type {
  SymmetricFromDenseOptions,
  SymmetricMatrixOptions,
  SymmetricStorage,
} from "./symmetric.ts";
export type {
  MatrixEntry,
  MatrixEntryInput,
  MatrixFormat,
  NumericMatrix,
} from "./types.ts";
export type { MatrixInput } from "./linalg.ts";
export {
  besselI0,
  blackman,
  blackmanWindow,
  createWindow,
  hamming,
  hammingWindow,
  hann,
  hannWindow,
  kaiser,
  kaiserWindow,
  rectangular,
  rectangularWindow,
  windowCoherentGain,
  windowEnergy,
  windowFunction,
  windowStats,
  Window,
  WindowDefinition,
} from "./windows.ts";
export type {
  WindowOptions,
  WindowStats,
  WindowSymmetry,
  WindowType,
} from "./windows.ts";
export { ChebyshevSeries, chebyshevNodes } from "./chebyshev.ts";
export { Polynomial, companionMatrix } from "./polynomial.ts";
export type {
  DivisionResult,
  PolynomialGcdOptions,
  PolynomialInput,
  SquareFreeFactor,
} from "./polynomial.ts";
export {
  addPolynomials,
  derivativePolynomial,
  evaluatePolynomial,
  multiplyPolynomials,
  polynomialDegree,
  subtractPolynomials,
  trimPolynomialCoefficients,
} from "./polynomial.ts";
export { SubproductTree } from "./multipoint.ts";
export { SturmSequence } from "./sturm.ts";
export type {
  SturmInterval,
  SturmIsolationOptions,
  SturmOptions,
} from "./sturm.ts";
export {
  aberth,
  aberthEhrlich,
  bairstow,
  balancedCompanionMatrix,
  closedFormRoots,
  companionMatrixRoots,
  companionRoots,
  durandKerner,
  findPolynomialRoots,
  polynomialRoots,
  quadraticRoots,
  sturmRealRoots,
  sturmRoots,
} from "./polynomial-roots.ts";
export type {
  PolynomialRealRootOptions,
  PolynomialRoot,
  PolynomialRootList,
  PolynomialRootMethod,
  PolynomialRootReport,
  PolynomialRootsOptions,
} from "./polynomial-roots.ts";
export {
  bisection,
  bisectionRoot,
  brent,
  brentRoot,
  halley,
  halleyRoot,
  newton,
  newtonRoot,
  ridders,
  riddersRoot,
  secant,
  secantRoot,
} from "./root-finding.ts";
export type {
  RootBracket,
  RootStatus,
  ScalarRootOptions,
  ScalarRootResult,
} from "./root-finding.ts";
export {
  BiCGSTAB,
  BiCGSTABSolver,
  BiCGSTAB as BiCGStabSolver,
  CGSolver,
  ConjugateGradient,
  GMRES,
  GMRESSolver,
  JacobiPreconditioner,
  biCGSTAB,
  bicgStab,
  bicgstab,
  cg,
  conjugateGradient,
  gmres,
} from "./iterative.ts";
export type {
  GMRESOptions,
  IterativeMatrixInput,
  IterativeSolveResult,
  IterativeSolverOptions,
  PreconditionerFunction,
  PreconditionerInput,
  PreconditionerName,
} from "./iterative.ts";
export {
  AdaptiveQuadrature,
  GaussKronrodRule,
  GaussLegendreRule,
  adaptiveGaussKronrod,
  adaptiveQuadrature,
  gaussKronrod,
  gaussKronrodRule,
  gaussLegendre,
  gaussLegendreRule,
  integrate,
  quadrature,
} from "./quadrature.ts";
export type {
  QuadratureInterval,
  QuadratureOptions,
  QuadratureResult,
  QuadratureRuleEvaluation,
} from "./quadrature.ts";
export {
  DormandPrince,
  DormandPrinceIntegrator,
  ImplicitEuler,
  ImplicitEulerIntegrator,
  RK4,
  RK4Integrator,
  backwardEuler,
  dopri5,
  dormandPrince,
  dormandPrince54,
  implicitEuler,
  rk4,
} from "./ode.ts";
export type {
  DormandPrinceOptions,
  ImplicitEulerOptions,
  ODEFunction,
  ODEInitialValue,
  ODEJacobianInput,
  ODEResult,
  ODEState,
  RK4Options,
  ScalarODEFunction,
  SystemODEFunction,
} from "./ode.ts";
