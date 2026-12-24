import {
  parseSerialized,
  readArray,
  readNumber,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import type { NumericMatrix } from "./types.ts";
import { dot, norm2, readMatrixInput } from "./linalg.ts";
import {
  assertFiniteNumber,
  assertFiniteVector,
  finishMatvecOutput,
  prepareMatvecOutput,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";
import type { SolveStatus } from "./krylov.ts";

/** Matrix or linear operator accepted by the sparse iterative solvers. */
export type IterativeMatrixInput =
  | NumericMatrix
  | ArrayLike<ArrayLike<number>>
  | {
      readonly rows: number;
      readonly columns: number;
      matvec(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number>;
      get?(row: number, column: number): number;
      validate?(): true | string;
    };

export type PreconditionerName = "none" | "jacobi" | "diagonal";
export type PreconditionerFunction = (
  x: ArrayLike<number>,
  out?: Float64Array,
) => ArrayLike<number>;
export type PreconditionerInput =
  | PreconditionerName
  | PreconditionerFunction
  | {
      apply(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number>;
    }
  | {
      solve(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number>;
    };

export interface IterativeSolverOptions {
  /** Relative residual tolerance on `||b - Ax|| / max(||b||, 1)`; default `1e-10`. */
  tolerance?: number;
  /** Alias for `tolerance`. */
  relativeTolerance?: number;
  /** Absolute residual tolerance; default `0` (disabled). */
  absoluteTolerance?: number;
  /** Alias for `absoluteTolerance`. */
  residualTolerance?: number;
  /** Alias for `absoluteTolerance` (common Krylov spelling). */
  atol?: number;
  /** Iteration budget; default `1000` (GMRES counts inner Arnoldi steps). */
  maxIterations?: number;
  /** Initial guess, or zero vector when omitted. */
  initialGuess?: ArrayLike<number>;
  /** Alias for `initialGuess`. */
  x0?: ArrayLike<number>;
  /** Alias for `initialGuess`. */
  initial?: ArrayLike<number>;
  /**
   * Preconditioner: `"none"`, `"jacobi"`/`"diagonal"`, or a solve callback.
   * Converged residual is always measured on the unpreconditioned system.
   */
  preconditioner?: PreconditionerInput;
}

export interface GMRESOptions extends IterativeSolverOptions {
  /** Restart length; default `min(30, n)`. */
  restart?: number;
  /** Modified Gram-Schmidt reorthogonalization pass; default `true`. */
  reorthogonalize?: boolean;
}

export interface IterativeSolveResult {
  /** Solution vector (same object as `solution` and `x`). */
  readonly value: Float64Array;
  /** Solution vector alias. */
  readonly solution: Float64Array;
  /** Solution vector alias. */
  readonly x: Float64Array;
  readonly status: SolveStatus;
  readonly iterations: number;
  /** Normalized residual `||b - Ax||_2 / max(||b||_2, 1)`. */
  readonly residual: number;
  /** Unnormalized residual `||b - Ax||_2`. */
  readonly absoluteResidual: number;
  readonly converged: boolean;
  readonly method: "cg" | "gmres" | "bicgstab";
  /** Number of GMRES restart cycles (0 for CG/BiCGSTAB). */
  readonly restarts: number;
  /** Normalized residual estimates after each completed iteration. */
  readonly history: Float64Array;
}

interface Operator {
  readonly rows: number;
  readonly columns: number;
  matvec(x: Float64Array): Float64Array;
  diagonal(): Float64Array;
  denseValues(): Float64Array;
  source: unknown;
}

interface CompiledPreconditioner {
  readonly name: string;
  apply(x: Float64Array, out: Float64Array): void;
}

interface ResolvedOptions {
  tolerance: number;
  absoluteTolerance: number;
  maxIterations: number;
  restart: number;
  reorthogonalize: boolean;
  initialGuess: Float64Array | undefined;
  preconditioner: PreconditionerInput | undefined;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object";
}

function isMatrixOperator(value: unknown): value is {
  readonly rows: number;
  readonly columns: number;
  matvec(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number>;
  get?(row: number, column: number): number;
  validate?(): true | string;
} {
  return (
    isObject(value) &&
    typeof (value as { rows?: unknown }).rows === "number" &&
    typeof (value as { columns?: unknown }).columns === "number" &&
    typeof (value as { matvec?: unknown }).matvec === "function"
  );
}

function createOperator(input: IterativeMatrixInput): Operator {
  if (isMatrixOperator(input)) {
    const rows = input.rows;
    const columns = input.columns;
    if (!Number.isInteger(rows) || rows < 0) {
      throw new TypeError("matrix.rows must be a non-negative integer");
    }
    if (!Number.isInteger(columns) || columns < 0) {
      throw new TypeError("matrix.columns must be a non-negative integer");
    }
    if (rows !== columns) {
      throw new RangeError("iterative solvers require a square matrix");
    }
    const matvec = (x: Float64Array): Float64Array => {
      const raw = input.matvec(x);
      if (!isObject(raw) || typeof (raw as { length?: unknown }).length !== "number") {
        throw new TypeError("matrix.matvec must return an array-like of numbers");
      }
      if (raw.length !== rows) {
        throw new RangeError("matrix.matvec returned a vector of the wrong length");
      }
      const result = new Float64Array(rows);
      for (let index = 0; index < rows; index++) {
        const value = raw[index];
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(`matrix.matvec result[${index}] must be a finite number`);
        }
        result[index] = value;
      }
      return result;
    };
    let diagonalCache: Float64Array | undefined;
    const diagonal = (): Float64Array => {
      if (diagonalCache !== undefined) {
        return diagonalCache;
      }
      const result = new Float64Array(rows);
      if (typeof input.get === "function") {
        for (let index = 0; index < rows; index++) {
          const value = input.get(index, index);
          if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new TypeError(`matrix diagonal entry ${index} must be finite`);
          }
          result[index] = value;
        }
      } else {
        for (let column = 0; column < columns; column++) {
          const unit = new Float64Array(columns);
          unit[column] = 1;
          const product = matvec(unit);
          result[column] = product[column] as number;
        }
      }
      diagonalCache = result;
      return result;
    };
    const denseValues = (): Float64Array => {
      if (typeof input.get !== "function") {
        throw new TypeError(
          "matrix without get() cannot be serialized; provide a matrix with entries",
        );
      }
      const values = new Float64Array(rows * columns);
      for (let row = 0; row < rows; row++) {
        for (let column = 0; column < columns; column++) {
          const value = input.get(row, column);
          if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new TypeError(`matrix entry (${row}, ${column}) must be finite`);
          }
          values[row * columns + column] = value;
        }
      }
      return values;
    };
    return { rows, columns, matvec, diagonal, denseValues, source: input };
  }
  const data = readMatrixInput(input, "matrix");
  if (data.rows !== data.columns) {
    throw new RangeError("iterative solvers require a square matrix");
  }
  const rows = data.rows;
  const values = data.values;
  const matvec = (x: Float64Array): Float64Array => {
    const result = new Float64Array(rows);
    for (let row = 0; row < rows; row++) {
      let sum = 0;
      const base = row * rows;
      for (let column = 0; column < rows; column++) {
        sum += (values[base + column] as number) * (x[column] as number);
      }
      result[row] = sum;
    }
    return result;
  };
  let diagonalCache: Float64Array | undefined;
  const diagonal = (): Float64Array => {
    if (diagonalCache === undefined) {
      const result = new Float64Array(rows);
      for (let index = 0; index < rows; index++) {
        result[index] = values[index * rows + index] as number;
      }
      diagonalCache = result;
    }
    return diagonalCache;
  };
  return {
    rows,
    columns: rows,
    matvec,
    diagonal,
    denseValues: () => values.slice(),
    source: input,
  };
}

function resolveNonNegative(value: unknown, name: string, fallback: number): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

function resolvePositiveInteger(value: unknown, name: string, fallback: number): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function resolveBoolean(value: unknown, name: string, fallback: boolean): boolean {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function assertOptionsObject(value: unknown): Record<string, unknown> {
  if (value === undefined) {
    return {};
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  return value as Record<string, unknown>;
}

function resolveIterativeOptions(
  options: IterativeSolverOptions | GMRESOptions | undefined,
  size: number,
  defaultPreconditioner: PreconditionerName,
  allowRestart: boolean,
): ResolvedOptions {
  const raw = assertOptionsObject(options);
  const initialRaw = raw.initialGuess ?? raw.x0 ?? raw.initial;
  let initialGuess: Float64Array | undefined;
  if (initialRaw !== undefined) {
    const provided = initialRaw as ArrayLike<number>;
    initialGuess = new Float64Array(size);
    assertFiniteVector(provided, size, "initialGuess");
    for (let index = 0; index < size; index++) {
      initialGuess[index] = provided[index] as number;
    }
  }
  const tolerance = resolveNonNegative(
    raw.tolerance ?? raw.relativeTolerance,
    "tolerance",
    1e-10,
  );
  const absoluteTolerance = resolveNonNegative(
    raw.absoluteTolerance ?? raw.residualTolerance ?? raw.atol,
    "absoluteTolerance",
    0,
  );
  const maxIterations = resolvePositiveInteger(raw.maxIterations, "maxIterations", 1000);
  const restart = allowRestart
    ? resolvePositiveInteger(raw.restart, "restart", Math.max(1, Math.min(30, size || 30)))
    : 1;
  const reorthogonalize = resolveBoolean(raw.reorthogonalize, "reorthogonalize", true);
  let preconditioner = raw.preconditioner as PreconditionerInput | undefined;
  if (preconditioner === undefined) {
    preconditioner = defaultPreconditioner;
  }
  return {
    tolerance,
    absoluteTolerance,
    maxIterations,
    restart,
    reorthogonalize,
    initialGuess,
    preconditioner,
  };
}

function compilePreconditioner(
  operator: Operator,
  input: PreconditionerInput | undefined,
  defaultName: PreconditionerName,
): CompiledPreconditioner {
  const resolved = input ?? defaultName;
  if (typeof resolved === "string") {
    if (resolved !== "none" && resolved !== "jacobi" && resolved !== "diagonal") {
      throw new TypeError(
        'preconditioner must be "none", "jacobi", "diagonal", or a callback',
      );
    }
    if (resolved === "none") {
      return {
        name: "none",
        apply(x, out) {
          out.set(x);
        },
      };
    }
    const diagonal = operator.diagonal();
    const inverse = new Float64Array(operator.rows);
    for (let index = 0; index < operator.rows; index++) {
      const value = diagonal[index] as number;
      inverse[index] = value === 0 ? 1 : 1 / value;
    }
    return {
      name: "jacobi",
      apply(x, out) {
        for (let index = 0; index < operator.rows; index++) {
          out[index] = (x[index] as number) * (inverse[index] as number);
        }
      },
    };
  }
  if (typeof resolved === "function") {
    return {
      name: "custom",
      apply(x, out) {
        const raw = (resolved as PreconditionerFunction)(x, out);
        if (raw === undefined) {
          for (let index = 0; index < operator.rows; index++) {
            assertFiniteNumber(out[index], `preconditioner result[${index}]`);
          }
          return;
        }
        if (!isObject(raw) || typeof (raw as { length?: unknown }).length !== "number") {
          throw new TypeError(
            "preconditioner callback must return an array-like of numbers",
          );
        }
        if (raw.length !== operator.rows) {
          throw new RangeError("preconditioner returned a vector of the wrong length");
        }
        for (let index = 0; index < operator.rows; index++) {
          out[index] = assertFiniteNumber(raw[index], `preconditioner result[${index}]`);
        }
      },
    };
  }
  if (isObject(resolved)) {
    const callback: PreconditionerFunction | undefined =
      typeof (resolved as { apply?: unknown }).apply === "function"
        ? ((resolved as { apply: PreconditionerFunction }).apply.bind(resolved) as PreconditionerFunction)
        : typeof (resolved as { solve?: unknown }).solve === "function"
          ? ((resolved as { solve: PreconditionerFunction }).solve.bind(resolved) as PreconditionerFunction)
          : undefined;
    if (callback === undefined) {
      throw new TypeError("preconditioner object must expose apply() or solve()");
    }
    return {
      name: "custom",
      apply(x, out) {
        const raw = callback(x, out) as ArrayLike<number> | undefined | void;
        if (raw === undefined) {
          for (let index = 0; index < operator.rows; index++) {
            assertFiniteNumber(out[index], `preconditioner result[${index}]`);
          }
          return;
        }
        if (!isObject(raw) || typeof (raw as { length?: unknown }).length !== "number") {
          throw new TypeError(
            "preconditioner callback must return an array-like of numbers",
          );
        }
        if (raw.length !== operator.rows) {
          throw new RangeError("preconditioner returned a vector of the wrong length");
        }
        for (let index = 0; index < operator.rows; index++) {
          out[index] = assertFiniteNumber(raw[index], `preconditioner result[${index}]`);
        }
      },
    };
  }
  throw new TypeError('preconditioner must be "none", "jacobi", "diagonal", or a callback');
}

function prepareSolveInputs(
  operator: Operator,
  b: ArrayLike<number>,
  options: ResolvedOptions,
  out?: Float64Array,
): {
  b: Float64Array;
  x: Float64Array;
  output: Float64Array | undefined;
  bNorm: number;
} {
  assertFiniteVector(b, operator.rows, "b");
  const rhs = new Float64Array(operator.rows);
  for (let index = 0; index < operator.rows; index++) {
    rhs[index] = b[index] as number;
  }
  const x =
    options.initialGuess === undefined
      ? new Float64Array(operator.rows)
      : new Float64Array(options.initialGuess);
  let output: Float64Array | undefined;
  if (out !== undefined) {
    if (!(out instanceof Float64Array)) {
      throw new TypeError("out must be a Float64Array");
    }
    if (out.length !== operator.rows) {
      throw new RangeError(`out must have length ${operator.rows}`);
    }
    output = out;
  }
  return {
    b: rhs,
    x,
    output,
    bNorm: norm2(rhs),
  };
}

function trueResidual(
  operator: Operator,
  b: Float64Array,
  x: Float64Array,
  bNorm: number,
): { vector: Float64Array; absolute: number; relative: number } {
  const product = operator.matvec(x);
  const residual = new Float64Array(operator.rows);
  for (let index = 0; index < operator.rows; index++) {
    residual[index] = (b[index] as number) - (product[index] as number);
  }
  const absolute = norm2(residual);
  return {
    vector: residual,
    absolute,
    relative: absolute / Math.max(bNorm, 1),
  };
}

function isConverged(
  relative: number,
  absolute: number,
  options: ResolvedOptions,
): boolean {
  if (!Number.isFinite(relative) || !Number.isFinite(absolute)) {
    return false;
  }
  if (relative <= options.tolerance) {
    return true;
  }
  return options.absoluteTolerance > 0 && absolute <= options.absoluteTolerance;
}

function makeResult(
  method: "cg" | "gmres" | "bicgstab",
  x: Float64Array,
  status: SolveStatus,
  iterations: number,
  residual: number,
  absoluteResidual: number,
  restarts: number,
  history: number[],
  output?: Float64Array,
): IterativeSolveResult {
  if (output !== undefined && output !== x) {
    output.set(x);
    x = output;
  } else if (output !== undefined) {
    x = finishMatvecOutput(x, output);
  }
  return {
    value: x,
    solution: x,
    x,
    status,
    iterations,
    residual,
    absoluteResidual,
    converged: status === "converged",
    method,
    restarts,
    history: Float64Array.from(history),
  };
}

function runCG(
  operator: Operator,
  b: ArrayLike<number>,
  options: ResolvedOptions,
  out?: Float64Array,
): IterativeSolveResult {
  const { b: rhs, x, output } = prepareSolveInputs(operator, b, options, out);
  const preconditioner = compilePreconditioner(operator, options.preconditioner, "jacobi");
  const n = operator.rows;
  const history: number[] = [];
  let initial = trueResidual(operator, rhs, x, norm2(rhs));
  let iterations = 0;
  if (isConverged(initial.relative, initial.absolute, options)) {
    return makeResult(
      "cg",
      x,
      "converged",
      0,
      initial.relative,
      initial.absolute,
      0,
      history,
      output,
    );
  }
  let r = initial.vector;
  let z = new Float64Array(n);
  preconditioner.apply(r, z);
  let p = new Float64Array(z);
  let rz = dot(r, z);
  let status: SolveStatus = "maxIterations";
  let absolute = initial.absolute;
  let relative = initial.relative;
  while (iterations < options.maxIterations) {
    if (!Number.isFinite(rz) || rz <= 0) {
      status = "breakdown";
      break;
    }
    const ap = operator.matvec(p);
    const pap = dot(p, ap);
    if (!Number.isFinite(pap) || pap <= 0) {
      status = "breakdown";
      break;
    }
    const alpha = rz / pap;
    if (!Number.isFinite(alpha)) {
      status = "breakdown";
      break;
    }
    for (let index = 0; index < n; index++) {
      x[index] = (x[index] as number) + alpha * (p[index] as number);
      r[index] = (r[index] as number) - alpha * (ap[index] as number);
    }
    iterations++;
    let recursive = norm2(r);
    let recursiveRelative = recursive / Math.max(norm2(rhs), 1);
    if (!Number.isFinite(recursiveRelative)) {
      status = "breakdown";
      break;
    }
    history.push(recursiveRelative);
    if (isConverged(recursiveRelative, recursive, options)) {
      const current = trueResidual(operator, rhs, x, norm2(rhs));
      absolute = current.absolute;
      relative = current.relative;
      if (isConverged(relative, absolute, options)) {
        status = "converged";
        break;
      }
      r = current.vector;
      preconditioner.apply(r, z);
      p = new Float64Array(z);
      rz = dot(r, z);
      continue;
    }
    preconditioner.apply(r, z);
    const nextRz = dot(r, z);
    if (!Number.isFinite(nextRz) || nextRz <= 0) {
      const current = trueResidual(operator, rhs, x, norm2(rhs));
      absolute = current.absolute;
      relative = current.relative;
      status = isConverged(relative, absolute, options) ? "converged" : "breakdown";
      break;
    }
    const beta = nextRz / rz;
    for (let index = 0; index < n; index++) {
      p[index] = (z[index] as number) + beta * (p[index] as number);
    }
    rz = nextRz;
  }
  const finalResidual = trueResidual(operator, rhs, x, norm2(rhs));
  absolute = finalResidual.absolute;
  relative = finalResidual.relative;
  if (isConverged(relative, absolute, options)) {
    status = "converged";
  } else if (status === "converged") {
    status = "maxIterations";
  }
  return makeResult(
    "cg",
    x,
    status,
    iterations,
    relative,
    absolute,
    0,
    history,
    output,
  );
}

function runGMRES(
  operator: Operator,
  b: ArrayLike<number>,
  options: ResolvedOptions,
  out?: Float64Array,
): IterativeSolveResult {
  const { b: rhs, x, output } = prepareSolveInputs(operator, b, options, out);
  const preconditioner = compilePreconditioner(operator, options.preconditioner, "none");
  const n = operator.rows;
  const bNorm = norm2(rhs);
  const denominator = Math.max(bNorm, 1);
  const history: number[] = [];
  let iterations = 0;
  let restarts = 0;
  let status: SolveStatus = "maxIterations";
  let current = trueResidual(operator, rhs, x, bNorm);
  if (isConverged(current.relative, current.absolute, options)) {
    return makeResult(
      "gmres",
      x,
      "converged",
      0,
      current.relative,
      current.absolute,
      0,
      history,
      output,
    );
  }
  let bestRelative = current.relative;
  let stagnantRestarts = 0;
  while (
    iterations < options.maxIterations &&
    restarts < Math.max(options.maxIterations, 1) + 1
  ) {
    restarts++;
    const remainingBudget = options.maxIterations - iterations;
    const m = Math.max(
      1,
      Math.min(options.restart, remainingBudget, Math.max(1, n)),
    );
    const basis = Array.from({ length: m + 1 }, () => new Float64Array(n));
    const h = new Float64Array((m + 1) * m);
    const cs = new Float64Array(m);
    const sn = new Float64Array(m);
    const g = new Float64Array(m + 1);
    const beta = norm2(current.vector);
    if (beta === 0) {
      status = "converged";
      break;
    }
    for (let index = 0; index < n; index++) {
      (basis[0] as Float64Array)[index] = (current.vector[index] as number) / beta;
    }
    g[0] = beta;
    let innerSteps = 0;
    let happyBreakdown = false;
    let breakdown = false;
    const scratch = new Float64Array(n);
    const preconditionedScratch = new Float64Array(n);
    for (let j = 0; j < m; j++) {
      const v = basis[j] as Float64Array;
      preconditioner.apply(v, preconditionedScratch);
      let w = operator.matvec(preconditionedScratch);
      const originalNorm = norm2(w);
      for (let i = 0; i <= j; i++) {
        const column = basis[i] as Float64Array;
        let projection = 0;
        for (let row = 0; row < n; row++) {
          projection += (column[row] as number) * (w[row] as number);
        }
        h[i * m + j] = projection;
        for (let row = 0; row < n; row++) {
          w[row] = (w[row] as number) - projection * (column[row] as number);
        }
      }
      if (options.reorthogonalize) {
        for (let i = 0; i <= j; i++) {
          const column = basis[i] as Float64Array;
          let correction = 0;
          for (let row = 0; row < n; row++) {
            correction += (column[row] as number) * (w[row] as number);
          }
          if (correction !== 0) {
            h[i * m + j] = (h[i * m + j] as number) + correction;
            for (let row = 0; row < n; row++) {
              w[row] = (w[row] as number) - correction * (column[row] as number);
            }
          }
        }
      }
      const nextNorm = norm2(w);
      if (!Number.isFinite(nextNorm) || !Number.isFinite(originalNorm)) {
        breakdown = true;
        break;
      }
      h[(j + 1) * m + j] = nextNorm;
      if (nextNorm <= 1e-14 * Math.max(originalNorm, 1)) {
        happyBreakdown = true;
        innerSteps = j + 1;
        iterations++;
        history.push(Math.abs(g[j] as number) / denominator);
      } else {
        const next = basis[j + 1] as Float64Array;
        for (let row = 0; row < n; row++) {
          next[row] = (w[row] as number) / nextNorm;
        }
        innerSteps = j + 1;
        iterations++;
      }
      for (let i = 0; i < j; i++) {
        const first = h[i * m + j] as number;
        const second = h[(i + 1) * m + j] as number;
        const c = cs[i] as number;
        const s = sn[i] as number;
        h[i * m + j] = c * first + s * second;
        h[(i + 1) * m + j] = -s * first + c * second;
      }
      const a = h[j * m + j] as number;
      const bValue = h[(j + 1) * m + j] as number;
      const magnitude = Math.hypot(a, bValue);
      if (magnitude === 0 || !Number.isFinite(magnitude)) {
        cs[j] = 1;
        sn[j] = 0;
        if (bValue === 0 && a === 0) {
          breakdown = true;
        }
      } else {
        const c = a / magnitude;
        const s = bValue / magnitude;
        cs[j] = c;
        sn[j] = s;
        h[j * m + j] = magnitude;
        h[(j + 1) * m + j] = 0;
        const gj = g[j] as number;
        g[j] = c * gj;
        g[j + 1] = -s * gj;
      }
      const estimate = Math.abs(g[j + 1] as number) / denominator;
      if (!happyBreakdown) {
        history.push(estimate);
      }
      if (happyBreakdown || estimate <= options.tolerance) {
        if (happyBreakdown) {
          // history already recorded above; avoid duplicating
        }
        break;
      }
    }
    if (innerSteps === 0) {
      status = breakdown ? "breakdown" : "maxIterations";
      break;
    }
    const k = innerSteps;
    const y = new Float64Array(k);
    for (let row = k - 1; row >= 0; row--) {
      let sum = g[row] as number;
      for (let column = row + 1; column < k; column++) {
        sum -= (h[row * m + column] as number) * (y[column] as number);
      }
      const diagonal = h[row * m + row] as number;
      if (Math.abs(diagonal) <= 1e-300 || !Number.isFinite(diagonal)) {
        status = "breakdown";
        break;
      }
      y[row] = sum / diagonal;
    }
    if (status === "breakdown") {
      current = trueResidual(operator, rhs, x, bNorm);
      break;
    }
    const correction = new Float64Array(n);
    for (let index = 0; index < k; index++) {
      const coefficient = y[index] as number;
      const column = basis[index] as Float64Array;
      for (let row = 0; row < n; row++) {
        correction[row] = (correction[row] as number) + coefficient * (column[row] as number);
      }
    }
    preconditioner.apply(correction, scratch);
    for (let row = 0; row < n; row++) {
      x[row] = (x[row] as number) + (scratch[row] as number);
    }
    current = trueResidual(operator, rhs, x, bNorm);
    if (isConverged(current.relative, current.absolute, options)) {
      status = "converged";
      break;
    }
    if (happyBreakdown) {
      status = breakdown ? "breakdown" : "breakdown";
      break;
    }
    if (current.relative >= bestRelative * (1 - 1e-12)) {
      stagnantRestarts++;
      if (stagnantRestarts >= 3) {
        status = "stagnated";
        break;
      }
    } else {
      bestRelative = current.relative;
      stagnantRestarts = 0;
    }
    if (iterations >= options.maxIterations) {
      status = "maxIterations";
      break;
    }
  }
  const finalResidual = trueResidual(operator, rhs, x, bNorm);
  if (isConverged(finalResidual.relative, finalResidual.absolute, options)) {
    status = "converged";
  } else if (status === "converged") {
    status = "maxIterations";
  }
  return makeResult(
    "gmres",
    x,
    status,
    iterations,
    finalResidual.relative,
    finalResidual.absolute,
    restarts,
    history,
    output,
  );
}

function runBiCGSTAB(
  operator: Operator,
  b: ArrayLike<number>,
  options: ResolvedOptions,
  out?: Float64Array,
): IterativeSolveResult {
  const { b: rhs, x, output } = prepareSolveInputs(operator, b, options, out);
  const preconditioner = compilePreconditioner(operator, options.preconditioner, "none");
  const n = operator.rows;
  const bNorm = norm2(rhs);
  const history: number[] = [];
  let iterations = 0;
  let status: SolveStatus = "maxIterations";
  let current = trueResidual(operator, rhs, x, bNorm);
  if (isConverged(current.relative, current.absolute, options)) {
    return makeResult(
      "bicgstab",
      x,
      "converged",
      0,
      current.relative,
      current.absolute,
      0,
      history,
      output,
    );
  }
  let r = current.vector;
  let rhat = new Float64Array(r);
  const p = new Float64Array(n);
  let v: Float64Array = new Float64Array(n);
  const phat = new Float64Array(n);
  const shat = new Float64Array(n);
  const s = new Float64Array(n);
  let rhoPrevious = 1;
  let alpha = 1;
  let omega = 1;
  let began = false;
  while (iterations < options.maxIterations) {
    const rho = dot(rhat, r);
    if (!Number.isFinite(rho) || rho === 0) {
      status = "breakdown";
      break;
    }
    if (!began) {
      p.set(r);
      began = true;
    } else {
      if (!Number.isFinite(omega) || omega === 0) {
        status = "breakdown";
        break;
      }
      const beta = (rho / rhoPrevious) * (alpha / omega);
      if (!Number.isFinite(beta)) {
        status = "breakdown";
        break;
      }
      for (let index = 0; index < n; index++) {
        p[index] =
          (r[index] as number) +
          beta * ((p[index] as number) - omega * (v[index] as number));
      }
    }
    preconditioner.apply(p, phat);
    v = operator.matvec(phat);
    const denominator = dot(rhat, v);
    if (!Number.isFinite(denominator) || denominator === 0) {
      status = "breakdown";
      break;
    }
    alpha = rho / denominator;
    if (!Number.isFinite(alpha)) {
      status = "breakdown";
      break;
    }
    for (let index = 0; index < n; index++) {
      s[index] = (r[index] as number) - alpha * (v[index] as number);
    }
    const sNorm = norm2(s);
    const sRelative = sNorm / Math.max(bNorm, 1);
    if (isConverged(sRelative, sNorm, options)) {
      for (let index = 0; index < n; index++) {
        x[index] = (x[index] as number) + alpha * (phat[index] as number);
      }
      iterations++;
      history.push(sRelative);
      const check = trueResidual(operator, rhs, x, bNorm);
      if (isConverged(check.relative, check.absolute, options)) {
        status = "converged";
        break;
      }
      r = check.vector;
      rhat = new Float64Array(r);
      p.fill(0);
      v.fill(0);
      rhoPrevious = 1;
      alpha = 1;
      omega = 1;
      began = false;
      continue;
    }
    preconditioner.apply(s, shat);
    const t = operator.matvec(shat);
    const tt = dot(t, t);
    if (!Number.isFinite(tt) || tt === 0) {
      status = "breakdown";
      break;
    }
    omega = dot(t, s) / tt;
    if (!Number.isFinite(omega) || omega === 0) {
      status = "breakdown";
      break;
    }
    for (let index = 0; index < n; index++) {
      x[index] =
        (x[index] as number) +
        alpha * (phat[index] as number) +
        omega * (shat[index] as number);
      r[index] =
        (s[index] as number) - omega * (t[index] as number);
    }
    iterations++;
    const recursive = norm2(r);
    const recursiveRelative = recursive / Math.max(bNorm, 1);
    history.push(recursiveRelative);
    if (!Number.isFinite(recursiveRelative)) {
      status = "breakdown";
      break;
    }
    if (isConverged(recursiveRelative, recursive, options)) {
      const check = trueResidual(operator, rhs, x, bNorm);
      if (isConverged(check.relative, check.absolute, options)) {
        status = "converged";
        break;
      }
      r = check.vector;
      rhat = new Float64Array(r);
      p.fill(0);
      v.fill(0);
      rhoPrevious = 1;
      alpha = 1;
      omega = 1;
      began = false;
      continue;
    }
    rhoPrevious = rho;
  }
  const finalResidual = trueResidual(operator, rhs, x, bNorm);
  if (isConverged(finalResidual.relative, finalResidual.absolute, options)) {
    status = "converged";
  } else if (status === "converged") {
    status = "maxIterations";
  }
  return makeResult(
    "bicgstab",
    x,
    status,
    iterations,
    finalResidual.relative,
    finalResidual.absolute,
    0,
    history,
    output,
  );
}

function readSerializedOptions(
  record: Record<string, unknown>,
  options: {
    restart?: boolean;
  } = {},
): IterativeSolverOptions & GMRESOptions {
  const tolerance = readNumber(record, "tolerance");
  const absoluteTolerance = readNumber(record, "absoluteTolerance");
  const maxIterations = readNumber(record, "maxIterations");
  const preconditionerRaw = readString(record, "preconditioner");
  if (
    preconditionerRaw !== "none" &&
    preconditionerRaw !== "jacobi" &&
    preconditionerRaw !== "diagonal"
  ) {
    throw new TypeError(`unsupported serialized preconditioner ${preconditionerRaw}`);
  }
  const optionsOut: IterativeSolverOptions & GMRESOptions = {
    tolerance,
    absoluteTolerance,
    maxIterations,
    preconditioner: preconditionerRaw,
  };
  if (record.initialGuess !== undefined) {
    optionsOut.initialGuess = readSerializedNumbers(record, "initialGuess");
  }
  if (options.restart) {
    const restart = readNumber(record, "restart");
    const reorthogonalize = record.reorthogonalize;
    if (typeof reorthogonalize !== "boolean") {
      throw new TypeError("reorthogonalize must be a boolean");
    }
    optionsOut.restart = restart;
    optionsOut.reorthogonalize = reorthogonalize;
  }
  return optionsOut;
}

function serializeSolver(
  type: string,
  operator: Operator,
  options: ResolvedOptions,
  preconditionerName: string,
  extra: Record<string, unknown> = {},
): string {
  const payload: Record<string, unknown> = {
    rows: operator.rows,
    columns: operator.columns,
    values: serializeNumbers(operator.denseValues()),
    tolerance: options.tolerance,
    absoluteTolerance: options.absoluteTolerance,
    maxIterations: options.maxIterations,
    preconditioner: preconditionerName,
    ...extra,
  };
  if (options.initialGuess !== undefined) {
    payload.initialGuess = serializeNumbers(options.initialGuess);
  }
  return serializeRecord(type, payload);
}

function readSerializedSolverMatrix(
  record: Record<string, unknown>,
): DenseMatrix {
  const rows = readSerializedDimension(record, "rows");
  const columns = readSerializedDimension(record, "columns");
  const values = readSerializedNumbers(record, "values", rows * columns);
  return new DenseMatrix(rows, columns, values);
}

function validateOperatorSource(operator: Operator): true | string {
  if (operator.rows !== operator.columns) {
    return "matrix must be square";
  }
  const source = operator.source as
    | { validate?: () => true | string }
    | undefined;
  if (source !== undefined && typeof source.validate === "function") {
    const validation = source.validate();
    if (validation !== true) {
      return validation;
    }
  }
  return true;
}

/** Reusable diagonal-Jacobi preconditioner `M^{-1} = diag(A)^{-1}`. */
export class JacobiPreconditioner {
  private readonly _inverse: Float64Array;

  constructor(matrix: IterativeMatrixInput) {
    const operator = createOperator(matrix);
    const diagonal = operator.diagonal();
    this._inverse = new Float64Array(operator.rows);
    for (let index = 0; index < operator.rows; index++) {
      const value = diagonal[index] as number;
      this._inverse[index] = value === 0 ? 1 : 1 / value;
    }
  }

  static fromDiagonal(diagonal: ArrayLike<number>): JacobiPreconditioner {
    assertFiniteVector(diagonal, gradientLength(diagonal), "diagonal");
    const length = diagonal.length;
    const instance = Object.create(JacobiPreconditioner.prototype) as JacobiPreconditioner;
    Object.defineProperty(instance, "_inverse", {
      value: new Float64Array(length),
      writable: false,
    });
    const inverse = (instance as unknown as { _inverse: Float64Array })._inverse;
    for (let index = 0; index < length; index++) {
      const value = diagonal[index] as number;
      inverse[index] = value === 0 ? 1 : 1 / value;
    }
    return instance;
  }

  get size(): number {
    return this._inverse.length;
  }

  get diagonalLength(): number {
    return this._inverse.length;
  }

  inverseDiagonal(): Float64Array {
    return this._inverse.slice();
  }

  apply(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this._inverse.length, "x");
    const prepared = prepareMatvecOutput(x, out, this._inverse.length);
    const target = prepared.result;
    for (let index = 0; index < this._inverse.length; index++) {
      target[index] = (x[index] as number) * (this._inverse[index] as number);
    }
    return finishMatvecOutput(target, prepared.copyTo);
  }

  solve(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.apply(x, out);
  }

  validate(): true | string {
    for (let index = 0; index < this._inverse.length; index++) {
      if (!Number.isFinite(this._inverse[index])) {
        return `inverse diagonal entry ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("JacobiPreconditioner", {
      inverseDiagonal: serializeNumbers(this._inverse),
    });
  }

  static deserialize(json: unknown): JacobiPreconditioner {
    const record = parseSerialized(json, "JacobiPreconditioner");
    const inverse = readSerializedNumbers(record, "inverseDiagonal");
    const instance = Object.create(JacobiPreconditioner.prototype) as JacobiPreconditioner;
    Object.defineProperty(instance, "_inverse", {
      value: inverse,
      writable: false,
    });
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized JacobiPreconditioner: ${validation}`);
    }
    return instance;
  }
}

function gradientLength(values: ArrayLike<number>): number {
  const length = values?.length;
  if (typeof length !== "number" || !Number.isInteger(length) || length < 0) {
    throw new TypeError("diagonal must be an array-like of numbers");
  }
  return length;
}

/** Preconditioned conjugate-gradient solver for symmetric positive definite systems. */
export class ConjugateGradient {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly tolerance: number;
  readonly absoluteTolerance: number;
  readonly maxIterations: number;
  readonly preconditioner: string;
  private readonly _operator: Operator;
  private readonly _options: ResolvedOptions;
  private readonly _preconditionerName: string;

  constructor(matrix: IterativeMatrixInput, options: IterativeSolverOptions = {}) {
    const operator = createOperator(matrix);
    this._operator = operator;
    this.rows = operator.rows;
    this.columns = operator.columns;
    this.size = operator.rows;
    this._options = resolveIterativeOptions(options, this.size, "jacobi", false);
    const compiled = compilePreconditioner(operator, this._options.preconditioner, "jacobi");
    this._preconditionerName = compiled.name;
    this.tolerance = this._options.tolerance;
    this.absoluteTolerance = this._options.absoluteTolerance;
    this.maxIterations = this._options.maxIterations;
    this.preconditioner = this._preconditionerName;
  }

  static fromMatrix(
    matrix: IterativeMatrixInput,
    options?: IterativeSolverOptions,
  ): ConjugateGradient {
    return new ConjugateGradient(matrix, options);
  }

  solve(
    b: ArrayLike<number>,
    optionsOrOut?: IterativeSolverOptions | Float64Array,
    out?: Float64Array,
  ): IterativeSolveResult {
    let callOptions: IterativeSolverOptions = {};
    let destination = out;
    if (optionsOrOut instanceof Float64Array) {
      destination = optionsOrOut;
    } else if (optionsOrOut !== undefined) {
      callOptions = optionsOrOut;
    }
    const merged = mergeOptions(this._options, callOptions);
    const resolved = resolveIterativeOptions(
      {
        tolerance: merged.tolerance,
        absoluteTolerance: merged.absoluteTolerance,
        maxIterations: merged.maxIterations,
        initialGuess: merged.initialGuess,
        preconditioner: merged.preconditioner,
      },
      this.size,
      "jacobi",
      false,
    );
    return runCG(this._operator, b, resolved, destination);
  }

  solveWith(b: ArrayLike<number>, options?: IterativeSolverOptions): IterativeSolveResult {
    return this.solve(b, options);
  }

  validate(): true | string {
    const matrixValidation = validateOperatorSource(this._operator);
    if (matrixValidation !== true) {
      return matrixValidation;
    }
    if (!Number.isFinite(this.tolerance) || this.tolerance < 0) {
      return "tolerance must be a non-negative finite number";
    }
    if (!Number.isFinite(this.absoluteTolerance) || this.absoluteTolerance < 0) {
      return "absoluteTolerance must be a non-negative finite number";
    }
    if (!Number.isInteger(this.maxIterations) || this.maxIterations <= 0) {
      return "maxIterations must be a positive integer";
    }
    if (this._options.initialGuess !== undefined) {
      if (this._options.initialGuess.length !== this.size) {
        return "initialGuess length mismatch";
      }
      for (let index = 0; index < this._options.initialGuess.length; index++) {
        if (!Number.isFinite(this._options.initialGuess[index])) {
          return "initialGuess entries must be finite";
        }
      }
    }
    return true;
  }

  serialize(): string {
    if (this._preconditionerName === "custom") {
      throw new TypeError("cannot serialize a custom preconditioner");
    }
    return serializeSolver(
      "ConjugateGradient",
      this._operator,
      this._options,
      this._preconditionerName,
    );
  }

  static deserialize(json: unknown): ConjugateGradient {
    const record = parseSerialized(json, "ConjugateGradient");
    const matrix = readSerializedSolverMatrix(record);
    const options = readSerializedOptions(record);
    const instance = new ConjugateGradient(matrix, options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized ConjugateGradient: ${validation}`);
    }
    return instance;
  }
}

function mergeOptions(
  base: ResolvedOptions,
  override: IterativeSolverOptions | GMRESOptions,
): ResolvedOptions {
  const raw = assertOptionsObject(override);
  const merged: ResolvedOptions = {
    tolerance: base.tolerance,
    absoluteTolerance: base.absoluteTolerance,
    maxIterations: base.maxIterations,
    restart: base.restart,
    reorthogonalize: base.reorthogonalize,
    initialGuess: base.initialGuess,
    preconditioner: base.preconditioner,
  };
  if (raw.tolerance !== undefined || raw.relativeTolerance !== undefined) {
    merged.tolerance = resolveNonNegative(
      raw.tolerance ?? raw.relativeTolerance,
      "tolerance",
      merged.tolerance,
    );
  }
  if (
    raw.absoluteTolerance !== undefined ||
    raw.residualTolerance !== undefined ||
    raw.atol !== undefined
  ) {
    merged.absoluteTolerance = resolveNonNegative(
      raw.absoluteTolerance ?? raw.residualTolerance ?? raw.atol,
      "absoluteTolerance",
      merged.absoluteTolerance,
    );
  }
  if (raw.maxIterations !== undefined) {
    merged.maxIterations = resolvePositiveInteger(
      raw.maxIterations,
      "maxIterations",
      merged.maxIterations,
    );
  }
  if (raw.initialGuess !== undefined || raw.x0 !== undefined || raw.initial !== undefined) {
    const provided = (raw.initialGuess ?? raw.x0 ?? raw.initial) as ArrayLike<number>;
    const length = (provided as { length?: number }).length;
    if (typeof length !== "number") {
      merged.initialGuess = undefined;
    } else {
      const copy = new Float64Array(length);
      assertFiniteVector(provided, length, "initialGuess");
      for (let index = 0; index < length; index++) {
        copy[index] = provided[index] as number;
      }
      merged.initialGuess = copy;
    }
  }
  if (raw.preconditioner !== undefined) {
    merged.preconditioner = raw.preconditioner as PreconditionerInput;
  }
  if (raw.restart !== undefined) {
    merged.restart = resolvePositiveInteger(raw.restart, "restart", merged.restart);
  }
  if (raw.reorthogonalize !== undefined) {
    merged.reorthogonalize = resolveBoolean(
      raw.reorthogonalize,
      "reorthogonalize",
      merged.reorthogonalize,
    );
  }
  return merged;
}

/** Restarted GMRES solver for general square linear systems. */
export class GMRES {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly tolerance: number;
  readonly absoluteTolerance: number;
  readonly maxIterations: number;
  readonly restart: number;
  readonly reorthogonalize: boolean;
  readonly preconditioner: string;
  private readonly _operator: Operator;
  private readonly _options: ResolvedOptions;
  private readonly _preconditionerName: string;

  constructor(matrix: IterativeMatrixInput, options: GMRESOptions = {}) {
    const operator = createOperator(matrix);
    this._operator = operator;
    this.rows = operator.rows;
    this.columns = operator.columns;
    this.size = operator.rows;
    this._options = resolveIterativeOptions(options, this.size, "none", true);
    const compiled = compilePreconditioner(operator, this._options.preconditioner, "none");
    this._preconditionerName = compiled.name;
    this.tolerance = this._options.tolerance;
    this.absoluteTolerance = this._options.absoluteTolerance;
    this.maxIterations = this._options.maxIterations;
    this.restart = this._options.restart;
    this.reorthogonalize = this._options.reorthogonalize;
    this.preconditioner = this._preconditionerName;
  }

  static fromMatrix(matrix: IterativeMatrixInput, options?: GMRESOptions): GMRES {
    return new GMRES(matrix, options);
  }

  solve(
    b: ArrayLike<number>,
    optionsOrOut?: GMRESOptions | Float64Array,
    out?: Float64Array,
  ): IterativeSolveResult {
    let callOptions: GMRESOptions = {};
    let destination = out;
    if (optionsOrOut instanceof Float64Array) {
      destination = optionsOrOut;
    } else if (optionsOrOut !== undefined) {
      callOptions = optionsOrOut;
    }
    const merged = mergeOptions(this._options, callOptions);
    const resolved = resolveIterativeOptions(
      {
        tolerance: merged.tolerance,
        absoluteTolerance: merged.absoluteTolerance,
        maxIterations: merged.maxIterations,
        initialGuess: merged.initialGuess,
        preconditioner: merged.preconditioner,
        restart: merged.restart,
        reorthogonalize: merged.reorthogonalize,
      },
      this.size,
      "none",
      true,
    );
    return runGMRES(this._operator, b, resolved, destination);
  }

  validate(): true | string {
    const matrixValidation = validateOperatorSource(this._operator);
    if (matrixValidation !== true) {
      return matrixValidation;
    }
    if (!Number.isFinite(this.tolerance) || this.tolerance < 0) {
      return "tolerance must be a non-negative finite number";
    }
    if (!Number.isFinite(this.absoluteTolerance) || this.absoluteTolerance < 0) {
      return "absoluteTolerance must be a non-negative finite number";
    }
    if (!Number.isInteger(this.maxIterations) || this.maxIterations <= 0) {
      return "maxIterations must be a positive integer";
    }
    if (!Number.isInteger(this.restart) || this.restart <= 0) {
      return "restart must be a positive integer";
    }
    if (this._options.initialGuess !== undefined) {
      if (this._options.initialGuess.length !== this.size) {
        return "initialGuess length mismatch";
      }
      for (let index = 0; index < this._options.initialGuess.length; index++) {
        if (!Number.isFinite(this._options.initialGuess[index])) {
          return "initialGuess entries must be finite";
        }
      }
    }
    return true;
  }

  serialize(): string {
    if (this._preconditionerName === "custom") {
      throw new TypeError("cannot serialize a custom preconditioner");
    }
    return serializeSolver("GMRES", this._operator, this._options, this._preconditionerName, {
      restart: this._options.restart,
      reorthogonalize: this._options.reorthogonalize,
    });
  }

  static deserialize(json: unknown): GMRES {
    const record = parseSerialized(json, "GMRES");
    const matrix = readSerializedSolverMatrix(record);
    const options = readSerializedOptions(record, { restart: true });
    const instance = new GMRES(matrix, options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized GMRES: ${validation}`);
    }
    return instance;
  }
}

/** Stabilized biconjugate-gradient (BiCGSTAB) solver for general square systems. */
export class BiCGSTAB {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly tolerance: number;
  readonly absoluteTolerance: number;
  readonly maxIterations: number;
  readonly preconditioner: string;
  private readonly _operator: Operator;
  private readonly _options: ResolvedOptions;
  private readonly _preconditionerName: string;

  constructor(matrix: IterativeMatrixInput, options: IterativeSolverOptions = {}) {
    const operator = createOperator(matrix);
    this._operator = operator;
    this.rows = operator.rows;
    this.columns = operator.columns;
    this.size = operator.rows;
    this._options = resolveIterativeOptions(options, this.size, "none", false);
    const compiled = compilePreconditioner(operator, this._options.preconditioner, "none");
    this._preconditionerName = compiled.name;
    this.tolerance = this._options.tolerance;
    this.absoluteTolerance = this._options.absoluteTolerance;
    this.maxIterations = this._options.maxIterations;
    this.preconditioner = this._preconditionerName;
  }

  static fromMatrix(
    matrix: IterativeMatrixInput,
    options?: IterativeSolverOptions,
  ): BiCGSTAB {
    return new BiCGSTAB(matrix, options);
  }

  solve(
    b: ArrayLike<number>,
    optionsOrOut?: IterativeSolverOptions | Float64Array,
    out?: Float64Array,
  ): IterativeSolveResult {
    let callOptions: IterativeSolverOptions = {};
    let destination = out;
    if (optionsOrOut instanceof Float64Array) {
      destination = optionsOrOut;
    } else if (optionsOrOut !== undefined) {
      callOptions = optionsOrOut;
    }
    const merged = mergeOptions(this._options, callOptions);
    const resolved = resolveIterativeOptions(
      {
        tolerance: merged.tolerance,
        absoluteTolerance: merged.absoluteTolerance,
        maxIterations: merged.maxIterations,
        initialGuess: merged.initialGuess,
        preconditioner: merged.preconditioner,
      },
      this.size,
      "none",
      false,
    );
    return runBiCGSTAB(this._operator, b, resolved, destination);
  }

  validate(): true | string {
    const matrixValidation = validateOperatorSource(this._operator);
    if (matrixValidation !== true) {
      return matrixValidation;
    }
    if (!Number.isFinite(this.tolerance) || this.tolerance < 0) {
      return "tolerance must be a non-negative finite number";
    }
    if (!Number.isFinite(this.absoluteTolerance) || this.absoluteTolerance < 0) {
      return "absoluteTolerance must be a non-negative finite number";
    }
    if (!Number.isInteger(this.maxIterations) || this.maxIterations <= 0) {
      return "maxIterations must be a positive integer";
    }
    if (this._options.initialGuess !== undefined) {
      if (this._options.initialGuess.length !== this.size) {
        return "initialGuess length mismatch";
      }
      for (let index = 0; index < this._options.initialGuess.length; index++) {
        if (!Number.isFinite(this._options.initialGuess[index])) {
          return "initialGuess entries must be finite";
        }
      }
    }
    return true;
  }

  serialize(): string {
    if (this._preconditionerName === "custom") {
      throw new TypeError("cannot serialize a custom preconditioner");
    }
    return serializeSolver(
      "BiCGSTAB",
      this._operator,
      this._options,
      this._preconditionerName,
    );
  }

  static deserialize(json: unknown): BiCGSTAB {
    const record = parseSerialized(json, "BiCGSTAB");
    const matrix = readSerializedSolverMatrix(record);
    const options = readSerializedOptions(record);
    const instance = new BiCGSTAB(matrix, options);
    const validation = instance.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized BiCGSTAB: ${validation}`);
    }
    return instance;
  }
}

/** One-shot preconditioned conjugate-gradient solve. */
export function conjugateGradient(
  matrix: IterativeMatrixInput,
  b: ArrayLike<number>,
  options?: IterativeSolverOptions & { out?: Float64Array },
): IterativeSolveResult {
  const out = options?.out;
  const solver = new ConjugateGradient(matrix, options);
  return solver.solve(b, out);
}

/** One-shot restarted GMRES solve. */
export function gmres(
  matrix: IterativeMatrixInput,
  b: ArrayLike<number>,
  options?: GMRESOptions & { out?: Float64Array },
): IterativeSolveResult {
  const out = options?.out;
  const solver = new GMRES(matrix, options);
  return solver.solve(b, out);
}

/** One-shot BiCGSTAB solve. */
export function bicgstab(
  matrix: IterativeMatrixInput,
  b: ArrayLike<number>,
  options?: IterativeSolverOptions & { out?: Float64Array },
): IterativeSolveResult {
  const out = options?.out;
  const solver = new BiCGSTAB(matrix, options);
  return solver.solve(b, out);
}

export const cg = conjugateGradient;
export const biCGSTAB = bicgstab;
export const bicgStab = bicgstab;
export const GMRESSolver = GMRES;
export const CGSolver = ConjugateGradient;
export const BiCGSTABSolver = BiCGSTAB;
