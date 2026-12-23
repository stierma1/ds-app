/** Thrown when a direct factorization meets a zero or numerically zero pivot. */
export class SingularMatrixError extends RangeError {
  constructor(message = "Matrix is singular") {
    super(message);
    this.name = "SingularMatrixError";
  }
}

/** Thrown when a Cholesky or symmetric positive-definite query sees a non-positive pivot. */
export class NotPositiveDefiniteError extends RangeError {
  constructor(message = "Matrix is not positive definite") {
    super(message);
    this.name = "NotPositiveDefiniteError";
  }
}

/** Thrown when a decomposition that requires symmetry receives a non-symmetric matrix. */
export class NotSymmetricMatrixError extends RangeError {
  constructor(message = "Matrix is not symmetric") {
    super(message);
    this.name = "NotSymmetricMatrixError";
  }
}

/** Thrown when an iterative numeric decomposition exceeds its iteration budget. */
export class ConvergenceError extends Error {
  constructor(message = "Iteration did not converge") {
    super(message);
    this.name = "ConvergenceError";
  }
}
