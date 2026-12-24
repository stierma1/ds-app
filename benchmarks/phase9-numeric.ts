import {
  BandedMatrix,
  ChebyshevSeries,
  CholeskyFactorization,
  DenseMatrix,
  KrylovSubspace,
  LowRankMatrix,
  LUFactorization,
  Polynomial,
  QRFactorization,
  SchurDecomposition,
  SparseMatrix,
  SparseMatrixBuilder,
  SturmSequence,
  SubproductTree,
  SVDFactorization,
  SymmetricEigen,
  adaptiveQuadrature,
  bicgstab,
  brent,
  conjugateGradient,
  dormandPrince,
  gmres,
  implicitEuler,
  polynomialRoots,
  rk4,
} from "../src/numeric/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const size = Number(process.argv[2] ?? 400);
const random = seeded(0x0a39);

console.log(`Numeric matrix benchmark: ${size} x ${size}`);

const dense = new DenseMatrix(size, size);
for (let row = 0; row < size; row++) {
  for (let column = 0; column < size; column++) {
    dense.set(row, column, random() - 0.5);
  }
}
const vector = new Float64Array(size);
for (let index = 0; index < size; index++) {
  vector[index] = random() - 0.5;
}

const denseMs = milliseconds(() => {
  dense.matvec(vector);
});
console.log(`dense matvec: ${denseMs.toFixed(2)} ms`);

const sparse = SparseMatrix.fromDense(dense, { tolerance: 0.45 });
const sparseMs = milliseconds(() => {
  sparse.matvec(vector);
});
console.log(
  `sparse CSR matvec: nnz=${sparse.nnz}, ${sparseMs.toFixed(2)} ms`,
);

const banded = new BandedMatrix(size, size, 2, 2);
for (let row = 0; row < size; row++) {
  for (let column = Math.max(0, row - 2); column <= Math.min(size - 1, row + 2); column++) {
    banded.set(row, column, dense.get(row, column));
  }
}
const bandedMs = milliseconds(() => {
  banded.matvec(vector);
});
console.log(`banded banded-width-5 matvec: ${bandedMs.toFixed(2)} ms`);

const rank = Math.min(8, size);
const u = new Float64Array(size * rank);
const v = new Float64Array(size * rank);
for (let index = 0; index < u.length; index++) {
  u[index] = random() - 0.5;
  v[index] = random() - 0.5;
}
const lowRank = new LowRankMatrix(size, size, rank, u, v);
const lowRankMs = milliseconds(() => {
  lowRank.matvec(vector);
});
console.log(
  `low-rank matvec: rank=${rank}, ${lowRankMs.toFixed(2)} ms`,
);
console.log(`all valid: ${dense.validate() === true && sparse.validate() === true && banded.validate() === true && lowRank.validate() === true}`);

const factorSize = Number(process.argv[3] ?? Math.min(64, size));
const factorRandom = seeded(0x0b39);
console.log(`Numeric factorization benchmark: ${factorSize} x ${factorSize}`);
const factorValues = new Float64Array(factorSize * factorSize);
for (let index = 0; index < factorValues.length; index++) {
  factorValues[index] = factorRandom() - 0.5;
}
const general = new DenseMatrix(factorSize, factorSize, factorValues);
const symmetric = new DenseMatrix(factorSize, factorSize);
for (let row = 0; row < factorSize; row++) {
  for (let column = 0; column <= row; column++) {
    const value = row === column
      ? factorSize + factorRandom() * 4
      : factorRandom() - 0.5;
    symmetric.set(row, column, value);
    symmetric.set(column, row, value);
  }
}

let factorisation: LUFactorization | undefined;
const luMs = milliseconds(() => {
  factorisation = new LUFactorization(general);
});
console.log(`LU factorization: ${luMs.toFixed(2)} ms (${factorisation?.validate() === true})`);

const choleskyMs = milliseconds(() => {
  new CholeskyFactorization(symmetric);
});
console.log(`Cholesky factorization: ${choleskyMs.toFixed(2)} ms`);

let qr: QRFactorization | undefined;
const qrMs = milliseconds(() => {
  qr = new QRFactorization(general, { columnPivoting: true });
});
console.log(`QR factorization (pivoted): ${qrMs.toFixed(2)} ms (rank=${qr?.rank})`);

const svdMs = milliseconds(() => {
  new SVDFactorization(general);
});
console.log(`SVD (one-sided Jacobi): ${svdMs.toFixed(2)} ms`);

const eigenMs = milliseconds(() => {
  new SymmetricEigen(symmetric);
});
console.log(`Symmetric eigendecomposition: ${eigenMs.toFixed(2)} ms`);

const schurMs = milliseconds(() => {
  new SchurDecomposition(general);
});
console.log(`Schur decomposition: ${schurMs.toFixed(2)} ms`);

const krylovStart = new Float64Array(factorSize);
for (let index = 0; index < factorSize; index++) {
  krylovStart[index] = factorRandom() - 0.5;
}
let krylov: KrylovSubspace | undefined;
const krylovMs = milliseconds(() => {
  krylov = new KrylovSubspace(symmetric, {
    start: krylovStart,
    dimension: Math.min(16, factorSize),
  });
});
console.log(
  `Krylov Lanczos basis (k=${krylov?.dimension}): ${krylovMs.toFixed(2)} ms`,
);

const polynomialDegree = Number(process.argv[4] ?? Math.min(64, factorSize));
const nodes = Array.from(
  { length: polynomialDegree },
  (_, index) => Math.cos(((2 * index + 1) * Math.PI) / (2 * polynomialDegree)),
);
console.log(`Numeric polynomial benchmark: degree ${polynomialDegree}`);
const polynomial = Polynomial.fromRoots(nodes);
const tree = new SubproductTree(nodes);
const treeMs = milliseconds(() => {
  tree.evaluate(polynomial);
});
console.log(`subproduct tree build + multipoint evaluation: ${treeMs.toFixed(2)} ms (${tree.validate() === true})`);
const sampleValues = nodes.map((x) => 1 / (1 + x * x));
const interpolationMs = milliseconds(() => {
  tree.interpolate(sampleValues);
});
console.log(`multipoint interpolation: ${interpolationMs.toFixed(2)} ms`);
const multiplyMs = milliseconds(() => {
  polynomial.multiply(polynomial);
});
console.log(`polynomial multiply (degree ${polynomialDegree}): ${multiplyMs.toFixed(2)} ms`);
const sturm = new SturmSequence(polynomial);
const sturmMs = milliseconds(() => {
  sturm.countRoots(-2, 2);
});
console.log(`Sturm count over [-2, 2]: ${sturmMs.toFixed(2)} ms (${sturm.validate() === true})`);
const realMs = milliseconds(() => {
  sturm.realRoots({ precision: 1e-8 });
});
console.log(`Sturm real-root isolation + refinement: ${realMs.toFixed(2)} ms`);
const chebyshev = ChebyshevSeries.fromPowerBasis(polynomial);
const chebyshevMs = milliseconds(() => {
  chebyshev.evaluate(0.25);
  chebyshev.derivative().evaluate(-0.25);
});
console.log(`Chebyshev Clenshaw evaluation + derivative: ${chebyshevMs.toFixed(2)} ms`);
const rootsMs = milliseconds(() => {
  polynomialRoots(polynomial, { method: "aberth" });
});
console.log(`Aberth all-roots solve: ${rootsMs.toFixed(2)} ms`);
const scalarMs = milliseconds(() => {
  brent((x) => Math.cos(x) - x, 0, 1);
});
console.log(`Brent scalar solve: ${scalarMs.toFixed(2)} ms`);

console.log("Numeric iterative, quadrature, and ODE benchmark");
const iterativeBuilder = new SparseMatrixBuilder(size, size);
for (let row = 0; row < size; row++) {
  iterativeBuilder.add(row, row, 2);
  if (row > 0) iterativeBuilder.add(row, row - 1, -1);
  if (row + 1 < size) iterativeBuilder.add(row, row + 1, -1);
}
const poisson = iterativeBuilder.build("csr");
const poissonRhs = new Float64Array(size);
for (let index = 0; index < size; index++) {
  poissonRhs[index] = random() - 0.5;
}
const cgMs = milliseconds(() => {
  conjugateGradient(poisson, poissonRhs, { tolerance: 1e-10 });
});
console.log(`CG on sparse Poisson (n=${size}, nnz=${poisson.nnz}): ${cgMs.toFixed(2)} ms`);
const gmresMs = milliseconds(() => {
  gmres(poisson, poissonRhs, { tolerance: 1e-10, restart: 30 });
});
console.log(`GMRES on sparse Poisson: ${gmresMs.toFixed(2)} ms`);
const bicgstabMs = milliseconds(() => {
  bicgstab(poisson, poissonRhs, { tolerance: 1e-10 });
});
console.log(`BiCGSTAB on sparse Poisson: ${bicgstabMs.toFixed(2)} ms`);
const adaptiveQuadratureMs = milliseconds(() => {
  adaptiveQuadrature((x) => 1 / (1 + x * x), 0, 1, { tolerance: 1e-12 });
});
console.log(`Adaptive Gauss-Kronrod quadrature: ${adaptiveQuadratureMs.toFixed(2)} ms`);
const rk4Ms = milliseconds(() => {
  rk4((t, y) => -y, 0, 1, 1, { steps: 100 });
});
console.log(`RK4 fixed-step integration: ${rk4Ms.toFixed(2)} ms`);
const dormandPrinceMs = milliseconds(() => {
  dormandPrince((t, y) => -y, 0, 1, 1, { tolerance: 1e-9 });
});
console.log(`Dormand-Prince adaptive integration: ${dormandPrinceMs.toFixed(2)} ms`);
const implicitEulerMs = milliseconds(() => {
  implicitEuler((t, y) => -y, 0, 1, 1, { steps: 100 });
});
console.log(`Implicit Euler integration: ${implicitEulerMs.toFixed(2)} ms`);
