import {
  BandedMatrix,
  DenseMatrix,
  LowRankMatrix,
  SparseMatrix,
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
