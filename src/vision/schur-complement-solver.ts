import { CholeskyFactorization } from "../numeric/cholesky.ts";
import { DenseMatrix } from "../numeric/dense.ts";
import { ConjugateGradient } from "../numeric/iterative.ts";
import { assertFiniteVector } from "../numeric/support.ts";
import { BlockSparseMatrix } from "./block-sparse-matrix.ts";

export type SchurComplementMethod =
  | "dense-cholesky"
  | "conjugate-gradient";
export type SchurDampingMode = "additive" | "multiplicative";
export type SchurSolveStatus = "converged" | "maxIterations" | "breakdown";

export interface SchurComplementSolverOptions {
  eliminatedFrom: number;
  method?: SchurComplementMethod;
  tolerance?: number;
  maxIterations?: number;
}

export interface SchurSolveOptions {
  damping?: number;
  dampingMode?: SchurDampingMode;
}

export interface SchurSolveResult {
  step: Float64Array;
  reducedSize: number;
  status: SchurSolveStatus;
}

interface Connection {
  cameraBlock: number;
  rows: number;
  columns: number;
  values: Float64Array;
}

interface PointData {
  factor: CholeskyFactorization;
  inverse: Float64Array;
  size: number;
  start: number;
}

interface StoredCameraBlock {
  blockRow: number;
  blockColumn: number;
  rows: number;
  columns: number;
  values: Float64Array;
  mirror: boolean;
}

function assertNonNegativeFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

function applyDamping(
  values: Float64Array,
  size: number,
  damping: number,
  mode: SchurDampingMode,
): void {
  if (damping === 0) {
    return;
  }
  const factor = mode === "multiplicative" ? 1 + damping : 0;
  for (let index = 0; index < size; index++) {
    const position = index * size + index;
    const current = values[position] as number;
    values[position] =
      mode === "multiplicative" ? current * factor : current + damping;
  }
}

function multiplyMatrices(
  a: ArrayLike<number>,
  aRows: number,
  aColumns: number,
  b: ArrayLike<number>,
  bRows: number,
  bColumns: number,
): Float64Array {
  const result = new Float64Array(aRows * bColumns);
  for (let row = 0; row < aRows; row++) {
    const aBase = row * aColumns;
    for (let column = 0; column < bColumns; column++) {
      let sum = 0;
      for (let k = 0; k < bRows; k++) {
        sum +=
          (a[aBase + k] as number) * (b[k * bColumns + column] as number);
      }
      result[row * bColumns + column] = sum;
    }
  }
  return result;
}

function multiplyMatrixVector(
  matrix: ArrayLike<number>,
  rows: number,
  columns: number,
  vector: ArrayLike<number>,
): Float64Array {
  const result = new Float64Array(rows);
  for (let row = 0; row < rows; row++) {
    const base = row * columns;
    let sum = 0;
    for (let column = 0; column < columns; column++) {
      sum +=
        (matrix[base + column] as number) * (vector[column] as number);
    }
    result[row] = sum;
  }
  return result;
}

function transposeMultiplyMatrixVector(
  matrix: ArrayLike<number>,
  rows: number,
  columns: number,
  vector: ArrayLike<number>,
): Float64Array {
  const result = new Float64Array(columns);
  for (let row = 0; row < rows; row++) {
    const value = vector[row] as number;
    const base = row * columns;
    for (let column = 0; column < columns; column++) {
      result[column] =
        (result[column] as number) +
        (matrix[base + column] as number) * value;
    }
  }
  return result;
}

/**
 * Eliminates a block-diagonal trailing block from a symmetric block-sparse
 * Hessian and solves the reduced camera/parameter system.
 */
export class SchurComplementSolver {
  readonly eliminatedFrom: number;
  readonly method: SchurComplementMethod;
  readonly tolerance: number;
  readonly maxIterations: number;

  constructor(options: SchurComplementSolverOptions) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    if (
      typeof options.eliminatedFrom !== "number" ||
      !Number.isInteger(options.eliminatedFrom)
    ) {
      throw new TypeError("eliminatedFrom must be an integer");
    }
    if (options.eliminatedFrom < 0) {
      throw new RangeError("eliminatedFrom must be non-negative");
    }
    const method = options.method ?? "dense-cholesky";
    if (method !== "dense-cholesky" && method !== "conjugate-gradient") {
      throw new TypeError(
        'method must be "dense-cholesky" or "conjugate-gradient"',
      );
    }
    const tolerance = assertNonNegativeFinite(
      options.tolerance ?? 1e-10,
      "tolerance",
    );
    const maxIterations = options.maxIterations ?? 1000;
    if (
      typeof maxIterations !== "number" || !Number.isInteger(maxIterations)
    ) {
      throw new TypeError("maxIterations must be an integer");
    }
    if (maxIterations <= 0) {
      throw new RangeError("maxIterations must be positive");
    }
    this.eliminatedFrom = options.eliminatedFrom;
    this.method = method;
    this.tolerance = tolerance;
    this.maxIterations = maxIterations;
  }

  solve(
    hessian: BlockSparseMatrix,
    gradient: ArrayLike<number>,
    options: SchurSolveOptions = {},
  ): SchurSolveResult {
    if (!(hessian instanceof BlockSparseMatrix)) {
      throw new TypeError("hessian must be a BlockSparseMatrix");
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const damping = assertNonNegativeFinite(options.damping ?? 0, "damping");
    const dampingMode = options.dampingMode ?? "additive";
    if (dampingMode !== "additive" && dampingMode !== "multiplicative") {
      throw new TypeError(
        'dampingMode must be "additive" or "multiplicative"',
      );
    }
    assertFiniteVector(gradient, hessian.rows, "gradient");
    if (hessian.rows !== hessian.columns) {
      throw new RangeError("hessian must be square");
    }
    if (hessian.blockRows !== hessian.blockColumns) {
      throw new RangeError("hessian must have the same number of block rows and columns");
    }
    const eliminatedFrom = this.eliminatedFrom;
    if (eliminatedFrom > hessian.blockColumns) {
      throw new RangeError("eliminatedFrom exceeds the number of block columns");
    }
    const blockCount = hessian.blockRows;
    const rowSizes = hessian.rowBlockSizes;
    const columnSizes = hessian.columnBlockSizes;
    for (let index = 0; index < blockCount; index++) {
      if ((rowSizes[index] as number) !== (columnSizes[index] as number)) {
        throw new RangeError("hessian row and column block sizes must match");
      }
    }
    const starts = new Array<number>(blockCount + 1);
    starts[0] = 0;
    for (let index = 0; index < blockCount; index++) {
      starts[index + 1] =
        (starts[index] as number) + (rowSizes[index] as number);
    }
    const reducedSize = starts[eliminatedFrom] as number;
    const totalSize = hessian.rows;
    const gradientValues = new Float64Array(totalSize);
    for (let index = 0; index < totalSize; index++) {
      gradientValues[index] = gradient[index] as number;
    }
    const zeroFailure = (): SchurSolveResult => ({
      step: new Float64Array(totalSize),
      reducedSize,
      status: "breakdown",
    });

    for (let br = eliminatedFrom; br < blockCount; br++) {
      for (const bc of hessian.blocksInRow(br)) {
        if (bc >= eliminatedFrom && bc !== br) {
          throw new RangeError(
            "the eliminated block-diagonal part must not have off-diagonal blocks",
          );
        }
      }
    }

    const pointCount = blockCount - eliminatedFrom;
    const connections: Connection[][] = Array.from(
      { length: pointCount },
      () => [],
    );
    for (let br = 0; br < eliminatedFrom; br++) {
      for (const bc of hessian.blocksInRow(br)) {
        if (bc >= eliminatedFrom) {
          const block = hessian.block(br, bc);
          if (block === undefined) {
            continue;
          }
          (connections[bc - eliminatedFrom] as Connection[]).push({
            cameraBlock: br,
            rows: rowSizes[br] as number,
            columns: columnSizes[bc] as number,
            values: block,
          });
        }
      }
    }

    const cameraBlocks: StoredCameraBlock[] = [];
    for (let br = 0; br < eliminatedFrom; br++) {
      for (const bc of hessian.blocksInRow(br)) {
        if (bc >= eliminatedFrom) {
          continue;
        }
        const values = hessian.block(br, bc);
        if (values === undefined) {
          continue;
        }
        const mirror =
          br !== bc && hessian.block(bc, br) === undefined;
        cameraBlocks.push({
          blockRow: br,
          blockColumn: bc,
          rows: rowSizes[br] as number,
          columns: columnSizes[bc] as number,
          values,
          mirror,
        });
      }
    }

    const points: PointData[] = [];
    for (let point = 0; point < pointCount; point++) {
      const blockIndex = eliminatedFrom + point;
      const size = rowSizes[blockIndex] as number;
      const start = starts[blockIndex] as number;
      const source = hessian.block(blockIndex, blockIndex);
      const block = new Float64Array(size * size);
      if (source !== undefined) {
        if (source.length !== size * size) {
          return zeroFailure();
        }
        block.set(source);
      }
      applyDamping(block, size, damping, dampingMode);
      let factor: CholeskyFactorization;
      let inverse: Float64Array;
      try {
        factor = new CholeskyFactorization(
          new DenseMatrix(size, size, block),
        );
        inverse = factor.inverse().toArray();
      } catch {
        return zeroFailure();
      }
      for (let index = 0; index < inverse.length; index++) {
        if (!Number.isFinite(inverse[index])) {
          return zeroFailure();
        }
      }
      points.push({ factor, inverse, size, start });
    }

    const reducedRhs = gradientValues.slice(0, reducedSize);
    for (let point = 0; point < pointCount; point++) {
      const info = points[point] as PointData;
      if (info.size === 0) {
        continue;
      }
      const gC = gradientValues.slice(info.start, info.start + info.size);
      const y = multiplyMatrixVector(
        info.inverse,
        info.size,
        info.size,
        gC,
      );
      for (const connection of connections[point] as Connection[]) {
        const product = multiplyMatrixVector(
          connection.values,
          connection.rows,
          connection.columns,
          y,
        );
        const cameraStart = starts[connection.cameraBlock] as number;
        for (let row = 0; row < connection.rows; row++) {
          reducedRhs[cameraStart + row] =
            (reducedRhs[cameraStart + row] as number) -
            (product[row] as number);
        }
      }
    }

    let deltaReduced: Float64Array;
    let status: SchurSolveStatus;
    if (reducedSize === 0) {
      deltaReduced = new Float64Array(0);
      status = "converged";
    } else if (this.method === "dense-cholesky") {
      const dense = new Float64Array(reducedSize * reducedSize);
      for (const block of cameraBlocks) {
        const rowBase = starts[block.blockRow] as number;
        const columnBase = starts[block.blockColumn] as number;
        for (let row = 0; row < block.rows; row++) {
          for (let column = 0; column < block.columns; column++) {
            const value = block.values[row * block.columns + column] as number;
            dense[(rowBase + row) * reducedSize + columnBase + column] = value;
            if (block.mirror) {
              dense[
                (columnBase + column) * reducedSize + rowBase + row
              ] = value;
            }
          }
        }
      }
      for (let index = 0; index < reducedSize; index++) {
        const position = index * reducedSize + index;
        const current = dense[position] as number;
        dense[position] =
          dampingMode === "multiplicative"
            ? current * (1 + damping)
            : current + damping;
      }
      for (let point = 0; point < pointCount; point++) {
        const info = points[point] as PointData;
        const pointConnections = connections[point] as Connection[];
        if (pointConnections.length === 0) {
          continue;
        }
        const whitened: Float64Array[] = pointConnections.map((connection) =>
          multiplyMatrices(
            connection.values,
            connection.rows,
            connection.columns,
            info.inverse,
            info.size,
            info.size,
          ),
        );
        for (let a = 0; a < pointConnections.length; a++) {
          const connA = pointConnections[a] as Connection;
          const wA = whitened[a] as Float64Array;
          for (let b = a; b < pointConnections.length; b++) {
            const connB = pointConnections[b] as Connection;
            const rowStartA = starts[connA.cameraBlock] as number;
            const rowStartB = starts[connB.cameraBlock] as number;
            const sizeA = connA.rows;
            const sizeB = connB.rows;
            if (connA.cameraBlock === connB.cameraBlock) {
              for (let row = 0; row < sizeA; row++) {
                const wBase = row * info.size;
                for (let column = row; column < sizeB; column++) {
                  const eBase = column * info.size;
                  let sum = 0;
                  for (let k = 0; k < info.size; k++) {
                    sum +=
                      (wA[wBase + k] as number) *
                      (connB.values[eBase + k] as number);
                  }
                  dense[(rowStartA + row) * reducedSize + rowStartA + column] =
                    (dense[
                      (rowStartA + row) * reducedSize + rowStartA + column
                    ] as number) - sum;
                  if (row !== column) {
                    dense[
                      (rowStartA + column) * reducedSize + rowStartA + row
                    ] =
                      (dense[
                        (rowStartA + column) * reducedSize + rowStartA + row
                      ] as number) - sum;
                  }
                }
              }
            } else {
              for (let row = 0; row < sizeA; row++) {
                const wBase = row * info.size;
                for (let column = 0; column < sizeB; column++) {
                  const eBase = column * info.size;
                  let sum = 0;
                  for (let k = 0; k < info.size; k++) {
                    sum +=
                      (wA[wBase + k] as number) *
                      (connB.values[eBase + k] as number);
                  }
                  const upperPosition =
                    (rowStartA + row) * reducedSize + rowStartB + column;
                  const lowerPosition =
                    (rowStartB + column) * reducedSize + rowStartA + row;
                  dense[upperPosition] =
                    (dense[upperPosition] as number) - sum;
                  dense[lowerPosition] =
                    (dense[lowerPosition] as number) - sum;
                }
              }
            }
          }
        }
      }
      try {
        const factorization = new CholeskyFactorization(
          new DenseMatrix(reducedSize, reducedSize, dense),
        );
        deltaReduced = factorization.solve(reducedRhs);
      } catch {
        return zeroFailure();
      }
      for (let index = 0; index < deltaReduced.length; index++) {
        if (!Number.isFinite(deltaReduced[index])) {
          return zeroFailure();
        }
      }
      status = "converged";
    } else {
      const diagonalBlocks: Float64Array[] = [];
      for (let br = 0; br < eliminatedFrom; br++) {
        const size = rowSizes[br] as number;
        const start = starts[br] as number;
        const block = new Float64Array(size * size);
        for (let row = 0; row < size; row++) {
          for (let column = 0; column < size; column++) {
            block[row * size + column] = hessian.get(
              start + row,
              start + column,
            );
          }
        }
        applyDamping(block, size, damping, dampingMode);
        diagonalBlocks.push(block);
      }
      for (let point = 0; point < pointCount; point++) {
        const info = points[point] as PointData;
        for (const connection of connections[point] as Connection[]) {
          const size = connection.rows;
          const block = diagonalBlocks[connection.cameraBlock] as Float64Array;
          const whitened = multiplyMatrices(
            connection.values,
            connection.rows,
            connection.columns,
            info.inverse,
            info.size,
            info.size,
          );
          for (let row = 0; row < size; row++) {
            const wBase = row * info.size;
            for (let column = row; column < size; column++) {
              const eBase = column * info.size;
              let sum = 0;
              for (let k = 0; k < info.size; k++) {
                sum +=
                  (whitened[wBase + k] as number) *
                  (connection.values[eBase + k] as number);
              }
              block[row * size + column] =
                (block[row * size + column] as number) - sum;
              if (row !== column) {
                block[column * size + row] =
                  (block[column * size + row] as number) - sum;
              }
            }
          }
        }
      }
      const preconditionBlocks: Float64Array[] = [];
      for (let br = 0; br < eliminatedFrom; br++) {
        const size = rowSizes[br] as number;
        const block = diagonalBlocks[br] as Float64Array;
        let inverse: Float64Array | undefined;
        try {
          const factorization = new CholeskyFactorization(
            new DenseMatrix(size, size, block),
          );
          inverse = factorization.inverse().toArray();
        } catch {
          inverse = undefined;
        }
        if (
          inverse === undefined ||
          inverse.some((value) => !Number.isFinite(value))
        ) {
          const fallback = new Float64Array(size * size);
          for (let index = 0; index < size; index++) {
            const value = block[index * size + index] as number;
            fallback[index * size + index] =
              value === 0 || !Number.isFinite(value) ? 1 : 1 / value;
          }
          inverse = fallback;
        }
        preconditionBlocks.push(inverse);
      }
      const diagonalB = new Float64Array(reducedSize);
      for (let index = 0; index < reducedSize; index++) {
        diagonalB[index] = hessian.get(index, index);
      }
      const preconditioner = {
        apply(x: ArrayLike<number>, out?: Float64Array): ArrayLike<number> {
          const result = out ?? new Float64Array(reducedSize);
          let offset = 0;
          for (let br = 0; br < eliminatedFrom; br++) {
            const size = rowSizes[br] as number;
            const inverse = preconditionBlocks[br] as Float64Array;
            for (let row = 0; row < size; row++) {
              let sum = 0;
              const base = row * size;
              for (let column = 0; column < size; column++) {
                sum +=
                  (inverse[base + column] as number) *
                  (x[offset + column] as number);
              }
              result[offset + row] = sum;
            }
            offset += size;
          }
          return result;
        },
      };
      const operator = {
        rows: reducedSize,
        columns: reducedSize,
        matvec(x: ArrayLike<number>): Float64Array {
          const result = new Float64Array(reducedSize);
          for (const block of cameraBlocks) {
            const rowBase = starts[block.blockRow] as number;
            const columnBase = starts[block.blockColumn] as number;
            for (let row = 0; row < block.rows; row++) {
              let sum = 0;
              const base = row * block.columns;
              for (let column = 0; column < block.columns; column++) {
                sum +=
                  (block.values[base + column] as number) *
                  (x[columnBase + column] as number);
              }
              result[rowBase + row] =
                (result[rowBase + row] as number) + sum;
            }
            if (block.mirror) {
              const mirrorRowBase = starts[block.blockColumn] as number;
              const mirrorColumnBase = starts[block.blockRow] as number;
              for (let column = 0; column < block.columns; column++) {
                let sum = 0;
                for (let row = 0; row < block.rows; row++) {
                  sum +=
                    (block.values[row * block.columns + column] as number) *
                    (x[mirrorColumnBase + row] as number);
                }
                result[mirrorRowBase + column] =
                  (result[mirrorRowBase + column] as number) + sum;
              }
            }
          }
          for (let index = 0; index < reducedSize; index++) {
            result[index] =
              (result[index] as number) +
              (dampingMode === "multiplicative"
                ? damping * (diagonalB[index] as number) * (x[index] as number)
                : damping * (x[index] as number));
          }
          for (let point = 0; point < pointCount; point++) {
            const info = points[point] as PointData;
            const pointConnections = connections[point] as Connection[];
            if (pointConnections.length === 0) {
              continue;
            }
            const rhs = new Float64Array(info.size);
            for (const connection of pointConnections) {
              const cameraStart = starts[connection.cameraBlock] as number;
              for (let column = 0; column < info.size; column++) {
                let sum = 0;
                for (let row = 0; row < connection.rows; row++) {
                  sum +=
                    (connection.values[row * info.size + column] as number) *
                    (x[cameraStart + row] as number);
                }
                rhs[column] = (rhs[column] as number) + sum;
              }
            }
            const solved = multiplyMatrixVector(
              info.inverse,
              info.size,
              info.size,
              rhs,
            );
            for (const connection of pointConnections) {
              const cameraStart = starts[connection.cameraBlock] as number;
              const product = multiplyMatrixVector(
                connection.values,
                connection.rows,
                connection.columns,
                solved,
              );
              for (let row = 0; row < connection.rows; row++) {
                result[cameraStart + row] =
                  (result[cameraStart + row] as number) -
                  (product[row] as number);
              }
            }
          }
          return result;
        },
      };
      const cg = new ConjugateGradient(operator, {
        tolerance: this.tolerance,
        maxIterations: this.maxIterations,
        preconditioner,
      });
      const cgResult = cg.solve(reducedRhs);
      deltaReduced = cgResult.value;
      let finite = true;
      for (let index = 0; index < deltaReduced.length; index++) {
        if (!Number.isFinite(deltaReduced[index])) {
          finite = false;
          break;
        }
      }
      if (!finite || cgResult.status === "breakdown") {
        return zeroFailure();
      }
      status =
        cgResult.status === "converged"
          ? "converged"
          : cgResult.status === "maxIterations"
            ? "maxIterations"
            : "breakdown";
      if (status === "breakdown") {
        return zeroFailure();
      }
    }

    const step = new Float64Array(totalSize);
    for (let index = 0; index < reducedSize; index++) {
      step[index] = deltaReduced[index] as number;
    }
    for (let point = 0; point < pointCount; point++) {
      const info = points[point] as PointData;
      const rhs = gradientValues.slice(info.start, info.start + info.size);
      for (const connection of connections[point] as Connection[]) {
        const cameraStart = starts[connection.cameraBlock] as number;
        for (let column = 0; column < info.size; column++) {
          let sum = 0;
          for (let row = 0; row < connection.rows; row++) {
            sum +=
              (connection.values[row * info.size + column] as number) *
              (deltaReduced[cameraStart + row] as number);
          }
          rhs[column] = (rhs[column] as number) - sum;
        }
      }
      let deltaC: Float64Array;
      try {
        deltaC = info.factor.solve(rhs);
      } catch {
        return zeroFailure();
      }
      for (let index = 0; index < info.size; index++) {
        const value = deltaC[index] as number;
        if (!Number.isFinite(value)) {
          return zeroFailure();
        }
        step[info.start + index] = value;
      }
    }
    return { step, reducedSize, status };
  }
}
