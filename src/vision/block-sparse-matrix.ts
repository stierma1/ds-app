import {
  parseSerialized,
  readArray,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import { HashMap } from "../hash-tables/separate-chaining.ts";
import { DenseMatrix } from "../numeric/dense.ts";
import { SparseMatrix } from "../numeric/sparse.ts";
import {
  assertFiniteVector,
  assertIndexValue,
  finishMatvecOutput,
  prepareMatvecOutput,
  readFiniteArray,
} from "../numeric/support.ts";
import type { MatrixEntryInput, NumericMatrix } from "../numeric/types.ts";

const SYMMETRY_TOLERANCE = 1e-9;

function readBlockSizes(value: unknown, name: string): number[] {
  if (
    value === null ||
    typeof value !== "object" ||
    typeof (value as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array of positive integers`);
  }
  const array = value as ArrayLike<number>;
  const length = array.length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  const sizes: number[] = [];
  for (let index = 0; index < length; index++) {
    const size = array[index];
    if (typeof size !== "number" || !Number.isInteger(size)) {
      throw new TypeError(`${name}[${index}] must be an integer`);
    }
    if (size <= 0) {
      throw new RangeError(`${name}[${index}] must be positive`);
    }
    sizes.push(size);
  }
  return sizes;
}

function buildStarts(sizes: readonly number[]): number[] {
  const starts = new Array<number>(sizes.length + 1);
  starts[0] = 0;
  for (let index = 0; index < sizes.length; index++) {
    starts[index + 1] = (starts[index] as number) + (sizes[index] as number);
  }
  return starts;
}

function blockIndex(offsets: readonly number[], index: number): number {
  let low = 0;
  let high = offsets.length - 1;
  while (low + 1 < high) {
    const middle = (low + high) >>> 1;
    if ((offsets[middle] as number) <= index) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

function transposeBlock(
  values: ArrayLike<number>,
  rows: number,
  columns: number,
): Float64Array {
  const result = new Float64Array(rows * columns);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      result[column * rows + row] =
        values[row * columns + column] as number;
    }
  }
  return result;
}

function readSerializedBlockSizes(
  record: Record<string, unknown>,
  key: string,
): number[] {
  const raw = readArray(record, key);
  const sizes: number[] = [];
  for (let index = 0; index < raw.length; index++) {
    const value = readNumberValue(raw[index], `${key}[${index}]`);
    if (!Number.isInteger(value)) {
      throw new TypeError(`${key}[${index}] must be an integer`);
    }
    if (value <= 0) {
      throw new TypeError(`${key}[${index}] must be positive`);
    }
    sizes.push(value);
  }
  return sizes;
}

/**
 * Block-sparse matrix with fixed block sizes per block row and column. Blocks
 * are stored row-major and keyed by `(blockRow, blockColumn)`.
 */
export class BlockSparseMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format = "block-sparse" as const;
  readonly blockRows: number;
  readonly blockColumns: number;
  private readonly _rowSizes: number[];
  private readonly _columnSizes: number[];
  private readonly _rowStarts: number[];
  private readonly _columnStarts: number[];
  private readonly _blocks: HashMap<number, Float64Array>;
  private readonly _rowColumns: Array<Set<number>>;
  private _symmetric = false;

  constructor(
    rowBlockSizes: readonly number[],
    columnBlockSizes: readonly number[],
  ) {
    this._rowSizes = readBlockSizes(rowBlockSizes, "rowBlockSizes");
    this._columnSizes = readBlockSizes(
      columnBlockSizes,
      "columnBlockSizes",
    );
    this.blockRows = this._rowSizes.length;
    this.blockColumns = this._columnSizes.length;
    this._rowStarts = buildStarts(this._rowSizes);
    this._columnStarts = buildStarts(this._columnSizes);
    this.rows = this._rowStarts[this.blockRows] as number;
    this.columns = this._columnStarts[this.blockColumns] as number;
    this._blocks = new HashMap<number, Float64Array>();
    this._rowColumns = Array.from(
      { length: this.blockRows },
      () => new Set<number>(),
    );
  }

  get rowBlockSizes(): readonly number[] {
    return this._rowSizes;
  }

  get columnBlockSizes(): readonly number[] {
    return this._columnSizes;
  }

  get symmetric(): boolean {
    return this._symmetric;
  }

  addBlock(
    blockRow: number,
    blockColumn: number,
    values: ArrayLike<number>,
  ): void {
    let br = assertIndexValue(blockRow, this.blockRows, "blockRow");
    let bc = assertIndexValue(blockColumn, this.blockColumns, "blockColumn");
    let r = this._rowSizes[br] as number;
    let c = this._columnSizes[bc] as number;
    let data = readFiniteArray(values, "values", r * c);
    if (this._symmetric && br > bc) {
      data = transposeBlock(data, r, c);
      const swappedBr = bc;
      const swappedBc = br;
      br = swappedBr;
      bc = swappedBc;
      const swappedR = this._rowSizes[br] as number;
      const swappedC = this._columnSizes[bc] as number;
      r = swappedR;
      c = swappedC;
    }
    const key = br * this.blockColumns + bc;
    const existing = this._blocks.get(key);
    if (existing !== undefined) {
      for (let index = 0; index < existing.length; index++) {
        existing[index] =
          (existing[index] as number) + (data[index] as number);
      }
      return;
    }
    this._blocks.set(key, data);
    (this._rowColumns[br] as Set<number>).add(bc);
  }

  block(blockRow: number, blockColumn: number): Float64Array | undefined {
    const br = assertIndexValue(blockRow, this.blockRows, "blockRow");
    const bc = assertIndexValue(blockColumn, this.blockColumns, "blockColumn");
    return this._blocks.get(br * this.blockColumns + bc);
  }

  blocksInRow(blockRow: number): Iterable<number> {
    const br = assertIndexValue(blockRow, this.blockRows, "blockRow");
    return Array.from(this._rowColumns[br] as Set<number>).sort(
      (a, b) => a - b,
    );
  }

  get(row: number, column: number): number {
    assertIndexValue(row, this.rows, "row");
    assertIndexValue(column, this.columns, "column");
    const br = blockIndex(this._rowStarts, row);
    const bc = blockIndex(this._columnStarts, column);
    const localRow = row - (this._rowStarts[br] as number);
    const localColumn = column - (this._columnStarts[bc] as number);
    const direct = this._blocks.get(br * this.blockColumns + bc);
    if (direct !== undefined) {
      return direct[
        localRow * (this._columnSizes[bc] as number) + localColumn
      ] as number;
    }
    if (this._symmetric && bc < br) {
      const upper = this._blocks.get(bc * this.blockColumns + br);
      if (upper !== undefined) {
        const rowSize = this._rowSizes[bc] as number;
        const columnSize = this._columnSizes[br] as number;
        if (rowSize === this._columnSizes[bc] && columnSize === this._rowSizes[br]) {
          return upper[
            localColumn * columnSize + localRow
          ] as number;
        }
      }
    }
    return 0;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    result.fill(0);
    for (const [key, values] of this._blocks.entries()) {
      const br = Math.floor(key / this.blockColumns);
      const bc = key - br * this.blockColumns;
      const r = this._rowSizes[br] as number;
      const c = this._columnSizes[bc] as number;
      const rowBase = this._rowStarts[br] as number;
      const columnBase = this._columnStarts[bc] as number;
      for (let row = 0; row < r; row++) {
        const valueBase = row * c;
        let sum = 0;
        for (let column = 0; column < c; column++) {
          sum +=
            (values[valueBase + column] as number) *
            (x[columnBase + column] as number);
        }
        result[rowBase + row] =
          (result[rowBase + row] as number) + sum;
      }
      if (this._symmetric && br < bc) {
        const mirrorRowBase = this._rowStarts[bc] as number;
        const mirrorColumnBase = this._columnStarts[br] as number;
        if (
          (this._rowSizes[bc] as number) === c &&
          (this._columnSizes[br] as number) === r
        ) {
          for (let column = 0; column < c; column++) {
            let sum = 0;
            for (let row = 0; row < r; row++) {
              sum +=
                (values[row * c + column] as number) *
                (x[mirrorColumnBase + row] as number);
            }
            result[mirrorRowBase + column] =
              (result[mirrorRowBase + column] as number) + sum;
          }
        }
      }
    }
    return finishMatvecOutput(result, copyTo);
  }

  transposeMatvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    if (this._symmetric && this.rows === this.columns) {
      return this.matvec(x, out);
    }
    assertFiniteVector(x, this.rows);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.columns);
    result.fill(0);
    for (const [key, values] of this._blocks.entries()) {
      const br = Math.floor(key / this.blockColumns);
      const bc = key - br * this.blockColumns;
      const r = this._rowSizes[br] as number;
      const c = this._columnSizes[bc] as number;
      const rowBase = this._rowStarts[br] as number;
      const columnBase = this._columnStarts[bc] as number;
      for (let column = 0; column < c; column++) {
        let sum = 0;
        for (let row = 0; row < r; row++) {
          sum +=
            (values[row * c + column] as number) *
            (x[rowBase + row] as number);
        }
        result[columnBase + column] =
          (result[columnBase + column] as number) + sum;
      }
    }
    return finishMatvecOutput(result, copyTo);
  }

  normalEquations(): BlockSparseMatrix {
    const sizes = this._columnSizes.slice();
    const result = new BlockSparseMatrix(sizes, sizes);
    result._symmetric = true;
    for (let br = 0; br < this.blockRows; br++) {
      const columns = Array.from(this.blocksInRow(br));
      if (columns.length === 0) {
        continue;
      }
      const r = this._rowSizes[br] as number;
      for (let aIndex = 0; aIndex < columns.length; aIndex++) {
        const a = columns[aIndex] as number;
        const aBlock = this._blocks.get(br * this.blockColumns + a) as Float64Array;
        const ca = this._columnSizes[a] as number;
        for (let bIndex = aIndex; bIndex < columns.length; bIndex++) {
          const b = columns[bIndex] as number;
          const bBlock = this._blocks.get(br * this.blockColumns + b) as Float64Array;
          const cb = this._columnSizes[b] as number;
          const product = new Float64Array(ca * cb);
          for (let row = 0; row < r; row++) {
            const aBase = row * ca;
            const bBase = row * cb;
            for (let i = 0; i < ca; i++) {
              const av = aBlock[aBase + i] as number;
              if (av === 0) {
                continue;
              }
              for (let j = 0; j < cb; j++) {
                product[i * cb + j] =
                  (product[i * cb + j] as number) +
                  av * (bBlock[bBase + j] as number);
              }
            }
          }
          if (a === b) {
            for (let i = 0; i < ca; i++) {
              for (let j = i + 1; j < cb; j++) {
                const average =
                  0.5 *
                  ((product[i * cb + j] as number) +
                    (product[j * cb + i] as number));
                product[i * cb + j] = average;
                product[j * cb + i] = average;
              }
            }
          }
          result.addBlock(a, b, product);
        }
      }
    }
    return result;
  }

  transpose(): BlockSparseMatrix {
    if (this._symmetric && this.rows === this.columns) {
      const copy = new BlockSparseMatrix(
        this._rowSizes.slice(),
        this._columnSizes.slice(),
      );
      copy._symmetric = true;
      for (const [key, values] of this._blocks.entries()) {
        const br = Math.floor(key / this.blockColumns);
        const bc = key - br * this.blockColumns;
        copy.addBlock(br, bc, values);
      }
      return copy;
    }
    const result = new BlockSparseMatrix(
      this._columnSizes.slice(),
      this._rowSizes.slice(),
    );
    for (const [key, values] of this._blocks.entries()) {
      const br = Math.floor(key / this.blockColumns);
      const bc = key - br * this.blockColumns;
      const r = this._rowSizes[br] as number;
      const c = this._columnSizes[bc] as number;
      result.addBlock(bc, br, transposeBlock(values, r, c));
    }
    return result;
  }

  toSparse(): SparseMatrix {
    const entries: MatrixEntryInput[] = [];
    for (const [key, values] of this._blocks.entries()) {
      const br = Math.floor(key / this.blockColumns);
      const bc = key - br * this.blockColumns;
      const r = this._rowSizes[br] as number;
      const c = this._columnSizes[bc] as number;
      const rowBase = this._rowStarts[br] as number;
      const columnBase = this._columnStarts[bc] as number;
      for (let row = 0; row < r; row++) {
        for (let column = 0; column < c; column++) {
          const value = values[row * c + column] as number;
          if (value === 0) {
            continue;
          }
          const globalRow = rowBase + row;
          const globalColumn = columnBase + column;
          entries.push([globalRow, globalColumn, value]);
          if (this._symmetric && br < bc) {
            entries.push([globalColumn, globalRow, value]);
          }
        }
      }
    }
    return SparseMatrix.fromCOO(this.rows, this.columns, entries);
  }

  toDense(): DenseMatrix {
    const dense = new DenseMatrix(this.rows, this.columns);
    for (const [key, values] of this._blocks.entries()) {
      const br = Math.floor(key / this.blockColumns);
      const bc = key - br * this.blockColumns;
      const r = this._rowSizes[br] as number;
      const c = this._columnSizes[bc] as number;
      const rowBase = this._rowStarts[br] as number;
      const columnBase = this._columnStarts[bc] as number;
      for (let row = 0; row < r; row++) {
        for (let column = 0; column < c; column++) {
          const value = values[row * c + column] as number;
          const globalRow = rowBase + row;
          const globalColumn = columnBase + column;
          dense.set(globalRow, globalColumn, value);
          if (this._symmetric && br < bc) {
            dense.set(globalColumn, globalRow, value);
          }
        }
      }
    }
    return dense;
  }

  validate(): true | string {
    if (this.format !== "block-sparse") {
      return "format must be block-sparse";
    }
    if (
      !Number.isInteger(this.blockRows) ||
      this.blockRows < 0 ||
      this._rowSizes.length !== this.blockRows
    ) {
      return "row block sizes do not match blockRows";
    }
    if (
      !Number.isInteger(this.blockColumns) ||
      this.blockColumns < 0 ||
      this._columnSizes.length !== this.blockColumns
    ) {
      return "column block sizes do not match blockColumns";
    }
    for (let index = 0; index < this._rowSizes.length; index++) {
      const size = this._rowSizes[index] as number;
      if (!Number.isInteger(size) || size <= 0) {
        return `rowBlockSizes[${index}] must be a positive integer`;
      }
    }
    for (let index = 0; index < this._columnSizes.length; index++) {
      const size = this._columnSizes[index] as number;
      if (!Number.isInteger(size) || size <= 0) {
        return `columnBlockSizes[${index}] must be a positive integer`;
      }
    }
    const expectedRowStarts = buildStarts(this._rowSizes);
    const expectedColumnStarts = buildStarts(this._columnSizes);
    for (let index = 0; index < expectedRowStarts.length; index++) {
      if (this._rowStarts[index] !== expectedRowStarts[index]) {
        return "row block offsets are inconsistent";
      }
    }
    for (let index = 0; index < expectedColumnStarts.length; index++) {
      if (this._columnStarts[index] !== expectedColumnStarts[index]) {
        return "column block offsets are inconsistent";
      }
    }
    if (
      this.rows !== expectedRowStarts[this.blockRows] ||
      this.columns !== expectedColumnStarts[this.blockColumns]
    ) {
      return "row or column count does not match block sizes";
    }
    const tableValidation = this._blocks.validate();
    if (tableValidation !== true) {
      return `block table is invalid: ${tableValidation}`;
    }
    for (const [key, values] of this._blocks.entries()) {
      if (!Number.isInteger(key) || key < 0) {
        return "block key must be a non-negative integer";
      }
      if (this.blockColumns === 0) {
        return "block table must be empty when blockColumns is zero";
      }
      const br = Math.floor(key / this.blockColumns);
      const bc = key - br * this.blockColumns;
      if (br < 0 || br >= this.blockRows || bc < 0 || bc >= this.blockColumns) {
        return "block coordinates are out of range";
      }
      if (!(values instanceof Float64Array)) {
        return "block values must be a Float64Array";
      }
      const r = this._rowSizes[br] as number;
      const c = this._columnSizes[bc] as number;
      if (values.length !== r * c) {
        return `block (${br}, ${bc}) has the wrong length`;
      }
      for (let index = 0; index < values.length; index++) {
        if (!Number.isFinite(values[index])) {
          return `block (${br}, ${bc}) contains a non-finite value`;
        }
      }
      if (!(this._rowColumns[br] as Set<number>).has(bc)) {
        return `row index is missing block column ${bc}`;
      }
      if (this._symmetric) {
        if (br > bc) {
          return "symmetric matrix stores a lower-triangular block";
        }
        if (br === bc) {
          if (r !== c) {
            return "symmetric diagonal block must be square";
          }
          let scale = 0;
          for (let index = 0; index < values.length; index++) {
            scale = Math.max(scale, Math.abs(values[index] as number));
          }
          const tolerance = SYMMETRY_TOLERANCE * Math.max(1, scale);
          for (let row = 0; row < r; row++) {
            for (let column = row + 1; column < c; column++) {
              if (
                Math.abs(
                  (values[row * c + column] as number) -
                    (values[column * c + row] as number),
                ) > tolerance
              ) {
                return `diagonal block (${br}, ${br}) is not symmetric`;
              }
            }
          }
        }
      }
    }
    for (let br = 0; br < this.blockRows; br++) {
      for (const bc of this._rowColumns[br] as Set<number>) {
        if (!this._blocks.has(br * this.blockColumns + bc)) {
          return `row index references missing block (${br}, ${bc})`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    const sorted = this._blocks.toArray().sort((a, b) => a[0] - b[0]);
    const blocks = sorted.map(([key, values]) => {
      const br = Math.floor(key / this.blockColumns);
      const bc = key - br * this.blockColumns;
      return {
        row: br,
        column: bc,
        values: Array.from(values),
      };
    });
    return serializeRecord("BlockSparseMatrix", {
      rowBlockSizes: this._rowSizes.slice(),
      columnBlockSizes: this._columnSizes.slice(),
      blocks,
      symmetric: this._symmetric,
    });
  }

  static deserialize(json: unknown): BlockSparseMatrix {
    const record = parseSerialized(json, "BlockSparseMatrix");
    const rowBlockSizes = readSerializedBlockSizes(record, "rowBlockSizes");
    const columnBlockSizes = readSerializedBlockSizes(
      record,
      "columnBlockSizes",
    );
    const symmetric = record.symmetric;
    if (symmetric !== undefined && typeof symmetric !== "boolean") {
      throw new TypeError("symmetric must be a boolean");
    }
    const matrix = new BlockSparseMatrix(rowBlockSizes, columnBlockSizes);
    const rawBlocks = readArray(record, "blocks");
    for (let index = 0; index < rawBlocks.length; index++) {
      const raw = rawBlocks[index];
      let row: unknown;
      let column: unknown;
      let values: unknown;
      if (Array.isArray(raw)) {
        if (raw.length !== 3) {
          throw new TypeError(
            `blocks[${index}] must be a [row, column, values] triple`,
          );
        }
        [row, column, values] = raw;
      } else if (raw !== null && typeof raw === "object") {
        const entry = raw as Record<string, unknown>;
        row = entry.row;
        column = entry.column;
        values = entry.values;
      } else {
        throw new TypeError(
          `blocks[${index}] must be an object or a triple`,
        );
      }
      const blockRow = readNumberValue(row, `blocks[${index}].row`);
      const blockColumn = readNumberValue(
        column,
        `blocks[${index}].column`,
      );
      if (!Number.isInteger(blockRow) || !Number.isInteger(blockColumn)) {
        throw new TypeError(`blocks[${index}] coordinates must be integers`);
      }
      if (
        blockRow < 0 ||
        blockRow >= matrix.blockRows ||
        blockColumn < 0 ||
        blockColumn >= matrix.blockColumns
      ) {
        throw new TypeError(`blocks[${index}] coordinates are out of range`);
      }
      if (!Array.isArray(values)) {
        throw new TypeError(`blocks[${index}].values must be an array`);
      }
      const expected =
        (matrix._rowSizes[blockRow] as number) *
        (matrix._columnSizes[blockColumn] as number);
      if (values.length !== expected) {
        throw new TypeError(
          `blocks[${index}].values must have length ${expected}`,
        );
      }
      const checkedValues = new Float64Array(expected);
      for (let position = 0; position < expected; position++) {
        checkedValues[position] = readNumberValue(
          values[position],
          `blocks[${index}].values[${position}]`,
        );
      }
      matrix.addBlock(blockRow, blockColumn, checkedValues);
    }
    if (symmetric === true) {
      matrix._symmetric = true;
    }
    const validation = matrix.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized BlockSparseMatrix: ${validation}`);
    }
    return matrix;
  }
}
