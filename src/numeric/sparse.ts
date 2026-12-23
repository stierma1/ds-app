import {
  parseSerialized,
  readArray,
  readNumberValue,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import type { MatrixEntry, MatrixEntryInput, NumericMatrix } from "./types.ts";
import {
  assertFiniteNumber,
  assertFiniteVector,
  assertIndexValue,
  assertSparseDimension,
  finishMatvecOutput,
  prepareMatvecOutput,
  readFiniteArray,
  readIndexArray,
  readSerializedDimension,
  readSerializedIndexArray,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export type SparseFormat = "csr" | "csc";

function assertFormat(format: unknown): SparseFormat {
  if (format !== "csr" && format !== "csc") {
    throw new TypeError('format must be "csr" or "csc"');
  }
  return format;
}

function readEntryInput(
  entry: unknown,
  rows: number,
  columns: number,
  name: string,
): MatrixEntry {
  let row: unknown;
  let column: unknown;
  let value: unknown;
  if (Array.isArray(entry)) {
    if (entry.length !== 3) {
      throw new TypeError(`${name} must be a [row, column, value] triple`);
    }
    [row, column, value] = entry;
  } else if (entry !== null && typeof entry === "object") {
    const record = entry as Record<string, unknown>;
    row = record.row;
    column = record.column;
    value = record.value;
  } else {
    throw new TypeError(`${name} must be an entry object or triple`);
  }
  return {
    row: assertIndexValue(row, rows, `${name}.row`),
    column: assertIndexValue(column, columns, `${name}.column`),
    value: assertFiniteNumber(value, `${name}.value`),
  };
}

function assembleSparse(
  rows: number,
  columns: number,
  entries: readonly MatrixEntry[],
  format: SparseFormat,
): SparseMatrix {
  const sorted = entries.slice();
  if (format === "csr") {
    sorted.sort((a, b) => a.row - b.row || a.column - b.column);
  } else {
    sorted.sort((a, b) => a.column - b.column || a.row - b.row);
  }
  const mergedRows: number[] = [];
  const mergedColumns: number[] = [];
  const mergedValues: number[] = [];
  for (let index = 0; index < sorted.length; ) {
    const first = sorted[index] as MatrixEntry;
    let value = 0;
    let next = index;
    while (
      next < sorted.length &&
      (sorted[next] as MatrixEntry).row === first.row &&
      (sorted[next] as MatrixEntry).column === first.column
    ) {
      value += (sorted[next] as MatrixEntry).value;
      next++;
    }
    if (value !== 0) {
      mergedRows.push(first.row);
      mergedColumns.push(first.column);
      mergedValues.push(value);
    }
    index = next;
  }
  const majorCount = format === "csr" ? rows : columns;
  const indptr = new Int32Array(majorCount + 1);
  for (let index = 0; index < mergedValues.length; index++) {
    const major =
      format === "csr"
        ? (mergedRows[index] as number)
        : (mergedColumns[index] as number);
    indptr[major + 1] = (indptr[major + 1] as number) + 1;
  }
  for (let index = 0; index < majorCount; index++) {
    indptr[index + 1] = (indptr[index + 1] as number) + (indptr[index] as number);
  }
  const indices = new Int32Array(mergedValues.length);
  const values = new Float64Array(mergedValues.length);
  const cursor = indptr.slice(0, majorCount);
  for (let index = 0; index < mergedValues.length; index++) {
    const major =
      format === "csr"
        ? (mergedRows[index] as number)
        : (mergedColumns[index] as number);
    const position = cursor[major] as number;
    cursor[major] = position + 1;
    indices[position] =
      format === "csr"
        ? (mergedColumns[index] as number)
        : (mergedRows[index] as number);
    values[position] = mergedValues[index] as number;
  }
  return new SparseMatrix(rows, columns, format, indptr, indices, values);
}

/** Accumulates COO contributions and builds a canonical `SparseMatrix`. */
export class SparseMatrixBuilder {
  readonly rows: number;
  readonly columns: number;
  private _entries: MatrixEntry[] = [];

  constructor(rows: number, columns: number) {
    this.rows = assertSparseDimension(rows, "rows");
    this.columns = assertSparseDimension(columns, "columns");
  }

  get size(): number {
    return this._entries.length;
  }

  add(row: number, column: number, value = 1): this {
    const checkedRow = assertIndexValue(row, this.rows, "row");
    const checkedColumn = assertIndexValue(column, this.columns, "column");
    const checkedValue = assertFiniteNumber(value, "value");
    this._entries.push({
      row: checkedRow,
      column: checkedColumn,
      value: checkedValue,
    });
    return this;
  }

  addEntry(entry: MatrixEntryInput): this {
    const parsed = readEntryInput(entry, this.rows, this.columns, "entry");
    this._entries.push(parsed);
    return this;
  }

  /** Overwrites pending contributions at `(row, column)`; O(P) in pending entries. */
  set(row: number, column: number, value: number): this {
    const checkedRow = assertIndexValue(row, this.rows, "row");
    const checkedColumn = assertIndexValue(column, this.columns, "column");
    const checkedValue = assertFiniteNumber(value, "value");
    this._entries = this._entries.filter(
      (entry) =>
        entry.row !== checkedRow || entry.column !== checkedColumn,
    );
    this._entries.push({
      row: checkedRow,
      column: checkedColumn,
      value: checkedValue,
    });
    return this;
  }

  clear(): void {
    this._entries = [];
  }

  build(format: SparseFormat = "csr"): SparseMatrix {
    const resolved = assertFormat(format);
    return assembleSparse(this.rows, this.columns, this._entries, resolved);
  }

  validate(): true | string {
    if (!Number.isInteger(this.rows) || this.rows < 0) {
      return "rows must be a non-negative integer";
    }
    if (!Number.isInteger(this.columns) || this.columns < 0) {
      return "columns must be a non-negative integer";
    }
    for (let index = 0; index < this._entries.length; index++) {
      const entry = this._entries[index] as MatrixEntry;
      if (
        !Number.isInteger(entry.row) ||
        entry.row < 0 ||
        entry.row >= this.rows
      ) {
        return `entry ${index} row is out of range`;
      }
      if (
        !Number.isInteger(entry.column) ||
        entry.column < 0 ||
        entry.column >= this.columns
      ) {
        return `entry ${index} column is out of range`;
      }
      if (!Number.isFinite(entry.value)) {
        return `entry ${index} value must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SparseMatrixBuilder", {
      rows: this.rows,
      columns: this.columns,
      entries: this._entries.map((entry) => [
        entry.row,
        entry.column,
        entry.value,
      ]),
    });
  }

  static deserialize(json: unknown): SparseMatrixBuilder {
    const record = parseSerialized(json, "SparseMatrixBuilder");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const builder = new SparseMatrixBuilder(rows, columns);
    const rawEntries = readArray(record, "entries");
    for (let index = 0; index < rawEntries.length; index++) {
      const raw = rawEntries[index];
      if (!Array.isArray(raw) || raw.length !== 3) {
        throw new TypeError(
          `entries[${index}] must be a [row, column, value] triple`,
        );
      }
      const row = readNumberValue(raw[0], `entries[${index}][0]`);
      const column = readNumberValue(raw[1], `entries[${index}][1]`);
      const value = readNumberValue(raw[2], `entries[${index}][2]`);
      if (!Number.isInteger(row) || !Number.isInteger(column)) {
        throw new TypeError(`entries[${index}] coordinates must be integers`);
      }
      builder.add(row, column, value);
    }
    return builder;
  }
}

/**
 * Canonical compressed sparse matrix in CSR or CSC form. Indices are sorted in
 * each slice, duplicates are absent, and explicit zeros are not stored.
 */
export class SparseMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format: SparseFormat;
  private readonly _indptr: Int32Array;
  private readonly _indices: Int32Array;
  private readonly _values: Float64Array;

  constructor(
    rows: number,
    columns: number,
    format: SparseFormat,
    indptr: ArrayLike<number>,
    indices: ArrayLike<number>,
    values: ArrayLike<number>,
  ) {
    this.rows = assertSparseDimension(rows, "rows");
    this.columns = assertSparseDimension(columns, "columns");
    this.format = assertFormat(format);
    const majorCount = this.format === "csr" ? this.rows : this.columns;
    const minorCount = this.format === "csr" ? this.columns : this.rows;
    this._indptr = readIndexArray(indptr, "indptr", majorCount + 1);
    this._indices = readIndexArray(indices, "indices");
    this._values = readFiniteArray(values, "values", this._indices.length);
    const nnz = this._values.length;
    if ((this._indptr[0] as number) !== 0) {
      throw new RangeError("indptr must start at 0");
    }
    if ((this._indptr[majorCount] as number) !== nnz) {
      throw new RangeError("indptr must end at indices.length");
    }
    for (let major = 0; major < majorCount; major++) {
      const start = this._indptr[major] as number;
      const end = this._indptr[major + 1] as number;
      if (end < start) {
        throw new RangeError("indptr must be non-decreasing");
      }
      let previous = -1;
      for (let position = start; position < end; position++) {
        const index = this._indices[position] as number;
        if (index >= minorCount) {
          throw new RangeError("index is out of range");
        }
        if (index <= previous) {
          throw new RangeError(
            "indices must be strictly increasing in each slice",
          );
        }
        previous = index;
        if ((this._values[position] as number) === 0) {
          throw new RangeError("explicit zeros are not allowed");
        }
      }
    }
  }

  static fromCOO(
    rows: number,
    columns: number,
    entries: Iterable<MatrixEntryInput>,
    options: { format?: SparseFormat } = {},
  ): SparseMatrix {
    const checkedRows = assertSparseDimension(rows, "rows");
    const checkedColumns = assertSparseDimension(columns, "columns");
    const format = assertFormat(options.format ?? "csr");
    if (
      entries === null ||
      typeof entries !== "object" ||
      typeof (entries as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
        "function"
    ) {
      throw new TypeError("entries must be iterable");
    }
    const parsed: MatrixEntry[] = [];
    let index = 0;
    for (const raw of entries) {
      parsed.push(
        readEntryInput(raw, checkedRows, checkedColumns, `entries[${index}]`),
      );
      index++;
    }
    return assembleSparse(checkedRows, checkedColumns, parsed, format);
  }

  static fromTriplets(
    rows: number,
    columns: number,
    entries: Iterable<MatrixEntryInput>,
    options: { format?: SparseFormat } = {},
  ): SparseMatrix {
    return SparseMatrix.fromCOO(rows, columns, entries, options);
  }

  static fromDense(
    matrix: NumericMatrix,
    options: { format?: SparseFormat; tolerance?: number } = {},
  ): SparseMatrix {
    const format = assertFormat(options.format ?? "csr");
    const tolerance = options.tolerance ?? 0;
    if (typeof tolerance !== "number" || !Number.isFinite(tolerance)) {
      throw new TypeError("tolerance must be a finite number");
    }
    if (tolerance < 0) {
      throw new RangeError("tolerance must be non-negative");
    }
    const entries: MatrixEntry[] = [];
    for (let row = 0; row < matrix.rows; row++) {
      for (let column = 0; column < matrix.columns; column++) {
        const value = matrix.get(row, column);
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError("matrix entries must be finite numbers");
        }
        if (Math.abs(value) > tolerance) {
          entries.push({ row, column, value });
        }
      }
    }
    return assembleSparse(matrix.rows, matrix.columns, entries, format);
  }

  static fromCSR(
    rows: number,
    columns: number,
    indptr: ArrayLike<number>,
    indices: ArrayLike<number>,
    values: ArrayLike<number>,
  ): SparseMatrix {
    return new SparseMatrix(rows, columns, "csr", indptr, indices, values);
  }

  static fromCSC(
    rows: number,
    columns: number,
    indptr: ArrayLike<number>,
    indices: ArrayLike<number>,
    values: ArrayLike<number>,
  ): SparseMatrix {
    return new SparseMatrix(rows, columns, "csc", indptr, indices, values);
  }

  get nnz(): number {
    return this._values.length;
  }

  get indptr(): Int32Array {
    return this._indptr.slice();
  }

  get indices(): Int32Array {
    return this._indices.slice();
  }

  get values(): Float64Array {
    return this._values.slice();
  }

  get(row: number, column: number): number {
    assertIndexValue(row, this.rows, "row");
    assertIndexValue(column, this.columns, "column");
    const major = this.format === "csr" ? row : column;
    const minor = this.format === "csr" ? column : row;
    let low = this._indptr[major] as number;
    let high = this._indptr[major + 1] as number;
    while (low < high) {
      const middle = (low + high) >>> 1;
      const value = this._indices[middle] as number;
      if (value < minor) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return (this._indptr[major + 1] as number) > low &&
      (this._indices[low] as number) === minor
      ? (this._values[low] as number)
      : 0;
  }

  entries(): MatrixEntry[] {
    const result: MatrixEntry[] = [];
    const majorCount = this.format === "csr" ? this.rows : this.columns;
    for (let major = 0; major < majorCount; major++) {
      const start = this._indptr[major] as number;
      const end = this._indptr[major + 1] as number;
      for (let position = start; position < end; position++) {
        const minor = this._indices[position] as number;
        result.push(
          this.format === "csr"
            ? {
                row: major,
                column: minor,
                value: this._values[position] as number,
              }
            : {
                row: minor,
                column: major,
                value: this._values[position] as number,
              },
        );
      }
    }
    return result;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    if (this.format === "csr") {
      for (let row = 0; row < this.rows; row++) {
        let sum = 0;
        const start = this._indptr[row] as number;
        const end = this._indptr[row + 1] as number;
        for (let position = start; position < end; position++) {
          sum +=
            (this._values[position] as number) *
            (x[this._indices[position] as number] as number);
        }
        result[row] = sum;
      }
    } else {
      result.fill(0);
      for (let column = 0; column < this.columns; column++) {
        const xValue = x[column] as number;
        const start = this._indptr[column] as number;
        const end = this._indptr[column + 1] as number;
        for (let position = start; position < end; position++) {
          const row = this._indices[position] as number;
          result[row] =
            (result[row] as number) +
            (this._values[position] as number) * xValue;
        }
      }
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const dense = new DenseMatrix(this.rows, this.columns);
    const majorCount = this.format === "csr" ? this.rows : this.columns;
    for (let major = 0; major < majorCount; major++) {
      const start = this._indptr[major] as number;
      const end = this._indptr[major + 1] as number;
      for (let position = start; position < end; position++) {
        const minor = this._indices[position] as number;
        const row = this.format === "csr" ? major : minor;
        const column = this.format === "csr" ? minor : major;
        dense.set(row, column, this._values[position] as number);
      }
    }
    return dense;
  }

  toCSR(): SparseMatrix {
    return this.format === "csr" ? this : this.convertTo("csr");
  }

  toCSC(): SparseMatrix {
    return this.format === "csc" ? this : this.convertTo("csc");
  }

  private convertTo(targetFormat: SparseFormat): SparseMatrix {
    const sourceMajorCount =
      this.format === "csr" ? this.rows : this.columns;
    const targetMajorCount =
      targetFormat === "csr" ? this.rows : this.columns;
    const counts = new Int32Array(targetMajorCount);
    for (let position = 0; position < this._indices.length; position++) {
      const targetMajor = this._indices[position] as number;
      counts[targetMajor] = (counts[targetMajor] as number) + 1;
    }
    const indptr = new Int32Array(targetMajorCount + 1);
    for (let major = 0; major < targetMajorCount; major++) {
      indptr[major + 1] = (indptr[major] as number) + (counts[major] as number);
    }
    const indices = new Int32Array(this._indices.length);
    const values = new Float64Array(this._values.length);
    const cursor = indptr.slice(0, targetMajorCount);
    for (let major = 0; major < sourceMajorCount; major++) {
      const start = this._indptr[major] as number;
      const end = this._indptr[major + 1] as number;
      for (let position = start; position < end; position++) {
        const targetMajor = this._indices[position] as number;
        const targetPosition = cursor[targetMajor] as number;
        cursor[targetMajor] = targetPosition + 1;
        indices[targetPosition] = major;
        values[targetPosition] = this._values[position] as number;
      }
    }
    return new SparseMatrix(
      this.rows,
      this.columns,
      targetFormat,
      indptr,
      indices,
      values,
    );
  }

  transpose(): SparseMatrix {
    return new SparseMatrix(
      this.columns,
      this.rows,
      this.format === "csr" ? "csc" : "csr",
      this._indptr,
      this._indices,
      this._values,
    );
  }

  validate(): true | string {
    for (const [value, name] of [
      [this.rows, "rows"],
      [this.columns, "columns"],
    ] as const) {
      if (!Number.isInteger(value) || value < 0) {
        return `${name} must be a non-negative integer`;
      }
    }
    if (this.format !== "csr" && this.format !== "csc") {
      return 'format must be "csr" or "csc"';
    }
    const majorCount = this.format === "csr" ? this.rows : this.columns;
    const minorCount = this.format === "csr" ? this.columns : this.rows;
    if (this._indptr.length !== majorCount + 1) {
      return "indptr length does not match the major dimension";
    }
    if (this._indices.length !== this._values.length) {
      return "indices and values lengths differ";
    }
    const nnz = this._values.length;
    if ((this._indptr[0] as number) !== 0) {
      return "indptr must start at 0";
    }
    if ((this._indptr[majorCount] as number) !== nnz) {
      return "indptr must end at nnz";
    }
    for (let major = 0; major < majorCount; major++) {
      const start = this._indptr[major] as number;
      const end = this._indptr[major + 1] as number;
      if (end < start || end > nnz) {
        return `indptr slice ${major} is not monotone`;
      }
      let previous = -1;
      for (let position = start; position < end; position++) {
        const index = this._indices[position] as number;
        if (!Number.isInteger(index) || index < 0 || index >= minorCount) {
          return `index at ${position} is out of range`;
        }
        if (index <= previous) {
          return `indices in slice ${major} are not strictly increasing`;
        }
        previous = index;
        const value = this._values[position];
        if (!Number.isFinite(value)) {
          return `value at ${position} must be finite`;
        }
        if (value === 0) {
          return `value at ${position} is an explicit zero`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("NumericSparseMatrix", {
      rows: this.rows,
      columns: this.columns,
      format: this.format,
      indptr: serializeNumbers(this._indptr),
      indices: serializeNumbers(this._indices),
      values: serializeNumbers(this._values),
    });
  }

  static deserialize(json: unknown): SparseMatrix {
    const record = parseSerialized(json, "NumericSparseMatrix");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    if (rows > 0x7fffffff || columns > 0x7fffffff) {
      throw new TypeError("serialized dimensions exceed signed 32-bit indices");
    }
    const format = assertFormat(readString(record, "format"));
    const indptr = readSerializedIndexArray(record, "indptr");
    const indices = readSerializedIndexArray(record, "indices");
    const values = readSerializedNumbers(record, "values");
    return new SparseMatrix(rows, columns, format, indptr, indices, values);
  }
}
