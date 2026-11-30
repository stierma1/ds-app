/**
 * SparseMatrix — dictionary-of-keys matrix, drawn as a dense grid with the stored
 * cells highlighted.
 *
 * This file also exports the shared method/visualizer builders reused by the
 * GeneralizedList and OrthogonalList adapters (they are tag-only subclasses with
 * no extra behaviour).
 */
import { SparseMatrix } from "@ds/lists/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  SnapshotField,
  StaticMethodDescriptor,
  StructureVisualizer,
} from "../../registry/types.ts";
import { renderGrid } from "../../viz/index.ts";
import type { GridOptions, GridValue } from "../../viz/index.ts";
import { indexParam } from "./shared.ts";

const MAX_SHOWN_ROWS = 24;
const MAX_SHOWN_COLS = 16;

const rowParam = (name: string, description: string) => indexParam(description, name);

const matrixValueParam: ParamDescriptor = {
  name: "value",
  type: "number",
  required: true,
  kind: "number",
  placeholder: "5",
  description: "Cell value; any number is accepted (NaN is rejected). Explicit 0 is stored, not removed.",
};

const otherParam: ParamDescriptor = {
  name: "other",
  type: "SparseMatrix",
  required: true,
  kind: "json",
  placeholder: '{"rows":6,"cols":6,"entries":[[0,1,2]]}',
  description:
    "The right-hand matrix: paste another matrix's serialize() record, or an array of [row, col, value] triples (its rows must equal this matrix's columns).",
};

/** Build a matrix from a pasted `{rows, cols, entries}` record (with or without a type tag). */
function matrixFromRecord(record: Record<string, unknown>, self: SparseMatrix): SparseMatrix {
  if (!Array.isArray(record.entries)) {
    throw new TypeError('a matrix record needs an "entries" array of [row, column, value] triples');
  }
  const declaredRows = record.rows === undefined || record.rows === null ? undefined : Number(record.rows);
  const declaredCols = record.cols === undefined || record.cols === null ? undefined : Number(record.cols);
  let cols = declaredCols;
  if (cols === undefined) {
    cols = 0;
    for (const entry of record.entries) {
      if (Array.isArray(entry) && entry.length >= 2) cols = Math.max(cols, Number(entry[1]) + 1);
    }
  }
  const rows = declaredRows ?? self.cols;
  const matrix = new SparseMatrix(rows, Math.max(cols, declaredCols ?? 1));
  for (const entry of record.entries) {
    if (!Array.isArray(entry) || entry.length !== 3) {
      throw new TypeError("each entry must be a [row, column, value] triple");
    }
    matrix.set(Number(entry[0]), Number(entry[1]), Number(entry[2]));
  }
  return matrix;
}

/** Build the demo operand for multiply() from whichever shape the user pasted. */
function coerceMatrix(raw: unknown, self: SparseMatrix): SparseMatrix {
  if (raw instanceof SparseMatrix) return raw;
  if (typeof raw === "object" && raw !== null && "entries" in (raw as Record<string, unknown>)) {
    return matrixFromRecord(raw as Record<string, unknown>, self);
  }
  if (Array.isArray(raw)) {
    const rows = self.cols;
    if (rows === undefined) {
      throw new TypeError(
        "this matrix has no declared shape, so a triple array cannot be sized — paste a serialize() record with rows and cols instead",
      );
    }
    let cols = 0;
    for (const entry of raw) {
      if (Array.isArray(entry) && entry.length >= 2) {
        cols = Math.max(cols, Number(entry[1]) + 1);
      }
    }
    const matrix = new SparseMatrix(rows, Math.max(cols, 1));
    for (const entry of raw) {
      if (!Array.isArray(entry) || entry.length !== 3) {
        throw new TypeError("each triple must be [row, column, value]");
      }
      matrix.set(Number(entry[0]), Number(entry[1]), Number(entry[2]));
    }
    return matrix;
  }
  throw new TypeError(
    'other must be a serialized matrix record ({"rows":…,"cols":…,"entries":[[r,c,v],…]}) or an array of [row, column, value] triples',
  );
}

/** Deterministic seed shared by all three matrix adapters. */
export function seedSparseMatrix<T extends SparseMatrix>(matrix: T): T {
  matrix.set(0, 1, 5);
  matrix.set(1, 2, -3);
  matrix.set(2, 0, 7);
  matrix.set(2, 2, 4);
  matrix.set(3, 4, 0);
  matrix.set(4, 3, 2);
  return matrix;
}

const formatMatrix = (value: unknown): string => {
  const matrix = value as SparseMatrix;
  return `${String(matrix.rows)}×${String(matrix.cols)} matrix · nnz ${matrix.size}\n${JSON.stringify(
    matrix.entries(),
  )}`;
};

/** Every public operation on SparseMatrix (subclasses add nothing). */
export function sparseMatrixMethods<T extends SparseMatrix>(): MethodDescriptor<T>[] {
  return [
    {
      name: "set",
      signature: "set(row: number, column: number, value: number): this",
      doc: "Store a cell value (an explicit 0 stays stored) and return this.",
      params: [rowParam("row", "Row index; must be inside the declared bounds."), rowParam("column", "Column index; must be inside the declared bounds."), matrixValueParam],
      invoke: (matrix, args) =>
        matrix.set(arg<number>(args, 0, "row"), arg<number>(args, 1, "column"), arg<number>(args, 2, "value")),
      resultKind: "this",
      mutates: true,
    },
    {
      name: "get",
      signature: "get(row: number, column: number): number | undefined",
      doc: "Return a stored cell value, or undefined when the cell was never set (which is not the same as 0).",
      params: [rowParam("row", "Row index."), rowParam("column", "Column index.")],
      invoke: (matrix, args) => matrix.get(arg<number>(args, 0, "row"), arg<number>(args, 1, "column")),
    },
    {
      name: "has",
      signature: "has(row: number, column: number): boolean",
      doc: "Return whether a cell is stored, including cells whose stored value is 0.",
      params: [rowParam("row", "Row index."), rowParam("column", "Column index.")],
      invoke: (matrix, args) => matrix.has(arg<number>(args, 0, "row"), arg<number>(args, 1, "column")),
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(row: number, column: number): boolean",
      doc: "Remove a stored cell and return whether it was present.",
      params: [rowParam("row", "Row index."), rowParam("column", "Column index.")],
      invoke: (matrix, args) => matrix.delete(arg<number>(args, 0, "row"), arg<number>(args, 1, "column")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "row",
      signature: "row(index: number): Array<[number, number]>",
      doc: "Scan every stored entry and return the row's [column, value] pairs sorted by column.",
      params: [rowParam("index", "Row to extract; not a slice of an index, so this is an O(nnz) scan.")],
      invoke: (matrix, args) => matrix.row(arg<number>(args, 0, "index")),
      resultKind: "list",
    },
    {
      name: "column",
      signature: "column(index: number): Array<[number, number]>",
      doc: "Scan every stored entry and return the column's [row, value] pairs sorted by row.",
      params: [rowParam("index", "Column to extract; columns are not indexed separately.")],
      invoke: (matrix, args) => matrix.column(arg<number>(args, 0, "index")),
      resultKind: "list",
    },
    {
      name: "entries",
      signature: "entries(): SparseEntry[]",
      doc: "Return every stored [row, column, value] triple in row-major order.",
      invoke: (matrix) => matrix.entries(),
      resultKind: "list",
    },
    {
      name: "transpose",
      signature: "transpose(): this",
      doc: "Return a new matrix with rows and columns swapped; the original is unchanged.",
      invoke: (matrix) => matrix.transpose(),
      returnsInstance: true,
      formatResult: formatMatrix,
      note: "Returns a new live matrix — use “Make live” to inspect it.",
    },
    {
      name: "multiply",
      signature: "multiply(other: SparseMatrix): this",
      doc: "Return the matrix product with another matrix, building a row index of the operand first.",
      params: [otherParam],
      invoke: (matrix, args) => matrix.multiply(coerceMatrix(arg(args, 0, "other"), matrix)),
      returnsInstance: true,
      formatResult: formatMatrix,
      note: "Returns a new live matrix — its rows must match this matrix's columns.",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Remove every stored cell.",
      invoke: (matrix) => matrix.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return a versioned JSON record with rows, cols and the sorted entry triples.",
      invoke: (matrix) => matrix.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check that every stored key is well formed and inside the declared bounds.",
      invoke: (matrix) => matrix.validate(),
    },
    {
      name: "rows",
      signature: "get rows(): number | undefined",
      doc: "Return the declared row count, or undefined when the matrix has no declared shape.",
      invoke: (matrix) => matrix.rows,
    },
    {
      name: "cols",
      signature: "get cols(): number | undefined",
      doc: "Return the declared column count, or undefined when the matrix has no declared shape.",
      invoke: (matrix) => matrix.cols,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Return nnz, the number of stored cells (explicit zeros included).",
      invoke: (matrix) => matrix.size,
      resultKind: "number",
    },
  ];
}

export function sparseMatrixStatics<T extends SparseMatrix>(
  structureName: string,
  deserialize: (json: unknown) => T,
): StaticMethodDescriptor[] {
  return [
    {
      name: "deserialize",
      signature: `static deserialize(json: unknown): ${structureName}`,
      doc: "Rebuild a matrix from the JSON record produced by serialize(); calling it on a subclass returns that subclass.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"rows":6,"cols":6,"entries":[[0,1,2]]}',
          description: "Serialized matrix record (string or already-parsed object).",
        },
      ],
      invoke: (args) => deserialize(arg(args, 0, "json")),
      returnsInstance: true,
    },
  ];
}

/** Dense grid with the stored cells highlighted. */
export function sparseVisualizer<T extends SparseMatrix>(): StructureVisualizer<T> {
  return {
    view: "Dense grid (stored cells highlighted)",
    note:
      "The matrix is sparse; it is drawn densely for legibility. ∅ marks a cell that was never stored (get returns undefined), while an explicit 0 is a real entry and counts toward nnz.",
    render(host, matrix) {
      const entries = matrix.entries();
      const stored = new Map<string, number>();
      let inferredRows = 0;
      let inferredCols = 0;
      for (const [row, column, value] of entries) {
        stored.set(`${row}:${column}`, value);
        inferredRows = Math.max(inferredRows, row + 1);
        inferredCols = Math.max(inferredCols, column + 1);
      }
      const rows = matrix.rows ?? inferredRows;
      const cols = matrix.cols ?? inferredCols;
      if (rows === 0 || cols === 0) {
        renderGrid(host, [], { emptyLabel: "0×0 matrix — no declared shape and no stored cells" });
        return;
      }
      const shownRows = Math.min(rows, MAX_SHOWN_ROWS);
      const shownCols = Math.min(cols, MAX_SHOWN_COLS);
      const grid: GridValue[][] = [];
      const highlights: Array<readonly [number, number]> = [];
      for (let row = 0; row < shownRows; row += 1) {
        const line: GridValue[] = [];
        for (let column = 0; column < shownCols; column += 1) {
          const value = stored.get(`${row}:${column}`);
          if (value === undefined) {
            line.push(null);
          } else {
            line.push(value);
            highlights.push([row, column]);
          }
        }
        grid.push(line);
      }
      const hiddenDimension =
        rows > shownRows || cols > shownCols
          ? ` · showing ${shownRows}×${shownCols} of ${rows}×${cols}`
          : "";
      const density = rows * cols === 0 ? "0" : ((matrix.size / (rows * cols)) * 100).toFixed(1);
      const options: GridOptions = {
        headers: Array.from({ length: shownCols }, (_unused, column) => String(column)),
        rowHeaders: Array.from({ length: shownRows }, (_unused, row) => String(row)),
        highlightCells: highlights,
        caption: `${rows}×${cols} · nnz ${matrix.size} · density ${density}%${hiddenDimension} · ∅ = never stored`,
        emptyLabel: "no stored cells",
      };
      renderGrid(host, grid, options);
    },
    dispose(host) {
      host.replaceChildren();
    },
  };
}

export function sparseDeriveState(matrix: SparseMatrix): readonly SnapshotField[] {
  const rows = matrix.rows;
  const cols = matrix.cols;
  const entries = matrix.entries();
  let zeros = 0;
  let inferredRows = 0;
  let inferredCols = 0;
  for (const [row, column, value] of entries) {
    if (value === 0) zeros += 1;
    inferredRows = Math.max(inferredRows, row + 1);
    inferredCols = Math.max(inferredCols, column + 1);
  }
  const effectiveRows = rows ?? inferredRows;
  const effectiveCols = cols ?? inferredCols;
  const cells = effectiveRows * effectiveCols;
  return [
    { label: "rows", value: rows === undefined ? `inferred ${inferredRows}` : String(rows) },
    { label: "cols", value: cols === undefined ? `inferred ${inferredCols}` : String(cols) },
    { label: "nnz (size)", value: String(matrix.size), hint: "stored cells, explicit zeros included" },
    {
      label: "density",
      value: cells === 0 ? "—" : `${((matrix.size / cells) * 100).toFixed(1)}%`,
      hint: "nnz / (rows × cols)",
    },
    { label: "explicit zeros", value: String(zeros), hint: "stored entries whose value is 0" },
    { label: "row/column cost", value: "O(nnz + k log k)", hint: "no per-row or per-column index" },
  ];
}

/** Shared metadata pieces for the three matrix adapters (they differ in tag only). */
export const sparseTags = ["matrix", "sparse", "hash map", "dictionary of keys", "2d"];

export const sparseMatrix = defineStructure<SparseMatrix>({
  meta: {
    id: "sparse-matrix",
    name: "SparseMatrix",
    module: "lists",
    phase: 1,
    family: "Sparse matrix (dictionary of keys)",
    summary:
      "Sparse matrix stored as one hash map from \"row:column\" to value: O(1) expected per-cell get/set/has/delete, with O(nnz) scans for row and column access.",
    useCases:
      "SparseMatrix is the right container when a matrix is mostly empty and you only touch individual cells — adjacency matrices of sparse graphs, one-hot feature tables, small linear systems, and configuration grids. Only explicitly set cells are stored, so a 1000×1000 matrix with a thousand entries costs a thousand map slots instead of a million array slots, and get/set/has/delete are expected O(1) hash operations. The trade-off against a dense array is locality and bulk access: there is no per-row or per-column index, so row(i) and column(j) each scan and parse every stored key (O(nnz)) and then sort the matches, and entries()/transpose()/serialize() sort (O(nnz log nnz)). That also makes multiply() cheaper or dearer depending on the operand's density — it builds a row index of the right-hand matrix, then does a_k × b_k work per shared dimension. Prefer a dense typed array when the matrix is mostly full or you need cache-friendly column access, and a CSR-style structure when you need repeated O(k) row iteration; choose this when mutations are per-cell and the matrix stays sparse.",
    complexity: [
      { operation: "get / set / has / delete", bound: "O(1) expected", note: "one Map operation on a \"row:col\" key" },
      { operation: "row / column", bound: "O(nnz + k log k)", note: "scans and parses every stored key, then sorts" },
      { operation: "entries", bound: "O(nnz log nnz)", note: "parses every key and sorts row-major" },
      { operation: "transpose", bound: "O(nnz log nnz)", note: "via entries(), then re-inserts each cell" },
      {
        operation: "multiply",
        bound: "O(nnz_A + nnz_B + Σ a_k·b_k)",
        note: "plus entry sorts; undefined dimensions add O(nnz log nnz) passes",
      },
      { operation: "serialize", bound: "O(nnz log nnz)" },
      { operation: "validate", bound: "O(nnz)" },
      { operation: "clear", bound: "O(1)" },
    ],
    caveats: [
      "row(i) and column(j) are O(nnz) full scans — there is no per-row or per-column index, so a row is no cheaper to read than a column.",
      "set(r, c, 0) stores an explicit zero: it counts toward size/nnz, appears in entries(), and is distinguishable from a never-set cell (whose get() returns undefined).",
      "Rows and columns are optional but must be supplied together; without them multiply()/transpose() infer dimensions from the stored entries at extra cost.",
      "multiply() inserts explicit zeros when terms cancel, so the product's nnz can exceed the number of non-zero values.",
      "Keys are strings built on every access (\"row:col\"), so very hot cell loops pay a small allocation/parse cost per call.",
    ],
    tags: sparseTags,
    state: "plain",
  },

  factory: {
    create: () => seedSparseMatrix(new SparseMatrix(6, 6)),
    initialState:
      "A 6×6 matrix with six stored cells — (0,1)=5, (1,2)=-3, (2,0)=7, (2,2)=4, (3,4)=0 (an explicit zero), (4,3)=2 — so five rows are non-empty.",
  },

  methods: sparseMatrixMethods<SparseMatrix>(),
  statics: sparseMatrixStatics("SparseMatrix", (json) => SparseMatrix.deserialize(json)),

  visualizer: sparseVisualizer<SparseMatrix>(),
  deriveState: sparseDeriveState,
});
