import { PQTree } from "./pq-tree.ts";

/**
 * Orders the columns so that every row's ones are consecutive.
 *
 * Each row is a set of column indices; the returned array is a permutation of
 * `[0, columns)`, or `undefined` when no such ordering exists. Empty rows and
 * rows containing every column impose no restriction.
 */
export function hasConsecutiveOnes(
  rows: Iterable<Iterable<number>>,
  columns: number,
): number[] | undefined {
  if (typeof columns !== "number" || !Number.isInteger(columns)) {
    throw new TypeError("columns must be an integer");
  }
  if (columns < 0) {
    throw new RangeError("columns must be non-negative");
  }

  const tree = new PQTree(columns);
  for (const row of rows) {
    const seen = new Uint8Array(columns);
    const subset: number[] = [];
    for (const column of row) {
      if (typeof column !== "number" || !Number.isInteger(column)) {
        throw new TypeError("column indices must be integers");
      }
      if (column < 0 || column >= columns) {
        throw new RangeError("column index is out of range");
      }
      if (seen[column] !== 1) {
        seen[column] = 1;
        subset.push(column);
      }
    }
    if (subset.length === 0 || subset.length === columns) {
      continue;
    }
    if (!tree.reduce(subset)) {
      return undefined;
    }
  }
  return tree.frontier();
}
