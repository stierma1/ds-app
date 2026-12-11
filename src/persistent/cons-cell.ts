/**
 * One shared cons cell. Cells are immutable and carry their chain length, so
 * `size`, `pop`, and endpoint checks are O(1) for every persistent structure
 * built from them.
 */
export class ConsCell<T> {
  readonly value: T;
  readonly next: ConsCell<T> | null;
  readonly size: number;
  /** O(1) tail handle, so a deque can read its back from a front-only chain. */
  readonly last: ConsCell<T>;

  constructor(value: T, next: ConsCell<T> | null) {
    this.value = value;
    this.next = next;
    this.size = next === null ? 1 : next.size + 1;
    this.last = next === null ? this : next.last;
  }
}

/** O(1): prepends a value. */
export function cons<T>(value: T, next: ConsCell<T> | null): ConsCell<T> {
  return new ConsCell(value, next);
}

/** O(n): builds a cons list in the same order as `values` (index 0 becomes the head). */
export function listFromArray<T>(values: readonly T[]): ConsCell<T> | null {
  let list: ConsCell<T> | null = null;
  for (let index = values.length - 1; index >= 0; index--) {
    list = cons(values[index] as T, list);
  }
  return list;
}

/** O(n): copies a cons list into an array in head-first order. */
export function listToArray<T>(list: ConsCell<T> | null): T[] {
  const values: T[] = [];
  for (let cell = list; cell !== null; cell = cell.next) {
    values.push(cell.value);
  }
  return values;
}

/** O(n): reverses a cons list. */
export function reverseList<T>(list: ConsCell<T> | null): ConsCell<T> | null {
  let reversed: ConsCell<T> | null = null;
  for (let cell = list; cell !== null; cell = cell.next) {
    reversed = cons(cell.value, reversed);
  }
  return reversed;
}

/** O(n): walks a cons list and reports its cells, rejecting cycles. */
export function walkList<T>(list: ConsCell<T> | null): ConsCell<T>[] | string {
  const cells: ConsCell<T>[] = [];
  let cell = list;
  while (cell !== null) {
    if (cells.length > list!.size) {
      return "cycle detected in cons list";
    }
    if (cell.value === undefined) {
      return `cons cell at index ${cells.length} is undefined`;
    }
    cells.push(cell);
    cell = cell.next;
  }
  if (list !== null && cells.length !== list.size) {
    return `cached cons-list size ${list.size} does not match ${cells.length} cells`;
  }
  if (list !== null && cells[0] !== list) {
    return "cons list head is not the walked head";
  }
  if (list !== null && cells[cells.length - 1] !== list.last) {
    return "cached cons-list last pointer is wrong";
  }
  for (let index = 0; index < cells.length; index++) {
    if (cells[index]!.size !== cells.length - index) {
      return `cached size at cell ${index} is wrong`;
    }
  }
  return cells;
}
