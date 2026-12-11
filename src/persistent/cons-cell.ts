/**
 * One shared cons cell. Cells are immutable and carry their chain length, so
 * `size` and validation of a `PersistentList` need no extra bookkeeping.
 */
export class ConsCell<T> {
  readonly value: T;
  readonly next: ConsCell<T> | null;
  readonly size: number;

  constructor(value: T, next: ConsCell<T> | null) {
    this.value = value;
    this.next = next;
    this.size = next === null ? 1 : next.size + 1;
  }
}

/** O(1): prepends a value. */
export function cons<T>(value: T, next: ConsCell<T> | null): ConsCell<T> {
  return new ConsCell(value, next);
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
  for (let index = 0; index < cells.length; index++) {
    if (cells[index]!.size !== cells.length - index) {
      return `cached size at cell ${index} is wrong`;
    }
  }
  return cells;
}
