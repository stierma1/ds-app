import type { ConsecutiveTree } from "./types.ts";
import { PQTree } from "./pq-tree.ts";

/**
 * PC tree: a circular analogue of the PQ tree. The represented orderings are
 * circular, so a subset is admissible when its elements form one circular arc.
 *
 * A circular ordering is represented by cutting the circle immediately before
 * each possible element and keeping one PQ tree per cut. With the cut at `c`,
 * a subset `S` is a circular arc exactly when `S` is a linear interval (if
 * `c ∉ S`) or its complement is a linear interval (if `c ∈ S`). Each circular
 * ordering appears once per cut, so the frontier counts add up.
 */
export class PCTree implements ConsecutiveTree {
  readonly universe: number;
  readonly kind = "pc" as const;

  private _trees: Array<PQTree | null>;
  private _null = false;
  private _constraints: number[][] = [];

  constructor(universe: number) {
    if (typeof universe !== "number" || !Number.isInteger(universe)) {
      throw new TypeError("universe must be an integer");
    }
    if (universe < 0) {
      throw new RangeError("universe must be non-negative");
    }
    this.universe = universe;
    this._trees = Array.from(
      { length: universe },
      () => new PQTree(universe - 1),
    );
  }

  get permutationCount(): bigint {
    if (this._null) {
      return 0n;
    }
    if (this.universe === 0) {
      return 1n;
    }
    let total = 0n;
    for (const tree of this._trees) {
      if (tree !== null) {
        total += tree.permutationCount;
      }
    }
    return total;
  }

  reduce(subset: Iterable<number>): boolean {
    // Arguments are validated before anything else, also on a null tree.
    const inSubset = new Uint8Array(this.universe);
    const chosen: number[] = [];
    for (const element of subset) {
      this.assertElement(element);
      if (inSubset[element] !== 1) {
        inSubset[element] = 1;
        chosen.push(element);
      }
    }
    if (this._null) {
      return false;
    }
    // A subset, or its complement, with at most one element is a circular arc
    // in every circular order.
    if (chosen.length <= 1 || chosen.length >= this.universe - 1) {
      return true;
    }

    for (let cut = 0; cut < this.universe; cut++) {
      const tree = this._trees[cut];
      if (tree === null) {
        continue;
      }
      const local: number[] = [];
      if (inSubset[cut] === 0) {
        for (let element = 0; element < this.universe; element++) {
          if (element !== cut && inSubset[element] === 1) {
            local.push(element < cut ? element : element - 1);
          }
        }
      } else {
        for (let element = 0; element < this.universe; element++) {
          if (element !== cut && inSubset[element] === 0) {
            local.push(element < cut ? element : element - 1);
          }
        }
      }
      if (!tree.reduce(local)) {
        this._trees[cut] = null;
      }
    }

    if (this._trees.every((tree) => tree === null)) {
      this._null = true;
      return false;
    }
    this._constraints.push(chosen);
    return true;
  }

  frontier(): number[] {
    if (this._null || this.universe === 0) {
      return [];
    }
    for (let cut = 0; cut < this.universe; cut++) {
      const tree = this._trees[cut];
      if (tree === null) {
        continue;
      }
      const local = tree.frontier();
      return [cut, ...local.map((element) => (element < cut ? element : element + 1))];
    }
    return [];
  }

  isNull(): boolean {
    return this._null;
  }

  validate(): true | string {
    if (this._null) {
      return true;
    }
    if (this.universe === 0) {
      return true;
    }
    let live = 0;
    for (let cut = 0; cut < this.universe; cut++) {
      const tree = this._trees[cut];
      if (tree === null) {
        continue;
      }
      live++;
      const result = tree.validate();
      if (result !== true) {
        return `cut ${cut}: ${result}`;
      }
    }
    if (live === 0) {
      return "PC tree has no surviving cut";
    }

    const order = this.frontier();
    if (order.length !== this.universe) {
      return "frontier length does not match the universe";
    }
    const seen = new Uint8Array(this.universe);
    for (const element of order) {
      if (element < 0 || element >= this.universe || seen[element] === 1) {
        return "frontier is not a permutation";
      }
      seen[element] = 1;
    }
    const position = new Int32Array(this.universe);
    for (let index = 0; index < order.length; index++) {
      position[order[index] as number] = index;
    }
    for (const constraint of this._constraints) {
      if (!circularlyConsecutive(constraint, position, this.universe)) {
        return "a previous reduction is not circularly consecutive in the frontier";
      }
    }
    return true;
  }

  private assertElement(element: number): void {
    if (typeof element !== "number" || !Number.isInteger(element)) {
      throw new TypeError("subset elements must be integers");
    }
    if (element < 0 || element >= this.universe) {
      throw new RangeError("subset element is out of range");
    }
  }
}

function circularlyConsecutive(
  subset: readonly number[],
  position: Int32Array,
  universe: number,
): boolean {
  if (subset.length <= 1 || subset.length === universe) {
    return true;
  }
  const marked = new Uint8Array(universe);
  for (const element of subset) {
    marked[position[element] as number] = 1;
  }
  let runs = 0;
  for (let index = 0; index < universe; index++) {
    const current = marked[index] as number;
    const previous = marked[(index - 1 + universe) % universe] as number;
    if (current === 1 && previous === 0) {
      runs++;
    }
  }
  return runs === 1;
}
