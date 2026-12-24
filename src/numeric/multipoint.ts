import { parseSerialized, serializeRecord } from "../core/index.ts";
import { Polynomial } from "./polynomial.ts";
import type { PolynomialInput } from "./polynomial.ts";
import {
  readFiniteArray,
  serializeNumbers,
} from "./support.ts";

interface ProductTreeNode {
  readonly polynomial: Polynomial;
  readonly left: ProductTreeNode | null;
  readonly right: ProductTreeNode | null;
  readonly start: number;
  readonly end: number;
  readonly pointIndex: number;
  readonly depth: number;
}

function buildNode(
  points: Float64Array,
  start: number,
  end: number,
  depth: number,
): ProductTreeNode | null {
  if (start >= end) {
    return null;
  }
  if (end - start === 1) {
    const point = points[start] as number;
    return {
      polynomial: new Polynomial([-point, 1]),
      left: null,
      right: null,
      start,
      end,
      pointIndex: start,
      depth,
    };
  }
  const middle = start + Math.floor((end - start) / 2);
  const left = buildNode(points, start, middle, depth + 1);
  const right = buildNode(points, middle, end, depth + 1);
  const polynomial = (left as ProductTreeNode).polynomial.multiply(
    (right as ProductTreeNode).polynomial,
  );
  return {
    polynomial,
    left,
    right,
    start,
    end,
    pointIndex: -1,
    depth,
  };
}

/**
 * Balanced subproduct tree for the factors `(x - x_i)`. Its stored node
 * polynomials drive `O(M(n) log n)` multipoint evaluation (remainder tree) and
 * interpolation (barycentric weights plus divide-and-conquer combination).
 */
export class SubproductTree {
  private readonly _points: Float64Array;
  private readonly _root: ProductTreeNode | null;
  private readonly _nodeCount: number;
  private readonly _height: number;

  constructor(points: ArrayLike<number>) {
    this._points = readFiniteArray(points, "points");
    this._root = buildNode(this._points, 0, this._points.length, 0);
    let nodeCount = 0;
    let height = 0;
    const stack: ProductTreeNode[] = this._root === null ? [] : [this._root];
    while (stack.length > 0) {
      const node = stack.pop() as ProductTreeNode;
      nodeCount++;
      if (node.depth + 1 > height) {
        height = node.depth + 1;
      }
      if (node.left !== null) {
        stack.push(node.left);
      }
      if (node.right !== null) {
        stack.push(node.right);
      }
    }
    this._nodeCount = nodeCount;
    this._height = height;
  }

  static from(points: ArrayLike<number>): SubproductTree {
    return new SubproductTree(points);
  }

  static deserialize(json: unknown): SubproductTree {
    const record = parseSerialized(json, "SubproductTree");
    if (!Array.isArray(record.points)) {
      throw new TypeError("points must be an array");
    }
    const points = readFiniteArray(record.points, "points");
    return new SubproductTree(points);
  }

  get size(): number {
    return this._points.length;
  }

  get count(): number {
    return this._points.length;
  }

  get height(): number {
    return this._height;
  }

  get nodeCount(): number {
    return this._nodeCount;
  }

  get points(): Float64Array {
    return this._points.slice();
  }

  /** Root product `Π (x - x_i)` (the constant polynomial `1` when empty). */
  get root(): Polynomial {
    return this._root === null
      ? Polynomial.one()
      : this._root.polynomial;
  }

  rootPolynomial(): Polynomial {
    return this.root;
  }

  product(): Polynomial {
    return this.root;
  }

  /** Polynomials by level, left to right (power-basis coefficient copies). */
  levels(): Float64Array[][] {
    if (this._root === null) {
      return [];
    }
    const levels: Float64Array[][] = [];
    const visit = (node: ProductTreeNode): void => {
      while (levels.length <= node.depth) {
        levels.push([]);
      }
      (levels[node.depth] as Float64Array[]).push(node.polynomial.toArray());
      if (node.left !== null) {
        visit(node.left);
      }
      if (node.right !== null) {
        visit(node.right);
      }
    };
    visit(this._root);
    return levels;
  }

  /** Evaluates `polynomial` at every node in input order. */
  evaluate(polynomial: PolynomialInput): Float64Array {
    const input =
      polynomial instanceof Polynomial
        ? polynomial
        : new Polynomial(polynomial);
    if (this.size === 0) {
      return new Float64Array(0);
    }
    const root = this._root as ProductTreeNode;
    const values = new Float64Array(this.size);
    const initial = input.remainder(root.polynomial);
    const stack: Array<{ node: ProductTreeNode; remainder: Polynomial }> = [
      { node: root, remainder: initial },
    ];
    while (stack.length > 0) {
      const { node, remainder } = stack.pop() as {
        node: ProductTreeNode;
        remainder: Polynomial;
      };
      if (node.left === null && node.right === null) {
        values[node.pointIndex] = remainder.isZero
          ? 0
          : remainder.constantTerm;
        continue;
      }
      if (node.right !== null) {
        stack.push({
          node: node.right,
          remainder: remainder.isZero
            ? Polynomial.zero()
            : remainder.remainder(node.right.polynomial),
        });
      }
      if (node.left !== null) {
        stack.push({
          node: node.left,
          remainder: remainder.isZero
            ? Polynomial.zero()
            : remainder.remainder(node.left.polynomial),
        });
      }
    }
    return values;
  }

  evaluateAll(polynomial: PolynomialInput): Float64Array {
    return this.evaluate(polynomial);
  }

  valuesAt(polynomial: PolynomialInput): Float64Array {
    return this.evaluate(polynomial);
  }

  multipointEvaluate(polynomial: PolynomialInput): Float64Array {
    return this.evaluate(polynomial);
  }

  /** Barycentric weights `w_i = 1 / P'(x_i)` for distinct nodes. */
  barycentricWeights(): Float64Array {
    if (this.size === 0) {
      return new Float64Array(0);
    }
    const derivative = this.root.derivative();
    const derivativeValues = this.evaluate(derivative);
    const weights = new Float64Array(this.size);
    for (let index = 0; index < this.size; index++) {
      const value = derivativeValues[index] as number;
      if (value === 0) {
        throw new RangeError(
          `interpolation nodes must be distinct (node ${index} is repeated)`,
        );
      }
      weights[index] = 1 / value;
    }
    return weights;
  }

  /**
   * Interpolates the unique polynomial of degree `< n` through `(x_i, y_i)`.
   * Throws `RangeError` for repeated points or a mismatched value count.
   */
  interpolate(values: ArrayLike<number>): Polynomial {
    const y = readFiniteArray(values, "values", this.size);
    if (this.size === 0) {
      return Polynomial.zero();
    }
    const weights = this.barycentricWeights();
    const combine = (node: ProductTreeNode): Polynomial => {
      if (node.left === null && node.right === null) {
        return new Polynomial([
          (y[node.pointIndex] as number) * (weights[node.pointIndex] as number),
        ]);
      }
      const left = combine(node.left as ProductTreeNode);
      const right = combine(node.right as ProductTreeNode);
      return left
        .multiply((node.right as ProductTreeNode).polynomial)
        .add(right.multiply((node.left as ProductTreeNode).polynomial));
    };
    return combine(this._root as ProductTreeNode);
  }

  interpolatePolynomial(values: ArrayLike<number>): Polynomial {
    return this.interpolate(values);
  }

  validate(): true | string {
    if (!(this._points instanceof Float64Array)) {
      return "points must be stored in a Float64Array";
    }
    for (let index = 0; index < this._points.length; index++) {
      if (!Number.isFinite(this._points[index])) {
        return `point ${index} must be finite`;
      }
    }
    let counted = 0;
    const check = (node: ProductTreeNode): true | string => {
      counted++;
      if (
        node.left !== null &&
        node.right !== null
      ) {
        const leftResult = check(node.left);
        if (leftResult !== true) {
          return leftResult;
        }
        const rightResult = check(node.right);
        if (rightResult !== true) {
          return rightResult;
        }
        const expected = node.left.polynomial.multiply(node.right.polynomial);
        if (!node.polynomial.equals(expected, 1e-9)) {
          return `node covering [${node.start}, ${node.end}) does not equal its child product`;
        }
        return true;
      }
      if (node.left !== null || node.right !== null) {
        return "malformed internal node";
      }
      if (node.start + 1 !== node.end || node.pointIndex !== node.start) {
        return "malformed leaf range";
      }
      const point = this._points[node.pointIndex] as number;
      if (
        node.polynomial.degree !== 1 ||
        node.polynomial.coefficient(0) !== -point ||
        node.polynomial.coefficient(1) !== 1
      ) {
        return `leaf ${node.pointIndex} does not match its point`;
      }
      return true;
    };
    if (this._root !== null) {
      const result = check(this._root);
      if (result !== true) {
        return result;
      }
      if (this._root.polynomial.degree !== this._points.length) {
        return "root polynomial degree must equal point count";
      }
    } else if (this._points.length !== 0) {
      return "empty tree must have no points";
    }
    if (counted !== this._nodeCount) {
      return "node count mismatch";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SubproductTree", {
      points: serializeNumbers(this._points),
    });
  }
}
