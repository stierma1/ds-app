import {
  parseSerialized,
  readArray,
  resolveRandomSource,
  serializeRecord,
} from "../../core/index.ts";
import type { RandomSource } from "../../core/index.ts";
import { BinaryTree, makeNode } from "../../trees/index.ts";
import type { TreeNode } from "../../trees/index.ts";
import {
  assertPermutationOfModules,
  mergeShapeCurvesHorizontal,
  mergeShapeCurvesVertical,
  normalizeModules,
} from "./modules.ts";
import type {
  DecodedPacking,
  FloorplanModule,
  FloorplanModuleInput,
  FloorplanPlacement,
  FloorplanRepresentation,
  FloorplanShape,
  RepresentationUndo,
  SlicingDecodeOptions,
} from "./types.ts";

export type CutDirection = "H" | "V";
export type PolishToken = string;

export interface SlicingInitOptions {
  rng?: RandomSource | number;
  softAspectRatios?: readonly number[];
  /** Normalize adjacent identical cut operators on construction; defaults to `true`. */
  normalize?: boolean;
}

export interface PolishExpressionOptions extends SlicingInitOptions {}

function isOperator(token: PolishToken): boolean {
  return token === "H" || token === "V";
}

function checkTokenType(token: unknown, name: string): string {
  if (typeof token !== "string" || token.length === 0) {
    throw new TypeError(`${name} must be a non-empty token string`);
  }
  return token;
}

function shuffle(values: string[], rng: RandomSource): void {
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    const swap = values[i];
    values[i] = values[j];
    values[j] = swap;
  }
}

function readIndex(value: unknown, name: string, limit: number): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0 || value >= limit) {
    throw new RangeError(`${name} is out of range`);
  }
  return value;
}

function postfixOperandCount(tokens: readonly string[]): number {
  let operands = 0;
  let operators = 0;
  for (let index = 0; index < tokens.length; index++) {
    if (isOperator(tokens[index])) {
      operators++;
    } else {
      operands++;
    }
  }
  void operators;
  return operands;
}

function assertValidPostfix(tokens: readonly string[]): void {
  if (tokens.length === 0) {
    return;
  }
  let balance = 0;
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index];
    if (isOperator(token)) {
      if (balance < 2) {
        throw new RangeError(
          `operator ${token} at token ${index} lacks two operands`,
        );
      }
      balance--;
    } else {
      balance++;
    }
  }
  if (balance !== 1) {
    throw new RangeError("postfix expression must leave exactly one operand");
  }
}

function parseRoot(tokens: readonly string[]): TreeNode<string> | null {
  if (tokens.length === 0) {
    return null;
  }
  const stack: TreeNode<string>[] = [];
  for (const token of tokens) {
    if (isOperator(token)) {
      const right = stack.pop();
      const left = stack.pop();
      if (left === undefined || right === undefined) {
        throw new RangeError("postfix expression is malformed");
      }
      const node = makeNode(token);
      node.left = left;
      node.right = right;
      left.parent = node;
      right.parent = node;
      stack.push(node);
    } else {
      stack.push(makeNode(token));
    }
  }
  if (stack.length !== 1) {
    throw new RangeError("postfix expression is malformed");
  }
  return stack[0];
}

function serializePostfix(root: TreeNode<string> | null): string[] {
  if (root === null) {
    return [];
  }
  const order: TreeNode<string>[] = [];
  const stack: TreeNode<string>[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as TreeNode<string>;
    order.push(node);
    if (node.left !== null) stack.push(node.left);
    if (node.right !== null) stack.push(node.right);
  }
  order.reverse();
  return order.map((node) => node.value);
}

/**
 * Slicing-tree representation stored as a normalized postfix Polish expression (Part 2 tree).
 *
 * Repeated H/V cuts form a binary tree whose leaves are modules. A normalized expression has no
 * two consecutive identical operators; associativity/commutativity of H and V cuts allows the
 * tree to be rotated to that form without changing the slicing floorplan.
 *
 * Performance summary (`n` modules, `k` shape options per module):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `decode()` | O(n k) amortized | Shape curves merge linearly at each internal node |
 * | `move(rng)` | O(n) candidate scan + O(1) apply | Adjacent operand swap, operand/operator swap, or operator-chain complement |
 * | `normalize()` | O(n^2) worst, O(n) typical | Local associative rotations; usually already normalized |
 * | `validate` | O(n) | Checks postfix balance, ids, and normalization |
 * | `clone` / `serialize` | O(n) | Token array copy |
 * | Space | O(n) tokens; O(n k) curves during decode | Each tree node keeps one Pareto curve |
 */
export class PolishExpression implements FloorplanRepresentation {
  readonly kind = "slicing" as const;
  private tokens: string[];
  private storedModules: FloorplanModule[] | undefined;
  private readonly softAspectRatios: readonly number[] | undefined;

  constructor(
    tokens: readonly PolishToken[],
    modules?: readonly FloorplanModuleInput[],
    options: SlicingInitOptions = {},
  ) {
    this.tokens = tokens.map((token, index) =>
      checkTokenType(token, `tokens[${index}]`),
    );
    this.softAspectRatios = options.softAspectRatios;
    if (options.normalize ?? true) {
      this.normalize();
    }
    assertValidPostfix(this.tokens);
    this.assertNormalized();
    if (modules !== undefined) {
      this.setModules(modules);
    } else if (this.tokens.length > 0) {
      this.validateOperandsOnly();
    }
  }

  /**
   * O(n): builds a left-deep, alternating H/V slicing tree over a shuffled module order. The
   * alternating operators guarantee the expression is already normalized.
   */
  static initial(
    modules: readonly FloorplanModuleInput[],
    options: SlicingInitOptions = {},
  ): PolishExpression {
    const normalized = normalizeModules(modules, options.softAspectRatios);
    if (normalized.length === 0) {
      return new PolishExpression([], modules, options);
    }
    const ids = normalized.map((module) => module.id);
    for (const id of ids) {
      if (isOperator(id)) {
        throw new RangeError(
          `module id ${id} collides with a slicing operator token`,
        );
      }
    }
    const rng = resolveRandomSource(options.rng);
    shuffle(ids, rng);
    const tokens: string[] = [ids[0]];
    for (let index = 1; index < ids.length; index++) {
      tokens.push(ids[index], index % 2 === 1 ? "H" : "V");
    }
    return new PolishExpression(tokens, modules, options);
  }

  /** O(n): returns a copy that evolves independently. */
  clone(): PolishExpression {
    return new PolishExpression([...this.tokens], this.storedModules, {
      normalize: false,
      softAspectRatios: this.softAspectRatios,
    });
  }

  /** O(n): snapshot of the postfix tokens. */
  tokensArray(): string[] {
    return [...this.tokens];
  }

  /** O(n): count of module operands. */
  get moduleCount(): number {
    return postfixOperandCount(this.tokens);
  }

  /** O(n): number of H/V cut operators. */
  get operatorCount(): number {
    return this.tokens.length - this.moduleCount;
  }

  /** O(n k log k): attaches/replaces the module snapshot and checks id agreement. */
  setModules(modules: readonly FloorplanModuleInput[]): void {
    const normalized = normalizeModules(modules, this.softAspectRatios);
    const ids = normalized.map((module) => module.id);
    for (const id of ids) {
      if (isOperator(id)) {
        throw new RangeError(
          `module id ${id} collides with a slicing operator token`,
        );
      }
    }
    if (this.tokens.length === 0) {
      if (ids.length !== 0) {
        throw new RangeError(
          "an empty slicing expression cannot describe non-empty modules",
        );
      }
    } else {
      assertPermutationOfModules(
        this.tokens.filter((token) => !isOperator(token)),
        ids,
        "slicing expression",
      );
    }
    this.storedModules = normalized;
  }

  /**
   * O(n^2) worst, O(n) typical: removes consecutive identical operators by rotating the
   * associative tree (`S0 S1 S2 H H` becomes `S0 S1 H S2 H`). The rewrite moves an operator left,
   * so the potential sum of operator positions strictly decreases and the loop terminates.
   */
  normalize(): this {
    const length = this.tokens.length;
    let changed = true;
    while (changed) {
      changed = false;
      for (let i = 0; i + 1 < this.tokens.length; i++) {
        const a = this.tokens[i];
        const b = this.tokens[i + 1];
        if (isOperator(a) && a === b) {
          const starts: number[] = [];
          for (let j = 0; j < i; j++) {
            const token = this.tokens[j];
            if (isOperator(token)) {
              starts.pop();
              const leftStart = starts.pop();
              if (leftStart === undefined) {
                throw new RangeError("postfix expression is malformed");
              }
              starts.push(leftStart);
            } else {
              starts.push(j);
            }
          }
          if (starts.length === 0) {
            throw new RangeError("postfix expression is malformed");
          }
          const rightStart = starts[starts.length - 1];
          const [operator] = this.tokens.splice(i, 1);
          this.tokens.splice(rightStart, 0, operator);
          changed = true;
          break;
        }
      }
    }
    void length;
    return this;
  }

  /** O(n): swaps two operand tokens and returns an O(1) undo closure. */
  swapOperands(i: number, j: number): RepresentationUndo {
    const a = readIndex(i, "i", this.tokens.length);
    const b = readIndex(j, "j", this.tokens.length);
    if (isOperator(this.tokens[a]) || isOperator(this.tokens[b])) {
      throw new RangeError("swapOperands expects token positions of operands");
    }
    const swap = this.tokens[a];
    this.tokens[a] = this.tokens[b];
    this.tokens[b] = swap;
    return (): void => {
      const back = this.tokens[a];
      this.tokens[a] = this.tokens[b];
      this.tokens[b] = back;
    };
  }

  /**
   * O(n): complements every operator in the maximal contiguous operator run containing
   * `tokenIndex`. A run alternates H/V in a normalized expression, so complementing the whole
   * run preserves normalization. Returns an undo closure.
   */
  complementChainAt(tokenIndex: number): RepresentationUndo {
    const index = readIndex(tokenIndex, "tokenIndex", this.tokens.length);
    if (!isOperator(this.tokens[index])) {
      throw new RangeError("complementChainAt expects an operator token");
    }
    let start = index;
    while (start > 0 && isOperator(this.tokens[start - 1])) {
      start--;
    }
    let end = index;
    while (end + 1 < this.tokens.length && isOperator(this.tokens[end + 1])) {
      end++;
    }
    const flip = (from: number, to: number): void => {
      for (let i = from; i <= to; i++) {
        this.tokens[i] = this.tokens[i] === "H" ? "V" : "H";
      }
    };
    flip(start, end);
    return (): void => {
      flip(start, end);
    };
  }

  private canSwapAdjacent(index: number, balanceBefore: number): boolean {
    const current = this.tokens[index];
    const next = this.tokens[index + 1];
    const currentOperator = isOperator(current);
    const nextOperator = isOperator(next);
    if (currentOperator === nextOperator) {
      return false;
    }
    if (!currentOperator && nextOperator) {
      // operand operator -> operator operand: needs two operands on the stack before index.
      if (balanceBefore < 2) {
        return false;
      }
      if (
        index > 0 &&
        isOperator(this.tokens[index - 1]) &&
        this.tokens[index - 1] === next
      ) {
        return false;
      }
      return true;
    }
    // operator operand -> operand operator: structurally always valid; check normalization.
    if (
      index + 2 < this.tokens.length &&
      isOperator(this.tokens[index + 2]) &&
      this.tokens[index + 2] === current
    ) {
      return false;
    }
    return true;
  }

  /** O(1): swaps adjacent tokens if the result stays a valid normalized postfix expression. */
  swapAdjacent(index: number, balanceBefore?: number): RepresentationUndo | null {
    if (this.tokens.length < 2) {
      return null;
    }
    const i = readIndex(index, "index", this.tokens.length - 1);
    if (i + 1 >= this.tokens.length) {
      return null;
    }
    let balance = balanceBefore;
    if (balance === undefined) {
      balance = 0;
      for (let j = 0; j < i; j++) {
        balance += isOperator(this.tokens[j]) ? -1 : 1;
      }
    }
    if (!this.canSwapAdjacent(i, balance)) {
      return null;
    }
    const swap = this.tokens[i];
    this.tokens[i] = this.tokens[i + 1];
    this.tokens[i + 1] = swap;
    return (): void => {
      const back = this.tokens[i];
      this.tokens[i] = this.tokens[i + 1];
      this.tokens[i + 1] = back;
    };
  }

  /**
   * O(n): proposes one random valid move and returns its inverse. Candidate moves are adjacent
   * operand swaps, valid adjacent operand/operator swaps, and complementing a maximal operator
   * chain. Returns `null` when the expression has a single module (no legal neighbor).
   */
  move(rng?: RandomSource | number): RepresentationUndo | null {
    if (this.tokens.length <= 1) {
      return null;
    }
    const balanceBefore = new Int32Array(this.tokens.length + 1);
    let balance = 0;
    for (let i = 0; i < this.tokens.length; i++) {
      balanceBefore[i] = balance;
      balance += isOperator(this.tokens[i]) ? -1 : 1;
    }
    balanceBefore[this.tokens.length] = balance;

    const adjacentOperands: number[] = [];
    const adjacentSwaps: number[] = [];
    const operators: number[] = [];
    for (let i = 0; i < this.tokens.length; i++) {
      if (isOperator(this.tokens[i])) {
        operators.push(i);
      }
      if (i + 1 < this.tokens.length) {
        if (
          !isOperator(this.tokens[i]) &&
          !isOperator(this.tokens[i + 1])
        ) {
          adjacentOperands.push(i);
        }
        if (this.canSwapAdjacent(i, balanceBefore[i])) {
          adjacentSwaps.push(i);
        }
      }
    }
    const total =
      adjacentOperands.length + adjacentSwaps.length + operators.length;
    if (total === 0) {
      return null;
    }
    const source = resolveRandomSource(rng);
    let choice = Math.floor(source.next() * total);
    if (choice < adjacentOperands.length) {
      const i = adjacentOperands[choice];
      return this.swapOperands(i, i + 1);
    }
    choice -= adjacentOperands.length;
    if (choice < adjacentSwaps.length) {
      const i = adjacentSwaps[choice];
      return this.swapAdjacent(i, balanceBefore[i]) as RepresentationUndo;
    }
    choice -= adjacentSwaps.length;
    return this.complementChainAt(operators[choice]);
  }

  /** O(n): appends a module token and an alternating cut operator. */
  append(id: string): void {
    if (isOperator(id)) {
      throw new RangeError(
        `module id ${id} collides with a slicing operator token`,
      );
    }
    if (this.tokens.includes(id)) {
      throw new RangeError(`slicing expression already contains module ${id}`);
    }
    if (this.tokens.length === 0) {
      this.tokens.push(id);
      return;
    }
    const last = this.tokens[this.tokens.length - 1];
    const operator: CutDirection = last === "H" ? "V" : "H";
    this.tokens.push(id, operator);
  }

  /** O(n): prunes a module leaf and collapses its parent cut; normalizes the result. */
  remove(id: string): boolean {
    const root = parseRoot(this.tokens);
    if (root === null) {
      return false;
    }
    if (root.left === null && root.right === null) {
      if (root.value !== id) {
        return false;
      }
      this.tokens = [];
      return true;
    }
    const stack: TreeNode<string>[] = [root];
    let leaf: TreeNode<string> | null = null;
    while (stack.length > 0) {
      const node = stack.pop() as TreeNode<string>;
      if (node.left === null && node.right === null) {
        if (node.value === id) {
          leaf = node;
          break;
        }
      } else {
        if (node.left !== null) stack.push(node.left);
        if (node.right !== null) stack.push(node.right);
      }
    }
    if (leaf === null) {
      return false;
    }
    const parent = leaf.parent;
    if (parent === null) {
      this.tokens = [];
      return true;
    }
    const sibling = parent.left === leaf ? parent.right : parent.left;
    if (sibling === null) {
      return false;
    }
    const grandparent = parent.parent;
    sibling.parent = grandparent;
    if (grandparent === null) {
      this.tokens = serializePostfix(sibling);
    } else if (grandparent.left === parent) {
      grandparent.left = sibling;
      this.tokens = serializePostfix(root);
    } else {
      grandparent.right = sibling;
      this.tokens = serializePostfix(root);
    }
    this.normalize();
    return true;
  }

  /** O(n): constructs the Part 2 binary tree for the current postfix expression. */
  toBinaryTree(): BinaryTree<string> {
    return new BinaryTree(parseRoot(this.tokens));
  }

  /**
   * O(n k): decodes via bottom-up linear shape-curve merges. H adds heights and maximizes widths
   * (top/bottom stacking); V adds widths and maximizes heights (left/right placement). The root
   * curve chooses the minimum of `shapeCost` (area by default), and that choice propagates back
   * down: H selects the last child point with width <= W, V selects the first child point with
   * height <= H.
   */
  decode(
    modulesOrOptions?: readonly FloorplanModuleInput[] | SlicingDecodeOptions,
    maybeOptions?: SlicingDecodeOptions,
  ): DecodedPacking {
    let modulesInput: readonly FloorplanModuleInput[] | undefined;
    let options: SlicingDecodeOptions;
    if (Array.isArray(modulesOrOptions)) {
      modulesInput = modulesOrOptions as readonly FloorplanModuleInput[];
      options = maybeOptions ?? {};
    } else {
      modulesInput = this.storedModules;
      options = (modulesOrOptions as SlicingDecodeOptions | undefined) ?? {};
    }
    if (modulesInput === undefined) {
      throw new RangeError(
        "PolishExpression has no stored modules; pass modules to decode()",
      );
    }
    const modules = normalizeModules(
      modulesInput,
      options.softAspectRatios ?? this.softAspectRatios,
    );
    const ids = modules.map((module) => module.id);
    if (this.tokens.length === 0) {
      if (modules.length !== 0) {
        throw new RangeError(
          "an empty slicing expression cannot describe non-empty modules",
        );
      }
      return { width: 0, height: 0, area: 0, positions: [] };
    }
    this.assertNormalized();
    assertPermutationOfModules(
      this.tokens.filter((token) => !isOperator(token)),
      ids,
      "slicing expression",
    );
    const moduleById = new Map<string, FloorplanModule>();
    for (const module of modules) {
      moduleById.set(module.id, module);
    }
    const root = parseRoot(this.tokens);
    if (root === null) {
      throw new RangeError("postfix expression is empty");
    }
    // Children are visited before parents in the reversed breadth-first order.
    const order: TreeNode<string>[] = [];
    const stack: TreeNode<string>[] = [root];
    while (stack.length > 0) {
      const node = stack.pop() as TreeNode<string>;
      order.push(node);
      if (node.left !== null) stack.push(node.left);
      if (node.right !== null) stack.push(node.right);
    }
    const curves = new Map<TreeNode<string>, readonly FloorplanShape[]>();
    for (let index = order.length - 1; index >= 0; index--) {
      const node = order[index];
      if (node.left === null && node.right === null) {
        const module = moduleById.get(node.value);
        if (module === undefined) {
          throw new RangeError(`slicing expression references unknown module ${node.value}`);
        }
        curves.set(node, module.shapes);
      } else {
        const leftCurve = curves.get(node.left as TreeNode<string>);
        const rightCurve = curves.get(node.right as TreeNode<string>);
        if (leftCurve === undefined || rightCurve === undefined) {
          throw new RangeError("slicing tree is malformed");
        }
        curves.set(
          node,
          node.value === "H"
            ? mergeShapeCurvesHorizontal(leftCurve, rightCurve)
            : mergeShapeCurvesVertical(leftCurve, rightCurve),
        );
      }
    }
    const rootCurve = curves.get(root) as readonly FloorplanShape[];
    const shapeCost = options.shapeCost ?? ((w: number, h: number): number => w * h);
    let chosenWidth = rootCurve[0].w;
    let chosenHeight = rootCurve[0].h;
    let bestCost = shapeCost(chosenWidth, chosenHeight);
    if (typeof bestCost !== "number" || !Number.isFinite(bestCost)) {
      throw new TypeError("shapeCost must return a finite number");
    }
    for (let index = 1; index < rootCurve.length; index++) {
      const point = rootCurve[index];
      const cost = shapeCost(point.w, point.h);
      if (typeof cost !== "number" || !Number.isFinite(cost)) {
        throw new TypeError("shapeCost must return a finite number");
      }
      if (cost < bestCost) {
        bestCost = cost;
        chosenWidth = point.w;
        chosenHeight = point.h;
      }
    }
    const placements = new Map<string, FloorplanPlacement>();
    interface Frame {
      node: TreeNode<string>;
      x: number;
      y: number;
      w: number;
      h: number;
    }
    const frames: Frame[] = [
      { node: root, x: 0, y: 0, w: chosenWidth, h: chosenHeight },
    ];
    while (frames.length > 0) {
      const frame = frames.pop() as Frame;
      const node = frame.node;
      if (node.left === null && node.right === null) {
        placements.set(node.value, {
          id: node.value,
          x: frame.x,
          y: frame.y,
          w: frame.w,
          h: frame.h,
        });
        continue;
      }
      const leftCurve = curves.get(node.left as TreeNode<string>) as readonly FloorplanShape[];
      const rightCurve = curves.get(node.right as TreeNode<string>) as readonly FloorplanShape[];
      const epsilon = 1e-9;
      if (node.value === "H") {
        let leftShape = leftCurve[0];
        for (const point of leftCurve) {
          if (point.w <= frame.w + epsilon) {
            leftShape = point;
          } else {
            break;
          }
        }
        let rightShape = rightCurve[0];
        for (const point of rightCurve) {
          if (point.w <= frame.w + epsilon) {
            rightShape = point;
          } else {
            break;
          }
        }
        frames.push({
          node: node.left as TreeNode<string>,
          x: frame.x,
          y: frame.y,
          w: leftShape.w,
          h: leftShape.h,
        });
        frames.push({
          node: node.right as TreeNode<string>,
          x: frame.x,
          y: frame.y + leftShape.h,
          w: rightShape.w,
          h: rightShape.h,
        });
      } else {
        let leftShape = leftCurve[leftCurve.length - 1];
        for (let index = 0; index < leftCurve.length; index++) {
          if (leftCurve[index].h <= frame.h + epsilon) {
            leftShape = leftCurve[index];
            break;
          }
        }
        let rightShape = rightCurve[rightCurve.length - 1];
        for (let index = 0; index < rightCurve.length; index++) {
          if (rightCurve[index].h <= frame.h + epsilon) {
            rightShape = rightCurve[index];
            break;
          }
        }
        frames.push({
          node: node.left as TreeNode<string>,
          x: frame.x,
          y: frame.y,
          w: leftShape.w,
          h: leftShape.h,
        });
        frames.push({
          node: node.right as TreeNode<string>,
          x: frame.x + leftShape.w,
          y: frame.y,
          w: rightShape.w,
          h: rightShape.h,
        });
      }
    }
    const positions: FloorplanPlacement[] = [];
    let maxWidth = 0;
    let maxHeight = 0;
    for (const module of modules) {
      const placement = placements.get(module.id);
      if (placement === undefined) {
        throw new RangeError(`slicing decode did not place module ${module.id}`);
      }
      positions.push(placement);
      maxWidth = Math.max(maxWidth, placement.x + placement.w);
      maxHeight = Math.max(maxHeight, placement.y + placement.h);
    }
    return {
      width: maxWidth,
      height: maxHeight,
      area: maxWidth * maxHeight,
      positions,
    };
  }

  private validateOperandsOnly(): void {
    if (this.tokens.length === 0) {
      return;
    }
    const seen = new Set<string>();
    for (const token of this.tokens) {
      if (isOperator(token)) continue;
      if (seen.has(token)) {
        throw new RangeError(`slicing expression repeats operand ${token}`);
      }
      seen.add(token);
    }
  }

  private assertNormalized(): void {
    for (let index = 1; index < this.tokens.length; index++) {
      const previous = this.tokens[index - 1];
      const current = this.tokens[index];
      if (isOperator(previous) && previous === current) {
        throw new RangeError(
          "slicing expression is not normalized (consecutive identical operators)",
        );
      }
    }
  }

  /** O(n): validates postfix structure, normalization, operand uniqueness, and module ids. */
  validate(modules?: readonly FloorplanModuleInput[]): true | string {
    try {
      for (let index = 0; index < this.tokens.length; index++) {
        checkTokenType(this.tokens[index], `tokens[${index}]`);
      }
      assertValidPostfix(this.tokens);
      this.assertNormalized();
      this.validateOperandsOnly();
      let moduleList = modules;
      if (moduleList === undefined && this.storedModules !== undefined) {
        moduleList = this.storedModules;
      }
      if (moduleList !== undefined) {
        const ids = moduleList.map((module) => module.id);
        if (this.tokens.length === 0) {
          if (ids.length !== 0) {
            return "empty slicing expression has non-empty modules";
          }
        } else {
          assertPermutationOfModules(
            this.tokens.filter((token) => !isOperator(token)),
            ids,
            "slicing expression",
          );
        }
      }
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    return true;
  }

  /** O(n): plain JSON-friendly state. */
  toJSON(): { tokens: string[] } {
    return { tokens: [...this.tokens] };
  }

  /** O(n): serialized Polish expression. */
  serialize(): string {
    return serializeRecord("PolishExpression", this.toJSON());
  }

  /** O(n): restores a Polish expression from serialization. */
  static deserialize(
    json: unknown,
    modules?: readonly FloorplanModuleInput[],
    options: SlicingInitOptions = {},
  ): PolishExpression {
    const record = parseSerialized(json, "PolishExpression");
    const raw = readArray(record, "tokens");
    const tokens: string[] = [];
    for (let index = 0; index < raw.length; index++) {
      const token = raw[index];
      if (typeof token !== "string" || token.length === 0) {
        throw new TypeError(`tokens[${index}] must be a non-empty string`);
      }
      tokens.push(token);
    }
    return new PolishExpression(tokens, modules, options);
  }

  /** O(n): rebuilds a Polish expression from a plain state object. */
  static fromJSON(
    state: { tokens: readonly string[] },
    modules?: readonly FloorplanModuleInput[],
    options: SlicingInitOptions = {},
  ): PolishExpression {
    if (
      state === null ||
      typeof state !== "object" ||
      !Array.isArray(state.tokens)
    ) {
      throw new TypeError("slicing expression state must have a tokens array");
    }
    return new PolishExpression(state.tokens, modules, options);
  }
}

/** Alias matching the representation name in the A5 write-up. */
export { PolishExpression as SlicingFloorplan };
