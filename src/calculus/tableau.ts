import {
  parseSerialized,
  readNumber,
  readOptionalInteger,
  readString,
  serializeRecord,
} from "../core/index.ts";
import {
  assertFiniteNumber,
  assertNonNegativeFinite,
  assertOptionsObject,
  assertPositiveFinite,
  assertPositiveInteger,
  isArrayLike,
  readOptionalBoolean,
  readSerializedNumbers,
} from "./support.ts";

export interface ButcherTableauOptions {
  /** Stage abscissae `c_i`. Derived from the row sums of `a` when omitted. */
  c?: ArrayLike<number>;
  /** Stage coefficient matrix `a_ij` as rows or a row-major flat array. */
  a: ArrayLike<number> | readonly (ArrayLike<number> | number)[];
  /** Alias for `a`. */
  A?: ArrayLike<number> | readonly (ArrayLike<number> | number)[];
  /** Alias for `a`. */
  matrix?: ArrayLike<number> | readonly (ArrayLike<number> | number)[];
  /** Main method weights `b_i`. */
  b: ArrayLike<number>;
  /** Embedded lower-order weights `bHat_i`. */
  bHat?: ArrayLike<number>;
  /** Alias for `bHat`. */
  bhat?: ArrayLike<number>;
  /** Alias for `bHat`. */
  b_hat?: ArrayLike<number>;
  /** Alias for `bHat`. */
  embedded?: ArrayLike<number>;
  /** Alias for `bHat`. */
  errorCoefficients?: ArrayLike<number>;
  /** Human-readable method name. */
  name?: string;
  /** Method order; default inferred from `bHat` presence (`1` or `2`). */
  order?: number;
  /** Alias for `order`. */
  p?: number;
  /** Embedded method order; default `order - 1` when `bHat` is present. */
  embeddedOrder?: number;
  /** Alias for `embeddedOrder`. */
  q?: number;
  /** Explicit method flag; inferred from the matrix when omitted. */
  explicit?: boolean;
  /** Implicit method flag; inverse of `explicit`. */
  implicit?: boolean;
  /** Optional dense-output extension identifier, e.g. `"dormand-prince"`. */
  denseOutput?: string;
}

export interface ResolvedTableauFields {
  name: string;
  order: number;
  embeddedOrder: number | undefined;
  explicit: boolean;
  c: Float64Array;
  a: Float64Array[];
  b: Float64Array;
  bHat: Float64Array | undefined;
  denseOutput: string | undefined;
}

function flattenMatrix(
  value: unknown,
  stages: number,
  name: string,
): Float64Array[] {
  if (!isArrayLike(value)) {
    throw new TypeError(`${name} must be an array of rows or a flat matrix`);
  }
  const array = value as unknown as ArrayLike<unknown>;
  const length = array.length;
  const first = length > 0 ? array[0] : undefined;
  if (isArrayLike(first)) {
    if (length !== stages) {
      throw new RangeError(`${name} must have ${stages} rows`);
    }
    const rows: Float64Array[] = [];
    for (let row = 0; row < stages; row++) {
      const rawRow = array[row] as ArrayLike<number>;
      if (!isArrayLike(rawRow) || rawRow.length !== stages) {
        throw new RangeError(`${name}[${row}] must have length ${stages}`);
      }
      const parsed = new Float64Array(stages);
      for (let column = 0; column < stages; column++) {
        parsed[column] = assertFiniteNumber(
          rawRow[column],
          `${name}[${row}][${column}]`,
        );
      }
      rows.push(parsed);
    }
    return rows;
  }
  if (length !== stages * stages) {
    throw new RangeError(
      `${name} must contain ${stages * stages} entries (or ${stages} rows)`,
    );
  }
  const rows: Float64Array[] = [];
  for (let row = 0; row < stages; row++) {
    const parsed = new Float64Array(stages);
    for (let column = 0; column < stages; column++) {
      parsed[column] = assertFiniteNumber(
        (array as ArrayLike<number>)[row * stages + column],
        `${name}[${row * stages + column}]`,
      );
    }
    rows.push(parsed);
  }
  return rows;
}

function optionalIntegerValue(value: unknown, name: string): number | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function vectorFrom(value: unknown, length: number, name: string): Float64Array {
  if (!isArrayLike(value)) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  if (value.length !== length) {
    throw new RangeError(`${name} must have length ${length}`);
  }
  const parsed = new Float64Array(length);
  for (let index = 0; index < length; index++) {
    parsed[index] = assertFiniteNumber(value[index], `${name}[${index}]`);
  }
  return parsed;
}

function strictlyLowerTriangular(a: Float64Array[]): boolean {
  for (let row = 0; row < a.length; row++) {
    for (let column = row; column < a.length; column++) {
      if ((a[row] as Float64Array)[column] !== 0) {
        return false;
      }
    }
  }
  return true;
}

interface RootedTree {
  readonly order: number;
  readonly key: string;
  readonly children: readonly RootedTree[];
  gamma: number;
}

let treeCache: readonly RootedTree[] | null = null;

function buildRootedTrees(maxOrder: number): readonly RootedTree[] {
  if (treeCache !== null && maxOrder <= 5) {
    return treeCache.filter((tree) => tree.order <= maxOrder);
  }
  const byOrder: RootedTree[][] = [[], []];
  const leaf: RootedTree = {
    order: 1,
    key: "()",
    children: [],
    gamma: 1,
  };
  byOrder[1] = [leaf];
  for (let order = 2; order <= maxOrder; order++) {
    const target = order - 1;
    const pool: RootedTree[] = [];
    for (let childOrder = 1; childOrder < order; childOrder++) {
      pool.push(...(byOrder[childOrder] ?? []));
    }
    pool.sort((left, right) =>
      left.order !== right.order
        ? left.order - right.order
        : left.key.localeCompare(right.key),
    );
    const seen = new Set<string>();
    const trees: RootedTree[] = [];
    const choose = (
      start: number,
      remaining: number,
      chosen: RootedTree[],
    ): void => {
      if (remaining === 0) {
        const sorted = [...chosen].sort((left, right) =>
          left.key.localeCompare(right.key),
        );
        const key = `(${sorted.map((child) => child.key).join(",")})`;
        if (seen.has(key)) {
          return;
        }
        seen.add(key);
        let radius = order;
        for (const child of sorted) {
          radius *= child.gamma;
        }
        trees.push({
          order,
          key,
          children: sorted,
          gamma: radius,
        });
        return;
      }
      for (let index = start; index < pool.length; index++) {
        const candidate = pool[index] as RootedTree;
        if (candidate.order > remaining) {
          continue;
        }
        chosen.push(candidate);
        choose(index, remaining - candidate.order, chosen);
        chosen.pop();
      }
    };
    choose(0, target, []);
    trees.sort((left, right) => left.key.localeCompare(right.key));
    byOrder[order] = trees;
  }
  const all: RootedTree[] = [];
  for (let order = 1; order <= maxOrder; order++) {
    all.push(...(byOrder[order] ?? []));
  }
  treeCache = all;
  return all.filter((tree) => tree.order <= maxOrder);
}

function applyMatrix(
  delta: Float64Array[],
  vector: Float64Array,
): Float64Array {
  const stages = delta.length;
  const result = new Float64Array(stages);
  for (let row = 0; row < stages; row++) {
    const matrixRow = delta[row] as Float64Array;
    let sum = 0;
    for (let column = 0; column < stages; column++) {
      sum += (matrixRow[column] as number) * (vector[column] as number);
    }
    result[row] = sum;
  }
  return result;
}

function stageVectorForTree(
  tree: RootedTree,
  delta: Float64Array[],
  cache: Map<string, Float64Array>,
): Float64Array {
  const cached = cache.get(tree.key);
  if (cached !== undefined) {
    return cached;
  }
  const stages = delta.length;
  let vector: Float64Array;
  if (tree.children.length === 0) {
    vector = new Float64Array(stages);
    vector.fill(1);
  } else {
    vector = new Float64Array(stages);
    vector.fill(1);
    for (const child of tree.children) {
      const childVector = stageVectorForTree(child, delta, cache);
      const applied = applyMatrix(delta, childVector);
      for (let stage = 0; stage < stages; stage++) {
        vector[stage] =
          (vector[stage] as number) * (applied[stage] as number);
      }
    }
  }
  cache.set(tree.key, vector);
  return vector;
}

function firstOrderFailure(
  weights: Float64Array,
  order: number,
  delta: Float64Array[],
  label: string,
): string | null {
  if (order <= 0) {
    return null;
  }
  const maxOrder = Math.min(order, 5);
  const trees = buildRootedTrees(maxOrder);
  const cache = new Map<string, Float64Array>();
  for (const tree of trees) {
    const vector = stageVectorForTree(tree, delta, cache);
    let weight = 0;
    for (let stage = 0; stage < weights.length; stage++) {
      weight += (weights[stage] as number) * (vector[stage] as number);
    }
    const expected = 1 / tree.gamma;
    const tolerance = 1e-9 * Math.max(1, Math.abs(expected));
    if (Math.abs(weight - expected) > tolerance) {
      return `${label} fails the order-${tree.order} condition for tree ${tree.key}`;
    }
  }
  return null;
}

function resolveTableauFields(input: unknown): ResolvedTableauFields {
  let raw: Record<string, unknown>;
  let positionalC: unknown;
  if (isArrayLike(input) && !isArrayLike((input as unknown[])[0])) {
    throw new TypeError("ButcherTableau requires an options object or (c, a, b)");
  } else {
    raw = assertOptionsObject(input, "options");
    positionalC = raw.c;
  }
  const bRaw = raw.b;
  if (!isArrayLike(bRaw)) {
    throw new TypeError("ButcherTableau requires weights b");
  }
  const stages = bRaw.length;
  if (!Number.isInteger(stages) || stages <= 0) {
    throw new RangeError("ButcherTableau must have at least one stage");
  }
  const aRaw = raw.a ?? raw.A ?? raw.matrix;
  const delta = flattenMatrix(aRaw, stages, "a");
  const b = vectorFrom(bRaw, stages, "b");
  let c: Float64Array;
  if (positionalC === undefined) {
    c = new Float64Array(stages);
    for (let row = 0; row < stages; row++) {
      let sum = 0;
      for (let column = 0; column < stages; column++) {
        sum += (delta[row] as Float64Array)[column] as number;
      }
      c[row] = sum;
    }
  } else {
    c = vectorFrom(positionalC, stages, "c");
  }
  const bHatRaw = raw.bHat ?? raw.bhat ?? raw.b_hat ?? raw.embedded ?? raw.errorCoefficients;
  const bHat =
    bHatRaw === undefined
      ? undefined
      : vectorFrom(bHatRaw, stages, "bHat");
  const order = optionalIntegerValue(raw.order ?? raw.p, "order") ?? (bHat ? 2 : 1);
  if (order <= 0) {
    throw new RangeError("order must be positive");
  }
  let embeddedOrder: number | undefined;
  if (bHat !== undefined) {
    const resolved = optionalIntegerValue(
      raw.embeddedOrder ?? raw.q,
      "embeddedOrder",
    );
    embeddedOrder = resolved ?? Math.max(1, order - 1);
    if (embeddedOrder <= 0) {
      throw new RangeError("embeddedOrder must be positive");
    }
  } else if (raw.embeddedOrder !== undefined || raw.q !== undefined) {
    throw new RangeError("embeddedOrder requires embedded weights bHat");
  }
  const inferredExplicit = strictlyLowerTriangular(delta);
  let explicit = inferredExplicit;
  if (raw.explicit !== undefined) {
    explicit = readOptionalBoolean(raw.explicit, "explicit", inferredExplicit);
  }
  if (raw.implicit !== undefined) {
    const implicit = readOptionalBoolean(raw.implicit, "implicit", !explicit);
    if (raw.explicit !== undefined && explicit === implicit) {
      throw new RangeError("explicit and implicit flags contradict each other");
    }
    explicit = !implicit;
  }
  let name = "custom";
  if (raw.name !== undefined) {
    if (typeof raw.name !== "string" || raw.name.length === 0) {
      throw new TypeError("name must be a non-empty string");
    }
    name = raw.name;
  }
  let denseOutput: string | undefined;
  if (raw.denseOutput !== undefined && raw.denseOutput !== false && raw.denseOutput !== null) {
    if (typeof raw.denseOutput !== "string" || raw.denseOutput.length === 0) {
      throw new TypeError("denseOutput must be a non-empty string");
    }
    denseOutput = raw.denseOutput;
  }
  return {
    name,
    order,
    embeddedOrder,
    explicit,
    c,
    a: delta,
    b,
    bHat,
    denseOutput,
  };
}

function validateTableauFields(fields: ResolvedTableauFields): true | string {
  const stages = fields.b.length;
  if (fields.c.length !== stages) {
    return "c must have the same length as b";
  }
  if (fields.a.length !== stages) {
    return "a must have one row per stage";
  }
  for (let row = 0; row < stages; row++) {
    const aRow = fields.a[row] as Float64Array;
    if (aRow.length !== stages) {
      return `a[${row}] must have length ${stages}`;
    }
    for (let column = 0; column < stages; column++) {
      if (!Number.isFinite(aRow[column])) {
        return `a[${row}][${column}] must be finite`;
      }
    }
  }
  for (let index = 0; index < stages; index++) {
    if (!Number.isFinite(fields.c[index])) {
      return `c[${index}] must be finite`;
    }
    if (!Number.isFinite(fields.b[index])) {
      return `b[${index}] must be finite`;
    }
    let rowSum = 0;
    for (let column = 0; column < stages; column++) {
      rowSum += (fields.a[index] as Float64Array)[column] as number;
    }
    const tolerance = 1e-9 * Math.max(1, Math.abs(fields.c[index] as number), Math.abs(rowSum));
    if (Math.abs(rowSum - (fields.c[index] as number)) > tolerance) {
      return `row ${index} of a sums to ${rowSum}, not c[${index}]`;
    }
  }
  const lower = strictlyLowerTriangular(fields.a);
  if (fields.explicit && !lower) {
    return "explicit tableau must have a strictly lower-triangular matrix";
  }
  if (!fields.explicit && lower) {
    return "implicit tableau must contain a non-zero diagonal or upper-triangular entry";
  }
  if (!Number.isInteger(fields.order) || fields.order <= 0) {
    return "order must be a positive integer";
  }
  if (
    fields.embeddedOrder !== undefined &&
    (!Number.isInteger(fields.embeddedOrder) || fields.embeddedOrder <= 0)
  ) {
    return "embeddedOrder must be a positive integer";
  }
  if (fields.bHat !== undefined) {
    if (fields.bHat.length !== stages) {
      return "bHat must have the same length as b";
    }
    for (let index = 0; index < stages; index++) {
      if (!Number.isFinite(fields.bHat[index])) {
        return `bHat[${index}] must be finite`;
      }
    }
  } else if (fields.embeddedOrder !== undefined) {
    return "embeddedOrder requires embedded weights bHat";
  }
  const mainFailure = firstOrderFailure(
    fields.b,
    fields.order,
    fields.a,
    "b",
  );
  if (mainFailure !== null) {
    return mainFailure;
  }
  if (fields.bHat !== undefined && fields.embeddedOrder !== undefined) {
    const embeddedFailure = firstOrderFailure(
      fields.bHat,
      fields.embeddedOrder,
      fields.a,
      "bHat",
    );
    if (embeddedFailure !== null) {
      return embeddedFailure;
    }
  }
  return true;
}

/**
 * Reusable Runge–Kutta method description: stage times `c`, coefficient
 * matrix `a`, main weights `b`, optional embedded weights `bHat`, and method
 * order metadata. All array accessors return copies.
 */
export class ButcherTableau {
  private readonly _fields: ResolvedTableauFields;

  constructor(options: ButcherTableauOptions);
  constructor(
    c: ArrayLike<number> | undefined,
    a: ArrayLike<number> | readonly (ArrayLike<number> | number)[],
    b: ArrayLike<number>,
    bHat?: ArrayLike<number>,
    options?: Partial<ButcherTableauOptions>,
  );
  constructor(
    first: unknown,
    a?: unknown,
    b?: unknown,
    bHat?: unknown,
    options?: unknown,
  ) {
    let input: unknown;
    if (typeof first === "function") {
      throw new TypeError("ButcherTableau input must be data, not a callback");
    }
    if (first !== null && typeof first === "object" && !isArrayLike(first)) {
      input = first;
    } else if (a === undefined) {
      input = first;
    } else {
      const extra = assertOptionsObject(options ?? {});
      input = {
        ...extra,
        c: first,
        a,
        b,
        ...(bHat !== undefined ? { bHat } : {}),
      };
    }
    this._fields = resolveTableauFields(input);
  }

  get name(): string {
    return this._fields.name;
  }

  get stages(): number {
    return this._fields.b.length;
  }

  get s(): number {
    return this._fields.b.length;
  }

  get stageCount(): number {
    return this._fields.b.length;
  }

  get order(): number {
    return this._fields.order;
  }

  get p(): number {
    return this._fields.order;
  }

  get embeddedOrder(): number | undefined {
    return this._fields.embeddedOrder;
  }

  get explicit(): boolean {
    return this._fields.explicit;
  }

  get implicit(): boolean {
    return !this._fields.explicit;
  }

  get embedded(): boolean {
    return this._fields.bHat !== undefined;
  }

  get hasErrorEstimate(): boolean {
    return this._fields.bHat !== undefined;
  }

  get denseOutput(): string | undefined {
    return this._fields.denseOutput;
  }

  get c(): Float64Array {
    return this._fields.c.slice();
  }

  get a(): readonly Float64Array[] {
    return this._fields.a.map((row) => row.slice());
  }

  get A(): readonly Float64Array[] {
    return this._fields.a.map((row) => row.slice());
  }

  get matrix(): Float64Array {
    const stages = this.stages;
    const flat = new Float64Array(stages * stages);
    for (let row = 0; row < stages; row++) {
      flat.set(this._fields.a[row] as Float64Array, row * stages);
    }
    return flat;
  }

  get b(): Float64Array {
    return this._fields.b.slice();
  }

  get weights(): Float64Array {
    return this._fields.b.slice();
  }

  get bHat(): Float64Array | undefined {
    return this._fields.bHat === undefined
      ? undefined
      : this._fields.bHat.slice();
  }

  get errorCoefficients(): Float64Array | undefined {
    if (this._fields.bHat === undefined) {
      return undefined;
    }
    const error = new Float64Array(this.stages);
    for (let index = 0; index < this.stages; index++) {
      error[index] =
        (this._fields.b[index] as number) -
        (this._fields.bHat[index] as number);
    }
    return error;
  }

  get e(): Float64Array | undefined {
    return this.errorCoefficients;
  }

  get error(): Float64Array | undefined {
    return this.errorCoefficients;
  }

  get embeddedWeights(): Float64Array | undefined {
    return this.bHat;
  }

  /** Internal read-only row access without copying. */
  row(index: number): Float64Array {
    if (!Number.isInteger(index) || index < 0 || index >= this.stages) {
      throw new RangeError("stage index out of range");
    }
    return this._fields.a[index] as Float64Array;
  }

  /** Internal read-only arrays used by the solver. */
  internalFields(): ResolvedTableauFields {
    return this._fields;
  }

  clone(): ButcherTableau {
    return ButcherTableau.deserialize(this.serialize());
  }

  validate(): true | string {
    return validateTableauFields(this._fields);
  }

  serialize(): string {
    const fields = this._fields;
    const payload: Record<string, unknown> = {
      name: fields.name,
      order: fields.order,
      explicit: fields.explicit,
      c: Array.from(fields.c),
      a: fields.a.map((row) => Array.from(row)),
      b: Array.from(fields.b),
    };
    if (fields.embeddedOrder !== undefined) {
      payload.embeddedOrder = fields.embeddedOrder;
    }
    if (fields.bHat !== undefined) {
      payload.bHat = Array.from(fields.bHat);
    }
    if (fields.denseOutput !== undefined) {
      payload.denseOutput = fields.denseOutput;
    }
    return serializeRecord("ButcherTableau", payload);
  }

  static deserialize(json: unknown): ButcherTableau {
    const record = parseSerialized(json, "ButcherTableau");
    const options: ButcherTableauOptions = {
      name: readString(record, "name"),
      order: readNumber(record, "order"),
      explicit: readOptionalBoolean(record.explicit, "explicit", true),
      c: readSerializedNumbers(record.c, "c"),
      a: readArrayOfRows(record.a),
      b: readSerializedNumbers(record.b, "b"),
    };
    if (record.embeddedOrder !== undefined) {
      options.embeddedOrder = readOptionalInteger(
        record,
        "embeddedOrder",
      );
    }
    if (record.bHat !== undefined) {
      options.bHat = readSerializedNumbers(record.bHat, "bHat");
    }
    if (record.denseOutput !== undefined) {
      options.denseOutput = readString(record, "denseOutput");
    }
    const tableau = new ButcherTableau(options);
    const validation = tableau.validate();
    if (validation !== true) {
      throw new TypeError(`invalid serialized ButcherTableau: ${validation}`);
    }
    return tableau;
  }

  static forwardEuler(): ButcherTableau {
    return forwardEulerTableau();
  }

  static euler(): ButcherTableau {
    return forwardEulerTableau();
  }

  static heun(): ButcherTableau {
    return heunTableau();
  }

  static midpoint(): ButcherTableau {
    return midpointTableau();
  }

  static rk4(): ButcherTableau {
    return rk4Tableau();
  }

  static classicalRK4(): ButcherTableau {
    return rk4Tableau();
  }

  static bogackiShampine(): ButcherTableau {
    return bogackiShampineTableau();
  }

  static bs23(): ButcherTableau {
    return bogackiShampineTableau();
  }

  static dormandPrince(): ButcherTableau {
    return dormandPrinceTableau();
  }

  static dopri5(): ButcherTableau {
    return dormandPrinceTableau();
  }

  static cashKarp(): ButcherTableau {
    return cashKarpTableau();
  }

  static fehlberg(): ButcherTableau {
    return fehlbergTableau();
  }

  static implicitEuler(): ButcherTableau {
    return implicitEulerTableau();
  }

  static implicitMidpoint(): ButcherTableau {
    return implicitMidpointTableau();
  }

  static trapezoidal(): ButcherTableau {
    return trapezoidalTableau();
  }

  static fromName(name: string): ButcherTableau {
    const tableau = tableauByName(name);
    if (tableau === null) {
      throw new TypeError(`unknown Butcher tableau method: ${String(name)}`);
    }
    return tableau;
  }

  static byName(name: string): ButcherTableau {
    return ButcherTableau.fromName(name);
  }
}

function readArrayOfRows(value: unknown): Float64Array[] {
  if (!Array.isArray(value)) {
    throw new TypeError("a must be an array of rows");
  }
  return value.map((row, index) => readSerializedNumbers(row, `a[${index}]`));
}

export function forwardEulerTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "forward-euler",
    order: 1,
    explicit: true,
    c: [0],
    a: [[0]],
    b: [1],
  });
}

export function eulerTableau(): ButcherTableau {
  return forwardEulerTableau();
}

export function heunTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "heun",
    order: 2,
    explicit: true,
    c: [0, 1],
    a: [
      [0, 0],
      [1, 0],
    ],
    b: [0.5, 0.5],
  });
}

export function midpointTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "midpoint",
    order: 2,
    explicit: true,
    c: [0, 0.5],
    a: [
      [0, 0],
      [0.5, 0],
    ],
    b: [0, 1],
  });
}

export function rk4Tableau(): ButcherTableau {
  return new ButcherTableau({
    name: "rk4",
    order: 4,
    explicit: true,
    c: [0, 0.5, 0.5, 1],
    a: [
      [0, 0, 0, 0],
      [0.5, 0, 0, 0],
      [0, 0.5, 0, 0],
      [0, 0, 1, 0],
    ],
    b: [1 / 6, 1 / 3, 1 / 3, 1 / 6],
  });
}

export function classicalRK4Tableau(): ButcherTableau {
  return rk4Tableau();
}

export function bogackiShampineTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "bogacki-shampine-3(2)",
    order: 3,
    embeddedOrder: 2,
    explicit: true,
    c: [0, 0.5, 0.75, 1],
    a: [
      [0, 0, 0, 0],
      [0.5, 0, 0, 0],
      [0, 0.75, 0, 0],
      [2 / 9, 1 / 3, 4 / 9, 0],
    ],
    b: [2 / 9, 1 / 3, 4 / 9, 0],
    bHat: [7 / 24, 1 / 4, 1 / 3, 1 / 8],
  });
}

export const bs23Tableau = bogackiShampineTableau;
export const bogackiShampine32Tableau = bogackiShampineTableau;

export function dormandPrinceTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "dormand-prince-5(4)",
    order: 5,
    embeddedOrder: 4,
    explicit: true,
    denseOutput: "dormand-prince",
    c: [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1],
    a: [
      [0, 0, 0, 0, 0, 0, 0],
      [1 / 5, 0, 0, 0, 0, 0, 0],
      [3 / 40, 9 / 40, 0, 0, 0, 0, 0],
      [44 / 45, -56 / 15, 32 / 9, 0, 0, 0, 0],
      [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0, 0],
      [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0, 0],
      [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0],
    ],
    b: [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0],
    bHat: [
      5179 / 57600,
      0,
      7571 / 16695,
      393 / 640,
      -92097 / 339200,
      187 / 2100,
      1 / 40,
    ],
  });
}

export const dopri5Tableau = dormandPrinceTableau;
export const dormandPrince54Tableau = dormandPrinceTableau;

export function cashKarpTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "cash-karp-5(4)",
    order: 5,
    embeddedOrder: 4,
    explicit: true,
    c: [0, 1 / 5, 3 / 10, 3 / 5, 1, 7 / 8],
    a: [
      [0, 0, 0, 0, 0, 0],
      [1 / 5, 0, 0, 0, 0, 0],
      [3 / 40, 9 / 40, 0, 0, 0, 0],
      [3 / 10, -9 / 10, 6 / 5, 0, 0, 0],
      [-11 / 54, 5 / 2, -70 / 27, 35 / 27, 0, 0],
      [
        1631 / 55296,
        175 / 512,
        575 / 13824,
        44275 / 110592,
        253 / 4096,
        0,
      ],
    ],
    b: [37 / 378, 0, 250 / 621, 125 / 594, 0, 512 / 1771],
    bHat: [
      2825 / 27648,
      0,
      18575 / 48384,
      13525 / 55296,
      277 / 14336,
      1 / 4,
    ],
  });
}

export function fehlbergTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "fehlberg-5(4)",
    order: 5,
    embeddedOrder: 4,
    explicit: true,
    c: [0, 1 / 4, 3 / 8, 12 / 13, 1, 1 / 2],
    a: [
      [0, 0, 0, 0, 0, 0],
      [1 / 4, 0, 0, 0, 0, 0],
      [3 / 32, 9 / 32, 0, 0, 0, 0],
      [1932 / 2197, -7200 / 2197, 7296 / 2197, 0, 0, 0],
      [439 / 216, -8, 3680 / 513, -845 / 4104, 0, 0],
      [-8 / 27, 2, -3544 / 2565, 1859 / 4104, -11 / 40, 0],
    ],
    b: [
      16 / 135,
      0,
      6656 / 12825,
      28561 / 56430,
      -9 / 50,
      2 / 55,
    ],
    bHat: [25 / 216, 0, 1408 / 2565, 2197 / 4104, -1 / 5, 0],
  });
}

export const rkf45Tableau = fehlbergTableau;

export function implicitEulerTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "implicit-euler",
    order: 1,
    explicit: false,
    c: [1],
    a: [[1]],
    b: [1],
  });
}

export function implicitMidpointTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "implicit-midpoint",
    order: 2,
    explicit: false,
    c: [0.5],
    a: [[0.5]],
    b: [1],
  });
}

export function trapezoidalTableau(): ButcherTableau {
  return new ButcherTableau({
    name: "trapezoidal",
    order: 2,
    explicit: false,
    c: [0, 1],
    a: [
      [0, 0],
      [0.5, 0.5],
    ],
    b: [0.5, 0.5],
  });
}

export const lobattoIIIATableau = trapezoidalTableau;
export const implicitTrapezoidalTableau = trapezoidalTableau;

function normalizeMethodName(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "");
}

export function tableauByName(name: unknown): ButcherTableau | null {
  if (typeof name !== "string") {
    throw new TypeError("method name must be a string");
  }
  const key = normalizeMethodName(name);
  if (key === "forwardeuler" || key === "euler" || key === "eu") {
    return forwardEulerTableau();
  }
  if (key === "heun" || key === "improvedeuler" || key === "rk2" || key === "heun2") {
    return heunTableau();
  }
  if (key === "midpoint" || key === "midpoint2" || key === "rk2midpoint") {
    return midpointTableau();
  }
  if (key === "rk4" || key === "classicalrk4" || key === "rk4classic") {
    return rk4Tableau();
  }
  if (
    key === "bogackishampine" ||
    key === "bogackishampine32" ||
    key === "bs23" ||
    key === "bs32" ||
    key === "rk23"
  ) {
    return bogackiShampineTableau();
  }
  if (
    key === "dormandprince" ||
    key === "dormandprince54" ||
    key === "dopri5" ||
    key === "dopri54" ||
    key === "rk45" ||
    key === "rk54" ||
    key === "dp54" ||
    key === "dp5"
  ) {
    return dormandPrinceTableau();
  }
  if (key === "cashkarp" || key === "cashkarp54" || key === "ck54" || key === "ck45") {
    return cashKarpTableau();
  }
  if (key === "fehlberg" || key === "fehlberg54" || key === "rkf45" || key === "rkf54") {
    return fehlbergTableau();
  }
  if (key === "impliciteuler" || key === "backwardeuler") {
    return implicitEulerTableau();
  }
  if (key === "implicitmidpoint") {
    return implicitMidpointTableau();
  }
  if (
    key === "trapezoidal" ||
    key === "trapezoid" ||
    key === "lobattoiiia" ||
    key === "implicittrapezoidal" ||
    key === "cranknicolson"
  ) {
    return trapezoidalTableau();
  }
  return null;
}

export function butcherTableau(name: string): ButcherTableau {
  const tableau = tableauByName(name);
  if (tableau === null) {
    throw new TypeError(`unknown Runge-Kutta method: ${name}`);
  }
  return tableau;
}

export const namedTableau = butcherTableau;
export const tableauFor = butcherTableau;

export function resolveTableau(
  value: unknown,
  fallback?: ButcherTableau,
): ButcherTableau {
  if (value instanceof ButcherTableau) {
    return value;
  }
  if (typeof value === "string") {
    const found = tableauByName(value);
    if (found !== null) {
      return found;
    }
    throw new TypeError(`unknown Runge-Kutta method: ${value}`);
  }
  if (value === undefined && fallback !== undefined) {
    return fallback;
  }
  throw new TypeError("tableau must be a ButcherTableau or method name");
}

export const BUTCHER_TABLEAUX = {
  forwardEuler: "forward-euler",
  heun: "heun",
  midpoint: "midpoint",
  rk4: "rk4",
  bogackiShampine: "bogacki-shampine-3(2)",
  dormandPrince: "dormand-prince-5(4)",
  cashKarp: "cash-karp-5(4)",
  fehlberg: "fehlberg-5(4)",
  implicitEuler: "implicit-euler",
  implicitMidpoint: "implicit-midpoint",
  trapezoidal: "trapezoidal",
} as const;
