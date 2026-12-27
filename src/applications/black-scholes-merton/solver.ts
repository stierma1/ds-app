import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import {
  blackScholesMerton,
  impliedVolatility,
  normalizeBlackScholesInput,
} from "./pricing.ts";
import type {
  BlackScholesInput,
  BlackScholesSolverEntry,
  BlackScholesSolverOptions,
  ImpliedVolatilityOptions,
  ImpliedVolatilityResult,
  NormalizedBlackScholesInput,
  OptionGreeks,
  PortfolioGreeks,
} from "./types.ts";

interface PositionRecord {
  readonly id: string;
  readonly quantity: number;
  readonly input: NormalizedBlackScholesInput;
}

function assertId(id: unknown): asserts id is string {
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError("id must be a non-empty string");
  }
}

function assertQuantity(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("quantity must be a finite number");
  }
  return value;
}

function assertGreeksFinite(greeks: OptionGreeks): void {
  const finiteFields: readonly (keyof OptionGreeks)[] = [
    "price",
    "delta",
    "gamma",
    "theta",
    "vega",
    "rho",
    "vanna",
    "volga",
    "intrinsic",
    "timeValue",
    "forward",
    "discountFactor",
    "dividendDiscount",
  ];
  for (const field of finiteFields) {
    if (!Number.isFinite(greeks[field])) {
      throw new RangeError(`${field} must be finite`);
    }
  }
}

function serializeInput(input: NormalizedBlackScholesInput): Record<string, unknown> {
  return {
    spot: input.spot,
    strike: input.strike,
    rate: input.rate,
    volatility: input.volatility,
    time: input.time,
    dividendYield: input.dividendYield,
    type: input.type,
  };
}

function deserializeInput(value: unknown): NormalizedBlackScholesInput {
  const record = readObject(value, "input");
  return normalizeBlackScholesInput({
    spot: readNumber(record, "spot"),
    strike: readNumber(record, "strike"),
    rate: readNumber(record, "rate"),
    volatility: readNumber(record, "volatility"),
    time: readNumber(record, "time"),
    dividendYield:
      record.dividendYield === undefined
        ? 0
        : readNumber(record, "dividendYield"),
    type: readString(record, "type"),
  });
}

/**
 * Stateful A17 solver. Owns named option positions in a Part 8 `HashMap`,
 * computes BSM prices and Greeks on demand with the Part 39/40 numeric and
 * automatic-differentiation layers, and aggregates portfolio sensitivities.
 */
export class BlackScholesMertonSolver
  extends ContainerBase<BlackScholesSolverEntry>
{
  private readonly positions = new HashMap<string, PositionRecord>();

  constructor(options: BlackScholesSolverOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    if (options.capacity !== undefined) {
      this.positions.reserve(options.capacity);
    }
  }

  private readRecord(id: string): PositionRecord {
    assertId(id);
    const record = this.positions.get(id);
    if (record === undefined) {
      throw new RangeError(`unknown position ${id}`);
    }
    return record;
  }

  private snapshot(record: PositionRecord): BlackScholesSolverEntry {
    const greeks = blackScholesMerton(record.input);
    return {
      id: record.id,
      quantity: record.quantity,
      input: record.input,
      greeks,
    };
  }

  /** O(1) expected: adds a named position; duplicate ids throw RangeError. */
  addPosition(
    id: string,
    input: BlackScholesInput,
    quantity = 1,
  ): this {
    assertId(id);
    if (this.positions.has(id)) {
      throw new RangeError(`position ${id} already exists`);
    }
    const checkedQuantity = assertQuantity(quantity);
    const normalized = normalizeBlackScholesInput(input);
    assertGreeksFinite(blackScholesMerton(normalized));
    this.positions.set(id, {
      id,
      quantity: checkedQuantity,
      input: normalized,
    });
    this._size = this.positions.size;
    this.touch();
    return this;
  }

  /** O(1) expected: inserts or replaces a named position. */
  setPosition(
    id: string,
    input: BlackScholesInput,
    quantity = 1,
  ): this {
    assertId(id);
    const checkedQuantity = assertQuantity(quantity);
    const normalized = normalizeBlackScholesInput(input);
    assertGreeksFinite(blackScholesMerton(normalized));
    this.positions.set(id, {
      id,
      quantity: checkedQuantity,
      input: normalized,
    });
    this._size = this.positions.size;
    this.touch();
    return this;
  }

  /** Alias for {@link addPosition}. */
  add(id: string, input: BlackScholesInput, quantity = 1): this {
    return this.addPosition(id, input, quantity);
  }

  /** Alias for {@link setPosition}. */
  set(id: string, input: BlackScholesInput, quantity = 1): this {
    return this.setPosition(id, input, quantity);
  }

  /** O(1) expected: true when the id exists. */
  hasPosition(id: string): boolean {
    assertId(id);
    return this.positions.has(id);
  }

  /** Alias for {@link hasPosition}. */
  has(id: string): boolean {
    return this.hasPosition(id);
  }

  /** O(1) expected: removes a position. */
  removePosition(id: string): boolean {
    assertId(id);
    const removed = this.positions.delete(id);
    if (removed) {
      this._size = this.positions.size;
      this.touch();
    }
    return removed;
  }

  /** Alias for {@link removePosition}. */
  remove(id: string): boolean {
    return this.removePosition(id);
  }

  /** Alias for {@link removePosition}. */
  delete(id: string): boolean {
    return this.removePosition(id);
  }

  /** O(1): returns the stored normalized input for an id, or undefined. */
  input(id: string): NormalizedBlackScholesInput | undefined {
    assertId(id);
    return this.positions.get(id)?.input;
  }

  /** O(1): returns the stored quantity for an id, or undefined. */
  quantity(id: string): number | undefined {
    assertId(id);
    return this.positions.get(id)?.quantity;
  }

  /** Computes the Greeks of one position; unknown ids throw RangeError. */
  greeks(id: string): OptionGreeks {
    return blackScholesMerton(this.readRecord(id).input);
  }

  /** Alias for {@link greeks}. */
  valuation(id: string): OptionGreeks {
    return this.greeks(id);
  }

  /** Snapshot of one position with its current Greeks, or undefined. */
  position(id: string): BlackScholesSolverEntry | undefined {
    assertId(id);
    const record = this.positions.get(id);
    return record === undefined ? undefined : this.snapshot(record);
  }

  /** O(n log n): snapshots of every position sorted by id. */
  positionsSnapshot(): BlackScholesSolverEntry[] {
    return this.toArray();
  }

  /**
   * Aggregates quantity-weighted Greeks over the book. Short positions use a
   * negative quantity. Positions are summed in sorted id order for determinism.
   */
  portfolioGreeks(): PortfolioGreeks {
    let price = 0;
    let delta = 0;
    let gamma = 0;
    let theta = 0;
    let vega = 0;
    let rho = 0;
    let vanna = 0;
    let volga = 0;
    let positions = 0;
    for (const record of this.toArray()) {
      const value = blackScholesMerton(record.input);
      const weight = record.quantity;
      price += weight * value.price;
      delta += weight * value.delta;
      gamma += weight * value.gamma;
      theta += weight * value.theta;
      vega += weight * value.vega;
      rho += weight * value.rho;
      vanna += weight * value.vanna;
      volga += weight * value.volga;
      positions++;
    }
    return { price, delta, gamma, theta, vega, rho, vanna, volga, positions };
  }

  /** Alias for {@link portfolioGreeks}. */
  bookGreeks(): PortfolioGreeks {
    return this.portfolioGreeks();
  }

  /** Inverts the stored position's market price for implied volatility. */
  impliedVolatility(
    id: string,
    marketPrice: number,
    options?: ImpliedVolatilityOptions,
  ): ImpliedVolatilityResult {
    const record = this.readRecord(id);
    return impliedVolatility(marketPrice, record.input, options);
  }

  /** O(1): clears every position. */
  clear(): void {
    this.positions.clear();
    this._size = 0;
    this.touch();
  }

  /** O(n log n): snapshots sorted by id. */
  toArray(): BlackScholesSolverEntry[] {
    return this.positions
      .toArray()
      .map(([, record]) => record)
      .sort((left, right) => left.id.localeCompare(right.id))
      .map((record) => this.snapshot(record));
  }

  /** O(n log n): snapshot iterator that fails fast on mutation. */
  [Symbol.iterator](): IterableIterator<BlackScholesSolverEntry> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): checks the HashMap, stored parameters, and recomputed Greeks. */
  override validate(): true | string {
    const mapStatus = this.positions.validate();
    if (mapStatus !== true) {
      return `positions: ${mapStatus}`;
    }
    if (this.positions.size !== this._size) {
      return "size does not match the position table";
    }
    for (const [, record] of this.positions) {
      if (typeof record.id !== "string" || record.id.length === 0) {
        return "position id must be a non-empty string";
      }
      if (!Number.isFinite(record.quantity)) {
        return `position ${record.id} has a non-finite quantity`;
      }
      try {
        const normalized = normalizeBlackScholesInput(record.input);
        const greeks = blackScholesMerton(normalized);
        assertGreeksFinite(greeks);
      } catch (error) {
        return `position ${record.id}: ${(error as Error).message}`;
      }
    }
    return true;
  }

  override serialize(): string {
    const positions = this.toArray().map((entry) => ({
      id: entry.id,
      quantity: entry.quantity,
      input: serializeInput(entry.input),
    }));
    return serializeRecord("BlackScholesMertonSolver", { positions });
  }

  static deserialize(json: unknown): BlackScholesMertonSolver {
    const record = parseSerialized(json, "BlackScholesMertonSolver");
    const rawPositions = readArray(record, "positions");
    const solver = new BlackScholesMertonSolver();
    for (let index = 0; index < rawPositions.length; index++) {
      const raw = readObject(rawPositions[index], `positions[${index}]`);
      const id = readString(raw, "id");
      const quantity = readNumber(raw, "quantity");
      const input = deserializeInput(raw.input);
      solver.setPosition(id, input, quantity);
    }
    const status = solver.validate();
    if (status !== true) {
      throw new TypeError(status);
    }
    return solver;
  }
}

/** Aliases for {@link BlackScholesMertonSolver}. */
export {
  BlackScholesMertonSolver as BlackScholesSolver,
  BlackScholesMertonSolver as BlackScholesMerton,
  BlackScholesMertonSolver as OptionPricingSolver,
};
