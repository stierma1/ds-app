import {
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../../core/index.ts";
import { UnionFind } from "../../sets/index.ts";
import { BinaryImage } from "./binary-image.ts";
import {
  normalizeBits,
  readBit,
  readConnectivity,
  requireDimensions,
  requireInteger,
} from "./helpers.ts";
import { LabelImage } from "./labels.ts";
import { RegionQuadtree } from "./region-quadtree.ts";
import type {
  Bit,
  ComponentOptions,
  ImageMoments,
  PixelBounds,
  Connectivity,
} from "./types.ts";

/** One canonical run: columns `[start, end)` all hold `value`. */
export interface Run {
  readonly start: number;
  readonly end: number;
  readonly value: Bit;
}

/** Accepted run input: an object with start/end/value or a `[start, end, value]` triple. */
export type RunInput =
  | { readonly start: number; readonly end: number; readonly value?: boolean | Bit }
  | readonly [number, number, boolean | Bit];

function parseRunWidth(
  raw: RunInput,
  width: number,
): { start: number; end: number; value: Bit } {
  let start: unknown;
  let end: unknown;
  let value: unknown;
  if (Array.isArray(raw)) {
    if (raw.length < 2 || raw.length > 3) {
      throw new TypeError("run tuple must be [start, end, value?]");
    }
    start = raw[0];
    end = raw[1];
    value = raw[2];
  } else if (raw !== null && typeof raw === "object") {
    const record = raw as {
      readonly start?: unknown;
      readonly end?: unknown;
      readonly value?: unknown;
    };
    start = record.start;
    end = record.end;
    value = record.value;
  } else {
    throw new TypeError("run must be an object or [start, end, value?]");
  }
  if (typeof start !== "number" || !Number.isInteger(start)) {
    throw new TypeError("run start must be an integer");
  }
  if (typeof end !== "number" || !Number.isInteger(end)) {
    throw new TypeError("run end must be an integer");
  }
  if (start < 0 || end > width || end <= start) {
    throw new RangeError("run must satisfy 0 <= start < end <= width");
  }
  return {
    start,
    end,
    value: value === undefined ? 1 : readBit(value, "run value"),
  };
}

function canonicalizeRow(width: number, inputs: Iterable<RunInput>): Run[] {
  const parsed: Array<{ start: number; end: number; value: Bit }> = [];
  for (const raw of inputs) {
    parsed.push(parseRunWidth(raw, width));
  }
  parsed.sort((a, b) => a.start - b.start);
  const out: Run[] = [];
  const append = (start: number, end: number, value: Bit): void => {
    if (start >= end) {
      return;
    }
    const last = out[out.length - 1];
    if (last !== undefined && last.value === value && last.end === start) {
      out[out.length - 1] = { start: last.start, end, value };
    } else {
      out.push({ start, end, value });
    }
  };
  let cursor = 0;
  for (const run of parsed) {
    if (run.start < cursor) {
      throw new RangeError("runs in a row must not overlap");
    }
    if (run.start > cursor) {
      append(cursor, run.start, 0);
    }
    append(run.start, run.end, run.value);
    cursor = run.end;
  }
  if (cursor < width) {
    append(cursor, width, 0);
  }
  return out;
}

function rowsFromBits(
  width: number,
  height: number,
  bits: Uint8Array,
): Run[][] {
  const rows: Run[][] = new Array<Run[]>(height);
  for (let y = 0; y < height; y++) {
    const runs: Run[] = [];
    const offset = y * width;
    let start = 0;
    let value = (bits[offset] as number) as Bit;
    for (let x = 1; x < width; x++) {
      const next = (bits[offset + x] as number) as Bit;
      if (next !== value) {
        runs.push({ start, end: x, value });
        start = x;
        value = next;
      }
    }
    runs.push({ start, end: width, value });
    rows[y] = runs;
  }
  return rows;
}

function applyBitOp(a: Bit, b: Bit, operation: "or" | "and" | "xor" | "diff"): Bit {
  switch (operation) {
    case "or":
      return (a | b) as Bit;
    case "and":
      return (a & b) as Bit;
    case "xor":
      return (a ^ b) as Bit;
    case "diff":
      return (a & (1 - b)) as Bit;
  }
}

function combineRows(
  width: number,
  a: readonly Run[],
  b: readonly Run[],
  operation: "or" | "and" | "xor" | "diff",
): Run[] {
  const out: Run[] = [];
  let aIndex = 0;
  let bIndex = 0;
  let position = 0;
  const push = (start: number, end: number, value: Bit): void => {
    if (start >= end) {
      return;
    }
    const last = out[out.length - 1];
    if (last !== undefined && last.value === value && last.end === start) {
      out[out.length - 1] = { start: last.start, end, value };
    } else {
      out.push({ start, end, value });
    }
  };
  while (position < width) {
    const aRun = a[aIndex] as Run;
    const bRun = b[bIndex] as Run;
    const end = Math.min(aRun.end, bRun.end);
    push(position, end, applyBitOp(aRun.value, bRun.value, operation));
    position = end;
    if (aRun.end === position) aIndex++;
    if (bRun.end === position) bIndex++;
  }
  return out;
}

function invertRow(runs: readonly Run[]): Run[] {
  const out: Run[] = [];
  for (const run of runs) {
    const value = (1 - run.value) as Bit;
    const last = out[out.length - 1];
    if (last !== undefined && last.value === value && last.end === run.start) {
      out[out.length - 1] = { start: last.start, end: run.end, value };
    } else {
      out.push({ start: run.start, end: run.end, value });
    }
  }
  return out;
}

function sumRange(start: number, endInclusive: number): number {
  const count = endInclusive - start + 1;
  return ((start + endInclusive) * count) / 2;
}

function sumSquaresRange(start: number, endInclusive: number): number {
  if (endInclusive < start) {
    return 0;
  }
  const prefix = (n: number): number => (n * (n + 1) * (2 * n + 1)) / 6;
  return prefix(endInclusive) - prefix(start - 1);
}

/**
 * Run-length encoded binary image: each row is a canonical list of alternating 0/1 runs covering
 * `[0, width)`. Row-boolean operations, translation, moments, and connected-component labeling
 * merge runs in time linear in the number of runs.
 */
export class RunLengthImage {
  readonly width: number;
  readonly height: number;
  private readonly rows: Run[][];
  private _runCount = 0;

  /** O(runs): validates and canonicalizes per-row runs; omitted rows are all background. */
  constructor(width: number, height: number, rows?: Iterable<Iterable<RunInput>>) {
    requireDimensions(width, height);
    const canonical: Run[][] = new Array<Run[]>(height);
    if (rows === undefined) {
      for (let y = 0; y < height; y++) {
        canonical[y] = [{ start: 0, end: width, value: 0 }];
      }
    } else {
      if (
        rows === null ||
        typeof rows !== "object" ||
        typeof (rows as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("rows must be an iterable of runs");
      }
      const inputRows = Array.from(rows);
      if (inputRows.length !== height) {
        throw new RangeError("row count must equal height");
      }
      for (let y = 0; y < height; y++) {
        const row = inputRows[y] as Iterable<RunInput>;
        if (
          row === null ||
          typeof row !== "object" ||
          typeof (row as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
            "function"
        ) {
          throw new TypeError("each row must be an iterable of runs");
        }
        canonical[y] = canonicalizeRow(width, row);
      }
    }
    this.width = width;
    this.height = height;
    this.rows = canonical;
    let total = 0;
    for (const row of canonical) {
      total += row.length;
    }
    this._runCount = total;
  }

  /** O(runs): builds from per-row run iterables. */
  static fromRuns(
    width: number,
    height: number,
    rows: Iterable<Iterable<RunInput>>,
  ): RunLengthImage {
    return new RunLengthImage(width, height, rows);
  }

  /** O(W·H): encodes a flat bit source into canonical runs. */
  static fromBits(bits: unknown, width: number, height: number): RunLengthImage {
    return new RunLengthImage(
      width,
      height,
      rowsFromBits(width, height, normalizeBits(bits, width, height)),
    );
  }

  /** O(W·H): encodes a dense binary image. */
  static fromBinaryImage(image: BinaryImage): RunLengthImage {
    if (!(image instanceof BinaryImage)) {
      throw new TypeError("image must be a BinaryImage");
    }
    return new RunLengthImage(
      image.width,
      image.height,
      rowsFromBits(image.width, image.height, image.toBits()),
    );
  }

  /** O(runs): restores a validated run-length image. */
  static deserialize(json: unknown): RunLengthImage {
    const record = parseSerialized(json, "RunLengthImage");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    requireDimensions(width, height);
    const rawRows = readArray(record, "rows");
    if (rawRows.length !== height) {
      throw new TypeError("row count must equal height");
    }
    const rows: RunInput[][] = rawRows.map((rawRow, y) => {
      if (!Array.isArray(rawRow)) {
        throw new TypeError(`rows[${y}] must be an array`);
      }
      return rawRow.map((entry, index) => {
        if (!Array.isArray(entry) || entry.length !== 3) {
          throw new TypeError(`rows[${y}][${index}] must be [start, end, value]`);
        }
        const [start, end, value] = entry;
        if (
          typeof start !== "number" ||
          typeof end !== "number" ||
          (value !== 0 && value !== 1)
        ) {
          throw new TypeError(`rows[${y}][${index}] must hold numbers and 0/1`);
        }
        return [start, end, value] as [number, number, Bit];
      });
    });
    const result = new RunLengthImage(width, height, rows);
    const validation = result.validate();
    if (validation !== true) {
      throw new TypeError(`Invalid RunLengthImage payload: ${validation}`);
    }
    return result;
  }

  /** O(1): total number of runs across all rows. */
  get runCount(): number {
    return this._runCount;
  }

  /** O(runs): copy of every row's runs. */
  toRuns(): Run[][] {
    return this.rows.map((row) => row.map((run) => ({ ...run })));
  }

  /** O(runs in row): copy of one row's runs. */
  rowRuns(y: number): Run[] {
    requireInteger(y, "y");
    if (y < 0 || y >= this.height) {
      throw new RangeError("row is outside the image");
    }
    return (this.rows[y] as Run[]).map((run) => ({ ...run }));
  }

  /** O(log runs in row): 0/1 value at `(x, y)`, or undefined outside the image. */
  get(x: number, y: number): Bit | undefined {
    requireInteger(x, "x");
    requireInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      return undefined;
    }
    const row = this.rows[y] as Run[];
    let low = 0;
    let high = row.length - 1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      const run = row[middle] as Run;
      if (x < run.start) {
        high = middle - 1;
      } else if (x >= run.end) {
        low = middle + 1;
      } else {
        return run.value;
      }
    }
    return undefined;
  }

  /** O(W·H): expands all runs to a flat 0/1 buffer. */
  toBits(): Uint8Array {
    const bits = new Uint8Array(this.width * this.height);
    for (let y = 0; y < this.height; y++) {
      const offset = y * this.width;
      for (const run of this.rows[y] as Run[]) {
        if (run.value === 1) {
          bits.fill(1, offset + run.start, offset + run.end);
        }
      }
    }
    return bits;
  }

  /** O(W·H): materializes a dense binary image. */
  toBinaryImage(): BinaryImage {
    return new BinaryImage(this.width, this.height, this.toBits());
  }

  /** O(W·H): canonical region quadtree for this run-length image. */
  toQuadtree(): RegionQuadtree {
    return RegionQuadtree.fromBinaryImage(this.toBinaryImage());
  }

  /** O(runs): true when two run-length images have identical dimensions and runs. */
  equals(other: RunLengthImage): boolean {
    if (
      !(other instanceof RunLengthImage) ||
      other.width !== this.width ||
      other.height !== this.height
    ) {
      return false;
    }
    for (let y = 0; y < this.height; y++) {
      const a = this.rows[y] as Run[];
      const b = other.rows[y] as Run[];
      if (a.length !== b.length) {
        return false;
      }
      for (let index = 0; index < a.length; index++) {
        const left = a[index] as Run;
        const right = b[index] as Run;
        if (
          left.start !== right.start ||
          left.end !== right.end ||
          left.value !== right.value
        ) {
          return false;
        }
      }
    }
    return true;
  }

  private requireSame(other: RunLengthImage): void {
    if (!(other instanceof RunLengthImage)) {
      throw new TypeError("operand must be a RunLengthImage");
    }
    if (other.width !== this.width || other.height !== this.height) {
      throw new RangeError("run-length images must have the same dimensions");
    }
  }

  private combine(
    other: RunLengthImage,
    operation: "or" | "and" | "xor" | "diff",
  ): RunLengthImage {
    this.requireSame(other);
    const rows: Run[][] = new Array<Run[]>(this.height);
    for (let y = 0; y < this.height; y++) {
      rows[y] = combineRows(
        this.width,
        this.rows[y] as Run[],
        (other.rows[y] as Run[]),
        operation,
      );
    }
    return new RunLengthImage(this.width, this.height, rows);
  }

  /** O(runs): row-wise OR. */
  or(other: RunLengthImage): RunLengthImage {
    return this.combine(other, "or");
  }

  /** Alias for {@link or}. */
  union(other: RunLengthImage): RunLengthImage {
    return this.or(other);
  }

  /** O(runs): row-wise AND. */
  and(other: RunLengthImage): RunLengthImage {
    return this.combine(other, "and");
  }

  /** Alias for {@link and}. */
  intersection(other: RunLengthImage): RunLengthImage {
    return this.and(other);
  }

  /** O(runs): row-wise XOR. */
  xor(other: RunLengthImage): RunLengthImage {
    return this.combine(other, "xor");
  }

  /** O(runs): row-wise difference `this AND NOT other`. */
  difference(other: RunLengthImage): RunLengthImage {
    return this.combine(other, "diff");
  }

  /** O(runs): bitwise complement. */
  not(): RunLengthImage {
    const rows = this.rows.map((row) => invertRow(row));
    return new RunLengthImage(this.width, this.height, rows);
  }

  /** Alias for {@link not}. */
  complement(): RunLengthImage {
    return this.not();
  }

  /** O(runs + height): shifts runs by `(dx, dy)`, clipping to the frame. */
  translate(dx: number, dy: number): RunLengthImage {
    requireInteger(dx, "dx");
    requireInteger(dy, "dy");
    const rows: RunInput[][] = new Array<RunInput[]>(this.height);
    for (let y = 0; y < this.height; y++) {
      const sourceY = y - dy;
      const row: RunInput[] = [];
      if (sourceY >= 0 && sourceY < this.height) {
        for (const run of this.rows[sourceY] as Run[]) {
          if (run.value !== 1) {
            continue;
          }
          const start = Math.max(0, run.start + dx);
          const end = Math.min(this.width, run.end + dx);
          if (start < end) {
            row.push([start, end, 1]);
          }
        }
      }
      rows[y] = row;
    }
    return new RunLengthImage(this.width, this.height, rows);
  }

  /** O(runs): foreground area, centroid, first/second moments, and bounds. */
  moments(): ImageMoments {
    let area = 0;
    let sumX = 0;
    let sumY = 0;
    let sumXX = 0;
    let sumYY = 0;
    let sumXY = 0;
    let minX = this.width;
    let minY = this.height;
    let maxX = -1;
    let maxY = -1;
    for (let y = 0; y < this.height; y++) {
      for (const run of this.rows[y] as Run[]) {
        if (run.value !== 1) {
          continue;
        }
        const length = run.end - run.start;
        const xSum = sumRange(run.start, run.end - 1);
        const xSquareSum = sumSquaresRange(run.start, run.end - 1);
        area += length;
        sumX += xSum;
        sumY += y * length;
        sumXX += xSquareSum;
        sumYY += y * y * length;
        sumXY += y * xSum;
        if (run.start < minX) minX = run.start;
        if (run.end - 1 > maxX) maxX = run.end - 1;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    const bounds: PixelBounds | null = area === 0
      ? null
      : { minX, minY, maxX, maxY };
    const centroid: readonly [number, number] | null = area === 0
      ? null
      : [sumX / area, sumY / area];
    return {
      area,
      sumX,
      sumY,
      sumXX,
      sumYY,
      sumXY,
      centroid,
      bounds,
    };
  }

  /**
   * O(runs + overlapping run pairs + W·H): connected-component labeling over foreground runs,
   * recording union-find equivalences for overlapping runs in adjacent rows.
   */
  connectedComponents(options?: ComponentOptions): LabelImage {
    const connectivity: Connectivity = readConnectivity(options?.connectivity, 4);
    interface LabeledRun {
      readonly start: number;
      readonly end: number;
      readonly label: number;
    }
    const labeledRows: LabeledRun[][] = new Array<LabeledRun[]>(this.height);
    const unionFind = new UnionFind<number>();
    let nextLabel = 0;
    for (let y = 0; y < this.height; y++) {
      const current: LabeledRun[] = [];
      const previous = y > 0 ? (labeledRows[y - 1] as LabeledRun[]) : [];
      let previousIndex = 0;
      for (const run of this.rows[y] as Run[]) {
        if (run.value !== 1) {
          continue;
        }
        nextLabel++;
        unionFind.makeSet(nextLabel);
        while (
          previousIndex < previous.length &&
          (previous[previousIndex] as LabeledRun).end < run.start
        ) {
          previousIndex++;
        }
        for (let index = previousIndex; index < previous.length; index++) {
          const other = previous[index] as LabeledRun;
          if (connectivity === 4) {
            if (other.start >= run.end) break;
            if (run.start < other.end) {
              unionFind.union(nextLabel, other.label);
            }
          } else {
            if (other.start > run.end) break;
            if (run.start <= other.end) {
              unionFind.union(nextLabel, other.label);
            }
          }
        }
        current.push({ start: run.start, end: run.end, label: nextLabel });
      }
      labeledRows[y] = current;
    }
    const final = new Int32Array(this.width * this.height);
    const rootToLabel = new Map<number, number>();
    let count = 0;
    for (let y = 0; y < this.height; y++) {
      const offset = y * this.width;
      for (const run of labeledRows[y] as LabeledRun[]) {
        const root = unionFind.find(run.label);
        let finalLabel = rootToLabel.get(root);
        if (finalLabel === undefined) {
          count++;
          finalLabel = count;
          rootToLabel.set(root, finalLabel);
        }
        final.fill(finalLabel, offset + run.start, offset + run.end);
      }
    }
    return new LabelImage(this.width, this.height, final);
  }

  /** O(runs): checks canonical row coverage, alternation, and the cached run count. */
  validate(): true | string {
    if (this.rows.length !== this.height) {
      return "row count does not match height";
    }
    let total = 0;
    for (let y = 0; y < this.height; y++) {
      const row = this.rows[y];
      if (!Array.isArray(row) || row.length === 0) {
        return "each row must have at least one run";
      }
      let cursor = 0;
      let previousValue: Bit | undefined;
      for (const run of row as Run[]) {
        if (
          !Number.isInteger(run.start) ||
          !Number.isInteger(run.end) ||
          run.value !== 0 && run.value !== 1
        ) {
          return "run has invalid fields";
        }
        if (run.start !== cursor || run.end <= run.start || run.end > this.width) {
          return "runs must cover [0, width) contiguously";
        }
        if (previousValue !== undefined && previousValue === run.value) {
          return "adjacent runs must have different values";
        }
        previousValue = run.value;
        cursor = run.end;
        total++;
      }
      if (cursor !== this.width) {
        return "row runs must end at width";
      }
    }
    if (total !== this._runCount) {
      return "run count does not match rows";
    }
    return true;
  }

  /** O(runs): serializes dimensions and `[start, end, value]` rows. */
  serialize(): string {
    return serializeRecord("RunLengthImage", {
      width: this.width,
      height: this.height,
      rows: this.rows.map((row) =>
        row.map((run) => [run.start, run.end, run.value])
      ),
    });
  }
}
