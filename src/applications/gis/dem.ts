import {
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readNumber,
  serializeRecord,
} from "../../core/index.ts";
import { mortonCode } from "../../quadtrees/index.ts";
import {
  readBounds2D,
  readPoint2D,
  toleranceFor,
} from "./geometry.ts";
import { linkContourSegments } from "./terrain.ts";
import type {
  Bounds2D,
  ContourLine,
  ContourOptions,
  DemOptions,
  DemPatch,
  Point2D,
} from "./types.ts";

function nextPowerOfTwo(value: number): number {
  let result = 1;
  while (result < value) {
    result *= 2;
  }
  return result;
}

function patchCells(p: DemPatch): number {
  return p.width * p.height;
}

/**
 * Compressed raster DEM block tree built over Part 18 Morton addresses.
 *
 * Cells are grouped top-down into power-of-two quadtree blocks. A block whose elevation range is
 * at most `tolerance` becomes one uniform leaf storing `min`, `max`, `mean`, and its Morton address;
 * otherwise it splits into four child blocks down to the cell level. A level-of-detail query walks
 * straight down one root-to-leaf path and returns the block at the requested depth, which is why
 * rendering a zoomed-out terrain reads O(depth) summaries instead of every cell.
 *
 * Performance summary (`W×H` cells, `P` compressed patches, `c` contour output vertices):
 *
 * | Operation | Time | Notes |
 * |-----------|------|-------|
 * | `fromGrid` / constructor | O(W·H·log(max(W,H))) | Builds block summaries with Morton addresses |
 * | `elevationAt` | O(1) | Bilinear interpolation of the four surrounding cell centres |
 * | `patchAt` / `elevationAtLevel` | O(log(max(W,H))) | Descends one quadtree path; stops early at a uniform patch |
 * | `contours(level)` | O(W·H + c log c) | Marching squares plus polyline stitching |
 * | `validate` | O(W·H·log(max(W,H))) | Recomputes block summaries and checks coverage |
 * | `serialize` / `deserialize` | O(W·H) | Stores raw grid values; tree rebuilds on deserialize |
 * | Space | O(W·H) | Grid array plus at most one patch per cell, often far fewer when uniform |
 */
export class RasterDem extends ContainerBase<number> {
  readonly width: number;
  readonly height: number;
  readonly origin: Point2D;
  readonly cellSize: number;
  readonly tolerance: number;
  readonly bounds: Bounds2D;
  private data: number[];
  private root!: DemPatch;
  private readonly paddedSize: number;
  private readonly paddedBits: number;
  private _patchCount = 0;
  private _min = 0;
  private _max = 0;
  private _mean = 0;

  /** O(W·H log W): validates the grid and builds the compressed Morton block tree. */
  constructor(options: DemOptions) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("RasterDem options must be an object");
    }
    if (!Number.isInteger(options.width) || options.width < 1) {
      throw new RangeError("width must be a positive integer");
    }
    if (!Number.isInteger(options.height) || options.height < 1) {
      throw new RangeError("height must be a positive integer");
    }
    this.width = options.width;
    this.height = options.height;
    this.origin = options.origin === undefined
      ? [0, 0]
      : readPoint2D(options.origin, "origin");
    this.cellSize = options.cellSize ?? 1;
    if (
      typeof this.cellSize !== "number" ||
      !Number.isFinite(this.cellSize) ||
      this.cellSize <= 0
    ) {
      throw new RangeError("cellSize must be a positive finite number");
    }
    this.tolerance = options.tolerance ?? 0;
    if (
      typeof this.tolerance !== "number" ||
      !Number.isFinite(this.tolerance) ||
      this.tolerance < 0
    ) {
      throw new RangeError("tolerance must be a non-negative finite number");
    }
    const expected = this.width * this.height;
    let values: number[];
    if (
      options.data !== null &&
      typeof options.data === "object" &&
      typeof (options.data as { [Symbol.iterator]?: unknown })[Symbol.iterator] ===
        "function"
    ) {
      values = Array.from(options.data as Iterable<number>);
    } else if (
      options.data !== null &&
      typeof options.data === "object" &&
      typeof (options.data as ArrayLike<number>).length === "number"
    ) {
      const arrayLike = options.data as ArrayLike<number>;
      values = new Array<number>(arrayLike.length);
      for (let index = 0; index < arrayLike.length; index++) {
        values[index] = arrayLike[index] as number;
      }
    } else {
      throw new TypeError("data must be an iterable or array-like sequence");
    }
    if (values.length !== expected) {
      throw new RangeError(
        `data must contain exactly ${expected} cells (got ${values.length})`,
      );
    }
    const data = new Array<number>(expected);
    for (let index = 0; index < expected; index++) {
      const value = values[index];
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`data[${index}] must be a finite number`);
      }
      data[index] = value;
    }
    this.data = data;
    this.bounds = {
      min: [this.origin[0], this.origin[1]],
      max: [
        this.origin[0] + this.width * this.cellSize,
        this.origin[1] + this.height * this.cellSize,
      ],
    };
    this.paddedSize = nextPowerOfTwo(Math.max(this.width, this.height));
    this.paddedBits = Math.round(Math.log2(this.paddedSize));
    this._size = expected;
    this.rebuild();
  }

  /** O(W·H): constructs a DEM from a row-major elevation grid. */
  static fromGrid(options: DemOptions): RasterDem {
    return new RasterDem(options);
  }

  /** O(1): number of compressed patches currently in the block tree. */
  get patchCount(): number {
    return this._patchCount;
  }

  /** O(1): root patch of the compressed tree. */
  get patches(): DemPatch {
    return this.root;
  }

  /** O(1): minimum raw elevation. */
  get min(): number {
    return this._min;
  }

  /** O(1): maximum raw elevation. */
  get max(): number {
    return this._max;
  }

  /** O(1): mean raw elevation. */
  get mean(): number {
    return this._mean;
  }

  /** O(1): elevation in a grid cell; throws `RangeError` outside the grid. */
  cell(col: number, row: number): number {
    if (
      !Number.isInteger(col) ||
      !Number.isInteger(row) ||
      col < 0 ||
      col >= this.width ||
      row < 0 ||
      row >= this.height
    ) {
      throw new RangeError("grid cell is out of range");
    }
    return this.data[row * this.width + col] as number;
  }

  /** O(1): elevation in a grid cell, or `undefined` outside the grid. */
  sample(col: number, row: number): number | undefined {
    if (
      !Number.isInteger(col) ||
      !Number.isInteger(row) ||
      col < 0 ||
      col >= this.width ||
      row < 0 ||
      row >= this.height
    ) {
      return undefined;
    }
    return this.data[row * this.width + col] as number;
  }

  /** O(1): nearest grid cell containing a world point, or `undefined` outside the DEM. */
  cellAt(point: Point2D): { col: number; row: number; value: number } | undefined {
    const query = readPoint2D(point);
    if (
      query[0] < this.bounds.min[0] ||
      query[0] > this.bounds.max[0] ||
      query[1] < this.bounds.min[1] ||
      query[1] > this.bounds.max[1]
    ) {
      return undefined;
    }
    const col = Math.min(
      this.width - 1,
      Math.max(0, Math.floor((query[0] - this.origin[0]) / this.cellSize)),
    );
    const row = Math.min(
      this.height - 1,
      Math.max(0, Math.floor((query[1] - this.origin[1]) / this.cellSize)),
    );
    return { col, row, value: this.data[row * this.width + col] as number };
  }

  /**
   * O(1): bilinear elevation at a world point from the four surrounding cell-centre samples.
   * Returns `undefined` outside the DEM's world bounds.
   */
  elevationAt(point: Point2D): number | undefined {
    const query = readPoint2D(point);
    if (
      query[0] < this.bounds.min[0] ||
      query[0] > this.bounds.max[0] ||
      query[1] < this.bounds.min[1] ||
      query[1] > this.bounds.max[1]
    ) {
      return undefined;
    }
    const fx = Math.min(
      this.width - 1,
      Math.max(0, (query[0] - this.origin[0]) / this.cellSize - 0.5),
    );
    const fy = Math.min(
      this.height - 1,
      Math.max(0, (query[1] - this.origin[1]) / this.cellSize - 0.5),
    );
    const c0 = Math.floor(fx);
    const r0 = Math.floor(fy);
    const c1 = Math.min(this.width - 1, c0 + 1);
    const r1 = Math.min(this.height - 1, r0 + 1);
    const tx = fx - c0;
    const ty = fy - r0;
    const z00 = this.data[r0 * this.width + c0] as number;
    const z10 = this.data[r0 * this.width + c1] as number;
    const z01 = this.data[r1 * this.width + c0] as number;
    const z11 = this.data[r1 * this.width + c1] as number;
    const top = z00 * (1 - tx) + z10 * tx;
    const bottom = z01 * (1 - tx) + z11 * tx;
    return top * (1 - ty) + bottom * ty;
  }

  /**
   * O(log(max(W,H))): block summary containing a point at a requested level of detail. Level `0`
   * is the root; a uniform block stops descent early and is returned for deeper levels too.
   */
  patchAt(point: Point2D, level = 0): DemPatch | undefined {
    const query = readPoint2D(point);
    if (!Number.isInteger(level) || level < 0) {
      throw new RangeError("level must be a non-negative integer");
    }
    const cell = this.cellAt(query);
    if (cell === undefined) {
      return undefined;
    }
    let node = this.root;
    let nodeSize = this.paddedSize;
    while (true) {
      if (node.level >= level || node.uniform || node.children.length === 0) {
        return node;
      }
      if (nodeSize <= 1) {
        return node;
      }
      nodeSize /= 2;
      let next: DemPatch | undefined;
      for (const child of node.children) {
        if (
          cell.col >= child.col &&
          cell.col < child.col + child.width &&
          cell.row >= child.row &&
          cell.row < child.row + child.height
        ) {
          next = child;
          break;
        }
      }
      if (next === undefined) {
        return node;
      }
      node = next;
    }
  }

  /** O(log(max(W,H))): mean elevation of the patch at the requested level of detail. */
  elevationAtLevel(point: Point2D, level = 0): number | undefined {
    return this.patchAt(point, level)?.mean;
  }

  /** O(W·H + c log c): marching-squares contour polylines at one exact elevation level. */
  contours(level: number): ContourLine[] {
    if (typeof level !== "number" || !Number.isFinite(level)) {
      throw new TypeError("contour level must be a finite number");
    }
    if (this.width < 2 || this.height < 2) {
      return [];
    }
    const segments: Array<[Point2D, Point2D]> = [];
    const pointAt = (col: number, row: number): Point2D => [
      this.origin[0] + (col + 0.5) * this.cellSize,
      this.origin[1] + (row + 0.5) * this.cellSize,
    ];
    const edgePoint = (
      a: Point2D,
      za: number,
      b: Point2D,
      zb: number,
    ): Point2D => {
      let first = a;
      let firstZ = za;
      let second = b;
      let secondZ = zb;
      if (
        first[0] > second[0] ||
        (first[0] === second[0] && first[1] > second[1])
      ) {
        [first, second] = [second, first];
        [firstZ, secondZ] = [secondZ, firstZ];
      }
      const t = secondZ === firstZ ? 0 : (level - firstZ) / (secondZ - firstZ);
      return [
        first[0] + t * (second[0] - first[0]),
        first[1] + t * (second[1] - first[1]),
      ];
    };
    for (let row = 0; row + 1 < this.height; row++) {
      for (let col = 0; col + 1 < this.width; col++) {
        const p0 = pointAt(col, row);
        const p1 = pointAt(col + 1, row);
        const p2 = pointAt(col + 1, row + 1);
        const p3 = pointAt(col, row + 1);
        const z0 = this.data[row * this.width + col] as number;
        const z1 = this.data[row * this.width + col + 1] as number;
        const z2 = this.data[(row + 1) * this.width + col + 1] as number;
        const z3 = this.data[(row + 1) * this.width + col] as number;
        const values = [z0, z1, z2, z3];
        const points = [p0, p1, p2, p3];
        const above = values.map((value) => value >= level);
        const edgePoints: Array<Point2D | undefined> = [undefined, undefined, undefined, undefined];
        const crossingEdges: number[] = [];
        for (let edge = 0; edge < 4; edge++) {
          const next = (edge + 1) % 4;
          if (above[edge] !== above[next]) {
            edgePoints[edge] = edgePoint(
              points[edge] as Point2D,
              values[edge] as number,
              points[next] as Point2D,
              values[next] as number,
            );
            crossingEdges.push(edge);
          }
        }
        if (crossingEdges.length === 2) {
          segments.push([
            edgePoints[crossingEdges[0] as number] as Point2D,
            edgePoints[crossingEdges[1] as number] as Point2D,
          ]);
        } else if (crossingEdges.length === 4) {
          const center = (z0 + z1 + z2 + z3) / 4;
          const isolateAbove = center < level;
          for (let corner = 0; corner < 4; corner++) {
            if (above[corner] !== isolateAbove) {
              continue;
            }
            const previousEdge = (corner + 3) % 4;
            const nextEdge = corner;
            const a = edgePoints[previousEdge];
            const b = edgePoints[nextEdge];
            if (a !== undefined && b !== undefined) {
              segments.push([a, b]);
            }
          }
        }
      }
    }
    return linkContourSegments(level, segments);
  }

  /** O((W·H)·levels): contours at every multiple of `step` in the elevation range. */
  contourInterval(step: number, options: ContourOptions = {}): ContourLine[] {
    if (typeof step !== "number" || !Number.isFinite(step) || step <= 0) {
      throw new RangeError("contour step must be a positive finite number");
    }
    const start = options.start ?? Math.ceil(this._min / step) * step;
    const end = options.end ?? this._max;
    const tolerance = toleranceFor(this._min, this._max, step);
    const result: ContourLine[] = [];
    for (let level = start; level <= end + tolerance; level += step) {
      result.push(...this.contours(level));
    }
    return result;
  }

  /** O(W·H): values in row-major order. */
  override toArray(): number[] {
    return this.data.slice();
  }

  /** O(W·H) snapshot, O(1) per step; mutations invalidate live iterators. */
  override [Symbol.iterator](): IterableIterator<number> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(W·H): zeroes every cell and rebuilds the block tree (grid dimensions are preserved). */
  override clear(): void {
    this.data.fill(0);
    this.rebuild();
    this.touch();
  }

  /** O(W·H log W): validates the grid, bounds, and every compressed patch summary. */
  override validate(): true | string {
    if (this._size !== this.width * this.height || this.data.length !== this._size) {
      return "DEM size does not match its grid dimensions";
    }
    for (let index = 0; index < this.data.length; index++) {
      if (!Number.isFinite(this.data[index])) {
        return `DEM cell ${index} is not finite`;
      }
    }
    if (this.root.col !== 0 || this.root.row !== 0) {
      return "DEM root patch does not start at cell 0,0";
    }
    if (this.root.width !== this.width || this.root.height !== this.height) {
      return "DEM root patch does not cover the grid";
    }
    const failure = this.validatePatch(this.root);
    if (failure !== true) {
      return failure;
    }
    let count = 0;
    const countPatches = (patch: DemPatch): void => {
      count++;
      for (const child of patch.children) {
        countPatches(child);
      }
    };
    countPatches(this.root);
    if (count !== this._patchCount) {
      return `DEM patch count is ${this._patchCount} but tree holds ${count}`;
    }
    return true;
  }

  /** O(W·H): serializes dimensions, placement, tolerance, and raw cell values. */
  override serialize(): string {
    return serializeRecord("RasterDem", {
      width: this.width,
      height: this.height,
      origin: [...this.origin],
      cellSize: this.cellSize,
      tolerance: this.tolerance,
      data: this.data.slice(),
    });
  }

  /** O(W·H log W): restores a DEM from {@link serialize}. */
  static deserialize(json: unknown): RasterDem {
    const record = parseSerialized(json, "RasterDem");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    const origin = readPoint2D(record.origin, "origin");
    const cellSize = readNumber(record, "cellSize");
    const tolerance = readNumber(record, "tolerance");
    const raw = readArray(record, "data");
    const data = raw.map((value, index) => {
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`data[${index}] must be a finite number`);
      }
      return value;
    });
    return new RasterDem({
      width,
      height,
      origin,
      cellSize,
      tolerance,
      data,
    });
  }

  private rebuild(): void {
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    let sum = 0;
    for (const value of this.data) {
      if (value < min) min = value;
      if (value > max) max = value;
      sum += value;
    }
    this._min = min;
    this._max = max;
    this._mean = sum / this.data.length;
    this._patchCount = 0;
    this.root = this.buildPatch(0, 0, this.paddedSize, 0) as DemPatch;
  }

  private buildPatch(
    col0: number,
    row0: number,
    size: number,
    level: number,
  ): DemPatch | null {
    if (col0 >= this.width || row0 >= this.height) {
      return null;
    }
    const colEnd = Math.min(this.width, col0 + size);
    const rowEnd = Math.min(this.height, row0 + size);
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    let sum = 0;
    let count = 0;
    for (let row = row0; row < rowEnd; row++) {
      const offset = row * this.width;
      for (let col = col0; col < colEnd; col++) {
        const value = this.data[offset + col] as number;
        if (value < min) min = value;
        if (value > max) max = value;
        sum += value;
        count++;
      }
    }
    if (count === 0) {
      return null;
    }
    const uniform = max - min <= this.tolerance;
    const morton = mortonCode(
      [col0 + 0.5, row0 + 0.5],
      { min: [0, 0], max: [this.paddedSize, this.paddedSize] },
      this.paddedBits,
    );
    const bounds: Bounds2D = {
      min: [
        this.origin[0] + col0 * this.cellSize,
        this.origin[1] + row0 * this.cellSize,
      ],
      max: [
        this.origin[0] + colEnd * this.cellSize,
        this.origin[1] + rowEnd * this.cellSize,
      ],
    };
    const children: DemPatch[] = [];
    if (!uniform && size > 1) {
      const half = size / 2;
      for (const [dc, dr] of [
        [0, 0],
        [half, 0],
        [0, half],
        [half, half],
      ] as const) {
        const child = this.buildPatch(col0 + dc, row0 + dr, half, level + 1);
        if (child !== null) {
          children.push(child);
        }
      }
    }
    this._patchCount++;
    return {
      level,
      col: col0,
      row: row0,
      width: colEnd - col0,
      height: rowEnd - row0,
      bounds,
      min,
      max,
      mean: sum / count,
      uniform: uniform || children.length === 0,
      morton,
      children,
    };
  }

  private validatePatch(patch: DemPatch): true | string {
    const colEnd = patch.col + patch.width;
    const rowEnd = patch.row + patch.height;
    if (
      patch.col < 0 ||
      patch.row < 0 ||
      colEnd > this.width ||
      rowEnd > this.height ||
      patch.width < 1 ||
      patch.height < 1
    ) {
      return `DEM patch at level ${patch.level} has invalid cell bounds`;
    }
    const expectedBounds = readBounds2D(
      {
        min: [
          this.origin[0] + patch.col * this.cellSize,
          this.origin[1] + patch.row * this.cellSize,
        ],
        max: [
          this.origin[0] + colEnd * this.cellSize,
          this.origin[1] + rowEnd * this.cellSize,
        ],
      },
      "patch bounds",
    );
    if (
      expectedBounds.min[0] !== patch.bounds.min[0] ||
      expectedBounds.min[1] !== patch.bounds.min[1] ||
      expectedBounds.max[0] !== patch.bounds.max[0] ||
      expectedBounds.max[1] !== patch.bounds.max[1]
    ) {
      return `DEM patch at level ${patch.level} has incorrect world bounds`;
    }
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    let sum = 0;
    let count = 0;
    for (let row = patch.row; row < rowEnd; row++) {
      for (let col = patch.col; col < colEnd; col++) {
        const value = this.data[row * this.width + col] as number;
        if (value < min) min = value;
        if (value > max) max = value;
        sum += value;
        count++;
      }
    }
    if (patch.min !== min || patch.max !== max || Math.abs(patch.mean - sum / count) > 1e-12 * Math.max(1, Math.abs(sum / count))) {
      return `DEM patch at level ${patch.level} has incorrect summary`;
    }
    if (patch.uniform && max - min > this.tolerance) {
      return `DEM uniform patch exceeds tolerance`;
    }
    if (!patch.uniform) {
      if (patch.children.length === 0) {
        return `DEM non-uniform patch has no children`;
      }
      let childCells = 0;
      for (const child of patch.children) {
        if (!patchCells(child)) {
          return "DEM child patch has no cells";
        }
        childCells += patchCells(child);
        const childCheck = this.validatePatch(child);
        if (childCheck !== true) {
          return childCheck;
        }
      }
      if (childCells !== patchCells(patch)) {
        return `DEM patch children cover ${childCells} cells instead of ${patchCells(patch)}`;
      }
    } else if (patch.children.length !== 0) {
      return "DEM uniform patch has children";
    }
    return true;
  }
}

/** Short alias for {@link RasterDem}. */
export { RasterDem as Dem };
