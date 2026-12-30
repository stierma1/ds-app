import {
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  serializeRecord,
  UnsupportedError,
  type Serializable,
  type SerializedRecord,
} from "../core/index.ts";
import { assertPositiveInteger } from "../core/raster.ts";

type Connectivity = 4 | 8;

const FREE = 0;
const SOURCE_TREE = 1;
const SINK_TREE = 2;
const SROOT = -1;
const TROOT = -2;
const NONE = -3;

class ActiveQueue {
  private items: number[] = [];
  private head = 0;

  push(value: number): void {
    this.items.push(value);
  }

  pop(): number | undefined {
    if (this.head >= this.items.length) {
      this.items.length = 0;
      this.head = 0;
      return undefined;
    }
    const value = this.items[this.head++] as number;
    if (this.head === this.items.length) {
      this.items.length = 0;
      this.head = 0;
    } else if (this.head > 4096 && this.head * 2 > this.items.length) {
      this.items = this.items.slice(this.head);
      this.head = 0;
    }
    return value;
  }

  get empty(): boolean {
    return this.head >= this.items.length;
  }

  clear(): void {
    this.items.length = 0;
    this.head = 0;
  }
}

const CARDINAL_DIRECTIONS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];
const DIAGONAL_DIRECTIONS: ReadonlyArray<readonly [number, number]> = [
  [1, 1],
  [-1, 1],
  [-1, -1],
  [1, -1],
];

function assertCapacity(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new RangeError(`${name} must be a finite non-negative number`);
  }
  return value;
}

function assertInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function oppositeDirection(direction: number): number {
  return (direction < 4 ? 0 : 4) + ((direction + 2) % 4);
}

function encodeCapacity(value: number): number | string {
  if (Number.isFinite(value)) {
    return value;
  }
  if (value === Number.POSITIVE_INFINITY) {
    return "Infinity";
  }
  if (value === Number.NEGATIVE_INFINITY) {
    return "-Infinity";
  }
  throw new TypeError("capacity must be finite");
}

function decodeCapacity(value: unknown, name: string): number {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new TypeError(`${name} must be a finite number`);
    }
    return value;
  }
  if (value === "Infinity") {
    return Number.POSITIVE_INFINITY;
  }
  if (value === "-Infinity") {
    return Number.NEGATIVE_INFINITY;
  }
  throw new TypeError(`${name} must be a finite number`);
}

export class GridMaxFlow implements Serializable {
  readonly width: number;
  readonly height: number;
  readonly connectivity: Connectivity;
  private readonly _dirs: number;
  private readonly _n: number;
  private readonly _directions: ReadonlyArray<readonly [number, number]>;
  private readonly _opposite: Int32Array;
  private readonly _neighbor: Int32Array;
  private readonly _capacity: Float64Array;
  private readonly _rawSource: Float64Array;
  private readonly _rawSink: Float64Array;

  private readonly _residual: Float64Array;
  private readonly _resS: Float64Array;
  private readonly _resT: Float64Array;
  private readonly _appliedCap: Float64Array;
  private readonly _appliedS: Float64Array;
  private readonly _appliedT: Float64Array;
  private readonly _tree: Int8Array;
  private readonly _parent: Int32Array;
  private readonly _parentDir: Int8Array;
  private readonly _labels: Uint8Array;
  private readonly _activeS = new ActiveQueue();
  private readonly _activeT = new ActiveQueue();
  private readonly _orphans = new ActiveQueue();
  private _baseFlow = 0;
  private _flowValue = 0;
  private _solved = false;
  private _eps = 1e-12;

  constructor(
    width: number,
    height: number,
    options: { connectivity?: 4 | 8 } = {},
  ) {
    this.width = assertPositiveInteger(width, "width");
    this.height = assertPositiveInteger(height, "height");
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const connectivity = options.connectivity === undefined ? 4 : options.connectivity;
    if (connectivity !== 4 && connectivity !== 8) {
      throw new RangeError("connectivity must be 4 or 8");
    }
    this.connectivity = connectivity;
    this._dirs = connectivity;
    this._n = this.width * this.height;
    this._directions =
      connectivity === 4
        ? CARDINAL_DIRECTIONS
        : [...CARDINAL_DIRECTIONS, ...DIAGONAL_DIRECTIONS];
    this._opposite = new Int32Array(this._dirs);
    for (let d = 0; d < this._dirs; d++) {
      this._opposite[d] = oppositeDirection(d);
    }
    this._neighbor = new Int32Array(this._n * this._dirs);
    this._neighbor.fill(-1);
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        const p = y * this.width + x;
        for (let d = 0; d < this._dirs; d++) {
          const [dx, dy] = this._directions[d] as readonly [number, number];
          const nx = x + dx;
          const ny = y + dy;
          if (nx >= 0 && nx < this.width && ny >= 0 && ny < this.height) {
            this._neighbor[p * this._dirs + d] = ny * this.width + nx;
          }
        }
      }
    }
    const arcs = this._n * this._dirs;
    this._capacity = new Float64Array(arcs);
    this._rawSource = new Float64Array(this._n);
    this._rawSink = new Float64Array(this._n);
    this._residual = new Float64Array(arcs);
    this._resS = new Float64Array(this._n);
    this._resT = new Float64Array(this._n);
    this._appliedCap = new Float64Array(arcs);
    this._appliedS = new Float64Array(this._n);
    this._appliedT = new Float64Array(this._n);
    this._tree = new Int8Array(this._n);
    this._parent = new Int32Array(this._n);
    this._parentDir = new Int8Array(this._n);
    this._labels = new Uint8Array(this._n);
  }

  private _pixel(x: unknown, y: unknown): number {
    const px = assertInteger(x, "x");
    const py = assertInteger(y, "y");
    if (px < 0 || px >= this.width || py < 0 || py >= this.height) {
      throw new RangeError("coordinate is out of range");
    }
    return py * this.width + px;
  }

  setTerminals(x: number, y: number, source: number, sink: number): void {
    const p = this._pixel(x, y);
    const s = assertCapacity(source, "source");
    const t = assertCapacity(sink, "sink");
    this._rawSource[p] = s;
    this._rawSink[p] = t;
  }

  addTerminals(x: number, y: number, source: number, sink: number): void {
    const p = this._pixel(x, y);
    const s = assertCapacity(source, "source");
    const t = assertCapacity(sink, "sink");
    const nextSource = (this._rawSource[p] as number) + s;
    const nextSink = (this._rawSink[p] as number) + t;
    if (!Number.isFinite(nextSource) || !Number.isFinite(nextSink)) {
      throw new RangeError("terminal capacity overflow");
    }
    this._rawSource[p] = nextSource;
    this._rawSink[p] = nextSink;
  }

  setEdge(
    x: number,
    y: number,
    direction: number,
    capacity: number,
    reverse?: number,
  ): void {
    const p = this._pixel(x, y);
    const d = assertInteger(direction, "direction");
    if (d < 0 || d >= this._dirs) {
      throw new RangeError("direction is out of range");
    }
    const q = this._neighbor[p * this._dirs + d] as number;
    if (q < 0) {
      throw new RangeError("edge is outside the grid");
    }
    const forward = assertCapacity(capacity, "capacity");
    this._capacity[p * this._dirs + d] = forward;
    if (reverse !== undefined) {
      const backward = assertCapacity(reverse, "reverse");
      this._capacity[q * this._dirs + (this._opposite[d] as number)] = backward;
    }
  }

  setEdgesFrom(
    weight: (x: number, y: number, nx: number, ny: number) => number,
  ): void {
    if (typeof weight !== "function") {
      throw new TypeError("weight must be a function");
    }
    const D = this._dirs;
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        const p = y * this.width + x;
        for (let d = 0; d < D; d++) {
          const q = this._neighbor[p * D + d] as number;
          if (q < 0) {
            continue;
          }
          const qx = q % this.width;
          const qy = (q - qx) / this.width;
          const value = assertCapacity(weight(x, y, qx, qy), "weight");
          this._capacity[p * D + d] = value;
        }
      }
    }
  }

  private _normalizedTerminals(): {
    source: Float64Array;
    sink: Float64Array;
    base: number;
  } {
    const source = new Float64Array(this._n);
    const sink = new Float64Array(this._n);
    let base = 0;
    for (let p = 0; p < this._n; p++) {
      const s = this._rawSource[p] as number;
      const t = this._rawSink[p] as number;
      const common = Math.min(s, t);
      base += common;
      source[p] = s - common;
      sink[p] = t - common;
    }
    return { source, sink, base };
  }

  private _prepareFromScratch(): void {
    const terminals = this._normalizedTerminals();
    this._appliedCap.set(this._capacity);
    this._residual.set(this._capacity);
    for (let p = 0; p < this._n; p++) {
      const s = terminals.source[p] as number;
      const t = terminals.sink[p] as number;
      this._appliedS[p] = s;
      this._appliedT[p] = t;
      this._resS[p] = s;
      this._resT[p] = t;
    }
    this._baseFlow = terminals.base;
  }

  private _resetTrees(): void {
    this._tree.fill(FREE);
    this._parent.fill(NONE);
    this._parentDir.fill(-1);
    this._activeS.clear();
    this._activeT.clear();
    this._orphans.clear();
  }

  private _seedTrees(): void {
    this._resetTrees();
    for (let p = 0; p < this._n; p++) {
      if ((this._resS[p] as number) > this._eps) {
        this._tree[p] = SOURCE_TREE;
        this._parent[p] = SROOT;
        this._parentDir[p] = -1;
        this._activeS.push(p);
      }
    }
    for (let p = 0; p < this._n; p++) {
      if (
        this._tree[p] === FREE &&
        (this._resT[p] as number) > this._eps
      ) {
        this._tree[p] = SINK_TREE;
        this._parent[p] = TROOT;
        this._parentDir[p] = -1;
        this._activeT.push(p);
      }
    }
  }

  private _subtractResidual(index: number, amount: number): void {
    let value = (this._residual[index] as number) - amount;
    if (value < this._eps) {
      value = 0;
    }
    this._residual[index] = value;
  }

  private _addResidual(index: number, amount: number): void {
    this._residual[index] = (this._residual[index] as number) + amount;
  }

  private _walkSourceChain(p: number): number[] {
    const chain: number[] = [p];
    let current = p;
    let guard = 0;
    while (this._parent[current] !== SROOT) {
      const parent = this._parent[current] as number;
      if (parent < 0 || this._tree[current] !== SOURCE_TREE) {
        throw new Error("internal max-flow tree corruption");
      }
      current = parent;
      chain.push(current);
      if (++guard > this._n) {
        throw new Error("internal max-flow tree cycle");
      }
    }
    return chain;
  }

  private _walkSinkChain(p: number): number[] {
    const chain: number[] = [p];
    let current = p;
    let guard = 0;
    while (this._parent[current] !== TROOT) {
      const parent = this._parent[current] as number;
      if (parent < 0) {
        throw new Error("internal max-flow tree corruption");
      }
      current = parent;
      chain.push(current);
      if (++guard > this._n) {
        throw new Error("internal max-flow tree cycle");
      }
    }
    return chain;
  }

  private _markOrphansFromChains(
    sChain: number[] | undefined,
    tChain: number[] | undefined,
  ): void {
    const D = this._dirs;
    if (sChain !== undefined) {
      const root = sChain[sChain.length - 1] as number;
      if ((this._resS[root] as number) <= this._eps) {
        this._parent[root] = NONE;
        this._parentDir[root] = -1;
        this._orphans.push(root);
      }
      for (let i = 0; i < sChain.length - 1; i++) {
        const child = sChain[i] as number;
        const parent = sChain[i + 1] as number;
        const dirToParent = this._parentDir[child] as number;
        const dirParentToChild = this._opposite[dirToParent] as number;
        if ((this._residual[parent * D + dirParentToChild] as number) <= this._eps) {
          this._parent[child] = NONE;
          this._parentDir[child] = -1;
          this._orphans.push(child);
        }
      }
    }
    if (tChain !== undefined) {
      const root = tChain[tChain.length - 1] as number;
      if ((this._resT[root] as number) <= this._eps) {
        this._parent[root] = NONE;
        this._parentDir[root] = -1;
        this._orphans.push(root);
      }
      for (let i = 0; i < tChain.length - 1; i++) {
        const child = tChain[i] as number;
        const dirToParent = this._parentDir[child] as number;
        if ((this._residual[child * D + dirToParent] as number) <= this._eps) {
          this._parent[child] = NONE;
          this._parentDir[child] = -1;
          this._orphans.push(child);
        }
      }
    }
  }

  private _updateSourceChain(sChain: number[], amount: number): void {
    const D = this._dirs;
    const root = sChain[sChain.length - 1] as number;
    let value = (this._resS[root] as number) - amount;
    if (value < this._eps) value = 0;
    this._resS[root] = value;
    for (let i = 0; i < sChain.length - 1; i++) {
      const child = sChain[i] as number;
      const parent = sChain[i + 1] as number;
      const dirToParent = this._parentDir[child] as number;
      const dirParentToChild = this._opposite[dirToParent] as number;
      this._subtractResidual(parent * D + dirParentToChild, amount);
      this._addResidual(child * D + dirToParent, amount);
    }
  }

  private _updateSinkChain(tChain: number[], amount: number): void {
    const D = this._dirs;
    const root = tChain[tChain.length - 1] as number;
    let value = (this._resT[root] as number) - amount;
    if (value < this._eps) value = 0;
    this._resT[root] = value;
    for (let i = 0; i < tChain.length - 1; i++) {
      const child = tChain[i] as number;
      const parent = tChain[i + 1] as number;
      const dirToParent = this._parentDir[child] as number;
      this._subtractResidual(child * D + dirToParent, amount);
      this._addResidual(
        parent * D + (this._opposite[dirToParent] as number),
        amount,
      );
    }
  }

  private _bottleneck(
    delta: number,
    sChain: number[] | undefined,
    tChain: number[] | undefined,
  ): number {
    const D = this._dirs;
    let bottleneck = delta;
    if (sChain !== undefined) {
      const root = sChain[sChain.length - 1] as number;
      bottleneck = Math.min(bottleneck, this._resS[root] as number);
      for (let i = 0; i < sChain.length - 1; i++) {
        const child = sChain[i] as number;
        const parent = sChain[i + 1] as number;
        const dirParentToChild = this._opposite[
          this._parentDir[child] as number
        ] as number;
        bottleneck = Math.min(
          bottleneck,
          this._residual[parent * D + dirParentToChild] as number,
        );
      }
    }
    if (tChain !== undefined) {
      const root = tChain[tChain.length - 1] as number;
      bottleneck = Math.min(bottleneck, this._resT[root] as number);
      for (let i = 0; i < tChain.length - 1; i++) {
        const child = tChain[i] as number;
        const dirToParent = this._parentDir[child] as number;
        bottleneck = Math.min(
          bottleneck,
          this._residual[child * D + dirToParent] as number,
        );
      }
    }
    return bottleneck;
  }

  private _augmentGrid(
    p: number,
    q: number,
    direction: number,
    delta: number,
  ): void {
    const sChain = this._walkSourceChain(p);
    const tChain = this._walkSinkChain(q);
    const bottleneck = this._bottleneck(delta, sChain, tChain);
    if (!(bottleneck > this._eps)) {
      return;
    }
    const D = this._dirs;
    this._subtractResidual(p * D + direction, bottleneck);
    this._addResidual(
      q * D + (this._opposite[direction] as number),
      bottleneck,
    );
    this._updateSourceChain(sChain, bottleneck);
    this._updateSinkChain(tChain, bottleneck);
    this._markOrphansFromChains(sChain, tChain);
    this._reactivateChains(sChain, undefined);
    this._reactivateChains(undefined, tChain);
  }

  private _augmentToSink(p: number, delta: number): void {
    const sChain = this._walkSourceChain(p);
    const bottleneck = this._bottleneck(delta, sChain, undefined);
    if (!(bottleneck > this._eps)) {
      return;
    }
    let value = (this._resT[p] as number) - bottleneck;
    if (value < this._eps) value = 0;
    this._resT[p] = value;
    this._updateSourceChain(sChain, bottleneck);
    this._markOrphansFromChains(sChain, undefined);
    this._reactivateChains(sChain, undefined);
  }

  private _augmentFromSource(p: number, delta: number): void {
    const tChain = this._walkSinkChain(p);
    const bottleneck = this._bottleneck(delta, undefined, tChain);
    if (!(bottleneck > this._eps)) {
      return;
    }
    let value = (this._resS[p] as number) - bottleneck;
    if (value < this._eps) value = 0;
    this._resS[p] = value;
    this._updateSinkChain(tChain, bottleneck);
    this._markOrphansFromChains(undefined, tChain);
    this._reactivateChains(undefined, tChain);
  }

  private _reactivateChains(
    sChain: number[] | undefined,
    tChain: number[] | undefined,
  ): void {
    if (sChain !== undefined) {
      for (const p of sChain) {
        if (this._tree[p] === SOURCE_TREE) {
          this._activeS.push(p);
        }
      }
    }
    if (tChain !== undefined) {
      for (const p of tChain) {
        if (this._tree[p] === SINK_TREE) {
          this._activeT.push(p);
        }
      }
    }
  }

  private _rootedDepth(pixel: number, tag: number): number {
    let current = pixel;
    let depth = 1;
    const root = tag === SOURCE_TREE ? SROOT : TROOT;
    for (let steps = 0; steps <= this._n; steps++) {
      if (this._tree[current] !== tag) {
        return -1;
      }
      const parent = this._parent[current] as number;
      if (parent === root) {
        return depth;
      }
      if (parent < 0) {
        return -1;
      }
      current = parent;
      depth++;
    }
    return -1;
  }

  private _adopt(): void {
    const D = this._dirs;
    while (!this._orphans.empty) {
      const orphan = this._orphans.pop() as number;
      const tag = this._tree[orphan] as number;
      if (tag !== SOURCE_TREE && tag !== SINK_TREE) {
        continue;
      }
      if (this._parent[orphan] !== NONE) {
        continue;
      }
      const base = orphan * D;
      if (tag === SOURCE_TREE) {
        if ((this._resS[orphan] as number) > this._eps) {
          this._parent[orphan] = SROOT;
          this._parentDir[orphan] = -1;
          this._activeS.push(orphan);
          continue;
        }
        let best = -1;
        let bestDir = -1;
        let bestDepth = Number.POSITIVE_INFINITY;
        for (let d = 0; d < D; d++) {
          const q = this._neighbor[base + d] as number;
          if (q < 0 || this._tree[q] !== SOURCE_TREE) {
            continue;
          }
          const reverseDir = this._opposite[d] as number;
          if ((this._residual[q * D + reverseDir] as number) <= this._eps) {
            continue;
          }
          const depth = this._rootedDepth(q, SOURCE_TREE);
          if (depth >= 0 && depth < bestDepth) {
            bestDepth = depth;
            best = q;
            bestDir = d;
          }
        }
        if (best >= 0) {
          this._parent[orphan] = best;
          this._parentDir[orphan] = bestDir;
          this._activeS.push(orphan);
        } else {
          this._tree[orphan] = FREE;
          this._parent[orphan] = NONE;
          this._parentDir[orphan] = -1;
          for (let d = 0; d < D; d++) {
            const child = this._neighbor[base + d] as number;
            if (
              child >= 0 &&
              this._tree[child] === SOURCE_TREE &&
              this._parent[child] === orphan
            ) {
              this._parent[child] = NONE;
              this._parentDir[child] = -1;
              this._orphans.push(child);
            }
          }
        }
      } else {
        if ((this._resT[orphan] as number) > this._eps) {
          this._parent[orphan] = TROOT;
          this._parentDir[orphan] = -1;
          this._activeT.push(orphan);
          continue;
        }
        let best = -1;
        let bestDir = -1;
        let bestDepth = Number.POSITIVE_INFINITY;
        for (let d = 0; d < D; d++) {
          const q = this._neighbor[base + d] as number;
          if (q < 0 || this._tree[q] !== SINK_TREE) {
            continue;
          }
          if ((this._residual[base + d] as number) <= this._eps) {
            continue;
          }
          const depth = this._rootedDepth(q, SINK_TREE);
          if (depth >= 0 && depth < bestDepth) {
            bestDepth = depth;
            best = q;
            bestDir = d;
          }
        }
        if (best >= 0) {
          this._parent[orphan] = best;
          this._parentDir[orphan] = bestDir;
          this._activeT.push(orphan);
        } else {
          this._tree[orphan] = FREE;
          this._parent[orphan] = NONE;
          this._parentDir[orphan] = -1;
          for (let d = 0; d < D; d++) {
            const child = this._neighbor[base + d] as number;
            if (
              child >= 0 &&
              this._tree[child] === SINK_TREE &&
              this._parent[child] === orphan
            ) {
              this._parent[child] = NONE;
              this._parentDir[child] = -1;
              this._orphans.push(child);
            }
          }
        }
      }
    }
  }

  private _growSource(p: number): boolean {
    const D = this._dirs;
    const base = p * D;
    for (let d = 0; d < D; d++) {
      if ((this._residual[base + d] as number) <= this._eps) {
        continue;
      }
      const q = this._neighbor[base + d] as number;
      if (q < 0) {
        continue;
      }
      const tag = this._tree[q] as number;
      if (tag === FREE) {
        this._tree[q] = SOURCE_TREE;
        this._parent[q] = p;
        this._parentDir[q] = this._opposite[d] as number;
        this._activeS.push(q);
      } else if (tag === SINK_TREE) {
        this._augmentGrid(p, q, d, this._residual[base + d] as number);
        return true;
      }
    }
    if ((this._resT[p] as number) > this._eps) {
      this._augmentToSink(p, this._resT[p] as number);
      return true;
    }
    return false;
  }

  private _growSink(p: number): boolean {
    const D = this._dirs;
    const base = p * D;
    for (let d = 0; d < D; d++) {
      const q = this._neighbor[base + d] as number;
      if (q < 0) {
        continue;
      }
      const reverseDir = this._opposite[d] as number;
      const residual = this._residual[q * D + reverseDir] as number;
      if (residual <= this._eps) {
        continue;
      }
      const tag = this._tree[q] as number;
      if (tag === FREE) {
        this._tree[q] = SINK_TREE;
        this._parent[q] = p;
        this._parentDir[q] = reverseDir;
        this._activeT.push(q);
      } else if (tag === SOURCE_TREE) {
        this._augmentGrid(q, p, reverseDir, residual);
        return true;
      }
    }
    if ((this._resS[p] as number) > this._eps) {
      this._augmentFromSource(p, this._resS[p] as number);
      return true;
    }
    return false;
  }

  private _computeLabels(): void {
    const D = this._dirs;
    const queue: number[] = [];
    this._labels.fill(0);
    for (let p = 0; p < this._n; p++) {
      if ((this._resS[p] as number) > this._eps) {
        this._labels[p] = 1;
        queue.push(p);
      }
    }
    for (let head = 0; head < queue.length; head++) {
      const p = queue[head] as number;
      const base = p * D;
      for (let d = 0; d < D; d++) {
        if ((this._residual[base + d] as number) <= this._eps) {
          continue;
        }
        const q = this._neighbor[base + d] as number;
        if (q >= 0 && this._labels[q] === 0) {
          this._labels[q] = 1;
          queue.push(q);
        }
      }
    }
  }

  private _solveResidual(): void {
    this._seedTrees();
    while (true) {
      let augmented = false;
      while (!this._activeS.empty || !this._activeT.empty) {
        if (!this._activeS.empty) {
          const p = this._activeS.pop() as number;
          if (this._tree[p] === SOURCE_TREE && this._growSource(p)) {
            augmented = true;
            break;
          }
        }
        if (!this._activeT.empty) {
          const p = this._activeT.pop() as number;
          if (this._tree[p] === SINK_TREE && this._growSink(p)) {
            augmented = true;
            break;
          }
        }
      }
      if (!augmented) {
        break;
      }
      this._adopt();
    }
    this._computeLabels();
    let normalizedFlow = 0;
    for (let p = 0; p < this._n; p++) {
      normalizedFlow +=
        (this._appliedS[p] as number) - (this._resS[p] as number);
    }
    this._flowValue = this._baseFlow + normalizedFlow;
  }

  private _scaleEpsilon(): void {
    let maximum = 0;
    for (let i = 0; i < this._capacity.length; i++) {
      const value = this._capacity[i] as number;
      if (value > maximum) maximum = value;
    }
    for (let p = 0; p < this._n; p++) {
      const s = this._rawSource[p] as number;
      const t = this._rawSink[p] as number;
      if (s > maximum) maximum = s;
      if (t > maximum) maximum = t;
    }
    this._eps = 1e-12 * Math.max(1, maximum);
  }

  maxFlow(options: { reuseTrees?: boolean } = {}): number {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const reuseTrees = options.reuseTrees === undefined ? false : options.reuseTrees;
    if (typeof reuseTrees !== "boolean") {
      throw new TypeError("reuseTrees must be a boolean");
    }
    this._scaleEpsilon();
    if (reuseTrees && this._solved) {
      const terminals = this._normalizedTerminals();
      const arcs = this._capacity.length;
      let fallback = false;
      for (let i = 0; i < arcs; i++) {
        const target = this._capacity[i] as number;
        const applied = this._appliedCap[i] as number;
        const delta = target - applied;
        if (delta === 0) {
          continue;
        }
        const nextResidual = (this._residual[i] as number) + delta;
        if (nextResidual < -this._eps) {
          fallback = true;
          break;
        }
        this._residual[i] = nextResidual < 0 ? 0 : nextResidual;
        this._appliedCap[i] = target;
      }
      if (!fallback) {
        for (let p = 0; p < this._n; p++) {
          const nextS = terminals.source[p] as number;
          const nextT = terminals.sink[p] as number;
          const deltaS = nextS - (this._appliedS[p] as number);
          const deltaT = nextT - (this._appliedT[p] as number);
          if (
            (deltaS !== 0 && (this._resS[p] as number) + deltaS < -this._eps) ||
            (deltaT !== 0 && (this._resT[p] as number) + deltaT < -this._eps)
          ) {
            fallback = true;
            break;
          }
          if (deltaS !== 0) {
            const value = (this._resS[p] as number) + deltaS;
            this._resS[p] = value < 0 ? 0 : value;
            this._appliedS[p] = nextS;
          }
          if (deltaT !== 0) {
            const value = (this._resT[p] as number) + deltaT;
            this._resT[p] = value < 0 ? 0 : value;
            this._appliedT[p] = nextT;
          }
        }
      }
      if (!fallback) {
        this._baseFlow = terminals.base;
        this._solveResidual();
        this._solved = true;
        return this._flowValue;
      }
    }
    this._prepareFromScratch();
    this._solveResidual();
    this._solved = true;
    return this._flowValue;
  }

  private _requireSolved(): void {
    if (!this._solved) {
      throw new UnsupportedError("maxFlow must be called before reading the cut");
    }
  }

  labels(): Uint8Array {
    this._requireSolved();
    return this._labels.slice();
  }

  segment(x: number, y: number): "source" | "sink" {
    const p = this._pixel(x, y);
    this._requireSolved();
    return this._labels[p] === 1 ? "source" : "sink";
  }

  minCutEdges(): Array<[x: number, y: number, direction: number]> {
    this._requireSolved();
    const result: Array<[number, number, number]> = [];
    const D = this._dirs;
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        const p = y * this.width + x;
        if (this._labels[p] !== 1) {
          continue;
        }
        for (let d = 0; d < D; d++) {
          const q = this._neighbor[p * D + d] as number;
          if (
            q >= 0 &&
            this._labels[q] === 0 &&
            (this._capacity[p * D + d] as number) > 0
          ) {
            result.push([x, y, d]);
          }
        }
      }
    }
    return result;
  }

  validate(): true | string {
    if (!Number.isInteger(this.width) || this.width < 1) {
      return "width must be a positive integer";
    }
    if (!Number.isInteger(this.height) || this.height < 1) {
      return "height must be a positive integer";
    }
    if (this.connectivity !== 4 && this.connectivity !== 8) {
      return "connectivity must be 4 or 8";
    }
    const D = this._dirs;
    const arcs = this._n * D;
    if (this._capacity.length !== arcs) {
      return "capacity array has the wrong length";
    }
    for (let i = 0; i < arcs; i++) {
      const value = this._capacity[i] as number;
      if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
        return `capacity at index ${i} is invalid`;
      }
    }
    for (let p = 0; p < this._n; p++) {
      const s = this._rawSource[p] as number;
      const t = this._rawSink[p] as number;
      if (typeof s !== "number" || !Number.isFinite(s) || s < 0) {
        return `source capacity at pixel ${p} is invalid`;
      }
      if (typeof t !== "number" || !Number.isFinite(t) || t < 0) {
        return `sink capacity at pixel ${p} is invalid`;
      }
    }
    if (!this._solved) {
      return true;
    }
    if (this._labels.length !== this._n) {
      return "labels array has the wrong length";
    }
    for (let p = 0; p < this._n; p++) {
      if (this._labels[p] !== 0 && this._labels[p] !== 1) {
        return `label at pixel ${p} is invalid`;
      }
    }
    let maximum = 1;
    for (let i = 0; i < arcs; i++) {
      const value = Math.abs(this._appliedCap[i] as number);
      if (value > maximum) maximum = value;
    }
    for (let p = 0; p < this._n; p++) {
      maximum = Math.max(
        maximum,
        Math.abs(this._appliedS[p] as number),
        Math.abs(this._appliedT[p] as number),
      );
    }
    const tolerance = 1e-7 * maximum;
    for (let i = 0; i < arcs; i++) {
      const residual = this._residual[i] as number;
      if (!Number.isFinite(residual) || residual < -tolerance) {
        return `residual capacity at index ${i} is invalid`;
      }
      const flow = (this._appliedCap[i] as number) - residual;
      if (flow > (this._capacity[i] as number) + tolerance) {
        return `flow exceeds capacity on arc ${i}`;
      }
    }
    const terminals = this._normalizedTerminals();
    for (let p = 0; p < this._n; p++) {
      const resS = this._resS[p] as number;
      const resT = this._resT[p] as number;
      if (!Number.isFinite(resS) || resS < -tolerance) {
        return `source residual at pixel ${p} is invalid`;
      }
      if (!Number.isFinite(resT) || resT < -tolerance) {
        return `sink residual at pixel ${p} is invalid`;
      }
      const flowS =
        (this._appliedS[p] as number) - resS;
      const flowT =
        (this._appliedT[p] as number) - resT;
      if (flowS < -tolerance || flowT < -tolerance) {
        return `terminal flow at pixel ${p} is negative`;
      }
      if (
        flowS > (terminals.source[p] as number) + tolerance ||
        flowT > (terminals.sink[p] as number) + tolerance
      ) {
        return `terminal flow at pixel ${p} exceeds capacity`;
      }
      let gridFlow = 0;
      for (let d = 0; d < D; d++) {
        const q = this._neighbor[p * D + d] as number;
        if (q < 0) continue;
        gridFlow +=
          (this._appliedCap[p * D + d] as number) -
          (this._residual[p * D + d] as number);
      }
      if (Math.abs(gridFlow + flowT - flowS) > tolerance) {
        return `flow conservation is violated at pixel ${p}`;
      }
    }
    for (let p = 0; p < this._n; p++) {
      const tag = this._tree[p] as number;
      if (tag === FREE) {
        if (this._parent[p] !== NONE) {
          return `free pixel ${p} has a parent`;
        }
        continue;
      }
      if (tag !== SOURCE_TREE && tag !== SINK_TREE) {
        return `pixel ${p} has an invalid tree label`;
      }
      const parent = this._parent[p] as number;
      if (parent === SROOT) {
        if (tag !== SOURCE_TREE) return `pixel ${p} has the wrong tree root`;
        if ((this._resS[p] as number) <= this._eps) {
          return `pixel ${p} has a saturated source root edge`;
        }
      } else if (parent === TROOT) {
        if (tag !== SINK_TREE) return `pixel ${p} has the wrong tree root`;
        if ((this._resT[p] as number) <= this._eps) {
          return `pixel ${p} has a saturated sink root edge`;
        }
      } else if (parent >= 0 && parent < this._n) {
        if (this._tree[parent] !== tag) {
          return `pixel ${p} has a parent in the other tree`;
        }
        const dir = this._parentDir[p] as number;
        if (dir < 0 || dir >= D || this._neighbor[p * D + dir] !== parent) {
          return `pixel ${p} has an inconsistent parent direction`;
        }
        if (tag === SOURCE_TREE) {
          const reverse = this._opposite[dir] as number;
          if ((this._residual[parent * D + reverse] as number) <= this._eps) {
            return `pixel ${p} has a saturated source-tree parent edge`;
          }
        } else if ((this._residual[p * D + dir] as number) <= this._eps) {
          return `pixel ${p} has a saturated sink-tree parent edge`;
        }
      } else {
        return `pixel ${p} has an invalid parent`;
      }
    }
    return true;
  }

  serialize(): string {
    const arcs = this._n * this._dirs;
    return serializeRecord("GridMaxFlow", {
      width: this.width,
      height: this.height,
      connectivity: this.connectivity,
      source: Array.from(this._rawSource, encodeCapacity),
      sink: Array.from(this._rawSink, encodeCapacity),
      capacities: Array.from(this._capacity, encodeCapacity),
      arcCount: arcs,
    });
  }

  static deserialize(json: unknown): GridMaxFlow {
    const record: SerializedRecord = parseSerialized(json, "GridMaxFlow");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    const connectivity = readInteger(record, "connectivity");
    if (connectivity !== 4 && connectivity !== 8) {
      throw new TypeError("connectivity must be 4 or 8");
    }
    const sourceRaw = readArray(record, "source");
    const sinkRaw = readArray(record, "sink");
    const capacitiesRaw = readArray(record, "capacities");
    const n = width * height;
    const arcs = n * connectivity;
    if (!Number.isInteger(n) || n < 1) {
      throw new TypeError("grid dimensions are invalid");
    }
    if (sourceRaw.length !== n || sinkRaw.length !== n) {
      throw new TypeError("terminal arrays have the wrong length");
    }
    if (capacitiesRaw.length !== arcs) {
      throw new TypeError("capacities array has the wrong length");
    }
    const grid = new GridMaxFlow(width, height, { connectivity: connectivity as Connectivity });
    for (let p = 0; p < n; p++) {
      grid._rawSource[p] = assertCapacity(
        decodeCapacity(sourceRaw[p], `source[${p}]`),
        `source[${p}]`,
      );
      grid._rawSink[p] = assertCapacity(
        decodeCapacity(sinkRaw[p], `sink[${p}]`),
        `sink[${p}]`,
      );
    }
    for (let i = 0; i < arcs; i++) {
      grid._capacity[i] = assertCapacity(
        decodeCapacity(capacitiesRaw[i], `capacities[${i}]`),
        `capacities[${i}]`,
      );
    }
    if (grid.validate() !== true) {
      throw new TypeError("serialized grid max-flow is malformed");
    }
    return grid;
  }
}

