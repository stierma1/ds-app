import {
  UnsupportedError,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { SeededRandom } from "../core/index.ts";
import { DescriptorMatrix } from "./features.ts";
import {
  DescriptorIndexBase,
  assertInteger,
  assertNonNegativeInteger,
  assertOptionsObject,
  assertPositiveInteger,
  resolveBudget,
  resolveMetric,
  type IndexRecord,
} from "./descriptor-index-base.ts";
import type {
  DescriptorMatch,
  IVFPQIndexOptions,
} from "./descriptor-index-types.ts";
import { kmeansFloat, squaredDistance } from "./kmeans.ts";

interface ApproxCandidate {
  id: number;
  distance: number;
}

export class IVFPQIndex<T> extends DescriptorIndexBase<T> {
  private readonly _nlist: number;
  private readonly _m: number;
  private readonly _bits: number;
  private readonly _codebookSize: number;
  private readonly _subDim: number;
  private readonly _nprobe: number;
  private readonly _rerank: number;
  private readonly _trainIterations: number;
  private readonly _seed: number;
  private _trained = false;
  private _coarseCentroids: Float64Array | undefined;
  private _codebooks: Float64Array[] | undefined;
  private _codes = new Map<number, Uint32Array>();
  private _listOf = new Map<number, number>();
  private _inverted: number[][] = [];

  constructor(options: IVFPQIndexOptions) {
    const input = assertOptionsObject(options);
    if (input.dimensions === undefined) {
      throw new TypeError("dimensions is required");
    }
    const dimensions = input.dimensions as number;
    const metric = resolveMetric(input.metric, "l2");
    if (metric === "hamming") {
      throw new TypeError("IVFPQIndex supports float metrics only");
    }
    super(dimensions, metric);
    this._nlist =
      input.nlist === undefined
        ? 256
        : assertPositiveInteger(input.nlist, "nlist");
    this._m =
      input.subquantizers === undefined
        ? 16
        : assertPositiveInteger(input.subquantizers, "subquantizers");
    if (this.dimensions % this._m !== 0) {
      throw new RangeError("dimensions must be divisible by subquantizers");
    }
    this._subDim = this.dimensions / this._m;
    this._bits =
      input.bits === undefined
        ? 8
        : assertPositiveInteger(input.bits, "bits");
    this._codebookSize = 2 ** this._bits;
    if (!Number.isSafeInteger(this._codebookSize)) {
      throw new RangeError("bits is too large");
    }
    this._nprobe =
      input.nprobe === undefined
        ? 8
        : assertPositiveInteger(input.nprobe, "nprobe");
    if (input.rerank === undefined) {
      this._rerank = 0;
    } else if (input.rerank === Number.POSITIVE_INFINITY) {
      this._rerank = input.rerank;
    } else {
      this._rerank = assertNonNegativeInteger(input.rerank, "rerank");
    }
    this._trainIterations =
      input.trainIterations === undefined
        ? 25
        : assertPositiveInteger(input.trainIterations, "trainIterations");
    this._seed =
      input.seed === undefined ? 0 : assertInteger(input.seed, "seed");
    this._inverted = Array.from({ length: this._nlist }, () => []);
  }

  get exact(): boolean {
    return (
      this._nprobe >= this._nlist &&
      this._rerank === Number.POSITIVE_INFINITY
    );
  }

  get nlist(): number {
    return this._nlist;
  }

  get subquantizers(): number {
    return this._m;
  }

  get bits(): number {
    return this._bits;
  }

  get nprobe(): number {
    return this._nprobe;
  }

  get rerank(): number {
    return this._rerank;
  }

  get trained(): boolean {
    return this._trained;
  }

  private _quantizationVector(descriptor: Float64Array): Float64Array {
    if (this.metric !== "cosine") {
      return descriptor;
    }
    let sumSquares = 0;
    for (let index = 0; index < this.dimensions; index++) {
      const value = descriptor[index] as number;
      sumSquares += value * value;
    }
    if (sumSquares === 0) {
      throw new RangeError("cosine descriptors must be non-zero");
    }
    const norm = Math.sqrt(sumSquares);
    const normalized = new Float64Array(this.dimensions);
    for (let index = 0; index < this.dimensions; index++) {
      normalized[index] = (descriptor[index] as number) / norm;
    }
    return normalized;
  }

  private _nearestCoarse(descriptor: Float64Array): number {
    const centroids = this._coarseCentroids as Float64Array;
    let best = 0;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (let list = 0; list < this._nlist; list++) {
      const distance = squaredDistance(
        descriptor,
        0,
        centroids,
        list * this.dimensions,
        this.dimensions,
      );
      if (distance < bestDistance) {
        bestDistance = distance;
        best = list;
        if (distance === 0) {
          break;
        }
      }
    }
    return best;
  }

  private _encodeRecord(record: IndexRecord<T>): void {
    if (!this._trained) {
      return;
    }
    const descriptor = this._quantizationVector(
      record.descriptor as Float64Array,
    );
    const list = this._nearestCoarse(descriptor);
    const residual = new Float64Array(this.dimensions);
    const coarse = this._coarseCentroids as Float64Array;
    const coarseOffset = list * this.dimensions;
    for (let dimension = 0; dimension < this.dimensions; dimension++) {
      residual[dimension] =
        (descriptor[dimension] as number) -
        (coarse[coarseOffset + dimension] as number);
    }
    const codes = new Uint32Array(this._m);
    const codebooks = this._codebooks as Float64Array[];
    for (let sub = 0; sub < this._m; sub++) {
      const codebook = codebooks[sub] as Float64Array;
      const subOffset = sub * this._subDim;
      let best = 0;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (let code = 0; code < this._codebookSize; code++) {
        let sum = 0;
        const codeOffset = code * this._subDim;
        for (let dimension = 0; dimension < this._subDim; dimension++) {
          const difference =
            (residual[subOffset + dimension] as number) -
            (codebook[codeOffset + dimension] as number);
          sum += difference * difference;
        }
        if (sum < bestDistance) {
          bestDistance = sum;
          best = code;
          if (sum === 0) {
            break;
          }
        }
      }
      codes[sub] = best;
    }
    this._codes.set(record.id, codes);
    this._listOf.set(record.id, list);
    (this._inverted[list] as number[]).push(record.id);
  }

  private _resetLists(): void {
    this._codes.clear();
    this._listOf.clear();
    this._inverted = Array.from({ length: this._nlist }, () => []);
  }

  train(
    sample: DescriptorMatrix | import("./features.ts").BinaryDescriptorSet,
    options: { iterations?: number } = {},
  ): void {
    const input = assertOptionsObject(options);
    const iterations =
      input.iterations === undefined
        ? this._trainIterations
        : assertPositiveInteger(input.iterations, "iterations");
    if (!(sample instanceof DescriptorMatrix)) {
      throw new TypeError("sample must be a DescriptorMatrix");
    }
    const matrix = sample;
    if (matrix.dimensions !== this.dimensions) {
      throw new RangeError("sample dimensions must match the index");
    }
    const count = matrix.size;
    if (count === 0) {
      throw new RangeError("sample must not be empty");
    }
    const points = new Float64Array(count * this.dimensions);
    for (let index = 0; index < count; index++) {
      const row = matrix.row(index);
      let sumSquares = 0;
      const pointOffset = index * this.dimensions;
      for (let dimension = 0; dimension < this.dimensions; dimension++) {
        const value = row[dimension] as number;
        if (!Number.isFinite(value)) {
          throw new TypeError("sample components must be finite");
        }
        points[pointOffset + dimension] = value;
        sumSquares += value * value;
      }
      if (this.metric === "cosine") {
        if (sumSquares === 0) {
          throw new RangeError("cosine descriptors must be non-zero");
        }
        const norm = Math.sqrt(sumSquares);
        for (let dimension = 0; dimension < this.dimensions; dimension++) {
          points[pointOffset + dimension] =
            (points[pointOffset + dimension] as number) / norm;
        }
      }
    }
    const rng = new SeededRandom(this._seed);
    const coarse = kmeansFloat(
      points,
      count,
      this.dimensions,
      this._nlist,
      iterations,
      rng,
    );
    const residuals = new Float64Array(count * this.dimensions);
    for (let index = 0; index < count; index++) {
      let best = 0;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (let list = 0; list < this._nlist; list++) {
        const distance = squaredDistance(
          points,
          index * this.dimensions,
          coarse,
          list * this.dimensions,
          this.dimensions,
        );
        if (distance < bestDistance) {
          bestDistance = distance;
          best = list;
          if (distance === 0) {
            break;
          }
        }
      }
      const pointOffset = index * this.dimensions;
      const centroidOffset = best * this.dimensions;
      for (let dimension = 0; dimension < this.dimensions; dimension++) {
        residuals[pointOffset + dimension] =
          (points[pointOffset + dimension] as number) -
          (coarse[centroidOffset + dimension] as number);
      }
    }
    const codebooks: Float64Array[] = [];
    for (let sub = 0; sub < this._m; sub++) {
      const subPoints = new Float64Array(count * this._subDim);
      const subOffset = sub * this._subDim;
      for (let index = 0; index < count; index++) {
        for (let dimension = 0; dimension < this._subDim; dimension++) {
          subPoints[index * this._subDim + dimension] = residuals[
            index * this.dimensions + subOffset + dimension
          ] as number;
        }
      }
      codebooks.push(
        kmeansFloat(
          subPoints,
          count,
          this._subDim,
          this._codebookSize,
          iterations,
          rng,
        ),
      );
    }
    this._coarseCentroids = coarse;
    this._codebooks = codebooks;
    this._trained = true;
    this._rebuild(this._liveRecords());
    this.touch();
  }

  protected override _beforeQuery(): void {
    if (!this._trained) {
      throw new UnsupportedError("IVFPQIndex must be trained before querying");
    }
  }

  protected override _onInsert(record: IndexRecord<T>): void {
    if (this._trained) {
      this._encodeRecord(record);
    }
  }

  protected override _onDelete(record: IndexRecord<T>): void {
    this._codes.delete(record.id);
    this._listOf.delete(record.id);
  }

  protected override _onReset(): void {
    this._resetLists();
  }

  protected override _rebuild(live: IndexRecord<T>[]): void {
    this._resetLists();
    if (!this._trained) {
      return;
    }
    for (const record of live) {
      this._encodeRecord(record);
    }
  }

  private _probeLists(
    query: Float64Array,
    nprobe: number,
  ): number[] {
    const centroids = this._coarseCentroids as Float64Array;
    const scored: Array<{ list: number; distance: number }> = [];
    for (let list = 0; list < this._nlist; list++) {
      scored.push({
        list,
        distance: squaredDistance(
          query,
          0,
          centroids,
          list * this.dimensions,
          this.dimensions,
        ),
      });
    }
    scored.sort(
      (a, b) => a.distance - b.distance || a.list - b.list,
    );
    const count = Math.min(this._nlist, Math.max(0, nprobe));
    return scored.slice(0, count).map((entry) => entry.list);
  }

  private _buildLookup(
    query: Float64Array,
    list: number,
  ): Float64Array {
    const coarse = this._coarseCentroids as Float64Array;
    const codebooks = this._codebooks as Float64Array[];
    const codebookSize = this._codebookSize;
    const lookup = new Float64Array(this._m * codebookSize);
    const coarseOffset = list * this.dimensions;
    for (let sub = 0; sub < this._m; sub++) {
      const codebook = codebooks[sub] as Float64Array;
      const subOffset = sub * this._subDim;
      const lookupOffset = sub * codebookSize;
      for (let code = 0; code < codebookSize; code++) {
        let sum = 0;
        const codeOffset = code * this._subDim;
        for (let dimension = 0; dimension < this._subDim; dimension++) {
          const queryResidual =
            (query[subOffset + dimension] as number) -
            (coarse[coarseOffset + subOffset + dimension] as number);
          const difference =
            queryResidual - (codebook[codeOffset + dimension] as number);
          sum += difference * difference;
        }
        lookup[lookupOffset + code] = sum;
      }
    }
    return lookup;
  }

  private _collectCandidates(
    query: Float64Array,
    nprobe: number,
  ): ApproxCandidate[] {
    const quantQuery = this._quantizationVector(query);
    const lists = this._probeLists(quantQuery, nprobe);
    const candidates: ApproxCandidate[] = [];
    const codebookSize = this._codebookSize;
    for (const list of lists) {
      const lookup = this._buildLookup(quantQuery, list);
      for (const id of this._inverted[list] as number[]) {
        const codes = this._codes.get(id);
        if (codes === undefined) {
          continue;
        }
        let sum = 0;
        for (let sub = 0; sub < this._m; sub++) {
          sum += lookup[sub * codebookSize + (codes[sub] as number)] as number;
        }
        this._distanceEvaluations++;
        const distance =
          this.metric === "l2"
            ? Math.sqrt(sum)
            : this.metric === "l2squared"
              ? sum
              : sum / 2;
        candidates.push({ id, distance });
      }
    }
    return candidates;
  }

  private _rescore(
    query: Float64Array,
    candidates: ApproxCandidate[],
    rerankCount: number,
  ): DescriptorMatch<T>[] {
    const sorted = candidates
      .slice()
      .sort((a, b) => a.distance - b.distance || a.id - b.id);
    const count =
      rerankCount === Number.POSITIVE_INFINITY
        ? sorted.length
        : Math.min(sorted.length, rerankCount);
    const matches: DescriptorMatch<T>[] = [];
    for (let index = 0; index < count; index++) {
      const candidate = sorted[index] as ApproxCandidate;
      const record = this._byId.get(candidate.id);
      if (record === undefined || !record.alive) {
        continue;
      }
      const distance = this._distance(query, record.descriptor);
      matches.push({
        index: record.id,
        value: record.value,
        distance,
      });
    }
    return matches;
  }

  private _approximateMatches(
    candidates: ApproxCandidate[],
  ): DescriptorMatch<T>[] {
    const matches: DescriptorMatch<T>[] = [];
    for (const candidate of candidates) {
      const record = this._byId.get(candidate.id);
      if (record === undefined || !record.alive) {
        continue;
      }
      matches.push({
        index: record.id,
        value: record.value,
        distance: candidate.distance,
      });
    }
    return sortById(matches);
  }

  private _effectiveProbe(budget: number | undefined): number {
    if (budget === undefined) {
      return Math.min(this._nlist, this._nprobe);
    }
    const value = resolveBudget(budget);
    if (value === Number.POSITIVE_INFINITY) {
      return this._nlist;
    }
    return Math.min(this._nlist, value);
  }

  protected override _knnSearch(
    query: Float64Array | Uint32Array,
    _k: number,
    maxDistance: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[] {
    if (!this._trained) {
      throw new UnsupportedError("IVFPQIndex must be trained before querying");
    }
    const nprobe = this._effectiveProbe(budget);
    if (nprobe <= 0 || this._size === 0) {
      return [];
    }
    const prepared = query as Float64Array;
    const candidates = this._collectCandidates(prepared, nprobe);
    if (this._rerank > 0 || this._rerank === Number.POSITIVE_INFINITY) {
      const matches = this._rescore(prepared, candidates, this._rerank);
      return matches.filter((match) => match.distance <= maxDistance);
    }
    return this._approximateMatches(candidates).filter(
      (match) => match.distance <= maxDistance,
    );
  }

  protected override _radiusSearch(
    query: Float64Array | Uint32Array,
    radius: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[] {
    if (!this._trained) {
      throw new UnsupportedError("IVFPQIndex must be trained before querying");
    }
    const nprobe = this._effectiveProbe(budget);
    if (nprobe <= 0 || this._size === 0) {
      return [];
    }
    const prepared = query as Float64Array;
    const candidates = this._collectCandidates(prepared, nprobe);
    if (this._rerank > 0 || this._rerank === Number.POSITIVE_INFINITY) {
      const matches = this._rescore(
        prepared,
        candidates,
        this._rerank === Number.POSITIVE_INFINITY
          ? Number.POSITIVE_INFINITY
          : candidates.length,
      );
      return matches.filter((match) => match.distance <= radius);
    }
    return this._approximateMatches(candidates).filter(
      (match) => match.distance <= radius,
    );
  }

  override serialize(): string {
    const { entries, tombstones } = this._serializeBasePayload();
    const assignments: Array<[number, number, number[]]> = [];
    if (this._trained) {
      for (const record of this._entries) {
        if (!record.alive) {
          continue;
        }
        const list = this._listOf.get(record.id);
        const codes = this._codes.get(record.id);
        if (list === undefined || codes === undefined) {
          throw new Error("trained index has a missing assignment");
        }
        assignments.push([record.id, list, Array.from(codes)]);
      }
    }
    return serializeRecord("IVFPQIndex", {
      dimensions: this.dimensions,
      metric: this.metric,
      nlist: this._nlist,
      subquantizers: this._m,
      bits: this._bits,
      nprobe: this._nprobe,
      rerank:
        this._rerank === Number.POSITIVE_INFINITY ? null : this._rerank,
      trainIterations: this._trainIterations,
      seed: this._seed,
      trained: this._trained,
      nextId: this._nextId,
      entries,
      tombstones,
      coarseCentroids:
        this._coarseCentroids === undefined
          ? null
          : Array.from(this._coarseCentroids),
      codebooks:
        this._codebooks === undefined
          ? null
          : this._codebooks.map((codebook) => Array.from(codebook)),
      assignments,
    });
  }

  static deserialize<T>(json: unknown): IVFPQIndex<T> {
    const record = parseSerialized(json, "IVFPQIndex");
    const dimensions = record.dimensions;
    if (typeof dimensions !== "number") {
      throw new TypeError("dimensions must be a number");
    }
    const rawMetric = record.metric;
    if (typeof rawMetric !== "string") {
      throw new TypeError("metric must be a string");
    }
    const rerank =
      record.rerank === null
        ? Number.POSITIVE_INFINITY
        : readInteger(record, "rerank");
    const index = new IVFPQIndex<T>({
      dimensions,
      metric: rawMetric as "l2" | "l2squared" | "cosine",
      nlist: readInteger(record, "nlist"),
      subquantizers: readInteger(record, "subquantizers"),
      bits: readInteger(record, "bits"),
      nprobe: readInteger(record, "nprobe"),
      rerank,
      trainIterations: readInteger(record, "trainIterations"),
      seed: readInteger(record, "seed"),
    });
    index._restoreBase(record);
    const trained = record.trained;
    if (typeof trained !== "boolean") {
      throw new TypeError("trained must be a boolean");
    }
    if (trained) {
      const rawCoarse = record.coarseCentroids;
      if (!Array.isArray(rawCoarse) || rawCoarse.length !== index._nlist * index.dimensions) {
        throw new TypeError("coarseCentroids has the wrong shape");
      }
      const coarse = new Float64Array(rawCoarse.length);
      for (let position = 0; position < rawCoarse.length; position++) {
        const value = rawCoarse[position];
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError("coarseCentroids must contain finite numbers");
        }
        coarse[position] = value;
      }
      const rawBooks = record.codebooks;
      if (!Array.isArray(rawBooks) || rawBooks.length !== index._m) {
        throw new TypeError("codebooks has the wrong shape");
      }
      const codebooks: Float64Array[] = [];
      for (const rawBook of rawBooks) {
        if (
          !Array.isArray(rawBook) ||
          rawBook.length !== index._codebookSize * index._subDim
        ) {
          throw new TypeError("a codebook has the wrong shape");
        }
        const book = new Float64Array(rawBook.length);
        for (let position = 0; position < rawBook.length; position++) {
          const value = rawBook[position];
          if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new TypeError("codebooks must contain finite numbers");
          }
          book[position] = value;
        }
        codebooks.push(book);
      }
      const rawAssignments = readArray(record, "assignments");
      const codes = new Map<number, Uint32Array>();
      const listOf = new Map<number, number>();
      const inverted = Array.from({ length: index._nlist }, () => [] as number[]);
      for (let position = 0; position < rawAssignments.length; position++) {
        const entry = rawAssignments[position];
        if (!Array.isArray(entry) || entry.length !== 3) {
          throw new TypeError("assignments entry is malformed");
        }
        const [id, list, rawCodes] = entry;
        if (
          typeof id !== "number" ||
          !Number.isInteger(id) ||
          !index._byId.has(id)
        ) {
          throw new TypeError("assignment id is invalid");
        }
        if (
          typeof list !== "number" ||
          !Number.isInteger(list) ||
          list < 0 ||
          list >= index._nlist
        ) {
          throw new TypeError("assignment list is invalid");
        }
        if (!Array.isArray(rawCodes) || rawCodes.length !== index._m) {
          throw new TypeError("assignment codes have the wrong length");
        }
        const codeArray = new Uint32Array(index._m);
        for (let sub = 0; sub < index._m; sub++) {
          const code = rawCodes[sub];
          if (
            typeof code !== "number" ||
            !Number.isInteger(code) ||
            code < 0 ||
            code >= index._codebookSize
          ) {
            throw new TypeError("assignment code is out of range");
          }
          codeArray[sub] = code;
        }
        if (codes.has(id)) {
          throw new TypeError("duplicate assignment id");
        }
        codes.set(id, codeArray);
        listOf.set(id, list);
        (inverted[list] as number[]).push(id);
      }
      if (codes.size !== index._size) {
        throw new TypeError("assignments do not cover every live entry");
      }
      index._coarseCentroids = coarse;
      index._codebooks = codebooks;
      index._codes = codes;
      index._listOf = listOf;
      index._inverted = inverted;
      index._trained = true;
    } else {
      if (
        record.coarseCentroids !== null ||
        record.codebooks !== null ||
        readArray(record, "assignments").length !== 0
      ) {
        throw new TypeError("untrained IVFPQ index must not store codebooks");
      }
      index._trained = false;
      index._resetLists();
    }
    if (index.validate() !== true) {
      throw new TypeError("serialized IVFPQ index is malformed");
    }
    return index;
  }

  override validate(): true | string {
    const base = super.validate();
    if (base !== true) {
      return base;
    }
    if (this._trained) {
      if (
        !(this._coarseCentroids instanceof Float64Array) ||
        this._coarseCentroids.length !== this._nlist * this.dimensions
      ) {
        return "coarse centroids have the wrong shape";
      }
      for (let index = 0; index < this._coarseCentroids.length; index++) {
        if (!Number.isFinite(this._coarseCentroids[index])) {
          return "coarse centroids contain a non-finite value";
        }
      }
      if (
        !Array.isArray(this._codebooks) ||
        this._codebooks.length !== this._m
      ) {
        return "codebooks have the wrong shape";
      }
      for (const codebook of this._codebooks) {
        if (
          !(codebook instanceof Float64Array) ||
          codebook.length !== this._codebookSize * this._subDim
        ) {
          return "a codebook has the wrong shape";
        }
        for (let index = 0; index < codebook.length; index++) {
          if (!Number.isFinite(codebook[index])) {
            return "a codebook contains a non-finite value";
          }
        }
      }
      if (this._codes.size !== this._size || this._listOf.size !== this._size) {
        return "assignment maps do not match size";
      }
      for (const id of this._byId.keys()) {
        const codes = this._codes.get(id);
        const list = this._listOf.get(id);
        if (codes === undefined || list === undefined) {
          return `live entry ${id} has no assignment`;
        }
        if (codes.length !== this._m) {
          return `live entry ${id} has the wrong code count`;
        }
        for (let sub = 0; sub < this._m; sub++) {
          const code = codes[sub] as number;
          if (!Number.isInteger(code) || code < 0 || code >= this._codebookSize) {
            return `live entry ${id} has an invalid code`;
          }
        }
        if (list < 0 || list >= this._nlist) {
          return `live entry ${id} has an invalid list`;
        }
      }
      if (this._inverted.length !== this._nlist) {
        return "inverted lists have the wrong length";
      }
      for (let list = 0; list < this._nlist; list++) {
        const entries = this._inverted[list] as number[];
        for (const id of entries) {
          if (!this._byId.has(id)) {
            continue;
          }
          if (this._listOf.get(id) !== list) {
            return "an inverted list disagrees with the assignment map";
          }
        }
      }
    } else if (
      this._codes.size !== 0 ||
      this._listOf.size !== 0 ||
      this._coarseCentroids !== undefined ||
      this._codebooks !== undefined ||
      this._inverted.some((list) => list.length > 0)
    ) {
      return "untrained index has stale assignments";
    }
    return true;
  }
}

function sortById<T>(matches: DescriptorMatch<T>[]): DescriptorMatch<T>[] {
  return matches.sort((a, b) => a.distance - b.distance || a.index - b.index);
}
