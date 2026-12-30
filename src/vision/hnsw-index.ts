import {
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { SeededRandom } from "../core/index.ts";
import { BinaryHeap } from "../heaps/binary-heap.ts";
import { BitSet } from "../sets/bitset.ts";
import {
  DescriptorIndexBase,
  assertInteger,
  assertOptionsObject,
  assertPositiveInteger,
  resolveBudget,
  resolveMetric,
  type IndexRecord,
} from "./descriptor-index-base.ts";
import type {
  DescriptorMatch,
  HNSWIndexOptions,
} from "./descriptor-index-types.ts";

interface Candidate {
  id: number;
  distance: number;
}

interface LevelEntry {
  id: number;
  level: number;
}

function compareCandidates(a: Candidate, b: Candidate): number {
  return a.distance - b.distance || a.id - b.id;
}

function compareWorstCandidate(a: Candidate, b: Candidate): number {
  return b.distance - a.distance || b.id - a.id;
}

function compareLevelEntries(a: LevelEntry, b: LevelEntry): number {
  return b.level - a.level || a.id - b.id;
}

export class HNSWIndex<T> extends DescriptorIndexBase<T> {
  private readonly _M: number;
  private readonly _efConstruction: number;
  private readonly _efSearch: number;
  private readonly _seed: number;
  private readonly _mLayer: number;
  private _rng: SeededRandom;
  private _levels = new Map<number, number>();
  private _neighbors = new Map<number, number[][]>();
  private _entryPoint: number | undefined;
  private _maxLevel = -1;
  private _levelHeap = new BinaryHeap<LevelEntry>(compareLevelEntries);

  constructor(options: HNSWIndexOptions) {
    const input = assertOptionsObject(options);
    if (input.dimensions === undefined) {
      throw new TypeError("dimensions is required");
    }
    const dimensions = input.dimensions as number;
    const metric = resolveMetric(input.metric, "l2");
    if (metric === "hamming") {
      throw new TypeError("HNSWIndex supports float metrics only");
    }
    super(dimensions, metric);
    this._M =
      input.M === undefined ? 16 : assertPositiveInteger(input.M, "M");
    if (this._M < 2) {
      throw new RangeError("M must be at least 2");
    }
    this._efConstruction =
      input.efConstruction === undefined
        ? 200
        : assertPositiveInteger(input.efConstruction, "efConstruction");
    this._efSearch =
      input.efSearch === undefined
        ? 64
        : assertPositiveInteger(input.efSearch, "efSearch");
    this._seed =
      input.seed === undefined ? 0 : assertInteger(input.seed, "seed");
    this._mLayer = 1 / Math.log(this._M);
    this._rng = new SeededRandom(this._seed);
  }

  get exact(): boolean {
    return false;
  }

  get M(): number {
    return this._M;
  }

  get efConstruction(): number {
    return this._efConstruction;
  }

  get efSearch(): number {
    return this._efSearch;
  }

  private _drawLevel(): number {
    const source = this._rng.next();
    const value = source > 0 ? source : Number.MIN_VALUE;
    const level = Math.floor(-Math.log(value) * this._mLayer);
    return level > 64 ? 64 : level;
  }

  private _distanceFor(
    query: Float64Array | Uint32Array,
    descriptor: Float64Array | Uint32Array,
    countStats: boolean,
  ): number {
    return countStats
      ? this._distance(query, descriptor)
      : this._distanceWithoutStats(query, descriptor);
  }

  private _neighborsAt(id: number, layer: number): number[] {
    const layers = this._neighbors.get(id);
    if (layers === undefined) {
      return [];
    }
    return layers[layer] ?? [];
  }

  private _selectNeighbors(
    candidates: Candidate[],
    maxConnections: number,
  ): Candidate[] {
    const sorted = candidates
      .filter((candidate) => {
        const record = this._byId.get(candidate.id);
        return record !== undefined && record.alive;
      })
      .sort(compareCandidates);
    const selected: Candidate[] = [];
    const discarded: Candidate[] = [];
    for (const candidate of sorted) {
      if (selected.length >= maxConnections) {
        discarded.push(candidate);
        continue;
      }
      const record = this._byId.get(candidate.id) as IndexRecord<T>;
      let keep = true;
      for (const chosen of selected) {
        const chosenRecord = this._byId.get(chosen.id);
        if (chosenRecord === undefined) {
          continue;
        }
        const distance = this._distanceWithoutStats(
          record.descriptor,
          chosenRecord.descriptor,
        );
        if (distance <= candidate.distance) {
          keep = false;
          break;
        }
      }
      if (keep) {
        selected.push(candidate);
      } else {
        discarded.push(candidate);
      }
    }
    for (const candidate of discarded) {
      if (selected.length >= maxConnections) {
        break;
      }
      selected.push(candidate);
    }
    return selected;
  }

  private _searchLayer(
    query: Float64Array | Uint32Array,
    entryPoints: number[],
    ef: number,
    layer: number,
    countStats: boolean,
  ): Candidate[] {
    const candidates = new BinaryHeap<Candidate>(compareCandidates);
    const results = new BinaryHeap<Candidate>(compareWorstCandidate);
    const visited = new BitSet(Math.max(1, this._nextId));
    for (const entry of entryPoints) {
      const record = this._byId.get(entry);
      if (record === undefined || !record.alive || visited.has(entry)) {
        continue;
      }
      visited.add(entry);
      const distance = this._distanceFor(query, record.descriptor, countStats);
      const candidate = { id: entry, distance };
      candidates.push(candidate);
      results.push(candidate);
    }
    while (candidates.size > 0) {
      const current = candidates.pop() as Candidate;
      if (results.size >= ef) {
        const worst = results.peek() as Candidate;
        if (current.distance > worst.distance) {
          break;
        }
      }
      for (const neighbor of this._neighborsAt(current.id, layer)) {
        if (visited.has(neighbor)) {
          continue;
        }
        const record = this._byId.get(neighbor);
        if (record === undefined || !record.alive) {
          continue;
        }
        visited.add(neighbor);
        const distance = this._distanceFor(query, record.descriptor, countStats);
        const worst = results.peek();
        if (
          results.size < ef ||
          worst === undefined ||
          distance < worst.distance ||
          (distance === worst.distance && neighbor < worst.id)
        ) {
          const candidate = { id: neighbor, distance };
          candidates.push(candidate);
          results.push(candidate);
          if (results.size > ef) {
            results.pop();
          }
        }
      }
    }
    return results
      .toArray()
      .sort(compareCandidates)
      .map((candidate) => ({
        id: candidate.id,
        distance: candidate.distance,
      }));
  }

  private _insertIntoGraph(record: IndexRecord<T>, level: number): void {
    const id = record.id;
    if (this._entryPoint === undefined) {
      this._entryPoint = id;
      this._maxLevel = level;
      return;
    }
    const query = record.descriptor;
    let current = this._entryPoint;
    let currentRecord = this._byId.get(current);
    if (currentRecord === undefined || !currentRecord.alive) {
      this._promoteEntryPoint();
      if (this._entryPoint === undefined) {
        this._entryPoint = id;
        this._maxLevel = level;
        return;
      }
      current = this._entryPoint;
      currentRecord = this._byId.get(current) as IndexRecord<T>;
    }
    let currentDistance = this._distanceWithoutStats(
      query,
      currentRecord.descriptor,
    );
    for (let layer = this._maxLevel; layer > level; layer--) {
      let changed = true;
      while (changed) {
        changed = false;
        for (const neighbor of this._neighborsAt(current, layer)) {
          const neighborRecord = this._byId.get(neighbor);
          if (neighborRecord === undefined || !neighborRecord.alive) {
            continue;
          }
          const distance = this._distanceWithoutStats(
            query,
            neighborRecord.descriptor,
          );
          if (
            distance < currentDistance ||
            (distance === currentDistance && neighbor < current)
          ) {
            current = neighbor;
            currentDistance = distance;
            changed = true;
          }
        }
      }
    }
    let entry = current;
    const top = Math.min(level, this._maxLevel);
    const newNeighbors = this._neighbors.get(id) as number[][];
    for (let layer = top; layer >= 0; layer--) {
      const found = this._searchLayer(
        query,
        [entry],
        this._efConstruction,
        layer,
        false,
      );
      const maxConnections = layer === 0 ? this._M * 2 : this._M;
      const selected = this._selectNeighbors(found, maxConnections);
      newNeighbors[layer] = selected.map((candidate) => candidate.id);
      for (const candidate of selected) {
        const neighborLayers = this._neighbors.get(candidate.id);
        if (neighborLayers === undefined) {
          continue;
        }
        const list = neighborLayers[layer] ?? (neighborLayers[layer] = []);
        if (!list.includes(id)) {
          list.push(id);
        }
        if (list.length > maxConnections) {
          const neighborRecord = this._byId.get(candidate.id);
          if (neighborRecord === undefined) {
            continue;
          }
          const shrinkCandidates: Candidate[] = [];
          for (const neighborId of list) {
            const other = this._byId.get(neighborId);
            if (other === undefined || !other.alive) {
              continue;
            }
            shrinkCandidates.push({
              id: neighborId,
              distance: this._distanceWithoutStats(
                neighborRecord.descriptor,
                other.descriptor,
              ),
            });
          }
          const shrunk = this._selectNeighbors(
            shrinkCandidates,
            maxConnections,
          );
          neighborLayers[layer] = shrunk.map((candidate) => candidate.id);
        }
      }
      if (found.length > 0) {
        entry = (found[0] as Candidate).id;
      }
    }
    if (level > this._maxLevel) {
      this._entryPoint = id;
      this._maxLevel = level;
    }
  }

  protected override _onInsert(record: IndexRecord<T>): void {
    const level = this._drawLevel();
    this._levels.set(record.id, level);
    this._neighbors.set(
      record.id,
      Array.from({ length: level + 1 }, () => []),
    );
    this._levelHeap.push({ id: record.id, level });
    this._insertIntoGraph(record, level);
  }

  private _promoteEntryPoint(): void {
    while (this._levelHeap.size > 0) {
      const top = this._levelHeap.peek() as LevelEntry;
      if (!this._byId.has(top.id)) {
        this._levelHeap.pop();
        continue;
      }
      this._entryPoint = top.id;
      this._maxLevel = top.level;
      return;
    }
    this._entryPoint = undefined;
    this._maxLevel = -1;
  }

  protected override _onDelete(record: IndexRecord<T>): void {
    const id = record.id;
    const layers = this._neighbors.get(id);
    if (layers !== undefined) {
      for (let layer = 0; layer < layers.length; layer++) {
        const liveNeighbors = (layers[layer] as number[]).filter((neighbor) =>
          this._byId.has(neighbor),
        );
        for (const neighbor of liveNeighbors) {
          const neighborLayers = this._neighbors.get(neighbor);
          if (neighborLayers === undefined) {
            continue;
          }
          const neighborList = neighborLayers[layer];
          if (neighborList === undefined) {
            continue;
          }
          const position = neighborList.indexOf(id);
          if (position >= 0) {
            neighborList.splice(position, 1);
          }
        }
        if (liveNeighbors.length > 1) {
          const maxConnections = layer === 0 ? this._M * 2 : this._M;
          for (let index = 0; index < liveNeighbors.length; index++) {
            const a = liveNeighbors[index] as number;
            const b = liveNeighbors[(index + 1) % liveNeighbors.length] as number;
            if (a === b) {
              continue;
            }
            const aLayers = this._neighbors.get(a);
            const bLayers = this._neighbors.get(b);
            if (aLayers === undefined || bLayers === undefined) {
              continue;
            }
            const aList = aLayers[layer] ?? (aLayers[layer] = []);
            if (
              aList.includes(b) ||
              aList.length >= maxConnections
            ) {
              continue;
            }
            aList.push(b);
            const bList = bLayers[layer] ?? (bLayers[layer] = []);
            if (bList.length < maxConnections && !bList.includes(a)) {
              bList.push(a);
            }
          }
        }
      }
    }
    this._neighbors.delete(id);
    this._levels.delete(id);
    if (this._entryPoint === id) {
      this._promoteEntryPoint();
    }
  }

  protected override _onReset(): void {
    this._rng = new SeededRandom(this._seed);
    this._levels = new Map();
    this._neighbors = new Map();
    this._entryPoint = undefined;
    this._maxLevel = -1;
    this._levelHeap = new BinaryHeap<LevelEntry>(compareLevelEntries);
  }

  protected override _rebuild(live: IndexRecord<T>[]): void {
    const preservedLevels = new Map<number, number>();
    let haveAllLevels = true;
    for (const record of live) {
      const level = this._levels.get(record.id);
      if (level === undefined) {
        haveAllLevels = false;
        break;
      }
      preservedLevels.set(record.id, level);
    }
    if (!haveAllLevels) {
      preservedLevels.clear();
      const rng = new SeededRandom(this._seed);
      const savedRng = this._rng;
      this._rng = rng;
      for (const record of live) {
        preservedLevels.set(record.id, this._drawLevel());
      }
      this._rng = savedRng;
    }
    this._levels = new Map();
    this._neighbors = new Map();
    this._entryPoint = undefined;
    this._maxLevel = -1;
    this._levelHeap = new BinaryHeap<LevelEntry>(compareLevelEntries);
    for (const record of live) {
      const level = preservedLevels.get(record.id) as number;
      this._levels.set(record.id, level);
      this._neighbors.set(
        record.id,
        Array.from({ length: level + 1 }, () => []),
      );
      this._levelHeap.push({ id: record.id, level });
      this._insertIntoGraph(record, level);
    }
  }

  private _exactMatches(
    query: Float64Array | Uint32Array,
    maxDistance: number,
  ): DescriptorMatch<T>[] {
    const matches: DescriptorMatch<T>[] = [];
    for (const record of this._entries) {
      if (!record.alive) {
        continue;
      }
      const distance = this._distance(query, record.descriptor);
      if (distance <= maxDistance) {
        matches.push({
          index: record.id,
          value: record.value,
          distance,
        });
      }
    }
    return matches;
  }

  private _greedyEntry(
    query: Float64Array | Uint32Array,
    countStats: boolean,
  ): number | undefined {
    if (this._entryPoint === undefined) {
      return undefined;
    }
    let current = this._entryPoint;
    const currentRecord = this._byId.get(current);
    if (currentRecord === undefined || !currentRecord.alive) {
      this._promoteEntryPoint();
      if (this._entryPoint === undefined) {
        return undefined;
      }
      current = this._entryPoint;
    }
    let currentDistance = this._distanceFor(
      query,
      (this._byId.get(current) as IndexRecord<T>).descriptor,
      countStats,
    );
    for (let layer = this._maxLevel; layer > 0; layer--) {
      let changed = true;
      while (changed) {
        changed = false;
        for (const neighbor of this._neighborsAt(current, layer)) {
          const neighborRecord = this._byId.get(neighbor);
          if (neighborRecord === undefined || !neighborRecord.alive) {
            continue;
          }
          const distance = this._distanceFor(
            query,
            neighborRecord.descriptor,
            countStats,
          );
          if (
            distance < currentDistance ||
            (distance === currentDistance && neighbor < current)
          ) {
            current = neighbor;
            currentDistance = distance;
            changed = true;
          }
        }
      }
    }
    return current;
  }

  protected override _knnSearch(
    query: Float64Array | Uint32Array,
    k: number,
    maxDistance: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[] {
    if (this._size === 0 || this._entryPoint === undefined) {
      return [];
    }
    const ef =
      budget === undefined
        ? Math.max(this._efSearch, k)
        : resolveBudget(budget);
    if (ef === Number.POSITIVE_INFINITY || ef >= this._size) {
      return this._exactMatches(query, maxDistance);
    }
    if (ef <= 0) {
      return [];
    }
    const entry = this._greedyEntry(query, true);
    if (entry === undefined) {
      return [];
    }
    const found = this._searchLayer(query, [entry], ef, 0, true);
    const matches: DescriptorMatch<T>[] = [];
    for (const candidate of found) {
      if (candidate.distance <= maxDistance) {
        const record = this._byId.get(candidate.id);
        if (record !== undefined && record.alive) {
          matches.push({
            index: record.id,
            value: record.value,
            distance: candidate.distance,
          });
        }
      }
      if (matches.length >= k) {
        break;
      }
    }
    return matches;
  }

  protected override _radiusSearch(
    query: Float64Array | Uint32Array,
    radius: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[] {
    if (this._size === 0 || this._entryPoint === undefined) {
      return [];
    }
    const ef =
      budget === undefined ? this._efSearch : resolveBudget(budget);
    if (ef === Number.POSITIVE_INFINITY || ef >= this._size) {
      return this._exactMatches(query, radius);
    }
    if (ef <= 0) {
      return [];
    }
    const entry = this._greedyEntry(query, true);
    if (entry === undefined) {
      return [];
    }
    const found = this._searchLayer(query, [entry], ef, 0, true);
    const matches: DescriptorMatch<T>[] = [];
    for (const candidate of found) {
      if (candidate.distance <= radius) {
        const record = this._byId.get(candidate.id);
        if (record !== undefined && record.alive) {
          matches.push({
            index: record.id,
            value: record.value,
            distance: candidate.distance,
          });
        }
      }
    }
    return matches;
  }

  override serialize(): string {
    const { entries, tombstones } = this._serializeBasePayload();
    const levels: Array<[number, number]> = [];
    for (const [id, level] of this._levels) {
      if (this._byId.has(id)) {
        levels.push([id, level]);
      }
    }
    levels.sort((a, b) => a[0] - b[0]);
    const neighbors: Array<[number, number[][]]> = [];
    for (const [id, layers] of this._neighbors) {
      if (this._byId.has(id)) {
        neighbors.push([id, layers.map((layer) => layer.slice())]);
      }
    }
    neighbors.sort((a, b) => a[0] - b[0]);
    return serializeRecord("HNSWIndex", {
      dimensions: this.dimensions,
      metric: this.metric,
      M: this._M,
      efConstruction: this._efConstruction,
      efSearch: this._efSearch,
      seed: this._seed,
      nextId: this._nextId,
      entries,
      tombstones,
      entryPoint: this._entryPoint === undefined ? null : this._entryPoint,
      maxLevel: this._maxLevel,
      levels,
      neighbors,
    });
  }

  static deserialize<T>(json: unknown): HNSWIndex<T> {
    const record = parseSerialized(json, "HNSWIndex");
    const dimensions = record.dimensions;
    if (typeof dimensions !== "number") {
      throw new TypeError("dimensions must be a number");
    }
    const rawMetric = record.metric;
    if (typeof rawMetric !== "string") {
      throw new TypeError("metric must be a string");
    }
    const index = new HNSWIndex<T>({
      dimensions,
      metric: rawMetric as "l2" | "l2squared" | "cosine",
      M: readInteger(record, "M"),
      efConstruction: readInteger(record, "efConstruction"),
      efSearch: readInteger(record, "efSearch"),
      seed: readInteger(record, "seed"),
    });
    index._restoreBase(record);
    const maxLevel = readInteger(record, "maxLevel");
    const rawEntryPoint = record.entryPoint;
    let entryPoint: number | undefined;
    if (rawEntryPoint === null) {
      entryPoint = undefined;
    } else if (
      typeof rawEntryPoint === "number" &&
      Number.isInteger(rawEntryPoint)
    ) {
      entryPoint = rawEntryPoint;
    } else {
      throw new TypeError("entryPoint must be an integer or null");
    }
    const rawLevels = readArray(record, "levels");
    const levels = new Map<number, number>();
    for (let position = 0; position < rawLevels.length; position++) {
      const pair = rawLevels[position];
      if (
        !Array.isArray(pair) ||
        pair.length !== 2 ||
        typeof pair[0] !== "number" ||
        !Number.isInteger(pair[0]) ||
        typeof pair[1] !== "number" ||
        !Number.isInteger(pair[1]) ||
        pair[1] < 0
      ) {
        throw new TypeError(`levels[${position}] is malformed`);
      }
      if (levels.has(pair[0])) {
        throw new TypeError("levels contains a duplicate id");
      }
      levels.set(pair[0], pair[1]);
    }
    const rawNeighbors = readArray(record, "neighbors");
    const neighbors = new Map<number, number[][]>();
    for (let position = 0; position < rawNeighbors.length; position++) {
      const pair = rawNeighbors[position];
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError(`neighbors[${position}] is malformed`);
      }
      const id = pair[0];
      const layersRaw = pair[1];
      if (typeof id !== "number" || !Number.isInteger(id) || !Array.isArray(layersRaw)) {
        throw new TypeError(`neighbors[${position}] is malformed`);
      }
      if (neighbors.has(id)) {
        throw new TypeError("neighbors contains a duplicate id");
      }
      const layers: number[][] = [];
      for (const rawLayer of layersRaw) {
        if (!Array.isArray(rawLayer)) {
          throw new TypeError("neighbor layer must be an array");
        }
        const layer: number[] = [];
        for (const neighbor of rawLayer) {
          if (typeof neighbor !== "number" || !Number.isInteger(neighbor)) {
            throw new TypeError("neighbor id must be an integer");
          }
          layer.push(neighbor);
        }
        layers.push(layer);
      }
      neighbors.set(id, layers);
    }
    for (const id of index._byId.keys()) {
      if (!levels.has(id)) {
        throw new TypeError("a live entry is missing its level");
      }
      if (!neighbors.has(id)) {
        throw new TypeError("a live entry is missing its neighbors");
      }
    }
    index._levels = levels;
    index._neighbors = neighbors;
    index._entryPoint = entryPoint;
    index._maxLevel = maxLevel;
    index._levelHeap = new BinaryHeap<LevelEntry>(compareLevelEntries);
    for (const id of index._byId.keys()) {
      index._levelHeap.push({ id, level: levels.get(id) as number });
    }
    if (index.validate() !== true) {
      throw new TypeError("serialized HNSW index is malformed");
    }
    return index;
  }

  override validate(): true | string {
    const base = super.validate();
    if (base !== true) {
      return base;
    }
    if (this._size === 0) {
      if (this._entryPoint !== undefined) {
        return "empty index has an entry point";
      }
      if (this._maxLevel !== -1) {
        return "empty index has a non-negative max level";
      }
      return true;
    }
    if (this._entryPoint === undefined) {
      return "non-empty index has no entry point";
    }
    const entryRecord = this._byId.get(this._entryPoint);
    if (entryRecord === undefined || !entryRecord.alive) {
      return "entry point is not a live entry";
    }
    let maximumLevel = -1;
    for (const id of this._byId.keys()) {
      const level = this._levels.get(id);
      if (level === undefined || !Number.isInteger(level) || level < 0) {
        return `entry ${id} has an invalid level`;
      }
      if (level > maximumLevel) {
        maximumLevel = level;
      }
      const layers = this._neighbors.get(id);
      if (layers === undefined) {
        return `entry ${id} has no neighbor lists`;
      }
      if (layers.length !== level + 1) {
        return `entry ${id} has the wrong number of neighbor layers`;
      }
      for (let layer = 0; layer < layers.length; layer++) {
        const maxConnections = layer === 0 ? this._M * 2 : this._M;
        const list = layers[layer] as number[];
        if (!Array.isArray(list)) {
          return `entry ${id} has a malformed neighbor layer`;
        }
        const seen = new Set<number>();
        let liveDegree = 0;
        for (const neighbor of list) {
          if (
            !Number.isInteger(neighbor) ||
            neighbor < 0 ||
            neighbor >= this._nextId ||
            neighbor === id
          ) {
            return `entry ${id} has an invalid neighbor`;
          }
          if (seen.has(neighbor)) {
            return `entry ${id} has a duplicate neighbor`;
          }
          seen.add(neighbor);
          if (this._byId.has(neighbor)) {
            liveDegree++;
          }
        }
        if (liveDegree > maxConnections) {
          return `entry ${id} exceeds its layer degree bound`;
        }
      }
    }
    if (
      this._maxLevel !== maximumLevel ||
      (this._levels.get(this._entryPoint) as number) !== maximumLevel
    ) {
      return "entry point or max level is inconsistent";
    }
    const adjacency = new Map<number, Set<number>>();
    for (const id of this._byId.keys()) {
      adjacency.set(id, new Set());
    }
    for (const [id, layers] of this._neighbors) {
      if (!this._byId.has(id)) {
        continue;
      }
      const layer = layers[0] ?? [];
      const own = adjacency.get(id) as Set<number>;
      for (const neighbor of layer) {
        if (!this._byId.has(neighbor)) {
          continue;
        }
        own.add(neighbor);
        (adjacency.get(neighbor) as Set<number>).add(id);
      }
    }
    const reachable = new Set<number>([this._entryPoint]);
    const queue = [this._entryPoint];
    while (queue.length > 0) {
      const current = queue.pop() as number;
      for (const neighbor of adjacency.get(current) as Set<number>) {
        if (!reachable.has(neighbor)) {
          reachable.add(neighbor);
          queue.push(neighbor);
        }
      }
    }
    if (reachable.size !== this._size) {
      return "live entries are not reachable from the entry point";
    }
    return true;
  }
}
