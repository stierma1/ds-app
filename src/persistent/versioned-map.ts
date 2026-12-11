import {
  assertDefined,
  assertSortedEntries,
  parseSerialized,
  readArray,
  readValue,
  resolveComparator,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import {
  buildRootFromEntries,
  entriesOf,
  findNode,
  insertNode,
  removeNode,
  validateTree,
  widePriorityFor,
} from "./tree.ts";
import type { PersistentNode } from "./tree.ts";
import type {
  FullyPersistentMap as FullyPersistentMapContract,
  PartiallyPersistentMap as PartiallyPersistentMapContract,
  VersionId,
  VersionedMap,
} from "./types.ts";

/**
 * Shared node-copying lineage for both versioned maps. Concrete versions are
 * represented by immutable shared treap roots: an update copies the O(log n)
 * nodes on the modified path and records the new root under a fresh version
 * id, so every earlier version remains readable. Version ids are creation
 * order, which total-orders the version tree; `_parents` records the version
 * each new version branched from.
 *
 * Partially persistent subclasses accept updates only from the latest version;
 * the fully persistent subclass accepts any live version.
 */
abstract class VersionedMapBase<K, V> implements VersionedMap<K, V> {
  readonly compare: Comparator<K>;
  protected _roots: (PersistentNode<K, V> | null)[] = [null];
  protected _parents: (VersionId | null)[] = [null];
  protected _counter = 0;
  protected readonly _partial: boolean;
  protected readonly _serializationType: string;

  protected constructor(
    compare: Comparator<K> | undefined,
    partial: boolean,
    serializationType: string,
  ) {
    this.compare = resolveComparator(compare);
    this._partial = partial;
    this._serializationType = serializationType;
  }

  /** O(1): the most recently created version. */
  get latest(): VersionId {
    return this._roots.length - 1;
  }

  /** O(1): versions are never removed, so this only grows. */
  get versionCount(): number {
    return this._roots.length;
  }

  /** O(1): validates a version handle, defaulting to the latest version. */
  protected resolveVersion(version?: VersionId): VersionId {
    if (version === undefined) {
      return this.latest;
    }
    if (!Number.isInteger(version) || version < 0 || version > this.latest) {
      throw new RangeError("version is out of range");
    }
    return version;
  }

  /** O(1): resolves an update source and enforces partial persistence. */
  protected resolveSource(from?: VersionId): VersionId {
    const version = this.resolveVersion(from);
    if (this._partial && version !== this.latest) {
      throw new UnsupportedError(
        "PartiallyPersistentMap updates only the latest version",
      );
    }
    return version;
  }

  /** O(log n) expected: the value in `version` (default latest), or undefined. */
  get(key: K, version?: VersionId): V | undefined {
    assertDefined(key, "key");
    const resolved = this.resolveVersion(version);
    return findNode(this.compare, this._roots[resolved] ?? null, key)?.value;
  }

  /** O(log n) expected: creates a new version derived from `from` and returns its id. */
  set(key: K, value: V, from?: VersionId): VersionId {
    assertDefined(key, "key");
    assertDefined(value, "value");
    const source = this.resolveSource(from);
    const version = this._roots.length;
    const inserted = insertNode(
      this.compare,
      this._roots[source] ?? null,
      key,
      value,
      widePriorityFor(this._counter),
      version,
    );
    if (inserted.added) {
      this._counter++;
    }
    return this.appendVersion(source, inserted.root);
  }

  /** O(log n) expected: creates a new version without `key` and returns its id. */
  delete(key: K, from?: VersionId): VersionId {
    assertDefined(key, "key");
    const source = this.resolveSource(from);
    const version = this._roots.length;
    const removed = removeNode(
      this.compare,
      this._roots[source] ?? null,
      key,
      version,
    );
    return this.appendVersion(source, removed.root);
  }

  /** O(1): the number of entries in `version` (default latest). */
  size(version?: VersionId): number {
    const resolved = this.resolveVersion(version);
    const root = this._roots[resolved] ?? null;
    return root === null ? 0 : root.size;
  }

  /** O(n): ascending entries of `version` (default latest). */
  entries(version?: VersionId): IterableIterator<[K, V]> {
    const resolved = this.resolveVersion(version);
    return entriesOf(this._roots[resolved] ?? null);
  }

  /** O(n): ascending entries of the latest version. */
  toArray(version?: VersionId): [K, V][] {
    return Array.from(this.entries(version));
  }

  /**
   * O(total slots): checks the version list (one root per version, parent ids
   * below their child, version 0 parentless) and every version's tree,
   * including stale node timestamps and cached sizes.
   */
  validate(): true | string {
    if (this._roots.length === 0 || this._parents.length !== this._roots.length) {
      return "version list is empty or inconsistent";
    }
    if (this._parents[0] !== null) {
      return "the initial version has a parent";
    }
    for (let version = 1; version < this._parents.length; version++) {
      const parent = this._parents[version];
      if (
        typeof parent !== "number" ||
        !Number.isInteger(parent) ||
        parent < 0 ||
        parent >= version
      ) {
        return `version ${version} has an invalid parent`;
      }
    }
    for (let version = 0; version < this._roots.length; version++) {
      const status = validateTree(
        this.compare,
        this._roots[version] ?? null,
        version,
      );
      if (status !== true) {
        return `version ${version}: ${status}`;
      }
    }
    return true;
  }

  /** O(total entries): every version's entries plus the version tree. */
  serialize(): string {
    const versions = this._roots.map((root) =>
      Array.from(entriesOf(root)),
    );
    return serializeRecord(this._serializationType, {
      versions,
      parents: this._parents,
    });
  }

  /** O(1): records a new version derived from `parent`. */
  private appendVersion(
    parent: VersionId,
    root: PersistentNode<K, V> | null,
  ): VersionId {
    const version = this._roots.length;
    this._roots.push(root);
    this._parents.push(parent);
    return version;
  }
}

/** Reads and validates the serialized version list shared by both maps. */
function readVersionedState<K, V>(
  json: unknown,
  expectedType: string,
  compare: Comparator<K>,
): {
  roots: (PersistentNode<K, V> | null)[];
  parents: (VersionId | null)[];
  counter: number;
} {
  const record = parseSerialized(json, expectedType);
  const versions = readArray(record, "versions");
  const parents = readArray(record, "parents");
  if (versions.length === 0 || versions.length !== parents.length) {
    throw new TypeError("versions and parents must be non-empty and aligned");
  }
  if (parents[0] !== null) {
    throw new TypeError("the initial version must have a null parent");
  }
  const roots: (PersistentNode<K, V> | null)[] = [];
  const parsedParents: (VersionId | null)[] = [null];
  let counter = 0;
  for (let version = 0; version < versions.length; version++) {
    if (version > 0) {
      const parent = parents[version];
      if (
        typeof parent !== "number" ||
        !Number.isInteger(parent) ||
        parent < 0 ||
        parent >= version
      ) {
        throw new TypeError(`parents[${version}] is not an earlier version`);
      }
      parsedParents.push(parent);
    }
    const rawEntries = versions[version];
    if (!Array.isArray(rawEntries)) {
      throw new TypeError(`versions[${version}] must be an array`);
    }
    if (version === 0 && rawEntries.length !== 0) {
      throw new TypeError("the initial version must be empty");
    }
    const entries: Array<[K, V]> = [];
    for (let index = 0; index < rawEntries.length; index++) {
      const item = rawEntries[index];
      if (!Array.isArray(item) || item.length !== 2) {
        throw new TypeError(
          `versions[${version}][${index}] must be a [key, value] pair`,
        );
      }
      entries.push([
        readValue<K>(item[0], `versions[${version}][${index}][0]`),
        readValue<V>(item[1], `versions[${version}][${index}][1]`),
      ]);
    }
    assertSortedEntries(entries, compare);
    const built = buildRootFromEntries(compare, entries, version, counter);
    roots.push(built.root);
    counter = built.nextCounter;
  }
  return { roots, parents: parsedParents, counter };
}

/**
 * Partially persistent map: old versions stay readable but only the latest
 * version can be updated. Updating an older version throws `UnsupportedError`.
 */
export class PartiallyPersistentMap<K, V = K>
  extends VersionedMapBase<K, V>
  implements PartiallyPersistentMapContract<K, V> {
  constructor(compare?: Comparator<K>) {
    super(compare, true, "PartiallyPersistentMap");
  }

  /** O(size of json log n): restores a map serialized by {@link serialize}. */
  static deserialize<K, V = K>(
    json: unknown,
    compare?: Comparator<K>,
  ): PartiallyPersistentMap<K, V> {
    const resolved = resolveComparator(compare);
    const state = readVersionedState<K, V>(
      json,
      "PartiallyPersistentMap",
      resolved,
    );
    const map = new PartiallyPersistentMap<K, V>(resolved);
    map._roots = state.roots;
    map._parents = state.parents;
    map._counter = state.counter;
    return map;
  }
}

/**
 * Fully persistent map: every version can be read or updated, so updates form
 * a version tree. `set`/`delete` default to the latest version and accept any
 * earlier version through `from`.
 */
export class FullyPersistentMap<K, V = K>
  extends VersionedMapBase<K, V>
  implements FullyPersistentMapContract<K, V> {
  constructor(compare?: Comparator<K>) {
    super(compare, false, "FullyPersistentMap");
  }

  /** O(size of json log n): restores a map serialized by {@link serialize}. */
  static deserialize<K, V = K>(
    json: unknown,
    compare?: Comparator<K>,
  ): FullyPersistentMap<K, V> {
    const resolved = resolveComparator(compare);
    const state = readVersionedState<K, V>(
      json,
      "FullyPersistentMap",
      resolved,
    );
    const map = new FullyPersistentMap<K, V>(resolved);
    map._roots = state.roots;
    map._parents = state.parents;
    map._counter = state.counter;
    return map;
  }
}
