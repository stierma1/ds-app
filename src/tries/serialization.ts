import {
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { TrieAlphabet, TrieOptions } from "./types.ts";

/** Serialized payload decoded from a trie record. */
export interface TriePayload<V> {
  entries: Array<[string, V]>;
  options: TrieOptions;
}

/**
 * O(n): encodes the canonical entries and the normalization options. `caseSensitive` and
 * `alphabet` are part of the payload because they change which keys collide.
 */
export function serializeTrieEntries(
  type: string,
  entries: ReadonlyArray<readonly [string, unknown]>,
  options: TrieOptions,
): string {
  for (const entry of entries) {
    if (typeof entry[0] !== "string") {
      throw new TypeError("Cannot serialize a non-string trie key");
    }
    if (entry[1] === undefined) {
      throw new TypeError("Cannot serialize an undefined trie value");
    }
  }
  return serializeRecord(type, {
    options: {
      alphabet: options.alphabet ?? "unicode",
      caseSensitive: options.caseSensitive ?? true,
    },
    entries,
  });
}

/**
 * O(size of json + n): parses and validates a trie payload. Entry keys must be strings and values
 * must not be `undefined`; duplicate keys are left for the consumer to detect because
 * multi-pattern indexes may legitimately repeat a pattern.
 */
export function readTrieEntries<V>(
  json: unknown,
  type: string,
): TriePayload<V> {
  const record = parseSerialized(json, type);
  const options = readOptions(record.options);
  const raw = readArray(record, "entries");
  const entries: Array<[string, V]> = [];
  for (let index = 0; index < raw.length; index++) {
    const entry = raw[index];
    if (!Array.isArray(entry) || entry.length !== 2) {
      throw new TypeError(`entries[${index}] must be a [key, value] pair`);
    }
    if (typeof entry[0] !== "string") {
      throw new TypeError(`entries[${index}][0] must be a string key`);
    }
    const value = readValue<V>(entry[1], `entries[${index}][1]`);
    entries.push([entry[0], value]);
  }
  return { entries, options };
}

function readOptions(value: unknown): TrieOptions {
  if (value === undefined) {
    return {};
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  const record = value as Record<string, unknown>;
  const options: TrieOptions = {};
  if (record.caseSensitive !== undefined) {
    if (typeof record.caseSensitive !== "boolean") {
      throw new TypeError("options.caseSensitive must be a boolean");
    }
    options.caseSensitive = record.caseSensitive;
  }
  if (record.alphabet !== undefined) {
    if (
      record.alphabet !== "binary" &&
      record.alphabet !== "ascii" &&
      record.alphabet !== "unicode"
    ) {
      throw new TypeError("options.alphabet must be binary, ascii, or unicode");
    }
    options.alphabet = record.alphabet as TrieAlphabet;
  }
  return options;
}

/**
 * O(n): inserts a decoded entry list into a fresh trie, rejecting duplicate canonical keys (a
 * serialized dictionary must not contain two keys that normalize to the same string). A key that
 * violates the serialized alphabet is malformed payload data, so the `RangeError` raised by `set`
 * is reported as a `TypeError`.
 */
export function loadTrieEntries<V>(
  trie: { set(key: string, value: V): unknown; readonly size: number },
  entries: ReadonlyArray<readonly [string, V]>,
): void {
  let expected = 0;
  for (const [key, value] of entries) {
    try {
      trie.set(key, value);
    } catch (error) {
      if (error instanceof RangeError) {
        throw new TypeError(error.message);
      }
      throw error;
    }
    expected++;
    if (trie.size !== expected) {
      throw new TypeError("serialized entries contain a duplicate key");
    }
  }
}
