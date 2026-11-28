import { parseSerialized, readObject, readString } from "../core/index.ts";
import type { SuffixAlphabet, SuffixOptions } from "./types.ts";

/** Payload decoded from a serialized suffix-index record. */
export interface SuffixPayload {
  text: string;
  options: SuffixOptions;
  record: Record<string, unknown>;
}

/**
 * O(length of json): parses a suffix-index record, requiring its `text` field and validating the
 * optional serialized construction options.
 */
export function readSuffixPayload(json: unknown, type: string): SuffixPayload {
  const record = parseSerialized(json, type);
  const text = readString(record, "text");
  const options =
    record.options === undefined
      ? {}
      : readOptions(readObject(record.options, "options"));
  return { text, options, record };
}

/** O(1): rewrites construction `RangeError`s from a decoded payload as `TypeError`s. */
export function asPayloadError(error: unknown): unknown {
  return error instanceof RangeError ? new TypeError(error.message) : error;
}

/** O(1): reads an optional serialized algorithm tag. */
export function readSuffixAlgorithm(
  record: Record<string, unknown>,
): "doubling" | "sais" | undefined {
  const algorithm = record.algorithm;
  if (algorithm === undefined) {
    return undefined;
  }
  if (algorithm !== "doubling" && algorithm !== "sais") {
    throw new TypeError("algorithm must be doubling or sais");
  }
  return algorithm;
}

function readOptions(record: Record<string, unknown>): SuffixOptions {
  const options: SuffixOptions = {};
  if (record.alphabet !== undefined) {
    if (
      record.alphabet !== "binary" &&
      record.alphabet !== "ascii" &&
      record.alphabet !== "unicode"
    ) {
      throw new TypeError("options.alphabet must be binary, ascii, or unicode");
    }
    options.alphabet = record.alphabet as SuffixAlphabet;
  }
  if (record.terminator !== undefined) {
    if (typeof record.terminator !== "string") {
      throw new TypeError("options.terminator must be a string");
    }
    options.terminator = record.terminator;
  }
  return options;
}
