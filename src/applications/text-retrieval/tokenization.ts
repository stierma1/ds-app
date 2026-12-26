import type { TokenizeOptions } from "./types.ts";

const DEFAULT_WORD_PATTERN =
  /[\p{L}\p{N}\p{M}]+(?:['’][\p{L}\p{N}\p{M}]+)*/gu;

/** Resolved tokenization options, always present. */
export interface ResolvedTokenizeOptions {
  readonly caseSensitive: boolean;
  readonly tokenizer: ((text: string) => Iterable<string>) | undefined;
  readonly stopWords: ReadonlySet<string>;
  readonly minTokenLength: number;
  readonly maxTokenLength: number;
}

/** O(length): case-folds one code point at a time, keeping UTF-16 length stable. */
export function foldTerm(value: string, caseSensitive: boolean): string {
  if (caseSensitive) {
    return value;
  }
  let folded = "";
  for (const char of value) {
    const lower = char.toLowerCase();
    folded += lower.length === char.length ? lower : char;
  }
  return folded;
}

function codePointLength(value: string): number {
  let count = 0;
  for (const _char of value) {
    count++;
  }
  return count;
}

/** O(1): validates tokenization options and fills defaults. */
export function resolveTokenizeOptions(
  options: TokenizeOptions | undefined,
  name = "options",
): ResolvedTokenizeOptions {
  if (
    options !== undefined &&
    (options === null || typeof options !== "object" || Array.isArray(options))
  ) {
    throw new TypeError(`${name} must be an object`);
  }
  const raw = options ?? {};
  const caseSensitive = raw.caseSensitive ?? false;
  if (typeof caseSensitive !== "boolean") {
    throw new TypeError("caseSensitive must be a boolean");
  }
  let tokenizer: ((text: string) => Iterable<string>) | undefined;
  if (raw.tokenizer !== undefined) {
    if (typeof raw.tokenizer !== "function") {
      throw new TypeError("tokenizer must be a function");
    }
    tokenizer = raw.tokenizer;
  }
  const stopWords = new Set<string>();
  if (raw.stopWords !== undefined && raw.stopWords !== false) {
    if (
      raw.stopWords === null ||
      typeof raw.stopWords === "string" ||
      typeof (raw.stopWords as Iterable<string>)[Symbol.iterator] !== "function"
    ) {
      throw new TypeError("stopWords must be an iterable of strings, not a single string");
    }
    for (const word of raw.stopWords) {
      if (typeof word !== "string") {
        throw new TypeError("stopWords entries must be strings");
      }
      stopWords.add(foldTerm(word, caseSensitive));
    }
  }
  const minTokenLength = raw.minTokenLength ?? 1;
  if (!Number.isInteger(minTokenLength) || minTokenLength < 1) {
    throw new RangeError("minTokenLength must be an integer of at least 1");
  }
  const maxTokenLength = raw.maxTokenLength ?? Infinity;
  if (
    maxTokenLength !== Infinity &&
    (!Number.isInteger(maxTokenLength) || maxTokenLength < minTokenLength)
  ) {
    throw new RangeError(
      "maxTokenLength must be Infinity or an integer of at least minTokenLength",
    );
  }
  return {
    caseSensitive,
    tokenizer,
    stopWords,
    minTokenLength,
    maxTokenLength,
  };
}

/**
 * O(text length): splits text into normalized tokens.
 *
 * The default tokenizer extracts Unicode letter/number runs, keeping internal apostrophes, and
 * case-folds each token unless `caseSensitive` is true. Stop words and length limits are applied
 * after folding, so `stopWords: ["The"]` also removes `"the"` in the default case-insensitive mode.
 */
export function tokenize(
  text: string,
  options?: TokenizeOptions,
): string[] {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
  const resolved = resolveTokenizeOptions(options);
  return tokenizeResolved(text, resolved);
}

/** O(text length): tokenization against already-resolved options. */
export function tokenizeResolved(
  text: string,
  options: ResolvedTokenizeOptions,
): string[] {
  const rawTokens: Iterable<string> = options.tokenizer === undefined
    ? (text.match(DEFAULT_WORD_PATTERN) ?? [])
    : options.tokenizer(text);
  if (rawTokens === null || typeof rawTokens !== "object") {
    throw new TypeError("tokenizer must return an iterable of strings");
  }
  const iterator = (rawTokens as Iterable<string>)[Symbol.iterator];
  if (typeof iterator !== "function") {
    throw new TypeError("tokenizer must return an iterable of strings");
  }
  const tokens: string[] = [];
  for (const rawToken of rawTokens) {
    if (typeof rawToken !== "string") {
      throw new TypeError("tokenizer must yield strings");
    }
    if (rawToken.length === 0) {
      continue;
    }
    const token = foldTerm(rawToken, options.caseSensitive);
    if (options.stopWords.has(token)) {
      continue;
    }
    const length = codePointLength(token);
    if (length < options.minTokenLength || length > options.maxTokenLength) {
      continue;
    }
    tokens.push(token);
  }
  return tokens;
}
