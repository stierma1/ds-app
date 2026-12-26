/** BM25 parameters. */
export interface BM25Options {
  /** Term-frequency saturation; defaults to 1.2. */
  readonly k1?: number;
  /** Document-length normalization weight in `[0, 1]`; defaults to 0.75. */
  readonly b?: number;
}

function requireFiniteNonNegative(value: number, name: string): void {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new RangeError(`${name} must be a non-negative finite number`);
  }
}

function requireIntegerAtLeast(
  value: number,
  minimum: number,
  name: string,
): void {
  if (!Number.isInteger(value) || value < minimum) {
    throw new RangeError(`${name} must be an integer of at least ${minimum}`);
  }
}

/**
 * BM25 inverse document frequency:
 * `ln(1 + (N - df + 0.5) / (df + 0.5))`.
 *
 * The `+1` inside the logarithm (the Lucene form) keeps the weight non-negative even for terms
 * that occur in most documents.
 */
export function bm25Idf(df: number, docCount: number): number {
  requireIntegerAtLeast(df, 0, "df");
  requireIntegerAtLeast(docCount, 0, "docCount");
  if (df > docCount) {
    throw new RangeError("df must not exceed docCount");
  }
  if (docCount === 0) {
    return 0;
  }
  return Math.log(1 + (docCount - df + 0.5) / (df + 0.5));
}

/**
 * One BM25 term-score contribution:
 * `idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * docLength / avgDocLength))`.
 */
export function bm25TermScore(
  tf: number,
  docLength: number,
  avgDocLength: number,
  idf: number,
  k1 = 1.2,
  b = 0.75,
): number {
  requireIntegerAtLeast(tf, 0, "tf");
  requireFiniteNonNegative(docLength, "docLength");
  requireFiniteNonNegative(avgDocLength, "avgDocLength");
  requireFiniteNonNegative(idf, "idf");
  requireFiniteNonNegative(k1, "k1");
  if (typeof b !== "number" || !Number.isFinite(b) || b < 0 || b > 1) {
    throw new RangeError("b must be a finite number in [0, 1]");
  }
  if (tf === 0) {
    return 0;
  }
  const normalizedLength = avgDocLength > 0
    ? docLength / avgDocLength
    : 0;
  const denominator = tf + k1 * (1 - b + b * normalizedLength);
  if (denominator <= 0) {
    return 0;
  }
  return idf * (tf * (k1 + 1)) / denominator;
}

/** Complete BM25 contribution for one term in one document. */
export function bm25Score(
  tf: number,
  docLength: number,
  avgDocLength: number,
  df: number,
  docCount: number,
  k1 = 1.2,
  b = 0.75,
): number {
  return bm25TermScore(
    tf,
    docLength,
    avgDocLength,
    bm25Idf(df, docCount),
    k1,
    b,
  );
}

/** Reusable BM25 scorer with validated `k1` and `b` parameters. */
export class BM25 {
  readonly k1: number;
  readonly b: number;

  constructor(options: BM25Options = {}) {
    if (
      options === null || typeof options !== "object" || Array.isArray(options)
    ) {
      throw new TypeError("BM25 options must be an object");
    }
    const k1 = options.k1 ?? 1.2;
    const b = options.b ?? 0.75;
    requireFiniteNonNegative(k1, "k1");
    if (typeof b !== "number" || !Number.isFinite(b) || b < 0 || b > 1) {
      throw new RangeError("b must be a finite number in [0, 1]");
    }
    this.k1 = k1;
    this.b = b;
  }

  /** `ln(1 + (N - df + 0.5) / (df + 0.5))`. */
  idf(df: number, docCount: number): number {
    return bm25Idf(df, docCount);
  }

  /** BM25 contribution for one term occurrence count and document length. */
  termScore(
    tf: number,
    docLength: number,
    avgDocLength: number,
    idf: number,
  ): number {
    return bm25TermScore(tf, docLength, avgDocLength, idf, this.k1, this.b);
  }

  /** BM25 contribution computed from raw collection counts. */
  score(
    tf: number,
    docLength: number,
    avgDocLength: number,
    df: number,
    docCount: number,
  ): number {
    return bm25Score(
      tf,
      docLength,
      avgDocLength,
      df,
      docCount,
      this.k1,
      this.b,
    );
  }
}
