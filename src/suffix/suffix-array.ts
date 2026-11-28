import { buildSuffixArrayDoubling, buildSuffixArraySais } from "./algorithms.ts";
import { SuffixBase } from "./base.ts";
import { readSuffixAlgorithm, readSuffixPayload } from "./serialization.ts";
import type { SuffixArrayOptions, SuffixOptions } from "./types.ts";

/**
 * Static suffix array over a single text. Prefix doubling builds in `O(n log n)`; SA-IS builds in
 * `O(n)` and is the default. Search is binary search over suffix order.
 */
export class SuffixArray extends SuffixBase {
  readonly algorithm: "doubling" | "sais";

  constructor(text: string, options?: SuffixArrayOptions) {
    super(options);
    this.algorithm = resolveAlgorithm(options);
    this.initialize(text);
  }

  protected override get serializationType(): string {
    return "SuffixArray";
  }

  protected override serializationPayload(): Record<string, unknown> {
    return { algorithm: this.algorithm };
  }

  /** O(n) for SA-IS, O(n log n) for prefix doubling. */
  protected override rebuild(): void {
    const full =
      this.algorithm === "doubling"
        ? buildSuffixArrayDoubling(this.codes)
        : buildSuffixArraySais(this.codes);
    this.loadSuffixArray(full.slice(1));
  }

  static deserialize(json: unknown, options?: SuffixArrayOptions): SuffixArray {
    const payload = readSuffixPayload(json, "SuffixArray");
    const algorithm = readSuffixAlgorithm(payload.record);
    return new SuffixArray(payload.text, {
      ...payload.options,
      ...(algorithm === undefined ? {} : { algorithm }),
      ...options,
    });
  }
}

/**
 * The Kasai LCP array exposed as a first-class index. It is backed by an SA-IS suffix array, so it
 * also answers the full `SuffixIndex` contract.
 */
export class LCPArray extends SuffixArray {
  constructor(text: string, options?: SuffixOptions) {
    super(text, { ...options, algorithm: "sais" });
  }

  protected override get serializationType(): string {
    return "LCPArray";
  }

  static override deserialize(json: unknown, options?: SuffixOptions): LCPArray {
    const payload = readSuffixPayload(json, "LCPArray");
    return new LCPArray(payload.text, { ...payload.options, ...options });
  }
}

function resolveAlgorithm(options?: SuffixArrayOptions): "doubling" | "sais" {
  const algorithm = options?.algorithm ?? "sais";
  if (algorithm !== "doubling" && algorithm !== "sais") {
    throw new TypeError("algorithm must be doubling or sais");
  }
  return algorithm;
}
