import { buildSuffixArrayDoubling, buildSuffixArraySais } from "./algorithms.ts";
import { SuffixBase } from "./base.ts";
import { mergeSuffixOptions } from "./options.ts";
import {
  asPayloadError,
  readSuffixAlgorithm,
  readSuffixPayload,
} from "./serialization.ts";
import type { SuffixArrayOptions, SuffixOptions } from "./types.ts";

/**
 * Static suffix array over a single text. Prefix doubling constructs the suffix array in
 * `O(n log n)`; SA-IS constructs it in `O(n)` and is the default. The shared sparse-table RMQ is
 * built lazily on the first `lcp` query or `validate()` call. Search is binary search over suffix
 * order.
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

  /** O(n) for SA-IS, O(n log n) for prefix doubling; the RMQ is built lazily. */
  protected override rebuild(): void {
    const full =
      this.algorithm === "doubling"
        ? buildSuffixArrayDoubling(this.codes)
        : buildSuffixArraySais(this.codes);
    this.loadSuffixArray(full.slice(1));
  }

  static deserialize(json: unknown, options?: SuffixArrayOptions): SuffixArray {
    const payload = readSuffixPayload(json, "SuffixArray");
    const storedAlgorithm = readSuffixAlgorithm(payload.record);
    const merged = mergeSuffixOptions(payload.options, options);
    const algorithm = options?.algorithm ?? storedAlgorithm;
    try {
      return new SuffixArray(payload.text, {
        ...merged,
        ...(algorithm === undefined ? {} : { algorithm }),
      });
    } catch (error) {
      throw asPayloadError(error);
    }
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
    const algorithm = readSuffixAlgorithm(payload.record);
    if (algorithm !== undefined && algorithm !== "sais") {
      throw new TypeError("LCPArray requires the sais algorithm");
    }
    try {
      return new LCPArray(
        payload.text,
        mergeSuffixOptions(payload.options, options),
      );
    } catch (error) {
      throw asPayloadError(error);
    }
  }
}

function resolveAlgorithm(options?: SuffixArrayOptions): "doubling" | "sais" {
  const algorithm = options?.algorithm ?? "sais";
  if (algorithm !== "doubling" && algorithm !== "sais") {
    throw new TypeError("algorithm must be doubling or sais");
  }
  return algorithm;
}
