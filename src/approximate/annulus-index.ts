import type { ApproximateOptions } from "./types.ts";
import { BBDTree, deserializeBbdPayload } from "./bbd-tree.ts";

/**
 * Box-decomposition index specialized for annulus (ring) queries. It shares the bounded-cell
 * decomposition and `1 + epsilon` nearest-neighbour guarantee of `BBDTree`; the distinction is the
 * serialized type and the emphasis on the closed-shell `annulus` query, whose lower- and
 * upper-distance pruning can discard both a cell entirely inside the hole and a cell far outside
 * the ring.
 */
export class AnnulusIndex<T> extends BBDTree<T> {
  /** O(1); requires `dimensions` and `epsilon`. */
  constructor(options: ApproximateOptions) {
    super(options);
  }

  /** O(n log n) expected: validates a serialized annulus index and rebuilds it. */
  static override deserialize<T>(
    json: unknown,
    options?: Partial<ApproximateOptions>,
  ): AnnulusIndex<T> {
    return deserializeBbdPayload<T, AnnulusIndex<T>>(
      json,
      "AnnulusIndex",
      options,
      (resolved) => new AnnulusIndex<T>(resolved),
    );
  }

  protected override get serializationType(): string {
    return "AnnulusIndex";
  }
}
