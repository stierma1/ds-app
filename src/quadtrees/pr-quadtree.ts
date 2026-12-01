import { BucketQuadtreeBase } from "./bucket-quadtree.ts";
import { requireDimensions } from "./base.ts";
import {
  readQuadtreePayload,
  resolveDeserializeOptions,
} from "./serialization.ts";
import type { QuadtreeOptions } from "./types.ts";

/**
 * PR quadtree: splits the fixed region into four equal quadrants on leaf overflow. Points live
 * only in leaves, so a query descends through cells that intersect the box and scans the final
 * buckets.
 */
export class PRQuadtree<T> extends BucketQuadtreeBase<T> {
  /** O(1); requires a 2D bounded universe. */
  constructor(options: QuadtreeOptions) {
    super(requireDimensions(options, 2, "PRQuadtree"), "PRQuadtree", false);
  }

  /** O(n): validates a serialized PR quadtree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<QuadtreeOptions>,
  ): PRQuadtree<T> {
    const payload = readQuadtreePayload<T>(json, "PRQuadtree");
    const tree = new PRQuadtree<T>(
      resolveDeserializeOptions(payload, options, "PRQuadtree"),
    );
    tree.build(payload.entries);
    return tree;
  }

  protected override get serializationType(): string {
    return "PRQuadtree";
  }
}
