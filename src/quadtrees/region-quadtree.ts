import { BucketQuadtreeBase } from "./bucket-quadtree.ts";
import { requireDimensions } from "./base.ts";
import {
  readQuadtreePayload,
  resolveDeserializeOptions,
} from "./serialization.ts";
import type { QuadtreeOptions } from "./types.ts";

/**
 * Region quadtree over a fixed universe. Leaves are uniform buckets; a leaf splits when it holds
 * more than `leafCapacity` entries, and uniform siblings collapse after deletions, so the tree
 * compresses back toward its root as regions empty out.
 */
export class RegionQuadtree<T> extends BucketQuadtreeBase<T> {
  /** O(1); requires a 2D bounded universe. */
  constructor(options: QuadtreeOptions) {
    super(
      requireDimensions(options, 2, "RegionQuadtree"),
      "RegionQuadtree",
      true,
    );
  }

  /** O(n): validates a serialized region quadtree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<QuadtreeOptions>,
  ): RegionQuadtree<T> {
    const payload = readQuadtreePayload<T>(json, "RegionQuadtree");
    const tree = new RegionQuadtree<T>(
      resolveDeserializeOptions(payload, options, "RegionQuadtree"),
    );
    tree.build(payload.entries);
    return tree;
  }

  protected override get serializationType(): string {
    return "RegionQuadtree";
  }
}
