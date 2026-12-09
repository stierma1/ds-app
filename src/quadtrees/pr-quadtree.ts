import { BucketQuadtreeBase } from "./bucket-quadtree.ts";
import { requireDimensions } from "./base.ts";
import {
  readQuadtreePayload,
  resolveDeserializeOptions,
} from "./serialization.ts";
import type { QuadtreeOptions } from "./types.ts";

/**
 * Serialization tags `PRQuadtree.deserialize` accepts. `RegionQuadtree` is the legacy tag of a
 * former class that ran this exact bucket algorithm under another name; its payloads have the
 * same shape and rebuild as a PR quadtree.
 */
const ACCEPTED_TYPES = ["PRQuadtree", "RegionQuadtree"] as const;

/**
 * PR (point-region) bucket quadtree: splits the fixed region into four equal quadrants when a
 * leaf exceeds `leafCapacity` points, and merges uniform siblings back after deletions. Points
 * live only in leaves, so a query descends through cells that intersect the box and scans the
 * final buckets. This is the library's only pointer-based bucket quadtree; raster (image)
 * region quadtrees are not provided.
 */
export class PRQuadtree<T> extends BucketQuadtreeBase<T> {
  /** O(1); requires a 2D bounded universe. */
  constructor(options: QuadtreeOptions) {
    super(requireDimensions(options, 2, "PRQuadtree"), "PRQuadtree", true);
  }

  /**
   * O(n): validates a serialized PR quadtree and rebuilds it. A legacy `"RegionQuadtree"`
   * payload is accepted too and rebuilds as a PR quadtree (which re-serializes as `PRQuadtree`).
   */
  static deserialize<T>(
    json: unknown,
    options?: Partial<QuadtreeOptions>,
  ): PRQuadtree<T> {
    const payload = readQuadtreePayload<T>(json, ACCEPTED_TYPES);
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
