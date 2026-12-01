import { BucketQuadtreeBase } from "./bucket-quadtree.ts";
import { requireDimensions } from "./base.ts";
import {
  readQuadtreePayload,
  resolveDeserializeOptions,
} from "./serialization.ts";
import type { QuadtreeOptions } from "./types.ts";

/**
 * Octree: the three-dimensional analogue of the PR quadtree. Each internal node has eight equal
 * octant children, and leaves hold up to `leafCapacity` points.
 */
export class Octree<T> extends BucketQuadtreeBase<T> {
  /** O(1); requires a 3D bounded universe. */
  constructor(options: QuadtreeOptions) {
    super(requireDimensions(options, 3, "Octree"), "Octree", true);
  }

  /** O(n): validates a serialized octree and rebuilds it. */
  static deserialize<T>(
    json: unknown,
    options?: Partial<QuadtreeOptions>,
  ): Octree<T> {
    const payload = readQuadtreePayload<T>(json, "Octree");
    const tree = new Octree<T>(
      resolveDeserializeOptions(payload, options, "Octree"),
    );
    tree.build(payload.entries);
    return tree;
  }

  protected override get serializationType(): string {
    return "Octree";
  }
}
