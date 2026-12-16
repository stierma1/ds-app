import type { Bounds } from "../../core/index.ts";
import { STRTree } from "../../r-trees/index.ts";
import type { LayoutPoint, LayoutRectInput, LayoutRectangle } from "./corner-stitched-plane.ts";

function readFinite(value: unknown, name: string): asserts value is number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
}

function rectQuery(input: LayoutRectInput): Bounds {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("window must be an object with x, y, w, and h");
  }
  readFinite(input.x, "window.x");
  readFinite(input.y, "window.y");
  readFinite(input.w, "window.w");
  readFinite(input.h, "window.h");
  if (input.w <= 0 || input.h <= 0) {
    throw new RangeError("window width and height must be positive");
  }
  return {
    min: [input.x, input.y],
    max: [input.x + input.w, input.y + input.h],
  };
}

/**
 * Static window index for one Manhattan layout layer, built on Part 20's packed STR tree.
 *
 * `new StaticLayoutIndex(rectangles)` packs every rectangle with Sort-Tile-Recursive bulk loading in
 * O(n log n) time. Window queries then visit `O(log n + k)` nodes typically (O(n) worst) and return
 * the `k` rectangles in insertion order. The index is immutable: edits to the interactive plane
 * rebuild it, which is why {@link LayoutSolver} keeps it lazy and invalidates it on every mutation.
 */
export class StaticLayoutIndex {
  private readonly tree = new STRTree<LayoutRectangle>({ dimensions: 2 });
  readonly size: number;

  /** O(n log n): packs the supplied rectangles into a static R-tree. */
  constructor(rectangles: Iterable<LayoutRectangle>) {
    const entries: Array<[Bounds, LayoutRectangle]> = [];
    for (const rect of rectangles) {
      entries.push([
        {
          min: [rect.x0, rect.y0],
          max: [rect.x1, rect.y1],
        },
        rect,
      ]);
    }
    this.tree.bulkLoad(entries);
    this.size = entries.length;
  }

  /** O(h): packed tree height. */
  get height(): number {
    return this.tree.height;
  }

  /** O(log n + k) typical, O(n) worst: rectangles with closed intersection with `bounds`. */
  search(bounds: Bounds): LayoutRectangle[] {
    return this.tree.search(bounds);
  }

  /**
   * O(log n + k) typical, O(n) worst: rectangles intersecting the closed window, in insertion
   * order. This matches the closed intersection semantics of {@link CornerStitchedPlane.window}.
   */
  window(input: LayoutRectInput): LayoutRectangle[] {
    return this.tree.search(rectQuery(input));
  }

  /**
   * O(log n + k log k) typical: the `k` rectangles nearest to a point by box distance, ordered by
   * distance then insertion order.
   */
  nearest(point: LayoutPoint, k = 1): Array<{ value: LayoutRectangle; distance: number }> {
    if (point === null || typeof point !== "object" || Array.isArray(point)) {
      throw new TypeError("point must be an object with x and y");
    }
    readFinite(point.x, "point.x");
    readFinite(point.y, "point.y");
    return this.tree.nearest([point.x, point.y], k);
  }

  /** O(n): validates the packed STR tree. */
  validate(): true | string {
    return this.tree.validate();
  }
}
