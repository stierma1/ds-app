import { BSPTree } from "../../bsp/index.ts";
import type { Polygon } from "../../bsp/index.ts";
import type { Scene } from "./scene.ts";
import type {
  BSPVisibilityOptions,
  Vec3,
  WorldTriangle,
} from "./types.ts";
import { readVec3 } from "./math.ts";

interface VisibilityEntry {
  index: number;
  triangle: WorldTriangle;
}

function polygonForTriangle(triangle: WorldTriangle): Polygon {
  const a = [triangle.a[0], triangle.a[1], triangle.a[2]];
  const b = [triangle.b[0], triangle.b[1], triangle.b[2]];
  const c = [triangle.c[0], triangle.c[1], triangle.c[2]];
  const normal = [triangle.normal[0], triangle.normal[1], triangle.normal[2]];
  return {
    vertices: [a, b, c],
    plane: {
      normal,
      offset: -(
        normal[0] * triangle.a[0] +
        normal[1] * triangle.a[1] +
        normal[2] * triangle.a[2]
      ),
    },
  };
}

/**
 * Static BSP visibility compiler over Part 19's {@link BSPTree}.
 *
 * Building inserts every world-space triangle as an oriented polygon using the configured splitter
 * (default `"best"`). A viewer query runs the BSP's in-order traversal: `"back-to-front"` is the
 * painter's order (far geometry first) and `"front-to-back"` is its exact reverse for early-depth
 * rendering. Traversal is O(number of nodes plus fragments); because splitting can duplicate a
 * logical triangle across cells, `order` deduplicates by triangle index by default and preserves
 * the first fragment's visibility position. Pass `{ includeFragments: true }` to retain one entry
 * per stored fragment.
 */
export class BSPVisibility {
  private readonly tree: BSPTree<VisibilityEntry>;

  constructor(options: BSPVisibilityOptions = {}) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("BSPVisibility options must be an object");
    }
    this.tree = new BSPTree<VisibilityEntry>({
      splitter: options.splitter ?? "best",
      epsilon: options.epsilon,
      rng: options.rng,
    });
  }

  /** O(n log n) typical (O(n²) worst): compiles all triangles into a fresh BSP partition. */
  build(triangles: Iterable<WorldTriangle>): this {
    if (
      triangles === null ||
      typeof triangles !== "object" ||
      typeof (triangles as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== "function"
    ) {
      throw new TypeError("triangles must be an iterable");
    }
    const entries: Array<[Polygon, VisibilityEntry]> = [];
    for (const triangle of triangles) {
      if (triangle === null || typeof triangle !== "object") {
        throw new TypeError("each triangle must be a WorldTriangle");
      }
      if (triangle.normal.length !== 3) {
        throw new TypeError("triangle.normal must be a 3-D vector");
      }
      entries.push([
        polygonForTriangle(triangle),
        { index: triangle.index, triangle },
      ]);
    }
    this.tree.build(entries);
    return this;
  }

  /** O(V + F) plus BSP build: compiles the visible world triangles of a scene. */
  buildFromScene(scene: Scene): this {
    return this.build(scene.worldTriangles());
  }

  /**
   * O(visited nodes + fragments): returns triangles in viewer visibility order. Back-to-front is
   * painter's order; front-to-back is its reverse. Split fragments are collapsed to the first
   * occurrence unless `includeFragments` is true.
   */
  order(
    viewer: Vec3,
    order: "front-to-back" | "back-to-front" = "back-to-front",
    options: { includeFragments?: boolean } = {},
  ): WorldTriangle[] {
    const eye = readVec3(viewer, "viewer");
    if (order !== "front-to-back" && order !== "back-to-front") {
      throw new TypeError("order must be front-to-back or back-to-front");
    }
    const entries = this.tree.traverse(eye, order);
    if (options.includeFragments === true) {
      return entries.map((entry) => entry.triangle);
    }
    const seen = new Set<number>();
    const result: WorldTriangle[] = [];
    for (const entry of entries) {
      if (!seen.has(entry.index)) {
        seen.add(entry.index);
        result.push(entry.triangle);
      }
    }
    return result;
  }

  /** O(1): logical triangle count (fragments excluded). */
  get size(): number {
    return this.tree.size;
  }

  /** O(1): BSP height (0 empty, 1 single node). */
  get height(): number {
    return this.tree.height;
  }

  /** O(1): fragments created by splitting beyond the logical triangle count. */
  get splitCount(): number {
    return this.tree.splitCount;
  }

  /** O(1): active splitter strategy. */
  get splitter(): "first" | "random" | "best" | "longest" {
    return this.tree.splitter;
  }

  /** O(n): delegates to the Part 19 invariant check. */
  validate(): true | string {
    if (this.tree.size === 0) {
      return true;
    }
    if (this.tree.dimensions !== 3) {
      return `BSP visibility expects 3-D triangles, found ${this.tree.dimensions}-D`;
    }
    return this.tree.validate();
  }

  /** O(n): drops every compiled polygon. */
  clear(): void {
    this.tree.clear();
  }
}
