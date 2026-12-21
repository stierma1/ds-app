import { BVH } from "../../r-trees/index.ts";
import { rotateVec3 } from "./math.ts";
import {
  collideConvexShapes,
  triangleTriangleContact,
} from "./narrow-phase.ts";
import type {
  Aabb,
  CollisionShape,
  MeshShape,
  Quat,
  ShapeContact,
  Vec3,
} from "./types.ts";

const ZERO: Vec3 = [0, 0, 0];
const IDENTITY: Quat = [0, 0, 0, 1];

function triangleAabb(a: Vec3, b: Vec3, c: Vec3): Aabb {
  return {
    min: [
      Math.min(a[0], b[0], c[0]),
      Math.min(a[1], b[1], c[1]),
      Math.min(a[2], b[2], c[2]),
    ],
    max: [
      Math.max(a[0], b[0], c[0]),
      Math.max(a[1], b[1], c[1]),
      Math.max(a[2], b[2], c[2]),
    ],
  };
}

/**
 * Per-mesh triangle BVH used by the narrow phase.
 *
 * Topology (vertex and triangle counts) is fixed for a shape, so the first sync builds a Part 20
 * `BVH` over the world triangle boxes in O(T log T), and later transform changes refit the boxes
 * bottom-up in O(T) while keeping the tree. Triangle-vs-convex pairs are pruned by one BVH box
 * search; mesh-vs-mesh pairs use `BVH.overlaps` to emit candidate triangle pairs.
 */
export class MeshIndex {
  readonly shape: MeshShape;
  private readonly bvh: BVH<number>;
  private _triangles: Array<[Vec3, Vec3, Vec3]> = [];
  private _revision = -1;
  private _built = false;

  /** O(1): creates an empty triangle BVH for `shape` (synchronized on first query). */
  constructor(shape: MeshShape) {
    this.shape = shape;
    this.bvh = new BVH<number>({ dimensions: 3, build: "sah", leafSize: 4 });
  }

  /** O(T): number of triangles in the mesh. */
  get triangleCount(): number {
    return this.shape.triangles.length;
  }

  /** O(1): BVH height (diagnostics). */
  get height(): number {
    return this.bvh.height;
  }

  /** O(1): most recently synchronized body geometry revision. */
  get revision(): number {
    return this._revision;
  }

  /** O(1): world-space triangles from the last sync. */
  get triangles(): readonly (readonly [Vec3, Vec3, Vec3])[] {
    return this._triangles;
  }

  /**
   * O(T log T) first call, O(T) for later revisions: transforms every triangle to world space and
   * builds or refits the per-triangle BVH. A revision match is a no-op.
   */
  sync(position: Vec3, rotation: Quat, revision: number): void {
    if (this._built && this._revision === revision) {
      return;
    }
    const vertices = this.shape.vertices.map((vertex) => {
      const rotated = rotateVec3(rotation, vertex);
      return [
        position[0] + rotated[0],
        position[1] + rotated[1],
        position[2] + rotated[2],
      ] as Vec3;
    });
    const triangles: Array<[Vec3, Vec3, Vec3]> = [];
    const entries: Array<[Aabb, number]> = [];
    for (let index = 0; index < this.shape.triangles.length; index++) {
      const [i0, i1, i2] = this.shape.triangles[index] as readonly [number, number, number];
      const a = vertices[i0] as Vec3;
      const b = vertices[i1] as Vec3;
      const c = vertices[i2] as Vec3;
      triangles.push([a, b, c]);
      entries.push([triangleAabb(a, b, c), index]);
    }
    this._triangles = triangles;
    if (entries.length === 0) {
      this.bvh.clear();
    } else if (!this._built) {
      this.bvh.build(entries);
    } else {
      this.bvh.refit(entries);
    }
    this._revision = revision;
    this._built = true;
  }

  /** O(log T + k) typical: world triangle indices whose AABB intersects `bounds`. */
  query(bounds: Aabb): number[] {
    return this.bvh.search(bounds);
  }

  /**
   * O(log T + k + k·iterations) typical: deepest contact between this mesh and a convex shape.
   * Candidate triangles come from the BVH box search against `otherBounds`.
   */
  contactWithConvex(
    other: CollisionShape,
    otherPosition: Vec3,
    otherRotation: Quat,
    otherBounds: Aabb,
    tolerance: number,
  ): ShapeContact | null {
    let best: ShapeContact | null = null;
    for (const index of this.bvh.search(otherBounds)) {
      const triangle = this._triangles[index] as [Vec3, Vec3, Vec3];
      const shape: CollisionShape = {
        type: "triangle",
        vertices: [triangle[0], triangle[1], triangle[2]],
      };
      const candidate = collideConvexShapes(
        shape,
        ZERO,
        IDENTITY,
        other,
        otherPosition,
        otherRotation,
        tolerance,
      );
      if (candidate !== null && (best === null || candidate.depth > best.depth)) {
        best = candidate;
      }
    }
    return best;
  }

  /**
   * O(T + k + k) typical for k candidate triangle pairs: deepest triangle-triangle contact between
   * two synchronized mesh indexes, using `BVH.overlaps` for box pruning.
   */
  contactWithMesh(other: MeshIndex, tolerance: number): ShapeContact | null {
    let best: ShapeContact | null = null;
    for (const [indexA, indexB] of this.bvh.overlaps(other.bvh)) {
      const triA = this._triangles[indexA] as [Vec3, Vec3, Vec3];
      const triB = other._triangles[indexB] as [Vec3, Vec3, Vec3];
      const candidate = triangleTriangleContact(triA, triB, tolerance);
      if (candidate !== null && (best === null || candidate.depth > best.depth)) {
        best = candidate;
      }
    }
    return best;
  }

  /** O(T): validates the per-triangle BVH. */
  validate(): true | string {
    if (!this._built) {
      return true;
    }
    if (this.bvh.size !== this._triangles.length) {
      return `mesh BVH holds ${this.bvh.size} entries for ${this._triangles.length} triangles`;
    }
    return this.bvh.validate();
  }
}
