import type { Point } from "../core/index.ts";
import { orient2d, orient3d, signOfProducts } from "./exact.ts";
import { PartitionTree, parseConstruction } from "./partition-tree.ts";
import { hilbertIndex, mortonIndex3, systematicSample } from "./sampling.ts";
import { readPoint } from "./geometry.ts";
import type { Vector } from "./geometry.ts";
import type { RangeEntry, RangeSearchOptions, SimplexRangeSearch } from "./types.ts";

/**
 * Multilevel cutting tree for simplex range searching with polylogarithmic query time
 * (Chazelle, Sharir, and Welzl 1992; Matoušek 1993).
 *
 * Duality. A closed halfspace `{x : a·x ≥ c}` of `R^d` is the point `q = (a, c)` of `R^{d+1}`
 * (up to positive scaling), and a data point `p` is the hyperplane through the origin with
 * normal `N_p = (p, −1)`: `p` lies in the halfspace exactly when `N_p · q ≥ 0`. Working with
 * directions (projectively) needs no bounding box: the root cells are the `2^{d+1}` closed
 * orthant cones, and every cell is a pointed convex polyhedral cone inside one orthant, given by
 * its facet hyperplanes and its extreme rays. Each extreme ray is symbolic (the `d` facet
 * hyperplanes meeting along it), and the side of a hyperplane at a ray is the sign of a
 * `(d+1)×(d+1)` determinant of input coordinates, evaluated with a scale-invariant float filter
 * and an exact BigInt fallback (`exact.ts`). All classification is therefore exact.
 *
 * One level. A node with cell `C` and the set `H` of data hyperplanes crossing `C` takes a
 * deterministic sample of `H` (systematic sampling along a space-filling curve) and cuts `C` by
 * the sample's arrangement, recorded as a small binary space partition. For each resulting face
 * `F`, the points whose hyperplane misses `F` with `F` on its positive side form the canonical
 * subset of `F` (every query point in `F` contains them); the points crossing `F` go to the child
 * node of `F`. Nodes with at most `leafSize` points are leaves.
 *
 * Multiple levels. A `d`-simplex is the intersection of `d + 1` closed halfspaces. Each canonical
 * subset of level `j` carries a level-`j+1` structure; canonical subsets of the last level (and
 * small ones of any level, tested directly) store their indices.
 *
 * Closed queries. The query point `q` is perturbed symbolically to `q' = q − δ e_{d+1}`, so
 * `N_p · q' = N_p · q + δ` never vanishes: points on the halfspace boundary count as inside, and
 * the descent never ties on a data hyperplane. Ties on orthant boundaries are harmless.
 */

type CuttingPoint<T> = Point | RangeEntry<T>;

/** Options for the cutting-tree partition tree. */
export interface CuttingTreeOptions<T> extends RangeSearchOptions<T> {
  /** Hyperplanes sampled per node (the per-node cutting parameter); default 3 in 2D, 2 in 3D. */
  sampleSize?: number;
}

/** Work counted by the last `query` / `count` call. */
export interface CuttingTreeQueryStatistics {
  /** Cutting-tree nodes (faces) visited over all levels. */
  nodes: number;
  /** Canonical subsets used (counted or reported wholesale, or tested directly). */
  canonical: number;
  /** Individual points tested against the query (leaves and small canonical subsets). */
  pointTests: number;
}

/** Storage of the whole multilevel structure. */
export interface CuttingTreeStorage {
  /** Faces over all levels. */
  faces: number;
  /** Point indices stored in canonical subsets and leaves over all levels. */
  storedIndices: number;
  /** Level structures (one per canonical subset that got a secondary structure, plus the root). */
  structures: number;
  /** Faces and stored indices of the structures of each halfspace level (index 0 = outermost). */
  byLevel: { faces: number; storedIndices: number; structures: number }[];
}

const TINY = 2 ** -900;

/** Exact (filtered) determinant signs over the rows `(p, −1)` and the unit vectors. */
class ConeSpace {
  readonly k: number;
  readonly pointCount: number;
  private readonly rows: Float64Array;
  private readonly permutations: { order: number[]; parity: number }[];

  constructor(points: readonly Vector[], dimensions: number) {
    const k = dimensions + 1;
    this.k = k;
    this.pointCount = points.length;
    this.rows = new Float64Array((points.length + k) * k);
    points.forEach((point, index) => {
      for (let axis = 0; axis < dimensions; axis++) {
        this.rows[index * k + axis] = point[axis];
      }
      this.rows[index * k + dimensions] = -1;
    });
    for (let axis = 0; axis < k; axis++) {
      this.rows[(points.length + axis) * k + axis] = 1;
    }
    this.permutations = [];
    const build = (prefix: number[], rest: number[], parity: number): void => {
      if (rest.length === 0) {
        this.permutations.push({ order: prefix, parity });
        return;
      }
      rest.forEach((value, position) => {
        build([...prefix, value], rest.filter((_, other) => other !== position), position % 2 === 0 ? parity : -parity);
      });
    };
    build([], Array.from({ length: k }, (_, index) => index), 1);
  }

  private minorPermutations: { order: number[]; parity: number }[] | undefined;

  /**
   * Floating-point cofactors of the expansion `det[x; rows] = Σ_i x_i C_i` along the first row,
   * with the absolute magnitude of each cofactor's terms (for the error filter in `raySign`).
   */
  cofactors(ids: readonly number[]): { values: Float64Array; magnitudes: Float64Array } {
    const k = this.k;
    if (this.minorPermutations === undefined) {
      this.minorPermutations = [];
      const build = (prefix: number[], rest: number[], parity: number): void => {
        if (rest.length === 0) {
          this.minorPermutations?.push({ order: prefix, parity });
          return;
        }
        rest.forEach((value, position) => {
          build([...prefix, value], rest.filter((_, other) => other !== position), position % 2 === 0 ? parity : -parity);
        });
      };
      build([], Array.from({ length: k - 1 }, (_, index) => index), 1);
    }
    const values = new Float64Array(k);
    const magnitudes = new Float64Array(k);
    for (let column = 0; column < k; column++) {
      const columns: number[] = [];
      for (let other = 0; other < k; other++) {
        if (other !== column) {
          columns.push(other);
        }
      }
      let value = 0;
      let magnitude = 0;
      for (const { order, parity } of this.minorPermutations) {
        let product: number = parity;
        for (let row = 0; row < k - 1; row++) {
          product *= this.rows[ids[row] * k + columns[order[row]]];
        }
        value += product;
        magnitude += Math.abs(product);
      }
      const sign = column % 2 === 0 ? 1 : -1;
      values[column] = sign * value;
      magnitudes[column] = magnitude;
    }
    return { values, magnitudes };
  }

  /** Exact sign of `det[row first; ray ids]`, filtered through the ray's cached cofactors. */
  raySign(first: number, ray: Ray): number {
    if (ray.ids.includes(first)) {
      return 0;
    }
    const k = this.k;
    let value = 0;
    let magnitude = 0;
    for (let column = 0; column < k; column++) {
      const x = this.rows[first * k + column];
      value += x * ray.cofactors[column];
      magnitude += Math.abs(x) * ray.magnitudes[column];
    }
    if (
      Number.isFinite(value) &&
      Number.isFinite(magnitude) &&
      magnitude > TINY &&
      Math.abs(value) > Number.EPSILON * 64 * magnitude
    ) {
      return value > 0 ? 1 : -1;
    }
    return this.detSign(first, ray.ids);
  }

  /** Row id of the unit vector along `axis` (an orthant facet). */
  axisId(axis: number): number {
    return this.pointCount + axis;
  }

  /** Exact sign of the determinant of rows `[first, ...rest]`. */
  detSign(first: number, rest: readonly number[]): number {
    if (rest.includes(first)) {
      return 0;
    }
    const k = this.k;
    const rows = this.rows;
    let value = 0;
    let magnitude = 0;
    for (const { order, parity } of this.permutations) {
      let product = parity * rows[first * k + order[0]];
      for (let row = 1; row < k; row++) {
        product *= rows[rest[row - 1] * k + order[row]];
      }
      value += product;
      magnitude += Math.abs(product);
    }
    if (
      Number.isFinite(value) &&
      Number.isFinite(magnitude) &&
      magnitude > TINY &&
      Math.abs(value) > Number.EPSILON * (this.permutations.length + 8) * 4 * magnitude
    ) {
      return value > 0 ? 1 : -1;
    }
    if (magnitude === 0) {
      return 0;
    }
    const terms: number[][] = [];
    for (const { order, parity } of this.permutations) {
      const term = [parity * rows[first * k + order[0]]];
      for (let row = 1; row < k; row++) {
        term.push(rows[rest[row - 1] * k + order[row]]);
      }
      terms.push(term);
    }
    return signOfProducts(terms);
  }
}

/** An extreme ray: `d` row ids, the orientation, and cached cofactors for filtered signs. */
interface Ray {
  ids: number[];
  orientation: number;
  cofactors: Float64Array;
  magnitudes: Float64Array;
}

/** A pointed polyhedral cone: facets `(row id, side)` and extreme rays. */
interface Cone {
  facets: { id: number; side: number }[];
  rays: Ray[];
}

function combinations(count: number, size: number): number[][] {
  const result: number[][] = [];
  const current: number[] = [];
  const recurse = (start: number): void => {
    if (current.length === size) {
      result.push([...current]);
      return;
    }
    for (let index = start; index < count; index++) {
      current.push(index);
      recurse(index + 1);
      current.pop();
    }
  };
  recurse(0);
  return result;
}

/** Builds the cone with the given facets: enumerates extreme rays exactly and drops redundant facets. */
function makeCone(space: ConeSpace, facets: readonly { id: number; side: number }[]): Cone {
  const k = space.k;
  const rays: Ray[] = [];
  const incidence: number[] = new Array(facets.length).fill(0);
  for (const combination of combinations(facets.length, k - 1)) {
    const ids = combination.map((index) => facets[index].id);
    let independent = false;
    for (let axis = 0; axis < k && !independent; axis++) {
      independent = space.detSign(space.axisId(axis), ids) !== 0;
    }
    if (!independent) {
      continue;
    }
    let positive = true;
    let negative = true;
    const zero: number[] = [];
    for (let index = 0; index < facets.length; index++) {
      const sign = facets[index].side * space.detSign(facets[index].id, ids);
      if (sign > 0) {
        negative = false;
      } else if (sign < 0) {
        positive = false;
      } else {
        zero.push(index);
      }
      if (!positive && !negative) {
        break;
      }
    }
    if (!positive && !negative) {
      continue;
    }
    const cofactors = space.cofactors(ids);
    rays.push({
      ids,
      orientation: positive ? 1 : -1,
      cofactors: cofactors.values,
      magnitudes: cofactors.magnitudes,
    });
    for (const index of zero) {
      incidence[index]++;
    }
  }
  return { facets: facets.filter((_, index) => incidence[index] >= k - 1), rays };
}

/**
 * The cone `parent ∩ {side · N_plane · x ≥ 0}` for a plane crossing `parent`, computed
 * incrementally: parent rays on the closed side are kept, and new rays lie on the new facet and
 * `d − 1` parent facets. Facets left with fewer than `d` incident rays are dropped.
 */
function splitCone(space: ConeSpace, parent: Cone, plane: number, side: number): Cone {
  const k = space.k;
  const rays: Ray[] = [];
  for (const ray of parent.rays) {
    if (side * ray.orientation * space.raySign(plane, ray) >= 0) {
      rays.push(ray);
    }
  }
  const facets = [...parent.facets, { id: plane, side }];
  for (const combination of combinations(parent.facets.length, k - 2)) {
    const ids = [...combination.map((index) => parent.facets[index].id), plane];
    let independent = false;
    for (let axis = 0; axis < k && !independent; axis++) {
      independent = space.detSign(space.axisId(axis), ids) !== 0;
    }
    if (!independent) {
      continue;
    }
    const cofactors = space.cofactors(ids);
    const ray: Ray = { ids, orientation: 1, cofactors: cofactors.values, magnitudes: cofactors.magnitudes };
    let positive = true;
    let negative = true;
    for (const facet of parent.facets) {
      const sign = facet.side * space.raySign(facet.id, ray);
      if (sign > 0) {
        negative = false;
      } else if (sign < 0) {
        positive = false;
      }
      if (!positive && !negative) {
        break;
      }
    }
    if (!positive && !negative) {
      continue;
    }
    ray.orientation = positive ? 1 : -1;
    rays.push(ray);
  }
  const kept = facets.filter((facet) => {
    let incident = 0;
    for (const ray of rays) {
      if (space.raySign(facet.id, ray) === 0) {
        incident++;
        if (incident >= k - 1) {
          return true;
        }
      }
    }
    return false;
  });
  return { facets: kept, rays };
}

/** Side of data hyperplane `index` at each ray of `cone`: 1 (closed positive), -1 (closed negative), 0 (crossing). */
function classifyPoint(space: ConeSpace, cone: Cone, index: number): number {
  let positive = false;
  let negative = false;
  for (const ray of cone.rays) {
    const sign = ray.orientation * space.raySign(index, ray);
    if (sign > 0) {
      positive = true;
    } else if (sign < 0) {
      negative = true;
    }
    if (positive && negative) {
      return 0;
    }
  }
  return negative ? -1 : 1;
}

/** A canonical subset: sorted point indices, with a next-level structure when large. */
interface Canonical {
  indices: Int32Array;
  next: LevelStructure | undefined;
}

/** A face of a node's cutting: its canonical subset and the subtree over its crossing points. */
interface Face {
  canonical: Canonical;
  child: TreeNode | undefined;
}

/** Binary space partition of a node's cell by its sample hyperplanes. */
type Bsp = { plane: number; positive: Bsp; negative: Bsp } | { face: Face };

/** A cutting-tree node: an internal node (BSP over faces) or a leaf (explicit points). */
type TreeNode = { bsp: Bsp } | { leaf: Int32Array };

/** A one-level cutting tree over a subset, for halfspace level `level`. */
interface LevelStructure {
  level: number;
  size: number;
  /** Indexed by orthant code (bit `axis` set when the orthant's coordinate is negative). */
  orthants: Face[];
}

/** A closed query halfspace given by exact predicates. */
interface Halfspace {
  /** Exact sign of `N_p · q` for data point `p` (≥ 0 means inside). */
  side(index: number): number;
  /** Sign of each coordinate of the perturbed dual point `q'` (0 allowed except the last). */
  orthant: number;
}

function treeSort(values: number[]): Int32Array {
  return Int32Array.from(values).sort();
}

/** The multilevel cutting tree (polylogarithmic simplex queries). */
export class CuttingPartitionTree<T = Point> implements SimplexRangeSearch<T> {
  readonly dimensions: number;
  readonly leafSize: number;
  readonly sampleSize: number;
  /** Work counted by the most recent `query` or `count`. */
  lastQueryStatistics: CuttingTreeQueryStatistics = { nodes: 0, canonical: 0, pointTests: 0 };
  private readonly points: Vector[];
  private readonly values: T[];
  private readonly space: ConeSpace;
  private readonly root: LevelStructure | undefined;
  private readonly levels: number;
  private readonly duplicates: Map<string, number[]>;
  private readonly fallback: PartitionTree<number>;

  constructor(points: readonly CuttingPoint<T>[], options?: CuttingTreeOptions<T>);
  constructor(points: readonly Point[], values: readonly T[], options?: CuttingTreeOptions<T>);
  constructor(
    points: readonly CuttingPoint<T>[],
    valuesOrOptions?: readonly T[] | CuttingTreeOptions<T>,
    maybeOptions?: CuttingTreeOptions<T>,
  ) {
    const options = (Array.isArray(valuesOrOptions) ? maybeOptions : valuesOrOptions) as
      | CuttingTreeOptions<T>
      | undefined;
    const parsed = parseConstruction(points, valuesOrOptions, maybeOptions);
    this.dimensions = parsed.dimensions;
    this.points = parsed.points;
    this.values = parsed.values;
    this.leafSize = options?.leafSize ?? 8;
    if (!Number.isInteger(this.leafSize) || this.leafSize < 1) {
      throw new RangeError("leafSize must be a positive integer");
    }
    this.sampleSize = options?.sampleSize ?? (this.dimensions === 2 ? 3 : 2);
    if (!Number.isInteger(this.sampleSize) || this.sampleSize < 1) {
      throw new RangeError("sampleSize must be a positive integer");
    }
    this.levels = this.dimensions + 1;
    this.space = new ConeSpace(this.points, this.dimensions);
    this.duplicates = new Map();
    this.points.forEach((point, index) => {
      const key = point.join(",");
      const list = this.duplicates.get(key);
      if (list === undefined) {
        this.duplicates.set(key, [index]);
      } else {
        list.push(index);
      }
    });
    this.fallback = new PartitionTree<number>(this.points, this.points.map((_, index) => index), {
      dimensions: this.dimensions,
    });
    this.root =
      this.points.length === 0
        ? undefined
        : this.buildLevel(0, this.points.map((_, index) => index));
  }

  get size(): number {
    return this.points.length;
  }

  // ---------------------------------------------------------------- construction

  private orthantCones: Cone[] = [];

  private orthantCone(code: number): Cone {
    const cached = this.orthantCones[code];
    if (cached !== undefined) {
      return cached;
    }
    const facets: { id: number; side: number }[] = [];
    for (let axis = 0; axis < this.space.k; axis++) {
      facets.push({ id: this.space.axisId(axis), side: code & (1 << axis) ? -1 : 1 });
    }
    const cone = makeCone(this.space, facets);
    this.orthantCones[code] = cone;
    return cone;
  }

  private buildLevel(level: number, subset: number[]): LevelStructure {
    const orthants: Face[] = [];
    for (let code = 0; code < 1 << this.space.k; code++) {
      const cone = this.orthantCone(code);
      const positive: number[] = [];
      const crossing: number[] = [];
      for (const index of subset) {
        const side = classifyPoint(this.space, cone, index);
        if (side > 0) {
          positive.push(index);
        } else if (side === 0) {
          crossing.push(index);
        }
      }
      orthants.push({
        canonical: this.makeCanonical(level, positive),
        child: crossing.length === 0 ? undefined : this.buildNode(level, cone, crossing),
      });
    }
    return { level, size: subset.length, orthants };
  }

  private makeCanonical(level: number, indices: number[]): Canonical {
    const sorted = treeSort(indices);
    const next =
      level + 1 < this.levels && sorted.length > this.leafSize
        ? this.buildLevel(level + 1, indices)
        : undefined;
    return { indices: sorted, next };
  }

  private sampleKeys(subset: readonly number[]): Uint32Array {
    const dimensions = this.dimensions;
    const min = new Array(dimensions).fill(Number.POSITIVE_INFINITY);
    const max = new Array(dimensions).fill(Number.NEGATIVE_INFINITY);
    for (const index of subset) {
      for (let axis = 0; axis < dimensions; axis++) {
        min[axis] = Math.min(min[axis], this.points[index][axis]);
        max[axis] = Math.max(max[axis], this.points[index][axis]);
      }
    }
    const keys = new Uint32Array(subset.length);
    subset.forEach((index, position) => {
      const unit = this.points[index].map((value, axis) =>
        max[axis] > min[axis] ? (value - min[axis]) / (max[axis] - min[axis]) : 0.5);
      keys[position] = dimensions === 2 ? hilbertIndex(unit[0], unit[1]) : mortonIndex3(unit[0], unit[1], unit[2]);
    });
    return keys;
  }

  private buildNode(level: number, cone: Cone, crossing: number[]): TreeNode {
    if (crossing.length <= this.leafSize) {
      return { leaf: treeSort(crossing) };
    }
    const sample = systematicSample(crossing, this.sampleKeys(crossing), this.sampleSize);
    type Piece = { cone: Cone; positive: number[]; crossing: number[] };
    const split = (piece: Piece, index: number): Bsp => {
      if (index === sample.length || !piece.crossing.includes(sample[index])) {
        if (index === sample.length) {
          return {
            face: {
              canonical: this.makeCanonical(level, piece.positive),
              child: piece.crossing.length === 0 ? undefined : this.buildNode(level, piece.cone, piece.crossing),
            },
          };
        }
        return split(piece, index + 1);
      }
      const plane = sample[index];
      const sides = [1, -1].map((side): Piece => {
        const child = splitCone(this.space, piece.cone, plane, side);
        const positive = [...piece.positive];
        const remaining: number[] = [];
        for (const point of piece.crossing) {
          const result = classifyPoint(this.space, child, point);
          if (result > 0) {
            positive.push(point);
          } else if (result === 0) {
            remaining.push(point);
          }
        }
        return { cone: child, positive, crossing: remaining };
      });
      return { plane, positive: split(sides[0], index + 1), negative: split(sides[1], index + 1) };
    };
    return { bsp: split({ cone, positive: [], crossing }, 0) };
  }

  // ---------------------------------------------------------------- queries

  /** Halfspaces of a proper simplex, or undefined for a degenerate query. */
  private halfspaces(simplex: readonly Point[]): Halfspace[] | undefined {
    const vertices: Vector[] = [];
    for (let index = 0; index < simplex.length; index++) {
      const vertex = readPoint(simplex[index], this.dimensions, `simplex[${index}]`);
      if (!vertices.some((existing) => existing.every((value, axis) => value === vertex[axis]))) {
        vertices.push(vertex);
      }
    }
    if (this.dimensions === 2) {
      const hull = hull2D(vertices);
      if (hull.length !== 3) {
        return undefined;
      }
      return [0, 1, 2].map((edge) => edgeHalfspace(this.points, hull[edge], hull[(edge + 1) % 3]));
    }
    if (vertices.length !== 4) {
      return undefined;
    }
    const orientation = orient3d(vertices[0], vertices[1], vertices[2], vertices[3]);
    if (orientation === 0) {
      return undefined;
    }
    return [0, 1, 2, 3].map((omit) => {
      const face = vertices.filter((_, index) => index !== omit);
      // The omitted vertex is inside, so orient the face accordingly.
      const sign = orient3d(face[0], face[1], face[2], vertices[omit]);
      return faceHalfspace(this.points, face[0], face[1], face[2], sign);
    });
  }

  private traverse(
    simplex: readonly Point[],
    report: ((indices: ArrayLike<number>) => void) | undefined,
  ): number {
    if (!Array.isArray(simplex) || simplex.length === 0) {
      throw new RangeError("simplex must contain at least one vertex");
    }
    const statistics: CuttingTreeQueryStatistics = { nodes: 0, canonical: 0, pointTests: 0 };
    this.lastQueryStatistics = statistics;
    const halfspaces = this.halfspaces(simplex);
    if (halfspaces === undefined) {
      return this.degenerate(simplex, report, statistics);
    }
    if (this.root === undefined) {
      return 0;
    }
    let total = 0;
    const found: number[] = [];
    const inside = (index: number, from: number): boolean => {
      statistics.pointTests++;
      for (let level = from; level < halfspaces.length; level++) {
        if (halfspaces[level].side(index) < 0) {
          return false;
        }
      }
      return true;
    };
    const testList = (indices: Int32Array, from: number): void => {
      for (const index of indices) {
        if (inside(index, from)) {
          total++;
          if (report !== undefined) {
            found.push(index);
          }
        }
      }
    };
    const visitLevel = (structure: LevelStructure): void => {
      const level = structure.level;
      const halfspace = halfspaces[level];
      let face: Face | undefined = structure.orthants[halfspace.orthant];
      while (face !== undefined) {
        statistics.nodes++;
        const canonical = face.canonical;
        if (canonical.indices.length > 0) {
          statistics.canonical++;
          if (level + 1 === halfspaces.length) {
            total += canonical.indices.length;
            if (report !== undefined) {
              for (const index of canonical.indices) {
                found.push(index);
              }
            }
          } else if (canonical.next !== undefined) {
            visitLevel(canonical.next);
          } else {
            testList(canonical.indices, level + 1);
          }
        }
        const child: TreeNode | undefined = face.child;
        if (child === undefined) {
          break;
        }
        if ("leaf" in child) {
          testList(child.leaf, level);
          break;
        }
        let bsp: Bsp = child.bsp;
        while ("plane" in bsp) {
          // Symbolic perturbation: a data hyperplane through q counts q on its positive side.
          bsp = halfspace.side(bsp.plane) >= 0 ? bsp.positive : bsp.negative;
        }
        face = bsp.face;
      }
    };
    visitLevel(this.root);
    if (report !== undefined) {
      found.sort((a, b) => a - b);
      report(found);
    }
    return total;
  }

  /** Points and other degenerate hulls: exact hashing for a single point, the kd-tree otherwise. */
  private degenerate(
    simplex: readonly Point[],
    report: ((indices: ArrayLike<number>) => void) | undefined,
    statistics: CuttingTreeQueryStatistics,
  ): number {
    const first = readPoint(simplex[0], this.dimensions, "simplex[0]");
    if (simplex.every((vertex) => vertex.every((value, axis) => value === first[axis]))) {
      const matches = this.duplicates.get(first.join(",")) ?? [];
      statistics.pointTests += matches.length;
      report?.(matches);
      return matches.length;
    }
    if (report === undefined) {
      return this.fallback.count(simplex);
    }
    const matches = this.fallback.query(simplex);
    report(matches);
    return matches.length;
  }

  query(simplex: readonly Point[]): T[] {
    let result: T[] = [];
    this.traverse(simplex, (indices) => {
      result = Array.from(indices, (index) => this.values[index]);
    });
    return result;
  }

  count(simplex: readonly Point[]): number {
    return this.traverse(simplex, undefined);
  }

  /** Faces and stored indices over all levels. */
  storage(): CuttingTreeStorage {
    const result: CuttingTreeStorage = {
      faces: 0,
      storedIndices: 0,
      structures: 0,
      byLevel: Array.from({ length: this.levels }, () => ({ faces: 0, storedIndices: 0, structures: 0 })),
    };
    if (this.root === undefined) {
      return result;
    }
    const structures: LevelStructure[] = [this.root];
    while (structures.length > 0) {
      const structure = structures.pop() as LevelStructure;
      const level = result.byLevel[structure.level];
      result.structures++;
      level.structures++;
      const faces: Face[] = [...structure.orthants];
      while (faces.length > 0) {
        const face = faces.pop() as Face;
        result.faces++;
        level.faces++;
        result.storedIndices += face.canonical.indices.length;
        level.storedIndices += face.canonical.indices.length;
        if (face.canonical.next !== undefined) {
          structures.push(face.canonical.next);
        }
        const child = face.child;
        if (child === undefined) {
          continue;
        }
        if ("leaf" in child) {
          result.storedIndices += child.leaf.length;
          level.storedIndices += child.leaf.length;
          continue;
        }
        const stack: Bsp[] = [child.bsp];
        while (stack.length > 0) {
          const bsp = stack.pop() as Bsp;
          if ("plane" in bsp) {
            stack.push(bsp.positive, bsp.negative);
          } else {
            faces.push(bsp.face);
          }
        }
      }
    }
    return result;
  }

  // ---------------------------------------------------------------- validation

  /**
   * Recomputes every cell exactly (replaying the orthant cones and BSP splits) and checks that
   * each face's canonical subset is exactly the points of its parent's crossing set that lie on
   * the closed positive side, that child subtrees and leaves hold exactly the crossing points,
   * that BSP planes cross the cell they split, and that secondary structures cover their
   * canonical subsets. Integer-exact, so it has no floating-point false failures.
   */
  validate(): true | string {
    if (this.values.length !== this.points.length) {
      return "values and points have different lengths";
    }
    if (this.points.length === 0) {
      return this.root === undefined ? true : "empty tree has a root";
    }
    if (this.root === undefined) {
      return "tree has points but no root";
    }
    try {
      this.validateLevel(this.root, 0, this.points.map((_, index) => index));
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
    return true;
  }

  private validateLevel(structure: LevelStructure, level: number, subset: number[]): void {
    if (structure === null || typeof structure !== "object" || structure.level !== level) {
      throw new Error(`level structure ${level} is malformed`);
    }
    if (structure.size !== subset.length) {
      throw new Error(`level ${level} structure size is stale`);
    }
    if (!Array.isArray(structure.orthants) || structure.orthants.length !== 1 << this.space.k) {
      throw new Error(`level ${level} structure has the wrong number of orthants`);
    }
    structure.orthants.forEach((face, code) => {
      const cone = this.orthantCone(code);
      this.validateFace(face, level, cone, subset);
    });
  }

  private validateFace(face: Face, level: number, cone: Cone, candidates: readonly number[]): void {
    const positive: number[] = [];
    const crossing: number[] = [];
    for (const index of candidates) {
      const side = classifyPoint(this.space, cone, index);
      if (side > 0) {
        positive.push(index);
      } else if (side === 0) {
        crossing.push(index);
      }
    }
    this.validateCanonical(face, level, positive);
    this.validateChild(face.child, level, cone, crossing);
  }

  private validateCanonical(face: Face, level: number, expected: number[]): void {
    const canonical = face?.canonical;
    if (canonical === undefined || !(canonical.indices instanceof Int32Array)) {
      throw new Error(`level ${level} face is malformed`);
    }
    if (!sameSorted(canonical.indices, expected)) {
      throw new Error(`level ${level} canonical subset is stale`);
    }
    const needsNext = level + 1 < this.levels && expected.length > this.leafSize;
    if (needsNext !== (canonical.next !== undefined)) {
      throw new Error(`level ${level} canonical subset has the wrong secondary structure`);
    }
    if (canonical.next !== undefined) {
      this.validateLevel(canonical.next, level + 1, expected);
    }
  }

  private validateChild(child: TreeNode | undefined, level: number, cone: Cone, crossing: number[]): void {
    if (crossing.length === 0) {
      if (child !== undefined) {
        throw new Error(`level ${level} face without crossing points has a subtree`);
      }
      return;
    }
    if (child === undefined || child === null) {
      throw new Error(`level ${level} crossing points have no subtree`);
    }
    if ("leaf" in child) {
      if (crossing.length > this.leafSize || !sameSorted(child.leaf, crossing)) {
        throw new Error(`level ${level} leaf is stale`);
      }
      return;
    }
    if (crossing.length <= this.leafSize) {
      throw new Error(`level ${level} small node is not a leaf`);
    }
    // Replay the BSP: each split plane must cross the piece it splits.
    const stack: { bsp: Bsp; cone: Cone; positive: number[]; crossing: number[]; depth: number }[] = [
      { bsp: child.bsp, cone, positive: [], crossing, depth: 0 },
    ];
    while (stack.length > 0) {
      const item = stack.pop() as (typeof stack)[number];
      const bsp = item.bsp;
      if (bsp === null || typeof bsp !== "object") {
        throw new Error(`level ${level} partition is malformed`);
      }
      if ("plane" in bsp) {
        if (!item.crossing.includes(bsp.plane) || item.depth >= this.sampleSize) {
          throw new Error(`level ${level} split plane does not cross its cell`);
        }
        for (const [side, next] of [[1, bsp.positive], [-1, bsp.negative]] as const) {
          const childCone = splitCone(this.space, item.cone, bsp.plane, side);
          const positive = [...item.positive];
          const remaining: number[] = [];
          for (const point of item.crossing) {
            const result = classifyPoint(this.space, childCone, point);
            if (result > 0) {
              positive.push(point);
            } else if (result === 0) {
              remaining.push(point);
            }
          }
          stack.push({ bsp: next, cone: childCone, positive, crossing: remaining, depth: item.depth + 1 });
        }
        continue;
      }
      if (item.crossing.length >= crossing.length) {
        throw new Error(`level ${level} node makes no progress`);
      }
      this.validateCanonical(bsp.face, level, item.positive.sort((a, b) => a - b));
      this.validateChild(bsp.face.child, level, item.cone, item.crossing);
    }
  }
}

function sameSorted(stored: ArrayLike<number>, expected: readonly number[]): boolean {
  if (stored.length !== expected.length) {
    return false;
  }
  const sorted = [...expected].sort((a, b) => a - b);
  for (let index = 0; index < sorted.length; index++) {
    if (stored[index] !== sorted[index]) {
      return false;
    }
  }
  return true;
}

/** Strict convex hull (counter-clockwise, exact orientation). */
function hull2D(points: readonly Vector[]): Vector[] {
  if (points.length <= 2) {
    return [...points];
  }
  const sorted = [...points].sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const chain = (input: readonly Vector[]): Vector[] => {
    const result: Vector[] = [];
    for (const point of input) {
      while (result.length >= 2 && orient2d(result[result.length - 2], result[result.length - 1], point) <= 0) {
        result.pop();
      }
      result.push(point);
    }
    result.pop();
    return result;
  };
  return [...chain(sorted), ...chain([...sorted].reverse())];
}

/** Orthant code of the perturbed dual point from coordinate signs (last coordinate never 0). */
function orthantCode(signs: readonly number[]): number {
  let code = 0;
  signs.forEach((sign, axis) => {
    if (sign < 0) {
      code |= 1 << axis;
    }
  });
  return code;
}

/** Closed halfplane to the left of the directed edge `a → b`: `orient2d(a, b, p) ≥ 0`. */
function edgeHalfspace(points: readonly Vector[], a: Vector, b: Vector): Halfspace {
  // N_p · q = orient2d(a, b, p) for q = (a_y − b_y, b_x − a_x, a_y b_x − a_x b_y).
  const last = signOfProducts([[a[1], b[0]], [-a[0], b[1]]]);
  return {
    side: (index) => orient2d(a, b, points[index]),
    orthant: orthantCode([Math.sign(a[1] - b[1]), Math.sign(b[0] - a[0]), last === 0 ? -1 : last]),
  };
}

/** Closed halfspace `sign · orient3d(a, b, c, p) ≥ 0`. */
function faceHalfspace(points: readonly Vector[], a: Vector, b: Vector, c: Vector, sign: number): Halfspace {
  // N_p · q = orient3d(a, b, c, p) for q = (n, n · a), n = (b − a) × (c − a); n · a = det[a, b, c].
  const nx = orient2d([a[1], a[2]], [b[1], b[2]], [c[1], c[2]]);
  const ny = orient2d([a[2], a[0]], [b[2], b[0]], [c[2], c[0]]);
  const nz = orient2d([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]);
  const last = orient3d([0, 0, 0], a, b, c) * sign;
  return {
    side: (index) => orient3d(a, b, c, points[index]) * sign,
    orthant: orthantCode([nx * sign, ny * sign, nz * sign, last === 0 ? -1 : last]),
  };
}

export function buildCuttingPartitionTree<T = Point>(
  points: readonly CuttingPoint<T>[],
  options?: CuttingTreeOptions<T>,
): CuttingPartitionTree<T>;
export function buildCuttingPartitionTree<T = Point>(
  points: readonly Point[],
  values: readonly T[],
  options?: CuttingTreeOptions<T>,
): CuttingPartitionTree<T>;
export function buildCuttingPartitionTree<T = Point>(
  points: readonly CuttingPoint<T>[],
  valuesOrOptions?: readonly T[] | CuttingTreeOptions<T>,
  maybeOptions?: CuttingTreeOptions<T>,
): CuttingPartitionTree<T> {
  return new CuttingPartitionTree<T>(points as never, valuesOrOptions as never, maybeOptions);
}
