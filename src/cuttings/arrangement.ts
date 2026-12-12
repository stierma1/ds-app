import { resolveRandomSource, SeededRandom } from "../core/index.ts";
import type { Point, RandomSource } from "../core/index.ts";
import {
  analyzeCell,
  assertDimension,
  measureOfSimplex,
  readHyperplane,
  readPoint,
  splitSimplexSides,
} from "./geometry.ts";
import type { Vector } from "./geometry.ts";
import { orient3d, planeSign } from "./exact.ts";
import { buildSpatialRegion } from "./cutting.ts";
import {
  classifyLine,
  pick,
  PlanarLines,
  planarRegionLines,
  polygonArea,
  polygonCoordinates,
  polygonVertices,
  splitPolygon,
} from "./planar.ts";
import type { Polygon } from "./planar.ts";
import type {
  ArrangementLocation,
  ArrangementLocator,
  CuttingOptions,
  Hyperplane,
} from "./types.ts";

/** Hyperplanes crossing a leaf; they are tested directly at query time. */
const LEAF_SIZE = 12;
const DEFAULT_SEED = 0x37c0772;

/**
 * One cell of the hierarchy. Every hyperplane that crossed the parent cell appears in exactly
 * one of this node's lists: `positive` / `negative` when the whole closed cell lies strictly on
 * that side, `touching` when the hyperplane meets the cell's boundary without crossing it
 * (re-tested at query time), or — at a leaf — `crossing`.
 */
interface HierarchyNode {
  /**
   * 2D: the cell as a polygon of supporting lines. 3D cells are not stored (their tetrahedra
   * fragment with depth); `validate` recomputes them top-down from the splits.
   */
  polygon: Polygon | undefined;
  positive: number[];
  negative: number[];
  touching: number[];
  /** Crossing hyperplanes; non-empty only at leaves. */
  crossing: number[];
  /** Hyperplane splitting an internal node, or -1 at a leaf. */
  split: number;
  plus: HierarchyNode | undefined;
  minus: HierarchyNode | undefined;
}

interface Classification {
  crossing: number[];
  positive: number[];
  negative: number[];
  touching: number[];
}

function classifyPlanar(
  lines: PlanarLines,
  polygon: Polygon,
  candidates: readonly number[],
): Classification {
  const vertices = polygonVertices(polygon);
  const result: Classification = { crossing: [], positive: [], negative: [], touching: [] };
  for (const index of candidates) {
    const classification = classifyLine(lines, vertices, index);
    if (classification.crossing) {
      result.crossing.push(index);
    } else if (classification.touching) {
      result.touching.push(index);
    } else if (classification.below) {
      result.positive.push(index);
    } else {
      result.negative.push(index);
    }
  }
  return result;
}

/**
 * Floating-point classification for 3D cells. The touching band is widened well beyond the
 * rounding error of computed vertices, so every hyperplane that is not provably clear of the
 * cell is re-tested exactly at query time.
 */
function classifySpatial(
  hyperplanes: readonly Hyperplane[],
  tetrahedra: readonly Vector[][],
  candidates: readonly number[],
): Classification {
  const vertices: Vector[] = [];
  for (const tetrahedron of tetrahedra) {
    vertices.push(...tetrahedron);
  }
  const analysis = analyzeCell(vertices, hyperplanes, candidates, 1024);
  const touching = new Set(analysis.boundary);
  return {
    crossing: analysis.crossing,
    positive: analysis.below.filter((index) => !touching.has(index)),
    negative: analysis.above.filter((index) => !touching.has(index)),
    touching: analysis.boundary,
  };
}

function makeNode(classification: Classification, polygon: Polygon | undefined): HierarchyNode {
  return {
    polygon,
    positive: classification.positive,
    negative: classification.negative,
    touching: classification.touching,
    crossing: classification.crossing,
    split: -1,
    plus: undefined,
    minus: undefined,
  };
}

function sameSet(left: readonly number[], right: readonly number[]): boolean {
  if (left.length !== right.length) {
    return false;
  }
  const sortedLeft = [...left].sort((a, b) => a - b);
  const sortedRight = [...right].sort((a, b) => a - b);
  return sortedLeft.every((value, index) => value === sortedRight[index]);
}

/**
 * Point location in a hyperplane arrangement by a hierarchy of nested cuttings: a binary
 * space partition whose every cell is split by a random hyperplane crossing it, until at most
 * 12 hyperplanes cross a leaf. Each node records, among the hyperplanes crossing its parent,
 * those lying entirely on one side of it, so `locate` accumulates the classification along one
 * root-to-leaf path and tests directly only the hyperplanes touching or crossing that path's
 * cells. Child selection uses the exact sign of the splitting hyperplane at the query point.
 *
 * In the plane cells are convex polygons with symbolic vertices (exact); the expected depth is
 * `O(log n)` and the hierarchy stores `O(n²)` entries in total. In 3D cells are lists of
 * tetrahedra with floating-point vertices and a widened touching band.
 */
export class HierarchicalCutting implements ArrangementLocator {
  readonly dimensions: number;
  /** Number of hyperplanes. */
  readonly order: number;
  /** Depth of the hierarchy (0 when empty). */
  readonly levels: number;
  private readonly hyperplanes: readonly Hyperplane[];
  private readonly lines: PlanarLines | undefined;
  private readonly region: Vector[] | undefined;
  private readonly root: HierarchyNode | undefined;

  constructor(hyperplanes: readonly Hyperplane[], options?: CuttingOptions) {
    if (!Array.isArray(hyperplanes)) {
      throw new TypeError("hyperplanes must be an array");
    }
    const dimensions = options?.dimensions ?? hyperplanes[0]?.normal?.length ?? 2;
    assertDimension(dimensions);
    for (const hyperplane of hyperplanes) {
      readHyperplane(hyperplane, dimensions);
    }
    const rng =
      options?.rng === undefined
        ? new SeededRandom(DEFAULT_SEED)
        : resolveRandomSource(options.rng);
    this.hyperplanes = hyperplanes.map((hyperplane) => ({
      normal: [...hyperplane.normal],
      offset: hyperplane.offset,
    }));
    this.dimensions = dimensions;
    this.order = this.hyperplanes.length;
    if (this.hyperplanes.length === 0) {
      this.lines = undefined;
      this.region = undefined;
      this.root = undefined;
      this.levels = 0;
      return;
    }
    if (dimensions === 2) {
      this.lines = new PlanarLines(this.hyperplanes, planarRegionLines(this.hyperplanes));
      this.region = undefined;
      this.root = this.buildPlanar(this.lines, rng);
    } else {
      this.lines = undefined;
      this.region = buildSpatialRegion(this.hyperplanes);
      this.root = this.buildSpatial(this.region, rng);
    }
    this.levels = this.depthOf(this.root);
  }

  private buildPlanar(lines: PlanarLines, rng: RandomSource): HierarchyNode {
    const all = this.hyperplanes.map((_, index) => index);
    const rootPolygon = lines.regionLines;
    const root = makeNode(classifyPlanar(lines, rootPolygon, all), rootPolygon);
    const stack: HierarchyNode[] = [root];
    while (stack.length > 0) {
      const node = stack.pop() as HierarchyNode;
      if (node.crossing.length <= LEAF_SIZE) {
        continue;
      }
      const split = pick(node.crossing, rng);
      const [plus, minus] = splitPolygon(lines, node.polygon as Polygon, split);
      node.split = split;
      node.plus = makeNode(classifyPlanar(lines, plus, node.crossing), plus);
      node.minus = makeNode(classifyPlanar(lines, minus, node.crossing), minus);
      node.crossing = [];
      stack.push(node.plus, node.minus);
    }
    return root;
  }

  private buildSpatial(region: Vector[], rng: RandomSource): HierarchyNode {
    const all = this.hyperplanes.map((_, index) => index);
    const root = makeNode(classifySpatial(this.hyperplanes, [region], all), undefined);
    const stack: { node: HierarchyNode; tetrahedra: Vector[][] }[] = [{ node: root, tetrahedra: [region] }];
    while (stack.length > 0) {
      const { node, tetrahedra } = stack.pop() as { node: HierarchyNode; tetrahedra: Vector[][] };
      if (node.crossing.length <= LEAF_SIZE) {
        continue;
      }
      const split = pick(node.crossing, rng);
      const { plus, minus } = this.splitPieces(tetrahedra, split);
      if (plus.length === 0 && minus.length === 0) {
        continue;
      }
      // The splitting plane bounds both children, so it is re-tested rather than recursed on.
      const candidates = node.crossing.filter((index) => index !== split);
      node.split = split;
      node.crossing = [];
      for (const [pieces, positive] of [[plus, true], [minus, false]] as const) {
        if (pieces.length === 0) {
          continue;
        }
        const classification = classifySpatial(this.hyperplanes, pieces, candidates);
        classification.touching.push(split);
        const child = makeNode(classification, undefined);
        if (positive) {
          node.plus = child;
        } else {
          node.minus = child;
        }
        stack.push({ node: child, tetrahedra: pieces });
      }
    }
    return root;
  }

  /** Splits a 3D cell (a list of tetrahedra) by hyperplane `split` into its two closed sides. */
  private splitPieces(tetrahedra: readonly Vector[][], split: number): { plus: Vector[][]; minus: Vector[][] } {
    const plus: Vector[][] = [];
    const minus: Vector[][] = [];
    for (const tetrahedron of tetrahedra) {
      const sides = splitSimplexSides(tetrahedron, this.hyperplanes[split], 3);
      plus.push(...sides.positive);
      minus.push(...sides.negative);
    }
    return { plus, minus };
  }

  private depthOf(root: HierarchyNode | undefined): number {
    let depth = 0;
    const stack: [HierarchyNode, number][] = root === undefined ? [] : [[root, 0]];
    while (stack.length > 0) {
      const [node, level] = stack.pop() as [HierarchyNode, number];
      depth = Math.max(depth, level + 1);
      if (node.plus !== undefined) {
        stack.push([node.plus, level + 1]);
      }
      if (node.minus !== undefined) {
        stack.push([node.minus, level + 1]);
      }
    }
    return depth;
  }

  private sign(index: number, point: readonly number[]): number {
    const hyperplane = this.hyperplanes[index];
    return planeSign(hyperplane.normal, hyperplane.offset, point);
  }

  private classifyInto(indices: readonly number[], point: readonly number[], result: ArrangementLocation): void {
    for (const index of indices) {
      const side = this.sign(index, point);
      (side > 0 ? result.above : side < 0 ? result.below : result.on).push(index);
    }
  }

  /** Exact test that the point lies in the closed bounding region of the hierarchy. */
  private inRegion(point: readonly number[]): boolean {
    if (this.lines !== undefined) {
      const lines = this.lines;
      const region = lines.regionLines;
      for (let index = 0; index < 3; index++) {
        const line = region[index];
        const inward = lines.side(line, region[(index + 1) % 3], region[(index + 2) % 3]);
        if (lines.pointSide(line, point) * inward < 0) {
          return false;
        }
      }
      return true;
    }
    const region = this.region as Vector[];
    for (let face = 0; face < 4; face++) {
      const others = region.filter((_, index) => index !== face);
      const opposite = region[face];
      const inward = orient3d(others[0], others[1], others[2], opposite);
      if (orient3d(others[0], others[1], others[2], point) * inward < 0) {
        return false;
      }
    }
    return true;
  }

  /**
   * Classifies the point against every hyperplane with exact signs. `O(log n)` expected node
   * visits in the plane, plus `O(n)` to emit the three lists.
   */
  locate(point: Point): ArrangementLocation {
    const target = readPoint(point, this.dimensions);
    const result: ArrangementLocation = { above: [], below: [], on: [] };
    if (this.root === undefined) {
      return result;
    }
    if (!this.inRegion(target)) {
      this.classifyInto(this.hyperplanes.map((_, index) => index), target, result);
      return sortLocation(result);
    }
    let node: HierarchyNode | undefined = this.root;
    while (node !== undefined) {
      result.above.push(...node.positive);
      result.below.push(...node.negative);
      this.classifyInto(node.touching, target, result);
      if (node.split < 0) {
        this.classifyInto(node.crossing, target, result);
        break;
      }
      const side = this.sign(node.split, target);
      const next: HierarchyNode | undefined = side >= 0 ? node.plus ?? node.minus : node.minus ?? node.plus;
      node = next;
    }
    return sortLocation(result);
  }

  validate(): true | string {
    if (this.root === undefined) {
      return this.order === 0 ? true : "non-empty arrangement has no hierarchy";
    }
    const all = this.hyperplanes.map((_, index) => index);
    interface Frame {
      node: HierarchyNode;
      candidates: readonly number[];
      /** 3D only: the parent's splitting plane, re-tested by the child rather than classified. */
      parentSplit: number;
      /** 3D only: the cell, recomputed from the region and the splits above it. */
      tetrahedra: Vector[][];
      depth: number;
    }
    const stack: Frame[] = [{
      node: this.root,
      candidates: all,
      parentSplit: -1,
      tetrahedra: this.region === undefined ? [] : [this.region],
      depth: 0,
    }];
    while (stack.length > 0) {
      const { node, candidates, parentSplit, tetrahedra, depth } = stack.pop() as Frame;
      let expected: Classification;
      try {
        if (this.lines !== undefined) {
          if (!Array.isArray(node.polygon) || node.polygon.length < 3) {
            return `arrangement cell at depth ${depth} is not a polygon`;
          }
          expected = classifyPlanar(this.lines, node.polygon, candidates);
        } else {
          expected = classifySpatial(
            this.hyperplanes,
            tetrahedra,
            candidates.filter((index) => index !== parentSplit),
          );
          if (parentSplit >= 0) {
            expected.touching.push(parentSplit);
          }
        }
      } catch (error) {
        return `arrangement cell at depth ${depth} is malformed: ${
          error instanceof Error ? error.message : String(error)
        }`;
      }
      const listed = [
        ...node.positive,
        ...node.negative,
        ...node.touching,
        ...(node.split < 0 ? node.crossing : expected.crossing),
      ];
      if (!sameSet(listed, candidates)) {
        return `arrangement cell at depth ${depth} does not account for its parent's hyperplanes`;
      }
      if (!sameSet(node.positive, expected.positive)) {
        return `arrangement cell at depth ${depth} positive list is stale`;
      }
      if (!sameSet(node.negative, expected.negative)) {
        return `arrangement cell at depth ${depth} negative list is stale`;
      }
      if (node.split < 0) {
        if (!sameSet(node.crossing, expected.crossing)) {
          return `arrangement leaf at depth ${depth} crossing list is stale`;
        }
        if (node.crossing.length > LEAF_SIZE || node.plus !== undefined || node.minus !== undefined) {
          return `arrangement leaf at depth ${depth} is malformed`;
        }
        continue;
      }
      if (!expected.crossing.includes(node.split)) {
        return `arrangement cell at depth ${depth} is split by a hyperplane that does not cross it`;
      }
      if (node.crossing.length !== 0) {
        return `internal arrangement cell at depth ${depth} keeps a crossing list`;
      }
      if (this.lines !== undefined) {
        const [plus, minus] = splitPolygon(this.lines, node.polygon as Polygon, node.split);
        if (
          node.plus === undefined ||
          node.minus === undefined ||
          !samePolygon(node.plus.polygon, plus) ||
          !samePolygon(node.minus.polygon, minus)
        ) {
          return `arrangement cell at depth ${depth} children do not match its split`;
        }
        const parent = polygonArea(polygonCoordinates(this.lines, node.polygon as Polygon));
        const first = polygonArea(polygonCoordinates(this.lines, plus));
        const second = polygonArea(polygonCoordinates(this.lines, minus));
        if (
          !(Math.abs(parent.area - first.area - second.area) <=
            parent.error + first.error + second.error)
        ) {
          return `arrangement cell at depth ${depth} is not covered by its children`;
        }
      }
      let childPieces: [Vector[][], Vector[][]] = [[], []];
      if (this.lines === undefined) {
        const { plus, minus } = this.splitPieces(tetrahedra, node.split);
        if ((plus.length > 0) !== (node.plus !== undefined) || (minus.length > 0) !== (node.minus !== undefined)) {
          return `arrangement cell at depth ${depth} children do not match its split`;
        }
        const volume = tetrahedra.reduce((sum, tetrahedron) => sum + measureOfSimplex(tetrahedron, 3), 0);
        const childVolume = [...plus, ...minus].reduce(
          (sum, tetrahedron) => sum + measureOfSimplex(tetrahedron, 3), 0);
        if (!(Math.abs(volume - childVolume) <= volume * 1e-7)) {
          return `arrangement cell at depth ${depth} is not covered by its children`;
        }
        childPieces = [plus, minus];
      }
      for (const [child, pieces] of [[node.plus, childPieces[0]], [node.minus, childPieces[1]]] as const) {
        if (child !== undefined) {
          stack.push({
            node: child,
            candidates: expected.crossing,
            parentSplit: this.lines === undefined ? node.split : -1,
            tetrahedra: pieces,
            depth: depth + 1,
          });
        }
      }
    }
    return true;
  }
}

function samePolygon(left: Polygon | undefined, right: Polygon): boolean {
  return left !== undefined && left.length === right.length &&
    left.every((value, index) => value === right[index]);
}

function sortLocation(location: ArrangementLocation): ArrangementLocation {
  location.above.sort((a, b) => a - b);
  location.below.sort((a, b) => a - b);
  location.on.sort((a, b) => a - b);
  return location;
}

/** Builds a hierarchical point-location structure for an arrangement. */
export function buildArrangementLocator(
  hyperplanes: readonly Hyperplane[],
  options?: CuttingOptions,
): ArrangementLocator {
  return new HierarchicalCutting(hyperplanes, options);
}

/** Alias used by callers that describe the structure rather than the operation. */
export function buildHierarchicalCutting(
  hyperplanes: readonly Hyperplane[],
  options?: CuttingOptions,
): HierarchicalCutting {
  return new HierarchicalCutting(hyperplanes, options);
}
