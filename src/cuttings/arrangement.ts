import { resolveRandomSource, SeededRandom } from "../core/index.ts";
import type { Point, RandomSource } from "../core/index.ts";
import {
  analyzeCell,
  assertDimension,
  boundsIntersect,
  expandBounds,
  measureOfSimplex,
  planeTolerance,
  planeValue,
  pointInSimplex,
  pointInSimplexInterior,
  readHyperplane,
  readPoint,
  simplexBounds,
  simplexMeasure,
  centroid,
} from "./geometry.ts";
import type { Vector } from "./geometry.ts";
import {
  buildCuttingData,
  buildRegion,
  regionForBounds,
} from "./cutting.ts";
import type { InternalCell } from "./cutting.ts";
import type {
  ArrangementLocation,
  ArrangementLocator,
  CuttingOptions,
  Hyperplane,
} from "./types.ts";

const NODE_R = 2;
const LEAF_SIZE = 12;
const MAX_DEPTH = 32;
const DEFAULT_SEED = 0x37c0772;

interface ArrangementNode {
  region: Vector[];
  cells: InternalCell[];
  children: (ArrangementNode | undefined)[];
}

function classifyInto(
  hyperplanes: readonly Hyperplane[],
  index: number,
  point: readonly number[],
  result: ArrangementLocation,
): void {
  const hyperplane = hyperplanes[index];
  const value = planeValue(hyperplane, point);
  const tolerance = planeTolerance(hyperplane, point);
  if (value > tolerance) {
    result.above.push(index);
  } else if (value < -tolerance) {
    result.below.push(index);
  } else {
    result.on.push(index);
  }
}

function directClassification(
  hyperplanes: readonly Hyperplane[],
  point: readonly number[],
  indices: readonly number[],
  into?: ArrangementLocation,
): ArrangementLocation {
  const result = into ?? { above: [], below: [], on: [] };
  for (const index of indices) {
    classifyInto(hyperplanes, index, point, result);
  }
  return result;
}

function sortLocation(location: ArrangementLocation): ArrangementLocation {
  location.above.sort((a, b) => a - b);
  location.below.sort((a, b) => a - b);
  location.on.sort((a, b) => a - b);
  return location;
}

function buildNode(
  hyperplanes: readonly Hyperplane[],
  indices: readonly number[],
  dimensions: number,
  region: readonly Vector[],
  rng: RandomSource,
  depth: number,
): ArrangementNode | undefined {
  if (indices.length === 0) {
    return undefined;
  }
  const data = buildCuttingData(
    hyperplanes,
    indices,
    NODE_R,
    dimensions,
    region,
    rng,
  );
  const cells = data.cells;
  const children: (ArrangementNode | undefined)[] = [];
  for (const cell of cells) {
    if (cell.crossing.length <= LEAF_SIZE || depth >= MAX_DEPTH) {
      children.push(undefined);
      continue;
    }
    const bounds = simplexBounds(cell.vertices);
    let span = 0;
    for (let axis = 0; axis < dimensions; axis++) {
      span = Math.max(span, bounds.max[axis] - bounds.min[axis]);
    }
    const cellRegion = regionForBounds(
      expandBounds(bounds, Math.max(span * 0.05, 1e-9)),
    );
    children.push(
      buildNode(
        hyperplanes,
        cell.crossing,
        dimensions,
        cellRegion,
        rng,
        depth + 1,
      ),
    );
  }
  return { region: region as Vector[], cells, children };
}

function locateInNode(
  node: ArrangementNode,
  hyperplanes: readonly Hyperplane[],
  point: readonly number[],
  dimensions: number,
  result: ArrangementLocation,
): boolean {
  let cellIndex = -1;
  let cell: InternalCell | undefined;
  for (let index = 0; index < node.cells.length; index++) {
    const candidate = node.cells[index];
    if (pointInSimplex(point, candidate.vertices, dimensions)) {
      cellIndex = index;
      cell = candidate;
      break;
    }
  }
  if (cell === undefined) {
    return false;
  }
  const boundary = new Set(cell.boundary);
  for (const index of cell.above) {
    if (boundary.has(index)) {
      classifyInto(hyperplanes, index, point, result);
    } else {
      result.below.push(index);
    }
  }
  for (const index of cell.below) {
    if (boundary.has(index)) {
      classifyInto(hyperplanes, index, point, result);
    } else {
      result.above.push(index);
    }
  }
  const child = node.children[cellIndex];
  if (
    child !== undefined &&
    locateInNode(child, hyperplanes, point, dimensions, result)
  ) {
    return true;
  }
  for (const index of cell.crossing) {
    classifyInto(hyperplanes, index, point, result);
  }
  return true;
}

function arraysEqual(left: readonly number[], right: readonly number[]): boolean {
  if (left.length !== right.length) {
    return false;
  }
  const sortedLeft = [...left].sort((a, b) => a - b);
  const sortedRight = [...right].sort((a, b) => a - b);
  for (let index = 0; index < sortedLeft.length; index++) {
    if (sortedLeft[index] !== sortedRight[index]) {
      return false;
    }
  }
  return true;
}

function validateNode(
  node: ArrangementNode,
  hyperplanes: readonly Hyperplane[],
  indices: readonly number[],
  dimensions: number,
  depth: number,
): true | string {
  if (node.cells.length === 0) {
    return "arrangement node has no cells";
  }
  const tolerance = Number.EPSILON * 8192;
  let totalMeasure = 0;
  for (let index = 0; index < node.cells.length; index++) {
    const cell = node.cells[index];
    if (cell.vertices.length !== dimensions + 1) {
      return `arrangement cell ${index} is not a simplex`;
    }
    const measure = simplexMeasure(cell.vertices, dimensions);
    if (!(measure > 0)) {
      return `arrangement cell ${index} is degenerate`;
    }
    totalMeasure += measure;
    for (const vertex of cell.vertices) {
      if (!pointInSimplex(vertex, node.region, dimensions)) {
        return `arrangement cell ${index} leaves its region`;
      }
    }
    const analysis = analyzeCell(cell.vertices, hyperplanes, indices);
    if (!arraysEqual(analysis.crossing, cell.crossing)) {
      return `arrangement cell ${index} crossing list is stale`;
    }
    if (!arraysEqual(analysis.above, cell.above)) {
      return `arrangement cell ${index} above list is stale`;
    }
    if (!arraysEqual(analysis.below, cell.below)) {
      return `arrangement cell ${index} below list is stale`;
    }
    if (!arraysEqual(analysis.boundary, cell.boundary)) {
      return `arrangement cell ${index} boundary list is stale`;
    }
    if (cell.crossing.length * NODE_R > indices.length) {
      return `arrangement cell ${index} exceeds the n/r crossing bound`;
    }
    const child = node.children[index];
    if (child !== undefined) {
      if (child.cells.length === 0) {
        return `arrangement cell ${index} has an empty child`;
      }
      const childResult = validateNode(
        child,
        hyperplanes,
        cell.crossing,
        dimensions,
        depth + 1,
      );
      if (childResult !== true) {
        return childResult;
      }
    }
  }
  for (let i = 0; i < node.cells.length; i++) {
    const first = node.cells[i];
    const firstBounds = simplexBounds(first.vertices);
    const firstCentroid = centroid(first.vertices);
    for (let j = i + 1; j < node.cells.length; j++) {
      const second = node.cells[j];
      if (!boundsIntersect(firstBounds, simplexBounds(second.vertices), tolerance)) {
        continue;
      }
      if (
        pointInSimplexInterior(firstCentroid, second.vertices, dimensions) ||
        pointInSimplexInterior(centroid(second.vertices), first.vertices, dimensions)
      ) {
        return `arrangement cells ${i} and ${j} overlap`;
      }
    }
  }
  const regionMeasure = measureOfSimplex(node.region, dimensions);
  if (
    Math.abs(totalMeasure - regionMeasure) >
    Math.max(tolerance, regionMeasure * 1e-7)
  ) {
    return `arrangement at depth ${depth} does not cover its region`;
  }
  return true;
}

/**
 * Hierarchical cuttings over a hyperplane arrangement. Each level rebuilds a
 * `(1/2)`-cutting for the hyperplanes that crossed the selected parent cell,
 * so a point-location query tests only the hyperplanes in the final leaf.
 */
export class HierarchicalCutting implements ArrangementLocator {
  readonly dimensions: number;
  readonly order: number;
  readonly levels: number;
  private readonly hyperplanes: readonly Hyperplane[];
  private readonly root: ArrangementNode | undefined;

  constructor(hyperplanes: readonly Hyperplane[], options?: CuttingOptions) {
    const dimensions = options?.dimensions ?? hyperplanes[0]?.normal.length ?? 2;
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
      this.root = undefined;
      this.levels = 0;
      return;
    }
    const region = buildRegion(this.hyperplanes, dimensions);
    this.root = buildNode(
      this.hyperplanes,
      this.hyperplanes.map((_, index) => index),
      dimensions,
      region,
      rng,
      0,
    );
    this.levels = this.depthOf(this.root);
  }

  private depthOf(node: ArrangementNode | undefined): number {
    if (node === undefined) {
      return 0;
    }
    let depth = 0;
    for (const child of node.children) {
      depth = Math.max(depth, this.depthOf(child) + 1);
    }
    return depth;
  }

  locate(point: Point): ArrangementLocation {
    const target = readPoint(point, this.dimensions);
    const result: ArrangementLocation = { above: [], below: [], on: [] };
    if (this.root === undefined) {
      return result;
    }
    if (!locateInNode(this.root, this.hyperplanes, target, this.dimensions, result)) {
      const fallback: ArrangementLocation = { above: [], below: [], on: [] };
      directClassification(
        this.hyperplanes,
        target,
        this.hyperplanes.map((_, index) => index),
        fallback,
      );
      return sortLocation(fallback);
    }
    return sortLocation(result);
  }

  validate(): true | string {
    if (this.root === undefined) {
      return true;
    }
    return validateNode(
      this.root,
      this.hyperplanes,
      this.hyperplanes.map((_, index) => index),
      this.dimensions,
      0,
    );
  }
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
