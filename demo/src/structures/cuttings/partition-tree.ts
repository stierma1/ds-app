/**
 * PHASE 7 — PartitionTree adapter.
 *
 * A partition tree splits the point set by its widest axis at the median; every node owns a
 * bounding box and a subset, and a simplex query prunes by box intersection and tests leaves
 * exactly. The drawing reads the REAL `root` node tree and the real stored points. The split
 * lines are reconstructed from the children's boxes (the library does not store the split
 * coordinate separately), which is exact for this construction because the split axis is the one
 * on which the two child boxes are disjoint.
 */
import { PartitionTree, buildPartitionTree, buildRangeSearch, buildSimplexRangeSearch } from "@ds/cuttings/index.ts";
import type { Point } from "@ds/core/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StaticMethodDescriptor } from "../../registry/types.ts";
import { trimNumber } from "../spatial/shared.ts";
import type { Pt } from "../spatial/spatial-viz.ts";
import {
  TONE,
  createSpatialChart,
  drawPolygon,
  drawScatter,
  drawPolyline,
  leafParam,
  makePointCloud,
  pointsParam,
  readPoints,
  readSimplex,
  recallQuery,
  rememberQuery,
  renderSpatialEmpty,
  simplexParam,
} from "./shared.ts";

interface PartitionNodeView {
  min: number[];
  max: number[];
  size: number;
  indices?: number[];
  left?: PartitionNodeView;
  right?: PartitionNodeView;
}

function rootOf(tree: object): PartitionNodeView | undefined {
  return (tree as unknown as { root?: PartitionNodeView }).root;
}

function storedPoints(tree: object): number[][] {
  const points = (tree as unknown as { points?: number[][] }).points;
  return Array.isArray(points) ? points : [];
}

interface NodeHit {
  node: PartitionNodeView;
  depth: number;
}

function walk(root: PartitionNodeView | undefined, limit = 200): NodeHit[] {
  const out: NodeHit[] = [];
  if (root === undefined) return out;
  const stack: NodeHit[] = [{ node: root, depth: 0 }];
  while (stack.length > 0 && out.length < limit) {
    const item = stack.pop() as NodeHit;
    out.push(item);
    if (item.node.left !== undefined) stack.push({ node: item.node.left, depth: item.depth + 1 });
    if (item.node.right !== undefined) stack.push({ node: item.node.right, depth: item.depth + 1 });
  }
  return out;
}

/** Split axis/coordinate implied by two child boxes, or undefined when they overlap. */
function splitLine(node: PartitionNodeView): { axis: "x" | "y"; at: number; from: number; to: number } | undefined {
  const left = node.left;
  const right = node.right;
  if (left === undefined || right === undefined) return undefined;
  if (left.max[0] <= right.min[0] || right.max[0] <= left.min[0]) {
    const at = left.max[0] <= right.min[0] ? (left.max[0] + right.min[0]) / 2 : (right.max[0] + left.min[0]) / 2;
    return { axis: "x", at, from: node.min[1], to: node.max[1] };
  }
  if (left.max[1] <= right.min[1] || right.max[1] <= left.min[1]) {
    const at = left.max[1] <= right.min[1] ? (left.max[1] + right.min[1]) / 2 : (right.max[1] + left.min[1]) / 2;
    return { axis: "y", at, from: node.min[0], to: node.max[0] };
  }
  return undefined;
}

function builderStatic(
  name: string,
  doc: string,
  build: (points: Point[], leafSize: number) => PartitionTree<unknown>,
): StaticMethodDescriptor {
  return {
    name,
    signature: `${name}(points, options?): PartitionTree<Point>`,
    doc,
    params: [pointsParam, leafParam("3")],
    invoke: (args) => {
      const points = readPoints(args[0]).map((point) => point as Point);
      const leafSize = arg<number>(args, 1, "leafSize");
      const tree = build(points, leafSize);
      rememberQuery(tree, { hits: [], label: "new tree" });
      return tree;
    },
    returnsInstance: true,
  };
}

const factoryParts: StaticMethodDescriptor[] = [
  builderStatic(
    "buildPartitionTree",
    "Build a partition tree over a point array (values default to the points themselves).",
    (points, leafSize) => buildPartitionTree(points, { leafSize }) as unknown as PartitionTree<unknown>,
  ),
  builderStatic(
    "buildRangeSearch",
    "Same constructor under the range-search name.",
    (points, leafSize) => buildRangeSearch(points, { leafSize }) as unknown as PartitionTree<unknown>,
  ),
  builderStatic(
    "buildSimplexRangeSearch",
    "Same constructor under the simplex-range-search name.",
    (points, leafSize) => buildSimplexRangeSearch(points, { leafSize }) as unknown as PartitionTree<unknown>,
  ),
];

export const partitionTree = defineStructure<PartitionTree<unknown>>({
  meta: {
    id: "partition-tree",
    name: "PartitionTree",
    module: "cuttings",
    phase: 7,
    family: "Simplicial partition tree",
    summary:
      "Matousek's partition tree: each node partitions its points into r subsets by a simplex partition, recurses, and answers simplex range queries by pruning bounding boxes — linear space and O(n^{1−1/d}) query time with O(n log n) preprocessing.",
    useCases:
      "Partition trees are the linear-space workhorse for simplex range searching: counting or reporting points inside a triangle, halfplane or tetrahedron in GIS, collision queries in CAD, and database selectivity estimation over multi-dimensional ranges. They are the practical alternative to a cutting hierarchy when memory must stay linear rather than O(n^{1+ε}); the price is a weaker worst-case bound and a query time that depends on the dimension as O(n^{1−1/d}). Compared with a kd-tree, a partition tree's subsets are grouped by a simplex partition rather than axis-aligned cuts, which handles oblique query simplices with fewer false positives; compared with brute force, it avoids scanning every point.",
    complexity: [
      { operation: "build", bound: "O(n log n) expected", note: "median selection on the widest axis, recursively" },
      { operation: "query (simplex)", bound: "O(n^{1−1/d} + k) expected", note: "in 2-D that is O(√n + k); worst case O(n) for adversarial point sets" },
      { operation: "count", bound: "O(n^{1−1/d})", note: "the same traversal without materializing the hits" },
      { operation: "space", bound: "O(n)", note: "points stored once, one bounding box per node" },
      { operation: "validate / size / getters", bound: "O(n) / O(1)" },
    ],
    caveats: [
      "This implementation splits by the widest axis at the median, so it is a bounding-box partition tree rather than a randomized simplicial partition: the subsets are half-spaces, not simplices crossing a hyperplane. The query bound is the kd-tree-style one, not Matousek's r-subset guarantee.",
      "There is no insertion or deletion: the tree is static and must be rebuilt after the point set changes.",
      "Query cost is worst-case sensitive: a long thin query polygon overlapping many boxes degrades toward a scan, which is why the randomized simplicial-partition variants exist.",
      "The drawn split lines are reconstructed from child boxes; the construction's median coordinate is not stored, so a line is omitted when child boxes touch in both axes.",
      "The demo draws only the top levels and the leaf assignments; deeper boxes are summarized in the caption.",
    ],
    tags: ["computational geometry", "range searching", "partition tree", "simplex", "pruning", "static"],
  },
  factory: {
    create(ctx) {
      const points = makePointCloud(ctx.seed, 12).map((point) => point as Point);
      const values = points.map((_, index) => `p${index + 1}`);
      const tree = new PartitionTree<unknown>(points, values, { leafSize: 3 });
      rememberQuery(tree, { hits: [], label: "no query yet" });
      return tree;
    },
    initialState:
      "12 points on a jittered 4×3 grid in a partition tree with leaf size 3, so four leaves and three reconstructed split lines are visible.",
  },
  methods: [
    {
      name: "query",
      signature: "query(simplex): T[]",
      doc: "Values of the points inside the closed simplex, in insertion order.",
      params: [simplexParam],
      invoke: (tree, args) => {
        const simplex = readSimplex(args[0]);
        const hits = tree.query(simplex);
        rememberQuery(tree, { simplex, hits, label: `query(${simplex.length} vertices)` });
        return hits;
      },
      resultKind: "list",
    },
    {
      name: "count",
      signature: "count(simplex): number",
      doc: "Number of points inside the simplex, without materializing them.",
      params: [simplexParam],
      invoke: (tree, args) => {
        const simplex = readSimplex(args[0]);
        const count = tree.count(simplex);
        rememberQuery(tree, { simplex, hits: [], label: `count = ${count}` });
        return count;
      },
      resultKind: "number",
    },
    { name: "size", signature: "get size(): number", doc: "Number of stored points.", invoke: (tree) => tree.size, resultKind: "number" },
    { name: "dimensions", signature: "readonly dimensions: number", doc: "Point dimension inferred at construction.", invoke: (tree) => tree.dimensions, resultKind: "number" },
    { name: "leafSize", signature: "readonly leafSize: number", doc: "Maximum points per leaf.", invoke: (tree) => tree.leafSize, resultKind: "number" },
    { name: "validate", signature: "validate(): true | string", doc: "Check subtree sizes, leaf indices and bounding-box containment.", invoke: (tree) => tree.validate() },
  ],
  statics: factoryParts,
  visualizer: {
    view: "Real partition tree + reconstructed split lines",
    note: "Node boxes and leaf membership are read from the live `root`; split lines are reconstructed from the child boxes (the median coordinate is not stored). The amber polygon is the query simplex and green dots are the returned points.",
    render(host, tree) {
      const root = rootOf(tree);
      const points = storedPoints(tree);
      if (root === undefined || points.length === 0) {
        renderSpatialEmpty(host, "empty partition tree");
        return;
      }
      const query = recallQuery(tree);
      const all: Pt[] = points.map((point) => ({ x: point[0] as number, y: point[1] as number }));
      const queryPoints: Pt[] = (query?.simplex ?? []).map((vertex) => ({ x: vertex[0], y: vertex[1] }));
      const hits = new Set(query?.hits.map((value) => String(value)) ?? []);
      const nodes = walk(root);
      const leaves = nodes.filter((item) => item.node.indices !== undefined);
      const leafSizes = leaves.map((item) => item.node.size);
      const chart = createSpatialChart(host, {
        domain: undefined,
        points: [...all, ...queryPoints],
        caption: `Partition tree · ${tree.size} points · height ${Math.max(...nodes.map((item) => item.depth)) + 1} · ${leaves.length} leaves (size ${Math.min(...leafSizes)}–${Math.max(...leafSizes)}) · leafSize ${tree.leafSize} · ${query?.label ?? "no query"}`,
        minWidth: 620,
      });
      const layer = chart.layer("partition");
      for (const item of [...nodes].sort((a, b) => b.depth - a.depth)) {
        if (item.depth > 3) continue;
        const x = chart.toX(item.node.min[0] as number);
        const y = chart.toY(item.node.max[1] as number);
        const width = Math.max(1, chart.toX(item.node.max[0] as number) - x);
        const height = Math.max(1, chart.toY(item.node.min[1] as number) - y);
        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        rect.setAttribute("x", String(Math.round(x * 10) / 10));
        rect.setAttribute("y", String(Math.round(y * 10) / 10));
        rect.setAttribute("width", String(Math.round(width * 10) / 10));
        rect.setAttribute("height", String(Math.round(height * 10) / 10));
        rect.setAttribute("fill", "none");
        rect.setAttribute("stroke", item.node.indices !== undefined ? TONE.good : TONE.normal);
        rect.setAttribute("stroke-opacity", String(Math.max(0.18, 0.55 - item.depth * 0.1)));
        rect.setAttribute("stroke-width", "1");
        if (item.node.indices === undefined) rect.setAttribute("stroke-dasharray", "4 3");
        layer.append(rect);
        if (item.node.indices !== undefined) {
          const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
          text.setAttribute("x", String(Math.round(x + 4)));
          text.setAttribute("y", String(Math.round(y + 11)));
          text.setAttribute("fill", TONE.good);
          text.setAttribute("font-size", "9");
          text.textContent = `|S|=${item.node.size}`;
          layer.append(text);
        }
      }
      // Reconstructed split lines for the upper levels.
      for (const item of nodes) {
        if (item.depth > 2) continue;
        const split = splitLine(item.node);
        if (split === undefined) continue;
        drawPolyline(chart, {
          points:
            split.axis === "x"
              ? [{ x: split.at, y: split.from }, { x: split.at, y: split.to }]
              : [{ x: split.from, y: split.at }, { x: split.to, y: split.at }],
          tone: "normal",
          dashed: true,
          opacity: 0.5,
        });
      }
      drawScatter(chart, all.map((point, index) => ({
        x: point.x,
        y: point.y,
        label: `p${index + 1}`,
        tone: hits.has(`p${index + 1}`) ? "good" : "normal",
        radius: hits.has(`p${index + 1}`) ? 5 : 3.5,
      })));
      if (queryPoints.length >= 3) {
        drawPolygon(chart, queryPoints.map((point) => [point.x, point.y] as [number, number]), {
          stroke: TONE.hot,
          fill: "rgba(255,180,84,0.06)",
          opacity: 0.95,
          width: 1.6,
          label: `simplex · ${query?.hits.length ?? 0} hit${(query?.hits.length ?? 0) === 1 ? "" : "s"}`,
        });
      }
      chart.legend([
        { label: "node box (depth)", color: TONE.normal, shape: "line" },
        { label: "leaf subset", color: TONE.good, shape: "line" },
        { label: "reconstructed split", color: TONE.normal, shape: "dashed" },
        { label: "query simplex", color: TONE.hot, shape: "dashed" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const root = rootOf(tree);
    const nodes = walk(root);
    const leaves = nodes.filter((item) => item.node.indices !== undefined);
    const leafSizes = leaves.map((item) => item.node.size);
    const query = recallQuery(tree);
    const queryHits = query?.hits.length ?? 0;
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: String(nodes.length === 0 ? 0 : Math.max(...nodes.map((item) => item.depth)) + 1) },
      { label: "leaves", value: String(leaves.length), hint: leafSizes.length === 0 ? "no leaves" : `sizes ${leafSizes.join(", ")}` },
      { label: "leaf size", value: String(tree.leafSize), hint: "split until a node holds at most this many points" },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "internal nodes", value: String(nodes.length - leaves.length), hint: "one bounding box each; O(n) space" },
      { label: "last query", value: query?.label ?? "no query yet", hint: `${queryHits} hit(s)` },
      { label: "drawn depth cap", value: "3", hint: `box count drawn ${Math.min(nodes.filter((item) => item.depth <= 3).length, nodes.length)}` },
      { label: "cost bound", value: `O(n^${trimNumber(1 - 1 / Math.max(1, tree.dimensions))} + k)`, hint: "expected; adversarial sets can degrade to a scan" },
    ];
  },
});
