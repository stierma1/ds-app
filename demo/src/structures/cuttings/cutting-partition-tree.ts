/**
 * PHASE 7 — CuttingPartitionTree adapter.
 *
 * The combination structure: a partition tree whose nodes carry cuttings. Each level structure
 * ("orthant" lists) is a one-level cutting of the dual arrangement, and every face owns a
 * canonical subset of point indices plus a child structure over its crossing points. The drawing
 * reads the REAL levels from `root` and the real point array, so the rectangles are the actual
 * canonical subsets (not a reconstruction), and the point colors follow the leaf the query
 * returned.
 */
import { CuttingPartitionTree, buildCuttingPartitionTree } from "@ds/cuttings/index.ts";
import type { Point } from "@ds/core/index.ts";
import type { StaticMethodDescriptor } from "../../registry/types.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import {
  TONE,
  createSpatialChart,
  drawPolygon,
  drawScatter,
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

interface CanonicalView {
  indices: Int32Array;
  next?: LevelStructureView;
}

interface FaceView {
  canonical: CanonicalView;
}

interface LevelStructureView {
  level: number;
  size: number;
  orthants: FaceView[];
}

interface StorageView {
  faces: number;
  storedIndices: number;
  structures: number;
  byLevel: Array<{ faces: number; storedIndices: number; structures: number }>;
}

function internals(tree: object): { root?: LevelStructureView; points?: number[][]; levels?: number } {
  return tree as unknown as { root?: LevelStructureView; points?: number[][]; levels?: number };
}

const factoryStatics: StaticMethodDescriptor[] = [
  {
    name: "buildCuttingPartitionTree",
    signature: "buildCuttingPartitionTree(points, options?): CuttingPartitionTree",
    doc: "Build a multilevel cutting tree over a point array with the given leaf and sample sizes.",
    params: [pointsParam, leafParam("3")],
    invoke: (args: readonly unknown[]) => {
      const points = readPoints(args[0]).map((point) => point as Point);
      const leafSize = arg<number>(args, 1, "leafSize");
      const tree = buildCuttingPartitionTree(points, { leafSize, sampleSize: 3 });
      rememberQuery(tree, { hits: [], label: "new tree" });
      return tree;
    },
    returnsInstance: true,
  },
];

export const cuttingPartitionTree = defineStructure<CuttingPartitionTree<unknown>>({
  meta: {
    id: "cutting-partition-tree",
    name: "CuttingPartitionTree",
    module: "cuttings",
    phase: 7,
    family: "Multilevel cutting tree (partition tree + cuttings)",
    summary:
      "The cutting-partition tree combines the two ideas: a partition tree whose nodes replace the usual simplicial partition with a cutting of a dual arrangement, so a simplex query decomposes into halfspace queries answered from canonical subsets in polylogarithmic time.",
    useCases:
      "This is the structure to reach for when simplex range queries must be faster than O(√n) but memory must stay near-linear: interactive selection in large CAD assemblies, spatial joins in moving-object warehouses, and rendering culling where millions of points answer triangle and halfspace queries per frame. It is the practical implementation of the multilevel cutting tree used in computational-geometry libraries for halfspace and simplex range searching. The trade-off is against the plain partition tree: the partition tree is simpler, has linear space and O(n^{1−1/d}) queries, while the cutting-partition tree stores canonical subsets over several levels (superlinear space) to get polylogarithmic query time; against a flat (1/r)-cutting, the multilevel version avoids the O(r^d) blow-up of a single fine cutting.",
    complexity: [
      { operation: "build", bound: "O(n log n) expected", note: "one level structure per canonical subset, seeded sampling" },
      { operation: "query (simplex)", bound: "O(log^2 n + k) expected", note: "decomposed into halfspace queries over the level structures; exact sign tests at the leaves" },
      { operation: "count", bound: "O(log^2 n) expected", note: "same traversal without materializing hits" },
      { operation: "space", bound: "O(n log n) entries stored in canonical subsets", note: "superlinear, unlike the plain partition tree" },
      { operation: "storage / validate", bound: "O(cells) / O(n²)", note: "validate recomputes every cone exactly" },
    ],
    caveats: [
      "Randomised construction: the seed changes the sampled hyperplanes and therefore the cell shapes. The polylogarithmic bound holds in expectation.",
      "Space is superlinear (canonical subsets are stored at several levels), which is the price of the fast query. For memory-tight deployments the plain partition tree is the right choice.",
      "Exact arithmetic makes the implementation robust but slower to build than a floating-point kd-tree; it is a static structure, rebuilt when points change.",
      "`query` returns points inside the closed convex hull exactly, but a degenerate (zero-area) simplex is handled separately and may hit the duplicates list.",
      "The drawing shows the outermost level and its immediate children only, and labels each rectangle with its canonical subset size; deeper levels are summarized in the State panel.",
    ],
    tags: ["computational geometry", "cutting", "partition tree", "simplex range search", "halfspace", "multilevel"],
  },
  factory: {
    create(ctx) {
      const points = makePointCloud(ctx.seed, 12).map((point) => point as Point);
      const values = points.map((_, index) => `p${index + 1}`);
      const tree = new CuttingPartitionTree<unknown>(points, values, { leafSize: 3, sampleSize: 3 });
      rememberQuery(tree, { hits: [], label: "no query yet" });
      return tree;
    },
    initialState:
      "12 points in a multilevel cutting tree with leaf size 3 and three sampled hyperplanes per node; the outermost cutting's canonical subsets are drawn as boxes.",
  },
  methods: [
    {
      name: "query",
      signature: "query(simplex): T[]",
      doc: "Values of the points inside the closed simplex, answered from canonical subsets.",
      params: [simplexParam],
      invoke: (tree, args) => {
        const simplex = readSimplex(args[0]);
        const hits = tree.query(simplex);
        rememberQuery(tree, { simplex, hits, label: `query · ${hits.length} hit${hits.length === 1 ? "" : "s"}` });
        return hits;
      },
      resultKind: "list",
    },
    {
      name: "count",
      signature: "count(simplex): number",
      doc: "Count the points inside the simplex without listing them.",
      params: [simplexParam],
      invoke: (tree, args) => {
        const simplex = readSimplex(args[0]);
        const count = tree.count(simplex);
        rememberQuery(tree, { simplex, hits: [], label: `count = ${count}` });
        return count;
      },
      resultKind: "number",
    },
    {
      name: "storage",
      signature: "storage(): CuttingTreeStorage",
      doc: "Faces, canonical-subset indices and level structures over all levels.",
      invoke: (tree) => tree.storage(),
      resultKind: "json",
    },
    { name: "size", signature: "get size(): number", doc: "Number of stored points.", invoke: (tree) => tree.size, resultKind: "number" },
    { name: "dimensions", signature: "readonly dimensions: number", doc: "Ambient dimension.", invoke: (tree) => tree.dimensions, resultKind: "number" },
    { name: "leafSize", signature: "readonly leafSize: number", doc: "Maximum points in an explicit leaf.", invoke: (tree) => tree.leafSize, resultKind: "number" },
    { name: "sampleSize", signature: "readonly sampleSize: number", doc: "Hyperplanes sampled per level structure.", invoke: (tree) => tree.sampleSize, resultKind: "number" },
    {
      name: "lastQueryStatistics",
      signature: "lastQueryStatistics: CuttingTreeQueryStatistics",
      doc: "Faces visited, canonical subsets used and exact point tests of the most recent query/count.",
      invoke: (tree) => tree.lastQueryStatistics,
      resultKind: "json",
    },
    { name: "validate", signature: "validate(): true | string", doc: "Recompute every cell and check canonical subsets, BSP splits and leaves exactly.", invoke: (tree) => tree.validate() },
  ],
  statics: factoryStatics,
  visualizer: {
    view: "Real multilevel cutting tree: canonical subsets over the points",
    note: "The level structures, faces and canonical indices are read from the live `root`; the boxes are bounding boxes of those real index sets, not spatial cutting cells. Points are the real stored array. Query results are the real `query()` return values.",
    render(host, tree) {
      const { root, points } = internals(tree);
      if (root === undefined || points === undefined || points.length === 0) {
        renderSpatialEmpty(host, "empty cutting-partition tree");
        return;
      }
      const query = recallQuery(tree);
      const all = points.map((point) => ({ x: point[0] as number, y: point[1] as number }));
      const queryPoints = (query?.simplex ?? []).map((vertex) => ({ x: vertex[0], y: vertex[1] }));
      const hits = new Set((query?.hits ?? []).map((value) => String(value)));
      const storage = tree.storage() as StorageView;
      const structures: Array<{ structure: LevelStructureView; depth: number }> = [{ structure: root, depth: 0 }];
      const boxes: Array<{ minX: number; minY: number; maxX: number; maxY: number; count: number; level: number; depth: number }> = [];
      let cap = 0;
      while (structures.length > 0 && cap < 26) {
        const item = structures.shift() as { structure: LevelStructureView; depth: number };
        for (const face of item.structure.orthants) {
          const indices = Array.from(face.canonical.indices);
          if (indices.length === 0) continue;
          let minX = Infinity;
          let minY = Infinity;
          let maxX = -Infinity;
          let maxY = -Infinity;
          for (const index of indices) {
            const point = points[index];
            if (point === undefined) continue;
            minX = Math.min(minX, point[0] as number);
            maxX = Math.max(maxX, point[0] as number);
            minY = Math.min(minY, point[1] as number);
            maxY = Math.max(maxY, point[1] as number);
          }
          if (!Number.isFinite(minX)) continue;
          boxes.push({ minX, minY, maxX, maxY, count: indices.length, level: item.structure.level, depth: item.depth });
          cap += 1;
          if (face.canonical.next !== undefined && item.depth < 2) {
            structures.push({ structure: face.canonical.next, depth: item.depth + 1 });
          }
        }
      }
      const chart = createSpatialChart(host, {
        domain: undefined,
        points: [...all, ...queryPoints],
        caption: `Cutting-partition tree · ${tree.size} points · ${tree.leafSize} per leaf · ${tree.sampleSize} sampled planes per level · ${storage.faces} faces / ${storage.storedIndices} stored indices over ${storage.structures} structure(s) · ${query?.label ?? "no query"}`,
        minWidth: 640,
      });
      const layer = chart.layer("partition");
      for (const box of boxes) {
        const x = chart.toX(box.minX);
        const y = chart.toY(box.maxY);
        const width = Math.max(1, chart.toX(box.maxX) - x);
        const height = Math.max(1, chart.toY(box.minY) - y);
        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        rect.setAttribute("x", String(Math.round(x * 10) / 10));
        rect.setAttribute("y", String(Math.round(y * 10) / 10));
        rect.setAttribute("width", String(Math.round(width * 10) / 10));
        rect.setAttribute("height", String(Math.round(height * 10) / 10));
        rect.setAttribute("fill", "none");
        rect.setAttribute("stroke", box.depth === 0 ? TONE.normal : TONE.dim);
        rect.setAttribute("stroke-opacity", String(Math.max(0.25, 0.7 - box.depth * 0.25)));
        if (box.depth !== 0) rect.setAttribute("stroke-dasharray", "4 3");
        rect.setAttribute("stroke-width", "1");
        layer.append(rect);
        const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
        label.setAttribute("x", String(Math.round(x + 3)));
        label.setAttribute("y", String(Math.round(y + 10)));
        label.setAttribute("fill", box.depth === 0 ? TONE.normal : TONE.dim);
        label.setAttribute("font-size", "8");
        label.textContent = `L${box.level}·${box.count}`;
        layer.append(label);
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
          label: query?.label ?? "",
        });
      }
      chart.legend([
        { label: "level-0 canonical subset (real indices)", color: TONE.normal, shape: "line" },
        { label: "nested level structure", color: TONE.dim, shape: "dashed" },
        { label: "query simplex", color: TONE.hot, shape: "dashed" },
      ]);
      chart.legend([{ label: `last query stats: ${JSON.stringify(tree.lastQueryStatistics)}`, color: "#93a1b1", shape: "line" }]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const storage = tree.storage() as StorageView;
    const { levels, root } = internals(tree);
    const query = recallQuery(tree);
    const maxLevel = root === undefined ? 0 : (levels ?? storage.byLevel.length);
    return [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions), hint: "level structures = d + 1" },
      { label: "leaf size", value: String(tree.leafSize) },
      { label: "sample size", value: String(tree.sampleSize), hint: "sampled hyperplanes per level structure" },
      { label: "faces", value: String(storage.faces), hint: `${storage.structures} structure(s), ${maxLevel} level(s)` },
      { label: "stored indices", value: String(storage.storedIndices), hint: "canonical subsets + leaves over all levels" },
      { label: "query stats", value: `${tree.lastQueryStatistics.nodes} faces · ${tree.lastQueryStatistics.canonical} canonical · ${tree.lastQueryStatistics.pointTests} point tests`, hint: "from the most recent query/count" },
      { label: "last query", value: query?.label ?? "no query yet" },
      { label: "cost", value: "O(log² n + k) expected", hint: "superlinear space is the trade-off" },
      { label: "level 0 size", value: `${root?.size ?? 0} points`, hint: "the outermost structure's canonical subsets partition the points" },
    ];
  },
});
