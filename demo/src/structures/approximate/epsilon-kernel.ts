/**
 * PHASE 6 — EpsilonKernel adapter.
 *
 * The kernel points are read from the live private `_kernel`. The candidate layer is the last
 * `build()` input recorded by this adapter, because the class stores only the kernel — that is
 * stated in the note and the caption instead of guessing the input set.
 *
 * Honesty: in 2-D this implementation returns the EXACT convex hull, so ε does not shrink the
 * kernel and there is no "every point within ε of a kernel point" radius. What the drawing can
 * honestly show is the covering the class does provide: every candidate lies inside the kernel
 * hull, and the hull preserves the exact extent/diameter/width of the input.
 */
import { EpsilonKernel } from "@ds/approximate/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  computeDomain,
  createSpatialChart,
  drawPartition,
  drawPolyline,
  drawScatter,
  makePointSet,
  pointLabel,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import type { ScatterPoint } from "../spatial/spatial-viz.ts";
import { formatPoint, numberParam, parsePoint, pointParam, toXY } from "../spatial/shared.ts";
import {
  boundsOf,
  clearApprox,
  fmt,
  hull2D,
  pointInHull,
  recallApprox,
  rememberApprox,
} from "./common.ts";

const DIMENSIONS = 2;
const EPSILON = 0.25;
const SEED_COUNT = 16;

/* -------------------------------------------------------------------------- */
/* Live kernel access + candidate memory                                       */
/* -------------------------------------------------------------------------- */

function kernelOf(kernel: EpsilonKernel): number[][] {
  const points = (kernel as unknown as { _kernel?: number[][] })._kernel;
  if (!Array.isArray(points)) return kernel.toArray().map((point) => [...point]);
  return points.filter((point) => Array.isArray(point) && point.length === DIMENSIONS);
}

function candidatesOf(kernel: EpsilonKernel): number[][] {
  const query = recallApprox(kernel);
  if (query?.kind === "kernel") return query.candidates;
  return kernelOf(kernel);
}

/** Parse `[[x, y], ...]` (or `[{x, y}, ...]`) into points for `build(points: Iterable<Point>)`. */
function parsePointList(raw: unknown): number[][] {
  if (!Array.isArray(raw)) {
    throw new TypeError('points must be a JSON array like [[1, 2], [4, 5]] or [{"x": 1, "y": 2}]');
  }
  return raw.map((item, index) => parsePoint(item, DIMENSIONS, `points[${index}]`));
}

/* -------------------------------------------------------------------------- */
/* Params                                                                      */
/* -------------------------------------------------------------------------- */

const pointsParam: ParamDescriptor = {
  name: "points",
  type: "Iterable<Point>",
  required: true,
  kind: "json",
  placeholder: '[[1, 2], [4.5, 6], [8, 1]]',
  description: "JSON array of 2-D points; build() replaces the kernel rather than adding to it.",
};

const directionParam = pointParam("direction", "Direction to measure the exact width along (non-zero).");

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const epsilonKernel = defineStructure<EpsilonKernel>({
  meta: {
    id: "epsilon-kernel",
    name: "EpsilonKernel",
    module: "approximate",
    phase: 6,
    family: "Geometric core-set",
    summary:
      "A subset of a point set whose width in every direction is at least (1−ε) times the full set's, used as a core-set for extent, width, diameter and minimum-enclosing-ball queries. Here: endpoints in 1-D, the exact convex hull in 2-D, and a grid kernel of size O(ε^{-(d-1)}) in higher dimensions.",
    useCases:
      "Niche: ε-kernels are a theoretical tool from streaming and core-set geometry (Agarwal, Har-Peled and Varadarajan) for summarising a large point set so that extent-type measures — directional width, diameter, enclosing ball, shape fitting — can be computed on a small subset with a guaranteed error. They pay off only in three or more dimensions with many points and a fixed ε; in 2-D this implementation simply returns the exact convex hull, which is the standard tool anyway. For one-off exact answers on modest data, compute the hull or a direct algorithm instead, and for streaming summaries most practical systems use simpler bounding boxes or random samples. It is a shape summary only: it says nothing about clustering or nearest neighbours.",
    complexity: [
      { operation: "build (1-D)", bound: "O(n)", note: "the two endpoints" },
      { operation: "build (2-D)", bound: "O(n log n)", note: "exact convex hull (monotone chain); ε does not change the result, and the kernel can be as large as n" },
      { operation: "build (d ≥ 3, n > exactThreshold, ε > 0)", bound: "O(n·d² + d³ + k log k)", note: "fattening frame + lowest/highest point per grid column + per-axis extremes; k = O(ε^{-(d-1)}), at most 2n" },
      { operation: "build (d ≥ 3, n ≤ exactThreshold or ε = 0)", bound: "O(n·d)", note: "every unique point retained, so ε has no effect" },
      { operation: "extent", bound: "O(k·d)", note: "tight box of the kernel (exact: axis extremes are always kept)" },
      { operation: "diameter", bound: "O(k²·d)", note: "largest pairwise Euclidean distance in the kernel" },
      { operation: "width", bound: "O(k·d)", note: "exact projection range of the kernel" },
      { operation: "minimumEnclosingBall", bound: "O(k·d·iterations)", note: "Badoiu–Clarkson; max(128, ⌈8/ε²⌉) iterations capped at 4096 (4096 when ε = 0); radius is the true farthest kernel distance from the returned centre" },
      { operation: "toArray / serialize", bound: "O(k·d)", note: "kernel points only; the input set is not stored" },
      { operation: "clear / size", bound: "O(1)" },
      { operation: "validate", bound: "O(k·d)" },
    ],
    caveats: [
      "The kernel is a COVERING BY EXTREMES, not a clustering: it does not assign points to kernel points, and in 2-D an interior point can be far from every kernel point even though it lies inside the hull.",
      "In 2-D the shipped implementation returns the exact convex hull regardless of ε, so raising ε does NOT shrink the kernel — the ε knob only affects the d ≥ 3 grid path.",
      "In 1-D the kernel is just the two endpoints; for d ≥ 3 with n ≤ exactThreshold (default 256) or ε = 0 every unique point is retained, again ignoring ε.",
      "Supplying a custom metric only forces the exact kernel (all unique points); width, diameter and the enclosing ball are still computed with Euclidean distance.",
      "minimumEnclosingBall() is an approximation of the kernel's ball: it always contains the kernel, but with ε > 0 in d ≥ 3 the kernel is a subset, so input points outside the kernel may fall slightly outside the ball.",
      "serialize() preserves the kernel points only — the original candidate set is gone, so deserialize() cannot rebuild the pre-kernel input. build() replaces the kernel; the class has no insert() or delete().",
    ],
    tags: ["approximate", "epsilon-kernel", "core-set", "convex hull", "width", "extent", "meb"],
  },

  factory: {
    create: (ctx) => {
      const kernel = new EpsilonKernel({ dimensions: DIMENSIONS, epsilon: EPSILON });
      const candidates = makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      }).map((entry) => entry.point);
      kernel.build(candidates);
      rememberApprox(kernel, { kind: "kernel", candidates });
      return kernel;
    },
    initialState:
      "16 seeded candidates in a 10×10 square are reduced to their convex hull (the exact 2-D ε-kernel), so the first paint shows the dim candidate cloud, the emphasised kernel points and the hull that contains every candidate.",
  },

  methods: [
    {
      name: "build",
      signature: "build(points: Iterable<Point>): void",
      doc: "Replace the kernel with a core-set of the supplied points (it selects, never adds points).",
      params: [pointsParam],
      invoke: (kernel, args) => {
        const points = parsePointList(arg(args, 0, "points"));
        const result = kernel.build(points);
        rememberApprox(kernel, { kind: "kernel", candidates: points.map((point) => [...point]) });
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of points in the kernel (not the number of candidates it was built from).",
      invoke: (kernel) => kernel.size,
      resultKind: "number",
    },
    {
      name: "dimensions",
      signature: "readonly dimensions: number",
      doc: "Fixed dimensionality every point must have.",
      invoke: (kernel) => kernel.dimensions,
      resultKind: "number",
    },
    {
      name: "epsilon",
      signature: "readonly epsilon: number",
      doc: "Relative width error used by the d ≥ 3 core-set path.",
      invoke: (kernel) => kernel.epsilon,
      resultKind: "number",
    },
    {
      name: "exactThreshold",
      signature: "readonly exactThreshold: number",
      doc: "Input size at or below which d ≥ 3 builds keep every point exactly.",
      invoke: (kernel) => kernel.exactThreshold,
      resultKind: "number",
    },
    {
      name: "extent",
      signature: "extent(): Bounds | undefined",
      doc: "Tight bounding box of the kernel, or undefined when it is empty.",
      invoke: (kernel) => kernel.extent(),
      resultKind: "json",
    },
    {
      name: "diameter",
      signature: "diameter(): number",
      doc: "Largest pairwise Euclidean distance within the kernel.",
      invoke: (kernel) => kernel.diameter(),
      resultKind: "number",
    },
    {
      name: "width",
      signature: "width(direction: Point): number",
      doc: "Exact width of the kernel along a direction (projection range divided by its norm).",
      params: [directionParam],
      invoke: (kernel, args) => kernel.width(arg(args, 0, "direction")),
      resultKind: "number",
    },
    {
      name: "minimumEnclosingBall",
      signature: "minimumEnclosingBall(): MinimumEnclosingBall | undefined",
      doc: "Approximate minimum enclosing ball of the kernel by the Badoiu–Clarkson iteration.",
      invoke: (kernel) => kernel.minimumEnclosingBall(),
      resultKind: "json",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the kernel holds no points.",
      invoke: (kernel) => kernel.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard the kernel.",
      invoke: (kernel) => {
        const result = kernel.clear();
        clearApprox(kernel);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): Point[]",
      doc: "Fresh copies of the kernel points in original insertion order.",
      invoke: (kernel) => kernel.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the versioned JSON record that static deserialize() reads back.",
      invoke: (kernel) => kernel.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check ε, every kernel point's dimensions, duplicate-freedom and the size counter.",
      invoke: (kernel) => kernel.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<Point>",
      doc: "Iterate a snapshot of the kernel points.",
      invoke: (kernel) => kernel[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): EpsilonKernel",
      doc: "Restore a serialized kernel without re-sampling (the candidate set is not part of the record).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"EpsilonKernel","version":1,"dimensions":2,"epsilon":0.25,"points":[]}',
          description: "Serialized record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const kernel = EpsilonKernel.deserialize(args[0]);
        clearApprox(kernel);
        return kernel;
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Candidates + kernel hull",
    note: "Real kernel: emphasised points come from the live private `_kernel`. The dim candidate layer is the last build() input remembered by this adapter, because the class keeps only the kernel (after deserialize the candidate set is unknown). In 2-D the kernel is the exact convex hull, so this page draws a hull-coverage claim — every candidate lies inside it — not an ε-distance coverage radius, which the implementation does not provide.",
    render(host, kernel) {
      const kernelPoints = kernelOf(kernel);
      const candidates = candidatesOf(kernel);
      if (kernelPoints.length === 0 && candidates.length === 0) {
        renderSpatialEmpty(host, "empty ε-kernel — run build() with a few points");
        return;
      }
      if (kernel.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D kernels; this one has ${kernel.dimensions} dimensions`);
        return;
      }

      const labels = new Map<string, string>();
      candidates.forEach((point, index) => labels.set(point.join(","), pointLabel(index)));
      const kernelKeys = new Set(kernelPoints.map((point) => point.join(",")));
      const hull = hull2D(kernelPoints);
      const inside = candidates.filter((point) => pointInHull(point, hull)).length;
      const extent = kernel.extent();
      const box = boundsOf(kernelPoints);

      const dots: ScatterPoint[] = candidates.map((point) => {
        const key = point.join(",");
        const selected = kernelKeys.has(key);
        return {
          ...toXY(point),
          label: labels.get(key),
          title: `${labels.get(key) ?? "?"} · ${formatPoint(point)}${selected ? " · kernel" : " · candidate"}`,
          tone: selected ? "good" : "dim",
          radius: selected ? 5 : 3.5,
        };
      });
      const emphasised: ScatterPoint[] = kernelPoints.map((point) => ({
        ...toXY(point),
        label: labels.get(point.join(",")) ?? "k",
        tone: "good",
        radius: 5,
      }));

      const width = extent === undefined ? 0 : extent.max[0] - extent.min[0];
      const height = extent === undefined ? 0 : extent.max[1] - extent.min[1];
      const caption = [
        `ε-kernel · 2-D · ε=${fmt(kernel.epsilon)}`,
        `${candidates.length} candidate${candidates.length === 1 ? "" : "s"} → ${kernelPoints.length} kernel point${kernelPoints.length === 1 ? "" : "s"} (${candidates.length === 0 ? "0" : Math.round((kernelPoints.length / candidates.length) * 100)}%)`,
        `hull covers ${inside}/${candidates.length} candidates`,
        `extent ${fmt(width)}×${fmt(height)} (exact, ε not binding in 2-D)`,
        recallApprox(kernel) === undefined ? "candidate layer unknown after deserialize — kernel only" : "",
      ]
        .filter((part) => part.length > 0)
        .join(" · ");

      const chart = createSpatialChart(host, {
        points: [...dots, ...emphasised],
        domain: computeDomain([...dots, ...emphasised]),
        caption,
        minWidth: 600,
        height: 360,
      });

      // Extent box: the quantity the 2-D hull preserves exactly.
      drawPartition(chart, [{ ...box, tone: "hot",
        label: `extent ${fmt(width)}×${fmt(height)}` }], { opacity: 0.05 });

      if (hull.length >= 2) {
        drawPolyline(chart, {
          points: [...hull, hull[0]].map(toXY),
          tone: "good",
          opacity: 0.9,
          label: `hull · covers ${inside}/${candidates.length}`,
        });
      }

      drawScatter(chart, dots, { labels: false });
      drawScatter(chart, emphasised, { labels: true });
      chart.legend([
        { label: "kernel point (extremal)", color: "#5ad48a", shape: "dot" },
        { label: "candidate (not in kernel)", color: "#7d879c", shape: "dot" },
        { label: "kernel hull (covers all candidates)", color: "#5ad48a", shape: "line" },
        { label: "exact extent box", color: "#ffb454", shape: "square" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (kernel) => {
    const points = kernelOf(kernel);
    const candidates = candidatesOf(kernel);
    const hull = hull2D(points);
    const inside = candidates.filter((point) => pointInHull(point, hull)).length;
    const extent = kernel.extent();
    const width = extent === undefined ? 0 : extent.max[0] - extent.min[0];
    const height = extent === undefined ? 0 : extent.max[1] - extent.min[1];
    const inputExtent = candidates.length > 0 ? boundsOf(candidates) : undefined;
    const extentMatches =
      inputExtent !== undefined &&
      extent !== undefined &&
      Math.abs(inputExtent.minX - extent.min[0]) < 1e-9 &&
      Math.abs(inputExtent.maxX - extent.max[0]) < 1e-9 &&
      Math.abs(inputExtent.minY - extent.min[1]) < 1e-9 &&
      Math.abs(inputExtent.maxY - extent.max[1]) < 1e-9;
    return [
      { label: "kernel size", value: String(kernel.size) },
      { label: "candidates", value: String(candidates.length), hint: "last build() input remembered by the UI" },
      {
        label: "selected",
        value: candidates.length === 0 ? "n/a" : `${Math.round((points.length / candidates.length) * 100)}%`,
        hint: "the kernel selects existing points; it never adds any",
      },
      { label: "dimensions", value: String(kernel.dimensions) },
      { label: "epsilon", value: fmt(kernel.epsilon), hint: "2-D path returns the exact hull: ε does not bind" },
      { label: "exact threshold", value: String(kernel.exactThreshold), hint: "d ≥ 3 inputs at or below this are kept whole" },
      { label: "extent", value: `${fmt(width)}×${fmt(height)}`, hint: extentMatches ? "matches the candidate extent exactly" : "candidate extent unknown after deserialize" },
      { label: "hull coverage", value: `${inside}/${candidates.length}`, hint: "candidates inside the kernel hull" },
      { label: "diameter (kernel)", value: fmt(kernel.diameter()) },
      { label: "metric", value: "Euclidean", hint: "a custom metric forces the exact kernel" },
    ];
  },
});
