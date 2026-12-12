/**
 * PHASE 7 — TPRStarTree adapter.
 *
 * Same real hierarchy and slice drawing as the TPR page, plus the R*-style part: the split and
 * insertion decisions minimize the integral of the overlap between the new boxes instead of the
 * plain TPR area. The library keeps the chosen split internal, so the page reports the measured
 * integrated overlap of the current root's children (computed from their real motion boxes with
 * `integratedOverlap`) rather than claiming to know which candidate won.
 */
import { TPRStarTree } from "@ds/spatiotemporal/index.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawQueryBox,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import { mulberry32 } from "../spatial/spatial-viz.ts";
import { trimNumber } from "../spatial/shared.ts";
import {
  describeMotionQuery,
  drawMotionEntries,
  drawMotionHierarchy,
  entryPositionAt,
  hitLabels,
  makeMotionScene,
  motionEntries,
  motionHeight,
  paddedDomain,
  recallQuery,
  recallView,
  rememberView,
  tprRootOf,
} from "./shared.ts";
import { integratedArea, integratedOverlap } from "@ds/spatiotemporal/index.ts";
import { tprTree } from "./tpr-tree.ts";

const HORIZON = 8;
const MAX_ENTRIES = 3;
const START_TIME = 2;

/** Real node children of the root, if present. */
function rootChildren(tree: object) {
  const root = tprRootOf(tree);
  return root?.children ?? [];
}

export const tprStarTree = defineStructure<TPRStarTree<unknown>>({
  meta: {
    id: "tpr-star-tree",
    name: "TPRStarTree",
    module: "spatiotemporal",
    phase: 7,
    family: "Time-parameterized R*-tree",
    summary:
      "TPR* applies the R*-tree's overlap-aware reasoning to moving boxes: splits and insertion paths are chosen by the integral of the overlap between the resulting time-parameterized rectangles, not just their area.",
    useCases:
      "TPR* is the choice when moving-object queries are overlap-bound — dense fleets in a city, crowded airspace, or trajectory windows where many objects cluster and a plain TPR-tree's siblings keep intersecting. It pays a higher insert cost to keep sibling motion boxes apart, which pays back on repeated window and nearest queries over the same horizon. The trade-off is against the plain TPR-tree: the TPR-tree is cheaper to build and update and does equally well when objects are spread out, whereas TPR* only wins when overlap, not area, dominates the query cost; both beat rebuilding a static R-tree per timestamp, because a rebuild cannot answer future instants at all.",
    complexity: [
      { operation: "insert / update", bound: "O(log n) average, higher constant than TPR", note: "candidate orders scored by integrated area plus an overlap penalty" },
      { operation: "delete", bound: "O(log n) average", note: "same condensation and reinsertion as the TPR-tree" },
      { operation: "searchAt / searchDuring", bound: "O(log n + k) average, O(n) worst", note: "fewer overlapping siblings in practice, same conservative boxes" },
      { operation: "nearestAt", bound: "O(log n + k log k) average" },
      { operation: "advance", bound: "O(n)" },
      { operation: "validate / getters", bound: "O(n) / O(1)" },
    ],
    caveats: [
      "The overlap penalty is a heuristic. Because `integratedOverlap` uses Simpson's rule over the horizon, boxes are optimized for that horizon only; a much longer query range still degrades like the TPR-tree.",
      "Boxes remain conservative hulls over [now, now+horizon]. TPR* reduces their mutual overlap; it does not make individual boxes tight.",
      "The library does not expose which split candidate won, so the drawing reports measured overlap, not the decision trace. The split rule is visible through `partitionMotionItems(..., overlapAware = true)` on the TPR page.",
      "Queries before `now` are rejected, exactly as in TPRTree; advance() is the only way to move the reference time.",
      "maxEntries 3 and horizon 8 are demo settings chosen so splits and overlap are visible.",
    ],
    tags: ["spatiotemporal", "moving objects", "tpr-star", "r-star", "overlap", "fleet"],
  },
  factory: {
    create(ctx) {
      const tree = new TPRStarTree<unknown>({
        dimensions: 2,
        maxEntries: MAX_ENTRIES,
        horizon: HORIZON,
      });
      const rand = mulberry32(ctx.seed);
      for (const item of makeMotionScene(rand)) {
        tree.insert(item.id, item.value, item.position, item.velocity);
      }
      tree.advance(START_TIME);
      rememberView(tree, { time: START_TIME });
      return tree;
    },
    initialState:
      "The same twelve moving objects as the TPR page, indexed by TPR* (overlap-aware splits), with the reference time advanced to t=2.",
  },
  // The public surface is identical to TPRTree (TPRStarTree extends it), so the descriptors are
  // shared rather than retyped; the split heuristic is the only behavioural difference.
  methods: tprTree.methods,
  statics: [],
  visualizer: {
    view: "Motion boxes + measured integrated overlap",
    note: "Real tree from `root`; boxes re-expressed at the slice. The overlap figure is computed live from the root's children with the library's `integratedOverlap` over the horizon — it is a measurement of the current shape, not the split heuristic's internal score.",
    render(host, tree) {
      const root = tprRootOf(tree);
      const view = recallView(tree, tree.now);
      const requested = Math.max(tree.now, view.time);
      const time = Number.isFinite(requested) ? requested : tree.now;
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty TPR*-tree — insert a moving object");
        return;
      }
      // TPR* inherits TPR's records, which are anchored at the tree's `now` and carry no anchor.
      const entries = motionEntries(root, tree.now);
      const query = view.query;
      const points = entries.map((entry) => {
        const at = entryPositionAt({ position: entry.box.min, velocity: entry.box.minVelocity, anchor: entry.anchor }, time);
        return { x: at[0] as number, y: at[1] as number };
      });
      if (query !== undefined && query.kind !== "nearest") {
        points.push({ x: query.bounds.min[0] as number, y: query.bounds.min[1] as number });
        points.push({ x: query.bounds.max[0] as number, y: query.bounds.max[1] as number });
      }
      if (query?.point !== undefined) points.push({ x: query.point[0] as number, y: query.point[1] as number });
      const children = rootChildren(tree);
      let overlap = 0;
      let area = 0;
      for (let i = 0; i < children.length; i++) {
        const child = children[i];
        if (child === undefined) continue;
        area += integratedArea(child.bounds, tree.horizon);
        for (let j = i + 1; j < children.length; j++) {
          const other = children[j];
          if (other === undefined) continue;
          overlap += integratedOverlap(child.bounds, other.bounds, tree.horizon);
        }
      }
      const chart = createSpatialChart(host, {
        domain: paddedDomain(points),
        points,
        caption: `TPR*-tree · t=${trimNumber(time)} · ${tree.size} objects · height ${motionHeight(root)} · B=${MAX_ENTRIES} · child integrated overlap ${trimNumber(overlap)} vs area ${trimNumber(area)} · ${describeMotionQuery(query)}`,
        minWidth: 620,
      });
      const hierarchy = drawMotionHierarchy(chart, root, {
        anchor: tree.now,
        time,
        query: query !== undefined && query.kind !== "nearest" ? query.bounds : undefined,
        envelope: { horizon: tree.horizon },
      });
      const entryDraw = drawMotionEntries(chart, entries, tree.now, time, { horizon: tree.horizon, hits: hitLabels(query) });
      if (query !== undefined && query.kind !== "nearest") {
        drawQueryBox(chart, {
          minX: query.bounds.min[0] as number,
          minY: query.bounds.min[1] as number,
          maxX: query.bounds.max[0] as number,
          maxY: query.bounds.max[1] as number,
          label: `query · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      chart.legend([
        { label: "node motion box at t (real)", color: "#8aa0ff", shape: "line" },
        { label: "horizon envelope", color: "#8aa0ff", shape: "dashed" },
        { label: `integrated overlap ${trimNumber(overlap)} (root children)`, color: "#ffb454", shape: "line" },
        { label: "object at t", color: "#5ad48a", shape: "dot" },
      ]);
      const skipped = hierarchy.skipped + entryDraw.skipped;
      if (skipped > 0) {
        chart.legend([
          {
            label: `${skipped} shape(s) not drawn: non-finite motion geometry at this slice`,
            color: "#ff6b6b",
            shape: "dashed",
          },
        ]);
      }
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const root = tprRootOf(tree);
    const children = rootChildren(tree);
    let overlap = 0;
    for (let i = 0; i < children.length; i++) {
      for (let j = i + 1; j < children.length; j++) {
        const a = children[i];
        const b = children[j];
        if (a !== undefined && b !== undefined) overlap += integratedOverlap(a.bounds, b.bounds, tree.horizon);
      }
    }
    const variant = (tree as unknown as { _variant?: string })._variant ?? "tprstar";
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: String(motionHeight(root)), hint: `B=${MAX_ENTRIES}` },
      { label: "variant", value: variant, hint: "the library's overlap-aware split flag" },
      { label: "now / horizon", value: `${trimNumber(tree.now)} / ${trimNumber(tree.horizon)}` },
      { label: "root children", value: String(children.length) },
      { label: "child integrated overlap", value: trimNumber(overlap), hint: "measured over [now, now+horizon] with integratedOverlap" },
      { label: "last query", value: describeMotionQuery(recallQuery(tree)) },
    ];
  },
});
