# A18 — Stereo Vision and Feature Matching

`ds-app/applications/stereo-vision` composes Part 41 vision, Part 42
reconstruction, Part 39 numeric, and the hash-table/set/spatial structures into
a complete sparse-matching and dense-stereo pipeline.

```js
import { StereoVisionSolver, computeDisparity, disparityToDepth } from "ds-app/applications/stereo-vision";

const solver = new StereoVisionSolver();
solver.addView("left", left, K).addView("right", right, K);

const matches = solver.match("left", "right", { ratio: 0.8, crossCheck: true });
const geometry = solver.geometry("left", "right", { model: "essential", seed: 1 });
const { disparity, stats } = solver.disparity("left", "right", { method: "sgm" });
const depth = disparityToDepth(disparity, K.fx, 0.12);
solver.validate(); // true
```

## API

- `detectKeypoints(image, options?)` — DoG scale-space extrema with quadratic
  refinement, edge rejection, and grid/adaptive/top-K suppression.
- `describeKeypoints` / `DescribeOptions` — re-exported from Part 41.
- `matchDescriptors(a, b, options?)` — ratio + mutual matching over
  `HNSWIndex`, `RandomizedKdForest`, `IVFPQIndex`, `LinearDescriptorIndex`, and
  `MultiIndexHash`; returns a ratio-sorted `MatchSet` with per-stage statistics.
- `estimateGeometry(matches, a, b, options)` — PROSAC/LO-RANSAC homography,
  fundamental, and five-point essential estimation returning `GeometryResult`
  (`model`, `inliers` BitSet, `inlierRatio`, `iterations`, RMS, `pose`).
- `bundleAdjustTwoView(geometry, a, b, options?)` — LM over pose and 3-D
  points using `BlockSparseMatrix` and `SchurComplementSolver`.
- `rectify(left, right, geometry, options?)` — Fusiello–Trucco–Verri
  calibrated rectification or Hartley uncalibrated rectification, warped with
  bilinear sampling and validity masks.
- `computeDisparity(left, right, options?)` — block SAD/ZNCC, census + SGM
  (default), graph-cut α-expansion, or belief propagation, with subpixel
  refinement, left/right consistency, speckle filtering, hole filling, median
  filtering, confidence, and statistics.
- `disparityToDepth` / `disparityToPointCloud` — `Z = f·B / d` and
  `PointCloud.fromDepth` in the original left camera frame.
- `censusTransform(image, width?, height?)` — 7×9 (63-bit) or 5×5 (24-bit)
  packed census signatures with Hamming distance queries.
- `StereoVisionSolver` — named views in a `HashMap`, lazy cached features,
  cached pair match/geometry/rectification/disparity stages, `validate()`,
  JSON `serialize()`/`deserialize()`, `retrieve(id, k)` over a
  `VocabularyTree`, and multi-pair TSDF fusion with `fuse(pairs, options)`.

See [`docs/applications/A18-stereo-feature-matching.md`](../../../../docs/applications/A18-stereo-feature-matching.md)
for the full design and complexity guarantees.
