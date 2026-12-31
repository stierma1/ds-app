# A19 — Image Matching

`ds-app/applications/image-matching` ranks stored library images against a
query image using Part 41 vision structures, Part 39 linear algebra, the
hash-table/heap/bit-set structures, and the Hough accumulator.

```js
import { ImageMatcher } from "ds-app/applications/image-matching";

const matcher = new ImageMatcher({ seed: 1 });
matcher.addImage("poster", posterRaster);
matcher.addImage("poster-crop", cropRaster);

const result = matcher.match(queryRaster, { topK: 5, method: "homography" });
for (const match of result.matches) {
  console.log(match.id, match.verified, match.score.quality);
}
console.log(matcher.validate()); // true
const restored = ImageMatcher.deserialize(matcher.serialize());
```

## API

- `extractImageSignature(image, options?)` — grayscale float32 preprocessing,
  optional area-interpolated downscale to `maxDimension` (default 1024), DoG
  scale-space extrema with LU refinement and edge rejection, adaptive/grid/top-K
  suppression, `describeKeypoints` orientation and SIFT/RootSIFT/BRIEF/ORB
  description, and an owned `ImageSignature`.
- `compareSignatures(query, target, options?)` — ratio and mutual matching over
  `HNSWIndex`, `RandomizedKdForest`, `IVFPQIndex`, `LinearDescriptorIndex`, or
  `MultiIndexHash`; orientation/scale consistency; RANSAC homography or
  similarity, `HoughAccumulator` similarity voting, or no verification; returns
  an `ImageMatch` with inlier pairs, transform, and `MatchScore`.
- `rankSignatures(query, library, options?)` — optional `VocabularyTree`
  candidate retrieval with deterministic insertion-order recall fallback,
  exhaustive or vocabulary-only selection, deterministic top-k ranking by
  verified flag, quality, inliers, mutual matches, and id.
- `ImageMatcher` — `ContainerBase<ImageSignature>` with `addImage`,
  `addSignature`, `removeImage`, `hasImage`, `signature`, `match`, `matchById`,
  `compare`, `rebuildVocabulary`, `validate`, and JSON
  `serialize()`/`deserialize()`. Library signatures, per-image indexes, and the
  vocabulary tree are cached; pairwise match and verification results are not.

See [`docs/applications/A19-image-matching.md`](../../../../docs/applications/A19-image-matching.md)
for the full design and complexity guarantees.
