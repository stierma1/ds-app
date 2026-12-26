/** One binary pixel value: 0 is background, 1 is foreground. */
export type Bit = 0 | 1;

/** Connected-component neighborhood: 4 is edge-connected, 8 includes diagonals. */
export type Connectivity = 4 | 8;

/** A pixel coordinate `[x, y]` with `x` as the column and `y` as the row. */
export type Pixel = readonly [number, number];

/** A pixel given as `[x, y]` or `{ x, y }`. */
export type PixelInput = Pixel | { readonly x: number; readonly y: number };

/** Inclusive pixel bounding box; `maxX` and `maxY` are the last included columns and rows. */
export interface PixelBounds {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}

/** Summary of one connected component in a {@link LabelImage}. */
export interface ConnectedComponent {
  readonly label: number;
  readonly size: number;
  readonly bounds: PixelBounds;
  readonly centroid: readonly [number, number];
}

/** Options for binary connected-component labeling. */
export interface ComponentOptions {
  /** 4 (default) for edge connectivity, 8 to also join diagonal neighbors. */
  connectivity?: Connectivity;
}

/** Raw binary spatial moments over foreground pixels (coordinates are pixel centres). */
export interface ImageMoments {
  readonly area: number;
  readonly sumX: number;
  readonly sumY: number;
  readonly sumXX: number;
  readonly sumYY: number;
  readonly sumXY: number;
  readonly centroid: readonly [number, number] | null;
  readonly bounds: PixelBounds | null;
}

/** Distance transform metric. Chamfer weights are normalized to pixel units by default. */
export type DistanceMetric =
  | "euclidean"
  | "chamfer34"
  | "chamfer57"
  | "chamfer5711"
  | "manhattan"
  | "chessboard";

/** Options for {@link BinaryImage.distanceTransform}. */
export interface DistanceTransformOptions {
  /** Default `"euclidean"`: exact Felzenszwalb-Huttenlocher separable transform. */
  metric?: DistanceMetric;
  /** Distance to the nearest set pixel (default) or nearest unset pixel. */
  target?: "set" | "unset";
  /** Divide chamfer weights by their orthogonal weight (default true). */
  normalize?: boolean;
}

/** Options for scanline flood fill. */
export interface FloodFillOptions {
  /** Replacement value; defaults to the complement of the seed value. */
  value?: boolean | Bit;
  /** 4 (default) or 8 connectivity. */
  connectivity?: Connectivity;
  /** Frontier container for spans: `"stack"` (default) or `"queue"`. */
  frontier?: "stack" | "queue";
}

/** Rectangular structuring element for erosion/dilation. */
export interface MorphologyKernel {
  /** Kernel width in pixels. */
  w: number;
  /** Kernel height in pixels. */
  h: number;
  /** Anchor column inside the kernel; defaults to `floor(w / 2)`. */
  anchorX?: number;
  /** Anchor row inside the kernel; defaults to `floor(h / 2)`. */
  anchorY?: number;
  /** Value assumed outside the image; defaults to 0. */
  border?: Bit;
}

/** One aligned power-of-two block used to build or return a region quadtree. */
export interface QuadtreeBlock {
  readonly x: number;
  readonly y: number;
  readonly size: number;
  /** Default 1; 0 clears the block. */
  readonly value?: Bit;
}

/** One leaf of a region quadtree, in Morton order. */
export interface QuadtreeLeaf {
  readonly x: number;
  readonly y: number;
  readonly size: number;
  /** Depth from the root: 0 is the whole padded square. */
  readonly level: number;
  /** Full-resolution Morton code of the leaf's first cell. */
  readonly code: bigint;
  /** Morton code of the block at its own resolution (`level`). */
  readonly prefix: bigint;
  readonly value: Bit;
}

/** One stored black leaf of a linear quadtree image. */
export interface MortonLeaf {
  readonly x: number;
  readonly y: number;
  readonly size: number;
  readonly level: number;
  readonly code: bigint;
  readonly prefix: bigint;
}

/** Tile storage order. */
export type TileOrder = "row-major" | "morton" | "hilbert";

/** Options for tile ordering and slicing. */
export interface TileOptions {
  /** Storage order; default `"hilbert"`. */
  order?: TileOrder;
  /** Square tile size shorthand when `tileWidth`/`tileHeight` are omitted. */
  tileSize?: number;
  /** Tile width in pixels. */
  tileWidth?: number;
  /** Tile height in pixels; defaults to `tileWidth`. */
  tileHeight?: number;
}
