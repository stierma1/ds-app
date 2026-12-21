import { PlanarGraph } from "../../pslg/index.ts";
import { FeatureLayer } from "./feature-layer.ts";
import {
  cloneProperties,
  geometryContainsPoint,
  interiorPointOfRings,
} from "./geometry.ts";
import type {
  Feature,
  FeatureProperties,
  OverlayFace,
  OverlayResult,
  Point2D,
} from "./types.ts";

function closeRing(ring: readonly Point2D[]): Point2D[] {
  const copy = ring.map((point) => [point[0], point[1]] as Point2D);
  if (copy.length > 0) {
    const first = copy[0] as Point2D;
    const last = copy[copy.length - 1] as Point2D;
    if (first[0] !== last[0] || first[1] !== last[1]) {
      copy.push([first[0], first[1]]);
    }
  }
  return copy;
}

function isPolygonFeature(feature: Feature): boolean {
  return (
    feature.geometry.type === "Polygon" ||
    feature.geometry.type === "MultiPolygon"
  );
}

/**
 * O(E·(V + E)): converts every polygon feature of a layer into one Part 16 planar graph.
 * Vertices and shared edges are deduplicated so adjacent parcels become one DCEL. Crossing polygon
 * boundaries inside a single layer are rejected by `PlanarGraph.addEdge` with a `RangeError`, since
 * each input layer must itself be a planar subdivision.
 */
export function overlayGraphFromLayer(layer: FeatureLayer): PlanarGraph {
  if (!(layer instanceof FeatureLayer)) {
    throw new TypeError("overlay expects a FeatureLayer");
  }
  const graph = new PlanarGraph();
  const vertices = new Map<string, number>();
  const edges = new Set<string>();
  const addVertex = (point: Point2D): number => {
    const key = `${point[0]},${point[1]}`;
    const existing = vertices.get(key);
    if (existing !== undefined) {
      return existing;
    }
    const id = graph.addVertex(point[0], point[1]);
    vertices.set(key, id);
    return id;
  };
  const addRing = (ring: readonly Point2D[]): void => {
    if (ring.length < 2) {
      return;
    }
    const ids: number[] = [];
    for (const point of ring) {
      ids.push(addVertex(point));
    }
    if (ids[0] === ids[ids.length - 1]) {
      ids.pop();
    }
    for (let index = 0; index < ids.length; index++) {
      const from = ids[index] as number;
      const to = ids[(index + 1) % ids.length] as number;
      if (from === to) {
        continue;
      }
      const key = from < to ? `${from}:${to}` : `${to}:${from}`;
      if (edges.has(key)) {
        continue;
      }
      try {
        graph.addEdge(from, to);
      } catch (error) {
        const detail = error instanceof Error ? error.message : String(error);
        throw new RangeError(
          `layer ${layer.name} is not a planar polygon subdivision: ${detail}`,
        );
      }
      edges.add(key);
    }
  };
  for (const feature of layer) {
    if (!isPolygonFeature(feature)) {
      continue;
    }
    if (feature.geometry.type === "Polygon") {
      for (const ring of feature.geometry.coordinates) {
        addRing(ring);
      }
    } else if (feature.geometry.type === "MultiPolygon") {
      for (const polygon of feature.geometry.coordinates) {
        for (const ring of polygon) {
          addRing(ring);
        }
      }
    }
  }
  return graph;
}

function polygonAttributes(
  layer: FeatureLayer,
  point: Point2D,
): { ids: string[]; attributes: FeatureProperties } {
  const matches = layer
    .containsPoint(point)
    .filter(
      (feature) =>
        feature.geometry.type === "Polygon" ||
        feature.geometry.type === "MultiPolygon",
    )
    .filter((feature) => geometryContainsPoint(feature.geometry, point));
  const attributes: FeatureProperties = {};
  for (const feature of matches) {
    Object.assign(attributes, cloneProperties(feature.properties));
  }
  return {
    ids: matches.map((feature) => feature.id),
    attributes,
  };
}

/**
 * O((n + k)² + F·(log n + c)) typical: overlays two polygon layers through Part 16's pairwise
 * `PlanarGraph.overlay` and attributes each result face by sampling one interior point in both
 * input layers. `F` is the number of result faces, `n` the input boundary segments, and `k` the
 * intersection points. The join cost uses each input layer's spatial index for point containment.
 */
export function overlayPolygonLayers(
  layerA: FeatureLayer,
  layerB: FeatureLayer,
): OverlayResult {
  if (!(layerA instanceof FeatureLayer) || !(layerB instanceof FeatureLayer)) {
    throw new TypeError("overlayPolygonLayers expects two FeatureLayer instances");
  }
  const graphA = overlayGraphFromLayer(layerA);
  const graphB = overlayGraphFromLayer(layerB);
  const graph = graphA.overlay(graphB);
  const faces: OverlayFace[] = [];
  for (const faceId of graph.faces()) {
    if (faceId === graph.outerFace()) {
      continue;
    }
    const openRing = graph.faceRing(faceId);
    if (openRing.length < 3) {
      continue;
    }
    const openHoles = graph.faceHoleRings(faceId);
    const sample = interiorPointOfRings(openRing, openHoles);
    const sideA = polygonAttributes(layerA, sample);
    const sideB = polygonAttributes(layerB, sample);
    faces.push({
      faceId,
      ring: closeRing(openRing),
      holes: openHoles.map(closeRing),
      area: graph.faceArea(faceId),
      featuresA: sideA.ids,
      featuresB: sideB.ids,
      attributesA: sideA.attributes,
      attributesB: sideB.attributes,
      attributes: { ...sideA.attributes, ...sideB.attributes },
    });
  }
  return {
    faces,
    graph,
    eulerCharacteristic:
      graph.vertexCount - graph.halfEdgeCount / 2 + graph.faceCount,
  };
}
