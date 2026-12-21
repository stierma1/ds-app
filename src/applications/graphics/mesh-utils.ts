import type { Aabb, Mesh, MeshInput, Vec3 } from "./types.ts";
import {
  aabbFromPoints,
  cloneAabb,
  emptyAabb,
  expandAabbPoint,
  readVec3,
} from "./math.ts";

function validateIndex(value: unknown, vertexCount: number, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer vertex index`);
  }
  if (value < 0 || value >= vertexCount) {
    throw new RangeError(`${name} is out of range for ${vertexCount} vertices`);
  }
  return value;
}

/**
 * O(V + F): validates a mesh input and returns a defensive, immutable snapshot with cached bounds.
 * Triangle indices must be integers inside the vertex array; degenerate triangles are allowed
 * (ray/BSP consumers ignore zero-area faces) but their indices are still validated.
 */
export function materializeMesh(input: MeshInput, fallbackId: string): Mesh {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("mesh must be an object with vertices and triangles");
  }
  const id = input.id ?? fallbackId;
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError("mesh.id must be a non-empty string");
  }
  if (!Array.isArray(input.vertices)) {
    throw new TypeError("mesh.vertices must be an array of [x, y, z] triples");
  }
  const vertices: Vec3[] = input.vertices.map((vertex, index) =>
    readVec3(vertex, `mesh.vertices[${index}]`),
  );
  if (!Array.isArray(input.triangles)) {
    throw new TypeError("mesh.triangles must be an array of index triples");
  }
  const triangles: [number, number, number][] = input.triangles.map(
    (triangle, index) => {
      if (!Array.isArray(triangle) || triangle.length !== 3) {
        throw new TypeError(`mesh.triangles[${index}] must be an index triple`);
      }
      return [
        validateIndex(triangle[0], vertices.length, `mesh.triangles[${index}][0]`),
        validateIndex(triangle[1], vertices.length, `mesh.triangles[${index}][1]`),
        validateIndex(triangle[2], vertices.length, `mesh.triangles[${index}][2]`),
      ] as [number, number, number];
    },
  );
  const materialId = input.materialId ?? "default";
  if (typeof materialId !== "string" || materialId.length === 0) {
    throw new TypeError("mesh.materialId must be a non-empty string");
  }
  const bounds: Aabb =
    vertices.length === 0 ? emptyAabb() : aabbFromPoints(vertices);
  return {
    id,
    vertices,
    triangles,
    materialId,
    bounds,
  };
}

/** O(1): copies a mesh so callers cannot mutate stored vertices or triangles. */
export function cloneMesh(mesh: Mesh): Mesh {
  return {
    id: mesh.id,
    vertices: mesh.vertices.map((vertex) => [vertex[0], vertex[1], vertex[2]] as Vec3),
    triangles: mesh.triangles.map(
      (triangle) => [triangle[0], triangle[1], triangle[2]] as [number, number, number],
    ),
    materialId: mesh.materialId,
    bounds: cloneAabb(mesh.bounds),
  };
}

/** O(F): builds a mesh from explicit triangle triples, sharing no vertices. */
export function meshFromTriangles(
  triangles: readonly (readonly [Vec3, Vec3, Vec3])[],
  options: { id?: string; materialId?: string } = {},
): MeshInput {
  const vertices: Vec3[] = [];
  const indices: [number, number, number][] = [];
  for (let index = 0; index < triangles.length; index++) {
    const triangle = triangles[index] as readonly [Vec3, Vec3, Vec3];
    if (!Array.isArray(triangle) || triangle.length !== 3) {
      throw new TypeError(`triangles[${index}] must have three vertices`);
    }
    const base = vertices.length;
    vertices.push(
      readVec3(triangle[0], `triangles[${index}][0]`),
      readVec3(triangle[1], `triangles[${index}][1]`),
      readVec3(triangle[2], `triangles[${index}][2]`),
    );
    indices.push([base, base + 1, base + 2]);
  }
  return {
    id: options.id,
    vertices,
    triangles: indices,
    materialId: options.materialId,
  };
}

/** Axis-aligned box as a triangle mesh (8 shared vertices, 12 outward-facing triangles). */
export function boxMesh(
  options: {
    id?: string;
    size?: Vec3 | number;
    center?: Vec3;
    materialId?: string;
  } = {},
): MeshInput {
  let hx = 0.5;
  let hy = 0.5;
  let hz = 0.5;
  if (options.size !== undefined) {
    if (typeof options.size === "number") {
      if (!Number.isFinite(options.size) || options.size <= 0) {
        throw new RangeError("box size must be positive");
      }
      hx = hy = hz = options.size / 2;
    } else {
      const size = readVec3(options.size, "size");
      if (size[0] <= 0 || size[1] <= 0 || size[2] <= 0) {
        throw new RangeError("box size components must be positive");
      }
      hx = size[0] / 2;
      hy = size[1] / 2;
      hz = size[2] / 2;
    }
  }
  const center = options.center === undefined ? [0, 0, 0] as Vec3 : readVec3(options.center, "center");
  const vertices: Vec3[] = [
    [center[0] - hx, center[1] - hy, center[2] - hz],
    [center[0] + hx, center[1] - hy, center[2] - hz],
    [center[0] + hx, center[1] + hy, center[2] - hz],
    [center[0] - hx, center[1] + hy, center[2] - hz],
    [center[0] - hx, center[1] - hy, center[2] + hz],
    [center[0] + hx, center[1] - hy, center[2] + hz],
    [center[0] + hx, center[1] + hy, center[2] + hz],
    [center[0] - hx, center[1] + hy, center[2] + hz],
  ];
  const triangles: [number, number, number][] = [
    [1, 2, 6], [1, 6, 5],
    [0, 4, 7], [0, 7, 3],
    [3, 7, 6], [3, 6, 2],
    [0, 1, 5], [0, 5, 4],
    [4, 5, 6], [4, 6, 7],
    [0, 3, 2], [0, 2, 1],
  ];
  return {
    id: options.id,
    vertices,
    triangles,
    materialId: options.materialId,
  };
}

/** Axis-aligned double-sided quad in the XZ plane (`y = height`) as two triangles. */
export function quadMesh(
  options: {
    id?: string;
    width?: number;
    depth?: number;
    center?: Vec3;
    materialId?: string;
  } = {},
): MeshInput {
  const width = options.width ?? 1;
  const depth = options.depth ?? 1;
  if (!Number.isFinite(width) || width <= 0 || !Number.isFinite(depth) || depth <= 0) {
    throw new RangeError("quad width and depth must be positive");
  }
  const center = options.center === undefined ? [0, 0, 0] as Vec3 : readVec3(options.center, "center");
  const hx = width / 2;
  const hz = depth / 2;
  const vertices: Vec3[] = [
    [center[0] - hx, center[1], center[2] - hz],
    [center[0] + hx, center[1], center[2] - hz],
    [center[0] + hx, center[1], center[2] + hz],
    [center[0] - hx, center[1], center[2] + hz],
  ];
  return {
    id: options.id,
    vertices,
    triangles: [[0, 1, 2], [0, 2, 3]],
    materialId: options.materialId,
  };
}

/**
 * O(text): parses the subset of Wavefront OBJ needed for graphics examples (`v`, `f`, and optional
 * `usemtl`). Faces with more than three vertices are fan-triangulated; negative indices are
 * relative to the vertices seen so far. Texture/normal indices are ignored. Malformed records
 * throw TypeError/RangeError.
 */
export function parseObj(
  text: string,
  options: { id?: string; materialId?: string } = {},
): MeshInput {
  if (typeof text !== "string") {
    throw new TypeError("OBJ text must be a string");
  }
  const vertices: Vec3[] = [];
  const triangles: [number, number, number][] = [];
  let materialId = options.materialId;
  const lines = text.split(/\r?\n/);
  for (let lineIndex = 0; lineIndex < lines.length; lineIndex++) {
    const line = (lines[lineIndex] as string).trim();
    if (line.length === 0 || line.startsWith("#")) {
      continue;
    }
    const parts = line.split(/\s+/);
    const tag = parts[0];
    if (tag === "v") {
      if (parts.length < 4) {
        throw new TypeError(`OBJ line ${lineIndex + 1}: vertex needs three coordinates`);
      }
      vertices.push(
        readVec3(
          [Number(parts[1]), Number(parts[2]), Number(parts[3])],
          `OBJ line ${lineIndex + 1} vertex`,
        ),
      );
    } else if (tag === "usemtl") {
      if (parts.length >= 2 && parts[1]) {
        materialId = parts[1];
      }
    } else if (tag === "f") {
      if (parts.length < 4) {
        throw new TypeError(`OBJ line ${lineIndex + 1}: face needs at least three vertices`);
      }
      const indices: number[] = [];
      for (let tokenIndex = 1; tokenIndex < parts.length; tokenIndex++) {
        const token = parts[tokenIndex] as string;
        const raw = Number(token.split("/")[0]);
        if (!Number.isInteger(raw) || raw === 0) {
          throw new TypeError(`OBJ line ${lineIndex + 1}: invalid face index ${token}`);
        }
        const resolved = raw > 0 ? raw - 1 : vertices.length + raw;
        if (resolved < 0 || resolved >= vertices.length) {
          throw new RangeError(`OBJ line ${lineIndex + 1}: face index out of range`);
        }
        indices.push(resolved);
      }
      for (let index = 1; index + 1 < indices.length; index++) {
        triangles.push([
          indices[0] as number,
          indices[index] as number,
          indices[index + 1] as number,
        ]);
      }
    }
  }
  return {
    id: options.id,
    vertices,
    triangles,
    materialId,
  };
}

/** O(V): bounds of a vertex list, exported for callers building meshes by hand. */
export function boundsOfVertices(vertices: readonly Vec3[]): Aabb {
  const bounds = emptyAabb();
  for (const vertex of vertices) {
    expandAabbPoint(bounds, vertex);
  }
  return bounds;
}
