import { PointCloud } from "./point-cloud.ts";
import { TriangleMesh } from "./mesh.ts";

export type PlyFormat = "ascii" | "binary_little_endian";

export interface PlyWriteOptions {
  format?: PlyFormat;
}

export interface PlyReadResult {
  cloud?: PointCloud;
  mesh?: TriangleMesh;
}

type PlyScalarType =
  | "int8"
  | "uint8"
  | "int16"
  | "uint16"
  | "int32"
  | "uint32"
  | "float32"
  | "float64";

interface PlyProperty {
  name: string;
  type: PlyScalarType;
  listCountType?: PlyScalarType;
}

interface PlyElement {
  name: string;
  count: number;
  properties: PlyProperty[];
}

interface ParsedHeader {
  format: PlyFormat;
  elements: PlyElement[];
  bodyStart: number;
}

const TYPE_ALIASES: Record<string, PlyScalarType> = {
  char: "int8",
  int8: "int8",
  uchar: "uint8",
  uint8: "uint8",
  short: "int16",
  int16: "int16",
  ushort: "uint16",
  uint16: "uint16",
  int: "int32",
  int32: "int32",
  uint: "uint32",
  uint32: "uint32",
  float: "float32",
  float32: "float32",
  double: "float64",
  float64: "float64",
};

const TYPE_SIZES: Record<PlyScalarType, number> = {
  int8: 1,
  uint8: 1,
  int16: 2,
  uint16: 2,
  int32: 4,
  uint32: 4,
  float32: 4,
  float64: 8,
};

const INTEGER_RANGES: Partial<Record<PlyScalarType, readonly [number, number]>> = {
  int8: [-128, 127],
  uint8: [0, 255],
  int16: [-32768, 32767],
  uint16: [0, 65535],
  int32: [-2147483648, 2147483647],
  uint32: [0, 4294967295],
};

function resolveType(token: string, name: string): PlyScalarType {
  const type = TYPE_ALIASES[token];
  if (type === undefined) {
    throw new TypeError(`${name} has unknown PLY type ${token}`);
  }
  return type;
}

function isIntegerType(type: PlyScalarType): boolean {
  return INTEGER_RANGES[type] !== undefined;
}

function decodeLine(bytes: Uint8Array, start: number, end: number): string {
  let result = "";
  for (let index = start; index < end; index++) {
    result += String.fromCharCode(bytes[index] as number);
  }
  return result;
}

function parseHeader(bytes: Uint8Array): ParsedHeader {
  const lines: string[] = [];
  let offset = 0;
  let bodyStart = -1;
  while (offset < bytes.length) {
    let newline = offset;
    while (newline < bytes.length && bytes[newline] !== 10) {
      newline++;
    }
    if (newline >= bytes.length) {
      throw new TypeError("truncated PLY header");
    }
    let end = newline;
    if (end > offset && bytes[end - 1] === 13) {
      end--;
    }
    const line = decodeLine(bytes, offset, end);
    lines.push(line);
    offset = newline + 1;
    if (line.trim() === "end_header") {
      bodyStart = offset;
      break;
    }
  }
  if (bodyStart < 0) {
    throw new TypeError("missing PLY end_header");
  }
  if (lines.length === 0 || lines[0]?.trim() !== "ply") {
    throw new TypeError("PLY header must start with ply");
  }
  let format: PlyFormat | undefined;
  const elements: PlyElement[] = [];
  let current: PlyElement | undefined;
  for (let index = 1; index < lines.length; index++) {
    const line = (lines[index] as string).trim();
    if (line.length === 0) {
      continue;
    }
    const tokens = line.split(/\s+/);
    const keyword = tokens[0];
    if (keyword === "comment" || keyword === "obj_info") {
      continue;
    }
    if (keyword === "end_header") {
      break;
    }
    if (keyword === "format") {
      if (tokens.length !== 3 || tokens[2] !== "1.0") {
        throw new TypeError("malformed PLY format line");
      }
      if (tokens[1] !== "ascii" && tokens[1] !== "binary_little_endian") {
        throw new TypeError(`unsupported PLY format ${tokens[1]}`);
      }
      if (format !== undefined) {
        throw new TypeError("duplicate PLY format line");
      }
      format = tokens[1];
      continue;
    }
    if (keyword === "element") {
      if (tokens.length !== 3) {
        throw new TypeError("malformed PLY element line");
      }
      if (!/^\d+$/.test(tokens[2] as string)) {
        throw new TypeError("element count must be a non-negative integer");
      }
      const count = Number(tokens[2]);
      if (!Number.isSafeInteger(count)) {
        throw new TypeError("element count is too large");
      }
      current = {
        name: tokens[1] as string,
        count,
        properties: [],
      };
      elements.push(current);
      continue;
    }
    if (keyword === "property") {
      if (current === undefined) {
        throw new TypeError("PLY property appears before any element");
      }
      if (tokens[1] === "list") {
        if (tokens.length !== 5) {
          throw new TypeError("malformed PLY list property");
        }
        const countType = resolveType(tokens[2] as string, "list count");
        if (!isIntegerType(countType)) {
          throw new TypeError("list count type must be an integer type");
        }
        const itemType = resolveType(tokens[3] as string, "list item");
        const name = tokens[4] as string;
        if (current.properties.some((property) => property.name === name)) {
          throw new TypeError(`duplicate PLY property ${name}`);
        }
        current.properties.push({
          name,
          type: itemType,
          listCountType: countType,
        });
      } else {
        if (tokens.length !== 3) {
          throw new TypeError("malformed PLY property");
        }
        const type = resolveType(tokens[1] as string, "property");
        const name = tokens[2] as string;
        if (current.properties.some((property) => property.name === name)) {
          throw new TypeError(`duplicate PLY property ${name}`);
        }
        current.properties.push({ name, type });
      }
      continue;
    }
    throw new TypeError(`unexpected PLY header line ${line}`);
  }
  if (format === undefined) {
    throw new TypeError("missing PLY format line");
  }
  const vertexElements = elements.filter((element) => element.name === "vertex");
  if (vertexElements.length > 1) {
    throw new TypeError("multiple vertex elements are not supported");
  }
  return { format, elements, bodyStart };
}

function parseAsciiScalar(
  token: string | undefined,
  type: PlyScalarType,
  name: string,
): number {
  if (token === undefined) {
    throw new TypeError("truncated PLY body");
  }
  const value = Number(token);
  if (!Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  const range = INTEGER_RANGES[type];
  if (range !== undefined) {
    if (!Number.isInteger(value)) {
      throw new TypeError(`${name} must be an integer`);
    }
    if (value < range[0] || value > range[1]) {
      throw new TypeError(`${name} is out of range for ${type}`);
    }
  }
  return value;
}

function readBinaryScalar(
  view: DataView,
  state: { offset: number },
  type: PlyScalarType,
): number {
  const size = TYPE_SIZES[type];
  if (state.offset + size > view.byteLength) {
    throw new TypeError("truncated PLY body");
  }
  const offset = state.offset;
  state.offset += size;
  switch (type) {
    case "int8":
      return view.getInt8(offset);
    case "uint8":
      return view.getUint8(offset);
    case "int16":
      return view.getInt16(offset, true);
    case "uint16":
      return view.getUint16(offset, true);
    case "int32":
      return view.getInt32(offset, true);
    case "uint32":
      return view.getUint32(offset, true);
    case "float32":
      return view.getFloat32(offset, true);
    case "float64":
      return view.getFloat64(offset, true);
  }
}

interface VertexLayout {
  element: PlyElement;
  hasNormals: boolean;
  hasColors: boolean;
  colorNames: [string, string, string] | undefined;
}

function inspectVertex(element: PlyElement): VertexLayout {
  const byName = new Map<string, PlyProperty>();
  for (const property of element.properties) {
    byName.set(property.name, property);
  }
  for (const required of ["x", "y", "z"]) {
    const property = byName.get(required);
    if (property === undefined) {
      throw new TypeError(`vertex element is missing property ${required}`);
    }
    if (property.listCountType !== undefined) {
      throw new TypeError(`vertex property ${required} must be a scalar`);
    }
  }
  const normalNames = ["nx", "ny", "nz"];
  const normalPresent = normalNames.map((name) => byName.has(name));
  if (normalPresent.some((present) => present) && !normalPresent.every((present) => present)) {
    throw new TypeError("vertex element must define nx, ny, and nz together");
  }
  for (const name of normalNames) {
    const property = byName.get(name);
    if (property !== undefined && property.listCountType !== undefined) {
      throw new TypeError(`vertex property ${name} must be a scalar`);
    }
  }
  const redNames: [string, string, string] = ["red", "green", "blue"];
  const shortNames: [string, string, string] = ["r", "g", "b"];
  let colorNames: [string, string, string] | undefined;
  for (const names of [redNames, shortNames]) {
    const present = names.map((name) => byName.has(name));
    if (present.some((value) => value) && !present.every((value) => value)) {
      throw new TypeError("vertex element must define all three color properties");
    }
    if (present.every((value) => value)) {
      if (colorNames !== undefined) {
        throw new TypeError("vertex element defines duplicate color properties");
      }
      for (const name of names) {
        const property = byName.get(name) as PlyProperty;
        if (property.listCountType !== undefined || property.type !== "uint8") {
          throw new TypeError("vertex colors must be scalar uchar properties");
        }
      }
      colorNames = names;
    }
  }
  return {
    element,
    hasNormals: normalPresent.every((present) => present),
    hasColors: colorNames !== undefined,
    colorNames,
  };
}

interface FaceLayout {
  element: PlyElement;
  property: PlyProperty;
}

function inspectFace(element: PlyElement): FaceLayout {
  const property = element.properties.find(
    (entry) => entry.name === "vertex_indices" || entry.name === "vertex_index",
  );
  if (property === undefined) {
    throw new TypeError("face element is missing property vertex_indices");
  }
  if (property.listCountType === undefined) {
    throw new TypeError("face vertex_indices must be a list property");
  }
  if (INTEGER_RANGES[property.type] === undefined) {
    throw new TypeError("face vertex_indices must hold integers");
  }
  return { element, property };
}

function readPlyBytes(bytes: Uint8Array): PlyReadResult {
  const header = parseHeader(bytes);
  const vertexElement = header.elements.find((element) => element.name === "vertex");
  const vertexLayout =
    vertexElement === undefined ? undefined : inspectVertex(vertexElement);
  const faceElement = header.elements.find((element) => element.name === "face");
  const faceLayout =
    faceElement === undefined ? undefined : inspectFace(faceElement);
  const faces: number[][] = [];
  let positions: Float32Array | undefined;
  let normals: Float32Array | undefined;
  let colors: Uint8Array | undefined;
  if (vertexLayout !== undefined) {
    const count = vertexLayout.element.count;
    positions = new Float32Array(count * 3);
    if (vertexLayout.hasNormals) {
      normals = new Float32Array(count * 3);
    }
    if (vertexLayout.hasColors) {
      colors = new Uint8Array(count * 3);
    }
  }
  if (header.format === "ascii") {
    const body = new TextDecoder("latin1").decode(bytes.subarray(header.bodyStart));
    const tokens = body.trim().length === 0 ? [] : body.trim().split(/\s+/);
    let tokenIndex = 0;
    const nextScalar = (type: PlyScalarType, name: string): number => {
      const token = tokens[tokenIndex++];
      return parseAsciiScalar(token, type, name);
    };
    for (const element of header.elements) {
      const isVertex = vertexLayout !== undefined && element === vertexLayout.element;
      const isFace = faceLayout !== undefined && element === faceLayout.element;
      for (let row = 0; row < element.count; row++) {
        const base = row * 3;
        const faceRow: number[] | undefined = isFace ? [] : undefined;
        for (const property of element.properties) {
          if (property.listCountType !== undefined) {
            const count = nextScalar(property.listCountType, `${element.name}.${property.name} count`);
            if (count < 0) {
              throw new TypeError("PLY list count must be non-negative");
            }
            if (tokenIndex + count > tokens.length) {
              throw new TypeError("truncated PLY body");
            }
            if (isFace && property === faceLayout!.property) {
              for (let item = 0; item < count; item++) {
                faceRow!.push(
                  nextScalar(property.type, `${element.name}.${property.name}`),
                );
              }
            } else {
              for (let item = 0; item < count; item++) {
                nextScalar(property.type, `${element.name}.${property.name}`);
              }
            }
            continue;
          }
          const value = nextScalar(property.type, `${element.name}.${property.name}`);
          if (!isVertex) {
            continue;
          }
          if (property.name === "x") {
            positions![base] = value;
          } else if (property.name === "y") {
            positions![base + 1] = value;
          } else if (property.name === "z") {
            positions![base + 2] = value;
          } else if (property.name === "nx") {
            normals![base] = value;
          } else if (property.name === "ny") {
            normals![base + 1] = value;
          } else if (property.name === "nz") {
            normals![base + 2] = value;
          } else if (
            vertexLayout!.colorNames !== undefined &&
            property.name === vertexLayout!.colorNames[0]
          ) {
            colors![base] = value;
          } else if (
            vertexLayout!.colorNames !== undefined &&
            property.name === vertexLayout!.colorNames[1]
          ) {
            colors![base + 1] = value;
          } else if (
            vertexLayout!.colorNames !== undefined &&
            property.name === vertexLayout!.colorNames[2]
          ) {
            colors![base + 2] = value;
          }
        }
        if (faceRow !== undefined) {
          faces.push(faceRow);
        }
      }
    }
  } else {
    const view = new DataView(
      bytes.buffer,
      bytes.byteOffset,
      bytes.byteLength,
    );
    const state = { offset: header.bodyStart };
    const nextScalar = (type: PlyScalarType, name: string): number =>
      parseAndCheckBinary(view, state, type, name);
    for (const element of header.elements) {
      const isVertex = vertexLayout !== undefined && element === vertexLayout.element;
      const isFace = faceLayout !== undefined && element === faceLayout.element;
      for (let row = 0; row < element.count; row++) {
        const base = row * 3;
        const faceRow: number[] | undefined = isFace ? [] : undefined;
        for (const property of element.properties) {
          if (property.listCountType !== undefined) {
            const count = nextScalar(property.listCountType, `${element.name}.${property.name} count`);
            if (count < 0) {
              throw new TypeError("PLY list count must be non-negative");
            }
            const itemSize = TYPE_SIZES[property.type];
            if (state.offset + count * itemSize > view.byteLength) {
              throw new TypeError("truncated PLY body");
            }
            if (isFace && property === faceLayout!.property) {
              for (let item = 0; item < count; item++) {
                faceRow!.push(
                  nextScalar(property.type, `${element.name}.${property.name}`),
                );
              }
            } else {
              state.offset += count * itemSize;
            }
            continue;
          }
          const value = nextScalar(property.type, `${element.name}.${property.name}`);
          if (!isVertex) {
            continue;
          }
          if (property.name === "x") {
            positions![base] = value;
          } else if (property.name === "y") {
            positions![base + 1] = value;
          } else if (property.name === "z") {
            positions![base + 2] = value;
          } else if (property.name === "nx") {
            normals![base] = value;
          } else if (property.name === "ny") {
            normals![base + 1] = value;
          } else if (property.name === "nz") {
            normals![base + 2] = value;
          } else if (
            vertexLayout!.colorNames !== undefined &&
            property.name === vertexLayout!.colorNames[0]
          ) {
            colors![base] = value;
          } else if (
            vertexLayout!.colorNames !== undefined &&
            property.name === vertexLayout!.colorNames[1]
          ) {
            colors![base + 1] = value;
          } else if (
            vertexLayout!.colorNames !== undefined &&
            property.name === vertexLayout!.colorNames[2]
          ) {
            colors![base + 2] = value;
          }
        }
        if (faceRow !== undefined) {
          faces.push(faceRow);
        }
      }
    }
  }
  if (positions === undefined) {
    return {};
  }
  const vertexCount = positions.length / 3;
  const indices: number[] = [];
  for (const face of faces) {
    if (face.length < 3) {
      throw new TypeError("PLY face must have at least three vertices");
    }
    for (const vertex of face) {
      if (!Number.isInteger(vertex) || vertex < 0 || vertex >= vertexCount) {
        throw new TypeError("PLY face index is out of range");
      }
    }
    for (let corner = 1; corner + 1 < face.length; corner++) {
      indices.push(
        face[0] as number,
        face[corner] as number,
        face[corner + 1] as number,
      );
    }
  }
  const cloud = PointCloud.fromArrays(positions, {
    normals,
    colors,
    copy: false,
  });
  if (faceLayout !== undefined) {
    const mesh = new TriangleMesh({
      positions,
      indices: Uint32Array.from(indices),
      normals,
      colors,
      copy: false,
    });
    return { cloud, mesh };
  }
  return { cloud };
}

function parseAndCheckBinary(
  view: DataView,
  state: { offset: number },
  type: PlyScalarType,
  name: string,
): number {
  const value = readBinaryScalar(view, state, type);
  if (!Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

export function readPly(input: string | Uint8Array): PlyReadResult {
  let bytes: Uint8Array;
  if (typeof input === "string") {
    bytes = new Uint8Array(input.length);
    for (let index = 0; index < input.length; index++) {
      bytes[index] = input.charCodeAt(index) & 0xff;
    }
  } else if (input instanceof Uint8Array) {
    bytes = input;
  } else {
    throw new TypeError("PLY input must be a string or Uint8Array");
  }
  return readPlyBytes(bytes);
}

function headerText(
  format: PlyFormat,
  vertexCount: number,
  hasNormals: boolean,
  hasColors: boolean,
  faceCount?: number,
): string {
  const lines = [
    "ply",
    `format ${format} 1.0`,
    `element vertex ${vertexCount}`,
    "property float x",
    "property float y",
    "property float z",
  ];
  if (hasNormals) {
    lines.push(
      "property float nx",
      "property float ny",
      "property float nz",
    );
  }
  if (hasColors) {
    lines.push(
      "property uchar red",
      "property uchar green",
      "property uchar blue",
    );
  }
  if (faceCount !== undefined) {
    lines.push(
      `element face ${faceCount}`,
      "property list uchar int vertex_indices",
    );
  }
  lines.push("end_header");
  return `${lines.join("\n")}\n`;
}

export function writePly(
  geometry: PointCloud | TriangleMesh,
  options: PlyWriteOptions = {},
): string | Uint8Array {
  if (!(geometry instanceof PointCloud) && !(geometry instanceof TriangleMesh)) {
    throw new TypeError("geometry must be a PointCloud or TriangleMesh");
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("options must be an object");
  }
  const format = options.format === undefined ? "ascii" : options.format;
  if (format !== "ascii" && format !== "binary_little_endian") {
    throw new TypeError("format must be ascii or binary_little_endian");
  }
  const isMesh = geometry instanceof TriangleMesh;
  const positions = geometry.positions;
  const normals = geometry.normals;
  const colors = geometry.colors;
  const n = isMesh ? geometry.vertexCount : geometry.size;
  const indices = isMesh ? geometry.indices : undefined;
  const faceCount = isMesh ? geometry.faceCount : undefined;
  const header = headerText(
    format,
    n,
    normals !== undefined,
    colors !== undefined,
    faceCount,
  );
  if (format === "ascii") {
    const lines: string[] = [header.slice(0, -1)];
    for (let index = 0; index < n; index++) {
      const base = index * 3;
      const parts: string[] = [
        String(positions[base]),
        String(positions[base + 1]),
        String(positions[base + 2]),
      ];
      if (normals !== undefined) {
        parts.push(
          String(normals[base]),
          String(normals[base + 1]),
          String(normals[base + 2]),
        );
      }
      if (colors !== undefined) {
        parts.push(
          String(colors[base]),
          String(colors[base + 1]),
          String(colors[base + 2]),
        );
      }
      lines.push(parts.join(" "));
    }
    if (indices !== undefined && faceCount !== undefined) {
      for (let face = 0; face < faceCount; face++) {
        const base = face * 3;
        lines.push(
          `3 ${indices[base]} ${indices[base + 1]} ${indices[base + 2]}`,
        );
      }
    }
    return `${lines.join("\n")}\n`;
  }
  const headerBytes = new TextEncoder().encode(header);
  const vertexRecordSize =
    12 + (normals !== undefined ? 12 : 0) + (colors !== undefined ? 3 : 0);
  const faceRecordSize = 1 + 12;
  const result = new Uint8Array(
    headerBytes.length +
      n * vertexRecordSize +
      (faceCount ?? 0) * faceRecordSize,
  );
  result.set(headerBytes, 0);
  const view = new DataView(result.buffer);
  let offset = headerBytes.length;
  for (let index = 0; index < n; index++) {
    const base = index * 3;
    view.setFloat32(offset, positions[base] as number, true);
    view.setFloat32(offset + 4, positions[base + 1] as number, true);
    view.setFloat32(offset + 8, positions[base + 2] as number, true);
    offset += 12;
    if (normals !== undefined) {
      view.setFloat32(offset, normals[base] as number, true);
      view.setFloat32(offset + 4, normals[base + 1] as number, true);
      view.setFloat32(offset + 8, normals[base + 2] as number, true);
      offset += 12;
    }
    if (colors !== undefined) {
      result[offset] = colors[base] as number;
      result[offset + 1] = colors[base + 1] as number;
      result[offset + 2] = colors[base + 2] as number;
      offset += 3;
    }
  }
  if (indices !== undefined && faceCount !== undefined) {
    for (let face = 0; face < faceCount; face++) {
      const base = face * 3;
      result[offset] = 3;
      offset += 1;
      view.setInt32(offset, indices[base] as number, true);
      view.setInt32(offset + 4, indices[base + 1] as number, true);
      view.setInt32(offset + 8, indices[base + 2] as number, true);
      offset += 12;
    }
  }
  return result;
}
