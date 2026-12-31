import test from "node:test";
import assert from "node:assert/strict";
import {
  DenseVoxelGrid,
  HalfEdgeMesh,
  TSDFVolume,
  TriangleMesh,
  marchingCubes,
  readPly,
  smoothMesh,
  writePly,
} from "../../src/reconstruction/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function gridMesh(n: number): HalfEdgeMesh {
  const positions: number[] = [];
  const indices: number[] = [];
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      positions.push(x, (Math.sin(x * 0.7) + Math.cos(z * 0.4)) * 0.1, z);
    }
  }
  for (let z = 0; z < n - 1; z++) {
    for (let x = 0; x < n - 1; x++) {
      const a = z * n + x;
      const b = a + 1;
      const c = a + n;
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }
  return HalfEdgeMesh.fromTriangles(positions, indices);
}

function topology(mesh: TriangleMesh): {
  edges: number;
  euler: number;
  watertight: boolean;
} {
  const edges = new Map<string, number>();
  for (let face = 0; face < mesh.faceCount; face++) {
    const tri = [
      mesh.indices[3 * face]!,
      mesh.indices[3 * face + 1]!,
      mesh.indices[3 * face + 2]!,
    ];
    for (let corner = 0; corner < 3; corner++) {
      const u = tri[corner]!;
      const v = tri[(corner + 1) % 3]!;
      const key = u < v ? `${u},${v}` : `${v},${u}`;
      edges.set(key, (edges.get(key) ?? 0) + 1);
    }
  }
  return {
    edges: edges.size,
    euler: mesh.vertexCount - edges.size + mesh.faceCount,
    watertight: mesh.isWatertight(),
  };
}

function fieldGrid(
  dimensions: readonly [number, number, number],
  origin: readonly [number, number, number],
  field: (x: number, y: number, z: number) => number,
): DenseVoxelGrid {
  const grid = new DenseVoxelGrid({
    dimensions,
    voxelSize: 1,
    origin,
    channels: { value: "float32" },
  });
  for (let z = 0; z < dimensions[2]; z++) {
    for (let y = 0; y < dimensions[1]; y++) {
      for (let x = 0; x < dimensions[0]; x++) {
        grid.set(
          "value",
          x,
          y,
          z,
          field(origin[0] + x, origin[1] + y, origin[2] + z),
        );
      }
    }
  }
  return grid;
}

test("TriangleMesh cleaning, components, watertightness, volume, and A6 conversion", () => {
  const positions = new Float32Array([
    0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
    0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1,
  ]);
  const indices = new Uint32Array([
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
  ]);
  const raw = new TriangleMesh({ positions, indices });
  const welded = raw.weld(1e-6);
  assert.equal(welded.vertexCount, 8);
  assert.equal(welded.faceCount, 12);
  assert.equal(welded.validate(), true);
  assert.equal(welded.isWatertight(), true);
  assert.ok(Math.abs(welded.area() - 6) < 1e-5);
  assert.ok(Math.abs(Math.abs(welded.volume()) - 1) < 1e-5);
  assert.deepEqual(welded.components(), {
    count: 1,
    faceLabels: new Int32Array(12),
  });
  const split = new TriangleMesh({
    positions: new Float32Array([
      0, 0, 0, 1, 0, 0, 0, 1, 0,
      1, 0, 0, 0, 1, 0, 1, 1, 0,
    ]),
    indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
  });
  const merged = split.weld(1e-6);
  assert.equal(merged.vertexCount, 4);
  assert.equal(merged.faceCount, 2);
  const degenerate = new TriangleMesh({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]),
    indices: new Uint32Array([0, 1, 2]),
  });
  assert.equal(degenerate.removeDegenerate(1e-9).faceCount, 0);
  welded.computeNormals("angle");
  assert.equal(welded.normals?.length, 24);
  assert.equal(welded.validate(), true);
  const editable = welded.toEditableMesh();
  const roundTrip = TriangleMesh.fromEditableMesh(editable);
  assert.equal(roundTrip.faceCount, welded.faceCount);
  assert.deepEqual(Array.from(roundTrip.positions), Array.from(welded.positions));
  const halfEdge = welded.toHalfEdge();
  assert.equal(halfEdge.validate(), true);
  assert.equal(halfEdge.genus(), 0);
});

test("HalfEdgeMesh rejects non-manifold inputs and reports boundary loops", () => {
  assert.throws(
    () =>
      HalfEdgeMesh.fromTriangles(
        [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 1, 2, 0, 1, 3],
      ),
    /edge \(0, 1\)/,
  );
  assert.throws(
    () =>
      HalfEdgeMesh.fromTriangles(
        [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0],
        [0, 1, 2, 1, 0, 3, 0, 1, 4],
      ),
    /edge \(0, 1\)/,
  );
  assert.throws(
    () =>
      HalfEdgeMesh.fromTriangles(
        [0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0],
        [0, 1, 2, 0, 3, 4],
      ),
    /vertex 0/,
  );
  const mesh = gridMesh(3);
  assert.equal(mesh.validate(), true);
  assert.equal(mesh.vertexCount, 9);
  assert.equal(mesh.faceCount, 8);
  assert.equal(mesh.eulerCharacteristic(), 1);
  assert.equal(mesh.boundaryLoops().length, 1);
  assert.equal(mesh.boundaryLoops()[0]!.length, 8);
  assert.equal(mesh.isBoundaryVertex(4), false);
  assert.equal(mesh.isBoundaryVertex(0), true);
  assert.equal(mesh.valence(4), 6);
  assert.equal(mesh.valence(0), 2);
  assert.deepEqual([...mesh.vertexRing(0)].sort((a, b) => a - b), [1, 3]);
  assert.throws(() => mesh.twin(0.5), TypeError);
  assert.throws(() => mesh.twin(999), RangeError);
  assert.throws(() => mesh.flip(mesh.outgoing(0)), RangeError);
  assert.throws(() => mesh.split(mesh.outgoing(0), 0), RangeError);
  assert.equal(mesh.isBoundaryEdge(mesh.outgoing(0)), true);
});

test("HalfEdgeMesh round-trips serialization and survives flips, splits, and collapses", () => {
  const mesh = gridMesh(5);
  const random = seeded(17);
  let flips = 0;
  let splits = 0;
  let collapses = 0;
  for (let iteration = 0; iteration < 400; iteration++) {
    const candidates: number[] = [];
    for (let vertex = 0; vertex < 200; vertex++) {
      try {
        let current = mesh.outgoing(vertex);
        if (current < 0) continue;
        const start = current;
        let guard = 0;
        do {
          candidates.push(current);
          current = mesh.next(mesh.twin(current));
        } while (current !== start && ++guard < 1000);
      } catch {
        continue;
      }
    }
    if (candidates.length === 0) break;
    const h = candidates[Math.floor(random() * candidates.length)]!;
    const choice = random();
    if (choice < 0.3 && mesh.canFlip(h)) {
      mesh.flip(h);
      flips++;
    } else if (choice < 0.65) {
      mesh.split(h, 0.25 + 0.5 * random());
      splits++;
    } else if (mesh.canCollapse(h)) {
      mesh.collapse(h);
      collapses++;
    }
    const issue = mesh.validate();
    assert.equal(issue, true, `invalid after operation ${iteration}: ${issue}`);
  }
  assert.ok(flips + splits + collapses > 50);
  const beforeMapLength = mesh.vertexCount;
  const map = mesh.compact();
  assert.ok(map.length >= beforeMapLength);
  assert.equal(mesh.validate(), true);
  const restored = HalfEdgeMesh.deserialize(mesh.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.vertexCount, mesh.vertexCount);
  assert.equal(restored.faceCount, mesh.faceCount);
  assert.equal(restored.halfEdgeCount, mesh.halfEdgeCount);
  const converted = mesh.toTriangleMesh();
  assert.equal(converted.faceCount, mesh.faceCount);
  assert.equal(converted.validate(), true);
  assert.throws(
    () => HalfEdgeMesh.deserialize({ type: "HalfEdgeMesh", version: 1 }),
    TypeError,
  );
});

test("canCollapse enforces the link condition and preserves manifold topology", () => {
  const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
  const indices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
  const tetrahedron = HalfEdgeMesh.fromTriangles(positions, indices);
  assert.equal(tetrahedron.validate(), true);
  assert.equal(tetrahedron.genus(), 0);
  assert.equal(tetrahedron.canFlip(tetrahedron.outgoing(0)), false);
  const open = gridMesh(3);
  let allowed = 0;
  for (let vertex = 0; vertex < 20; vertex++) {
    try {
      const h = open.outgoing(vertex);
      if (h >= 0 && open.canCollapse(h)) {
        allowed++;
      }
    } catch {
      continue;
    }
  }
  assert.ok(allowed > 0);
});

test("marchingCubes produces welded, oriented, watertight spheres and tori", () => {
  const sphereGrid = fieldGrid(
    [20, 20, 20],
    [-9.5, -9.5, -9.5],
    (x, y, z) => Math.hypot(x, y, z) - 6,
  );
  const sphere = marchingCubes(sphereGrid);
  const sphereTopology = topology(sphere);
  assert.equal(sphereTopology.watertight, true);
  assert.equal(sphereTopology.euler, 2);
  assert.equal(sphere.validate(), true);
  const sphereHalf = sphere.toHalfEdge();
  assert.equal(sphereHalf.validate(), true);
  assert.equal(sphereHalf.genus(), 0);
  for (let face = 0; face < sphere.faceCount; face++) {
    const ia = sphere.indices[3 * face]!;
    const ib = sphere.indices[3 * face + 1]!;
    const ic = sphere.indices[3 * face + 2]!;
    const a = [sphere.positions[3 * ia]!, sphere.positions[3 * ia + 1]!, sphere.positions[3 * ia + 2]!];
    const b = [sphere.positions[3 * ib]!, sphere.positions[3 * ib + 1]!, sphere.positions[3 * ib + 2]!];
    const c = [sphere.positions[3 * ic]!, sphere.positions[3 * ic + 1]!, sphere.positions[3 * ic + 2]!];
    const u = [b[0]! - a[0]!, b[1]! - a[1]!, b[2]! - a[2]!];
    const v = [c[0]! - a[0]!, c[1]! - a[1]!, c[2]! - a[2]!];
    const normal = [
      u[1]! * v[2]! - u[2]! * v[1]!,
      u[2]! * v[0]! - u[0]! * v[2]!,
      u[0]! * v[1]! - u[1]! * v[0]!,
    ];
    const midpoint = [
      (a[0]! + b[0]! + c[0]!) / 3,
      (a[1]! + b[1]! + c[1]!) / 3,
      (a[2]! + b[2]! + c[2]!) / 3,
    ];
    assert.ok(
      normal[0]! * midpoint[0]! + normal[1]! * midpoint[1]! + normal[2]! * midpoint[2]! > 0,
    );
  }
  const torusGrid = fieldGrid(
    [26, 20, 26],
    [-12.5, -9.5, -12.5],
    (x, y, z) => Math.hypot(Math.hypot(x, z) - 6.5, y) - 2.5,
  );
  const torus = marchingCubes(torusGrid);
  const torusTopology = topology(torus);
  assert.equal(torusTopology.watertight, true);
  assert.equal(torusTopology.euler, 0);
  assert.equal(torus.toHalfEdge().genus(), 1);

  const single = new DenseVoxelGrid({
    dimensions: [2, 2, 2],
    voxelSize: 1,
    channels: { value: "float32" },
    fill: { value: 1 },
  });
  single.set("value", 0, 0, 0, -1);
  const corner = marchingCubes(single);
  assert.equal(corner.faceCount, 1);
  assert.equal(corner.vertexCount, 3);

  const weighted = fieldGrid(
    [8, 8, 8],
    [-3.5, -3.5, -3.5],
    (x, y, z) => Math.hypot(x, y, z) - 2.5,
  );
  const weightGrid = new DenseVoxelGrid({
    dimensions: [8, 8, 8],
    voxelSize: 1,
    origin: [-3.5, -3.5, -3.5],
    channels: { value: "float32", weight: "float32" },
    fill: { weight: 1 },
  });
  for (let z = 0; z < 8; z++) {
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        weightGrid.set("value", x, y, z, weighted.get("value", x, y, z));
        weightGrid.set("weight", x, y, z, y >= 4 ? 1 : 0);
      }
    }
  }
  const clipped = marchingCubes(weightGrid, {
    channel: "value",
    weightChannel: "weight",
    minWeight: 0.5,
  });
  assert.ok(clipped.faceCount > 0);
  assert.ok(clipped.faceCount < marchingCubes(weighted).faceCount);
  assert.equal(clipped.validate(), true);
});

test("marchingCubes extracts a closed TSDF surface across block borders", () => {
  const volume = new TSDFVolume({ voxelSize: 0.1, truncation: 0.2 });
  for (const [bx, by, bz] of [
    [0, 0, 0],
    [-1, 0, 0],
  ] as const) {
    const block = volume.blocks.allocate(bx, by, bz);
    const tsdf = block.channel("tsdf") as Float32Array;
    const weight = block.channel("weight") as Float32Array;
    weight.fill(1);
    for (let z = 0; z < 8; z++) {
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          const gx = bx * 8 + x;
          const worldX = (gx + 0.5) * 0.1;
          const worldY = (y + 0.5) * 0.1;
          const worldZ = (z + 0.5) * 0.1;
          const distance =
            Math.hypot(worldX - 0.35, worldY - 0.4, worldZ - 0.4) - 0.22;
          tsdf[(z * 8 + y) * 8 + x] = Math.max(-1, Math.min(1, distance / 0.2));
        }
      }
    }
  }
  const mesh = marchingCubes(volume);
  assert.ok(mesh.faceCount > 0);
  assert.equal(mesh.isWatertight(), true);
  assert.equal(topology(mesh).euler, 2);
  assert.equal(mesh.validate(), true);
});

test("smoothMesh supports explicit and implicit uniform and cotangent smoothing", () => {
  const heap = (): HalfEdgeMesh => {
    const mesh = gridMesh(4);
    mesh.setPosition(5, [1, 1.2, 1]);
    return mesh;
  };
  const explicit = heap();
  const result = smoothMesh(explicit, {
    method: "uniform",
    lambda: 0.5,
    iterations: 1,
  });
  assert.deepEqual(result, { iterations: 1, status: "converged" });
  assert.ok(explicit.position(5)[1] < 1.2);
  assert.equal(explicit.validate(), true);
  assert.deepEqual(explicit.position(0), heap().position(0));

  const implicit = heap();
  const before = implicit.position(5);
  const implicitResult = smoothMesh(implicit, {
    method: "uniform",
    lambda: 0.5,
    iterations: 2,
    implicit: true,
  });
  assert.deepEqual(implicitResult, { iterations: 2, status: "converged" });
  assert.ok(implicit.position(5)[1] < before[1]);
  assert.equal(implicit.validate(), true);

  const cotangent = heap();
  const cotResult = smoothMesh(cotangent, {
    method: "cotangent",
    lambda: 0.05,
    iterations: 2,
    implicit: true,
  });
  assert.deepEqual(cotResult, { iterations: 2, status: "converged" });
  assert.equal(cotangent.validate(), true);
  for (const vertex of [0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15]) {
    assert.deepEqual(cotangent.position(vertex), heap().position(vertex));
  }
  assert.throws(
    () => smoothMesh(heap(), { method: "bad" as never, lambda: 0.5 }),
    TypeError,
  );
  assert.throws(
    () => smoothMesh(heap(), { method: "uniform", lambda: -1 }),
    RangeError,
  );
  assert.throws(
    () => smoothMesh(heap(), { method: "uniform", lambda: 0.5, iterations: 0 }),
    RangeError,
  );
});

test("PLY reader and writer round-trip meshes and triangulate polygons", () => {
  const mesh = gridMesh(3).toTriangleMesh();
  mesh.computeNormals();
  for (const format of ["ascii", "binary_little_endian"] as const) {
    const encoded = writePly(mesh, { format });
    const decoded = readPly(encoded);
    assert.ok(decoded.mesh !== undefined);
    assert.ok(decoded.cloud !== undefined);
    assert.equal(decoded.mesh.faceCount, mesh.faceCount);
    assert.equal(decoded.mesh.vertexCount, mesh.vertexCount);
    assert.equal(decoded.mesh.validate(), true);
    assert.deepEqual(Array.from(decoded.mesh.indices), Array.from(mesh.indices));
    assert.deepEqual(Array.from(decoded.mesh.positions), Array.from(mesh.positions));
    assert.equal(decoded.cloud.size, mesh.vertexCount);
  }
  const quad = [
    "ply",
    "format ascii 1.0",
    "element vertex 4",
    "property float x",
    "property float y",
    "property float z",
    "element face 1",
    "property list uchar int vertex_indices",
    "end_header",
    "0 0 0",
    "1 0 0",
    "1 1 0",
    "0 1 0",
    "4 0 1 2 3",
  ].join("\n");
  const decodedQuad = readPly(quad);
  assert.equal(decodedQuad.cloud?.size, 4);
  assert.equal(decodedQuad.mesh?.faceCount, 2);
  assert.deepEqual(Array.from(decodedQuad.mesh!.indices), [0, 1, 2, 0, 2, 3]);
  assert.throws(
    () =>
      readPly(
        quad.replace("4 0 1 2 3", "3 0 1 9"),
      ),
    TypeError,
  );
});
