import {
  assertFiniteNumber,
  assertNonNegativeNumber,
  assertPositiveNumber,
  assertVoxelOptions,
  readVec3,
} from "./voxel-channel.ts";

export interface VoxelTraversalStep {
  voxel: [number, number, number];
  tEnter: number;
  tExit: number;
}

export function* traverseVoxels(
  origin: readonly [number, number, number],
  direction: readonly [number, number, number],
  options: {
    voxelSize: number;
    maxDistance: number;
    minDistance?: number;
  },
): Generator<VoxelTraversalStep> {
  const start = readVec3(origin, "origin");
  const dir = readVec3(direction, "direction");
  const input = assertVoxelOptions(options);
  const voxelSize = assertPositiveNumber(input.voxelSize, "voxelSize");
  const rawMax = input.maxDistance;
  let maxDistance: number;
  if (rawMax === Number.POSITIVE_INFINITY) {
    maxDistance = Number.POSITIVE_INFINITY;
  } else {
    maxDistance = assertFiniteNumber(rawMax, "maxDistance");
    if (maxDistance < 0) {
      throw new RangeError("maxDistance must be non-negative");
    }
  }
  const minDistance =
    input.minDistance === undefined
      ? 0
      : assertNonNegativeNumber(input.minDistance, "minDistance");
  if (maxDistance < minDistance) {
    throw new RangeError("maxDistance must be at least minDistance");
  }
  const speed = Math.hypot(dir[0], dir[1], dir[2]);
  if (!(speed > 0) || !Number.isFinite(speed)) {
    throw new RangeError("direction must be a finite non-zero vector");
  }

  const dx = dir[0];
  const dy = dir[1];
  const dz = dir[2];
  const px = start[0] + minDistance * dx;
  const py = start[1] + minDistance * dy;
  const pz = start[2] + minDistance * dz;
  let vx = Math.floor(px / voxelSize);
  let vy = Math.floor(py / voxelSize);
  let vz = Math.floor(pz / voxelSize);

  let tMaxX: number;
  let tMaxY: number;
  let tMaxZ: number;
  let tDeltaX: number;
  let tDeltaY: number;
  let tDeltaZ: number;
  let stepX = 0;
  let stepY = 0;
  let stepZ = 0;

  if (dx > 0) {
    stepX = 1;
    tMaxX = minDistance + ((vx + 1) * voxelSize - px) / dx;
    tDeltaX = voxelSize / dx;
  } else if (dx < 0) {
    stepX = -1;
    tMaxX = minDistance + (vx * voxelSize - px) / dx;
    tDeltaX = -voxelSize / dx;
  } else {
    tMaxX = Number.POSITIVE_INFINITY;
    tDeltaX = Number.POSITIVE_INFINITY;
  }
  if (dy > 0) {
    stepY = 1;
    tMaxY = minDistance + ((vy + 1) * voxelSize - py) / dy;
    tDeltaY = voxelSize / dy;
  } else if (dy < 0) {
    stepY = -1;
    tMaxY = minDistance + (vy * voxelSize - py) / dy;
    tDeltaY = -voxelSize / dy;
  } else {
    tMaxY = Number.POSITIVE_INFINITY;
    tDeltaY = Number.POSITIVE_INFINITY;
  }
  if (dz > 0) {
    stepZ = 1;
    tMaxZ = minDistance + ((vz + 1) * voxelSize - pz) / dz;
    tDeltaZ = voxelSize / dz;
  } else if (dz < 0) {
    stepZ = -1;
    tMaxZ = minDistance + (vz * voxelSize - pz) / dz;
    tDeltaZ = -voxelSize / dz;
  } else {
    tMaxZ = Number.POSITIVE_INFINITY;
    tDeltaZ = Number.POSITIVE_INFINITY;
  }

  let tEnter = minDistance;
  while (true) {
    if (tEnter > maxDistance) {
      return;
    }
    let tNext = tMaxX;
    let axis = 0;
    if (tMaxY < tNext) {
      tNext = tMaxY;
      axis = 1;
    }
    if (tMaxZ < tNext) {
      tNext = tMaxZ;
      axis = 2;
    }
    const tExit = Math.min(tNext, maxDistance);
    if (tEnter <= tExit) {
      yield {
        voxel: [vx, vy, vz],
        tEnter,
        tExit,
      };
    }
    if (!Number.isFinite(tNext) || tNext > maxDistance) {
      return;
    }
    if (axis === 0) {
      vx += stepX;
      tMaxX += tDeltaX;
    } else if (axis === 1) {
      vy += stepY;
      tMaxY += tDeltaY;
    } else {
      vz += stepZ;
      tMaxZ += tDeltaZ;
    }
    tEnter = tNext;
  }
}
