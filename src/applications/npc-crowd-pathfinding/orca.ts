import { dot2, readNonNegative, readPositive } from "./geometry.ts";
import type {
  CrowdPoint,
  OrcaAgentState,
  OrcaHalfPlane,
  OrcaNeighbor,
  OrcaSolveOptions,
  OrcaSolution,
  WallSegment,
} from "./types.ts";

const EPSILON = 1e-12;

function worldFromAxis(
  pUnit: CrowdPoint,
  pPerp: CrowdPoint,
  x: number,
  y: number,
): CrowdPoint {
  return [
    pUnit[0] * x + pPerp[0] * y,
    pUnit[1] * x + pPerp[1] * y,
  ];
}

interface VoClosest {
  point: CrowdPoint;
  normal: CrowdPoint;
}

/**
 * Closest point on the boundary of the velocity obstacle for two discs over horizon T,
 * plus the outward normal at that point. Valid when the discs are not already overlapping.
 */
function closestVelocityObstacleBoundary(
  p: CrowdPoint,
  r: CrowdPoint,
  combinedRadius: number,
  horizon: number,
): VoClosest {
  const d = Math.sqrt(p[0] * p[0] + p[1] * p[1]);
  const ux = p[0] / d;
  const uy = p[1] / d;
  const pUnit: CrowdPoint = [ux, uy];
  const pPerp: CrowdPoint = [-uy, ux];
  const rx = r[0] * ux + r[1] * uy;
  const ry = r[0] * -uy + r[1] * ux;
  const R = combinedRadius;
  const T = horizon;
  const centerX = d / T;
  const radius = R / T;
  const leg = Math.sqrt(Math.max(0, d * d - R * R));
  const cosAlpha = R / d;
  const sinAlpha = leg / d;

  interface TangentPoint {
    point: [number, number];
    normal: [number, number];
  }
  const tangentPoint = (sign: number): TangentPoint => ({
    point: [centerX - radius * cosAlpha, radius * sign * sinAlpha],
    normal: [-cosAlpha, sign * sinAlpha],
  });
  const upper = tangentPoint(1);
  const lower = tangentPoint(-1);

  let bestDistance = Number.POSITIVE_INFINITY;
  let bestX = 0;
  let bestY = 0;
  let bestNx = 1;
  let bestNy = 0;
  const consider = (
    x: number,
    y: number,
    nx: number,
    ny: number,
  ): void => {
    const dx = rx - x;
    const dy = ry - y;
    const distanceSq = dx * dx + dy * dy;
    if (distanceSq < bestDistance) {
      bestDistance = distanceSq;
      bestX = x;
      bestY = y;
      bestNx = nx;
      bestNy = ny;
    }
  };

  // Near circular arc of the truncated velocity obstacle.
  const wx = rx - centerX;
  const wy = ry;
  const wLength = Math.sqrt(wx * wx + wy * wy);
  if (wLength > EPSILON) {
    const gx = wx / wLength;
    const gy = wy / wLength;
    if (gx <= -cosAlpha + 1e-12) {
      consider(centerX + radius * gx, radius * gy, gx, gy);
    } else {
      const du = (rx - upper.point[0]) ** 2 + (ry - upper.point[1]) ** 2;
      const dl = (rx - lower.point[0]) ** 2 + (ry - lower.point[1]) ** 2;
      const chosen = du <= dl ? upper : lower;
      consider(
        chosen.point[0],
        chosen.point[1],
        chosen.normal[0],
        chosen.normal[1],
      );
    }
  } else {
    consider(
      upper.point[0],
      upper.point[1],
      upper.normal[0],
      upper.normal[1],
    );
  }

  // Two tangent rays extending outward from the tangent points.
  for (const endpoint of [upper, lower]) {
    const length = Math.sqrt(
      endpoint.point[0] * endpoint.point[0] +
        endpoint.point[1] * endpoint.point[1],
    );
    if (length <= EPSILON) {
      continue;
    }
    const ex = endpoint.point[0] / length;
    const ey = endpoint.point[1] / length;
    const along = (rx - endpoint.point[0]) * ex + (ry - endpoint.point[1]) * ey;
    const t = along > 0 ? along : 0;
    consider(
      endpoint.point[0] + t * ex,
      endpoint.point[1] + t * ey,
      endpoint.normal[0],
      endpoint.normal[1],
    );
  }

  const point = worldFromAxis(pUnit, pPerp, bestX, bestY);
  const normal = worldFromAxis(pUnit, pPerp, bestNx, bestNy);
  const normalLength = Math.sqrt(normal[0] * normal[0] + normal[1] * normal[1]);
  if (normalLength <= EPSILON) {
    return { point, normal: [1, 0] };
  }
  return {
    point,
    normal: [normal[0] / normalLength, normal[1] / normalLength],
  };
}

function responsibilityFor(
  agent: OrcaAgentState,
  neighbor: OrcaNeighbor,
): number {
  if (agent.reciprocal === false) {
    return 0;
  }
  if (neighbor.reciprocal === false) {
    return 1;
  }
  const selfShare = agent.responsibility ?? 0.5;
  const otherShare = neighbor.responsibility ?? 0.5;
  const total = selfShare + otherShare;
  if (total <= EPSILON) {
    return 0.5;
  }
  return selfShare / total;
}

/** Time-to-collision estimate used to rank neighbor constraints. */
export function estimateTimeToCollision(
  agent: OrcaAgentState,
  neighbor: OrcaNeighbor,
  margin = 0,
): number {
  const px = neighbor.position[0] - agent.position[0];
  const py = neighbor.position[1] - agent.position[1];
  const rvx = agent.velocity[0] - neighbor.velocity[0];
  const rvy = agent.velocity[1] - neighbor.velocity[1];
  const radius = agent.radius + neighbor.radius + margin;
  const c = px * px + py * py - radius * radius;
  if (c <= 0) {
    return 0;
  }
  const a = rvx * rvx + rvy * rvy;
  if (a <= EPSILON) {
    return Number.POSITIVE_INFINITY;
  }
  const b = px * rvx + py * rvy;
  if (b <= 0) {
    return Number.POSITIVE_INFINITY;
  }
  const discriminant = b * b - a * c;
  if (discriminant < 0) {
    return Number.POSITIVE_INFINITY;
  }
  const t = (b - Math.sqrt(discriminant)) / a;
  return t >= 0 ? t : 0;
}

/** Builds the ORCA half-plane for one neighbor. */
export function orcaAgentHalfPlane(
  agent: OrcaAgentState,
  neighbor: OrcaNeighbor,
  options: OrcaSolveOptions = {},
): OrcaHalfPlane | undefined {
  const timeHorizon = options.timeHorizon === undefined
    ? 1
    : readPositive(options.timeHorizon, "options.timeHorizon");
  const timeStep = options.timeStep === undefined
    ? 0.1
    : readPositive(options.timeStep, "options.timeStep");
  const margin = options.safetyMargin === undefined
    ? 0
    : readNonNegative(options.safetyMargin, "options.safetyMargin");
  const combinedRadius = agent.radius + neighbor.radius + margin;
  const px = neighbor.position[0] - agent.position[0];
  const py = neighbor.position[1] - agent.position[1];
  const distSq = px * px + py * py;
  const relVel: CrowdPoint = [
    agent.velocity[0] - neighbor.velocity[0],
    agent.velocity[1] - neighbor.velocity[1],
  ];
  const share = responsibilityFor(agent, neighbor);
  let normal: CrowdPoint;
  let offset: number;
  if (distSq <= combinedRadius * combinedRadius) {
    const distance = Math.sqrt(distSq);
    let direction: CrowdPoint;
    if (distance > EPSILON) {
      direction = [px / distance, py / distance];
    } else {
      const sign = agent.id <= neighbor.id ? 1 : -1;
      direction = [sign, 0];
    }
    normal = [-direction[0], -direction[1]];
    const required = (combinedRadius - distance) / timeStep;
    const relativeAlong = dot2(normal, relVel);
    offset = dot2(normal, agent.velocity) + share * (required - relativeAlong);
  } else {
    const closest = closestVelocityObstacleBoundary(
      [px, py],
      relVel,
      combinedRadius,
      timeHorizon,
    );
    normal = closest.normal;
    const ux = closest.point[0] - relVel[0];
    const uy = closest.point[1] - relVel[1];
    const shiftX = agent.velocity[0] + share * ux;
    const shiftY = agent.velocity[1] + share * uy;
    offset = normal[0] * shiftX + normal[1] * shiftY;
  }
  return {
    normal,
    offset,
    source: "agent",
    neighborId: neighbor.id,
  };
}

/** Builds a half-plane grading a static wall segment over the obstacle horizon. */
export function orcaWallHalfPlane(
  agent: OrcaAgentState,
  wall: WallSegment,
  options: OrcaSolveOptions = {},
): OrcaHalfPlane | undefined {
  const timeHorizon = options.timeHorizonObstacles === undefined
    ? 0.5
    : readPositive(options.timeHorizonObstacles, "options.timeHorizonObstacles");
  const timeStep = options.timeStep === undefined
    ? 0.1
    : readPositive(options.timeStep, "options.timeStep");
  const margin = options.safetyMargin === undefined
    ? 0
    : readNonNegative(options.safetyMargin, "options.safetyMargin");
  const a = wall.a;
  const b = wall.b;
  const abx = b[0] - a[0];
  const aby = b[1] - a[1];
  const lengthSq = abx * abx + aby * aby;
  let t = 0;
  if (lengthSq > 0) {
    t = ((agent.position[0] - a[0]) * abx + (agent.position[1] - a[1]) * aby) /
      lengthSq;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
  }
  const closestX = a[0] + abx * t;
  const closestY = a[1] + aby * t;
  let dx = agent.position[0] - closestX;
  let dy = agent.position[1] - closestY;
  let distance = Math.sqrt(dx * dx + dy * dy);
  if (distance <= EPSILON) {
    const length = Math.sqrt(lengthSq);
    if (length <= EPSILON) {
      return undefined;
    }
    dx = -aby / length;
    dy = abx / length;
    distance = 0;
  } else {
    dx /= distance;
    dy /= distance;
  }
  const gap = distance - agent.radius - margin;
  const offset = gap > 0
    ? -gap / timeHorizon
    : -gap / timeStep;
  return {
    normal: [dx, dy],
    offset,
    source: "wall",
  };
}

export interface LinearProgramResult {
  readonly velocity: CrowdPoint;
  readonly feasible: boolean;
  readonly speedClamped: boolean;
}

/** Solves the 2D velocity linear program exactly by enumerating boundary vertices. */
export function solveVelocityLP(
  preferredVelocity: CrowdPoint,
  maxSpeed: number,
  halfPlanes: readonly OrcaHalfPlane[],
): LinearProgramResult {
  const preferred: CrowdPoint = [preferredVelocity[0], preferredVelocity[1]];
  const constraints: Array<{ nx: number; ny: number; offset: number }> = [];
  for (const plane of halfPlanes) {
    const length = Math.sqrt(
      plane.normal[0] * plane.normal[0] + plane.normal[1] * plane.normal[1],
    );
    if (length <= EPSILON) {
      continue;
    }
    constraints.push({
      nx: plane.normal[0] / length,
      ny: plane.normal[1] / length,
      offset: plane.offset / length,
    });
  }
  const speed = readNonNegative(maxSpeed, "maxSpeed");
  const tolerance = 1e-9 * Math.max(1, speed);
  const satisfies = (vx: number, vy: number): boolean => {
    for (const constraint of constraints) {
      if (constraint.nx * vx + constraint.ny * vy < constraint.offset - tolerance) {
        return false;
      }
    }
    return vx * vx + vy * vy <= speed * speed + tolerance * Math.max(1, speed);
  };
  const preferredLength = Math.sqrt(
    preferred[0] * preferred[0] + preferred[1] * preferred[1],
  );
  if (satisfies(preferred[0], preferred[1])) {
    return {
      velocity: [preferred[0], preferred[1]],
      feasible: true,
      speedClamped: false,
    };
  }
  interface Candidate {
    x: number;
    y: number;
    feasible: boolean;
    violation: number;
    distanceSq: number;
  }
  const candidates: Candidate[] = [];
  const addCandidate = (x: number, y: number): void => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return;
    }
    let violation = 0;
    for (const constraint of constraints) {
      const shortfall = constraint.offset - (constraint.nx * x + constraint.ny * y);
      if (shortfall > violation) {
        violation = shortfall;
      }
    }
    const length = Math.sqrt(x * x + y * y);
    if (length > speed + tolerance) {
      violation = Math.max(violation, length - speed);
    }
    const dx = x - preferred[0];
    const dy = y - preferred[1];
    candidates.push({
      x,
      y,
      feasible: violation <= tolerance,
      violation,
      distanceSq: dx * dx + dy * dy,
    });
  };
  addCandidate(0, 0);
  if (speed > 0) {
    const clampedScale = preferredLength > speed ? speed / preferredLength : 1;
    addCandidate(preferred[0] * clampedScale, preferred[1] * clampedScale);
  }
  for (const constraint of constraints) {
    const projection = constraint.offset - (constraint.nx * preferred[0] + constraint.ny * preferred[1]);
    addCandidate(
      preferred[0] + projection * constraint.nx,
      preferred[1] + projection * constraint.ny,
    );
  }
  for (let i = 0; i < constraints.length; i++) {
    const first = constraints[i] as { nx: number; ny: number; offset: number };
    for (let j = i + 1; j < constraints.length; j++) {
      const second = constraints[j] as { nx: number; ny: number; offset: number };
      const determinant = first.nx * second.ny - first.ny * second.nx;
      if (Math.abs(determinant) <= EPSILON) {
        continue;
      }
      const x = (first.offset * second.ny - first.ny * second.offset) / determinant;
      const y = (first.nx * second.offset - first.offset * second.nx) / determinant;
      addCandidate(x, y);
    }
  }
  if (speed > 0) {
    for (const constraint of constraints) {
      if (Math.abs(constraint.offset) > speed + tolerance) {
        continue;
      }
      const footX = constraint.offset * constraint.nx;
      const footY = constraint.offset * constraint.ny;
      const h = Math.sqrt(Math.max(0, speed * speed - constraint.offset * constraint.offset));
      const perpX = -constraint.ny;
      const perpY = constraint.nx;
      addCandidate(footX + h * perpX, footY + h * perpY);
      addCandidate(footX - h * perpX, footY - h * perpY);
    }
  }
  // Deterministic projected fallback for infeasible intersections.
  if (speed > 0) {
    let vx = preferred[0];
    let vy = preferred[1];
    const length = Math.sqrt(vx * vx + vy * vy);
    if (length > speed) {
      vx = (vx / length) * speed;
      vy = (vy / length) * speed;
    }
    for (let iteration = 0; iteration < 8; iteration++) {
      for (const constraint of constraints) {
        const margin = constraint.nx * vx + constraint.ny * vy - constraint.offset;
        if (margin < 0) {
          vx -= margin * constraint.nx;
          vy -= margin * constraint.ny;
        }
      }
      const currentLength = Math.sqrt(vx * vx + vy * vy);
      if (currentLength > speed) {
        vx = (vx / currentLength) * speed;
        vy = (vy / currentLength) * speed;
      }
    }
    addCandidate(vx, vy);
  }
  let bestFeasible: Candidate | undefined;
  let bestFallback: Candidate | undefined;
  for (const candidate of candidates) {
    if (candidate.feasible) {
      if (
        bestFeasible === undefined ||
        candidate.distanceSq < bestFeasible.distanceSq - 1e-18
      ) {
        bestFeasible = candidate;
      }
    }
    if (bestFallback === undefined) {
      bestFallback = candidate;
    } else if (
      candidate.violation < bestFallback.violation - tolerance ||
      (Math.abs(candidate.violation - bestFallback.violation) <= tolerance &&
        candidate.distanceSq < bestFallback.distanceSq - 1e-18)
    ) {
      bestFallback = candidate;
    }
  }
  const chosen = bestFeasible ?? bestFallback ?? { x: 0, y: 0, feasible: false };
  return {
    velocity: [chosen.x, chosen.y],
    feasible: bestFeasible !== undefined,
    speedClamped: preferredLength > speed + tolerance,
  };
}

/** Rotates a vector clockwise by `angle` radians. */
function rotateClockwise(v: CrowdPoint, angle: number): CrowdPoint {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return [v[0] * cos + v[1] * sin, -v[0] * sin + v[1] * cos];
}

/** Builds the full deterministically ordered half-plane set for an agent. */
export function buildOrcaHalfPlanes(
  agent: OrcaAgentState,
  neighbors: readonly OrcaNeighbor[],
  walls: readonly WallSegment[] = [],
  options: OrcaSolveOptions = {},
): OrcaHalfPlane[] {
  const margin = options.safetyMargin === undefined
    ? 0
    : readNonNegative(options.safetyMargin, "options.safetyMargin");
  const maxNeighbors = options.maxNeighbors ?? 12;
  if (!Number.isInteger(maxNeighbors) || maxNeighbors < 0) {
    throw new RangeError("options.maxNeighbors must be a non-negative integer");
  }
  const ranked = neighbors
    .filter((neighbor) => neighbor.id !== agent.id)
    .map((neighbor) => ({
      neighbor,
      ttc: estimateTimeToCollision(agent, neighbor, margin),
    }))
    .sort((a, b) => {
      if (a.ttc !== b.ttc) {
        return a.ttc - b.ttc;
      }
      return a.neighbor.id - b.neighbor.id;
    })
    .slice(0, maxNeighbors);
  const halfPlanes: OrcaHalfPlane[] = [];
  for (const entry of ranked) {
    const plane = orcaAgentHalfPlane(agent, entry.neighbor, options);
    if (plane !== undefined) {
      halfPlanes.push(plane);
    }
  }
  const rankedWalls = walls
    .map((wall) => {
      const plane = orcaWallHalfPlane(agent, wall, options);
      if (plane === undefined) {
        return undefined;
      }
      const distance = Math.abs(plane.offset);
      return { wall, plane, distance };
    })
    .filter((entry): entry is { wall: WallSegment; plane: OrcaHalfPlane; distance: number } => entry !== undefined)
    .sort((a, b) => {
      if (a.distance !== b.distance) {
        return a.distance - b.distance;
      }
      return a.wall.id - b.wall.id;
    })
    .slice(0, 24);
  for (const entry of rankedWalls) {
    halfPlanes.push(entry.plane);
  }
  return halfPlanes;
}

/** Solves local ORCA velocity selection for one agent. */
export function solveOrca(
  agent: OrcaAgentState,
  neighbors: readonly OrcaNeighbor[],
  walls: readonly WallSegment[] = [],
  options: OrcaSolveOptions = {},
): OrcaSolution {
  const margin = options.safetyMargin === undefined
    ? 0
    : readNonNegative(options.safetyMargin, "options.safetyMargin");
  const bias = options.avoidanceBias === undefined
    ? 0
    : readNonNegative(options.avoidanceBias, "options.avoidanceBias");
  let preferred = agent.preferredVelocity;
  if (bias > 0 && neighbors.length > 0) {
    let approaching = false;
    for (const neighbor of neighbors) {
      if (neighbor.id === agent.id) {
        continue;
      }
      const ttc = estimateTimeToCollision(agent, neighbor, margin);
      if (ttc <= (options.timeHorizon ?? 1)) {
        approaching = true;
        break;
      }
    }
    if (approaching) {
      preferred = rotateClockwise(preferred, bias);
    }
  }
  const biasedAgent: OrcaAgentState = { ...agent, preferredVelocity: preferred };
  const halfPlanes = buildOrcaHalfPlanes(biasedAgent, neighbors, walls, options);
  const result = solveVelocityLP(preferred, agent.maxSpeed, halfPlanes);
  let velocity = result.velocity;
  if (options.maxAcceleration !== undefined && Number.isFinite(options.maxAcceleration)) {
    const timeStep = options.timeStep === undefined
      ? 0.1
      : readPositive(options.timeStep, "options.timeStep");
    const maxDelta = options.maxAcceleration * timeStep;
    const dx = velocity[0] - agent.velocity[0];
    const dy = velocity[1] - agent.velocity[1];
    const deltaLength = Math.sqrt(dx * dx + dy * dy);
    if (deltaLength > maxDelta && deltaLength > 0) {
      const scale = maxDelta / deltaLength;
      velocity = [agent.velocity[0] + dx * scale, agent.velocity[1] + dy * scale];
    }
  }
  const speed = Math.sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
  if (speed > agent.maxSpeed && speed > 0) {
    velocity = [
      (velocity[0] / speed) * agent.maxSpeed,
      (velocity[1] / speed) * agent.maxSpeed,
    ];
  }
  return {
    velocity,
    preferredVelocity: preferred,
    halfPlanes,
    feasible: result.feasible,
    speedClamped: result.speedClamped,
  };
}
