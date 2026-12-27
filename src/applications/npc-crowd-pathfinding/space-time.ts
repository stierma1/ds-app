import { IndexedBinaryHeap } from "../../heaps/index.ts";
import { HashSet } from "../../hash-tables/index.ts";
import type { Navmesh } from "./navmesh.ts";
import { readCrowdPoint, readNonNegative } from "./geometry.ts";
import type {
  CrowdPoint,
  SpaceTimePlanOptions,
  SpaceTimePlanResult,
} from "./types.ts";

interface SpaceKey {
  readonly f: number;
  readonly state: number;
}

function compareSpaceKeys(a: SpaceKey, b: SpaceKey): number {
  if (a.f !== b.f) {
    return a.f - b.f;
  }
  return a.state - b.state;
}

/**
 * Strict collision-free planning for small named groups. Expands `(cell, time)`
 * states in A* and stores occupied pairs in a Part 8 `HashSet`. Waiting in
 * place is a legal transition when the cell is free; moves follow open portals.
 */
export class SpaceTimePlanner {
  readonly navmesh: Navmesh;
  private readonly _reservations = new HashSet<number>();

  constructor(navmesh: Navmesh) {
    this.navmesh = navmesh;
  }

  /** O(1): number of reserved cell-time pairs. */
  get reservationCount(): number {
    return this._reservations.size;
  }

  private keyFor(cell: number, time: number): number {
    return time * Math.max(1, this.navmesh.cellCount) + cell;
  }

  /** O(1): true when the cell is reserved at the given tick. */
  isReserved(cell: number, time: number): boolean {
    if (!Number.isInteger(cell) || !Number.isInteger(time)) {
      throw new TypeError("cell and time must be integers");
    }
    return this._reservations.has(this.keyFor(cell, time));
  }

  /** O(cells): reserves one cell per consecutive tick starting at `startTime`. */
  reservePath(cells: readonly number[], startTime = 0): void {
    if (!Number.isInteger(startTime) || startTime < 0) {
      throw new RangeError("startTime must be a non-negative integer");
    }
    for (let index = 0; index < cells.length; index++) {
      const cell = cells[index] as number;
      if (!Number.isInteger(cell) || this.navmesh.cell(cell) === undefined) {
        throw new RangeError(`reserved cell ${cell} is out of range`);
      }
      this._reservations.add(this.keyFor(cell, startTime + index));
    }
  }

  /** O(cells): releases a previously reserved path. */
  releasePath(cells: readonly number[], startTime = 0): void {
    for (let index = 0; index < cells.length; index++) {
      this._reservations.delete(
        this.keyFor(cells[index] as number, startTime + index),
      );
    }
  }

  /** O(1): clears all reservations. */
  clearReservations(): void {
    this._reservations.clear();
  }

  /** Resolves a point or cell handle and checks clearance. */
  private resolveCell(
    value: number | CrowdPoint,
    radius: number,
  ): { cell: number; reason?: "no-start" | "no-goal" | "clearance" } {
    let cell: number | undefined;
    if (typeof value === "number") {
      if (!Number.isInteger(value) || this.navmesh.cell(value) === undefined) {
        throw new RangeError("cell handle is out of range");
      }
      cell = value;
    } else {
      cell = this.navmesh.locateCell(readCrowdPoint(value));
    }
    if (cell === undefined) {
      return { cell: -1, reason: "no-start" };
    }
    if (!this.navmesh.cellFits(cell, radius)) {
      return { cell, reason: "clearance" };
    }
    return { cell };
  }

  /** Runs the time-expanded A* search. */
  plan(
    start: number | CrowdPoint,
    goal: number | CrowdPoint,
    options: SpaceTimePlanOptions = {},
  ): SpaceTimePlanResult {
    const radius = options.radius === undefined
      ? 0
      : readNonNegative(options.radius, "options.radius");
    const startTime = options.startTime === undefined
      ? 0
      : options.startTime;
    if (!Number.isInteger(startTime) || startTime < 0) {
      throw new RangeError("options.startTime must be a non-negative integer");
    }
    const maxTime = options.maxTime === undefined ? 64 : options.maxTime;
    if (!Number.isInteger(maxTime) || maxTime < 0) {
      throw new RangeError("options.maxTime must be a non-negative integer");
    }
    const maxExpansions = options.maxExpansions === undefined
      ? 10000
      : readNonNegative(options.maxExpansions, "options.maxExpansions");
    const startResolved = this.resolveCell(start, radius);
    if (startResolved.reason !== undefined) {
      return {
        found: false,
        cells: [],
        portals: [],
        startTime,
        endTime: startTime,
        expansions: 0,
        reason: startResolved.reason === "no-start"
          ? "no-start"
          : "clearance",
      };
    }
    const goalResolved = this.resolveCell(goal, radius);
    if (goalResolved.reason !== undefined) {
      return {
        found: false,
        cells: [],
        portals: [],
        startTime,
        endTime: startTime,
        expansions: 0,
        reason: goalResolved.reason === "no-goal" ||
            goalResolved.reason === "no-start"
          ? "no-goal"
          : "clearance",
      };
    }
    const startCell = startResolved.cell;
    const goalCell = goalResolved.cell;
    const cellCount = Math.max(1, this.navmesh.cellCount);
    const stateId = (time: number, cell: number): number => time * cellCount + cell;
    if (this.isReserved(startCell, startTime)) {
      return {
        found: false,
        cells: [],
        portals: [],
        startTime,
        endTime: startTime,
        expansions: 0,
        reason: "unreachable",
      };
    }
    if (startCell === goalCell) {
      return {
        found: true,
        cells: [startCell],
        portals: [],
        startTime,
        endTime: startTime,
        expansions: 0,
      };
    }
    const startId = stateId(startTime, startCell);
    // Every transition (move or wait) consumes exactly one tick, so the time lower
    // bound is zero and A* reduces to a deterministic best-time search.
    const heuristic = (_cell: number): number => 0;
    const heap = new IndexedBinaryHeap<SpaceKey, number>(
      compareSpaceKeys,
      { keyOf: (key) => key.state },
    );
    const distance = new Map<number, number>();
    const cameFrom = new Map<number, { previous: number; portal: number }>();
    const startH = heuristic(startCell);
    distance.set(startId, 0);
    heap.insert({ f: startH, state: startId }, startId);
    let expansions = 0;
    let foundGoal: number | undefined;
    while (!heap.isEmpty()) {
      if (expansions >= maxExpansions) {
        return {
          found: false,
          cells: [],
          portals: [],
          startTime,
          endTime: startTime,
          expansions,
          reason: "budget",
        };
      }
      const entry = heap.pop();
      if (entry === undefined) {
        break;
      }
      const currentState = entry[1];
      const currentG = distance.get(currentState);
      if (currentG === undefined || currentG !== entry[0].f - heuristic(currentState % cellCount)) {
        continue;
      }
      const currentTime = Math.floor(currentState / cellCount);
      const currentCell = currentState % cellCount;
      expansions++;
      if (currentCell === goalCell) {
        foundGoal = currentState;
        break;
      }
      if (currentTime >= startTime + maxTime) {
        continue;
      }
      const nextTime = currentTime + 1;
      const successors: Array<{ cell: number; portal: number }> = [];
      const cell = this.navmesh.cell(currentCell);
      if (cell !== undefined) {
        for (const portalId of cell.neighborPortals) {
          const portal = this.navmesh.portal(portalId);
          if (portal === undefined || !portal.open) {
            continue;
          }
          const next = portal.cells[0] === currentCell
            ? portal.cells[1]
            : portal.cells[0];
          if (!this.navmesh.portalAllows(portalId, currentCell, next)) {
            continue;
          }
          if (!this.navmesh.portalFits(portalId, radius)) {
            continue;
          }
          if (!this.navmesh.cellFits(next, radius)) {
            continue;
          }
          successors.push({ cell: next, portal: portalId });
        }
      }
      successors.sort((a, b) => a.cell - b.cell || a.portal - b.portal);
      // Waiting in place is legal if the cell is not reserved at the next tick.
      successors.push({ cell: currentCell, portal: -1 });
      for (const next of successors) {
        if (this.isReserved(next.cell, nextTime)) {
          continue;
        }
        const nextState = stateId(nextTime, next.cell);
        const tentative = currentG + 1;
        const known = distance.get(nextState);
        if (known !== undefined && tentative >= known) {
          continue;
        }
        distance.set(nextState, tentative);
        cameFrom.set(nextState, { previous: currentState, portal: next.portal });
        const f = tentative + heuristic(next.cell);
        if (heap.has({ f: 0, state: nextState })) {
          const oldG = known ?? tentative;
          heap.decreaseKey(
            { f: oldG + heuristic(next.cell), state: nextState },
            { f, state: nextState },
          );
        } else {
          heap.insert({ f, state: nextState }, nextState);
        }
      }
    }
    if (foundGoal === undefined) {
      return {
        found: false,
        cells: [],
        portals: [],
        startTime,
        endTime: startTime,
        expansions,
        reason: "unreachable",
      };
    }
    const states: number[] = [];
    const portals: number[] = [];
    let cursor: number | undefined = foundGoal;
    while (cursor !== undefined) {
      states.push(cursor);
      const parent = cameFrom.get(cursor);
      if (parent === undefined) {
        break;
      }
      if (parent.portal >= 0) {
        portals.push(parent.portal);
      }
      cursor = parent.previous;
    }
    states.reverse();
    portals.reverse();
    const cells = states.map((state) => state % cellCount);
    return {
      found: true,
      cells,
      portals,
      startTime,
      endTime: startTime + cells.length - 1,
      expansions,
    };
  }

  /** Reserves a plan from `startTime` (defaults to the plan's start). */
  reservePlan(plan: SpaceTimePlanResult): void {
    if (!plan.found) {
      return;
    }
    this.reservePath(plan.cells, plan.startTime);
  }

  /** O(n): checks the reservation hash set. */
  validate(): true | string {
    return this._reservations.validate();
  }
}
