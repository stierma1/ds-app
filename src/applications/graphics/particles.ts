import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { SpatialHash } from "../../spatial/index.ts";
import type {
  Aabb,
  Particle,
  ParticleFieldOptions,
  ParticleInput,
  ParticleNeighbor,
  Vec3,
} from "./types.ts";
import { readVec3 } from "./math.ts";

interface ParticleState {
  id: string;
  position: [number, number, number];
  velocity: [number, number, number];
  radius: number;
  data?: unknown;
}

function snapshotParticle(state: ParticleState): Particle {
  return {
    id: state.id,
    position: [state.position[0], state.position[1], state.position[2]],
    velocity: [state.velocity[0], state.velocity[1], state.velocity[2]],
    radius: state.radius,
    ...(state.data === undefined ? {} : { data: state.data }),
  };
}

function readParticlePosition(value: Vec3, name: string): [number, number, number] {
  const read = readVec3(value, name);
  return [read[0], read[1], read[2]];
}

/**
 * Dynamic particle field backed by Part 15's {@link SpatialHash}.
 *
 * The hash cell size defaults to the particle diameter, so a radius query of one diameter touches
 * at most the 27 neighboring 3-D cells. Each tick integrates velocities and rebuilds the index in
 * O(n); point moves and adds/removes update the hash incrementally in expected O(1). Radius
 * queries cost O(1 + neighbors) expected (the shared hash falls back to a linear scan when a query
 * box spans more cells than stored entries). Nearest-neighbour queries are linear, as documented
 * by `SpatialHash` in 3-D because cell distance is not a general metric lower bound; use the
 * radius query for particle neighbor lists.
 */
export class ParticleField extends ContainerBase<Particle> {
  readonly cellSize: number;
  readonly diameter: number;
  readonly defaultRadius: number;
  private readonly hash: SpatialHash<ParticleState>;
  private readonly particleMap = new Map<string, ParticleState>();
  private nextParticle = 1;

  constructor(options: ParticleFieldOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("ParticleField options must be an object");
    }
    if (
      options.cellSize !== undefined &&
      options.diameter !== undefined &&
      options.cellSize !== options.diameter
    ) {
      throw new RangeError("cellSize and diameter must match when both are supplied");
    }
    const diameter = options.diameter ?? options.cellSize ?? 1;
    if (typeof diameter !== "number" || !Number.isFinite(diameter) || diameter <= 0) {
      throw new RangeError("diameter/cellSize must be positive and finite");
    }
    const radius = options.radius ?? diameter / 2;
    if (typeof radius !== "number" || !Number.isFinite(radius) || radius < 0) {
      throw new RangeError("radius must be non-negative and finite");
    }
    this.cellSize = options.cellSize ?? diameter;
    this.diameter = diameter;
    this.defaultRadius = radius;
    this.hash = new SpatialHash<ParticleState>({
      dimensions: 3,
      cellSize: this.cellSize,
    });
    this._version = 1;
  }

  /** O(n): snapshot particles in insertion order. */
  override toArray(): Particle[] {
    return [...this.particleMap.values()].map(snapshotParticle);
  }

  /** O(n): fail-fast snapshot iterator. */
  override [Symbol.iterator](): IterableIterator<Particle> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): true when a particle id is present. */
  has(id: string): boolean {
    return this.particleMap.has(id);
  }

  /** O(1): a particle snapshot, or `undefined`. */
  get(id: string): Particle | undefined {
    const state = this.particleMap.get(id);
    return state === undefined ? undefined : snapshotParticle(state);
  }

  /** O(1) expected: adds a particle and inserts it into the spatial hash. */
  add(input: ParticleInput): Particle {
    if (input === null || typeof input !== "object" || Array.isArray(input)) {
      throw new TypeError("particle must be an object with a position");
    }
    const position = readParticlePosition(input.position, "particle.position");
    let velocity: [number, number, number] = [0, 0, 0];
    if (input.velocity !== undefined) {
      velocity = readParticlePosition(input.velocity, "particle.velocity");
    }
    const radius = input.radius ?? this.defaultRadius;
    if (typeof radius !== "number" || !Number.isFinite(radius) || radius < 0) {
      throw new RangeError("particle.radius must be non-negative and finite");
    }
    let id: string;
    if (input.id === undefined) {
      do {
        id = `particle-${this.nextParticle++}`;
      } while (this.particleMap.has(id));
    } else {
      if (typeof input.id !== "string" || input.id.length === 0) {
        throw new TypeError("particle.id must be a non-empty string");
      }
      id = input.id;
      if (this.particleMap.has(id)) {
        throw new RangeError(`particle ${id} already exists`);
      }
    }
    const state: ParticleState = {
      id,
      position,
      velocity,
      radius,
      ...(input.data === undefined ? {} : { data: input.data }),
    };
    this.particleMap.set(id, state);
    this.hash.insert(position, state);
    this._size++;
    this.touch();
    return snapshotParticle(state);
  }

  /** Alias for {@link add}. */
  insert(input: ParticleInput): Particle {
    return this.add(input);
  }

  /** O(1) expected: removes a particle by id. */
  remove(id: string): boolean {
    const state = this.particleMap.get(id);
    if (state === undefined) {
      return false;
    }
    this.hash.delete(state.position, state);
    this.particleMap.delete(id);
    this._size--;
    this.touch();
    return true;
  }

  /** Alias for {@link remove}. */
  delete(id: string): boolean {
    return this.remove(id);
  }

  /** O(1) expected: moves a particle to a new position and reindexes its hash cell. */
  move(id: string, position: Vec3): this {
    const state = this.particleMap.get(id);
    if (state === undefined) {
      throw new RangeError(`particle ${id} does not exist`);
    }
    const next = readParticlePosition(position, "position");
    this.hash.delete(state.position, state);
    state.position = next;
    this.hash.insert(state.position, state);
    this.touch();
    return this;
  }

  /** O(1): replaces a particle's velocity. */
  setVelocity(id: string, velocity: Vec3): this {
    const state = this.particleMap.get(id);
    if (state === undefined) {
      throw new RangeError(`particle ${id} does not exist`);
    }
    state.velocity = readParticlePosition(velocity, "velocity");
    this.touch();
    return this;
  }

  /** O(n): advances every particle by `dt` and rebuilds the hash in one linear pass. */
  step(dt: number): this {
    if (typeof dt !== "number" || !Number.isFinite(dt)) {
      throw new TypeError("dt must be a finite number");
    }
    if (dt !== 0) {
      for (const state of this.particleMap.values()) {
        state.position = [
          state.position[0] + state.velocity[0] * dt,
          state.position[1] + state.velocity[1] * dt,
          state.position[2] + state.velocity[2] * dt,
        ];
      }
    }
    this.rebuild();
    return this;
  }

  /** O(n): rebuilds the spatial hash from the current particle positions. */
  rebuild(): this {
    const points: Array<readonly [readonly number[], ParticleState]> = [];
    for (const state of this.particleMap.values()) {
      points.push([state.position, state]);
    }
    this.hash.build(points);
    this.touch();
    return this;
  }

  /**
   * O(1 + neighbors) expected: all particles within the closed Euclidean `radius` of `position`,
   * ordered by distance then insertion order. `radius` defaults to the cell size (object diameter).
   */
  within(position: Vec3, radius: number = this.diameter): ParticleNeighbor[] {
    const query = readParticlePosition(position, "position");
    if (typeof radius !== "number" || !Number.isFinite(radius) || radius < 0) {
      throw new RangeError("radius must be non-negative and finite");
    }
    return this.hash.range(query, radius).map((result) => ({
      particle: snapshotParticle(result.value),
      distance: result.distance,
    }));
  }

  /**
   * O(1 + neighbors) expected: neighbors of a particle id (excludes itself unless `includeSelf`
   * is true) or of a raw position. `radius` defaults to the object diameter, i.e. the 27-cell
   * neighborhood for the default hash cell size.
   */
  neighbors(
    idOrPosition: string | Vec3,
    radius: number = this.diameter,
    options: { includeSelf?: boolean } = {},
  ): ParticleNeighbor[] {
    if (typeof idOrPosition === "string") {
      const state = this.particleMap.get(idOrPosition);
      if (state === undefined) {
        throw new RangeError(`particle ${idOrPosition} does not exist`);
      }
      const includeSelf = options.includeSelf ?? false;
      return this.within(state.position, radius).filter(
        (neighbor) => includeSelf || neighbor.particle.id !== idOrPosition,
      );
    }
    return this.within(idOrPosition, radius);
  }

  /** O(n): up to `k` particles nearest to `position` (SpatialHash scans linearly in 3-D). */
  nearest(position: Vec3, k = 1): ParticleNeighbor[] {
    const query = readParticlePosition(position, "position");
    return this.hash.nearest(query, k).map((result) => ({
      particle: snapshotParticle(result.value),
      distance: result.distance,
    }));
  }

  /** O(cells + k) expected: particles inside a closed axis-aligned box, in insertion order. */
  query(bounds: Aabb): Particle[] {
    const result = this.hash.search({
      min: readVec3(bounds.min, "bounds.min"),
      max: readVec3(bounds.max, "bounds.max"),
    });
    return result.map(snapshotParticle);
  }

  /** O(n): drops every particle and clears the hash. */
  override clear(): void {
    this.particleMap.clear();
    this.hash.clear();
    this.nextParticle = 1;
    this._size = 0;
    this.touch();
  }

  /** O(n): cross-checks particle state and the delegated SpatialHash invariants. */
  override validate(): true | string {
    if (this.particleMap.size !== this._size || this.hash.size !== this._size) {
      return `particle count ${this._size} disagrees with map ${this.particleMap.size} and hash ${this.hash.size}`;
    }
    for (const [id, state] of this.particleMap) {
      if (state.id !== id) {
        return `particle map key ${id} disagrees with particle id ${state.id}`;
      }
      for (const coordinate of [...state.position, ...state.velocity, state.radius]) {
        if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
          return `particle ${id} has non-finite state`;
        }
      }
      if (state.radius < 0) {
        return `particle ${id} has a negative radius`;
      }
    }
    const hashCheck = this.hash.validate();
    if (hashCheck !== true) {
      return `spatial hash: ${hashCheck}`;
    }
    return true;
  }

  /** O(n): serializes particles, cell size, and default radius. */
  override serialize(): string {
    return serializeRecord("ParticleField", {
      cellSize: this.cellSize,
      diameter: this.diameter,
      radius: this.defaultRadius,
      particles: [...this.particleMap.values()].map((state) => ({
        id: state.id,
        position: [...state.position],
        velocity: [...state.velocity],
        radius: state.radius,
        ...(state.data === undefined ? {} : { data: state.data }),
      })),
    });
  }

  /** O(n): restores a field from {@link serialize}. */
  static deserialize(json: unknown): ParticleField {
    const record = parseSerialized(json, "ParticleField");
    const cellSize = readNumber(record, "cellSize");
    const diameter = readNumber(record, "diameter");
    const radius = readNumber(record, "radius");
    const field = new ParticleField({ cellSize, diameter, radius });
    const rawParticles = readArray(record, "particles");
    for (let index = 0; index < rawParticles.length; index++) {
      const item = readObject(rawParticles[index], `particles[${index}]`);
      const id = readString(item, "id");
      const positionRaw = readArray(item, "position");
      const velocityRaw = readArray(item, "velocity");
      if (positionRaw.length !== 3 || velocityRaw.length !== 3) {
        throw new TypeError(`particles[${index}] position/velocity must have length 3`);
      }
      const input: ParticleInput = {
        id,
        position: readVec3(positionRaw, `particles[${index}].position`),
        velocity: readVec3(velocityRaw, `particles[${index}].velocity`),
        radius: readNumber(item, "radius"),
        ...(item.data === undefined ? {} : { data: item.data }),
      };
      field.add(input);
    }
    return field;
  }
}
