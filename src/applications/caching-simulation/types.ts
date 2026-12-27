import type { RandomSource } from "../../core/index.ts";
import type { CalendarQueueOptions, TimingWheelOptions } from "../../heaps/index.ts";
import type { Simulation } from "./simulation.ts";

/** Cache replacement policies implemented by the module. */
export type CachePolicy = "lru" | "lfu" | "arc" | "clock";

/** Common cache constructor options. `capacity` is the maximum number of resident entries. */
export interface CacheOptions<K = unknown> {
  capacity: number;
  hash?: (key: K) => number;
  equals?: (a: K, b: K) => boolean;
}

/** LFU options add an optional automatic aging interval measured in accesses. */
export interface LfuCacheOptions<K = unknown> extends CacheOptions<K> {
  agingInterval?: number;
}

/** Snapshot of cache counters and hit rate. */
export interface CacheStats {
  readonly policy: CachePolicy;
  readonly capacity: number;
  readonly size: number;
  readonly hits: number;
  readonly misses: number;
  readonly requests: number;
  readonly hitRate: number;
  readonly missRate: number;
  readonly evictions: number;
  readonly insertions: number;
  readonly updates: number;
  readonly deletions: number;
  readonly ghostHits: number;
}

/** ARC adds the adaptive target and the four list lengths to the common counters. */
export interface ArcCacheStats extends CacheStats {
  readonly target: number;
  readonly t1: number;
  readonly t2: number;
  readonly b1: number;
  readonly b2: number;
}

/** Serialized cache payload accepted by every cache's `deserialize`. */
export interface CacheDeserializeOptions<K = unknown> {
  hash?: (key: K) => number;
  equals?: (a: K, b: K) => boolean;
}

/** Options for replaying a key trace through a single policy. */
export interface TraceReplayOptions<K = unknown, V = unknown> {
  /** Policy to evaluate; defaults to `"lru"`. */
  policy?: CachePolicy;
  /** Cache capacity. */
  capacity: number;
  hash?: (key: K) => number;
  equals?: (a: K, b: K) => boolean;
  /** Automatic LFU aging interval; ignored by the other policies. */
  lfuAgingInterval?: number;
  /** Value stored for a missed key; defaults to the key itself. */
  valueFor?: (key: K, index: number) => V;
}

/** Result of replaying a trace through one policy at one capacity. */
export interface TraceReplayResult {
  readonly policy: CachePolicy;
  readonly capacity: number;
  readonly requests: number;
  readonly uniqueKeys: number;
  readonly hits: number;
  readonly misses: number;
  readonly hitRate: number;
  readonly evictions: number;
  readonly stats: CacheStats;
}

/** Options for comparing several policies and capacities on one trace. */
export interface CompareCacheOptions<K = unknown, V = unknown> {
  /** Capacities to evaluate, in order. */
  capacities: readonly number[];
  /** Policies to evaluate; defaults to all four in `["lru", "lfu", "arc", "clock"]`. */
  policies?: readonly CachePolicy[];
  hash?: (key: K) => number;
  equals?: (a: K, b: K) => boolean;
  lfuAgingInterval?: number;
  valueFor?: (key: K, index: number) => V;
}

/** Multi-policy trace comparison with the best policy per capacity. */
export interface CacheTraceComparison {
  readonly requests: number;
  readonly uniqueKeys: number;
  readonly capacities: readonly number[];
  readonly policies: readonly CachePolicy[];
  readonly results: readonly TraceReplayResult[];
  readonly bestByCapacity: readonly TraceReplayResult[];
}

/** Timer-queue implementations used as simulation event lists. */
export type EventListKind = "calendar-queue" | "timing-wheel" | "binary-heap";

/** Combined geometry options for the three event-list implementations. */
export interface TimerQueueGeometryOptions
  extends CalendarQueueOptions, TimingWheelOptions {}

/** Options for the Part 6 binary-heap reference event list. */
export interface HeapTimerQueueOptions {
  now?: number;
}

/** Options accepted by {@link Simulation}. */
export interface SimulationOptions {
  /** Event-list implementation; defaults to `"calendar-queue"`. */
  eventList?: EventListKind | string;
  /** Geometry passed to the selected event list. */
  eventListOptions?: TimerQueueGeometryOptions;
  /** Seed for the Part 12 PRNG; shorthand for `rng: seed`. */
  seed?: number;
  /** Random source or integer seed; defaults to a seeded generator. */
  rng?: RandomSource | number;
  /** Initial simulation clock; defaults to `0`. */
  startTime?: number;
}

/** Handler invoked when a scheduled simulation event fires. */
export type SimulationHandler = (simulation: Simulation) => void;

/** Options for {@link Simulation.run}. */
export interface SimulationRunOptions {
  /** Stop before processing events later than this time, and advance the clock to it. */
  until?: number;
  /** Maximum number of events to process before returning. */
  maxEvents?: number;
}

/** Handle for one scheduled event. */
export interface ScheduledEvent {
  readonly id: number;
  readonly time: number;
}

/** A wait request yielded by a simulation process. */
export interface SimulationWait {
  readonly type: "wait";
  readonly delay: number;
}

/** An absolute-time wait request yielded by a simulation process. */
export interface SimulationWaitUntil {
  readonly type: "waitUntil";
  readonly time: number;
}

/** Values a simulation generator may yield. */
export type SimulationYield = number | SimulationWait | SimulationWaitUntil;

/** Generator protocol accepted by {@link Simulation.spawn}. */
export type SimulationProcessGenerator = Generator<unknown, unknown, unknown>;

/** Factory or generator accepted by {@link Simulation.spawn}. */
export type SimulationProcessFactory = (
  simulation: Simulation,
) => SimulationProcessGenerator;

/** Control handle for a generator process. */
export interface SimulationProcessHandle {
  readonly id: number;
  readonly done: boolean;
  readonly error: unknown;
  cancel(): boolean;
}

/** Time-weighted statistic accumulated over simulation time. */
export interface TimeWeightedStatSnapshot {
  readonly kind: "time-weighted";
  readonly name: string;
  readonly value: number;
  readonly mean: number;
  readonly integral: number;
  readonly min: number;
  readonly max: number;
  readonly samples: number;
  readonly elapsed: number;
}

/** Sample (unweighted) statistic over recorded observations. */
export interface SampleStatSnapshot {
  readonly kind: "sample";
  readonly name: string;
  readonly count: number;
  readonly sum: number;
  readonly mean: number;
  readonly min: number;
  readonly max: number;
  readonly variance: number;
  readonly stddev: number;
}

/** Snapshot returned by `Simulation.stats`. */
export type SimulationStatSnapshot =
  | TimeWeightedStatSnapshot
  | SampleStatSnapshot;

/** Options for standalone {@link TimeWeightedStat}. */
export interface TimeWeightedStatOptions {
  name?: string;
  initial?: number;
  startTime?: number;
  /** Optional clock used when `set`/`advance` are called without an explicit time. */
  clock?: () => number;
}

/** Analytic M/M/c queueing values. */
export interface QueueAnalyticResult {
  readonly arrivalRate: number;
  readonly serviceRate: number;
  readonly servers: number;
  /** Offered load `a = λ / μ`. */
  readonly offeredLoad: number;
  /** Traffic intensity `ρ = λ / (c μ)`. */
  readonly trafficIntensity: number;
  readonly stable: boolean;
  /** Probability an arrival waits (Erlang C). */
  readonly waitProbability: number;
  /** Mean number in system `L`. */
  readonly meanSystem: number;
  /** Mean number waiting `Lq`. */
  readonly meanQueue: number;
  /** Mean waiting time `Wq`. */
  readonly meanWait: number;
  /** Mean time in system `W`. */
  readonly meanSojourn: number;
  /** Mean utilization per server, equal to traffic intensity. */
  readonly utilization: number;
}

/** Options for simulating an M/M/1 or M/M/c queue. */
export interface QueueSimulationOptions {
  /** Arrival rate λ. */
  arrivalRate: number;
  /** Service rate μ per server. */
  serviceRate: number;
  /** Number of servers c; defaults to 1. */
  servers?: number;
  seed?: number;
  rng?: RandomSource | number;
  eventList?: EventListKind | string;
  eventListOptions?: TimerQueueGeometryOptions;
  /** Simulation horizon; defaults to 2000 / max(λ, μ). */
  until?: number;
}

/** Result of an M/M/1 or M/M/c simulation. */
export interface QueueSimulationResult {
  readonly analytic: QueueAnalyticResult;
  readonly arrivals: number;
  readonly served: number;
  readonly inSystem: number;
  readonly waitingQueueLength: number;
  readonly busyServers: number;
  readonly queueLength: TimeWeightedStatSnapshot;
  readonly waitQueueLength: TimeWeightedStatSnapshot;
  readonly utilization: TimeWeightedStatSnapshot;
  readonly waitingTime: SampleStatSnapshot;
  readonly sojournTime: SampleStatSnapshot;
  readonly simulation: Simulation;
}

/** Descriptor yielded by {@link CachingSimulationSolver} for one named resource. */
export interface CachingSimulationSolverEntry {
  readonly id: string;
  readonly kind: "trace" | "cache" | "simulation";
  readonly size: number;
  readonly version?: number;
  readonly policy?: CachePolicy;
  readonly capacity?: number;
  readonly now?: number;
}
