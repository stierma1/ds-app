import { ArrayDeque } from "../../lists/index.ts";
import { Simulation } from "./simulation.ts";
import type {
  QueueAnalyticResult,
  QueueSimulationOptions,
  QueueSimulationResult,
} from "./types.ts";

function requireFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function requirePositiveInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be at least 1`);
  }
  return value;
}

/**
 * O(c): Erlang C probability that an arrival waits in an M/M/c queue with `servers` servers and
 * offered load `a = λ / μ`. Returns 1 for an unstable or critically loaded queue (`a / c >= 1`).
 */
export function erlangC(servers: number, offeredLoad: number): number {
  const c = requirePositiveInteger(servers, "servers");
  const load = requireFinite(offeredLoad, "offeredLoad");
  if (load < 0) {
    throw new RangeError("offeredLoad must be non-negative");
  }
  if (load === 0) {
    return 0;
  }
  const rho = load / c;
  if (rho >= 1) {
    return 1;
  }
  let term = 1;
  let sum = 1;
  for (let k = 1; k < c; k++) {
    term = (term * load) / k;
    sum += term;
  }
  const finalTerm = (term * load) / c;
  const denominatorTerm = finalTerm / (1 - rho);
  return denominatorTerm / (sum + denominatorTerm);
}

/**
 * O(c): exact M/M/c steady-state queueing formulas. When `ρ = λ / (c μ) >= 1` the queue is
 * unstable; wait probability is 1, mean system/queue/wait/sojourn are Infinity, and utilization is
 * capped at 1.
 */
export function mmcAnalytic(
  arrivalRate: number,
  serviceRate: number,
  servers = 1,
): QueueAnalyticResult {
  const lambda = requireFinite(arrivalRate, "arrivalRate");
  if (lambda < 0) {
    throw new RangeError("arrivalRate must be non-negative");
  }
  const mu = requireFinite(serviceRate, "serviceRate");
  if (mu <= 0) {
    throw new RangeError("serviceRate must be positive");
  }
  const c = requirePositiveInteger(servers, "servers");
  const offeredLoad = lambda / mu;
  const trafficIntensity = lambda / (c * mu);
  const stable = trafficIntensity < 1;
  const utilization = stable ? trafficIntensity : 1;
  if (!stable) {
    return {
      arrivalRate: lambda,
      serviceRate: mu,
      servers: c,
      offeredLoad,
      trafficIntensity,
      stable: false,
      waitProbability: 1,
      meanSystem: Number.POSITIVE_INFINITY,
      meanQueue: Number.POSITIVE_INFINITY,
      meanWait: Number.POSITIVE_INFINITY,
      meanSojourn: Number.POSITIVE_INFINITY,
      utilization,
    };
  }
  if (lambda === 0) {
    return {
      arrivalRate: 0,
      serviceRate: mu,
      servers: c,
      offeredLoad: 0,
      trafficIntensity: 0,
      stable: true,
      waitProbability: 0,
      meanSystem: 0,
      meanQueue: 0,
      meanWait: 0,
      meanSojourn: 1 / mu,
      utilization: 0,
    };
  }
  const waitProbability = erlangC(c, offeredLoad);
  const meanQueue = waitProbability * trafficIntensity / (1 - trafficIntensity);
  const meanSystem = meanQueue + offeredLoad;
  return {
    arrivalRate: lambda,
    serviceRate: mu,
    servers: c,
    offeredLoad,
    trafficIntensity,
    stable: true,
    waitProbability,
    meanSystem,
    meanQueue,
    meanWait: meanQueue / lambda,
    meanSojourn: meanSystem / lambda,
    utilization,
  };
}

/** O(1): exact M/M/1 steady-state values. */
export function mm1Analytic(
  arrivalRate: number,
  serviceRate: number,
): QueueAnalyticResult {
  return mmcAnalytic(arrivalRate, serviceRate, 1);
}

function readQueueOptions(options: QueueSimulationOptions): QueueSimulationOptions {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("queue simulation options must be an object");
  }
  return options;
}

interface Customer {
  readonly arrivalTime: number;
}

/**
 * Simulates an M/M/c first-come-first-served queue: Poisson arrivals at rate λ, exponentially
 * distributed service with mean `1/μ` per server, a FIFO waiting line in a Part 1 `ArrayDeque`,
 * and time-weighted queue-length/utilization statistics. Returns the analytic values alongside the
 * simulated statistics and the underlying `Simulation`.
 */
export function simulateQueue(
  options: QueueSimulationOptions,
): QueueSimulationResult {
  const raw = readQueueOptions(options);
  const lambda = requireFinite(raw.arrivalRate, "arrivalRate");
  if (lambda < 0) {
    throw new RangeError("arrivalRate must be non-negative");
  }
  const mu = requireFinite(raw.serviceRate, "serviceRate");
  if (mu <= 0) {
    throw new RangeError("serviceRate must be positive");
  }
  const servers = raw.servers === undefined
    ? 1
    : requirePositiveInteger(raw.servers, "servers");
  const until = raw.until === undefined
    ? 2000 / Math.max(lambda, mu)
    : requireFinite(raw.until, "until");
  if (until < 0) {
    throw new RangeError("until must be non-negative");
  }
  const analytic = mmcAnalytic(lambda, mu, servers);
  const simulation = new Simulation({
    eventList: raw.eventList,
    eventListOptions: raw.eventListOptions,
    seed: raw.seed,
    rng: raw.rng,
  });

  const queueLength = simulation.stat("queueLength", 0);
  const waitQueueLength = simulation.stat("waitQueueLength", 0);
  const utilization = simulation.stat("utilization", 0);
  const waitingTime = simulation.sampleStat("waitingTime");
  const sojournTime = simulation.sampleStat("sojournTime");
  const waiting: ArrayDeque<Customer> = new ArrayDeque<Customer>();

  let arrivals = 0;
  let served = 0;
  let inService = 0;

  const updateStats = (): void => {
    queueLength.set(inService + waiting.size);
    waitQueueLength.set(waiting.size);
    utilization.set(inService / servers);
  };

  const startService = (customer: Customer): void => {
    inService++;
    waitingTime.record(simulation.now - customer.arrivalTime);
    const serviceTime = simulation.exponential(1 / mu);
    simulation.after(serviceTime, () => {
      inService--;
      served++;
      sojournTime.record(simulation.now - customer.arrivalTime);
      const next = waiting.popFront();
      if (next !== undefined) {
        startService(next);
      }
      updateStats();
    });
  };

  const scheduleArrival = (): void => {
    const interarrival = simulation.exponential(1 / lambda);
    simulation.after(interarrival, onArrival);
  };

  const onArrival = (): void => {
    arrivals++;
    const customer: Customer = { arrivalTime: simulation.now };
    if (inService < servers) {
      startService(customer);
    } else {
      waiting.pushBack(customer);
    }
    updateStats();
    scheduleArrival();
  };

  if (lambda > 0) {
    scheduleArrival();
  }
  simulation.run({ until });

  return {
    analytic,
    arrivals,
    served,
    inSystem: inService + waiting.size,
    waitingQueueLength: waiting.size,
    busyServers: inService,
    queueLength: queueLength.snapshot(),
    waitQueueLength: waitQueueLength.snapshot(),
    utilization: utilization.snapshot(),
    waitingTime: waitingTime.snapshot(),
    sojournTime: sojournTime.snapshot(),
    simulation,
  };
}

/** Convenience wrapper for one-server M/M/1 simulation. */
export function simulateMM1(
  options: Omit<QueueSimulationOptions, "servers">,
): QueueSimulationResult {
  return simulateQueue({ ...options, servers: 1 });
}

/** Convenience wrapper for multi-server M/M/c simulation; `servers` defaults to 1. */
export function simulateMMc(
  options: QueueSimulationOptions,
): QueueSimulationResult {
  return simulateQueue(options);
}

export const mm1 = simulateMM1;
export const mmc = simulateMMc;
