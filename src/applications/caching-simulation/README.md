# applications/caching-simulation — caching and discrete-event simulation solver

A15 caching and simulation: four production cache replacement policies (LRU, LFU with aging, ARC,
and CLOCK), a shared trace-replay harness, three `TimerQueue` event lists (calendar queue, timing
wheel, and a binary-heap reference), a discrete-event simulation kernel with generator processes
and time-weighted statistics, M/M/1 and M/M/c queue models with Erlang-C analytic values, and a
stateful `CachingSimulationSolver` that owns named traces, caches, and simulations.

It composes Part 8 `HashMap`, Part 1 `ArrayDeque`/`ArrayStack` (CLOCK ring, queueing FIFO, pending
same-time events), Part 6 `CalendarQueue`, `TimingWheel`, and `BinaryHeap`, and the Part 12 seeded
`SeededRandom`.

```js
import {
  ARCCache,
  LRUCache,
  Simulation,
  compareCachePolicies,
  simulateMM1,
} from 'ds-app/applications/caching-simulation';

const cache = new ARCCache({ capacity: 1000 });
cache.get('k') ?? cache.set('k', compute('k'));   // set returns the stored value
cache.stats().hitRate;
cache.validate();                                 // true

const trace = ['a', 'b', 'a', 'c', 'a', 'b'];
compareCachePolicies(trace, { capacities: [16, 64, 256] }).bestByCapacity;

const sim = new Simulation({ eventList: 'calendar-queue', seed: 7 });
sim.schedule(0, (s) => {
  s.stat('queueLength').set(1);
  s.after(5, () => s.stat('queueLength').set(0));
});
sim.run({ until: 100 });
sim.stats('queueLength').mean;                    // time-weighted mean

const mm1 = simulateMM1({ arrivalRate: 0.7, serviceRate: 1, seed: 7, until: 50_000 });
mm1.queueLength.mean;                             // compare with mm1.analytic.meanSystem
mm1.simulation.validate();                        // true
```

## Cache contract

All caches extend `CacheBase<K, V>`, which extends `ContainerBase<[K, V]>`. Keys and values must
not be `undefined` (the absent sentinel). Constructors accept `{ capacity, hash?, equals? }` or a
bare positive integer capacity; `LfuCacheOptions` adds `agingInterval`.

| Member | Semantics |
|--------|-----------|
| `capacity`, `size`, `isEmpty()`, `clear()`, `validate()`, `serialize()` | Capacity is positive and fixed; `size` is the resident count; `clear` empties the cache, resets `p`/frequency/CLOCK state, and resets counters; capacity is retained. |
| `get(key)` | Expected O(1). Counts a hit or miss. A hit updates the policy (recency/frequency/promotion); a miss returns `undefined`. |
| `set(key, value)` | Expected O(1). Inserts or updates, returning the stored value. Updates count as `updates`; inserts count as `insertions` and evict when full. |
| `peek(key)`, `has(key)` | Expected O(1). Resident lookup without policy movement or counter changes. |
| `delete(key)` | Expected O(1). Removes a key from resident state (and ARC ghosts); returns whether it existed and increments `deletions`. |
| `stats()`, `resetStats()` | `CacheStats`: policy, capacity, size, hits, misses, requests, hitRate, missRate, evictions, insertions, updates, deletions, ghostHits. ARC adds `target`, `t1`, `t2`, `b1`, `b2`. `resetStats` keeps contents and replacement state. |
| `toArray()`, `keys()`, `values()`, `entries()`, `[Symbol.iterator]()` | Snapshot order is policy-specific (see below); iteration is fail-fast on mutation. |
| `validate()` | Checks maps, lists/slots, links, counts, capacity, policy invariants, and counters. Returns `true` or an error string. |
| `serialize()`, `X.deserialize(json, { hash?, equals? }?)` | JSON round trip of policy state, entries, and counters; malformed payloads throw `TypeError`. |

`hash`/`equals` customize key identity through Part 8 `HashMap`; default identity is `Object.is`
with the structural default hash.

### Policies

- **`LRUCache`** — Part 8 `HashMap` key-to-node map plus an intrusive doubly linked recency list
  (head = most recent, tail = eviction victim). `toArray`/serialization order is MRU to LRU. Hits
  unlink and push front; inserts at capacity drop the tail.
- **`LFUCache`** — `HashMap` plus per-frequency buckets in a frequency-ordered doubly linked list;
  each bucket is a doubly linked list of nodes (head = most recent, tail = least recent). Nodes
  promote to the next frequency bucket on hit/update; eviction takes the tail of the minimum
  frequency bucket (LRU tie-break). Frequencies are positive integers and bucket order is strictly
  increasing. `age()` halves every frequency (floor at 1, preserving recency tie order) and rebuilds
  the buckets in O(n log n); an automatic `agingInterval` measured in accesses calls it periodically.
  `toArray`/serialization order is eviction order (lowest frequency first, least recent first).
- **`ARCCache`** — four list nodes per key in `T1` (seen once), `T2` (seen at least twice), and ghost
  lists `B1`/`B2`. Residents are bounded by `capacity`, ghosts by `capacity`, total by `2·capacity`,
  and `|T1| + |B1| ≤ capacity`. Ghost hits adapt the target `p ∈ [0, capacity]` by
  `max(|B2|/|B1|, 1)` (toward T1) or `max(|B1|/|B2|, 1)` (toward T2), evict through REPLACE, and
  promote the key to MRU `T2`. `get` on a ghost counts a miss only; the following `set` performs the
  ghost adaptation, so trace replay's `get`/`set` pair matches standard ARC. `target`/`sizes()`
  expose adaptive state; `toArray` is T1 then T2 in MRU-to-LRU order.
- **`ClockCache` / `CLOCKCache`** — a fixed ring of `capacity` slots in a Part 1 `ArrayDeque`, a
  reference bit per slot, a hand, and a Part 1 `ArrayStack` of free slot indices plus a `HashMap`
  key-to-slot index. Hits set the reference bit; eviction advances the hand, clearing bits until a
  clear slot is overwritten. Deletes free a slot; the next insert reuses it without eviction. `hand`
  exposes the physical position; `toArray` is physical ring order.

`createCache(policy, options)`, `deserializeCache(policy, json)`, `normalizeCachePolicy(name)` (also
accepts aliases such as `"least-recently-used"` and `"adaptive-replacement-cache"`), and
`isCachePolicy(name)` select policies by name. Unknown names throw `RangeError`.

### Trace replay

- `replayTrace(trace, { policy?, capacity, hash?, equals?, lfuAgingInterval?, valueFor? })` —
  materializes an iterable of keys; each request is a `get`, and a miss is filled by
  `set(key, valueFor(key, index))` (default: the key itself). Returns `TraceReplayResult`:
  `{ policy, capacity, requests, uniqueKeys, hits, misses, hitRate, evictions, stats }`.
- `compareCachePolicies(trace, { capacities, policies?, ... })` — replays once per capacity and
  policy (default all four) and returns `results` plus `bestByCapacity` (highest hit rate, ties by
  policy order).
- `chooseCachePolicy(trace, options)` / `recommendCachePolicy` — returns the best result at one
  capacity; `policies` defaults to all four, or to the single `policy` option when given.
- Rejects non-iterable traces, `undefined` keys, and non-positive capacities.

## Event lists

`TimerQueue` from Part 6 is the event-list contract: `now`, `schedule(time, value) -> id`,
`cancel(id)`, `advance(time) -> values`, `peekTime()`, plus container operations.

- **`CalendarQueue`** and **`TimingWheel`** are Part 6 implementations used directly through
  `createTimerQueue(kind, options)` (`"calendar-queue"`, `"timing-wheel"`).
- **`HeapTimerQueue`** (aliases `BinaryHeapTimerQueue`, `BinaryHeapEventQueue`) wraps a Part 6
  `BinaryHeap` in the same contract: `schedule` is O(log n), `advance` is O(k log n) for k due
  events, `cancel` is expected O(1) through a Part 8 `HashMap` of live events and a lazy cancelled
  flag. Ties are ordered by `(time, scheduling sequence)`; cancelled entries are skipped at the heap
  top. It supports serialization/deserialization with id and sequence counters.
- `createTimerQueue(kind, geometry)` / `createEventList` accept `bucketCount`/`bucketWidth` for the
  calendar queue, `tickSize`/`slots`/`levels` for the timing wheel, and `now` for all; aliases
  (`"calendar"`, `"wheel"`, `"heap"`, etc.) are normalized by `normalizeEventListKind`.
- Scheduling before `now` or advancing backwards throws `RangeError`; non-finite times throw
  `TypeError`.

## Simulation kernel

`Simulation` composes a `TimerQueue`, a Part 1 `ArrayDeque` holding same-time pending events, and a
`SeededRandom`. Events are `(time, handler)` pairs; handlers receive the simulation. Same-time
events run in scheduling order, and events scheduled by a handler at the current time run after
already-due events.

| Member | Semantics |
|--------|-----------|
| `new Simulation({ eventList?, eventListOptions?, seed?, rng?, startTime? })` | Defaults: `"calendar-queue"`, start time 0, seeded xoshiro128** PRNG (`rng ?? seed`). `eventList` accepts the timer-queue names above. |
| `schedule(time, handler)`, `at(time, handler)` | Schedules at an absolute time ≥ `now`, returning the event id. |
| `after(delay, handler)`, `delay(delay, handler)` | Schedules at `now + delay` (delay non-negative). |
| `cancel(id)` | Cancels a future event or one already extracted at the current time; returns whether it was live. |
| `step()`, `run({ until?, maxEvents? })`, `runUntil(time)` | `step` processes one event and returns false when empty. `run` stops when the next event exceeds `until`, no events remain, or `maxEvents` events ran, returning the count; when the horizon stops the run, `now` advances to `until` so time-weighted stats include the idle tail. |
| `now`, `size`, `isEmpty()`, `peekTime()`, `processedEvents`, `toArray()` | Clock, scheduled count, earliest pending time, processed count, and sorted event handles. |
| `stat(name, initial?)` | Gets/creates a `TimeWeightedStat` bound to the simulation clock (`set`, `observe`, `add`, `advance`). |
| `sampleStat(name)`, `sample(name, value)` | Gets/creates a `SampleStat` and records unweighted observations (variance is population variance). |
| `stats(name)`, `stats()`, `statNames()` | Snapshot of one statistic or a record of all snapshots; snapshots are discriminated by `kind: "time-weighted" | "sample"`. |
| `random()`, `uniform(min?, max?)`, `exponential(mean?)` | Helpers over the seeded PRNG (`exponential` uses inverse transform). |
| `spawn(factoryOrGenerator)`, `process(...)` | Starts a generator process immediately to its first yield. Yielding a number waits that delay; yielding `sim.wait(delay)` or `sim.waitUntil(time)` waits accordingly. The value of the yield expression is `now` on resume. Returns `{ id, done, error, cancel() }`; errors are captured on `error` and mark done. |
| `cancelProcess(id)`, `clear()` | Cancels a process and its wakeup; `clear` drops events, processes, and stats and resets to `startTime`. |
| `validate()` | Checks the timer queue, live map, pending buffer, clock, pending events, active processes, and counters. |

`TimeWeightedStat` and `SampleStat` are also exported standalone. `TimeWeightedStat` accepts
`{ name?, initial?, startTime?, clock? }`; explicit times may be passed to `set`/`add`/`advance`/
`snapshot` when no clock is bound. Its `mean` is `integral / elapsed` (the current value when
elapsed is 0), and `min`/`max` include the initial value. Simulation handlers are closures, so
`Simulation` is validated but not serialized; the solver omits simulations from serialization.

## Queueing models

- `erlangC(servers, offeredLoad)` — O(c) Erlang-C waiting probability; returns 1 when `a/c ≥ 1`.
- `mmcAnalytic(arrivalRate, serviceRate, servers?)` / `mm1Analytic(arrivalRate, serviceRate)` —
  exact steady-state `QueueAnalyticResult`: offered load `a`, traffic intensity `ρ = λ/(cμ)`,
  stability, Erlang C wait probability, `L`, `Lq`, `Wq`, `W`, and utilization. Unstable queues
  report `stable: false`, wait probability 1, and infinite mean times.
- `simulateQueue({ arrivalRate, serviceRate, servers?, seed?, rng?, eventList?, eventListOptions?,
  until? })`, `simulateMM1`, `simulateMMc` (`mm1`/`mmc` aliases) — FCFS M/M/c simulation with a
  Part 1 `ArrayDeque` waiting line. Registers `queueLength` (customers in system),
  `waitQueueLength`, `utilization` (busy servers / c), and sample stats `waitingTime` (queue wait,
  including zero-wait customers) and `sojournTime`. Returns `QueueSimulationResult` with analytic
  values, counters, all five snapshots, and the underlying `Simulation`. The default horizon is
  `2000 / max(λ, μ)`; state is updated in O(1) per arrival/completion.

## `CachingSimulationSolver`

Stateful solver extending `ContainerBase<CachingSimulationSolverEntry>` over named traces, caches,
and simulations. Resource ids are unique across kinds.

| Member | Semantics |
|--------|-----------|
| `addTrace(id, trace)`, `setTrace(id, trace)`, `getTrace(id)`, `trace(id)`, `hasTrace(id)` | Adds or replaces a trace. `setTrace` bumps `version` (+1) and clears cached replay/comparison results. `getTrace` returns a copy or `undefined`; `trace` throws `RangeError` when absent. |
| `createCache(id, policy, options)`, `addCache(id, cache)`, `cache(id)`, `getCache(id)`, `hasCache(id)` | Named cache lifecycle; `createCache` builds and returns the cache, `addCache` registers an existing instance. |
| `createSimulation(id, options?)`, `addSimulation(id, simulation)`, `simulation(id)`, `getSimulation(id)`, `hasSimulation(id)` | Named runtime simulations (not serialized). |
| `replay(id, options)` | Replays a named trace; cached per trace version and normalized policy/capacity/LFU aging. Custom `hash`, `equals`, or `valueFor` functions bypass the cache. |
| `compare(id, options)`, `choose(id, options)` | Cached multi-policy comparison or policy choice on a named trace. |
| `get(id)`, `ids()`, `toArray()`, `size`, `isEmpty()`, `delete(id)`/`remove(id)`, `clear()`, `[Symbol.iterator]()` | Resource descriptors `{ id, kind, size, version?, policy?, capacity?, now? }` in insertion order; fail-fast snapshot iteration. |
| `validate()`, `serialize()`, `CachingSimulationSolver.deserialize(json)` | Validates every resource and cached result freshness; serialization writes traces and caches in resource order (simulations are runtime-only). Malformed or duplicate payload entries throw `TypeError`. |

Aliases: `CachingSolver`, `SimulationSolver`, `CachingSimulationIndex`.

## Complexity

`n` resident entries, `c` capacity, `k` due events, `b` calendar buckets, `l` wheel levels.

| Operation | Time | Notes |
|-----------|------|-------|
| Cache `get` / `set` / `peek` / `has` / `delete` | O(1) expected | Part 8 `HashMap` plus O(1) intrusive list/slot operations |
| CLOCK eviction sweep | O(c) worst, O(1) amortized per set bit | Each sweep clears reference bits |
| LFU `age()` | O(n log n) | Halves counts and rebuilds frequency buckets |
| ARC `get` / `set` / ghost adaptation | O(1) expected | Four list nodes, one key map |
| Cache `toArray` / `validate` / `serialize` / `deserialize` | O(n) / O(n) / O(n) / O(n) | `ClockCache` is O(c); deserializer validates |
| `replayTrace` | O(t) expected | t trace requests |
| `compareCachePolicies` | O(t · P · C) expected | P policies, C capacities |
| `HeapTimerQueue` schedule / cancel / advance | O(log n) / O(1) expected + lazy clean / O((k + cancelled) log n) | Part 6 `BinaryHeap`, Part 8 `HashMap` |
| `CalendarQueue` schedule / advance | O(1) amortized per event | Brown resizing in Part 6 |
| `TimingWheel` schedule / cancel / advance | O(1) / O(1) + cascade / O(ticks + cascades + k log k) | Part 6 wheel |
| `Simulation.step` | O(event-list operation + handler) | Same-time pending events in an `ArrayDeque` |
| `Simulation.run` | O(events processed · step cost) | Horizon stop advances clock to `until` |
| `TimeWeightedStat` `set`/`add`/`snapshot` | O(1) | Integral updated lazily; `min`/`max` in O(1) |
| `SampleStat` `record`/`snapshot` | O(1) | Population variance from sums |
| `simulateQueue` | O(1) per arrival/service completion | plus event-list costs |
| `CachingSimulationSolver` `replay`/`compare` | O(1) on cache hit; compute cost otherwise | Invalidated by `setTrace` |
| Solver `validate` / `serialize` | O(resources + cache sizes) | Simulations validated; omitted from serialization |

## Algorithms

- **Recency and frequency ordering.** LRU is a hash-indexed doubly linked list. LFU keeps nodes in
  per-frequency doubly linked lists held in a frequency-sorted list; a hit moves the node one
  frequency bucket forward, and eviction picks the tail of the head bucket. Aging halves counts and
  rebuilds buckets using the last-access timestamp to preserve recency ties.
- **ARC.** The four-list Megiddo–Modha algorithm is implemented literally: REPLACE chooses between
  evicting T1 and T2 from `|T1|` versus the adaptive target `p` (with the B2-hit tie rule), ghost
  hits update `p` by the ratio rule, and ghost lists are trimmed to keep `|T1| + |B1| ≤ c`,
  `|B1| + |B2| ≤ c`, and total lists ≤ `2c`. Complete misses on a full recency side evict T1
  without adding a ghost when `|T1| = c`; otherwise they trim the appropriate ghost and call
  REPLACE before inserting into T1.
- **CLOCK.** Slots live in a fixed ring; the hand sweeps and clears reference bits until it finds a
  clear slot, then overwrites it and advances. Deletions push the slot index onto a free stack, so
  reinsertion does not need a sweep while space remains.
- **Event lists.** `HeapTimerQueue` uses a lazy-deletion binary heap: live events are indexed by id,
  cancellation marks the event and removes it from the map, and cancelled heap entries are discarded
  when they reach the top. `CalendarQueue` and `TimingWheel` are the Part 6 structures.
- **Simulation.** The kernel extracts all events due at the earliest time through the `TimerQueue`,
  buffers them in a Part 1 `ArrayDeque`, and invokes them one at a time in scheduling order; events
  scheduled at the current time are processed after already-due pending events. Generator processes
  yield a delay or wait token and resume on a scheduled wakeup event; cancellation invalidates the
  wakeup and calls the generator's `return`. Statistics integrate piecewise-constant values from
  each observation to the next, and snapshots include the tail to the current clock.
- **Queue models.** M/M/c analytics use the Erlang-C formula built iteratively over server counts;
  the simulator schedules exponential interarrivals and services from the seeded PRNG, starts
  service immediately when a server is free, queues otherwise in FIFO order, and records waiting
  time at service start (zero for immediate service) and sojourn time at departure.

## Validation and benchmarks

- `tests/unit/caching-simulation.test.ts` differential-tests LRU against a `Map` recency model,
  LFU against a frequency-plus-recency model (including aging and automatic aging), ARC against a
  naive four-list reference across capacities, and exercises ARC scan resistance, CLOCK ring reuse
  and deletion, custom hash/equality, statistics, error paths, and serialization round trips for
  every cache.
- Event-list tests drive `CalendarQueue`, `TimingWheel`, and `HeapTimerQueue` with the same 500-step
  schedule/cancel/advance log and compare every result, `peekTime`, size, ordering, and validation
  against a naive reference. Simulation tests cover cancellation of pending same-time events,
  horizon/max-event stops, clock advancement, time-weighted and sample statistics, generator waits,
  cancellation, captured errors, quantized timing wheels, and validation.
- Queueing tests check exact M/M/1 and M/M/c analytic values (Erlang C, `L`, `Lq`, `W`, `Wq`), run
  seeded M/M/1 and M/M/2 simulations against the analytic values, and verify identical results
  across all three event lists for the same seed.
- Solver tests cover trace lifecycle and version invalidation, replay/comparison caching, cache and
  simulation registries, resource descriptors, fail-fast iteration, validation, serialization
  round trips, and malformed payloads.
- `npm run benchmark:caching-simulation` (default 200,000 requests at capacity 1024 and 50,000
  events per event-list run; pass requests, capacity, and events as arguments) reports per-policy
  hit rate, evictions, requests per second, and validity; per-event-list smooth, bursty, and
  cancellation-heavy event throughput and validity; and M/M/1 simulated versus analytic queue
  length and utilization.
- `npm run build` discovers `applications/caching-simulation` automatically and emits its subpath
  build and declarations.
