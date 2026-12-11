# kinetic — kinetic sorted list, tournament, heap, and convex hull

Structures over continuously moving points that maintain a combinatorial
attribute by processing certificate failures as events. Each object carries one
polynomial trajectory per dimension; the structure advances time and stays
correct between events. The module ships:

- `KineticSortedList` — a linear order maintained by adjacent-pair
  certificates; an event swaps two neighbors.
- `KineticTournament` — a complete bracket whose root is the maximum; each
  internal node compares the winners of its children.
- `KineticHeap` — a binary max-heap whose certificates are parent-child
  comparisons; an event swaps a child that overtakes its parent.
- `KineticConvexHull` — a two-dimensional convex hull whose edges and
  consecutive triples carry certificates; an event rebuilds the hull.

All four are handle-based and are **not** `Container`s: `insert` returns an
integer id, `delete` addresses that id, and `size` counts live objects.

## Contract

```ts
type Trajectory = readonly number[]; // coefficients, low degree first

interface KineticOptions {
  dimensions: number;
  degree?: number;    // maximum trajectory degree, default 1
  epsilon?: number;   // validate() event-time tolerance, default 1e-9
}

interface KineticStructure<T> {
  readonly now: number;
  readonly size: number;
  readonly pendingEvents: number;
  readonly processedEvents: number;
  insert(value: T, trajectory: Trajectory[]): number;
  delete(id: number): boolean;
  setTrajectory(id: number, trajectory: Trajectory[]): void;
  positionAt(id: number, t: number): number[];
  advance(t: number): number;
  nextEventTime(): number;
  validate(): true | string;
}

interface KineticSortedList<T> extends KineticStructure<T> {
  order(): number[];
}

interface KineticMaximum<T> extends KineticStructure<T> {
  max(): number | undefined;
}

interface KineticConvexHull<T> extends KineticStructure<T> {
  hull(): number[];
}
```

`KineticTournament` and `KineticHeap` implement `KineticMaximum<T>`;
`KineticSortedList` implements `KineticSortedList<T>` (exported as
`KineticSortedListContract` from the barrel to avoid a name clash); the hull
implements `KineticConvexHullContract<T>`.

### Semantics

- **Time never moves backwards.** `advance(t)` processes every event with time
  in `(now, t]`, returns how many events were applied, and leaves `now = t`.
  A stale certificate is skipped without being counted. `advance(t)` with
  `t < now` throws `RangeError`.
- **Queries are answered at `now`.** The maintained attribute is the
  *right-limit*: when positions coincide at `now`, the sign of the difference
  polynomial's lowest non-zero derivative decides the order, and identical
  trajectories fall back to id. This makes equal-position and tangent events
  well defined instead of arbitrary.
- **Ties by id.** The sorted list orders ascending ids when positions are
  identical forever. The tournament and heap choose the larger id as the
  maximum under an exact tie.
- **Flight plans.** `setTrajectory` replaces an object's motion at the current
  time and reschedules every affected certificate. The sorted list removes the
  object and binary-searches it back in (O(1) certificates); the tournament and
  heap repair a single root-to-leaf path; the hull rebuilds.
- **Determinism.** Every certificate is keyed by the objects it protects, so
  simultaneous events are processed in a stable order and a failure is applied
  at most once.
- **Errors.** Unknown ids throw `RangeError`; malformed trajectories (wrong
  dimension count, a degree above `degree`, non-finite coefficients) throw
  `TypeError`/`RangeError`; `delete` on an unknown id returns `false`.

## Example

```js
import {
  KineticConvexHull,
  KineticHeap,
  KineticSortedList,
  KineticTournament,
} from 'ds-app/kinetic';

const list = new KineticSortedList({ dimensions: 1 });
const a = list.insert('a', [[0, 1]]);   // x = 0 + 1·t
const b = list.insert('b', [[5, -1]]);  // x = 5 - 1·t

list.order();         // [a, b]
list.nextEventTime(); // 2.5
list.advance(3);      // 1 event processed
list.order();         // [b, a]
list.validate();      // true

const heap = new KineticHeap({ dimensions: 1 });
heap.insert('slow', [[0, 1]]);
heap.insert('fast', [[-2, 2]]);
heap.max();           // 'slow' at t = 0
heap.advance(2);      // 'fast' catches up at t = 2
heap.max();           // 'fast'

const hull = new KineticConvexHull({ dimensions: 2 });
hull.insert('p', [[0, 1], [0, 1]]);
hull.insert('q', [[1, 0], [1, 0]]);
hull.hull();          // vertex ids in counter-clockwise order
```

## Complexity

`n` moving objects, `h` hull vertices, `d` trajectory degree. `R(d)` is the cost
of isolating the real roots of a degree-`d` polynomial (closed forms for
`d ≤ 2`, recursive derivative isolation above).

| Structure | Events (linear motion) | Per event | Query | Space |
|-----------|------------------------|-----------|-------|-------|
| `KineticSortedList` | O(n²) | O(log n · R(1)) swaps and certificate updates | `order` O(n) | O(n) |
| `KineticTournament` | O(n log n) | O(log n · R(1)) certificate refreshes | `max` O(1) | O(n) |
| `KineticHeap` | O(n log n) | O(log n · R(1)) comparisons and swaps | `max` O(1) | O(n) |
| `KineticConvexHull` (2D) | kinetic (bounded by the certificate set) | O(nh · R(2)) rebuild | `hull` O(h) | O(nh) |

For degree-`s` polynomial motion the event counts are bounded by the
corresponding Davenport-Schinzel sequences `λ_s(n)` in place of the linear-motion
bounds. The convex hull is the exact reference implementation: it monitors every
current hull edge against every point and every consecutive triple, and rebuilds
the hull at each event. That costs `O(nh)` per event rather than the
`O(log² n)` tournament update of the fully optimized Basch-Guibas-Hershberger
structure, but it remains correct for arbitrary polynomial motion.

## Notes

- **Event queue.** Certificates live in a binary min-heap keyed by failure time.
  Each key carries a monotonic token, so rescheduling or cancelling invalidates
  older heap entries lazily; `pendingEvents` counts live certificates, not stale
  heap entries. When stale entries outnumber live ones the heap is rebuilt from
  the live entries, keeping its space O(pending).
- **Exact predicates.** A certificate is a polynomial built from trajectory
  coefficients by subtraction and multiplication. Every sign test evaluates it
  in floating point with a rigorous error bound and falls back to exact
  `BigInt` arithmetic on the dyadic coefficients only when the bound cannot
  decide, so comparisons are exact at every double time and identical
  trajectories are recognized exactly.
- **Event times.** A certificate fails at the first double after `now` where
  the exact right-limit sign of its polynomial turns to the failing sign. The
  solver splits time into runs where the polynomial is monotone (between the
  sign changes of its derivative, found recursively) and locates each change
  by galloping from a floating-point root estimate (cancellation-free quadratic
  formula, or derivative isolation plus bisection above degree 2) and then
  bisecting over the bit patterns of the doubles. Tangencies that do not change
  the exact sign produce no event, and re-checking a certificate at its own
  failure time always sees it failed, so no tolerance is needed.
- **Sorted list.** Binary search inserts by the right-limit comparator; an event
  swaps two neighbors and reschedules the three certificates around them. Newly
  adjacent pairs that are already inverted at the event time are scheduled
  immediately, which handles simultaneous and cascading crossings.
- **Tournament.** Leaves hold ids and internal nodes hold the winning id. A
  failure changes one node and propagates to the root, refreshing one
  certificate per level; the bracket doubles its capacity and relayouts when it
  fills, and halves it once at most a quarter of the leaves are live.
- **Heap.** Certificates are indexed by child position. Inserting sifts up,
  deleting replaces the hole with the last element and sifts, and an event
  swaps the parent and child then repairs the local path. Because certificates
  are keyed by position, unaffected subtrees are untouched.
- **Convex hull.** Points are ordered by the right-limit `(x, y)` comparator and
  the hull is built with Andrew's monotone chain using right-limit orientations,
  which resolves collinear input deterministically. Of objects with identical
  trajectories only the smallest id can be a vertex. `hull()` rotates the cycle
  to the lexicographically smallest vertex at `now` so output is canonical.
- **Validation.** `validate()` checks the registry and every trajectory, then
  recomputes the attribute from scratch and every certificate at `now`. It also
  reports certificates that are stale or missing, without mutating anything,
  and reports (rather than throws on) ids that are not registered.

## Tests and benchmarks

`tests/unit/kinetic.test.ts` differential-tests the sorted list, tournament,
heap, and hull against from-scratch reference models over randomized operations,
including flight-plan updates, insertion and deletion, exact ties, simultaneous
crossings, collinear and duplicate hull points, and the degenerate empty and
single-object cases. Regression tests pin the numerical cases: quadratic
cancellation, near-tangency comparisons, wide root brackets, and tiny leading
coefficients. It also checks the right-limit tie rules, event counting,
argument errors, and corruption detection for a stale order, a wrong tournament
winner, a violated heap, a wrong hull, and a missing certificate.

Run `npm run benchmark:phase7-kinetic` for insertion, advancement, validation,
event-count, and hull-size measurements on linear motion.
