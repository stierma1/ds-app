# applications/floorplan — VLSI floorplan representation solver

A stateful floorplanning solver for the A5 application. It maintains a module library, a
netlist, a topological floorplan representation, optional 90-degree module rotations, a seeded
PRNG, and cached packing/evaluation results. It supports small local perturbations and simulated
annealing over slicing trees, sequence pairs, and mosaic (corner block list) floorplans.

```js
import { SequencePair, FloorplanSolver, anneal } from 'ds-app/applications/floorplan';

const modules = [
  { id: 'cpu', w: 40, h: 30, rotatable: true },
  { id: 'ram', w: 20, h: 50, soft: true },
  { id: 'io', w: 10, h: 10 },
];
const nets = [{ id: 'n1', pins: ['cpu', 'ram'], weight: 1 }];

const sp = SequencePair.initial(modules, { rng: 1 });
const packing = sp.decode();          // { positions, width, height, area }
packing.positions.length;             // 3, non-overlapping
packing.width * packing.height;       // area

const solver = new FloorplanSolver({
  modules,
  nets,
  representation: 'sequence-pair',
  rng: 1,
  cost: { areaWeight: 1, wirelengthWeight: 0.5 },
});
solver.decode();                      // cached decoded packing
solver.evaluate();                    // { area, hpwl, aspectRatio, aspectPenalty, perimeter, cost, ... }
solver.move();                        // one seeded neighborhood move
solver.rotateModule('cpu');           // 90-degree rotation when rotatable
solver.anneal({ iterations: 10_000, rng: 2 });

const best = anneal(sp, {
  nets,
  iterations: 10_000,
  rng: 2,
  cost: (p) => p.width * p.height + 0.5 * p.hpwl,
});
best.cost <= best.initialCost;        // true: best state is tracked during annealing
```

## Contract

### Modules, nets, and packing

```ts
interface FloorplanShape { w: number; h: number }
interface FloorplanModuleInput {
  id: string;
  w: number;
  h: number;
  soft?: boolean;
  shapes?: readonly FloorplanShape[];
  rotatable?: boolean;
}
interface FloorplanNetInput { id?: string; pins: readonly string[]; weight?: number }
interface DecodedPacking {
  width: number;
  height: number;
  area: number;
  positions: readonly { id: string; x: number; y: number; w: number; h: number }[];
}
```

- Fixed modules have one shape `{ w, h }`. Soft modules with explicit `shapes` use the Pareto
  frontier of those shapes. A soft module without `shapes` derives shapes from area `w * h` and
  `softAspectRatios` (default `[0.5, 1, 2]`) as `(sqrt(area * r), sqrt(area / r))`.
- Shape curves are normalized to strictly increasing widths and strictly decreasing heights;
  dominated options are removed in `O(k log k)`.
- `rotatable` modules can be rotated by 90 degrees through the solver (all shapes swap `w/h`).
- Net pins reference module ids; HPWL uses module centers. Net weights default to `1`.

### Representations

All three classes implement `FloorplanRepresentation`: `setModules`, `clone`, `validate`,
`decode`, `move`, `append`, `remove`, and `toJSON`/`serialize`. Standalone instances from
`initial(modules, { rng })` retain a module snapshot so `decode()` works without arguments.

#### `SequencePair`

Two permutations `(Γ+, Γ-)`. Module `a` is left of `b` when `a` precedes `b` in both; `a` is
below `b` when `a` follows `b` in `Γ+` and precedes it in `Γ-`.

```ts
const sp = SequencePair.initial(modules, { rng: 1 });
sp.decode({ decoder: 'veb' });              // default O(n log log n)
sp.decode({ decoder: 'ordered-map' });      // O(n log n)
sp.decode({ decoder: 'constraint-graph' }); // O(n^2) reference
sp.plusSequence();
sp.swapPlus(i, j);                          // returns an O(1) undo closure
sp.swapMinus(i, j);
sp.swapBoth(i, j);
sp.move(rng);                               // random swap in Γ+, Γ-, or both
```

- **`veb`** (default): weighted-LCS frontier over Part 27 `VanEmdeBoasTree`. For each prefix
  maximum query, the frontier stores non-dominated `(positionInMinus, bestChainWeight)` pairs;
  `predecessor` answers the prefix maximum in `O(log log n)`, dominated successors are deleted
  amortized once, so total decode is `O(n log log n)`.
- **`ordered-map`**: identical frontier with Part 9 `RedBlackTree`, `O(n log n)`.
- **`constraint-graph`**: builds horizontal/vertical edges in a Part 3 `AdjacencyList`, runs
  `topologicalSort`, and propagates longest paths. It is the `O(n^2)` reference implementation
  used to differential-test both fast decoders.

#### `PolishExpression` / `SlicingFloorplan`

Normalized postfix Polish expression over Part 2 `BinaryTree`. Operators are `"H"` (stacked
top/bottom: width is max, height adds) and `"V"` (side by side: width adds, height is max);
operands are module ids. Module ids `"H"` and `"V"` are reserved.

```ts
const slicing = PolishExpression.initial(modules, { rng: 1 });
slicing.tokensArray();                      // e.g. ['cpu','ram','H','io','V']
const packing = slicing.decode();           // shape-curve evaluation, O(n · k)
slicing.decode({ shapeCost: (w, h) => w * h });
slicing.toBinaryTree();                     // Part 2 BinaryTree<string>
slicing.swapOperands(i, j);
slicing.complementChainAt(tokenIndex);
slicing.swapAdjacent(index);
slicing.move(rng);                          // returns undo closure or null
```

- Evaluation merges child shape curves bottom-up in linear time `O(k_left + k_right)` per
  internal node using the monotone step-function property: H minimizes child height for each
  width bound; V minimizes child width for each height bound. Root selection minimizes
  `shapeCost` (area by default) and propagates choices back down.
- `normalize()` removes consecutive identical operators via associative tree rotations
  (`S0 S1 S2 H H` → `S0 S1 H S2 H`), yielding the canonical no-duplicate-operator form.
- `move` proposes an adjacent operand swap, a valid adjacent operand/operator swap, or a
  maximal operator-chain complement (H ↔ V), preserving postfix validity and normalization.

#### `CornerBlockList` / `MosaicFloorplan`

Mosaic floorplan encoding `(S, L, T)`: `S` is the insertion order, `L[i] ∈ {0, 1}` is corner-block
orientation (`0` vertical, `1` horizontal), and `T[i]` is the covered T-junction count for the
`(i + 1)`-th insertion. `L` and `T` have length `n - 1`.

```ts
const mosaic = CornerBlockList.initial(modules, { rng: 1 });
mosaic.sequenceArray();
mosaic.orientationsArray();
mosaic.junctionsArray();
mosaic.decode();                            // Hong et al. staircase-stack packing
mosaic.swapSequenceEntries(i, j);
mosaic.flipOrientation(index);
mosaic.setJunction(index, value);
mosaic.move(rng);
```

- Decoding keeps the two corner placement stacks `Hi` and `Vi` as Part 1 `DoublyLinkedList`s.
  Each inserted block pops `min(T + 1, stack.size)` relevant blocks, derives coordinates from
  the remaining stack and overlapping relevant blocks, and updates both stacks. Out-of-range `T`
  values are clamped to the available stack size.
- Canonical corner block lists have `ΣT = O(n)`, so decoding is `O(n)`. Moves are `O(1)`.

### `FloorplanSolver`

`FloorplanSolver` implements `Container<FloorplanModule>` over the module library in insertion
order and adds netlist, representation, and optimization state. `VlsiFloorplanSolver` is an alias.

```ts
interface FloorplanSolverOptions {
  modules?: Iterable<FloorplanModuleInput>;
  nets?: Iterable<FloorplanNetInput>;
  representation?: 'sequence-pair' | 'slicing' | 'corner-block'; // default 'sequence-pair'
  rng?: RandomSource | number;
  softAspectRatios?: readonly number[];
  decoder?: 'veb' | 'ordered-map' | 'constraint-graph'; // default 'veb'
  cost?: FloorplanCostOptions;
  costFunction?: (metrics: FloorplanMetrics) => number;
}
```

| Member | Semantics |
|--------|-----------|
| `size`, `isEmpty`, `toArray`, `[Symbol.iterator]`, `clear` | Common container surface over modules; iterators are fail-fast snapshots. |
| `hasModule(id)`, `getModule(id)`, `isRotated(id)`, `rotatedModules()` | Module and orientation queries. |
| `addModule(input)`, `removeModule(id)`, `setModules(modules)` | Edit modules and append/remove from the live representation. `setModules` rebuilds a fresh representation and drops nets with no surviving pins. |
| `setNets(nets)`, `nets()`, `addNet(input)`, `removeNet(id)` | Netlist editing; missing/duplicate net ids and unknown pins are validated. Omitted net ids become `net-<index>`. |
| `cost`, `setCostOptions`, `updateCostOptions`, `getCostOptions`, `setCostFunction` | Built-in weighted cost (area, HPWL, aspect penalty, perimeter) or a custom hook. |
| `setDecoder`, `setRepresentation`, `representationKind`, `sequencePairDecoder` | Select decoder or rebuild a fresh representation of another kind. |
| `decode()`, `evaluate()`, `cost()`, `area()`, `hpwl()`, `wirelength()` | Lazily cached packing and metrics. |
| `move(rng?)`, `rotateModule(id)`, `resetRotations()` | Local perturbations; invalidate only affected caches. |
| `anneal(options?)` | Full simulated annealing; adopts the best representation and rotations found. |
| `representationSnapshot()`, `representationStateJSON()` | Inspection snapshots of the live representation. |
| `validate()` | Module/net invariants, representation validity, fresh decode, and brute-force pairwise non-overlap check. |
| `serialize()`, `FloorplanSolver.deserialize(json)` | Round-trips modules, nets, weights, decoder, rotations, and representation state. Custom cost closures are not serialized. |

### Cost hooks

```ts
interface FloorplanCostOptions {
  areaWeight?: number;        // default 1
  wirelengthWeight?: number;  // default 0
  aspectWeight?: number;      // default 0
  targetAspectRatio?: number; // default 1
  perimeterWeight?: number;   // default 0
}
interface FloorplanMetrics extends DecodedPacking {
  hpwl: number;
  aspectRatio: number;
  aspectPenalty: number;      // |width/height - targetAspectRatio|
  perimeter: number;          // 2 * (width + height)
}
interface FloorplanEvaluation extends FloorplanMetrics { cost: number }
```

`computeHpwl(packing, nets)` sums `weight * ((maxX - minX) + (maxY - minY))` over module centers
in `O(n + pins)`. `evaluatePacking(packing, nets?, costOptions?, costFunction?)` computes all
metrics in `O(n + pins)` and applies either the weighted sum or the custom hook.
`validatePacking(packing, modules?)` checks dimensions, unique ids, bounding-box agreement, and
pairwise non-overlap in `O(n^2)`.

### Annealing

`anneal(representation, options)` and `solver.anneal(options)` run Metropolis simulated
annealing with a geometric cooling schedule:

```ts
interface AnnealOptions {
  iterations?: number;           // default 10_000
  initialTemperature?: number;   // default max(1, |initialCost| * 0.1)
  finalTemperature?: number;     // default max(1e-6, initialTemperature * 1e-3)
  coolingRate?: number;          // overrides endpoint-derived geometric rate
  rng?: RandomSource | number;
  nets?: readonly FloorplanNetInput[];
  cost?: (metrics: FloorplanMetrics) => number;
  costOptions?: FloorplanCostOptions;
  rotationProbability?: number;  // default 0.05
  modules?: readonly FloorplanModuleInput[];
}
```

Each proposal is applied in place and undone in `O(1)` on rejection (all three representations'
moves return inverse closures). Candidate decoding dominates the iteration cost. The solver
tracks the best state, clones it only on strict improvement, and adopts it at the end. With a
seeded `rng`, results are reproducible across Node, browsers, and runtimes.

## Solver performance

`n` modules, `k` shape options per module, `p` netlist pins, `B = ΣT` covered T-junctions,
`h` representation-labeled decoder cost.

| Operation | Time | Space / notes |
|-----------|------|---------------|
| `decode` (sequence pair, `veb`) | O(n log log n) | Two weighted frontier sweeps over a Part 27 vEB tree; O(n) frontier amortized |
| `decode` (sequence pair, `ordered-map`) | O(n log n) | Same frontier over Part 9 `RedBlackTree` |
| `decode` (sequence pair, `constraint-graph`) | O(n^2) | Part 3 DAG with O(n^2) edges; reference decoder |
| `decode` (slicing) | O(n k) amortized | Linear shape-curve merge per internal node; each node stores one curve |
| `decode` (corner block) | O(n + B), O(n) canonical | Two Part 1 linked placement stacks; O(1) end operations |
| `evaluate` / `cost` / `hpwl` | O(n + p) after decode | Cached until packing, net, or cost hook changes |
| `move` | O(1) apply, O(n) candidate scan for slicing | Invalidates packing/evaluation caches; next decode pays `h` |
| `rotateModule` | O(n k) snapshot sync + cache invalidation | Shapes swap in O(k); syncs representation module snapshot |
| `anneal` | O(iterations · h) + O(iterations · (n + p)) | O(1) reject undo; O(n) clone only on strict improvement |
| `addModule` / `removeModule` | O(n + h) including snapshot refresh | Representation append/remove plus `setModules` |
| `setModules` / `setRepresentation` | O(n k log k + h) | Rebuilds a fresh representation from the PRNG stream |
| `setNets` / `addNet` / `removeNet` | O(n + p) validation | Keeps the cached packing; drops only the evaluation cache |
| `validate` | O(n^2 + h + n + p) | Brute-force pairwise overlap check dominates |
| `serialize` / `deserialize` | O(n k + n + p) | Representation state rebuilt without decoding |
| Space | O(n k + n + p) | Modules, nets, one representation, O(n) packing/evaluation cache |

## Algorithms

- **Weighted-LCS sequence-pair decoding.** Horizontal coordinates are weighted longest chains
  increasing in both permutations; vertical coordinates are chains decreasing in Γ+ and
  increasing in Γ-. The Pareto frontier keeps only record maxima ordered by Γ- position;
  predecessor queries return prefix maxima. The vEB variant gives O(n log log n), the red-black
  variant O(n log n), and the Part 3 constraint DAG is the O(n²) oracle.
- **Slicing shape curves.** Each module contributes its Pareto shape frontier; each H/V node
  merges child curves in linear time. H stacks top/bottom (max width, sum height); V places left/
  right (sum width, max height). Root selection minimizes a shape cost (area default); choices
  propagate by selecting last child with width ≤ W for H and first child with height ≤ H for V.
- **Normalized Polish expressions.** Postfix validity requires a stack balance that never drops
  below two before an operator and ends at one. Normalization rotates associative same-operator
  trees until no consecutive identical operators remain. Moves preserve validity and normalization.
- **Corner block lists.** Decoding follows Hong et al.'s corner-block insertion with `Hi`/`Vi`
  placement stacks and geometric left/below predicates. Orientation `0` inserts vertically using
  `Vi`; orientation `1` inserts horizontally using `Hi`. Moves permute `S`, flip `L`, or adjust
  `T` by ±1.
- **Annealing.** A geometric schedule accepts improving/neutral moves always and uphill moves
  with probability `exp(-Δ / T)`. Rejected moves invoke the representation's O(1) inverse
  closure. Module rotations are proposed among rotatable modules with configurable probability,
  and rotations are tracked alongside the topological state for best-state snapshots.

## Validation

- `validatePacking` rejects malformed dimensions, duplicate/missing ids, wrong bounding boxes,
  negative coordinates, area mismatches, and positive-area overlaps.
- `SequencePair` decoders are differential-tested against the O(n²) constraint-graph decoder
  over random seeded pairs.
- `PolishExpression.decode` is checked against brute-force enumeration of all shape combinations
  on random small trees and after random moves; moves maintain postfix validity and normalization.
- `CornerBlockList.decode` is checked on the canonical paper example and random lists/moves for
  non-overlap and bounding-box agreement.
- `FloorplanSolver.validate` checks module/net state, rotations, representation invariants,
  fresh decode, and non-overlap; serialization round-trips state and cached metrics.

## Testing and benchmarks

- `tests/unit/floorplan.test.ts` covers the A5 example, sequence-pair decoder equivalence,
  slicing cut semantics and brute-force shape differential tests, normalization, canonical and
  random corner block lists, move undo, cost hooks, solver editing/rotation/serialization,
  deterministic annealing across representations, and malformed-input guards.
- `npm run benchmark:floorplan` (default 49 modules, 5000 annealing iterations; pass module count
  and iterations as arguments) reports per-decode latency for all three sequence-pair decoders,
  slicing and corner-block decode latency, and annealing throughput/area/HPWL/cost validation for
  each representation. MCNC/GSRC benchmark files are not bundled; synthetic module and netlist
  generators stand in for them.
