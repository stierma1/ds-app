# A16 — Crowd Pathfinding for NPCs on a Known Static Map

**Status:** implemented in `src/applications/npc-crowd-pathfinding/` · **Builds on:** Part 3 (graphs), Part 6 (heaps and timer queues), Part 8 (hash tables), Part 15 (spatial indexes), Part 16 (PSLG), Part 18 (quadtrees), Part 20 (bounding-volume indexes), Part 29 (dynamic graphs), Part 31 (kinetic scheduling, optional), Part 33 (moving-object indexes), Part 36 (distance landmarks)

## Recommendation

Use two kinds of navigation, not one:

1. **A static navigation graph** for deciding which door, corridor, or side of an obstacle to use. The map is known, so build a navmesh or portal graph once, with weights for distance, clearance, and doors. Search it with A*, with reverse-Dijkstra flow fields for many agents sharing a goal.
2. **A continuous local avoidance solver** for deciding the actual velocity each tick. People are not removed from the graph. They are discs in a velocity-selection problem, solved with something like ORCA/RVO so two agents can pass, sidestep, overtake, and form opposing lanes without either one owning the corridor.

A crowd should spend most of its time in the second layer. Global replanning is for goal changes, topology changes, persistent blockages, and agents that have genuinely become lost. Running a fresh A* search for every pedestrian every frame is the usual way this problem is made unnecessarily expensive.

The split is useful because it assigns each kind of dynamic state to the right representation:

| Changing thing | Representation | How navigation uses it |
|---|---|---|
| Walls, floors, ramps, door positions | Static navmesh and portal graph | Preprocessed once; never rebuilt for people |
| Door open/closed, lift available, scripted blockage | Portal/edge state and reachability | Invalidates affected routes; occasional replan |
| Small temporary prop or moving hazard | Local obstacle geometry | Included in a local avoidance constraint |
| Other people | Discs in a velocity-space solver | Local avoidance, not graph deletion |
| Crowd density over a corridor | Non-negative edge cost and admission control | Rerouting and queueing, not “the edge is closed” |
| Agent's current progress | Corridor, target portal, local goal | Cheap validity check; stale paths are discarded |

The rest of this document fills in that architecture.

## 1. Turn the map into a walkable cell complex

The map geometry should become a planar subdivision whose bounded faces are convex, almost always triangles. Part 16's `PlanarGraph` is a good fit for the topology: it is a DCEL with half-edges, twins, face rings, hole rings, point location, and a triangulation operation. Mark faces explicitly as walkable or not; geometry alone does not say that a floor is traversable or that a door is usable.

A practical offline build is:

1. Normalize walls, floors, and other barriers into a PSLG. Use `PlanarGraph.overlay` first if the input contains intersecting segments that must become shared edges.
2. Keep the connected walkable region and its holes, then triangulate. `PlanarGraph.triangulate()` returns a new PSLG with triangular bounded faces; Part 16 documents that general PSLGs may need an overlay before triangulation.
3. Assign each triangle a terrain type, a traversal cost, and a **clearance radius**: the radius of the largest disc that fits inside it. The inradius is a cheap starting point.
4. Build **portals** for shared interior edges between two walkable triangles. A portal carries its two endpoints, length, adjacent cells, and current door/blockage state.
5. Convert the result into a compact runtime graph with integer IDs, ideally a Part 3 `CSR` graph. Store geometry separately from the routing arrays so hot searches do not hash strings or chase object graphs.

The documentation for Part 16 puts `triangulate` at O(n²) for simple faces and O(n³) with holes, and `buildLocation` has O(n²) worst-case construction. That is fine for an offline build or a prototype, but a large production world should run an asset-pipeline triangulator and load the resulting cells into the same runtime representation rather than triangulating at startup. The point-location structure should be built once and reused; `PlanarGraph.locate` returns a face (and the outer face for points outside the mesh).

Do not use triangle centers as the path. A center-to-center A* path visibly zigzags through a triangulation. Search for a **corridor** of adjacent cells and portals, then extract the shortest polyline through that corridor with a funnel/string-pulling pass. The result is an ordered list of portals and a final point, not a list of triangle centroids. Funnel extraction is a small domain algorithm the library does not currently provide; it should live beside the navmesh code.

The corridor from A* is exact for the discretized graph, while the funnel gives the shortest path *inside the chosen corridor*. That is normally well beyond what a game needs. If a project needs the exact continuous shortest path globally, it needs an exact continuous method (for example, a visibility graph in an otherwise simple scene) rather than A* over cell centers.

### Clearance belongs in the map

A doorway of width `W` can pass a disc of radius `r` when `W >= 2r`. It can let two such discs pass abreast only when there is roughly `4r` of usable width; narrower passages have to queue. Mixing agents of different sizes through one unqualified graph produces agents whose bodies do not fit.

Use one of two policies:

- Store `clearWidth` on portals and `clearance` on cells, and filter them during the route search for each agent's radius.
- Maintain a small number of navmesh layers for common radius classes, and use portal filtering for unusual sizes. Layers are easier to reason about for large crowds and let a route cache be shared by everyone in a class.

Whichever is used, the clearance test must happen during global planning. Local avoidance cannot make a physically impossible passage fit. For opposing flows, use portal capacity or a simple admission queue when the passage is too narrow for two-way flow.

## 2. Choose the global planner by query pattern

### Per-agent A*

For agents with individual goals, A* over the static graph is the default. Use path length, terrain cost, and a bounded crowd cost as edge weights. A turn cost needs edge-based or portal-based search states so the search knows the incoming direction; a cell-only graph cannot charge it consistently. Keep the heuristic in the same units as the edge weights: straight-line distance for length costs, or distance divided by maximum speed for time costs. Extra non-negative costs preserve admissibility.

Part 3's `aStar` is a correct reference implementation and is a good demonstration or low-volume planner. At game scale, an in-house version over the dense CSR arrays can keep one entry per vertex in a Part 6 `IndexedBinaryHeap`, use integer visitation stamps instead of clearing a map every search, and stop at a node budget. A lazy heap, as in the library's current A*, is usually simpler: it pushes duplicate entries and skips stale ones. Measure both before choosing. One heap per actively searching agent, or a small heap pool, is usually enough.

Other useful static preprocessing is independent of A*:

- Connected components reject unreachable goals immediately.
- Articulation points and bridges identify corridors or portals whose removal would disconnect a region. Those results are useful for crowd controllers and event scripting, not for every route query.
- Landmark distance tables can tighten A*'s heuristic. Pick a handful of widely separated nodes, run Dijkstra from each, and use the triangle inequality to derive lower bounds. An undirected graph needs one table per landmark; a directed graph needs distances in both directions and the maximum of the valid lower bounds. This is the ALT technique described in A14.

There is an API caveat: Part 36's `landmarkOracle` is an upper-bound distance oracle, not an admissible A* heuristic. Build ALT lower bounds from per-landmark Dijkstra tables instead of feeding that oracle to A*. Thorup–Zwick and spanner distances can prioritize a coarse region or an offline analysis, but should not certify that a route exists or that it is shortest.

### Shared flow fields

When many agents share a destination region, compute one reverse Dijkstra field from that destination. Each cell stores the next portal and the remaining cost. Every agent then reads a direction in O(1) instead of running its own search. The queue is a Part 6 heap; the field itself is an array indexed by the dense cell ID.

This is the strongest single optimization for crowd scenes. Use goal regions rather than a single point: dozens of agents converging on one coordinate will jam at the destination even when their routes are perfect. Give a group a set of approach slots or a small destination region, claim slots when close, and let the local solver absorb the final crowding.

Cache fields by destination region and policy version. Build a field lazily when enough agents request the same destination, and rebuild it only when its static or crowd costs materially change. Per-agent A* is still preferable for one-off routes: a field costs a full reverse search and must be invalidated when weights change.

### Very large maps

If A* and flow fields are still too expensive, add hierarchy rather than making the local solver smarter. Partition the navmesh into clusters and give each cluster a small set of boundary portals; search the cluster graph first, then search inside the relevant clusters. Precompute boundary-to-boundary distances only for cluster pairs that are actually used. The hierarchy is a domain-specific router on top of the same graph and heap primitives. It is worth adding when profiling shows global search, not local avoidance, is the bottleneck.

### Strict collision-free planning

For a few named agents that must never collide, a time-expanded graph with reservations is appropriate. Plan agents in priority order, expand `(cell, time)` states in A* for each one, and store occupied `(cell, time)` pairs in a Part 8 hash set. Conflict-based search, which builds a tree of conflicting constraints and reruns low-level A*, is the exact alternative for small groups. Both are poor choices for ambient crowds: they grow with time, agents, and the number of conflicts, and they sacrifice the continuous sidestepping that makes a crowd feel alive. Use them for scripted encounters, and keep normal pedestrians on the corridor-plus-local-avoidance stack.

## 3. Local avoidance is what lets people slip past each other

The local layer should operate on discs with a position, radius, maximum speed, and current velocity. Each agent converts its corridor into a preferred velocity toward a lookahead point on the funnel path. It then chooses a velocity close to that preferred one that is safe against nearby people and walls.

### Finding the right neighbors

Use a Part 15 `SpatialHash` over agent centers. Rebuild it each tick for a uniform-size crowd; it is O(n) and has good locality. Using a maximum agent radius (or a couple of radius classes) avoids missing a large agent in a cell sized for small ones. A query's cell size must be at least the interaction range, or the query should examine all overlapped cells. Broaden with a box, then do exact circle checks in the inner loop.

Choose the index by distribution, not fashion:

- **Uniform, dense people:** `SpatialHash` is the cheapest practical neighbor structure.
- **Sparse or strongly varying density:** a Part 18 quadtree, or a kd-tree from Part 15, avoids many empty hash cells. One quadtree per fixed radius class is simpler than a single multiscale query.
- **Static walls and props:** a Part 20 `RTree` or `BVH` over expanded bounding boxes, followed by an exact segment or polygon distance test. A spatial hash over wall segments is possible but usually less convenient for boxes of different sizes.
- **Short prediction horizon:** a Part 33 `TPRTree` can query where agents will be in the next fraction of a second and find the few most relevant movers over a time interval. Its model is linear motion between updates, so it suits quick lookahead, not arbitrary animation. Updating every agent every tick has a cost; an expanded-radius query on last tick's positions plus a current-velocity prediction is often cheaper. Use the TPR-tree when the lookahead is longer, the scene is sparse, or hazards move fast.

Do not test every pair. Request candidates in the interaction radius, discard pairs whose time to collision is outside the short horizon, and cap the number of constraints passed to the velocity solver. If the cap is reached, sort by time to collision rather than by distance, and retain a conservative final collision check so a crowded cell is not silently unsafe.

### Reciprocal velocity obstacles

ORCA (optimal reciprocal collision avoidance, a refinement of RVO) is a good default for pedestrians:

1. For each nearby agent, construct the half-plane of velocities that avoids collision over a short horizon. Because both agents are responsible for half the avoidance, each one shifts its velocity slightly instead of one giving way completely; this produces the familiar sidestep and lane-formation behavior.
2. Add half-planes or projections for nearby walls and obstacle boundaries, using the agent's radius margin. The containing navmesh cell and its portals are already available, so most wall constraints can come directly from that topology; the static `RTree` handles props and irregular geometry.
3. Solve a tiny two-dimensional linear program: find the velocity closest to the preferred velocity inside the collision-free region and inside the maximum-speed circle. Add the optional acceleration limit after the solve, or let a steering controller track the selected velocity.

Agents that cannot reciprocate should take full responsibility. Treat a player, a wall, and a scripted vehicle that will not yield as taking no avoidance share; if one agent must give way in a narrow passage, bias its constraint rather than relying on a symmetrical solve. Keep the default reciprocal split for ordinary NPC–NPC pairs.

Practical details matter more than the LP:

- Use a small safety margin and a time horizon comparable to the time needed to stop or sidestep, not a huge horizon that makes agents overly timid.
- Keep a consistent passage side in a head-on case (a gentle right-hand preference works) to break symmetric deadlocks, but do not make it a hard rule.
- When a bottleneck cannot carry both directions, prefer a lightweight portal admission queue over increasing repulsion. Repulsion eventually turns into a local minimum; a queue gives a guaranteed turn and preserves throughput.
- Keep local avoidance deterministic under a fixed tick: order neighbors by stable IDs and use a fixed constraint order, or simulations will diverge run to run.
- ORCA chooses velocities, not collision-free positions. Finite time steps, speed changes, and crowded unsolvable configurations still permit overlap. If the simulation requires a bound on overlap, add a final swept-circle or contact-resolution pass and report the residual penetration. Do not assume ORCA by itself guarantees non-penetration.

This local layer directly covers passing, overtaking, counterflow, and sidestepping. Global congestion handling should not override it with individual agent-to-agent path changes; those produce oscillation and make the crowd look less coordinated, not more.

### Leaving the corridor and getting unstuck

The local avoidance result and the global route can disagree when an agent is pushed off its corridor or cannot make progress. Detect this explicitly:

- If the agent's position leaves the current corridor by more than a margin, request a route from its current cell.
- If its actual speed stays below a threshold for a short interval, first try a temporary lateral escape or yield; only then replan. A first-response replan for every slow pedestrian will cause more traffic than it cures.
- If the goal is occupied or unreachable, fall back to an approach slot, a different goal region, or a wait state. Do not keep pushing toward a failed single point.

## 4. Dynamic map features are a separate event layer

People are numerous, local, and change on a fast timescale. Doors, lifts, and scripted obstructions are few, topological, and lasting. Implementing both through one mechanism means either deleting graph edges for pedestrians (wrong and unstable) or colliding every door with every agent every tick (unnecessary).

For a door or lift, toggle the relevant portal's state and increment a route-policy version. Do not rebuild the navmesh. Check whether active corridors still use that portal, and replan only those agents. Part 29's dynamic connectivity is useful for quickly asking whether the remaining open portals still connect two regions after toggles. Its shipped dynamic graphs are undirected, so one-way links need directed reachability support; do not accidentally make a one-way passage bidirectional just to use the structure. Exact all-pairs dynamic shortest paths need an O(n²) distance table and may rebuild every row with Dijkstra after an update, so they are appropriate only for a small room/door macro-graph, not the full navmesh.

Temporary props and obstacles need less machinery. Query the static and dynamic obstacle indexes, then decide:

- Small or short-lived: add it to local avoidance as an obstacle and keep the global route.
- Covering a portal or persisting long enough to affect planning: mark that portal blocked or add a planner cost.
- Merely crowded: add a bounded, smoothed cost to the affected portal/crowd region. The agent still exists and the corridor is still open. Keep the extra cost non-negative so geometric A* heuristics remain admissible, and refresh the crowd-cost layer on a much slower cycle than the simulation tick.

A time-dependent door or periodic obstacle is a good reason for a small time-dependent portal graph, and a Part 6 timer queue can schedule door transitions. Part 33's `HistoricalRTree` or trajectory index is useful for replaying and debugging moving hazards. Part 31's kinetic structures are more appropriate for known moving platforms and scheduled obstacles than for all pedestrian pairs: pairwise certificate failures grow quickly, while a fixed-tick spatial index is simple and predictable. If a "crowd" is mostly hundreds of independently moving people, the faster design is a fixed-step broad phase plus local avoidance.

## 5. Replanning policy

A navigation system needs explicit invalidation rules. Replan when any of these occurs:

- The goal changes (including a goal region becoming invalid).
- A portal on the agent's current route becomes blocked.
- The agent has left its corridor by more than the allowed margin.
- The agent has been stuck through the yield/escape fallback.
- A policy-versioned cost change makes the remaining route meaningfully worse than its alternatives.

Do not replan on every local avoidance step. Do not replan all agents on the same tick. Stagger requests with a due-time queue and a per-tick search budget, and round-robin agents so one group cannot starve the others. Use a threshold and hysteresis for congestion rerouting: an agent should not flip between two equal-cost corridors every time a person moves. Cache per-agent corridor data, and mark it stale by version rather than recomputing every path on every map-state change.

A small deterministic schedule is enough in most games:

```text
each fixed tick:
  rebuild/refresh the spatial index of agents
  for each agent within the local-avoidance budget:
      follow current corridor toward a lookahead waypoint
      gather nearby agents and wall constraints
      select a safe preferred velocity (ORCA/RVO)
      integrate and resolve direct contacts if required
  process due replan requests up to the search budget
  refresh crowd costs and flow fields only on their slower cycle
```

## 6. Which structure to use where

| Part | Structure or API | Role in this design |
|---|---|---|
| [3](../api/03-graphs.md) | `CSR`, `aStar`, `dijkstra`, components, bridges/articulation points | Static portal graph, A* corridors, reverse-Dijkstra flow fields, reachability and chokepoint preprocessing |
| [6](../api/06-heaps.md) | `IndexedBinaryHeap`, lazy `BinaryHeap`; timer queues | Per-search open set; flow-field Dijkstra; staggered replanning and door events |
| [8](../api/08-hash-tables.md) | hash maps and sets | Reservation tables for the small strict-collision-planning path; policy/version keyed caches |
| [15](../api/15-multidimensional-spatial.md) | `SpatialHash`, `KdTree` | Per-tick neighbor queries for uniform crowds and sparse alternatives |
| [16](../api/16-pslg.md) | `PlanarGraph`, `buildTrapezoidalMap` | Navmesh topology, portal adjacency, point location, clearance geometry |
| [18](../api/18-quadtrees-octrees.md) | quadtree variants | Multiscale or sparse agent indexing when a spatial hash is a poor fit |
| [20](../api/20-r-trees.md) | `RTree`, `BVH` | Nearby wall, prop, and moving-obstacle bounds; exact checks follow the broad phase |
| [29](../api/29-dynamic-graphs.md) | `DynamicConnectivity` | Reachability checks after doors or temporary passages change state |
| [31](../api/31-kinetic.md) | kinetic sorted structures | Scheduled moving platforms and doors, not per-pair pedestrian collision |
| [33](../api/33-spatiotemporal.md) | `TPRTree`, `TrajectoryIndex`, `HistoricalRTree` | Short-horizon predicted positions, moving hazards, replay and diagnostics |
| [36](../api/36-distance-oracles.md) | landmark and oracle techniques | Landmark tables for ALT lower bounds; coarse distance estimates only, not feasibility checks |

## 7. Scope by scenario

| Scenario | Global layer | Local layer | Notes |
|---|---|---|---|
| One important NPC crossing a large map | A* + ALT + funnel | ORCA against nearby agents and walls | Use an integer-indexed heap and budgeted search |
| A crowd walking to an exit | Reverse-Dijkstra flow field per exit region | ORCA + spatial hash | Spread goals over an area; queue at narrow exits |
| People passing in both directions | Static navmesh + funnel | Reciprocal ORCA; optional right-hand preference | Clearance layers and queueing stop impossible situations |
| A few agents with strict no-collision requirements | Space-time A* with reservations or CBS | Local solver for appearance only | Small groups only; not ambient population |
| A door closes during a route | Portal state + reachability check | Existing local avoidance | Replan only agents whose corridor uses the door |
| Large, continuously occupied world | Cluster/portal hierarchy and/or flow fields | Local avoidance with a bounded neighbor set | Add hierarchy after measuring search cost |

## 8. Suggested implementation order and validation

A pragmatic build order is:

1. Navmesh ingestion, labeled faces, portal adjacency, point location, and corridor extraction.
2. Dense CSR portal graph, A* with funnel extraction, clearance filtering, and a brute-force differential test against Dijkstra on small maps.
3. Flow fields for repeated goals, with a simple validity policy and cache.
4. Spatial hash, ORCA/RVO, wall constraints, and contact handling for pedestrians.
5. Door/portal state changes and staggered replanning with budgets; add dynamic structures only where they pay off.
6. Hierarchical routing and predictive indexes only after the profiler identifies the need.

Correctness checks should include:

- Every walkable point locates to exactly one walkable cell; every portal comes from a shared edge; paths never enter a non-walkable cell.
- A* costs match Dijkstra on the same weighted graph; the A* heuristic never exceeds the true remaining cost; flow fields compute the same values as single-goal Dijkstra.
- An agent's clearance satisfies its radius at every portal it uses; blocked portals never appear in a live route.
- The spatial broad phase returns a superset of all agents whose exact interaction test would find a collision; compare it against all-pairs on small scenes.
- Local avoidance respects speed and wall limits; report residual overlap rather than hiding it, especially under infeasible density.
- A fixed seed and fixed tick produce the same trace, including replan ordering.

Useful benchmark scenes are an open plaza with crossing streams, a head-on corridor at two to four agent diameters in width, a doorway with opposing flow, a slow agent being overtaken, a large agent among small ones, a temporarily blocked portal, and mixed-radius groups. Report success rate, path-length ratio against the static reference, median and tail speed, throughput, overlap, wall penetration, deadlocks, replans per agent-second, neighbors examined per tick, frame time, and memory. These metrics separate a routing regression from an avoidance regression and expose the common failure mode: a technically reachable route that the crowd cannot actually use.
