import { BinaryHeap } from "../../heaps/index.ts";
import type { GraphView } from "./network.ts";
import type { ContractionHierarchyStats } from "./types.ts";

/** One arc in the contraction hierarchy (base arc or shortcut). */
export interface CHArc {
  readonly from: number;
  readonly to: number;
  readonly weight: number;
  /** Original network edge index for base arcs; `-1` for shortcuts. */
  readonly origEdge: number;
  /** First half of a shortcut (arc from `from` to `via`); `-1` for base arcs. */
  readonly first: number;
  /** Second half of a shortcut (arc from `via` to `to`); `-1` for base arcs. */
  readonly second: number;
  readonly base: boolean;
}

/** One upward adjacency entry in the contraction hierarchy. */
export interface CHUpEntry {
  readonly vertex: number;
  readonly weight: number;
  readonly arc: number;
}

interface PendingShortcut {
  readonly from: number;
  readonly to: number;
  readonly weight: number;
  readonly first: number;
  readonly second: number;
}

interface ActiveEdge {
  readonly arc: number;
  readonly vertex: number;
  readonly weight: number;
}

interface WitnessEntry {
  readonly vertex: number;
  readonly distance: number;
}

interface PriorityEntry {
  readonly vertex: number;
  readonly edgeDifference: number;
  readonly contractedNeighbors: number;
  readonly version: number;
}

const EPS = 1e-12;

function nowMs(): number {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

/**
 * Contraction hierarchy over a {@link GraphView} (Part 3 CSR-based network or edge-expanded
 * line graph). Preprocessing contracts vertices in importance order, adding witness-verified
 * shortcuts. Queries climb ranks bidirectionally and unpack shortcuts recursively.
 */
export class ContractionHierarchy {
  readonly view: GraphView;
  readonly rank: Int32Array;
  readonly arcs: readonly CHArc[];
  readonly upOut: readonly (readonly CHUpEntry[])[];
  readonly upBack: readonly (readonly CHUpEntry[])[];
  readonly stats: ContractionHierarchyStats;

  constructor(view: GraphView) {
    const started = nowMs();
    const n = view.n;
    const arcs: CHArc[] = [];
    const outArcs: number[][] = Array.from({ length: n }, () => []);
    const inArcs: number[][] = Array.from({ length: n }, () => []);
    for (let from = 0; from < n; from++) {
      for (let slot = view.outOffsets[from]; slot < view.outOffsets[from + 1]; slot++) {
        const arc: CHArc = {
          from,
          to: view.outTargets[slot],
          weight: view.outWeights[slot],
          origEdge: view.outOrigEdge[slot],
          first: -1,
          second: -1,
          base: true,
        };
        const id = arcs.length;
        arcs.push(arc);
        outArcs[from].push(id);
        inArcs[arc.to].push(id);
      }
    }
    const baseArcCount = arcs.length;
    const contracted = new Uint8Array(n);
    const rank = new Int32Array(n);
    rank.fill(-1);
    const contractedNeighbors = new Int32Array(n);
    const versions = new Int32Array(n);
    const dist = new Float64Array(n);
    const stamp = new Int32Array(n);
    let witnessStamp = 0;

    const activeIn = (v: number): ActiveEdge[] => {
      const result: ActiveEdge[] = [];
      for (const arcId of inArcs[v]) {
        const arc = arcs[arcId];
        if (contracted[arc.from] || arc.from === v) {
          continue;
        }
        result.push({ arc: arcId, vertex: arc.from, weight: arc.weight });
      }
      return result;
    };
    const activeOut = (v: number): ActiveEdge[] => {
      const result: ActiveEdge[] = [];
      for (const arcId of outArcs[v]) {
        const arc = arcs[arcId];
        if (contracted[arc.to] || arc.to === v) {
          continue;
        }
        result.push({ arc: arcId, vertex: arc.to, weight: arc.weight });
      }
      return result;
    };

    const witnessSearch = (
      source: number,
      blocked: number,
      maxCost: number,
    ): number => {
      witnessStamp++;
      const id = witnessStamp;
      const heap = new BinaryHeap<WitnessEntry>((a, b) =>
        a.distance !== b.distance ? a.distance - b.distance : a.vertex - b.vertex
      );
      stamp[source] = id;
      dist[source] = 0;
      heap.push({ vertex: source, distance: 0 });
      while (!heap.isEmpty()) {
        const current = heap.pop() as WitnessEntry;
        if (stamp[current.vertex] !== id || current.distance !== dist[current.vertex]) {
          continue;
        }
        if (current.distance > maxCost + EPS) {
          break;
        }
        for (const arcId of outArcs[current.vertex]) {
          const arc = arcs[arcId];
          if (
            arc.to === blocked ||
            arc.to === current.vertex ||
            contracted[arc.to]
          ) {
            continue;
          }
          const nextDistance = current.distance + arc.weight;
          if (nextDistance > maxCost + EPS) {
            continue;
          }
          if (stamp[arc.to] !== id || nextDistance < dist[arc.to]) {
            stamp[arc.to] = id;
            dist[arc.to] = nextDistance;
            heap.push({ vertex: arc.to, distance: nextDistance });
          }
        }
      }
      return id;
    };

    const collectShortcuts = (v: number): PendingShortcut[] => {
      const incoming = activeIn(v);
      const outgoing = activeOut(v);
      if (incoming.length === 0 || outgoing.length === 0) {
        return [];
      }
      let maxOutgoing = 0;
      for (const edge of outgoing) {
        if (edge.weight > maxOutgoing) {
          maxOutgoing = edge.weight;
        }
      }
      const pending = new Map<string, PendingShortcut>();
      for (const incomingEdge of incoming) {
        const maxCost = incomingEdge.weight + maxOutgoing;
        const searchId = witnessSearch(incomingEdge.vertex, v, maxCost);
        for (const outgoingEdge of outgoing) {
          if (outgoingEdge.vertex === incomingEdge.vertex) {
            continue;
          }
          const candidate = incomingEdge.weight + outgoingEdge.weight;
          const witnessed = stamp[outgoingEdge.vertex] === searchId
            ? dist[outgoingEdge.vertex]
            : Number.POSITIVE_INFINITY;
          if (witnessed <= candidate + EPS) {
            continue;
          }
          const key = `${incomingEdge.vertex},${outgoingEdge.vertex}`;
          const existing = pending.get(key);
          if (
            existing === undefined ||
            candidate < existing.weight ||
            (candidate === existing.weight &&
              (incomingEdge.arc < existing.first ||
                (incomingEdge.arc === existing.first && outgoingEdge.arc < existing.second)))
          ) {
            pending.set(key, {
              from: incomingEdge.vertex,
              to: outgoingEdge.vertex,
              weight: candidate,
              first: incomingEdge.arc,
              second: outgoingEdge.arc,
            });
          }
        }
      }
      return [...pending.values()].sort((a, b) =>
        a.from !== b.from ? a.from - b.from : a.to - b.to
      );
    };

    const contractVertex = (v: number): number => {
      const shortcuts = collectShortcuts(v);
      for (const shortcut of shortcuts) {
        const arc: CHArc = {
          from: shortcut.from,
          to: shortcut.to,
          weight: shortcut.weight,
          origEdge: -1,
          first: shortcut.first,
          second: shortcut.second,
          base: false,
        };
        const id = arcs.length;
        arcs.push(arc);
        outArcs[shortcut.from].push(id);
        inArcs[shortcut.to].push(id);
      }
      contracted[v] = 1;
      rank[v] = contractedCount;
      contractedCount++;
      return shortcuts.length;
    };

    const priorityFor = (v: number): { edgeDifference: number; contractedNeighbors: number } => {
      const shortcuts = collectShortcuts(v).length;
      const degree = activeIn(v).length + activeOut(v).length;
      return {
        edgeDifference: shortcuts - degree,
        contractedNeighbors: contractedNeighbors[v],
      };
    };

    let contractedCount = 0;
    const priorityQueue = new BinaryHeap<PriorityEntry>((a, b) => {
      const scoreA = a.edgeDifference + a.contractedNeighbors;
      const scoreB = b.edgeDifference + b.contractedNeighbors;
      if (scoreA !== scoreB) {
        return scoreA - scoreB;
      }
      if (a.edgeDifference !== b.edgeDifference) {
        return a.edgeDifference - b.edgeDifference;
      }
      if (a.contractedNeighbors !== b.contractedNeighbors) {
        return a.contractedNeighbors - b.contractedNeighbors;
      }
      return a.vertex - b.vertex;
    });
    const enqueue = (v: number): void => {
      if (contracted[v]) {
        return;
      }
      versions[v]++;
      const priority = priorityFor(v);
      priorityQueue.push({
        vertex: v,
        edgeDifference: priority.edgeDifference,
        contractedNeighbors: priority.contractedNeighbors,
        version: versions[v],
      });
    };
    for (let v = 0; v < n; v++) {
      enqueue(v);
    }
    while (contractedCount < n) {
      const entry = priorityQueue.pop();
      if (entry === undefined) {
        break;
      }
      if (contracted[entry.vertex] || entry.version !== versions[entry.vertex]) {
        continue;
      }
      const v = entry.vertex;
      const incoming = activeIn(v);
      const outgoing = activeOut(v);
      contractVertex(v);
      const affected = new Set<number>();
      for (const edge of incoming) {
        if (!contracted[edge.vertex]) {
          contractedNeighbors[edge.vertex]++;
          affected.add(edge.vertex);
        }
      }
      for (const edge of outgoing) {
        if (!contracted[edge.vertex]) {
          contractedNeighbors[edge.vertex]++;
          affected.add(edge.vertex);
        }
      }
      for (const neighbor of affected) {
        enqueue(neighbor);
      }
    }

    const upOut: CHUpEntry[][] = Array.from({ length: n }, () => []);
    const upBack: CHUpEntry[][] = Array.from({ length: n }, () => []);
    for (let arcId = 0; arcId < arcs.length; arcId++) {
      const arc = arcs[arcId];
      const fromRank = rank[arc.from];
      const toRank = rank[arc.to];
      if (fromRank === toRank) {
        continue;
      }
      if (fromRank < toRank) {
        upOut[arc.from].push({ vertex: arc.to, weight: arc.weight, arc: arcId });
      } else {
        upBack[arc.to].push({ vertex: arc.from, weight: arc.weight, arc: arcId });
      }
    }
    for (let v = 0; v < n; v++) {
      upOut[v].sort((a, b) => a.vertex - b.vertex || a.arc - b.arc);
      upBack[v].sort((a, b) => a.vertex - b.vertex || a.arc - b.arc);
    }
    this.view = view;
    this.rank = rank;
    this.arcs = arcs;
    this.upOut = upOut;
    this.upBack = upBack;
    this.stats = {
      vertices: n,
      baseArcs: baseArcCount,
      shortcuts: arcs.length - baseArcCount,
      preprocessingMs: nowMs() - started,
    };
  }

  /** O(shortcut depth): expands a CH arc into its base-arc ids in travel order. */
  unpack(arcId: number): number[] {
    const base: number[] = [];
    const stack: number[] = [arcId];
    let shortcuts = 0;
    while (stack.length > 0) {
      const current = stack.pop() as number;
      const arc = this.arcs[current];
      if (arc.base) {
        base.push(current);
      } else {
        shortcuts++;
        stack.push(arc.second, arc.first);
      }
    }
    // Track expansions through a hidden property consumed by query stats.
    this.lastUnpackedShortcuts = shortcuts;
    return base;
  }

  /** Scratch value from the most recent {@link unpack} call. */
  lastUnpackedShortcuts = 0;

  /** O(V + E): validates ranks, both adjacencies, and shortcut endpoints. */
  validate(): true | string {
    if (this.rank.length !== this.view.n) {
      return "rank length mismatch";
    }
    const seen = new Uint8Array(this.view.n);
    for (let v = 0; v < this.view.n; v++) {
      const r = this.rank[v];
      if (!Number.isInteger(r) || r < 0 || r >= this.view.n) {
        return `vertex ${v} has an invalid rank`;
      }
      if (seen[r]) {
        return `duplicate rank ${r}`;
      }
      seen[r] = 1;
    }
    for (const arc of this.arcs) {
      if (
        arc.from < 0 ||
        arc.from >= this.view.n ||
        arc.to < 0 ||
        arc.to >= this.view.n
      ) {
        return "arc endpoint out of range";
      }
      if (!Number.isFinite(arc.weight) || arc.weight < 0) {
        return "arc has invalid weight";
      }
      if (arc.base) {
        if (arc.origEdge < 0 || !Number.isInteger(arc.origEdge)) {
          return "base arc has invalid original edge";
        }
      } else if (
        arc.first < 0 ||
        arc.second < 0 ||
        arc.first >= this.arcs.length ||
        arc.second >= this.arcs.length ||
        this.arcs[arc.first].from !== arc.from ||
        this.arcs[arc.second].to !== arc.to ||
        this.arcs[arc.first].to !== this.arcs[arc.second].from
      ) {
        return "shortcut arc is inconsistent";
      }
    }
    for (let v = 0; v < this.view.n; v++) {
      for (const entry of this.upOut[v]) {
        if (entry.arc < 0 || entry.arc >= this.arcs.length) {
          return "upOut arc out of range";
        }
        const arc = this.arcs[entry.arc];
        if (
          arc.from !== v ||
          arc.to !== entry.vertex ||
          this.rank[arc.from] >= this.rank[arc.to]
        ) {
          return "upOut entry is not upward";
        }
      }
      for (const entry of this.upBack[v]) {
        if (entry.arc < 0 || entry.arc >= this.arcs.length) {
          return "upBack arc out of range";
        }
        const arc = this.arcs[entry.arc];
        if (
          arc.to !== v ||
          arc.from !== entry.vertex ||
          this.rank[arc.from] <= this.rank[arc.to]
        ) {
          return "upBack entry is not downward";
        }
      }
    }
    return true;
  }
}
