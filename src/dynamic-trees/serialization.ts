import {
  parseSerialized,
  readArray,
  readInteger,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { NodeId } from "./types.ts";

/** Decoded forest payload: live nodes in id order plus oriented `[child, parent]` edges. */
export interface ForestSnapshot<T> {
  nodes: Array<[NodeId, T]>;
  edges: Array<[NodeId, NodeId]>;
}

/** O(n log n): serializes live nodes and the current rooted orientation as `[child, parent]` edges. */
export function serializeForestSnapshot<T>(
  type: string,
  nodes: ReadonlyArray<[NodeId, T]>,
  edges: ReadonlyArray<[NodeId, NodeId]>,
): string {
  const nodePayload: Array<[NodeId, T]> = [];
  for (const [id, value] of nodes) {
    if (value === undefined) {
      throw new TypeError("Cannot serialize an undefined value");
    }
    nodePayload.push([id, value]);
  }
  nodePayload.sort((a, b) => a[0] - b[0]);
  const edgePayload = edges
    .map(([child, parent]): [NodeId, NodeId] => [child, parent])
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return serializeRecord(type, { nodes: nodePayload, edges: edgePayload });
}

/**
 * O(n): parses and validates a serialized forest. Node ids must be distinct non-negative integers,
 * values must not be `undefined`, every edge must name live nodes and give each child at most one
 * parent, and the oriented edges must be acyclic.
 */
export function readForestSnapshot<T>(
  json: unknown,
  type: string,
): ForestSnapshot<T> {
  const record = parseSerialized(json, type);
  const rawNodes = readArray(record, "nodes");
  const nodes: Array<[NodeId, T]> = [];
  const seen = new Set<NodeId>();
  for (let index = 0; index < rawNodes.length; index++) {
    const pair = rawNodes[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`nodes[${index}] must be an [id, value] pair`);
    }
    const id = readInteger({ id: pair[0] }, "id");
    if (id < 0) {
      throw new TypeError(`nodes[${index}][0] must be a non-negative integer`);
    }
    if (seen.has(id)) {
      throw new TypeError(`nodes[${index}] repeats node id ${id}`);
    }
    seen.add(id);
    const value = readValue<T>(pair[1], `nodes[${index}][1]`);
    nodes.push([id, value]);
  }

  const rawEdges = readArray(record, "edges");
  const edges: Array<[NodeId, NodeId]> = [];
  const parents = new Map<NodeId, NodeId>();
  for (let index = 0; index < rawEdges.length; index++) {
    const pair = rawEdges[index];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`edges[${index}] must be a [child, parent] pair`);
    }
    const child = readInteger({ child: pair[0] }, "child");
    const parent = readInteger({ parent: pair[1] }, "parent");
    if (!seen.has(child) || !seen.has(parent)) {
      throw new TypeError(`edges[${index}] names a node that is not live`);
    }
    if (child === parent) {
      throw new TypeError(`edges[${index}] is a self loop`);
    }
    if (parents.has(child)) {
      throw new TypeError(`node ${child} has more than one parent`);
    }
    if (parents.get(parent) === child) {
      throw new TypeError(`edges[${index}] repeats an edge in both directions`);
    }
    parents.set(child, parent);
    edges.push([child, parent]);
  }

  const state = new Map<NodeId, "visiting" | "done">();
  for (const start of seen) {
    const path: NodeId[] = [];
    let current: NodeId | undefined = start;
    while (current !== undefined && !state.has(current)) {
      state.set(current, "visiting");
      path.push(current);
      current = parents.get(current);
    }
    if (current !== undefined && state.get(current) === "visiting") {
      throw new TypeError("serialized forest contains a cycle");
    }
    for (const id of path) {
      state.set(id, "done");
    }
  }

  nodes.sort((a, b) => a[0] - b[0]);
  edges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { nodes, edges };
}
