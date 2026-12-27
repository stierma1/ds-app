import { greatCircleDistance, normalizePoint } from "./geometry.ts";
import type {
  EdgeId,
  NodeId,
  OsmImportOptions,
  RoadEdgeInput,
  RoadNodeInput,
  TurnRestrictionInput,
} from "./types.ts";

interface RawNode {
  readonly id: NodeId;
  readonly lon: number;
  readonly lat: number;
}

interface RawWay {
  readonly id: NodeId;
  readonly refs: NodeId[];
  readonly tags: Record<string, string>;
}

interface RawMember {
  readonly type: string;
  readonly ref: NodeId;
  readonly role: string;
}

interface RawRelation {
  readonly id: NodeId;
  readonly members: RawMember[];
  readonly tags: Record<string, string>;
}

interface OsmData {
  readonly nodes: RawNode[];
  readonly ways: RawWay[];
  readonly relations: RawRelation[];
}

interface ParsedOsm {
  nodes: RawNode[];
  ways: RawWay[];
  relations: RawRelation[];
}

function parseId(text: string, name: string): NodeId {
  if (text.length === 0) {
    throw new TypeError(`${name} must not be empty`);
  }
  if (/^-?\d+$/.test(text)) {
    const numeric = Number(text);
    if (Number.isSafeInteger(numeric)) {
      return numeric;
    }
  }
  return text;
}

function parseAttributes(text: string): Record<string, string> {
  const attributes: Record<string, string> = {};
  const pattern = /([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    attributes[match[1]] = match[2] ?? match[3] ?? "";
  }
  return attributes;
}

function parseNumber(text: string | undefined, name: string): number {
  if (text === undefined || text.length === 0) {
    throw new TypeError(`${name} is required`);
  }
  const value = Number(text);
  if (!Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function parseOsmXml(xml: string): ParsedOsm {
  const nodes: RawNode[] = [];
  const ways: RawWay[] = [];
  const relations: RawRelation[] = [];
  let currentNode: RawNode | null = null;
  let currentWay: RawWay | null = null;
  let currentRelation: RawRelation | null = null;
  const tagPattern = /<(\/?)([A-Za-z_][A-Za-z0-9_:.-]*)([^>]*?)(\/?)>/g;
  let match: RegExpExecArray | null;
  while ((match = tagPattern.exec(xml)) !== null) {
    const closing = match[1] === "/";
    const name = match[2];
    const rawAttributes = match[3] ?? "";
    const selfClosing = match[4] === "/";
    if (closing) {
      if (name === "node") {
        currentNode = null;
      } else if (name === "way") {
        currentWay = null;
      } else if (name === "relation") {
        currentRelation = null;
      }
      continue;
    }
    const attributes = parseAttributes(rawAttributes);
    if (name === "node") {
      const id = parseId(attributes.id ?? "", "node.id");
      const node: RawNode = {
        id,
        lon: parseNumber(attributes.lon, `node ${String(id)} longitude`),
        lat: parseNumber(attributes.lat, `node ${String(id)} latitude`),
      };
      nodes.push(node);
      currentNode = selfClosing ? null : node;
    } else if (name === "way") {
      const id = parseId(attributes.id ?? "", "way.id");
      const way: RawWay = { id, refs: [], tags: {} };
      ways.push(way);
      currentWay = selfClosing ? null : way;
    } else if (name === "relation") {
      const id = parseId(attributes.id ?? "", "relation.id");
      const relation: RawRelation = { id, members: [], tags: {} };
      relations.push(relation);
      currentRelation = selfClosing ? null : relation;
    } else if (name === "tag") {
      const key = attributes.k;
      const value = attributes.v;
      if (key !== undefined && value !== undefined) {
        if (currentNode !== null) {
          // Node tags are not needed for routing; ignored.
        } else if (currentWay !== null) {
          currentWay.tags[key] = value;
        } else if (currentRelation !== null) {
          currentRelation.tags[key] = value;
        }
      }
    } else if (name === "nd") {
      if (currentWay !== null) {
        currentWay.refs.push(parseId(attributes.ref ?? "", "way.nd.ref"));
      }
    } else if (name === "member") {
      if (currentRelation !== null) {
        currentRelation.members.push({
          type: attributes.type ?? "",
          ref: parseId(attributes.ref ?? "", "relation.member.ref"),
          role: attributes.role ?? "",
        });
      }
    }
  }
  return { nodes, ways, relations };
}

function readTags(value: unknown): Record<string, string> {
  if (value === undefined) {
    return {};
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("way tags must be an object");
  }
  const tags: Record<string, string> = {};
  for (const [key, raw] of Object.entries(value as Record<string, unknown>)) {
    if (raw === undefined || raw === null) {
      continue;
    }
    tags[key] = String(raw);
  }
  return tags;
}

function normalizeOsmObject(input: object): ParsedOsm {
  const record = input as Record<string, unknown>;
  const rawNodes = Array.isArray(record.nodes) ? record.nodes : [];
  const rawWays = Array.isArray(record.ways) ? record.ways : [];
  const rawRelations = Array.isArray(record.relations) ? record.relations : [];
  const nodes: RawNode[] = [];
  for (let index = 0; index < rawNodes.length; index++) {
    const item = rawNodes[index];
    if (item === null || typeof item !== "object" || Array.isArray(item)) {
      throw new TypeError(`nodes[${index}] must be an object`);
    }
    const node = item as Record<string, unknown>;
    let id: NodeId;
    if (typeof node.id === "number" || typeof node.id === "string") {
      id = node.id;
    } else {
      throw new TypeError(`nodes[${index}].id must be a string or number`);
    }
    let lon: number;
    let lat: number;
    if (node.point !== undefined) {
      const point = normalizePoint(node.point, `nodes[${index}].point`);
      lon = point[0];
      lat = point[1];
    } else {
      lon = Number(node.lon);
      lat = Number(node.lat);
    }
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) {
      throw new TypeError(`nodes[${index}] must have finite coordinates`);
    }
    nodes.push({ id, lon, lat });
  }
  const ways: RawWay[] = [];
  for (let index = 0; index < rawWays.length; index++) {
    const item = rawWays[index];
    if (item === null || typeof item !== "object" || Array.isArray(item)) {
      throw new TypeError(`ways[${index}] must be an object`);
    }
    const way = item as Record<string, unknown>;
    const id = way.id === undefined ? index : (way.id as NodeId);
    const refsRaw = way.nodes ?? way.refs ?? [];
    if (!Array.isArray(refsRaw)) {
      throw new TypeError(`ways[${index}].nodes must be an array`);
    }
    const refs = refsRaw.map((ref, refIndex) => {
      if (typeof ref === "string" || typeof ref === "number") {
        return ref;
      }
      throw new TypeError(`ways[${index}].nodes[${refIndex}] must be a node id`);
    });
    ways.push({ id, refs, tags: readTags(way.tags) });
  }
  const relations: RawRelation[] = [];
  for (let index = 0; index < rawRelations.length; index++) {
    const item = rawRelations[index];
    if (item === null || typeof item !== "object" || Array.isArray(item)) {
      throw new TypeError(`relations[${index}] must be an object`);
    }
    const relation = item as Record<string, unknown>;
    const membersRaw = Array.isArray(relation.members) ? relation.members : [];
    const members: RawMember[] = [];
    for (let memberIndex = 0; memberIndex < membersRaw.length; memberIndex++) {
      const raw = membersRaw[memberIndex];
      if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
        throw new TypeError(`relations[${index}].members[${memberIndex}] must be an object`);
      }
      const member = raw as Record<string, unknown>;
      const ref = member.ref;
      if (typeof ref !== "string" && typeof ref !== "number") {
        throw new TypeError(`relations[${index}].members[${memberIndex}].ref must be a node id`);
      }
      members.push({
        type: String(member.type ?? ""),
        ref,
        role: String(member.role ?? ""),
      });
    }
    relations.push({
      id: wayIdRelation(index),
      members,
      tags: readTags(relation.tags),
    });
  }
  return { nodes, ways, relations };
}

function wayIdRelation(index: number): NodeId {
  return index;
}

function parseSpeed(tags: Record<string, string>, fallback: number): number {
  const raw = tags.maxspeed;
  if (raw !== undefined) {
    const match = /-?\d+(?:\.\d+)?/.exec(raw);
    if (match !== null) {
      const value = Number(match[0]);
      if (Number.isFinite(value) && value > 0) {
        return value;
      }
    }
  }
  return fallback;
}

function readOneWay(tags: Record<string, string>, fallback: boolean): -1 | 0 | 1 {
  const value = tags.oneway?.toLowerCase();
  if (value === "yes" || value === "true" || value === "1") {
    return 1;
  }
  if (value === "-1" || value === "reverse") {
    return -1;
  }
  if (value === "no" || value === "false" || value === "0") {
    return 0;
  }
  return fallback ? 1 : 0;
}

/** Converts OSM XML/object input to constructor inputs for {@link Router}. */
export function osmToNetworkInput(
  input: string | object,
  options: OsmImportOptions = {},
): {
  readonly nodes: RoadNodeInput[];
  readonly edges: RoadEdgeInput[];
  readonly turnRestrictions: TurnRestrictionInput[];
} {
  if (input === null || (typeof input !== "string" && typeof input !== "object")) {
    throw new TypeError("OSM input must be an XML string or object");
  }
  if (typeof input === "string" && !input.includes("<")) {
    throw new TypeError(
      "OSM input must be OSM XML text; read files before passing them to fromOSM",
    );
  }
  // Direct normalized inputs are accepted for convenience.
  if (typeof input === "object" && !Array.isArray(input)) {
    const record = input as Record<string, unknown>;
    if (Array.isArray(record.nodes) && Array.isArray(record.edges)) {
      return {
        nodes: record.nodes as RoadNodeInput[],
        edges: record.edges as RoadEdgeInput[],
        turnRestrictions: Array.isArray(record.turnRestrictions)
          ? record.turnRestrictions as TurnRestrictionInput[]
          : [],
      };
    }
  }
  const defaultSpeedKph = options.defaultSpeedKph ?? 50;
  if (
    typeof defaultSpeedKph !== "number" ||
    !Number.isFinite(defaultSpeedKph) ||
    defaultSpeedKph <= 0
  ) {
    throw new RangeError("defaultSpeedKph must be a positive finite number");
  }
  const defaultOneWay = options.defaultOneWay ?? false;
  if (typeof defaultOneWay !== "boolean") {
    throw new TypeError("defaultOneWay must be a boolean");
  }
  const parsed: ParsedOsm = typeof input === "string"
    ? parseOsmXml(input)
    : normalizeOsmObject(input);
  const nodeMap = new Map<NodeId, RawNode>();
  const nodes: RoadNodeInput[] = [];
  for (const node of parsed.nodes) {
    if (nodeMap.has(node.id)) {
      throw new RangeError(`duplicate OSM node id ${String(node.id)}`);
    }
    nodeMap.set(node.id, node);
    nodes.push({
      id: node.id,
      point: [node.lon, node.lat],
    });
  }
  const edges: RoadEdgeInput[] = [];
  const edgeIdByWay: Map<string, EdgeId> = new Map();
  const wayOutgoingEdges = new Map<string, EdgeId[]>();
  const wayIncomingEdges = new Map<string, EdgeId[]>();
  const keyOfWayNode = (way: NodeId, node: NodeId): string =>
    `${String(way)}:${String(node)}`;
  for (const way of parsed.ways) {
    const speedKph = parseSpeed(way.tags, defaultSpeedKph);
    const speedMps = speedKph / 3.6;
    const direction = readOneWay(way.tags, defaultOneWay);
    for (let index = 0; index + 1 < way.refs.length; index++) {
      const aId = way.refs[index];
      const bId = way.refs[index + 1];
      const a = nodeMap.get(aId);
      const b = nodeMap.get(bId);
      if (a === undefined || b === undefined) {
        continue;
      }
      const length = greatCircleDistance([a.lon, a.lat], [b.lon, b.lat]);
      const travelTime = speedMps > 0 ? length / speedMps : 0;
      const forwardId = `w:${String(way.id)}:${index}`;
      const reverseId = `w:${String(way.id)}:${index}:rev`;
      const name = way.tags.name;
      if (direction >= 0) {
        edges.push({
          id: forwardId,
          from: aId,
          to: bId,
          travelTime,
          ...(name === undefined ? {} : { name }),
        });
        edgeIdByWay.set(keyOfWayNode(way.id, aId), forwardId);
        edgeIdByWay.set(`forward:${keyOfWayNode(way.id, bId)}`, forwardId);
        const incomingKey = `in:${keyOfWayNode(way.id, bId)}`;
        wayIncomingEdges.set(incomingKey, [...(wayIncomingEdges.get(incomingKey) ?? []), forwardId]);
        const outgoingKey = `out:${keyOfWayNode(way.id, aId)}`;
        wayOutgoingEdges.set(outgoingKey, [...(wayOutgoingEdges.get(outgoingKey) ?? []), forwardId]);
      }
      // Keep the reverse edge when the way is two-way or reversed.
      if (direction <= 0) {
        const reverse: RoadEdgeInput = {
          id: reverseId,
          from: bId,
          to: aId,
          travelTime,
          ...(name === undefined ? {} : { name }),
        };
        edges.push(reverse);
        const incomingKey = `in:${keyOfWayNode(way.id, aId)}`;
        wayIncomingEdges.set(incomingKey, [...(wayIncomingEdges.get(incomingKey) ?? []), reverseId]);
        const outgoingKey = `out:${keyOfWayNode(way.id, bId)}`;
        wayOutgoingEdges.set(outgoingKey, [...(wayOutgoingEdges.get(outgoingKey) ?? []), reverseId]);
      }
    }
  }
  const turnRestrictions: TurnRestrictionInput[] = [];
  for (const relation of parsed.relations) {
    const restrictionType = relation.tags.type;
    const restriction = relation.tags.restriction;
    if (
      restrictionType === undefined ||
      !restrictionType.includes("restriction") ||
      restriction === undefined
    ) {
      continue;
    }
    let fromWay: NodeId | undefined;
    let viaNode: NodeId | undefined;
    let toWay: NodeId | undefined;
    for (const member of relation.members) {
      if (member.type === "way" && member.role === "from") {
        fromWay = member.ref;
      } else if (member.type === "node" && member.role === "via") {
        viaNode = member.ref;
      } else if (member.type === "way" && member.role === "to") {
        toWay = member.ref;
      }
    }
    if (fromWay === undefined || viaNode === undefined || toWay === undefined) {
      continue;
    }
    const incoming = wayIncomingEdges.get(`in:${keyOfWayNode(fromWay, viaNode)}`) ??
      (edgeIdByWay.has(`forward:${keyOfWayNode(fromWay, viaNode)}`)
        ? [edgeIdByWay.get(`forward:${keyOfWayNode(fromWay, viaNode)}`) as EdgeId]
        : []);
    const outgoing = wayOutgoingEdges.get(`out:${keyOfWayNode(toWay, viaNode)}`) ?? [];
    for (const fromEdge of incoming) {
      if (restriction.startsWith("only_")) {
        for (const edge of edges) {
          if (edge.id === undefined) {
            continue;
          }
          if (edge.from === viaNode && !outgoing.includes(edge.id)) {
            turnRestrictions.push({
              via: viaNode,
              fromEdge,
              toEdge: edge.id,
              forbidden: true,
            });
          }
        }
      } else {
        for (const toEdge of outgoing) {
          turnRestrictions.push({
            via: viaNode,
            fromEdge,
            toEdge,
            forbidden: true,
          });
        }
      }
    }
  }
  return { nodes, edges, turnRestrictions };
}
