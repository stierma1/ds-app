export {
  assertRoutingStructure,
  RoutingTable,
  RoutingTable as IpRouter,
  RoutingTable as IpRoutingSolver,
} from "./routing-table.ts";
export { BinaryTrieEngine } from "./binary-trie.ts";
export { HashPrefixLengthsEngine } from "./hash-lengths.ts";
export { LcTrieEngine } from "./lc-trie.ts";
export { LuleaEngine } from "./lulea.ts";
export { MultibitEngine } from "./multibit.ts";
export { PatriciaEngine } from "./patricia.ts";
export {
  addressToBits,
  assertIpFamily,
  bitAt,
  extractBits,
  formatAddress,
  formatCidr,
  IPV4_BITS,
  IPV6_BITS,
  longerRoute,
  maskAddress,
  parseAddress,
  parseCidr,
  prefixToBits,
  widthForFamily,
} from "./address.ts";
export type { ParsedPrefix } from "./address.ts";
export {
  DEFAULT_STRUCTURE,
} from "./types.ts";
export type {
  IpFamily,
  RebuildableRoutingEngine,
  RouteEntry,
  RoutingEngine,
  RoutingStructure,
  RoutingTableDeserializeOptions,
  RoutingTableOptions,
} from "./types.ts";
