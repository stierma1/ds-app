/** Address family understood by the packet classifier. */
export type PacketFamily = "ipv4" | "ipv6";

/**
 * Classification engine selected by {@link Classifier}. Every engine implements the same
 * highest-priority-match semantics and is differential-tested against a linear scan; the choice
 * only changes lookup, update, and build costs.
 */
export type PacketStructure =
  | "hierarchical-trie"
  | "set-pruning-trie"
  | "grid-of-tries"
  | "tuple-space"
  | "hicuts"
  | "hypercuts"
  | "bit-vector";

/** Default engine when `Classifier` is constructed without a `structure` option. */
export const DEFAULT_PACKET_STRUCTURE: PacketStructure = "tuple-space";

/** Inclusive source or destination port specification. */
export type PortSpec = number | readonly [number, number] | "*";

/** Protocol specification: an 8-bit protocol number or `"*"` for every protocol. */
export type ProtocolSpec = number | "*";

/**
 * A rule supplied to `Classifier.addRule`. Source and destination use CIDR text or `"*"`; ports
 * accept a single port, a closed `[lo, hi]` range, or `"*"`; protocol accepts `0..255` or `"*"`.
 */
export interface RuleInput<V = string> {
  /** Stable rule identifier. When omitted the classifier generates a unique id. */
  id?: string;
  /** Higher priority wins. Equal priorities are broken by insertion order (earlier wins). */
  priority: number;
  /** Source CIDR prefix, for example `"10.0.0.0/8"` or `"2001:db8::/32"`, or `"*"`. */
  src: string;
  /** Destination CIDR prefix, or `"*"`. */
  dst: string;
  /** Source port spec; defaults to `"*"`. */
  sport?: PortSpec;
  /** Destination port spec; defaults to `"*"`. */
  dport?: PortSpec;
  /** Protocol number `0..255` or `"*"`; defaults to `"*"`. */
  proto?: ProtocolSpec;
  /** Opaque value returned when this rule wins classification. */
  action: V;
}

/** One stored rule in canonical form. */
export interface RuleEntry<V = string> {
  /** Stable rule identifier. */
  readonly id: string;
  /** Higher priority wins. */
  readonly priority: number;
  /** Canonical source CIDR prefix. */
  readonly src: string;
  /** Canonical destination CIDR prefix. */
  readonly dst: string;
  /** Normalized inclusive source port range. */
  readonly sport: readonly [number, number];
  /** Normalized inclusive destination port range. */
  readonly dport: readonly [number, number];
  /** Normalized protocol number, or `"*"` for the wildcard range `0..255`. */
  readonly proto: number | "*";
  /** Opaque value returned when this rule wins. */
  readonly action: V;
}

/** A packet header to classify. */
export interface Packet {
  /** Packet source address in textual form. */
  src: string;
  /** Packet destination address in textual form. */
  dst: string;
  /** Source port, `0..65535`. */
  sport: number;
  /** Destination port, `0..65535`. */
  dport: number;
  /** Protocol number, `0..255`. */
  proto: number;
}

/** Construction options shared by `Classifier` and its engines. */
export interface ClassifierOptions {
  /** Address family; defaults to `"ipv4"`. */
  family?: PacketFamily;
  /** Classification engine; defaults to `"tuple-space"`. */
  structure?: PacketStructure;
  /** Maximum rules stored in a decision-tree leaf before it is scanned linearly. Defaults to 8. */
  binth?: number;
  /** Maximum decision-tree depth. Defaults to 16. */
  maxDepth?: number;
  /** Maximum cuts per chosen dimension in HiCuts/HyperCuts. Defaults to 6. */
  maxCuts?: number;
  /** Maximum children of a HyperCuts decision node. Defaults to 16. */
  maxChildren?: number;
  /** Space-factor heuristic weight for decision-tree cuts. Defaults to 4. */
  spfac?: number;
}

/** Options accepted by `Classifier.deserialize`; may override the serialized structure. */
export interface ClassifierDeserializeOptions extends ClassifierOptions {}

/** One prefix of a dyadic range decomposition: `start` is aligned to `width - length`. */
export interface Prefix {
  readonly start: bigint;
  readonly length: number;
}

/**
 * A compiled rule: the public entry plus field intervals and per-field prefix decompositions.
 * Internal to the engines; never returned from public container methods.
 */
export interface CompiledRule<V = string> {
  readonly entry: RuleEntry<V>;
  readonly seq: number;
  /** Closed intervals for `[src, dst, sport, dport, proto]`, as bigints. */
  readonly lo: readonly bigint[];
  readonly hi: readonly bigint[];
  /** Disjoint dyadic prefix decomposition of each field interval. */
  readonly prefixes: ReadonlyArray<readonly Prefix[]>;
}

/** A parsed packet in the form the engines consume. */
export interface NormalizedPacket {
  readonly coords: readonly bigint[];
}
