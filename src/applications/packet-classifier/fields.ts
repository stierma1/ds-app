import { assertDefined } from "../../core/index.ts";
import type {
  CompiledRule,
  NormalizedPacket,
  Packet,
  PacketFamily,
  PortSpec,
  Prefix,
  ProtocolSpec,
  RuleEntry,
  RuleInput,
} from "./types.ts";

export const IPV4_BITS = 32;
export const IPV6_BITS = 128;
export const PORT_BITS = 16;
export const PROTO_BITS = 8;

/** O(1): address width for a family. */
export function widthForFamily(family: PacketFamily): number {
  assertPacketFamily(family);
  return family === "ipv4" ? IPV4_BITS : IPV6_BITS;
}

/** O(1): throws unless `value` is a supported family name. */
export function assertPacketFamily(
  value: unknown,
): asserts value is PacketFamily {
  if (value !== "ipv4" && value !== "ipv6") {
    throw new TypeError('family must be "ipv4" or "ipv6"');
  }
}

/** O(1): field widths in the fixed order `[src, dst, sport, dport, proto]`. */
export function fieldWidths(family: PacketFamily): number[] {
  const address = widthForFamily(family);
  return [address, address, PORT_BITS, PORT_BITS, PROTO_BITS];
}

/**
 * O(W): parses an IPv4 or IPv6 address into an unsigned integer. Mirrors the address contract of
 * the IP router module but stays local so applications do not depend on one another.
 */
export function parseAddress(address: string, family: PacketFamily): bigint {
  assertPacketFamily(family);
  if (typeof address !== "string") {
    throw new TypeError("address must be a string");
  }
  if (address.length === 0) {
    throw new TypeError("address must not be empty");
  }
  return family === "ipv4" ? parseIpv4(address) : parseIpv6(address);
}

function parseIpv4(address: string): bigint {
  if (address.includes(":")) {
    throw new TypeError(`invalid IPv4 address ${JSON.stringify(address)}`);
  }
  const parts = address.split(".");
  if (parts.length !== 4) {
    throw new TypeError(`invalid IPv4 address ${JSON.stringify(address)}`);
  }
  let value = 0n;
  for (const part of parts) {
    if (!/^(0|[1-9][0-9]{0,2})$/.test(part)) {
      throw new TypeError(`invalid IPv4 octet ${JSON.stringify(part)}`);
    }
    const octet = Number(part);
    if (octet > 255) {
      throw new RangeError(`IPv4 octet ${part} is greater than 255`);
    }
    value = (value << 8n) | BigInt(octet);
  }
  return value;
}

function parseIpv6(address: string): bigint {
  if (address.includes("%")) {
    throw new TypeError("IPv6 zone identifiers are not supported");
  }
  const compression = address.indexOf("::");
  if (compression !== -1 && address.indexOf("::", compression + 2) !== -1) {
    throw new TypeError(`invalid IPv6 address ${JSON.stringify(address)}`);
  }
  const leftText = compression === -1 ? address : address.slice(0, compression);
  const rightText = compression === -1 ? "" : address.slice(compression + 2);
  const left = parseIpv6Groups(leftText);
  const right = compression === -1 ? [] : parseIpv6Groups(rightText);
  const groups = compression === -1 ? left : [...left, ...right];
  if (compression === -1) {
    if (groups.length !== 8) {
      throw new TypeError(`invalid IPv6 address ${JSON.stringify(address)}`);
    }
  } else {
    if (groups.length >= 8) {
      throw new TypeError(`invalid IPv6 address ${JSON.stringify(address)}`);
    }
    const missing = 8 - groups.length;
    groups.splice(left.length, 0, ...new Array<string>(missing).fill("0"));
  }
  let value = 0n;
  for (const group of groups) {
    value = (value << 16n) | BigInt(parseInt(group, 16));
  }
  return value;
}

function parseIpv6Groups(text: string): string[] {
  if (text.length === 0) {
    return [];
  }
  const groups = text.split(":");
  if (groups.some((group) => group.length === 0)) {
    throw new TypeError(`invalid IPv6 group in ${JSON.stringify(text)}`);
  }
  const last = groups[groups.length - 1] as string;
  if (last.includes(".")) {
    const ipv4 = parseIpv4(last);
    groups[groups.length - 1] = ((ipv4 >> 16n) & 0xffffn).toString(16);
    groups.push((ipv4 & 0xffffn).toString(16));
  }
  for (const group of groups) {
    if (!/^[0-9a-fA-F]{1,4}$/.test(group)) {
      throw new TypeError(`invalid IPv6 group ${JSON.stringify(group)}`);
    }
  }
  return groups;
}

/** O(W): canonical textual form of an address. */
export function formatAddress(address: bigint, family: PacketFamily): string {
  assertPacketFamily(family);
  return family === "ipv4" ? formatIpv4(address) : formatIpv6(address);
}

function formatIpv4(address: bigint): string {
  return [
    (address >> 24n) & 0xffn,
    (address >> 16n) & 0xffn,
    (address >> 8n) & 0xffn,
    address & 0xffn,
  ].join(".");
}

function formatIpv6(address: bigint): string {
  const groups: number[] = [];
  for (let index = 0; index < 8; index++) {
    groups.push(Number((address >> BigInt(112 - index * 16)) & 0xffffn));
  }
  let bestStart = -1;
  let bestLength = 0;
  let runStart = -1;
  for (let index = 0; index < 8; index++) {
    if ((groups[index] as number) === 0) {
      if (runStart === -1) {
        runStart = index;
      }
      const runLength = index - runStart + 1;
      if (runLength > bestLength) {
        bestStart = runStart;
        bestLength = runLength;
      }
    } else {
      runStart = -1;
    }
  }
  if (bestLength < 2) {
    return groups.map((group) => group.toString(16)).join(":");
  }
  const before = groups
    .slice(0, bestStart)
    .map((group) => group.toString(16))
    .join(":");
  const after = groups
    .slice(bestStart + bestLength)
    .map((group) => group.toString(16))
    .join(":");
  return `${before}::${after}`;
}

/** O(W): clears every host bit below `length`. */
export function maskAddress(
  address: bigint,
  length: number,
  width: number,
): bigint {
  if (length === 0) {
    return 0n;
  }
  if (length >= width) {
    return address;
  }
  return (address >> BigInt(width - length)) << BigInt(width - length);
}

/** O(W): canonical CIDR text for an aligned address and length. */
export function formatCidr(
  address: bigint,
  length: number,
  family: PacketFamily,
): string {
  const width = widthForFamily(family);
  if (!Number.isInteger(length) || length < 0 || length > width) {
    throw new RangeError(`prefix length must be between 0 and ${width}`);
  }
  return `${formatAddress(address, family)}/${length}`;
}

/** Parse canonical CIDR text into a masked address and length. */
export function parseCidr(
  text: string,
  family: PacketFamily,
): { address: bigint; length: number; prefix: string } {
  if (typeof text !== "string") {
    throw new TypeError("prefix must be a string");
  }
  const slash = text.indexOf("/");
  if (slash === -1 || slash !== text.lastIndexOf("/")) {
    throw new TypeError(`invalid CIDR prefix ${JSON.stringify(text)}`);
  }
  const addressText = text.slice(0, slash);
  const lengthText = text.slice(slash + 1);
  if (!/^(0|[1-9][0-9]*)$/.test(lengthText)) {
    throw new TypeError(`invalid prefix length ${JSON.stringify(lengthText)}`);
  }
  const length = Number(lengthText);
  const width = widthForFamily(family);
  if (length < 0 || length > width) {
    throw new RangeError(
      `prefix length ${length} is outside 0..${width}`,
    );
  }
  const parsed = parseAddress(addressText, family);
  const address = maskAddress(parsed, length, width);
  return { address, length, prefix: formatCidr(address, length, family) };
}

/**
 * O(W): decomposes a closed interval into at most `2·W` disjoint aligned dyadic prefixes. This is
 * the range-to-prefix expansion shared by the prefix-based engines.
 */
export function decomposeRange(
  lo: bigint,
  hi: bigint,
  width: number,
): Prefix[] {
  const limit = 1n << BigInt(width);
  if (lo < 0n || hi >= limit || lo > hi) {
    throw new RangeError("range is outside the field width");
  }
  const prefixes: Prefix[] = [];
  let current = lo;
  let remaining = hi - lo + 1n;
  while (remaining > 0n) {
    let block =
      current === 0n ? limit : current & -current;
    while (block > remaining) {
      block >>= 1n;
    }
    const length = width - (block.toString(2).length - 1);
    prefixes.push({ start: current, length });
    current += block;
    remaining -= block;
  }
  return prefixes;
}

/** O(1): extracts bit `index` (MSB-first) from a `width`-bit coordinate. */
export function bitOf(coord: bigint, width: number, index: number): 0 | 1 {
  return Number((coord >> BigInt(width - 1 - index)) & 1n) as 0 | 1;
}

/** O(1): masked key of a packet field for a given prefix length. */
export function packetPrefixKey(
  coord: bigint,
  width: number,
  length: number,
): string {
  if (length === 0) {
    return "";
  }
  return (coord >> BigInt(width - length)).toString(16);
}

/** O(1): masked key of an aligned prefix. */
export function prefixKey(prefix: Prefix, width: number): string {
  if (prefix.length === 0) {
    return "";
  }
  return (prefix.start >> BigInt(width - prefix.length)).toString(16);
}

function parsePortSpec(
  value: PortSpec | undefined,
  name: string,
): [number, number] {
  if (value === undefined || value === "*") {
    return [0, 65535];
  }
  if (typeof value === "number") {
    if (!Number.isInteger(value) || value < 0 || value > 65535) {
      throw new RangeError(`${name} must be an integer between 0 and 65535`);
    }
    return [value, value];
  }
  if (Array.isArray(value) && value.length === 2) {
    const lo = value[0] as unknown;
    const hi = value[1] as unknown;
    if (
      typeof lo !== "number" ||
      typeof hi !== "number" ||
      !Number.isInteger(lo) ||
      !Number.isInteger(hi)
    ) {
      throw new TypeError(`${name} range endpoints must be integers`);
    }
    if (lo < 0 || hi > 65535 || lo > hi) {
      throw new RangeError(
        `${name} range must satisfy 0 <= lo <= hi <= 65535`,
      );
    }
    return [lo, hi];
  }
  throw new TypeError(
    `${name} must be a port number, [lo, hi] pair, or "*"`,
  );
}

function parseProtocol(value: ProtocolSpec | undefined): number | "*" {
  if (value === undefined || value === "*") {
    return "*";
  }
  if (
    typeof value !== "number" ||
    !Number.isInteger(value) ||
    value < 0 ||
    value > 255
  ) {
    throw new RangeError("proto must be an integer between 0 and 255 or \"*\"");
  }
  return value;
}

function parsePrefixField(
  value: string,
  family: PacketFamily,
  name: string,
): { address: bigint; length: number; text: string } {
  if (value === "*") {
    return {
      address: 0n,
      length: 0,
      text: formatCidr(0n, 0, family),
    };
  }
  if (typeof value !== "string") {
    throw new TypeError(`${name} must be a CIDR string or "*"`);
  }
  const parsed = parseCidr(value, family);
  return { address: parsed.address, length: parsed.length, text: parsed.prefix };
}

/**
 * O(total prefix expansion): validates one rule input and compiles it into field intervals,
 * canonical public fields, and disjoint per-field prefix lists.
 */
export function compileRule<V>(
  input: RuleInput<V>,
  family: PacketFamily,
  id: string,
  seq: number,
): CompiledRule<V> {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("rule must be an object");
  }
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError("rule id must be a non-empty string");
  }
  if (typeof input.priority !== "number" || !Number.isFinite(input.priority)) {
    throw new TypeError("rule priority must be a finite number");
  }
  assertDefined(input.action, "action");
  if (typeof input.src !== "string") {
    throw new TypeError('rule src must be a CIDR string or "*"');
  }
  if (typeof input.dst !== "string") {
    throw new TypeError('rule dst must be a CIDR string or "*"');
  }

  const src = parsePrefixField(input.src, family, "src");
  const dst = parsePrefixField(input.dst, family, "dst");
  const sport = parsePortSpec(input.sport, "sport");
  const dport = parsePortSpec(input.dport, "dport");
  const proto = parseProtocol(input.proto);
  const widths = fieldWidths(family);

  const srcHi = src.address +
    ((1n << BigInt((widths[0] as number) - src.length)) - 1n);
  const dstHi = dst.address +
    ((1n << BigInt((widths[1] as number) - dst.length)) - 1n);

  const sportPrefixes = decomposeRange(
    BigInt(sport[0]),
    BigInt(sport[1]),
    PORT_BITS,
  );
  const dportPrefixes = decomposeRange(
    BigInt(dport[0]),
    BigInt(dport[1]),
    PORT_BITS,
  );
  const protoPrefixes: Prefix[] =
    proto === "*"
      ? [{ start: 0n, length: 0 }]
      : [{ start: BigInt(proto), length: PROTO_BITS }];

  const entry: RuleEntry<V> = {
    id,
    priority: input.priority,
    src: src.text,
    dst: dst.text,
    sport: [sport[0], sport[1]],
    dport: [dport[0], dport[1]],
    proto,
    action: input.action,
  };

  const lo: bigint[] = [
    src.address,
    dst.address,
    BigInt(sport[0]),
    BigInt(dport[0]),
    proto === "*" ? 0n : BigInt(proto),
  ];
  const hi: bigint[] = [
    srcHi,
    dstHi,
    BigInt(sport[1]),
    BigInt(dport[1]),
    proto === "*" ? 255n : BigInt(proto),
  ];
  const prefixes: Prefix[][] = [
    [{ start: src.address, length: src.length }],
    [{ start: dst.address, length: dst.length }],
    sportPrefixes,
    dportPrefixes,
    protoPrefixes,
  ];
  return { entry, seq, lo, hi, prefixes };
}

/** O(1): validates and parses a packet into the five bigint coordinates. */
export function normalizePacket(
  packet: Packet,
  family: PacketFamily,
): NormalizedPacket {
  if (packet === null || typeof packet !== "object" || Array.isArray(packet)) {
    throw new TypeError("packet must be an object");
  }
  if (typeof packet.src !== "string" || typeof packet.dst !== "string") {
    throw new TypeError("packet src and dst must be address strings");
  }
  if (
    typeof packet.sport !== "number" ||
    !Number.isInteger(packet.sport) ||
    packet.sport < 0 ||
    packet.sport > 65535
  ) {
    throw new RangeError("packet sport must be an integer in 0..65535");
  }
  if (
    typeof packet.dport !== "number" ||
    !Number.isInteger(packet.dport) ||
    packet.dport < 0 ||
    packet.dport > 65535
  ) {
    throw new RangeError("packet dport must be an integer in 0..65535");
  }
  if (
    typeof packet.proto !== "number" ||
    !Number.isInteger(packet.proto) ||
    packet.proto < 0 ||
    packet.proto > 255
  ) {
    throw new RangeError("packet proto must be an integer in 0..255");
  }
  return {
    coords: [
      parseAddress(packet.src, family),
      parseAddress(packet.dst, family),
      BigInt(packet.sport),
      BigInt(packet.dport),
      BigInt(packet.proto),
    ],
  };
}

/** O(d): true when every field of `packet` lies in the rule's closed intervals. */
export function packetMatchesRule<V>(
  rule: CompiledRule<V>,
  packet: NormalizedPacket,
): boolean {
  for (let field = 0; field < 5; field++) {
    const value = packet.coords[field] as bigint;
    if (value < (rule.lo[field] as bigint) || value > (rule.hi[field] as bigint)) {
      return false;
    }
  }
  return true;
}

/**
 * O(1): true when `candidate` beats `current` under the classifier precedence: higher priority
 * wins, and equal priorities break to the earlier insertion sequence.
 */
export function isBetterRule<V>(
  candidate: CompiledRule<V>,
  current: CompiledRule<V> | undefined,
): boolean {
  if (current === undefined) {
    return true;
  }
  if (candidate.entry.priority !== current.entry.priority) {
    return candidate.entry.priority > current.entry.priority;
  }
  return candidate.seq < current.seq;
}

/** O(1): order used by bit-vector indices and snapshots (best rule first). */
export function compareRulePrecedence<V>(
  left: CompiledRule<V>,
  right: CompiledRule<V>,
): number {
  if (left.entry.priority !== right.entry.priority) {
    return left.entry.priority > right.entry.priority ? -1 : 1;
  }
  return left.seq - right.seq;
}

/** One concrete variant: one dyadic prefix per field plus the rule that owns it. */
export interface RuleVariant<V> {
  readonly rule: CompiledRule<V>;
  readonly prefixes: readonly Prefix[];
}

/**
 * O(variants): enumerates the Cartesian product of a rule's per-field prefix decompositions.
 * Each callback receives an owned array of five prefixes; prefix-based engines consume it
 * immediately, so the array is reused between callbacks.
 */
export function forEachRuleVariant<V>(
  rule: CompiledRule<V>,
  callback: (prefixes: readonly Prefix[]) => void,
): void {
  const chosen: Prefix[] = new Array<Prefix>(5);
  const visit = (field: number): void => {
    if (field === 5) {
      callback(chosen);
      return;
    }
    const list = rule.prefixes[field] as readonly Prefix[];
    for (let index = 0; index < list.length; index++) {
      chosen[field] = list[index] as Prefix;
      visit(field + 1);
    }
  };
  visit(0);
}

/** O(total variants): materializes variant combinations for the static prefix engines. */
export function collectRuleVariants<V>(
  rules: Iterable<CompiledRule<V>>,
): VariantList<V> {
  const variants: RuleVariant<V>[] = [];
  for (const rule of rules) {
    forEachRuleVariant(rule, (prefixes) => {
      variants.push({ rule, prefixes: prefixes.slice() });
    });
  }
  return variants;
}

export type VariantList<V> = RuleVariant<V>[];

/** O(1): guards a rule id argument. */
export function assertRuleId(value: unknown): asserts value is string {
  if (typeof value !== "string" || value.length === 0) {
    throw new TypeError("rule id must be a non-empty string");
  }
}
