import type { IpFamily } from "./types.ts";

/** Number of address bits in each supported family. */
export const IPV4_BITS = 32;
export const IPV6_BITS = 128;

/** O(1): address width for a family. */
export function widthForFamily(family: IpFamily): number {
  assertIpFamily(family);
  return family === "ipv4" ? IPV4_BITS : IPV6_BITS;
}

/** O(1): throws unless `value` is a supported family name. */
export function assertIpFamily(value: unknown): asserts value is IpFamily {
  if (value !== "ipv4" && value !== "ipv6") {
    throw new TypeError('family must be "ipv4" or "ipv6"');
  }
}

/**
 * O(W): parses an IPv4 or IPv6 address into an unsigned integer. The parser accepts the standard
 * textual forms: dotted-decimal IPv4, and colon-hexadecimal IPv6 with one optional `::` run and an
 * optional embedded IPv4 tail. It rejects zone identifiers, whitespace, and leading zeroes in IPv4
 * octets so the same address cannot be written two ways.
 */
export function parseAddress(address: string, family: IpFamily): bigint {
  assertIpFamily(family);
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
    if (missing < 1) {
      throw new TypeError(`invalid IPv6 address ${JSON.stringify(address)}`);
    }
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

/**
 * O(W): formats an unsigned address in canonical form. IPv4 uses dotted decimal. IPv6 uses the
 * RFC 5952 form: lower-case hex groups without leading zeroes and the longest run of at least two
 * zero groups compressed with `::` (the first run on a tie).
 */
export function formatAddress(address: bigint, family: IpFamily): string {
  assertIpFamily(family);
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

/** O(W): clears every host bit below `length`. Length 0 produces zero. */
export function maskAddress(address: bigint, length: number, width: number): bigint {
  if (length === 0) {
    return 0n;
  }
  if (length >= width) {
    return address;
  }
  return (address >> BigInt(width - length)) << BigInt(width - length);
}

/** O(W): canonical CIDR string for an already-masked address. */
export function formatCidr(address: bigint, length: number, family: IpFamily): string {
  const width = widthForFamily(family);
  if (!Number.isInteger(length) || length < 0 || length > width) {
    throw new RangeError(`prefix length must be between 0 and ${width}`);
  }
  return `${formatAddress(address, family)}/${length}`;
}

/** Parsed canonical CIDR prefix. */
export interface ParsedPrefix {
  readonly prefix: string;
  readonly address: bigint;
  readonly length: number;
}

/**
 * O(W): parses `address/length` and canonicalizes the network address. Host bits below the prefix
 * length are cleared, so `10.1.2.3/8` and `10.0.0.0/8` name the same route. Throws `TypeError` for
 * malformed text and `RangeError` for a length outside the family width.
 */
export function parseCidr(prefix: string, family: IpFamily): ParsedPrefix {
  if (typeof prefix !== "string") {
    throw new TypeError("prefix must be a string");
  }
  const slash = prefix.indexOf("/");
  if (slash <= 0 || slash !== prefix.lastIndexOf("/") || slash === prefix.length - 1) {
    throw new TypeError(`invalid CIDR prefix ${JSON.stringify(prefix)}`);
  }
  const addressText = prefix.slice(0, slash);
  const lengthText = prefix.slice(slash + 1);
  if (!/^(0|[1-9][0-9]{0,2})$/.test(lengthText)) {
    throw new TypeError(`invalid prefix length ${JSON.stringify(lengthText)}`);
  }
  const width = widthForFamily(family);
  const length = Number(lengthText);
  if (length > width) {
    throw new RangeError(`prefix length ${length} exceeds ${family} width ${width}`);
  }
  const address = maskAddress(parseAddress(addressText, family), length, width);
  return {
    prefix: formatCidr(address, length, family),
    address,
    length,
  };
}

/** O(W): bit at `index`, counting from the most significant address bit. */
export function bitAt(address: bigint, index: number, width: number): 0 | 1 {
  return Number((address >> BigInt(width - 1 - index)) & 1n) as 0 | 1;
}

/**
 * O(W): extracts `count` bits starting at most-significant index `start`. `count` is at most 16 in
 * this module, so the result fits safely in a JavaScript number.
 */
export function extractBits(
  address: bigint,
  start: number,
  count: number,
  width: number,
): number {
  if (count === 0) {
    return 0;
  }
  const shift = BigInt(width - start - count);
  return Number((address >> shift) & ((1n << BigInt(count)) - 1n));
}

/** O(W): full 0/1 string for a family-width address. Used by the path-compressed engine. */
export function addressToBits(address: bigint, width: number): string {
  return address.toString(2).padStart(width, "0");
}

/** O(W): 0/1 string for the most significant `length` bits. */
export function prefixToBits(address: bigint, length: number, width: number): string {
  if (length === 0) {
    return "";
  }
  const top = length >= width ? address : address >> BigInt(width - length);
  return top.toString(2).padStart(length, "0");
}

/**
 * O(1): the longer of two routes. Ties cannot happen for two distinct installed prefixes that both
 * cover the same address without being the same prefix, so the left route wins a tie.
 */
export function longerRoute<V>(
  left: RouteEntryLike<V> | undefined,
  right: RouteEntryLike<V> | undefined,
): RouteEntryLike<V> | undefined {
  if (left === undefined) {
    return right;
  }
  if (right === undefined) {
    return left;
  }
  return right.length > left.length ? right : left;
}

interface RouteEntryLike<V> {
  readonly length: number;
  readonly nextHop: V;
}
