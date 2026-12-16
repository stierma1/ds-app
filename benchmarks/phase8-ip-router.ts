import {
  formatAddress,
  maskAddress,
  parseCidr,
  RoutingTable,
} from "../src/applications/ip-router/index.ts";
import type { RoutingStructure } from "../src/applications/ip-router/index.ts";

const structures: readonly RoutingStructure[] = [
  "binary-trie",
  "patricia",
  "multibit",
  "lc-trie",
  "lulea",
  "binary-search",
];

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const routeCount = 20_000;
const lookupCount = 200_000;
const random = seeded(0x1a01);

const prefixes: string[] = [];
const seen = new Set<string>();
const commonLengths = [8, 12, 16, 20, 24, 28, 32];
while (prefixes.length < routeCount) {
  let address = 0n;
  for (let bit = 0; bit < 32; bit++) {
    address = (address << 1n) | (random() < 0.5 ? 0n : 1n);
  }
  const length =
    commonLengths[Math.floor(random() * commonLengths.length)] as number;
  const masked = maskAddress(address, length, 32);
  const prefix = `${formatAddress(masked, "ipv4")}/${length}`;
  if (seen.has(prefix)) {
    continue;
  }
  seen.add(prefix);
  prefixes.push(prefix);
}

const queries: bigint[] = [];
for (let index = 0; index < lookupCount; index++) {
  const prefix = parseCidr(
    prefixes[Math.floor(random() * prefixes.length)] as string,
    "ipv4",
  );
  const hostBits = 32 - prefix.length;
  const host =
    hostBits === 0
      ? 0n
      : BigInt(Math.floor(random() * 0x1_0000_0000)) &
        ((1n << BigInt(hostBits)) - 1n);
  queries.push(prefix.address | host);
}

console.log(
  `IPv4 routing table, ${routeCount} prefixes, ${lookupCount} lookups, lengths ${[...new Set(commonLengths)].join("/")}`,
);

const rows: Array<Record<string, string | number>> = [];
for (const structure of structures) {
  const table = new RoutingTable<string>({ family: "ipv4", structure });
  const insertMs = milliseconds(() => {
    for (let index = 0; index < prefixes.length; index++) {
      table.insert(prefixes[index] as string, `hop${index % 32}`);
    }
  });
  if (table.validate() !== true) {
    throw new Error(`${structure} invalid after insert: ${table.validate()}`);
  }

  // First lookup materializes an LC/Lulea layout after the bulk insert.
  table.lookup(formatAddress(queries[0] as bigint, "ipv4"));

  let checksum = 0;
  const lookupMs = milliseconds(() => {
    for (const query of queries) {
      const hop = table.lookup(formatAddress(query, "ipv4"));
      if (hop !== undefined) {
        checksum += hop.length;
      }
    }
  });
  if (table.validate() !== true) {
    throw new Error(`${structure} invalid after lookups: ${table.validate()}`);
  }

  rows.push({
    structure,
    "bulk insert ms": insertMs.toFixed(1),
    "lookup ms": lookupMs.toFixed(1),
    "lookups/s": Math.round(lookupCount / (lookupMs / 1000)).toLocaleString("en-US"),
    checksum,
  });
}

console.table(rows);

const updateCount = 5_000;
console.log(`\nDynamic update churn, ${updateCount} inserts then deletes`);
for (const structure of ["binary-trie", "patricia", "multibit"] as const) {
  const table = new RoutingTable<string>({ family: "ipv4", structure });
  for (const prefix of prefixes) {
    table.insert(prefix, "base");
  }
  table.lookup("0.0.0.0");
  const updateMs = milliseconds(() => {
    for (let index = 0; index < updateCount; index++) {
      const prefix = prefixes[index] as string;
      table.insert(prefix, "updated");
    }
    for (let index = 0; index < updateCount; index++) {
      table.delete(prefixes[index] as string);
    }
  });
  console.log(
    `${structure}: ${updateMs.toFixed(1)} ms for ${updateCount * 2} updates (${Math.round(
      (updateCount * 2) / (updateMs / 1000),
    ).toLocaleString("en-US")}/s)`,
  );
}
