import { Classifier } from "../src/applications/packet-classifier/index.ts";
import type {
  PacketStructure,
  RuleInput,
} from "../src/applications/packet-classifier/index.ts";

const structures: readonly PacketStructure[] = [
  "tuple-space",
  "hierarchical-trie",
  "set-pruning-trie",
  "grid-of-tries",
  "hicuts",
  "hypercuts",
  "bit-vector",
];

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomInt(random: () => number, limit: number): number {
  return Math.floor(random() * limit);
}

function formatIpv4(value: bigint): string {
  return [
    (value >> 24n) & 0xffn,
    (value >> 16n) & 0xffn,
    (value >> 8n) & 0xffn,
    value & 0xffn,
  ].join(".");
}

function maskAddress(value: bigint, length: number): bigint {
  if (length === 0) {
    return 0n;
  }
  if (length >= 32) {
    return value;
  }
  return (value >> BigInt(32 - length)) << BigInt(32 - length);
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const ruleCount = Number(process.argv[2] ?? 600);
const lookupCount = Number(process.argv[3] ?? 20_000);
const random = seeded(0x0a2);

const prefixLengths = [0, 8, 16, 24, 32];
const portSpecs: ReadonlyArray<RuleInput<string>["sport"]> = [
  "*",
  80,
  443,
  53,
  [1024, 65535],
  [0, 1023],
];
const protocolSpecs: ReadonlyArray<RuleInput<string>["proto"]> = [
  "*",
  6,
  17,
  1,
];

const rules: RuleInput<string>[] = [];
for (let index = 0; index < ruleCount; index++) {
  let src = 0n;
  let dst = 0n;
  for (let bit = 0; bit < 32; bit++) {
    src = (src << 1n) | (random() < 0.5 ? 0n : 1n);
    dst = (dst << 1n) | (random() < 0.5 ? 0n : 1n);
  }
  const srcLength = prefixLengths[randomInt(random, prefixLengths.length)] as number;
  const dstLength = prefixLengths[randomInt(random, prefixLengths.length)] as number;
  const srcPrefix = `${formatIpv4(maskAddress(src, srcLength))}/${srcLength}`;
  const dstPrefix = `${formatIpv4(maskAddress(dst, dstLength))}/${dstLength}`;
  rules.push({
    id: `rule-${index}`,
    priority: randomInt(random, 10_000),
    src: srcPrefix,
    dst: dstPrefix,
    sport: portSpecs[randomInt(random, portSpecs.length)],
    dport: portSpecs[randomInt(random, portSpecs.length)],
    proto: protocolSpecs[randomInt(random, protocolSpecs.length)],
    action: index % 2 === 0 ? "allow" : "deny",
  });
}

const packets: Array<{
  src: string;
  dst: string;
  sport: number;
  dport: number;
  proto: number;
}> = [];
for (let index = 0; index < lookupCount; index++) {
  let src = 0n;
  let dst = 0n;
  for (let bit = 0; bit < 32; bit++) {
    src = (src << 1n) | (random() < 0.5 ? 0n : 1n);
    dst = (dst << 1n) | (random() < 0.5 ? 0n : 1n);
  }
  const rule = rules[randomInt(random, rules.length)] as RuleInput<string>;
  const host = (1n << BigInt(randomInt(random, 17))) - 1n;
  if (rule.src !== "*") {
    const parsed = rule.src;
    const slash = parsed.indexOf("/");
    let base = 0n;
    for (const part of parsed.slice(0, slash).split(".")) {
      base = (base << 8n) | BigInt(Number(part));
    }
    src = base | (src & host);
  }
  if (rule.dst !== "*") {
    const parsed = rule.dst;
    const slash = parsed.indexOf("/");
    let base = 0n;
    for (const part of parsed.slice(0, slash).split(".")) {
      base = (base << 8n) | BigInt(Number(part));
    }
    dst = base | (dst & host);
  }
  packets.push({
    src: formatIpv4(maskAddress(src, 32)),
    dst: formatIpv4(maskAddress(dst, 32)),
    sport: randomInt(random, 65536),
    dport: random() < 0.5 ? 443 : randomInt(random, 65536),
    proto: random() < 0.5 ? 6 : randomInt(random, 32),
  });
}

console.log(
  `IPv4 packet classifier, ${ruleCount} rules, ${lookupCount} lookups, 5-tuple rules`,
);

const rows: Array<Record<string, string | number>> = [];
for (const structure of structures) {
  const classifier = new Classifier<string>({ structure, binth: 8 });
  const loadMs = milliseconds(() => {
    classifier.addRules(rules);
    classifier.build();
  });
  if (classifier.validate() !== true) {
    throw new Error(`${structure} invalid after build: ${classifier.validate()}`);
  }
  let checksum = 0;
  const lookupMs = milliseconds(() => {
    for (const packet of packets) {
      const match = classifier.classify(packet);
      if (match !== undefined) {
        checksum += match.priority;
      }
    }
  });
  if (classifier.validate() !== true) {
    throw new Error(`${structure} invalid after lookups: ${classifier.validate()}`);
  }
  rows.push({
    structure,
    "load ms": loadMs.toFixed(1),
    "lookup ms": lookupMs.toFixed(1),
    "lookups/s": Math.round(lookupCount / (lookupMs / 1000)).toLocaleString("en-US"),
    checksum,
  });
}

console.table(rows);

const updateBase = rules.slice(0, Math.min(200, rules.length));
const updateCount = 2_000;
console.log(`\nDynamic update churn on tuple-space, ${updateCount} update/replace/delete ops`);
for (const structure of ["tuple-space", "hierarchical-trie"] as const) {
  const classifier = new Classifier<string>({ structure });
  classifier.addRules(updateBase);
  classifier.build();
  const updateMs = milliseconds(() => {
    for (let index = 0; index < updateCount; index++) {
      const rule = updateBase[index % updateBase.length] as RuleInput<string>;
      classifier.addRule({ ...rule, priority: index });
      if (index % 3 === 0) {
        classifier.deleteRule(rule.id as string);
      }
    }
  });
  console.log(
    `${structure}: ${updateMs.toFixed(1)} ms for ${updateCount} updates (${Math.round(
      updateCount / (updateMs / 1000),
    ).toLocaleString("en-US")}/s)`,
  );
}
