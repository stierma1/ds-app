import test from "node:test";
import assert from "node:assert/strict";
import {
  Classifier,
  ConcurrentModificationError,
  DEFAULT_PACKET_STRUCTURE,
} from "../../src/index.ts";
import type {
  Packet,
  PacketFamily,
  PacketStructure,
  RuleInput,
} from "../../src/applications/packet-classifier/index.ts";

const structures: readonly PacketStructure[] = [
  "hierarchical-trie",
  "set-pruning-trie",
  "grid-of-tries",
  "tuple-space",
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

function mask(value: bigint, length: number, width: number): bigint {
  if (length === 0) {
    return 0n;
  }
  if (length >= width) {
    return value;
  }
  return (value >> BigInt(width - length)) << BigInt(width - length);
}

function formatIpv6(value: bigint): string {
  const groups: number[] = [];
  for (let index = 0; index < 8; index++) {
    groups.push(Number((value >> BigInt(112 - index * 16)) & 0xffffn));
  }
  return groups.map((group) => group.toString(16)).join(":");
}

function randomAddress(
  random: () => number,
  width: number,
): bigint {
  let value = 0n;
  for (let bit = 0; bit < width; bit++) {
    value = (value << 1n) | (random() < 0.5 ? 0n : 1n);
  }
  return value;
}

function prefixText(
  address: bigint,
  length: number,
  family: PacketFamily,
): string {
  const width = family === "ipv4" ? 32 : 128;
  const masked = mask(address, length, width);
  return `${family === "ipv4" ? formatIpv4(masked) : formatIpv6(masked)}/${length}`;
}

function packetFor(
  address: bigint,
  width: number,
  family: PacketFamily,
  sport: number,
  dport: number,
  proto: number,
): Packet {
  return {
    src: family === "ipv4" ? formatIpv4(address) : formatIpv6(mask(address, 128, width)),
    dst: family === "ipv4" ? formatIpv4(address) : formatIpv6(mask(address, 128, width)),
    sport,
    dport,
    proto,
  };
}

function referenceClassify<V>(
  model: ReadonlyMap<string, { rule: RuleInput<V>; seq: number }>,
  packet: Packet,
  family: PacketFamily,
): { id: string | undefined; action: V | undefined } {
  const width = family === "ipv4" ? 32 : 128;
  const parse = (text: string): bigint => {
    if (family === "ipv4") {
      const parts = text.split(".").map((part) => Number(part));
      return (
        (BigInt(parts[0] as number) << 24n) |
        (BigInt(parts[1] as number) << 16n) |
        (BigInt(parts[2] as number) << 8n) |
        BigInt(parts[3] as number)
      );
    }
    let value = 0n;
    for (const group of text.split(":")) {
      value = (value << 16n) | BigInt(parseInt(group, 16));
    }
    return value;
  };
  const parsePrefix = (text: string): { start: bigint; end: bigint } => {
    if (text === "*") {
      return { start: 0n, end: (1n << BigInt(width)) - 1n };
    }
    const [rawAddress, rawLength] = text.split("/");
    const start = mask(parse(rawAddress as string), Number(rawLength), width);
    const end = start + ((1n << BigInt(width - Number(rawLength))) - 1n);
    return { start, end };
  };
  const parsePort = (value: RuleInput<V>["sport"]): [number, number] => {
    if (value === undefined || value === "*") {
      return [0, 65535];
    }
    if (typeof value === "number") {
      return [value, value];
    }
    return [value[0], value[1]];
  };
  const packetSrc = parse(packet.src);
  const packetDst = parse(packet.dst);
  let best: { id: string; action: V; priority: number; seq: number } | undefined;
  for (const [id, { rule, seq }] of model) {
    const src = parsePrefix(rule.src);
    const dst = parsePrefix(rule.dst);
    if (packetSrc < src.start || packetSrc > src.end) {
      continue;
    }
    if (packetDst < dst.start || packetDst > dst.end) {
      continue;
    }
    const sport = parsePort(rule.sport);
    const dport = parsePort(rule.dport);
    if (packet.sport < sport[0] || packet.sport > sport[1]) {
      continue;
    }
    if (packet.dport < dport[0] || packet.dport > dport[1]) {
      continue;
    }
    if (rule.proto !== undefined && rule.proto !== "*" && packet.proto !== rule.proto) {
      continue;
    }
    if (
      best === undefined ||
      rule.priority > best.priority ||
      (rule.priority === best.priority && seq < best.seq)
    ) {
      best = { id, action: rule.action, priority: rule.priority, seq };
    }
  }
  return { id: best?.id, action: best?.action };
}

function sampleRules<V = string>(action: (n: number) => V): RuleInput<V>[] {
  return [
    {
      id: "allow-web",
      priority: 10,
      src: "10.0.0.0/8",
      dst: "0.0.0.0/0",
      sport: [0, 65535],
      dport: 80,
      proto: 6,
      action: action(1),
    },
    {
      id: "allow-https",
      priority: 12,
      src: "10.1.0.0/16",
      dst: "198.51.100.0/24",
      sport: [1024, 65535],
      dport: 443,
      proto: 6,
      action: action(2),
    },
    {
      id: "deny-all",
      priority: 1,
      src: "*",
      dst: "*",
      sport: "*",
      dport: "*",
      proto: "*",
      action: action(3),
    },
  ];
}

function docExample(structure: PacketStructure): void {
  const classifier = new Classifier<string>({ structure, binth: 8 });
  classifier.addRule({
    priority: 10,
    src: "10.0.0.0/8",
    dst: "0.0.0.0/0",
    sport: [0, 65535],
    dport: [80, 80],
    proto: 6,
    action: "allow",
  });
  classifier.addRule({
    priority: 1,
    src: "0.0.0.0/0",
    dst: "0.0.0.0/0",
    sport: [0, 65535],
    dport: [0, 65535],
    proto: "*",
    action: "deny",
  });
  classifier.build();
  const match = classifier.classify({
    src: "10.1.2.3",
    dst: "198.51.100.7",
    sport: 40000,
    dport: 80,
    proto: 6,
  });
  assert.equal(match?.action, "allow");
  assert.equal(
    classifier.classify({
      src: "10.1.2.3",
      dst: "198.51.100.7",
      sport: 40000,
      dport: 81,
      proto: 6,
    })?.action,
    "deny",
  );
  assert.equal(classifier.validate(), true);
}

test("Classifier implements the application example in every structure", () => {
  for (const structure of structures) {
    docExample(structure);
  }
  const defaultClassifier = new Classifier();
  assert.equal(defaultClassifier.structure, DEFAULT_PACKET_STRUCTURE);
});

test("priority ties break to insertion order and replacements keep sequence", () => {
  for (const structure of structures) {
    const classifier = new Classifier<string>({ structure });
    classifier.addRule({
      id: "first",
      priority: 5,
      src: "10.0.0.0/8",
      dst: "*",
      sport: "*",
      dport: "*",
      proto: "*",
      action: "first",
    });
    classifier.addRule({
      id: "second",
      priority: 5,
      src: "10.0.0.0/8",
      dst: "*",
      sport: "*",
      dport: "*",
      proto: "*",
      action: "second",
    });
    const packet = packetFor(0x0a010203n, 32, "ipv4", 1, 2, 6);
    assert.equal(classifier.classify(packet)?.id, "first");
    classifier.addRule({
      id: "first",
      priority: 5,
      src: "10.0.0.0/8",
      dst: "*",
      sport: "*",
      dport: "*",
      proto: "*",
      action: "first-updated",
    });
    assert.equal(classifier.classify(packet)?.action, "first-updated");
    classifier.addRule({
      id: "second",
      priority: 6,
      src: "10.0.0.0/8",
      dst: "*",
      sport: "*",
      dport: "*",
      proto: "*",
      action: "second-higher",
    });
    assert.equal(classifier.classify(packet)?.id, "second");
    assert.equal(classifier.validate(), true);
  }
});

test("both arbitrary port ranges expand correctly across all structures", () => {
  const sport: [number, number] = [1000, 1500];
  const dport: [number, number] = [3, 700];
  const rules: RuleInput<string>[] = [
    {
      id: "narrow",
      priority: 20,
      src: "192.0.2.0/24",
      dst: "198.51.100.0/24",
      sport,
      dport: [80, 90],
      proto: 17,
      action: "narrow",
    },
    {
      id: "wide",
      priority: 5,
      src: "192.0.0.0/16",
      dst: "198.51.0.0/16",
      sport: [500, 5000],
      dport: [1, 1024],
      proto: 17,
      action: "wide",
    },
  ];
  const cases: Array<[Packet, string | undefined]> = [
    [
      {
        src: "192.0.2.17",
        dst: "198.51.100.8",
        sport: 1200,
        dport: 85,
        proto: 17,
      },
      "narrow",
    ],
    [
      {
        src: "192.0.2.17",
        dst: "198.51.100.8",
        sport: 1200,
        dport: 95,
        proto: 17,
      },
      "wide",
    ],
    [
      {
        src: "192.0.2.17",
        dst: "198.51.100.8",
        sport: 4999,
        dport: 700,
        proto: 17,
      },
      "wide",
    ],
    [
      {
        src: "192.0.2.17",
        dst: "198.51.100.8",
        sport: 1200,
        dport: 85,
        proto: 6,
      },
      undefined,
    ],
  ];
  for (const structure of structures) {
    const classifier = new Classifier<string>({ structure, binth: 1 });
    classifier.addRules(rules);
    for (const [packet, expected] of cases) {
      assert.equal(
        classifier.classify(packet)?.id,
        expected,
        `${structure} ${JSON.stringify(packet)}`,
      );
    }
    assert.equal(classifier.validate(), true);
  }
});

function runDifferential(
  family: PacketFamily,
  seed: number,
  steps: number,
  maxRules: number,
): void {
  const random = seeded(seed);
  const width = family === "ipv4" ? 32 : 128;
  const prefixLengths =
    family === "ipv4"
      ? [0, 4, 8, 12, 16, 20, 24, 28, 32]
      : [0, 16, 32, 48, 64, 96, 128];
  const classifiers = new Map<PacketStructure, Classifier<string>>();
  for (const structure of structures) {
    classifiers.set(
      structure,
      new Classifier<string>({ family, structure, binth: 2 }),
    );
  }
  const model = new Map<string, { rule: RuleInput<string>; seq: number }>();
  let seq = 0;
  let autoCounter = 0;

  const randomPort = (): number | "*" | [number, number] => {
    const kind = random();
    if (kind < 0.45) {
      return "*";
    }
    if (kind < 0.75) {
      return randomInt(random, 65536);
    }
    const base = randomInt(random, 65500);
    return [base, base + randomInt(random, 8)];
  };

  for (let step = 0; step < steps; step++) {
    const action = random();
    if (action < 0.4 || model.size === 0) {
      const srcBits = randomAddress(random, width);
      const dstBits = randomAddress(random, width);
      const srcLength =
        prefixLengths[randomInt(random, prefixLengths.length)] as number;
      const dstLength =
        prefixLengths[randomInt(random, prefixLengths.length)] as number;
      const id =
        model.size > 0 && random() < 0.15
          ? ([...model.keys()][randomInt(random, model.size)] as string)
          : `r${autoCounter++}`;
      const expandSF = random() < 0.5;
      const expandDP = random() < 0.5;
      const rule: RuleInput<string> = {
        id,
        priority: randomInt(random, 12),
        src: random() < 0.2 ? "*" : prefixText(srcBits, srcLength, family),
        dst: random() < 0.2 ? "*" : prefixText(dstBits, dstLength, family),
        sport: expandSF ? randomPort() : random() < 0.5 ? "*" : randomInt(random, 65536),
        dport: expandDP ? randomPort() : random() < 0.5 ? "*" : randomInt(random, 65536),
        proto: random() < 0.5 ? "*" : randomInt(random, 256),
        action: `action-${step}`,
      };
      if (model.size >= maxRules && !model.has(id)) {
        continue;
      }
      const existing = model.get(id);
      if (existing === undefined) {
        model.set(id, { rule, seq: seq++ });
      } else {
        model.set(id, { rule, seq: existing.seq });
      }
      for (const classifier of classifiers.values()) {
        classifier.addRule(rule);
      }
    } else if (action < 0.55) {
      const ids = [...model.keys()];
      const id = ids[randomInt(random, ids.length)] as string;
      model.delete(id);
      for (const classifier of classifiers.values()) {
        assert.equal(classifier.deleteRule(id), true);
      }
    } else {
      const src = randomAddress(random, width);
      const dst = randomAddress(random, width);
      const packet = packetFor(
        src,
        width,
        family,
        0,
        0,
        0,
      );
      packet.dst = family === "ipv4" ? formatIpv4(dst) : formatIpv6(dst);
      packet.sport = randomInt(random, 65536);
      packet.dport = randomInt(random, 65536);
      packet.proto = randomInt(random, 256);
      const expected = referenceClassify(model, packet, family);
      for (const [structure, classifier] of classifiers) {
        const actual = classifier.classify(packet);
        assert.equal(
          actual?.id,
          expected.id,
          `${family} ${structure} step ${step} packet ${JSON.stringify(packet)}`,
        );
        assert.equal(actual?.action, expected.action);
      }
    }
    for (const [structure, classifier] of classifiers) {
      assert.equal(
        classifier.validate(),
        true,
        `${family} ${structure} invalid at step ${step}: ${classifier.validate()}`,
      );
      assert.equal(classifier.size, model.size);
    }
  }
}

test("all structures match a brute-force classifier on randomized IPv4 rules", () => {
  runDifferential("ipv4", 0xa201, 140, 28);
});

test("all structures match a brute-force classifier on randomized IPv6 rules", () => {
  runDifferential("ipv6", 0xa202, 55, 12);
});

test("container surface: auto ids, snapshots, fail-fast iteration, clear, get/has", () => {
  for (const structure of structures) {
    const classifier = new Classifier<{ label: string }>({ structure });
    const firstAction = { label: "first" };
    classifier.addRule({
      priority: 1,
      src: "*",
      dst: "*",
      action: firstAction,
    });
    assert.equal(classifier.size, 1);
    assert.equal(classifier.isEmpty(), false);
    const autoRule = classifier.toArray()[0];
    assert.ok(autoRule);
    assert.equal(autoRule.id, "rule-0");
    assert.equal(classifier.getRule("rule-0")?.action, firstAction);
    assert.equal(classifier.hasRule("rule-0"), true);
    assert.equal(classifier.hasRule("missing"), false);
    assert.equal(classifier.getRule("missing"), undefined);
    assert.equal(classifier.deleteRule("missing"), false);
    assert.equal(classifier.delete("rule-0"), true);
    assert.equal(classifier.size, 0);
    assert.equal(classifier.isEmpty(), true);

    classifier.addRule({
      id: "b",
      priority: 2,
      src: "10.0.0.0/8",
      dst: "*",
      action: firstAction,
    });
    classifier.addRule({
      id: "a",
      priority: 1,
      src: "0.0.0.0/0",
      dst: "*",
      action: firstAction,
    });
    assert.deepEqual(
      classifier.toArray().map((rule) => rule.id),
      ["b", "a"],
    );
    const iterator = classifier[Symbol.iterator]();
    assert.equal(iterator.next().value?.id, "b");
    classifier.addRule({
      id: "c",
      priority: 3,
      src: "*",
      dst: "*",
      action: firstAction,
    });
    assert.throws(() => iterator.next(), ConcurrentModificationError);
    classifier.clear();
    assert.equal(classifier.size, 0);
    assert.equal(classifier.classify(packetFor(0x0a000001n, 32, "ipv4", 1, 2, 6)), undefined);
    assert.equal(classifier.validate(), true);
  }
});

test("serialization round-trips every structure and reselects engines", () => {
  for (const structure of structures) {
    const classifier = new Classifier<string>({ family: "ipv4", structure, binth: 3 });
    classifier.addRules(sampleRules((n) => `action-${n}`));
    const expected = classifier.toArray();
    const restored = Classifier.deserialize<string>(classifier.serialize());
    assert.equal(restored.family, "ipv4");
    assert.equal(restored.structure, structure);
    assert.equal(restored.size, classifier.size);
    assert.deepEqual(restored.toArray(), expected);
    const packet: Packet = {
      src: "10.1.2.3",
      dst: "198.51.100.7",
      sport: 40000,
      dport: 443,
      proto: 6,
    };
    assert.equal(restored.classify(packet)?.id, "allow-https");
    assert.equal(restored.validate(), true);

    const reselected = Classifier.deserialize<string>(classifier.serialize(), {
      structure: "tuple-space",
    });
    assert.equal(reselected.structure, "tuple-space");
    assert.equal(reselected.classify(packet)?.id, "allow-https");
    assert.equal(reselected.validate(), true);
  }
});

test("invalid options, rules, packets, and payloads throw typed errors", () => {
  assert.throws(
    () => new Classifier({ family: "ipv5" as PacketFamily }),
    TypeError,
  );
  assert.throws(
    () => new Classifier({ structure: "trie" as PacketStructure }),
    TypeError,
  );
  assert.throws(() => new Classifier({ binth: 0 }), RangeError);
  assert.throws(() => new Classifier({ maxCuts: 1 }), RangeError);
  assert.throws(() => new Classifier({ spfac: 0 }), RangeError);

  const classifier = new Classifier<string>();
  assert.throws(
    () =>
      classifier.addRule({
        priority: 1,
        src: "10.0.0.0/8",
        dst: "*",
        action: undefined as unknown as string,
      }),
    TypeError,
  );
  assert.throws(
    () =>
      classifier.addRule({
        priority: Number.NaN,
        src: "*",
        dst: "*",
        action: "x",
      }),
    TypeError,
  );
  assert.throws(
    () =>
      classifier.addRule({
        priority: 1,
        src: "10.0.0.0/33",
        dst: "*",
        action: "x",
      }),
    RangeError,
  );
  assert.throws(
    () =>
      classifier.addRule({
        priority: 1,
        src: "*",
        dst: "*",
        sport: [10, 5],
        action: "x",
      }),
    RangeError,
  );
  assert.throws(
    () =>
      classifier.addRule({
        priority: 1,
        src: "*",
        dst: "*",
        proto: 256,
        action: "x",
      }),
    RangeError,
  );
  assert.throws(
    () =>
      classifier.classify({
        src: "10.0.0.1",
        dst: "10.0.0.2",
        sport: 1,
        dport: 2,
        proto: 300,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      classifier.classify({
        src: "2001:db8::1",
        dst: "2001:db8::2",
        sport: 1,
        dport: 2,
        proto: 6,
      }),
    TypeError,
  );

  classifier.addRule(sampleRules((n) => `a${n}`)[0] as RuleInput<string>);
  const parsed = JSON.parse(classifier.serialize()) as Record<string, unknown>;
  assert.throws(
    () => Classifier.deserialize({ ...parsed, family: "ipv6" }, { family: "ipv4" }),
    TypeError,
  );
  assert.throws(
    () =>
      Classifier.deserialize({
        type: "Classifier",
        version: 1,
        family: "ipv4",
        structure: "tuple-space",
        options: {},
        rules: [
          {
            id: "dup",
            priority: 1,
            src: "*",
            dst: "*",
            sport: "*",
            dport: "*",
            proto: "*",
            action: "a",
          },
          {
            id: "dup",
            priority: 2,
            src: "*",
            dst: "*",
            sport: "*",
            dport: "*",
            proto: "*",
            action: "b",
          },
        ],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      Classifier.deserialize({
        type: "Classifier",
        version: 1,
        family: "ipv4",
        structure: "tuple-space",
        options: {},
        rules: [
          {
            id: "missing-action",
            priority: 1,
            src: "*",
            dst: "*",
            sport: "*",
            dport: "*",
            proto: "*",
          },
        ],
      }),
    TypeError,
  );
});

test("generic action values keep object identity", () => {
  type Action = { kind: "allow" | "deny"; tag: number };
  const classifier = new Classifier<Action>({
    family: "ipv6",
    structure: "hypercuts",
  });
  const allow: Action = { kind: "allow", tag: 7 };
  classifier.addRule({
    priority: 5,
    src: "2001:db8::/32",
    dst: "2001:db8:1::/48",
    sport: 1234,
    dport: 443,
    proto: 6,
    action: allow,
  });
  const match = classifier.classify({
    src: "2001:db8::1",
    dst: "2001:db8:1::5",
    sport: 1234,
    dport: 443,
    proto: 6,
  });
  assert.equal(match?.action, allow);
});
