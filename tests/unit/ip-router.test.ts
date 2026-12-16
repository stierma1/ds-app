import test from "node:test";
import assert from "node:assert/strict";
import {
  ConcurrentModificationError,
  RoutingTable,
} from "../../src/index.ts";
import {
  formatAddress,
  maskAddress,
  parseAddress,
  parseCidr,
} from "../../src/applications/ip-router/index.ts";
import type {
  IpFamily,
  RouteEntry,
  RoutingStructure,
} from "../../src/applications/ip-router/index.ts";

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

function randomInt(random: () => number, limit: number): number {
  return Math.floor(random() * limit);
}

function chapterExample(structure: RoutingStructure): void {
  const table = new RoutingTable({ family: "ipv4", structure });
  table.insert("10.0.0.0/8", "hopA");
  table.insert("10.1.0.0/16", "hopB");
  assert.equal(table.lookup("10.1.2.3"), "hopB");
  assert.equal(table.lookup("10.2.0.1"), "hopA");
  assert.equal(table.lookup("192.0.2.1"), undefined);
  assert.equal(table.size, 2);
  assert.equal(table.validate(), true);
}

test("RoutingTable implements the chapter longest-prefix example in every engine", () => {
  for (const structure of structures) {
    chapterExample(structure);
  }
});

test("default routes, prefixes of prefixes, and canonicalization agree", () => {
  for (const structure of structures) {
    const table = new RoutingTable({ family: "ipv4", structure });
    table.insert("0.0.0.0/0", "default");
    table.insert("10.0.0.0/8", "ten");
    table.insert("10.1.2.3/24", "lan");
    table.insert("10.1.2.3/24", "lan-updated");
    assert.equal(table.size, 3);
    assert.equal(table.get("10.1.2.0/24"), "lan-updated");
    assert.equal(table.has("10.1.2.99/24"), true);
    assert.equal(table.delete("10.1.2.99/24"), true);
    assert.equal(table.delete("10.1.2.0/24"), false);
    assert.equal(table.lookup("10.1.2.1"), "ten");
    assert.equal(table.lookup("10.2.0.1"), "ten");
    assert.equal(table.lookup("192.0.2.1"), "default");
    const match = table.match("10.1.2.1");
    assert.equal(match?.prefix, "10.0.0.0/8");
    assert.equal(match?.nextHop, "ten");
    assert.equal(table.lookupRoute("192.0.2.1")?.prefix, "0.0.0.0/0");
    assert.equal(table.validate(), true);
  }
});

test("empty tables, clear, and exact route operations", () => {
  const table = new RoutingTable<string>({ family: "ipv6" });
  assert.equal(table.isEmpty(), true);
  assert.equal(table.lookup("2001:db8::1"), undefined);
  assert.equal(table.get("2001:db8::/32"), undefined);
  assert.equal(table.has("2001:db8::/32"), false);
  assert.equal(table.delete("2001:db8::/32"), false);
  table.insert("2001:db8::/32", "a").insert("2001:db8:1::/48", "b");
  assert.equal(table.size, 2);
  assert.equal(table.validate(), true);
  table.clear();
  assert.equal(table.size, 0);
  assert.equal(table.isEmpty(), true);
  assert.equal(table.lookup("2001:db8:1::1"), undefined);
  assert.equal(table.validate(), true);
});

test("iteration is sorted, snapshot-based, and fail-fast", () => {
  const table = new RoutingTable<string>({ family: "ipv4" });
  table.insert("192.0.2.0/24", "c");
  table.insert("10.0.0.0/8", "a");
  table.insert("10.1.0.0/16", "b");
  assert.deepEqual(
    table.toArray().map((route) => route.prefix),
    ["10.0.0.0/8", "10.1.0.0/16", "192.0.2.0/24"],
  );
  const iterator = table[Symbol.iterator]();
  assert.equal(iterator.next().value?.prefix, "10.0.0.0/8");
  table.insert("172.16.0.0/12", "d");
  assert.throws(() => iterator.next(), ConcurrentModificationError);
});

test("IPv4 and IPv6 address parsing and formatting are canonical", () => {
  assert.equal(parseAddress("10.0.0.1", "ipv4"), 0x0a000001n);
  assert.equal(formatAddress(0x0a000001n, "ipv4"), "10.0.0.1");
  assert.equal(parseCidr("10.1.2.3/8", "ipv4").prefix, "10.0.0.0/8");

  const ipv6 = parseAddress("2001:0DB8:0000:0000:0000:0000:0000:0001", "ipv6");
  assert.equal(formatAddress(ipv6, "ipv6"), "2001:db8::1");
  assert.equal(parseAddress("2001:db8::1", "ipv6"), ipv6);
  assert.equal(parseAddress("::", "ipv6"), 0n);
  assert.equal(formatAddress(0n, "ipv6"), "::");
  assert.equal(formatAddress(1n, "ipv6"), "::1");
  assert.equal(formatAddress((1n << 128n) - 1n, "ipv6"), "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff");
  assert.equal(parseAddress("::ffff:192.0.2.1", "ipv6"), 0xffffc0000201n);
  assert.equal(parseCidr("2001:db8:1::1/33", "ipv6").prefix, "2001:db8::/33");
});

test("invalid hosts, prefixes, lengths, and families throw typed errors", () => {
  for (const address of ["10.0.0", "10.0.0.256", "010.0.0.1", "10.0.0.1.2"]) {
    assert.throws(() => parseAddress(address, "ipv4"), (error: unknown) => {
      return error instanceof TypeError || error instanceof RangeError;
    });
  }
  for (const address of ["1:2:3", "1::2::3", "gggg::1", "1:2:3:4:5:6:7:8:9"]) {
    assert.throws(() => parseAddress(address, "ipv6"), TypeError);
  }
  for (const prefix of ["10.0.0.0", "10.0.0.0/", "10.0.0.0/33", "10.0.0.0/-1", "10.0.0.0/8/9"]) {
    assert.throws(() => parseCidr(prefix, "ipv4"), (error: unknown) => {
      return error instanceof TypeError || error instanceof RangeError;
    });
  }
  assert.throws(() => new RoutingTable({ family: "ipv5" as IpFamily }), TypeError);
  assert.throws(
    () => new RoutingTable({ structure: "radix" as RoutingStructure }),
    TypeError,
  );
  const table = new RoutingTable({ family: "ipv4" });
  assert.throws(() => table.insert("10.0.0.0/8", undefined as never), TypeError);
  assert.throws(() => table.lookup("2001:db8::1"), TypeError);
});

test("engine options are validated and selectable", () => {
  const multibit = new RoutingTable<string>({
    family: "ipv4",
    structure: "multibit",
    stride: 4,
  });
  multibit.insert("10.0.0.0/8", "a").insert("10.1.0.0/16", "b");
  assert.equal(multibit.lookup("10.1.2.3"), "b");
  assert.equal(multibit.validate(), true);

  const lc = new RoutingTable<string>({
    family: "ipv4",
    structure: "lc-trie",
    maxBranch: 4,
    fillFactor: 0.75,
  });
  lc.insert("0.0.0.0/0", "default").insert("10.0.0.0/8", "a");
  assert.equal(lc.lookup("10.1.2.3"), "a");
  assert.equal(lc.lookup("192.0.2.1"), "default");
  assert.equal(lc.validate(), true);

  const lulea = new RoutingTable<string>({
    family: "ipv4",
    structure: "lulea",
    strides: [8, 8, 8, 8],
  });
  lulea.insert("10.0.0.0/8", "a").insert("10.1.0.0/16", "b");
  assert.equal(lulea.lookup("10.1.2.3"), "b");
  assert.equal(lulea.validate(), true);

  assert.throws(
    () => new RoutingTable({ family: "ipv4", structure: "multibit", stride: 0 }),
    RangeError,
  );
  assert.throws(
    () => new RoutingTable({ family: "ipv4", structure: "lulea", strides: [8, 8] }),
    RangeError,
  );
  assert.throws(
    () =>
      new RoutingTable({
        family: "ipv4",
        structure: "lc-trie",
        fillFactor: 0,
      }),
    RangeError,
  );
});

function referenceLongest(
  model: ReadonlyMap<string, { address: bigint; length: number; nextHop: string }>,
  address: bigint,
  width: number,
): string | undefined {
  let best: { length: number; nextHop: string } | undefined;
  for (const entry of model.values()) {
    const shift = BigInt(width - entry.length);
    if (address >> shift === entry.address >> shift) {
      if (best === undefined || entry.length > best.length) {
        best = entry;
      }
    }
  }
  return best?.nextHop;
}

function runDifferential(
  family: IpFamily,
  width: number,
  seed: number,
  steps: number,
): void {
  const random = seeded(seed);
  const tables = structures.map(
    (structure) => new RoutingTable<string>({ family, structure }),
  );
  const model = new Map<
    string,
    { address: bigint; length: number; nextHop: string }
  >();
  const prefixFor = (address: bigint, length: number): string => {
    const mask = maskAddress(address, length, width);
    return `${formatAddress(mask, family)}/${length}`;
  };

  for (let step = 0; step < steps; step++) {
    const operation = random();
    if (operation < 0.45 || model.size === 0) {
      const length = randomInt(random, width + 1);
      let address = 0n;
      for (let bit = 0; bit < width; bit++) {
        address = (address << 1n) | (random() < 0.5 ? 0n : 1n);
      }
      const nextHop = `hop${step}`;
      const prefix = prefixFor(address, length);
      model.set(prefix, {
        address: maskAddress(address, length, width),
        length,
        nextHop,
      });
      for (const table of tables) {
        table.insert(prefix, nextHop);
      }
    } else if (operation < 0.62) {
      const prefixes = [...model.keys()];
      const prefix = prefixes[randomInt(random, prefixes.length)] as string;
      model.delete(prefix);
      for (const table of tables) {
        assert.equal(table.delete(prefix), true);
      }
    } else {
      let address = 0n;
      for (let bit = 0; bit < width; bit++) {
        address = (address << 1n) | (random() < 0.5 ? 0n : 1n);
      }
      const expected = referenceLongest(model, address, width);
      for (const table of tables) {
        assert.equal(
          table.lookup(formatAddress(address, family)),
          expected,
          `${family} ${table.structure} lookup at step ${step}`,
        );
        assert.equal(
          table.lookupRoute(formatAddress(address, family))?.nextHop,
          expected,
        );
      }
    }
    for (const table of tables) {
      assert.equal(
        table.validate(),
        true,
        `${family} ${table.structure} invalid at step ${step}`,
      );
      assert.equal(table.size, model.size);
    }
  }
}

test("all engines match a brute-force longest-prefix model on IPv4", () => {
  runDifferential("ipv4", 32, 0x1c4e, 650);
});

test("all engines match a brute-force longest-prefix model on IPv6", () => {
  runDifferential("ipv6", 128, 0x61c0, 350);
});

test("serialization round-trips every engine and can reselect an engine", () => {
  for (const structure of structures) {
    const table = new RoutingTable<string>({ family: "ipv6", structure });
    table.insert("::/0", "default");
    table.insert("2001:db8::/32", "a");
    table.insert("2001:db8:1::/48", "b");
    table.insert("2001:db8:1:2::/64", "c");
    const expectedEntries = table.toArray();
    const restored = RoutingTable.deserialize<string>(table.serialize());
    assert.equal(restored.family, "ipv6");
    assert.equal(restored.structure, structure);
    assert.equal(restored.size, table.size);
    assert.deepEqual(restored.toArray(), expectedEntries);
    assert.equal(restored.lookup("2001:db8:1:2::1"), "c");
    assert.equal(restored.lookup("2001:db8:9::1"), "a");
    assert.equal(restored.lookup("2001:db9::1"), "default");
    assert.equal(restored.validate(), true);

    const reselected = RoutingTable.deserialize<string>(table.serialize(), {
      structure: "binary-trie",
    });
    assert.equal(reselected.structure, "binary-trie");
    assert.equal(reselected.lookup("2001:db8:1:2::1"), "c");
    assert.equal(reselected.validate(), true);
  }
});

test("deserialization rejects malformed and duplicate payloads", () => {
  const table = new RoutingTable<string>({ family: "ipv4" });
  table.insert("10.0.0.0/8", "a");
  const parsed = JSON.parse(table.serialize()) as Record<string, unknown>;
  assert.throws(() => RoutingTable.deserialize({ ...parsed, family: "ipv6" }), TypeError);
  assert.throws(
    () =>
      RoutingTable.deserialize({
        type: "RoutingTable",
        version: 1,
        family: "ipv4",
        structure: "binary-trie",
        options: {},
        entries: [["10.0.0.0/8", "a"], ["10.1.2.3/8", "b"]],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      RoutingTable.deserialize({
        type: "RoutingTable",
        version: 1,
        family: "ipv4",
        structure: "binary-trie",
        options: {},
        entries: [["10.0.0.0/8", undefined]],
      }),
    TypeError,
  );
});

test("generic next-hop values and route entries are preserved", () => {
  type Hop = { iface: string; metric: number };
  const table = new RoutingTable<Hop>({ family: "ipv4", structure: "lc-trie" });
  const first: Hop = { iface: "eth0", metric: 10 };
  const second: Hop = { iface: "eth1", metric: 20 };
  table.insert("10.0.0.0/8", first);
  table.insert("10.1.0.0/16", second);
  assert.equal(table.lookup("10.1.2.3"), second);
  assert.equal(table.lookup("10.2.0.1"), first);
  const entry: RouteEntry<Hop> | undefined = table.lookupRoute("10.1.2.3");
  assert.deepEqual(entry, {
    prefix: "10.1.0.0/16",
    address: 0x0a010000n,
    length: 16,
    nextHop: second,
  });
});
