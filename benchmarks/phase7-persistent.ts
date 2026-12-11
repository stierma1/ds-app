import {
  FullyPersistentMap,
  PartiallyPersistentMap,
  PersistentDeque,
  PersistentList,
  PersistentMap,
  PersistentVector,
} from "../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function randomInt(random: () => number, min: number, max: number): number {
  return min + Math.floor(random() * (max - min + 1));
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function run(): void {
  const random = seeded(0x28_0007);
  const count = 100_000;
  let sink = 0;

  console.log("\nPart 28 persistent structures");

  let list = PersistentList.empty<number>();
  const listPushMs = milliseconds(() => {
    for (let value = 0; value < count; value++) {
      list = list.push(value);
    }
  });
  const listReadMs = milliseconds(() => {
    for (let index = 0; index < 10_000; index++) {
      sink += list.get(randomInt(random, 0, count - 1)) ?? 0;
    }
  });
  const listValidateMs = milliseconds(() => {
    if (list.validate() !== true) {
      throw new Error("PersistentList failed validation");
    }
  });
  const listPopMs = milliseconds(() => {
    for (let index = 0; index < count; index++) {
      list = list.pop();
    }
  });
  console.log(`\nPersistentList n=${count}, 10k random gets, sink=${sink % 7}`);
  console.table([
    {
      "push ms": listPushMs.toFixed(1),
      "get ms": listReadMs.toFixed(1),
      "pop all ms": listPopMs.toFixed(1),
      "validate ms": listValidateMs.toFixed(1),
    },
  ]);

  let vector = PersistentVector.empty<number>();
  const vectorPushMs = milliseconds(() => {
    for (let value = 0; value < count; value++) {
      vector = vector.push(value);
    }
  });
  const vectorGetMs = milliseconds(() => {
    for (let index = 0; index < 100_000; index++) {
      sink += vector.get(randomInt(random, 0, count - 1)) ?? 0;
    }
  });
  const vectorSetMs = milliseconds(() => {
    for (let index = 0; index < 10_000; index++) {
      vector = vector.set(randomInt(random, 0, count - 1), index);
    }
  });
  const vectorValidateMs = milliseconds(() => {
    if (vector.validate() !== true) {
      throw new Error("PersistentVector failed validation");
    }
  });
  const vectorPopMs = milliseconds(() => {
    for (let index = 0; index < count; index++) {
      vector = vector.pop();
    }
  });
  console.log(`\nPersistentVector n=${count}, 100k gets, 10k sets, sink=${sink % 7}`);
  console.table([
    {
      "push ms": vectorPushMs.toFixed(1),
      "get ms": vectorGetMs.toFixed(1),
      "set ms": vectorSetMs.toFixed(1),
      "pop all ms": vectorPopMs.toFixed(1),
      "validate ms": vectorValidateMs.toFixed(1),
    },
  ]);

  let deque = PersistentDeque.empty<number>();
  const dequePushMs = milliseconds(() => {
    for (let value = 0; value < count; value++) {
      deque =
        value % 2 === 0
          ? deque.pushFront(value)
          : deque.pushBack(value);
    }
  });
  const dequeReadMs = milliseconds(() => {
    for (let index = 0; index < 100_000; index++) {
      sink += deque.front() ?? 0;
      sink += deque.back() ?? 0;
    }
  });
  const dequeValidateMs = milliseconds(() => {
    if (deque.validate() !== true) {
      throw new Error("PersistentDeque failed validation");
    }
  });
  const dequePopMs = milliseconds(() => {
    for (let index = 0; index < count; index++) {
      deque = index % 2 === 0 ? deque.popFront() : deque.popBack();
    }
  });
  console.log(`\nPersistentDeque n=${count}, 100k endpoint reads, sink=${sink % 7}`);
  console.table([
    {
      "push ms": dequePushMs.toFixed(1),
      "front/back ms": dequeReadMs.toFixed(1),
      "pop all ms": dequePopMs.toFixed(1),
      "validate ms": dequeValidateMs.toFixed(1),
    },
  ]);

  // Worst-case checks: popping one old version repeatedly must not repeat an
  // O(n) rebuild, and ascending keys must not degrade the maps.
  let oneSided = PersistentDeque.empty<number>();
  for (let value = 0; value < count; value++) {
    oneSided = oneSided.pushFront(value);
  }
  const reusePops = 10_000;
  const dequeReuseMs = milliseconds(() => {
    for (let attempt = 0; attempt < reusePops; attempt++) {
      sink += oneSided.popBack().size;
    }
  });
  let ascendingMap = PersistentMap.empty<number, number>((left, right) => left - right);
  const ascendingSetMs = milliseconds(() => {
    for (let key = 0; key < count; key++) {
      ascendingMap = ascendingMap.set(key, key);
    }
  });
  console.log(`\nAdversarial patterns n=${count}, sink=${sink % 7}`);
  console.table([
    {
      "deque: popBack of one old version x10k ms": dequeReuseMs.toFixed(1),
      "map: ascending-key set ms": ascendingSetMs.toFixed(1),
    },
  ]);

  const keys = Array.from({ length: count }, (_, index) => index * 2 + 1);
  const probes = Array.from({ length: 100_000 }, () =>
    randomInt(random, 0, count * 2));
  let map = PersistentMap.empty<number, number>((left, right) => left - right);
  const mapBuildMs = milliseconds(() => {
    for (const key of keys) {
      map = map.set(key, key);
    }
  });
  const mapGetMs = milliseconds(() => {
    for (const key of probes) {
      sink += map.get(key) ?? 0;
    }
  });
  const mapRangeMs = milliseconds(() => {
    for (const [, value] of map.range(10_000, 20_000)) {
      sink += value;
    }
  });
  const mapValidateMs = milliseconds(() => {
    if (map.validate() !== true) {
      throw new Error("PersistentMap failed validation");
    }
  });
  const mapDeleteMs = milliseconds(() => {
    for (let index = 0; index < keys.length; index += 2) {
      map = map.delete(keys[index] as number);
    }
  });
  console.log(`\nPersistentMap n=${count}, 100k gets, range [10k, 20k], sink=${sink % 7}`);
  console.table([
    {
      "build ms": mapBuildMs.toFixed(1),
      "get ms": mapGetMs.toFixed(1),
      "range ms": mapRangeMs.toFixed(1),
      "delete half ms": mapDeleteMs.toFixed(1),
      "validate ms": mapValidateMs.toFixed(1),
    },
  ]);

  const versionCount = 20_000;
  const partial = new PartiallyPersistentMap<number, number>(
    (left, right) => left - right,
  );
  const partialSetMs = milliseconds(() => {
    for (let version = 0; version < versionCount; version++) {
      partial.set(
        randomInt(random, 0, 1000),
        version,
      );
    }
  });
  const partialReadMs = milliseconds(() => {
    for (let index = 0; index < 50_000; index++) {
      sink += partial.get(
        randomInt(random, 0, 1000),
        randomInt(random, 0, partial.latest),
      ) ?? 0;
    }
  });
  console.log(
    `\nPartiallyPersistentMap versions=${versionCount}, 50k historical reads, sink=${sink % 7}`,
  );
  console.table([
    {
      "set ms": partialSetMs.toFixed(1),
      "historical get ms": partialReadMs.toFixed(1),
      "versions": partial.versionCount,
    },
  ]);

  const full = new FullyPersistentMap<number, number>(
    (left, right) => left - right,
  );
  const fullSetMs = milliseconds(() => {
    for (let version = 0; version < versionCount; version++) {
      full.set(
        randomInt(random, 0, 1000),
        version,
        randomInt(random, 0, full.latest),
      );
    }
  });
  const fullReadMs = milliseconds(() => {
    for (let index = 0; index < 50_000; index++) {
      sink += full.get(
        randomInt(random, 0, 1000),
        randomInt(random, 0, full.latest),
      ) ?? 0;
    }
  });
  console.log(
    `\nFullyPersistentMap versions=${versionCount}, branching updates, 50k reads, sink=${sink % 7}`,
  );
  console.table([
    {
      "branching set ms": fullSetMs.toFixed(1),
      "historical get ms": fullReadMs.toFixed(1),
      "versions": full.versionCount,
    },
  ]);

  const smallPartial = new PartiallyPersistentMap<number, number>(
    (left, right) => left - right,
  );
  for (let version = 0; version < 200; version++) {
    smallPartial.set(version % 50, version);
  }
  const versionedValidateMs = milliseconds(() => {
    if (smallPartial.validate() !== true) {
      throw new Error("PartiallyPersistentMap failed validation");
    }
  });
  const serializeMs = milliseconds(() => {
    smallPartial.serialize();
  });
  console.log("\nVersioned map validation (200 versions)");
  console.table([
    {
      "validate ms": versionedValidateMs.toFixed(1),
      "serialize ms": serializeMs.toFixed(1),
    },
  ]);
}

run();
