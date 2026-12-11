import {
  BalancedParenthesesTree,
  EliasFanoSequence,
  LoudsTree,
  RankSelectBitVector,
  WaveletMatrix,
  WaveletTree,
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
  const random = seeded(0x26_0007);
  console.log("\nPart 26 succinct structures");

  const bitLength = 1_000_000;
  const bits = new Uint8Array(bitLength);
  for (let index = 0; index < bitLength; index++) {
    bits[index] = random() < 0.35 ? 1 : 0;
  }
  let bitVector!: RankSelectBitVector;
  const bitBuildMs = milliseconds(() => {
    bitVector = RankSelectBitVector.fromBits(bits);
  });
  const bitQueries = 200_000;
  const ranks = Array.from({ length: bitQueries }, () =>
    randomInt(random, 0, bitLength));
  const selects = Array.from({ length: bitQueries }, () =>
    randomInt(random, 0, bitVector.ones - 1));
  let sink = 0;
  const rankMs = milliseconds(() => {
    for (const index of ranks) {
      sink += bitVector.rank(index, 1);
    }
  });
  const selectMs = milliseconds(() => {
    for (const k of selects) {
      sink += bitVector.select(k, 1) as number;
    }
  });
  const getMs = milliseconds(() => {
    for (const index of ranks) {
      sink += bitVector.get(index);
    }
  });
  const bitValidateMs = milliseconds(() => {
    if (bitVector.validate() !== true) {
      throw new Error("RankSelectBitVector failed validation");
    }
  });
  console.log(`\nRankSelectBitVector n=${bitLength}, ${bitQueries} queries each, sink=${sink % 7}`);
  console.table([
    {
      "build ms": bitBuildMs.toFixed(1),
      "rank ms": rankMs.toFixed(1),
      "select ms": selectMs.toFixed(1),
      "get ms": getMs.toFixed(1),
      "validate ms": bitValidateMs.toFixed(1),
      "bits/n": (bitVector.bitSize / bitLength).toFixed(2),
    },
  ]);

  const efCount = 200_000;
  const efValues = new Array<number>(efCount);
  let cursor = 0;
  for (let index = 0; index < efCount; index++) {
    cursor += randomInt(random, 1, 50);
    efValues[index] = cursor;
  }
  const universe = cursor + 1;
  let sequence!: EliasFanoSequence;
  const efBuildMs = milliseconds(() => {
    sequence = EliasFanoSequence.fromSequence(efValues, universe);
  });
  const efQueries = 100_000;
  const efIndexes = Array.from({ length: efQueries }, () =>
    randomInt(random, 0, efCount - 1));
  const efProbes = Array.from({ length: efQueries }, () =>
    randomInt(random, 0, universe - 1));
  const efGetMs = milliseconds(() => {
    for (const index of efIndexes) {
      sink += sequence.get(index);
    }
  });
  const efSelectMs = milliseconds(() => {
    for (const index of efIndexes) {
      sink += sequence.select(index) as number;
    }
  });
  const efRankMs = milliseconds(() => {
    for (const value of efProbes) {
      sink += sequence.rank(value);
    }
  });
  const efLowerMs = milliseconds(() => {
    for (const value of efProbes) {
      sink += sequence.lowerBound(value);
    }
  });
  const efValidateMs = milliseconds(() => {
    if (sequence.validate() !== true) {
      throw new Error("EliasFanoSequence failed validation");
    }
  });
  console.log(`\nEliasFanoSequence m=${efCount}, U=${universe}, ${efQueries} queries each, sink=${sink % 7}`);
  console.table([
    {
      "build ms": efBuildMs.toFixed(1),
      "get ms": efGetMs.toFixed(1),
      "select ms": efSelectMs.toFixed(1),
      "rank ms": efRankMs.toFixed(1),
      "lowerBound ms": efLowerMs.toFixed(1),
      "validate ms": efValidateMs.toFixed(1),
      "bits/value": (sequence.bitSize / efCount).toFixed(2),
    },
  ]);

  const waveletLength = 200_000;
  const alphabetSize = 65_536;
  const symbols = new Array<number>(waveletLength);
  for (let index = 0; index < waveletLength; index++) {
    symbols[index] = randomInt(random, 0, alphabetSize - 1);
  }
  const waveletRanges = Array.from({ length: 50_000 }, () => {
    const lo = randomInt(random, 0, waveletLength - 1);
    const hi = randomInt(random, lo + 1, waveletLength);
    return { lo, hi } as const;
  });
  const waveletProbes = Array.from({ length: 50_000 }, () => ({
    symbol: randomInt(random, 0, alphabetSize - 1),
    index: randomInt(random, 0, waveletLength),
  }));

  for (const [name, Constructor] of [
    ["WaveletTree", WaveletTree],
    ["WaveletMatrix", WaveletMatrix],
  ] as const) {
    let wavelet!: WaveletTree | WaveletMatrix;
    const buildMs = milliseconds(() => {
      wavelet = Constructor.fromSequence(symbols, alphabetSize);
    });
    const accessMs = milliseconds(() => {
      for (const range of waveletRanges) {
        sink += wavelet.access(range.lo);
      }
    });
    const rankMsWavelet = milliseconds(() => {
      for (const probe of waveletProbes) {
        sink += wavelet.rank(probe.symbol, probe.index);
      }
    });
    const selectMsWavelet = milliseconds(() => {
      for (const probe of waveletProbes) {
        sink += wavelet.select(probe.symbol, 0) ?? 0;
      }
    });
    const quantileMs = milliseconds(() => {
      for (const range of waveletRanges) {
        sink += wavelet.quantile(range.lo, range.hi, 0);
      }
    });
    const rangeCountMs = milliseconds(() => {
      for (const range of waveletRanges) {
        sink += wavelet.rangeCount(range.lo, range.hi, 1000, 2000);
      }
    });
    const validateMs = milliseconds(() => {
      if (wavelet.validate() !== true) {
        throw new Error(`${name} failed validation`);
      }
    });
    console.log(`\n${name} n=${waveletLength}, σ=${alphabetSize}, sink=${sink % 7}`);
    console.table([
      {
        "build ms": buildMs.toFixed(1),
        "access ms": accessMs.toFixed(1),
        "rank ms": rankMsWavelet.toFixed(1),
        "select ms": selectMsWavelet.toFixed(1),
        "quantile ms": quantileMs.toFixed(1),
        "rangeCount ms": rangeCountMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
        "bits/symbol": (wavelet.bitSize / waveletLength).toFixed(2),
      },
    ]);
  }

  const treeSize = 100_000;
  const parents = new Array<number>(treeSize);
  parents[0] = -1;
  for (let node = 1; node < treeSize; node++) {
    parents[node] = randomInt(random, 0, node - 1);
  }
  const treeQueries = 100_000;
  const treeNodes = Array.from({ length: treeQueries }, () =>
    randomInt(random, 0, treeSize - 1));
  const treePairs = Array.from({ length: 20_000 }, () =>
    [
      randomInt(random, 0, treeSize - 1),
      randomInt(random, 0, treeSize - 1),
    ] as const);

  let braces!: BalancedParenthesesTree;
  const bracesBuildMs = milliseconds(() => {
    braces = BalancedParenthesesTree.fromParentArray(parents);
  });
  const bracesParentMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += braces.parent(node) ?? 0;
    }
  });
  const bracesChildMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += braces.firstChild(node) ?? 0;
    }
  });
  const bracesSiblingMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += braces.nextSibling(node) ?? 0;
    }
  });
  const bracesDepthMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += braces.depth(node);
    }
  });
  const bracesSubtreeMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += braces.subtreeSize(node);
    }
  });
  const bracesLcaMs = milliseconds(() => {
    for (const pair of treePairs) {
      sink += braces.lca(pair[0], pair[1]);
    }
  });
  if (braces.validate() !== true) {
    throw new Error("BalancedParenthesesTree failed validation");
  }

  let louds!: LoudsTree;
  const loudsBuildMs = milliseconds(() => {
    louds = LoudsTree.fromParentArray(parents);
  });
  const loudsParentMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += louds.parent(node) ?? 0;
    }
  });
  const loudsChildMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += louds.firstChild(node) ?? 0;
    }
  });
  const loudsSiblingMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += louds.nextSibling(node) ?? 0;
    }
  });
  const loudsDegreeMs = milliseconds(() => {
    for (const node of treeNodes) {
      sink += louds.degree(node);
    }
  });
  if (louds.validate() !== true) {
    throw new Error("LoudsTree failed validation");
  }

  console.log(`\nSuccinct trees n=${treeSize}, ${treeQueries} navigation queries, ${treePairs.length} lca pairs, sink=${sink % 7}`);
  console.table([
    {
      structure: "BalancedParenthesesTree",
      "build ms": bracesBuildMs.toFixed(1),
      "parent ms": bracesParentMs.toFixed(1),
      "firstChild ms": bracesChildMs.toFixed(1),
      "nextSibling ms": bracesSiblingMs.toFixed(1),
      "depth ms": bracesDepthMs.toFixed(1),
      "subtreeSize ms": bracesSubtreeMs.toFixed(1),
      "lca ms": bracesLcaMs.toFixed(1),
      "bits/node": (braces.bitSize / treeSize).toFixed(2),
    },
    {
      structure: "LoudsTree",
      "build ms": loudsBuildMs.toFixed(1),
      "parent ms": loudsParentMs.toFixed(1),
      "firstChild ms": loudsChildMs.toFixed(1),
      "nextSibling ms": loudsSiblingMs.toFixed(1),
      "depth ms": "-",
      "subtreeSize ms": "-",
      "lca ms": "-",
      "bits/node": (louds.bitSize / treeSize).toFixed(2),
    },
  ]);
  console.log(`\nLouds degree queries: ${loudsDegreeMs.toFixed(1)} ms`);
}

run();
