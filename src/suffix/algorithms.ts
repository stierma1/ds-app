/**
 * Suffix-array and LCP construction. Every function here works on integer codes whose final
 * element is a unique smallest sentinel `0`; callers map code units to positive ranks first.
 */

/** O(n): SA-IS over codes that end in a unique smallest sentinel. Returns every start including it. */
export function buildSuffixArraySais(codes: Int32Array): Int32Array {
  if (codes.length === 0) {
    return new Int32Array(0);
  }
  let upper = 0;
  for (let index = 0; index < codes.length; index++) {
    const value = codes[index] as number;
    if (value > upper) {
      upper = value;
    }
  }
  return Int32Array.from(saIs(Array.from(codes), upper));
}

/**
 * O(n log n): prefix doubling with two stable counting-sort passes per round. Returns every start
 * including the sentinel.
 */
export function buildSuffixArrayDoubling(codes: Int32Array): Int32Array {
  const n = codes.length;
  const sa = new Int32Array(n);
  if (n === 0) {
    return sa;
  }
  for (let index = 0; index < n; index++) {
    sa[index] = index;
  }
  let upper = 0;
  for (let index = 0; index < n; index++) {
    const value = codes[index] as number;
    if (value > upper) {
      upper = value;
    }
  }
  const rank = new Int32Array(n);
  rank.set(codes);
  let classes = upper + 1;
  const secondKey = new Int32Array(n);
  const firstKey = new Int32Array(n);
  const sorted = new Int32Array(n);
  const nextRank = new Int32Array(n);

  for (let width = 1; width < n; width *= 2) {
    for (let index = 0; index < n; index++) {
      secondKey[index] =
        index + width < n ? (rank[index + width] as number) + 1 : 0;
      firstKey[index] = (rank[index] as number) + 1;
    }
    countingSort(sa, secondKey, classes, sorted);
    countingSort(sorted, firstKey, classes, sa);

    let nextClasses = 1;
    nextRank[sa[0] as number] = 0;
    for (let index = 1; index < n; index++) {
      const previous = sa[index - 1] as number;
      const current = sa[index] as number;
      const previousSecond =
        previous + width < n ? (rank[previous + width] as number) : -1;
      const currentSecond =
        current + width < n ? (rank[current + width] as number) : -1;
      if (
        rank[previous] !== rank[current] ||
        previousSecond !== currentSecond
      ) {
        nextClasses++;
      }
      nextRank[current] = nextClasses - 1;
    }
    rank.set(nextRank);
    classes = nextClasses;
    if (classes === n) {
      break;
    }
  }
  return sa;
}

/** O(n): Kasai LCP over an implied code array; `lcp[0]` is zero by convention. */
export function kasaiLcp(codes: Int32Array, suffixArray: Int32Array): Int32Array {
  const n = suffixArray.length;
  const lcp = new Int32Array(n);
  if (n === 0) {
    return lcp;
  }
  const rank = new Int32Array(n);
  for (let index = 0; index < n; index++) {
    rank[suffixArray[index] as number] = index;
  }
  let matched = 0;
  for (let start = 0; start < n; start++) {
    const position = rank[start] as number;
    if (position === 0) {
      matched = 0;
      continue;
    }
    const other = suffixArray[position - 1] as number;
    while (
      start + matched < n &&
      other + matched < n &&
      codes[start + matched] === codes[other + matched]
    ) {
      matched++;
    }
    lcp[position] = matched;
    if (matched > 0) {
      matched--;
    }
  }
  return lcp;
}

/** O(n + maxKey): stable counting sort of `input` by the per-position key into `output`. */
function countingSort(
  input: Int32Array,
  key: Int32Array,
  maxKey: number,
  output: Int32Array,
): void {
  const counts = new Int32Array(maxKey + 1);
  for (let index = 0; index < input.length; index++) {
    counts[key[index] as number] = (counts[key[index] as number] as number) + 1;
  }
  let offset = 0;
  for (let value = 0; value <= maxKey; value++) {
    const count = counts[value] as number;
    counts[value] = offset;
    offset += count;
  }
  for (let index = 0; index < input.length; index++) {
    const item = input[index] as number;
    const position = counts[key[item] as number] as number;
    output[position] = item;
    counts[key[item] as number] = position + 1;
  }
}

function saIs(s: number[], upper: number): number[] {
  const n = s.length;
  if (n === 0) {
    return [];
  }
  if (n === 1) {
    return [0];
  }
  if (n === 2) {
    return (s[0] as number) < (s[1] as number) ? [0, 1] : [1, 0];
  }

  const sa = new Int32Array(n);
  const isS = new Uint8Array(n);
  isS[n - 1] = 1;
  for (let index = n - 2; index >= 0; index--) {
    const current = s[index] as number;
    const next = s[index + 1] as number;
    isS[index] = current === next ? (isS[index + 1] as number) : current < next ? 1 : 0;
  }

  const sumL = new Int32Array(upper + 2);
  const sumS = new Int32Array(upper + 2);
  for (let index = 0; index < n; index++) {
    const value = s[index] as number;
    if (isS[index] === 1) {
      sumL[value + 1] = (sumL[value + 1] as number) + 1;
    } else {
      sumS[value] = (sumS[value] as number) + 1;
    }
  }
  for (let value = 0; value <= upper; value++) {
    sumS[value] = (sumS[value] as number) + (sumL[value] as number);
    if (value < upper) {
      sumL[value + 1] = (sumL[value + 1] as number) + (sumS[value] as number);
    }
  }

  const buffer = new Int32Array(upper + 2);
  const induce = (lms: number[]): void => {
    sa.fill(-1);
    buffer.set(sumS);
    for (const start of lms) {
      if (start < n) {
        const value = s[start] as number;
        sa[buffer[value] as number] = start;
        buffer[value] = (buffer[value] as number) + 1;
      }
    }
    buffer.set(sumL);
    const last = s[n - 1] as number;
    sa[buffer[last] as number] = n - 1;
    buffer[last] = (buffer[last] as number) + 1;
    for (let index = 0; index < n; index++) {
      const start = sa[index] as number;
      if (start >= 1 && isS[start - 1] === 0) {
        const value = s[start - 1] as number;
        sa[buffer[value] as number] = start - 1;
        buffer[value] = (buffer[value] as number) + 1;
      }
    }
    buffer.set(sumL);
    for (let index = n - 1; index >= 0; index--) {
      const start = sa[index] as number;
      if (start >= 1 && isS[start - 1] === 1) {
        const value = s[start - 1] as number;
        buffer[value + 1] = (buffer[value + 1] as number) - 1;
        sa[buffer[value + 1] as number] = start - 1;
      }
    }
  };

  const lmsMap = new Int32Array(n + 1).fill(-1);
  let lmsCount = 0;
  for (let index = 1; index < n; index++) {
    if (isS[index - 1] === 0 && isS[index] === 1) {
      lmsMap[index] = lmsCount++;
    }
  }
  const lms: number[] = [];
  for (let index = 1; index < n; index++) {
    if (isS[index - 1] === 0 && isS[index] === 1) {
      lms.push(index);
    }
  }
  induce(lms);

  if (lmsCount > 0) {
    const sortedLms: number[] = [];
    for (let index = 0; index < n; index++) {
      const start = sa[index] as number;
      if (start >= 0 && (lmsMap[start] as number) !== -1) {
        sortedLms.push(start);
      }
    }
    const reduced = new Int32Array(lmsCount);
    let reducedUpper = 0;
    reduced[lmsMap[sortedLms[0] as number] as number] = 0;
    for (let index = 1; index < lmsCount; index++) {
      let left = sortedLms[index - 1] as number;
      let right = sortedLms[index] as number;
      const leftEnd =
        (lmsMap[left] as number) + 1 < lmsCount
          ? (lms[(lmsMap[left] as number) + 1] as number)
          : n;
      const rightEnd =
        (lmsMap[right] as number) + 1 < lmsCount
          ? (lms[(lmsMap[right] as number) + 1] as number)
          : n;
      let same = true;
      if (leftEnd - left !== rightEnd - right) {
        same = false;
      } else {
        while (left < leftEnd) {
          if (s[left] !== s[right]) {
            break;
          }
          left++;
          right++;
        }
        if (left === n || s[left] !== s[right]) {
          same = false;
        }
      }
      if (!same) {
        reducedUpper++;
      }
      reduced[lmsMap[sortedLms[index] as number] as number] = reducedUpper;
    }
    const reducedSa = saIs(Array.from(reduced), reducedUpper);
    for (let index = 0; index < lmsCount; index++) {
      sortedLms[index] = lms[reducedSa[index] as number] as number;
    }
    induce(sortedLms);
  }

  return Array.from(sa);
}
