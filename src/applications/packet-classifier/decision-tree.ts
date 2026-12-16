import { EngineBase } from "./engine-base.ts";
import { isBetterRule, packetMatchesRule } from "./fields.ts";
import type {
  CompiledRule,
  NormalizedPacket,
  PacketStructure,
} from "./types.ts";

interface DecisionOptions {
  readonly binth: number;
  readonly maxDepth: number;
  readonly maxCuts: number;
  readonly maxChildren: number;
  readonly spfac: number;
}

class DecisionNode<V> {
  readonly lo: readonly bigint[];
  readonly hi: readonly bigint[];
  readonly dims: readonly number[];
  readonly cuts: readonly number[];
  readonly childWidths: readonly bigint[];
  readonly children: ReadonlyArray<DecisionNode<V> | null>;
  readonly rules: readonly CompiledRule<V>[] | null;

  constructor(
    lo: readonly bigint[],
    hi: readonly bigint[],
    dims: readonly number[],
    cuts: readonly number[],
    childWidths: readonly bigint[],
    children: ReadonlyArray<DecisionNode<V> | null>,
    rules: readonly CompiledRule<V>[] | null,
  ) {
    this.lo = lo;
    this.hi = hi;
    this.dims = dims;
    this.cuts = cuts;
    this.childWidths = childWidths;
    this.children = children;
    this.rules = rules;
  }
}

interface Partition<V> {
  readonly dims: readonly number[];
  readonly cuts: readonly number[];
  readonly childWidths: readonly bigint[];
  readonly childRules: ReadonlyArray<readonly CompiledRule<V>[]>;
  readonly totalCopies: number;
  readonly maxChild: number;
  readonly minNonEmpty: number;
}

interface CutChoice<V> extends Partition<V> {
  readonly score: number;
}

/**
 * HiCuts / HyperCuts decision-tree engine (static).
 *
 * The five-dimensional header space is partitioned recursively into axis-aligned boxes by equal
 * cuts. Rules that overlap a child box are copied into that child (rule replication is the cost
 * paid for shorter paths). Recursion stops when a node holds at most `binth` rules, reaches
 * `maxDepth`, or no cut makes progress; the node then stores its rules for a linear scan.
 *
 * - **HiCuts** cuts one dimension at a time, trying cut counts `2..maxCuts` on each of the five
 *   dimensions and picking the candidate with the best space-factor score
 *   `maxChildSize + totalRuleCopies / spfac` (smaller is better; a score improvement requires the
 *   largest child to become strictly smaller than the parent rule list).
 * - **HyperCuts** starts with no cuts and greedily adds or increments cuts on several dimensions
 *   at once while the product of cuts stays within `maxChildren`, accepting the cut vector with
 *   the best score. Region bounds are recomputed from the parent cuts, so lookup follows one
 *   mixed-radix child index per node.
 *
 * Performance (`N` rules, `d = 5`, `b = binth`, `k = maxCuts`/`maxChildren`):
 * - Build/rebuild: heuristic, rule-set dependent. Each node evaluates a small family of cut
 *   vectors and physically copies each overlapping rule into every child it overlaps; the bound
 *   is O(number of tree nodes · candidate cuts · N · k^d) worst case, practical builds are much
 *   smaller because of `binth` and the cut budget.
 * - Lookup: O(tree depth · d) bigint arithmetic plus a linear scan of at most `binth` rules in
 *   the reached leaf (unless recursion stopped early at maxDepth/no-progress, where the leaf can
 *   hold more rules). This is the short walk plus small scan described by the HiCuts design.
 * - Space: O(total rule copies across nodes); overlapping wildcard-heavy rules can replicate
 *   heavily, while disjoint rules stay close to O(N · depth). Updates are static: any update
 *   marks the tree dirty and the next lookup rebuilds in O(build).
 */
export class DecisionTreeEngine<V> extends EngineBase<V> {
  readonly structure: PacketStructure;
  private readonly widths: readonly number[];
  private readonly options: DecisionOptions;
  private root: DecisionNode<V> | null = null;

  constructor(
    structure: "hicuts" | "hypercuts",
    widths: readonly number[],
    options: DecisionOptions,
  ) {
    super();
    this.structure = structure;
    this.widths = widths.slice();
    this.options = options;
  }

  protected override get isStatic(): boolean {
    return true;
  }

  protected override buildLayout(): void {
    const rules = [...this._rules.values()];
    if (rules.length === 0) {
      this.root = null;
      return;
    }
    const lo = this.widths.map(() => 0n);
    const hi = this.widths.map(
      (width) => (1n << BigInt(width)) - 1n,
    );
    this.root = this.buildNode(rules, lo, hi, 0);
  }

  protected override lookupRule(
    packet: NormalizedPacket,
  ): CompiledRule<V> | undefined {
    let node: DecisionNode<V> | null = this.root;
    while (node !== null) {
      if (node.rules !== null) {
        let best: CompiledRule<V> | undefined;
        for (const rule of node.rules) {
          if (
            packetMatchesRule(rule, packet) &&
            isBetterRule(rule, best)
          ) {
            best = rule;
          }
        }
        return best;
      }
      let index = 0;
      let multiplier = 1;
      for (let j = 0; j < node.dims.length; j++) {
        const dim = node.dims[j] as number;
        const cuts = node.cuts[j] as number;
        const childWidth = node.childWidths[j] as bigint;
        let childIndex = Number(
          ((packet.coords[dim] as bigint) - (node.lo[dim] as bigint)) /
            childWidth,
        );
        if (childIndex < 0) {
          childIndex = 0;
        } else if (childIndex >= cuts) {
          childIndex = cuts - 1;
        }
        index += childIndex * multiplier;
        multiplier *= cuts;
      }
      const child = node.children[index];
      if (child === null || child === undefined) {
        return undefined;
      }
      node = child;
    }
    return undefined;
  }

  protected override clearLayout(): void {
    this.root = null;
  }

  protected override validateLayout(): true | string {
    if (this.root === null) {
      return this._rules.size === 0 ? true : "empty tree still has rules";
    }
    const seen = new Set<string>();
    let error: string | null = null;
    const walk = (node: DecisionNode<V>, depth: number): void => {
      if (error !== null) {
        return;
      }
      if (depth > this.options.maxDepth) {
        error = `tree exceeds maxDepth ${this.options.maxDepth}`;
        return;
      }
      if (node.lo.length !== 5 || node.hi.length !== 5) {
        error = "node bounds must have five fields";
        return;
      }
      for (let dim = 0; dim < 5; dim++) {
        const width = this.widths[dim] as number;
        if (
          (node.lo[dim] as bigint) < 0n ||
          (node.hi[dim] as bigint) >= (1n << BigInt(width)) ||
          (node.lo[dim] as bigint) > (node.hi[dim] as bigint)
        ) {
          error = `node has an invalid bound in field ${dim}`;
          return;
        }
      }
      if (node.rules !== null) {
        if (node.rules.length === 0) {
          error = "leaf has no rules";
          return;
        }
        for (const rule of node.rules) {
          const id = rule.entry.id;
          if (this._rules.get(id) !== rule) {
            error = `leaf references unknown rule ${id}`;
            return;
          }
          seen.add(id);
          for (let dim = 0; dim < 5; dim++) {
            if (
              (rule.lo[dim] as bigint) > (node.hi[dim] as bigint) ||
              (rule.hi[dim] as bigint) < (node.lo[dim] as bigint)
            ) {
              error = `leaf rule ${id} does not overlap its node in field ${dim}`;
              return;
            }
          }
        }
        if (node.dims.length !== 0 || node.children.length !== 0) {
          error = "leaf unexpectedly has cuts";
          return;
        }
        return;
      }
      if (
        node.dims.length === 0 ||
        node.dims.length !== node.cuts.length ||
        node.dims.length !== node.childWidths.length
      ) {
        error = "internal node has inconsistent cut metadata";
        return;
      }
      let product = 1;
      let previousDim = -1;
      for (let j = 0; j < node.dims.length; j++) {
        const dim = node.dims[j] as number;
        const cuts = node.cuts[j] as number;
        const childWidth = node.childWidths[j] as bigint;
        if (dim <= previousDim || dim < 0 || dim >= 5) {
          error = "internal node dims must be strictly increasing fields";
          return;
        }
        previousDim = dim;
        if (!Number.isInteger(cuts) || cuts < 2) {
          error = `internal node has invalid cut count ${cuts}`;
          return;
        }
        if (childWidth <= 0n) {
          error = "internal node has non-positive child width";
          return;
        }
        product *= cuts;
      }
      if (product !== node.children.length) {
        error = "child count does not match cut product";
        return;
      }
      let nonEmpty = 0;
      for (let index = 0; index < node.children.length; index++) {
        const child = node.children[index];
        if (child === null) {
          continue;
        }
        nonEmpty++;
        const expected = this.childBounds(node, index);
        for (let dim = 0; dim < 5; dim++) {
          if (
            (child.lo[dim] as bigint) !== (expected.lo[dim] as bigint) ||
            (child.hi[dim] as bigint) !== (expected.hi[dim] as bigint)
          ) {
            error = `child ${index} bounds do not match its cut region`;
            return;
          }
        }
        walk(child, depth + 1);
        if (error !== null) {
          return;
        }
      }
      if (nonEmpty < 2) {
        error = "internal node has fewer than two non-empty children";
      }
    };
    walk(this.root, 0);
    if (error !== null) {
      return error;
    }
    if (seen.size !== this._rules.size) {
      return `decision tree covers ${seen.size} of ${this._rules.size} rules`;
    }
    return true;
  }

  private buildNode(
    rules: readonly CompiledRule<V>[],
    lo: readonly bigint[],
    hi: readonly bigint[],
    depth: number,
  ): DecisionNode<V> {
    if (
      rules.length <= this.options.binth ||
      rules.length <= 1 ||
      depth >= this.options.maxDepth
    ) {
      return new DecisionNode<V>(lo, hi, [], [], [], [], rules.slice());
    }
    const choice = this.structure === "hicuts"
      ? this.chooseHiCuts(rules, lo, hi)
      : this.chooseHyperCuts(rules, lo, hi);
    if (choice === null) {
      return new DecisionNode<V>(lo, hi, [], [], [], [], rules.slice());
    }
    let childCount = 1;
    for (const count of choice.cuts) {
      childCount *= count;
    }
    const children: Array<DecisionNode<V> | null> = new Array(childCount).fill(
      null,
    );
    for (let index = 0; index < children.length; index++) {
      const childRules = choice.childRules[index] as readonly CompiledRule<V>[];
      if (childRules.length === 0) {
        continue;
      }
      const bounds = this.childBoundsFrom(
        lo,
        hi,
        choice.dims,
        choice.cuts,
        choice.childWidths,
        index,
      );
      children[index] = this.buildNode(
        childRules,
        bounds.lo,
        bounds.hi,
        depth + 1,
      );
    }
    return new DecisionNode<V>(
      lo,
      hi,
      choice.dims,
      choice.cuts,
      choice.childWidths,
      children,
      null,
    );
  }

  private chooseHiCuts(
    rules: readonly CompiledRule<V>[],
    lo: readonly bigint[],
    hi: readonly bigint[],
  ): CutChoice<V> | null {
    let best: CutChoice<V> | null = null;
    for (let dim = 0; dim < 5; dim++) {
      const span = (hi[dim] as bigint) - (lo[dim] as bigint) + 1n;
      let maxK = this.options.maxCuts;
      if (span <= BigInt(maxK)) {
        maxK = Number(span);
      }
      for (let cuts = 2; cuts <= maxK; cuts++) {
        const partition = this.partition(
          rules,
          lo,
          hi,
          [dim],
          [cuts],
        );
        if (partition.maxChild >= rules.length) {
          continue;
        }
        const score =
          partition.maxChild + partition.totalCopies / this.options.spfac;
        if (best === null || score < best.score - 1e-12) {
          best = { ...partition, score };
        }
      }
    }
    return best;
  }

  private chooseHyperCuts(
    rules: readonly CompiledRule<V>[],
    lo: readonly bigint[],
    hi: readonly bigint[],
  ): CutChoice<V> | null {
    const noCuts: Partition<V> = {
      dims: [],
      cuts: [],
      childWidths: [],
      childRules: [rules],
      totalCopies: rules.length,
      maxChild: rules.length,
      minNonEmpty: 1,
    };
    let currentDims: number[] = [];
    let currentCuts: number[] = [];
    let current: Partition<V> = noCuts;
    let currentScore = rules.length + rules.length / this.options.spfac;
    while (true) {
      let bestCandidate:
        | { partition: Partition<V>; score: number }
        | null = null;
      for (let dim = 0; dim < 5; dim++) {
        const existing = currentDims.indexOf(dim);
        const span = (hi[dim] as bigint) - (lo[dim] as bigint) + 1n;
        let maxK = this.options.maxCuts;
        if (span <= BigInt(maxK)) {
          maxK = Number(span);
        }
        const candidates: number[] = [];
        if (existing >= 0) {
          const nextCuts = (currentCuts[existing] as number) + 1;
          if (nextCuts <= maxK) {
            candidates.push(nextCuts);
          }
        } else {
          for (let cuts = 2; cuts <= maxK; cuts++) {
            candidates.push(cuts);
          }
        }
        for (const cuts of candidates) {
          let dims: number[];
          let perDimCuts: number[];
          if (existing >= 0) {
            dims = currentDims.slice();
            perDimCuts = currentCuts.slice();
            perDimCuts[existing] = cuts;
          } else {
            dims = currentDims.slice();
            perDimCuts = currentCuts.slice();
            let insertAt = 0;
            while (insertAt < dims.length && (dims[insertAt] as number) < dim) {
              insertAt++;
            }
            dims.splice(insertAt, 0, dim);
            perDimCuts.splice(insertAt, 0, cuts);
          }
          let product = 1;
          for (const count of perDimCuts) {
            product *= count;
          }
          if (product > this.options.maxChildren) {
            continue;
          }
          const partition = this.partition(rules, lo, hi, dims, perDimCuts);
          if (
            partition.maxChild >= rules.length ||
            partition.minNonEmpty < 2
          ) {
            continue;
          }
          const score =
            partition.maxChild + partition.totalCopies / this.options.spfac;
          if (
            bestCandidate === null ||
            score < bestCandidate.score - 1e-12
          ) {
            bestCandidate = { partition, score };
          }
        }
      }
      if (
        bestCandidate === null ||
        bestCandidate.score >= currentScore - 1e-12
      ) {
        break;
      }
      current = bestCandidate.partition;
      currentDims = current.dims.slice();
      currentCuts = current.cuts.slice();
      currentScore = bestCandidate.score;
    }
    if (current.dims.length === 0) {
      return null;
    }
    return { ...current, score: currentScore };
  }

  private partition(
    rules: readonly CompiledRule<V>[],
    lo: readonly bigint[],
    hi: readonly bigint[],
    dims: readonly number[],
    cuts: readonly number[],
  ): Partition<V> {
    const childWidths: bigint[] = [];
    let totalChildren = 1;
    for (let j = 0; j < dims.length; j++) {
      const dim = dims[j] as number;
      const span = (hi[dim] as bigint) - (lo[dim] as bigint) + 1n;
      const count = BigInt(cuts[j] as number);
      childWidths.push((span + count - 1n) / count);
      totalChildren *= cuts[j] as number;
    }
    const childRules: CompiledRule<V>[][] = new Array(totalChildren);
    for (let index = 0; index < totalChildren; index++) {
      childRules[index] = [];
    }
    let totalCopies = 0;
    let maxChild = 0;
    let minNonEmpty = Number.POSITIVE_INFINITY;
    for (const rule of rules) {
      const starts = new Array<number>(dims.length).fill(0);
      const ends = new Array<number>(dims.length).fill(-1);
      let overlaps = true;
      for (let j = 0; j < dims.length; j++) {
        const dim = dims[j] as number;
        const dimLo = lo[dim] as bigint;
        const dimHi = hi[dim] as bigint;
        const ruleLo = rule.lo[dim] as bigint;
        const ruleHi = rule.hi[dim] as bigint;
        const startCoord = ruleLo > dimLo ? ruleLo : dimLo;
        const endCoord = ruleHi < dimHi ? ruleHi : dimHi;
        if (startCoord > endCoord) {
          overlaps = false;
          break;
        }
        const childWidth = childWidths[j] as bigint;
        let startIndex = Number((startCoord - dimLo) / childWidth);
        let endIndex = Number((endCoord - dimLo) / childWidth);
        const cutCount = cuts[j] as number;
        if (startIndex < 0) {
          startIndex = 0;
        }
        if (endIndex >= cutCount) {
          endIndex = cutCount - 1;
        }
        starts[j] = startIndex;
        ends[j] = endIndex;
      }
      if (!overlaps) {
        continue;
      }
      const visit = (j: number, index: number, multiplier: number): void => {
        if (j === dims.length) {
          (childRules[index] as CompiledRule<V>[]).push(rule);
          totalCopies++;
          return;
        }
        const stride = multiplier * (cuts[j] as number);
        for (
          let childIndex = starts[j] as number;
          childIndex <= (ends[j] as number);
          childIndex++
        ) {
          visit(j + 1, index + childIndex * multiplier, stride);
        }
      };
      visit(0, 0, 1);
    }
    for (const bucket of childRules) {
      const length = bucket.length;
      if (length > maxChild) {
        maxChild = length;
      }
      if (length > 0 && length < minNonEmpty) {
        minNonEmpty = length;
      }
    }
    if (!Number.isFinite(minNonEmpty)) {
      minNonEmpty = 0;
    }
    return {
      dims,
      cuts,
      childWidths,
      childRules,
      totalCopies,
      maxChild,
      minNonEmpty,
    };
  }

  private childBounds(
    node: DecisionNode<V>,
    index: number,
  ): { lo: bigint[]; hi: bigint[] } {
    return this.childBoundsFrom(
      node.lo,
      node.hi,
      node.dims,
      node.cuts,
      node.childWidths,
      index,
    );
  }

  private childBoundsFrom(
    parentLo: readonly bigint[],
    parentHi: readonly bigint[],
    dims: readonly number[],
    cuts: readonly number[],
    childWidths: readonly bigint[],
    index: number,
  ): { lo: bigint[]; hi: bigint[] } {
    const lo = parentLo.slice();
    const hi = parentHi.slice();
    let remainder = index;
    for (let j = 0; j < dims.length; j++) {
      const cutCount = cuts[j] as number;
      const childIndex = remainder % cutCount;
      remainder = Math.floor(remainder / cutCount);
      const dim = dims[j] as number;
      const width = childWidths[j] as bigint;
      const childLo = (parentLo[dim] as bigint) + width * BigInt(childIndex);
      const childHiCandidate = childLo + width - 1n;
      const childHi = childHiCandidate < (parentHi[dim] as bigint)
        ? childHiCandidate
        : (parentHi[dim] as bigint);
      lo[dim] = childLo;
      hi[dim] = childHi;
    }
    return { lo, hi };
  }
}
