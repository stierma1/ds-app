/**
 * Shared adapter plumbing for the four prefix-code builders.
 *
 * A prefix code is not a Container: the useful state is the symbol → codeword table, the code tree
 * those words imply, and the cost of the encoding. Everything here derives from the public
 * `codes()`, `weightedPathLength`, `encode()` and `decode()` surface:
 *
 *  - the tree is rebuilt as a trie of the *actual* code words (the same trie `decode()` walks), with
 *    each leaf labelled by symbol and frequency and each internal node by the sum beneath it;
 *  - the table is `symbol | frequency | codeword | length`;
 *  - the compression panel compares Σ f·ℓ with the fixed-length baseline.
 *
 * Frequencies are constructor input and the class keeps them protected, so the adapter records the
 * exact map it used when it built an instance (factory or static) in a WeakMap. That is input data,
 * not a guess, and the visualizer degrades to unknown weights instead of inventing them.
 */
import type { PrefixCode } from "@ds/mwpl-trees/index.ts";
import { arg } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor, StaticMethodDescriptor } from "../../registry/types.ts";
import {
  hostWidth,
  htmlEl,
  renderBars,
  renderEmpty,
  renderGrid,
  renderLegend,
  renderText,
  renderTree,
} from "../../viz/index.ts";
import type { BarSpec, GridValue, LegendItem, TreeNodeSpec } from "../../viz/index.ts";
import { theme } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Default alphabet                                                            */
/* -------------------------------------------------------------------------- */

/**
 * A realistic English-ish letter table: the twenty most common letters at roughly their English
 * per-mille rates. Total 975, Huffman lengths 3..6, 18.1% below a 5-bit fixed code — a legible tree
 * with a real long tail, and a length cap of 5 that actually binds.
 */
export const DEFAULT_FREQUENCIES: ReadonlyMap<string, number> = new Map([
  ["e", 127],
  ["t", 91],
  ["a", 82],
  ["o", 75],
  ["i", 70],
  ["n", 67],
  ["s", 63],
  ["h", 61],
  ["r", 60],
  ["d", 43],
  ["l", 40],
  ["u", 28],
  ["c", 28],
  ["m", 24],
  ["f", 22],
  ["w", 20],
  ["g", 20],
  ["y", 20],
  ["p", 19],
  ["b", 15],
]);

export const DEFAULT_FREQUENCY_JSON =
  '{"e":127,"t":91,"a":82,"o":75,"i":70,"n":67,"s":63,"h":61,"r":60,"d":43,"l":40,"u":28,"c":28,"m":24,"f":22,"w":20,"g":20,"y":20,"p":19,"b":15}';

/** Alphabet order used by the adaptive demo: same letters, same order as the seeded table. */
export const DEFAULT_ALPHABET: readonly string[] = [...DEFAULT_FREQUENCIES.keys()];

/** A short, realistic observation sequence for the adaptive demo. */
export const DEFAULT_UPDATES: readonly string[] = ["e", "t", "a", "o", "e", "t"];

export const frequenciesParam: ParamDescriptor = {
  name: "frequencies",
  type: "ReadonlyMap<S, number>",
  required: true,
  kind: "json",
  default: DEFAULT_FREQUENCY_JSON,
  placeholder: DEFAULT_FREQUENCY_JSON,
  description:
    'JSON object mapping symbol → positive weight, e.g. {"a":45,"b":13,"c":12}. Object keys become string symbols; each weight must be a positive finite number.',
};

export const bitsParam: ParamDescriptor = {
  name: "bits",
  type: "string",
  required: true,
  kind: "string",
  placeholder: "1011",
  description: "A complete bit string of 0s and 1s; a truncated or invalid suffix throws RangeError.",
};

export const symbolsParam: ParamDescriptor = {
  name: "symbols",
  type: "Iterable<S>",
  required: true,
  kind: "string",
  placeholder: "eta",
  description:
    "Text is split into characters and each character is encoded as one symbol; every character must be in the alphabet.",
};

/** Parse and validate a JSON frequency object. Errors surface verbatim in the result panel. */
export function frequenciesFromJson(raw: unknown): Map<string, number> {
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
    throw new TypeError('frequencies must be a JSON object such as {"a":45,"b":13}');
  }
  const frequencies = new Map<string, number>();
  for (const [symbol, weight] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof weight !== "number" || !Number.isFinite(weight) || weight <= 0) {
      throw new RangeError(`frequency for "${symbol}" must be a positive finite number`);
    }
    frequencies.set(symbol, weight);
  }
  if (frequencies.size === 0) {
    throw new RangeError("frequencies must contain at least one symbol");
  }
  return frequencies;
}

/* -------------------------------------------------------------------------- */
/* Adapter-side bookkeeping (exact inputs, not reconstructed state)            */
/* -------------------------------------------------------------------------- */

const FREQUENCIES = new WeakMap<object, ReadonlyMap<string, number>>();
const COUNTS = new WeakMap<object, Map<string, number>>();
const TRACES = new WeakMap<object, CodecTrace>();
const HISTORIES = new WeakMap<object, CodeHistoryEntry[]>();

export interface CodecTrace {
  kind: "encode" | "decode";
  input: string;
  bits: string;
  symbols: readonly string[];
}

export interface CodeHistoryEntry {
  label: string;
  codes: ReadonlyMap<string, string>;
}

export function rememberFrequencies(instance: object, frequencies: ReadonlyMap<string, number>): void {
  FREQUENCIES.set(instance, frequencies);
}

export function frequenciesOf(instance: object): ReadonlyMap<string, number> | undefined {
  return FREQUENCIES.get(instance);
}

/** Mirror of the observations this page has applied to an adaptive model. */
export function rememberObservation(instance: object, symbol: string): void {
  let counts = COUNTS.get(instance);
  if (!counts) {
    counts = new Map<string, number>();
    COUNTS.set(instance, counts);
  }
  counts.set(symbol, (counts.get(symbol) ?? 0) + 1);
  recordHistory(instance, `#${[...counts.values()].reduce((sum, n) => sum + n, 0)} ${symbol}`);
}

export function observationsOf(instance: object): ReadonlyMap<string, number> {
  return COUNTS.get(instance) ?? new Map<string, number>();
}

export function resetObservations(instance: object): void {
  COUNTS.set(instance, new Map());
  HISTORIES.set(instance, []);
}

export function recordTrace(instance: object, trace: CodecTrace): void {
  TRACES.set(instance, trace);
}

export function traceOf(instance: object): CodecTrace | undefined {
  return TRACES.get(instance);
}

function recordHistory(instance: object, label: string): void {
  const code = instance as unknown as PrefixCode<string>;
  const history = HISTORIES.get(instance) ?? [];
  history.push({ label, codes: code.codes() });
  HISTORIES.set(instance, history);
}

/** Seed the history with the initial model so the first update has something to differ from. */
export function startHistory(instance: object): void {
  HISTORIES.set(instance, [{ label: "initial", codes: (instance as PrefixCode<string>).codes() }]);
}

export function historyOf(instance: object): readonly CodeHistoryEntry[] {
  return HISTORIES.get(instance) ?? [];
}

/* -------------------------------------------------------------------------- */
/* Statistics                                                                  */
/* -------------------------------------------------------------------------- */

export interface CodeStats {
  symbols: number;
  totalWeight: number;
  weightKnown: boolean;
  weightedPathLength: number;
  minLength: number;
  maxLength: number;
  averageLength: number;
  fixedBits: number;
  fixedCost: number;
  ratio: number;
}

export function codeStats(
  code: PrefixCode<string>,
  weights: ReadonlyMap<string, number> | undefined,
  fixedBitsOverride?: number,
): CodeStats {
  const table = code.codes();
  const lengths = [...table.values()].map((word) => word.length);
  const symbols = table.size;
  let totalWeight = 0;
  let weightKnown = weights !== undefined;
  if (weights) {
    for (const symbol of table.keys()) {
      const weight = weights.get(symbol);
      if (weight === undefined) {
        weightKnown = false;
        totalWeight = 0;
        break;
      }
      totalWeight += weight;
    }
  }
  const weightedPathLength = code.weightedPathLength;
  const fixedBits =
    fixedBitsOverride ?? Math.max(1, Math.ceil(Math.log2(Math.max(1, symbols))));
  const fixedCost = weightKnown ? fixedBits * totalWeight : 0;
  const averageLength = weightKnown && totalWeight > 0 ? weightedPathLength / totalWeight : 0;
  return {
    symbols,
    totalWeight,
    weightKnown,
    weightedPathLength,
    minLength: lengths.length === 0 ? 0 : Math.min(...lengths),
    maxLength: lengths.length === 0 ? 0 : Math.max(...lengths),
    averageLength,
    fixedBits,
    fixedCost,
    ratio: fixedCost > 0 ? 1 - weightedPathLength / fixedCost : 0,
  };
}

export function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function bits(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(2);
}

/* -------------------------------------------------------------------------- */
/* Code tree from the actual code words                                        */
/* -------------------------------------------------------------------------- */

interface TrieNode {
  zero?: TrieNode;
  one?: TrieNode;
  symbol?: string;
}

function emptyTrieNode(): TrieNode {
  return {};
}

export interface CodeTreeResult {
  spec: TreeNodeSpec | null;
  count: number;
  truncated: boolean;
  leaves: number;
}

/**
 * Rebuild the code tree from `codes()`: insert every codeword and label the leaves. The result is
 * the unique trie of those words — exactly the trie `decode()` walks — so this is a reconstruction
 * of real data, not an approximation of a merge order. Internal labels are the sum of the leaf
 * weights beneath them (undefined when no frequency table is available, shown as "•").
 */
export function treeFromCodes(
  code: PrefixCode<string>,
  weights: ReadonlyMap<string, number> | undefined,
  focus: ReadonlySet<string> = new Set(),
  maxNodes = 160,
): CodeTreeResult {
  const table = code.codes();
  if (table.size === 0) return { spec: null, count: 0, truncated: false, leaves: 0 };
  const root = emptyTrieNode();
  const words = [...table.entries()].sort((left, right) => left[1].localeCompare(right[1]));
  for (const [symbol, word] of words) {
    let node = root;
    for (let index = 0; index < word.length; index++) {
      if (word[index] === "1") {
        node.one = node.one ?? emptyTrieNode();
        node = node.one;
      } else {
        node.zero = node.zero ?? emptyTrieNode();
        node = node.zero;
      }
    }
    node.symbol = symbol;
  }

  const weightOf = (node: TrieNode): number | undefined => {
    if (node.symbol !== undefined) return weights?.get(node.symbol);
    const zero = node.zero ? weightOf(node.zero) : undefined;
    const one = node.one ? weightOf(node.one) : undefined;
    if (zero === undefined && one === undefined) return undefined;
    return (zero ?? 0) + (one ?? 0);
  };

  let count = 0;
  let leaves = 0;
  let truncated = false;

  const convert = (node: TrieNode, depth: number, bit: "0" | "1" | undefined, path: string): TreeNodeSpec | null => {
    if (count >= maxNodes) {
      truncated = true;
      return null;
    }
    count += 1;
    const weight = weightOf(node);
    const isLeaf = node.symbol !== undefined;
    if (isLeaf) leaves += 1;
    const label = isLeaf
      ? weight === undefined
        ? (node.symbol as string)
        : `${node.symbol}·${bits(weight)}`
      : weight === undefined
        ? "•"
        : bits(weight);
    const children: TreeNodeSpec[] = [];
    if (node.zero) {
      const child = convert(node.zero, depth + 1, "0", `${path}0`);
      if (child) children.push(child);
    }
    if (node.one) {
      const child = convert(node.one, depth + 1, "1", `${path}1`);
      if (child) children.push(child);
    }
    const focused = isLeaf && focus.has(node.symbol as string);
    return {
      key: `c${path}`,
      label,
      children,
      badge: depth === 0 ? undefined : bit,
      tone: isLeaf ? (focused ? "hot" : weight === 0 ? "dim" : "good") : "dim",
      highlight: focused,
    };
  };

  const spec = convert(root, 0, undefined, "r");
  return { spec, count, truncated, leaves };
}

/* -------------------------------------------------------------------------- */
/* Shared methods                                                              */
/* -------------------------------------------------------------------------- */

/** The instance surface shared by HuffmanCode, LengthLimitedHuffman and HuTuckerCode. */
export function codeMethods<I extends PrefixCode<string>>(): readonly MethodDescriptor<I>[] {
  return [
    {
      name: "codes",
      signature: "codes(): ReadonlyMap<S, string>",
      doc: "Return a copy of the symbol → codeword table.",
      invoke: (code) => code.codes(),
      resultKind: "map",
    },
    {
      name: "encode",
      signature: "encode(symbols: Iterable<S>): string",
      doc: "Concatenate the code words for a sequence of symbols into one bit string and record it for the tree highlight.",
      params: [symbolsParam],
      invoke: (code, args) => {
        const input = arg<string>(args, 0, "symbols");
        const symbols = [...input];
        const encoded = code.encode(symbols);
        recordTrace(code, { kind: "encode", input, bits: encoded, symbols });
        return encoded;
      },
      resultKind: "string",
    },
    {
      name: "decode",
      signature: "decode(bits: string): S[]",
      doc: "Decode a complete bit string back to symbols, throwing RangeError on an invalid or truncated suffix.",
      params: [bitsParam],
      invoke: (code, args) => {
        const input = arg<string>(args, 0, "bits");
        const decoded = code.decode(input);
        recordTrace(code, {
          kind: "decode",
          input,
          bits: input,
          symbols: decoded.map((symbol) => String(symbol)),
        });
        return decoded;
      },
      resultKind: "list",
    },
    {
      name: "isPrefixFree",
      signature: "isPrefixFree(): boolean",
      doc: "Check that no code word is a prefix of another, which is what makes decode() unambiguous.",
      invoke: (code) => code.isPrefixFree(),
      resultKind: "boolean",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check alphabet coverage, binary prefix-free code words, and that the recorded weighted path length still matches the table.",
      invoke: (code) => code.validate(),
    },
  ];
}

/** `fromFrequencies` is the only static these builders share; `doc` is customised per class. */
export function fromFrequenciesStatic(
  label: string,
  build: (frequencies: ReadonlyMap<string, number>) => unknown,
  doc: string,
  frequenciesJson?: string,
): StaticMethodDescriptor {
  const param = frequenciesJson
    ? { ...frequenciesParam, default: frequenciesJson, placeholder: frequenciesJson }
    : frequenciesParam;
  return {
    name: "fromFrequencies",
    signature: `static fromFrequencies(frequencies: ReadonlyMap<S, number>): ${label}`,
    doc,
    params: [param],
    invoke: (args) => {
      const frequencies = frequenciesFromJson(arg(args, 0, "frequencies"));
      const code = build(frequencies);
      rememberFrequencies(code as object, frequencies);
      return code;
    },
    formatResult: (value) => describeCode(value as PrefixCode<string>, frequenciesOf(value as object)),
    returnsInstance: true,
  };
}

/* -------------------------------------------------------------------------- */
/* Result formatting for returned codes                                        */
/* -------------------------------------------------------------------------- */

/**
 * Plain-text summary used by the statics' result panel. The shell only offers "Use as live instance"
 * for values with toArray(), and a prefix code is deliberately not a Container, so the result panel
 * is where a newly built code is inspected in full.
 */
export function describeCode(
  code: PrefixCode<string>,
  weights: ReadonlyMap<string, number> | undefined,
): string {
  const stats = codeStats(code, weights);
  const table = code.codes();
  const rows = [...table.entries()];
  const lines: string[] = [];
  lines.push(
    `${rows.length} symbols · prefix-free: ${String(code.isPrefixFree())} · validate(): ${String(code.validate())}`,
  );
  lines.push(
    `weighted path length  ${bits(stats.weightedPathLength)} bits total` +
      (stats.weightKnown && stats.totalWeight > 0
        ? `  (${stats.averageLength.toFixed(3)} bits/symbol over ${stats.totalWeight} observations)`
        : ""),
  );
  if (stats.weightKnown && stats.fixedCost > 0) {
    lines.push(
      `fixed-length baseline ${stats.fixedBits} bits/symbol → ${stats.fixedCost} bits  ·  ${percent(stats.ratio)} fewer bits`,
    );
  }
  lines.push(`code lengths          ${stats.minLength}..${stats.maxLength}`);
  lines.push("");
  const symbolWidth = Math.max(6, ...rows.map(([symbol]) => symbol.length));
  const codeWidth = Math.max(8, ...rows.map(([, word]) => word.length));
  lines.push(
    `${"symbol".padEnd(symbolWidth)}${"frequency".padEnd(11)}${"codeword".padEnd(codeWidth)}length`,
  );
  for (const [symbol, word] of rows) {
    const frequency =
      weights === undefined
        ? "—"
        : weights.get(symbol) === undefined
          ? "—"
          : String(weights.get(symbol));
    lines.push(
      `${symbol.padEnd(symbolWidth)}${frequency.padEnd(11)}${word.padEnd(codeWidth)}${word.length}`,
    );
  }
  const sample = rows.slice(0, 3).map(([symbol]) => symbol);
  try {
    const encoded = code.encode(sample);
    lines.push("");
    lines.push(
      `sample: encode(${JSON.stringify(sample)}) = ${encoded}  (${encoded.length} bits)`,
    );
  } catch {
    // Encoding a sample is a bonus, never a failure mode.
  }
  return lines.join("\n");
}

/* -------------------------------------------------------------------------- */
/* Visualization                                                               */
/* -------------------------------------------------------------------------- */

export interface CodePageOptions {
  /** Frequency (static) or observed count (adaptive) per symbol. */
  weights?: ReadonlyMap<string, number>;
  /** Column header for the weight column, e.g. "frequency" or "observed". */
  weightLabel?: string;
  /** Adaptive only: the model is a moving target, so say how many symbols are unseen. */
  unseenCount?: number;
  /** Extra bars shown next to the code total (e.g. unconstrained Huffman). */
  extraBars?: ReadonlyArray<{ label: string; value: number; tone: BarSpec["tone"] }>;
  /** Adaptive only: one column per model rebuild. */
  history?: readonly CodeHistoryEntry[];
  /** Fixed-length bits override (adaptive uses the raw alphabet index width). */
  fixedBits?: number;
  /** Extra caption line for the table. */
  tableCaption?: string;
}

export function renderEmptyCode(host: HTMLElement, message: string): void {
  host.replaceChildren();
  renderEmpty(host, message);
}

/**
 * The full code page: tree (rebuilt from codes()), code table, last encode/decode trace,
 * compression comparison and — for the adaptive model — the code-changing history.
 */
export function renderCodePage(
  host: HTMLElement,
  code: PrefixCode<string>,
  options: CodePageOptions = {},
): void {
  const weights = options.weights;
  const stats = codeStats(code, weights, options.fixedBits);
  const trace = traceOf(code);
  const focus = new Set<string>(trace?.symbols ?? []);
  const parts = vizParts(host, ["tree", "legend", "table", "trace", "compression", "history"]);

  /* tree */
  const tree = treeFromCodes(code, weights, focus, 160);
  const unseenNote =
    options.unseenCount !== undefined && options.unseenCount > 0
      ? ` · ${options.unseenCount} unseen symbol(s) use the NYT escape (drawn below the shared escape prefix)`
      : "";
  setCaption(
    parts.tree,
    `Code tree reconstructed from codes() · ${tree.leaves} leaf/leaves · internal nodes = summed weight${
      tree.truncated ? ` · truncated to the first ${tree.count} nodes` : ""
    }${unseenNote}`,
  );
  renderTree(treeCanvas(parts.tree), tree.spec, {
    // Measure the page host, not the canvas: the SVG itself changes the canvas width, and using
    // that measurement makes minWidth flip on and off between renders (a half-scale tree).
    width: Math.max(560, hostWidth(host)),
    levelGap: 70,
    siblingGap: 46,
    nodeRadius: 19,
    maxNodes: 160,
  });
  fitTreeToContent(treeCanvas(parts.tree));

  const legend: LegendItem[] = [
    { label: "leaf = symbol·frequency", color: theme.good },
    { label: "internal node = summed weight", color: theme.faint },
    { label: "badge = bit on the edge from the parent", color: theme.accent, shape: "square" },
    { label: "last encoded / decoded symbols", color: theme.hot },
  ];
  legendInto(parts.legend, legend);

  /* table */
  const rows: GridValue[][] = [];
  const highlightedRows: number[] = [];
  const table = code.codes();
  let rowIndex = 0;
  for (const [symbol, word] of table.entries()) {
    const weight = weights?.get(symbol);
    const row: GridValue[] = [
      symbol,
      weight === undefined ? "—" : weight,
      word,
      word.length,
    ];
    if (options.unseenCount !== undefined) {
      row.push(weight !== undefined && weight > 0 ? "seen" : "NYT escape");
    }
    if (focus.has(symbol)) highlightedRows.push(rowIndex);
    rows.push(row);
    rowIndex += 1;
  }
  const headers = ["symbol", options.weightLabel ?? "frequency", "codeword", "length"];
  if (options.unseenCount !== undefined) headers.push("model");
  const costLine =
    stats.weightKnown && stats.totalWeight > 0
      ? `Σ f·ℓ = ${bits(stats.averageLength)} bits/symbol → ${bits(stats.weightedPathLength)} bits for ${stats.totalWeight} observations; fixed-length ${stats.fixedBits} bits/symbol → ${stats.fixedCost} bits (${percent(stats.ratio)} fewer)`
      : `Σ f·ℓ = ${bits(stats.weightedPathLength)} bits; no frequency table available for a per-symbol average`;
  renderGrid(parts.table, rows, {
    headers,
    caption: options.tableCaption ?? costLine,
    highlightRows: highlightedRows,
    maxRows: 64,
  });

  /* trace of the last encode/decode */
  if (trace) {
    renderText(parts.trace, traceText(code, trace, weights), {
      caption: `last ${trace.kind}() from this page — highlighted leaves above are its symbols`,
      tone: "normal",
    });
  } else {
    renderText(
      parts.trace,
      "Run encode() with a text like “eta”, or decode() with a bit string, to trace how symbols map to bits and back. The tree highlight follows the last call.",
      { caption: "codec trace", tone: "muted" },
    );
  }

  /* compression comparison */
  if (stats.weightKnown && stats.totalWeight > 0) {
    const bars: BarSpec[] = [
      { label: "code Σf·ℓ", value: stats.weightedPathLength, tone: "good" },
      ...(options.extraBars ?? []),
      { label: `fixed ${stats.fixedBits}-bit`, value: stats.fixedCost, tone: "dim" },
    ];
    renderBars(parts.compression, bars, {
      height: 170,
      caption: `${percent(stats.ratio)} fewer bits than a fixed-width ${stats.fixedBits}-bit code`,
    });
  } else {
    renderText(
      parts.compression,
      "The compression comparison needs a frequency table and at least one observation. Build a code with the fromFrequencies static, or update() the adaptive model.",
      { caption: "compression", tone: "muted" },
    );
  }

  /* adaptive history: one column per rebuild */
  const history = options.history ?? [];
  if (history.length > 0) {
    const columns = history.length > 7 ? [history[0], ...history.slice(-6)] : history;
    const historyHeaders = ["symbol", ...columns.map((entry) => entry.label)];
    const symbols = [...table.keys()];
    const historyRows: GridValue[][] = symbols.map((symbol) => [
      symbol,
      ...columns.map((entry) => entry.codes.get(symbol) ?? "—"),
    ]);
    renderGrid(parts.history, historyRows, {
      headers: historyHeaders,
      caption:
        "one column per update() applied on this page — the model is rebuilt after every observation, so the words change" +
        (history.length > 7 ? ` · showing the initial model and the last ${columns.length - 1} rebuilds` : ""),
      highlightCols: [columns.length - 1],
      maxRows: 64,
    });
  } else {
    parts.history.remove();
  }
}

function traceText(
  code: PrefixCode<string>,
  trace: CodecTrace,
  weights: ReadonlyMap<string, number> | undefined,
): string {
  const table = code.codes();
  if (trace.kind === "encode") {
    const lines = [
      `encode(${JSON.stringify(trace.input)}) → ${trace.bits}   (${trace.bits.length} bits)`,
      "",
    ];
    let offset = 0;
    for (const symbol of trace.symbols) {
      const word = table.get(symbol) ?? "";
      const weight = weights?.get(symbol);
      lines.push(
        `  ${JSON.stringify(symbol)}  →  ${word.padEnd(8)} ${String(word.length).padStart(2)} bits${
          weight === undefined ? "" : `   weight ${weight}`
        }`,
      );
      offset += word.length;
    }
    lines.push("", `  total ${offset} bits for ${trace.symbols.length} symbol(s)`);
    const stats = codeStats(code, weights);
    if (stats.weightKnown && stats.fixedCost > 0) {
      lines.push(
        `  the same ${trace.symbols.length} symbol(s) at ${stats.fixedBits} bits each = ${
          stats.fixedBits * trace.symbols.length
        } bits`,
      );
    }
    return lines.join("\n");
  }
  const lines = [
    `decode(${JSON.stringify(trace.input)}) → ${JSON.stringify(trace.symbols)}   (${trace.symbols.length} symbol(s))`,
    "",
  ];
  for (const symbol of trace.symbols) {
    lines.push(`  ${JSON.stringify(symbol)}  ←  ${table.get(symbol) ?? "?"}`);
  }
  return lines.join("\n");
}

/* -------------------------------------------------------------------------- */
/* Composition helpers (mirrors of the DEPQ module's)                          */
/* -------------------------------------------------------------------------- */

function vizParts(
  host: HTMLElement,
  names: readonly string[],
): Record<string, HTMLElement> {
  let wrapper = host.firstElementChild as HTMLElement | null;
  if (!wrapper || !wrapper.classList.contains("viz-compose")) {
    wrapper = htmlEl("div", {
      className: "viz-compose",
      attrs: { style: "display:grid;gap:12px" },
    });
    host.replaceChildren(wrapper);
  }
  const existing = new Map<string, HTMLElement>();
  for (const child of Array.from(wrapper.children)) {
    const key = child.getAttribute("data-viz-part");
    if (key) existing.set(key, child as HTMLElement);
    else child.remove();
  }
  const parts: Record<string, HTMLElement> = {};
  for (const name of names) {
    let part = existing.get(name);
    if (!part) {
      part = htmlEl("div", { attrs: { "data-viz-part": name } });
      wrapper.append(part);
    } else {
      existing.delete(name);
    }
    parts[name] = part;
  }
  for (const stale of existing.values()) stale.remove();
  return parts;
}

function setCaption(container: HTMLElement, text: string): void {
  const first = container.firstElementChild;
  if (first && first.classList.contains("viz-caption")) {
    first.textContent = text;
    return;
  }
  container.prepend(htmlEl("div", { className: "viz-caption", text }));
}

/**
 * Pin the finished SVG to its natural viewBox width. renderTree's own minWidth branch compares
 * against the viewBox rather than the container, so a wide code tree would otherwise be scaled down
 * (tiny labels) instead of scrolling. Measuring the SVG, never the host, keeps this stable.
 */
function fitTreeToContent(canvas: HTMLElement): void {
  const svg = canvas.querySelector("svg.viz-svg") as SVGSVGElement | null;
  if (!svg) return;
  const box = (svg.getAttribute("viewBox") ?? "").split(/\s+/).map(Number);
  const width = box[2];
  if (!width || !Number.isFinite(width)) return;
  svg.style.width = `${width}px`;
  svg.style.maxWidth = "none";
  svg.style.minWidth = `${width}px`;
  svg.style.height = "auto";
}

function treeCanvas(container: HTMLElement): HTMLElement {
  for (const child of Array.from(container.children)) {
    if (child.classList.contains("viz-tree-canvas")) return child as HTMLElement;
  }
  const canvas = htmlEl("div", { className: "viz-tree-canvas" });
  container.append(canvas);
  return canvas;
}

function legendInto(container: HTMLElement, items: readonly LegendItem[]): void {
  let slot: HTMLElement | null = null;
  for (const child of Array.from(container.children)) {
    if (child.classList.contains("viz-legend-slot")) slot = child as HTMLElement;
  }
  if (!slot) {
    slot = htmlEl("div", { className: "viz-legend-slot" });
    container.append(slot);
  }
  renderLegend(slot, items);
}
