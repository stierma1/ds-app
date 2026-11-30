/**
 * Horizontal cell strip for arrays, lists, deques, queues and stacks.
 * DOM-based (not SVG) so labels stay crisp and cells can scroll horizontally.
 */
import { htmlEl, labelOf, renderEmpty } from "./svg.ts";

export type Tone = "normal" | "hot" | "good" | "dim" | "bad";

export interface SequenceCell {
  /** Main text shown in the cell. */
  label: string;
  /** Optional second line, e.g. a key or an index range. */
  sub?: string;
  tone?: Tone;
  /** Tooltip. */
  title?: string;
}

export type SequenceCellInput = string | number | boolean | bigint | null | SequenceCell;

export interface SequencePointer {
  index: number;
  label: string;
  tone?: "accent" | "hot" | "good";
}

export interface SequenceOptions {
  caption?: string;
  /** Show the 0-based index label in each cell (default true). */
  indices?: boolean;
  /** Keep at most this many cells, eliding the middle (default 40). */
  maxCells?: number;
  pointers?: readonly SequencePointer[];
  emptyLabel?: string;
}

/** Convert arbitrary values into cells, using the shared label formatting. */
export function cellsFromValues(
  values: readonly unknown[],
  options: { sub?: (value: unknown, index: number) => string | undefined; tone?: Tone } = {},
): SequenceCell[] {
  return values.map((value, index) => ({
    label: labelOf(value),
    sub: options.sub?.(value, index),
    tone: options.tone,
  }));
}

function normalize(cell: SequenceCellInput): SequenceCell {
  if (
    typeof cell === "object" &&
    cell !== null &&
    "label" in cell &&
    typeof (cell as SequenceCell).label === "string"
  ) {
    return cell as SequenceCell;
  }
  return { label: labelOf(cell) };
}

export function renderSequence(
  host: HTMLElement,
  cells: readonly SequenceCellInput[],
  options: SequenceOptions = {},
): void {
  if (cells.length === 0) {
    renderEmpty(host, options.emptyLabel ?? "empty");
    return;
  }
  const maxCells = options.maxCells ?? 40;
  const normalized = cells.map(normalize);
  const pointers = new Map<number, SequencePointer[]>();
  for (const pointer of options.pointers ?? []) {
    if (pointer.index < 0 || pointer.index >= normalized.length) continue;
    const list = pointers.get(pointer.index) ?? [];
    list.push(pointer);
    pointers.set(pointer.index, list);
  }

  const root = htmlEl("div", { className: "viz-seq" });
  if (options.caption) {
    root.append(htmlEl("div", { className: "viz-caption", text: options.caption }));
  }
  const track = htmlEl("div", { className: "viz-seq-track", attrs: { role: "list" } });

  let headCount = normalized.length;
  let tailStart = normalized.length;
  if (normalized.length > maxCells) {
    const keep = Math.max(2, Math.floor((maxCells - 1) / 2));
    headCount = keep;
    tailStart = normalized.length - (maxCells - 1 - keep);
  }

  const addCell = (cell: SequenceCell, index: number | null, delay: number): void => {
    const cellPointers = index === null ? [] : pointers.get(index) ?? [];
    const tone = cell.tone ?? "normal";
    const node = htmlEl("div", {
      className: `seq-cell tone-${tone}${cellPointers.length > 0 ? " has-pointer" : ""}`,
      attrs: { role: "listitem", title: cell.title },
    });
    node.style.animationDelay = `${delay}ms`;
    if (cellPointers.length > 0) {
      node.append(
        htmlEl("span", {
          className: `seq-pointer pointer-${cellPointers[0].tone ?? "accent"}`,
          text: cellPointers.map((pointer) => pointer.label).join(" / "),
        }),
      );
    }
    if (options.indices !== false && index !== null) {
      node.append(htmlEl("span", { className: "seq-index", text: String(index) }));
    }
    node.append(htmlEl("span", { className: "seq-value", text: cell.label }));
    if (cell.sub) node.append(htmlEl("span", { className: "seq-sub", text: cell.sub }));
    track.append(node);
  };

  let delay = 0;
  for (let index = 0; index < headCount; index += 1) {
    addCell(normalized[index], index, Math.min(delay, 220));
    delay += 8;
  }
  if (tailStart > headCount) {
    const hidden = tailStart - headCount;
    track.append(
      htmlEl("div", {
        className: "seq-cell seq-ellipsis",
        attrs: { title: `${hidden} more` },
      }, [
        htmlEl("span", { className: "seq-value", text: "…" }),
        htmlEl("span", { className: "seq-sub", text: `+${hidden}` }),
      ]),
    );
  }
  for (let index = tailStart; index < normalized.length; index += 1) {
    addCell(normalized[index], index, Math.min(delay, 220));
    delay += 8;
  }

  root.append(track);
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}
