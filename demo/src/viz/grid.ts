/**
 * Table/grid renderer for hash-table buckets, bit sets, adjacency matrices,
 * suffix arrays and any other row/column view.
 */
import { htmlEl, renderEmpty } from "./svg.ts";

export type GridValue = string | number | boolean | null;

export interface GridOptions {
  headers?: readonly string[];
  rowHeaders?: readonly string[];
  caption?: string;
  /** Data coordinates (row, column), excluding headers. */
  highlightCells?: readonly (readonly [number, number])[];
  highlightRows?: readonly number[];
  highlightCols?: readonly number[];
  maxRows?: number;
  emptyLabel?: string;
  /** Right-align numeric cells (default true). */
  alignNumbers?: boolean;
}

export function renderGrid(
  host: HTMLElement,
  rows: readonly (readonly GridValue[])[],
  options: GridOptions = {},
): void {
  if (rows.length === 0) {
    renderEmpty(host, options.emptyLabel ?? "empty");
    return;
  }
  const maxRows = options.maxRows ?? 80;
  const shownRows = rows.slice(0, maxRows);
  const hidden = rows.length - shownRows.length;
  const cellHighlights = new Set(
    (options.highlightCells ?? []).map(([row, col]) => `${row}:${col}`),
  );
  const rowHighlights = new Set(options.highlightRows ?? []);
  const colHighlights = new Set(options.highlightCols ?? []);

  const root = htmlEl("div", { className: "viz-grid-wrap" });
  if (options.caption) {
    root.append(htmlEl("div", { className: "viz-caption", text: options.caption }));
  }
  const table = htmlEl("table", { className: "viz-grid" });

  if (options.headers || options.rowHeaders) {
    const thead = htmlEl("thead");
    const tr = htmlEl("tr");
    if (options.rowHeaders) tr.append(htmlEl("th", { className: "viz-corner" }));
    (options.headers ?? []).forEach((header, index) => {
      tr.append(
        htmlEl("th", {
          className: `viz-th${colHighlights.has(index) ? " is-col-hot" : ""}`,
          text: header,
        }),
      );
    });
    thead.append(tr);
    table.append(thead);
  }

  const tbody = htmlEl("tbody");
  shownRows.forEach((row, rowIndex) => {
    const tr = htmlEl("tr", {
      className: rowHighlights.has(rowIndex) ? "is-row-hot" : undefined,
    });
    if (options.rowHeaders) {
      tr.append(
        htmlEl("th", {
          className: "viz-row-head",
          text: options.rowHeaders?.[rowIndex] ?? String(rowIndex),
        }),
      );
    }
    row.forEach((value, colIndex) => {
      const numeric = typeof value === "number" || typeof value === "bigint";
      tr.append(
        htmlEl("td", {
          className: [
            "viz-td",
            numeric && options.alignNumbers !== false ? "is-num" : "",
            cellHighlights.has(`${rowIndex}:${colIndex}`) ? "is-hot" : "",
          ]
            .filter(Boolean)
            .join(" "),
          text: value === null ? "∅" : String(value),
        }),
      );
    });
    tbody.append(tr);
  });
  table.append(tbody);
  root.append(table);
  if (hidden > 0) {
    root.append(htmlEl("div", { className: "viz-caption", text: `+${hidden} more rows not shown` }));
  }
  host.replaceChildren(root);
  host.classList.add("viz-host-scroll");
}
