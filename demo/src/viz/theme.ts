/**
 * Shared visual language for every visualization.
 *
 * SVG renderers use these hex values directly (SVG presentation attributes can't
 * reliably read CSS variables across browsers). DOM renderers use the matching
 * `--viz-*` custom properties declared in `src/styles/index.css`, which are kept in
 * sync with this file. If you change a color here, change it there too.
 */
export const theme = {
  font: 'ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
  mono: 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace',

  text: "#e6edf3",
  muted: "#93a1b1",
  faint: "#5d6b7a",

  panel: "#0d141d",
  line: "#26313e",
  grid: "#1a2430",

  node: "#111a26",
  nodeStroke: "#3b4a5c",
  nodeText: "#e6edf3",

  accent: "#4cc2ff",
  accentSoft: "rgba(76, 194, 255, 0.16)",
  accentLine: "rgba(76, 194, 255, 0.55)",

  hot: "#ffb454",
  hotSoft: "rgba(255, 180, 84, 0.18)",

  good: "#5ad48a",
  goodSoft: "rgba(90, 212, 138, 0.16)",

  bad: "#ff7676",
  badSoft: "rgba(255, 118, 118, 0.16)",

  edge: "#4a5a6d",
  edgeHot: "#ffb454",
} as const;

export type Theme = typeof theme;

/** Fill/stroke pair for a node tone. */
export function toneColors(tone: "normal" | "hot" | "good" | "dim" | "bad" = "normal"): {
  fill: string;
  stroke: string;
  text: string;
} {
  switch (tone) {
    case "hot":
      return { fill: theme.hotSoft, stroke: theme.hot, text: theme.text };
    case "good":
      return { fill: theme.goodSoft, stroke: theme.good, text: theme.text };
    case "bad":
      return { fill: theme.badSoft, stroke: theme.bad, text: theme.text };
    case "dim":
      return { fill: "rgba(255,255,255,0.02)", stroke: theme.faint, text: theme.muted };
    default:
      return { fill: theme.node, stroke: theme.nodeStroke, text: theme.nodeText };
  }
}
