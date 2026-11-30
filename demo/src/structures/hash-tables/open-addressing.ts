/**
 * Shared drawing + metrics for the open-addressing family (LinearProbing, QuadraticProbing,
 * DoubleHashing). All three store four parallel arrays and expose the slot states — including
 * tombstones — through serialize().layout, so this view is the real slot array, not a guess.
 *
 * The last operation is annotated with its actual probe sequence: home slot, then every index the
 * class's probe rule visits, plus the attempt number in the grid.
 */
import type { StructureVisualizer } from "../../registry/types.ts";
import { renderBars, renderGrid } from "../../viz/index.ts";
import {
  compose,
  fmt,
  hashOf,
  lastOp,
  loadLine,
  lookupProbes,
  shortLabel,
  STATE_GLYPH,
} from "./common.ts";
import type { LastOp, SlotView } from "./common.ts";
import { MAX_DRAW_CAPACITY, probeIndex, readOpenSlots } from "./common.ts";
import type { ProbeRule } from "./common.ts";

/**
 * Probes a successful lookup of `slot`'s key needs under `rule` (attempts until its own slot is
 * reached). This is the real search cost; for linear probing it equals distance + 1, for quadratic
 * and double hashing it is usually smaller than the circular slot distance.
 */
function probesFor(
  slots: readonly SlotView[],
  slot: SlotView,
  capacity: number,
  rule: ProbeRule,
): number {
  if (slot.hash === undefined) return 1;
  for (let attempt = 0; attempt < capacity; attempt += 1) {
    const index = probeIndex(rule, slot.hash, attempt, capacity);
    if (index === slot.index) return attempt + 1;
    const at = slots[index];
    if (at === undefined || at.state === "empty") return attempt + 1;
  }
  return capacity;
}

/** Probe lengths by attempt index, for the clustering bar chart. */
function probeHistogram(
  slots: readonly SlotView[],
  capacity: number,
  rule: ProbeRule,
): number[] {
  const histogram = new Array<number>(Math.min(capacity, 16)).fill(0);
  for (const slot of slots) {
    if (slot.state !== "occupied") continue;
    const bucket = Math.min(probesFor(slots, slot, capacity, rule) - 1, histogram.length - 1);
    histogram[bucket] += 1;
  }
  return histogram;
}

export interface OpenViewOptions {
  rule: ProbeRule;
  capacity: number;
  size: number;
  loadFactor: number;
  /** Extra clause appended to the load line. */
  hint?: string;
}

export interface ProbeStats {
  maxDistance: number;
  maxProbes: number;
  meanProbes: number;
  tombstones: number;
  occupied: number;
}

export function probeStats(
  slots: readonly SlotView[],
  capacity: number,
  rule: ProbeRule,
): ProbeStats {
  const mask = capacity - 1;
  let maxDistance = 0;
  let maxProbes = 0;
  let total = 0;
  let occupied = 0;
  let tombstones = 0;
  for (const slot of slots) {
    if (slot.state === "tombstone") tombstones += 1;
    if (slot.state !== "occupied" || slot.hash === undefined) continue;
    occupied += 1;
    const distance = (slot.index - (slot.hash & mask) + capacity) & mask;
    maxDistance = Math.max(maxDistance, distance);
    const probes = probesFor(slots, slot, capacity, rule);
    maxProbes = Math.max(maxProbes, probes);
    total += probes;
  }
  return {
    maxDistance,
    maxProbes,
    meanProbes: occupied === 0 ? 0 : total / occupied,
    tombstones,
    occupied,
  };
}

function annotation(
  last: LastOp | undefined,
  slots: readonly SlotView[],
  capacity: number,
  rule: ProbeRule,
  instance: object,
): { text: string; path: number[]; found: boolean } {
  if (last === undefined || last.key === undefined) {
    return {
      text: "run get/set/has to trace a probe sequence (home slot → each attempt).",
      path: [],
      found: false,
    };
  }
  const hash = hashOf(instance, last.key);
  if (hash === null) {
    return { text: "", path: [], found: false };
  }
  const { probes, found } = lookupProbes(rule, hash, capacity, slots, last.key);
  const home = hash & (capacity - 1);
  const route = probes.join(" → ");
  const outcome =
    last.op === "delete"
      ? found
        ? "found and replaced by a tombstone (×)"
        : "not present; the probe stopped at an empty slot"
      : found
        ? `found after ${probes.length} probe${probes.length === 1 ? "" : "s"}`
        : `not found after ${probes.length} probe${probes.length === 1 ? "" : "s"}`;
  return {
    text: `${last.op}(${shortLabel(last.key)}) · hash ${hash} · home ${home} · probes ${route} · ${outcome}`,
    path: probes,
    found,
  };
}

export function renderOpenAddressing(
  host: HTMLElement,
  instance: object,
  options: OpenViewOptions,
): void {
  const { capacity, size, loadFactor, rule } = options;
  const slots = readOpenSlots(instance, capacity);
  if (slots === null) {
    compose(host, [
      {
        title: `${loadLine(size, capacity, loadFactor)} · slot array not drawn`,
        render: (parent) =>
          renderGrid(
            parent,
            [[String(size), String(capacity), "layout unavailable"]],
            {
              headers: ["size", "capacity", "note"],
              caption:
                capacity > MAX_DRAW_CAPACITY
                  ? `capacity ${capacity} is too large to enumerate here — the table is real, the picture is a summary.`
                  : "This instance does not expose a readable slot layout.",
              emptyLabel: "empty table",
            },
          ),
      },
    ]);
    return;
  }

  const last = lastOp(instance);
  const { text, path } = annotation(last, slots, capacity, rule, instance);
  const pathAttempts = new Map<number, number>();
  path.forEach((index, attempt) => {
    if (!pathAttempts.has(index)) pathAttempts.set(index, attempt);
  });
  const mask = capacity - 1;
  const rows = slots.map((slot) => {
    const home = slot.hash === undefined ? "" : String(slot.hash & mask);
    const distance =
      slot.hash === undefined ? "" : String((slot.index - (slot.hash & mask) + capacity) & mask);
    const attempt = pathAttempts.get(slot.index);
    return [
      String(slot.index),
      STATE_GLYPH[slot.state],
      slot.key === undefined ? "—" : shortLabel(slot.key),
      slot.value === undefined ? "—" : shortLabel(slot.value),
      home,
      distance,
      attempt === undefined ? "" : `#${attempt}`,
    ];
  });

  const histogram = probeHistogram(slots, capacity, rule);
  const stats = probeStats(slots, capacity, rule);

  compose(host, [
    {
      title: `${loadLine(size, capacity, loadFactor)} · ${stats.tombstones} tombstone${stats.tombstones === 1 ? "" : "s"}${options.hint === undefined ? "" : ` · ${options.hint}`}`,
      render: (parent) =>
        renderGrid(parent, rows, {
          headers: ["slot", "state", "key", "value", "home", "dist", "probe"],
          caption: `${text}${last?.detail === undefined ? "" : ` · ${last.detail}`}`,
          highlightRows: path,
          maxRows: 64,
          emptyLabel: "no slots",
        }),
    },
    {
      title: "stored keys by probes needed for a successful lookup",
      render: (parent) =>
        renderBars(
          parent,
          histogram.map((count, distance) => ({
            value: count,
            label: String(distance),
            tone: distance >= 4 ? ("bad" as const) : distance >= 2 ? ("hot" as const) : ("normal" as const),
            caption: `${count} key(s) needing ${distance + 1} probe(s)`,
          })),
          {
            height: 130,
            caption:
              "x-axis = extra probes beyond the first. Long bars on the right are clustering: those keys cost more on every lookup.",
          },
        ),
    },
  ]);
}

/** Metrics shared by the three probe adapters. */
export function openAddressingMetrics(
  instance: object,
  capacity: number,
  size: number,
  loadFactor: number,
  rule: ProbeRule,
): { label: string; value: string; hint?: string }[] {
  const slots = readOpenSlots(instance, capacity);
  const stats = slots === null ? null : probeStats(slots, capacity, rule);
  const last = lastOp(instance);
  const hash = last === undefined || last.key === undefined ? null : hashOf(instance, last.key);
  const probes =
    hash === null || slots === null
      ? null
      : lookupProbes(rule, hash, capacity, slots, last?.key);
  return [
    { label: "capacity", value: String(capacity), hint: "power of two; hash & (capacity − 1)" },
    {
      label: "fill ratio",
      value: fmt(capacity === 0 ? 0 : size / capacity, 3),
      hint: "the growth trigger also counts live tombstones",
    },
    {
      label: "max load factor",
      value: fmt(loadFactor),
      hint: "must be < 1 for open addressing",
    },
    ...(stats === null
      ? [{ label: "slot array", value: "unavailable" }]
      : [
          { label: "tombstones", value: String(stats.tombstones), hint: "deleted slots still in the probe path" },
          { label: "max probes (hit)", value: String(stats.maxProbes) },
          { label: "mean probes (hit)", value: fmt(stats.meanProbes), hint: "attempts until each stored key's own slot, averaged" },
          { label: "max displacement", value: String(stats.maxDistance), hint: "(slot − home) mod capacity" },
        ]),
    {
      label: "last probe",
      value: probes === null ? "—" : `${probes.probes.length} probes ${probes.found ? "→ hit" : "→ miss"}`,
    },
  ];
}

/**
 * The three adapters are identical apart from the class, the probe rule and the prose, so this
 * builder keeps the visualizer in one place.
 */
export function openVisualizer<I extends { capacity: number; size: number; loadFactor: number }>(
  rule: ProbeRule,
): StructureVisualizer<I> {
  return {
    view: "Slot array",
    note: "Draws the real slot array from serialize(): state (● occupied, × tombstone, ∅ empty), cached hash, home slot and probe attempts. Highlighted rows are the last operation's probe sequence.",
    render(host, instance) {
      renderOpenAddressing(host, instance, {
        rule,
        capacity: instance.capacity,
        size: instance.size,
        loadFactor: instance.loadFactor,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  };
}

/** Small helper so each adapter can print its probe rule without repeating the formula. */
export function probeFormula(rule: ProbeRule, capacity: number, hash: number): string {
  const indices = [0, 1, 2, 3].map((attempt) => probeIndex(rule, hash, attempt, capacity));
  return `${rule}: hash ${hash} at capacity ${capacity} → ${indices.join(", ")} …`;
}
