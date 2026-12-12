/**
 * Shared drawing kit for the Phase 7 I/O pages.
 *
 * Two things every page in these two modules needs:
 *
 *   1. `renderSections` — compose independent renderers (each one calls `replaceChildren` on its
 *      own host) so a page can stack a block strip, a density table and a counter ledger. The
 *      section bodies are cached per parent host, which keeps the shared renderers' position caches
 *      alive across renders (copied from `b-trees/sections.ts`).
 *   2. `instrument` — a pass-through recorder installed on the `SimulatedBlockModel` instance the
 *      adapter itself created in its factory. The model has no history API, so the page cannot
 *      otherwise say WHICH blocks a lookup touched. The recorder delegates to the real `access`
 *      (the return value and all bookkeeping are unchanged) and appends an event; it is the live
 *      instance's own counter, not a re-implementation.
 *
 * Nothing here mutates the data structure, and every `deriveState` is careful never to call a
 * getter that flushes or otherwise changes state.
 */
import { htmlEl } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import type { SimulatedBlockModel } from "@ds/cache-oblivious/index.ts";

export interface VizSection {
  /** Stable id + caption. Reusing the same id keeps that section's animation cache. */
  id: string;
  title?: string;
  render: (host: HTMLElement) => void;
}

const frames = new WeakMap<HTMLElement, Map<string, HTMLElement>>();

export function renderSections(host: HTMLElement, sections: readonly VizSection[]): void {
  let cache = frames.get(host);
  if (!cache) {
    cache = new Map();
    frames.set(host, cache);
  }
  const wrapper = htmlEl("div");
  for (const section of sections) {
    let body = cache.get(section.id);
    if (!body) {
      body = htmlEl("div");
      cache.set(section.id, body);
    }
    body.replaceChildren();
    if (section.title) {
      wrapper.append(htmlEl("div", { className: "viz-caption", text: section.title }));
    }
    body.style.marginBottom = "14px";
    wrapper.append(body);
    section.render(body);
  }
  host.replaceChildren(wrapper);
  host.classList.add("viz-host-scroll");
}

/** One simulated block access, recorded by the pass-through wrapper below. */
export interface AccessEvent {
  index: number;
  region: number;
  block: number;
  hit: boolean;
  transfer: number;
}

const logs = new WeakMap<object, AccessEvent[]>();

/**
 * Install the recorder once per model. It shadows `access` with an own property that delegates to
 * the prototype method, so the model's behaviour (counters, LRU eviction, hit/miss result) is
 * exactly the library's.
 */
export function instrument(model: SimulatedBlockModel | undefined): void {
  if (!model || logs.has(model)) return;
  const log: AccessEvent[] = [];
  logs.set(model, log);
  const original = model.access.bind(model);
  Object.defineProperty(model, "access", {
    configurable: true,
    writable: true,
    value: (index: number, region = 0): boolean => {
      const before = model.transfers;
      const hit = original(index, region);
      log.push({
        index,
        region,
        block: Math.floor(index / model.blockSize),
        hit,
        transfer: model.transfers - before,
      });
      if (log.length > 600) log.shift();
      return hit;
    },
  });
}

export function mark(model: SimulatedBlockModel | undefined): number {
  return model ? logs.get(model)?.length ?? 0 : 0;
}

export function since(model: SimulatedBlockModel | undefined, from: number): AccessEvent[] {
  return model ? (logs.get(model) ?? []).slice(from) : [];
}

export function clearLog(model: SimulatedBlockModel | undefined): void {
  if (model) logs.get(model)?.splice(0);
}

/**
 * The last operation's story, attached to the live instance by the adapter's `invoke` wrappers.
 * Kept off the instance (a WeakMap) so nothing about the structure changes.
 */
const probeStore = new WeakMap<object, unknown>();

export function setProbe<T>(instance: object, probe: T): void {
  probeStore.set(instance, probe);
}

export function getProbe<T>(instance: object): T | undefined {
  return probeStore.get(instance) as T | undefined;
}

/** Distinct block ids touched by these events, optionally restricted to one region. */
export function blocksOf(events: readonly AccessEvent[], region?: number): number[] {
  const seen = new Set<number>();
  for (const event of events) {
    if (region !== undefined && event.region !== region) continue;
    seen.add(event.block);
  }
  return [...seen].sort((a, b) => a - b);
}

/** Distinct slot indices touched in one region. */
export function slotsOf(events: readonly AccessEvent[], region = 0): number[] {
  const seen = new Set<number>();
  for (const event of events) if (event.region === region) seen.add(event.index);
  return [...seen].sort((a, b) => a - b);
}

/**
 * Deterministic permutation of `pool` driven only by `ctx.seed`, so a structure id always gets the
 * same seed layout and a Reset reproduces it exactly.
 */
export function seededOrder(seed: number, pool: readonly number[], count: number): number[] {
  const remaining = [...pool];
  const out: number[] = [];
  let state = (seed >>> 0) || 0x9e3779b9;
  while (out.length < count && remaining.length > 0) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const index = state % remaining.length;
    out.push(remaining.splice(index, 1)[0]);
  }
  return out;
}

/** A cell for an occupied slot. */
export function slotCell(label: string, options: { sub?: string; tone?: SequenceCell["tone"]; title?: string } = {}): SequenceCell {
  return { label, sub: options.sub, tone: options.tone ?? "normal", title: options.title };
}

/** A dim "no element here" cell. */
export function gapCell(sub?: string): SequenceCell {
  return { label: "·", sub, tone: "dim", title: "gap slot (no element)" };
}

/** Block index of a slot under a given B. */
export function blockOf(slot: number, blockSize: number): number {
  return Math.floor(slot / blockSize);
}

/** `#3` when this slot is the first of its block, otherwise undefined. */
export function blockLabel(slot: number, blockSize: number): string | undefined {
  return slot % blockSize === 0 ? `#${slot / blockSize}` : undefined;
}

/** Pad a block row to exactly `blockSize` cells so block sizes are visually constant. */
export function blockRow(cells: readonly SequenceCell[], blockSize: number): SequenceCell[] {
  const row = [...cells];
  while (row.length < blockSize) row.push({ label: "", tone: "dim" });
  return row;
}
