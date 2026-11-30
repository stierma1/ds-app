/**
 * Finger-search helpers shared by `level-linked-tree.ts` and `finger-treap.ts`.
 *
 * The core problem: a `Finger` is a live object owned by one map. It cannot survive a
 * round-trip through a text input, and the shell only passes strings/numbers. So each adapter
 * keeps a per-instance **finger registry**:
 *
 *   instance → Map<stable string key, live Finger handle>
 *
 * UI fingerprint parameters are ordinary keys (`50`). The adapter resolves them to a live
 * handle — or creates one with `fingerAt` when the registry has none — and prunes handles that
 * the map has invalidated (`deleteAt`, `delete`, `clear`, `join`, `splitAt`).
 *
 * Nothing here reads private fields: `fingerAt`, `indexOf` and `toArray` are all public.
 */
import type { ParamDescriptor } from "../../registry/types.ts";
import { labelOf, renderEmpty, renderSequence, cellsFromValues } from "../../viz/index.ts";
import { safeEntries } from "../balanced-trees/shared.ts";

/** Public shape of a finger handle (the library's `Finger<K>`). */
export interface FingerLike {
  readonly key: unknown;
}

interface FingerRecord {
  handle: FingerLike;
}

interface FingerMapLike {
  fingerAt(key: unknown): unknown;
  indexOf(key: unknown): number;
}

const registries = new WeakMap<object, Map<string, FingerRecord>>();

function registryOf(instance: unknown): Map<string, FingerRecord> {
  const owner = instance as object;
  let registry = registries.get(owner);
  if (!registry) {
    registry = new Map<string, FingerRecord>();
    registries.set(owner, registry);
  }
  return registry;
}

/** Stable registry id for a key. Keys that stringify identically share one handle. */
export function fingerId(key: unknown): string {
  return String(key);
}

/** Safe liveness check: `handle.key` throws once the finger is invalidated or its map consumed. */
export function isFingerAlive(handle: unknown): boolean {
  if (handle === null || typeof handle !== "object") return false;
  try {
    void (handle as FingerLike).key;
    return true;
  } catch {
    return false;
  }
}

/** Add a handle to the registry under its current key and return it. */
export function registerFinger<T extends FingerLike>(instance: unknown, handle: T): T {
  registryOf(instance).set(fingerId(handle.key), { handle });
  return handle;
}

/** Remove a specific handle (used after deleteAt invalidated it). */
export function dropFinger(instance: unknown, handle: unknown): void {
  const registry = registryOf(instance);
  for (const [id, record] of registry) {
    if (record.handle === handle) {
      registry.delete(id);
      return;
    }
  }
}

/** Re-key a handle after `insertAfter` moved it to a new entry. */
export function moveFinger(instance: unknown, handle: unknown): void {
  const registry = registryOf(instance);
  for (const [id, record] of registry) {
    if (record.handle === handle) {
      registry.delete(id);
      break;
    }
  }
  if (isFingerAlive(handle)) {
    registry.set(fingerId((handle as FingerLike).key), { handle: handle as FingerLike });
  }
}

/** Drop every handle (the map was consumed by join/splitAt, or cleared). */
export function clearFingers(instance: unknown): void {
  registryOf(instance).clear();
}

/**
 * Resolve a UI key to a live finger. Creates one with `fingerAt` when the registry has no
 * usable handle for that key, and throws a teaching error when the key is absent.
 */
export function resolveFinger(instance: unknown, rawKey: unknown): FingerLike {
  const registry = registryOf(instance);
  const id = fingerId(rawKey);
  const existing = registry.get(id);
  if (existing) {
    if (isFingerAlive(existing.handle)) return existing.handle;
    registry.delete(id);
  }
  const map = instance as FingerMapLike;
  const created = map.fingerAt(rawKey);
  if (created === undefined || created === null) {
    const known = [...registry.keys()];
    throw new Error(
      `no live finger at key ${id}: fingerAt(${id}) returned undefined (the key is absent or the finger was invalidated). ` +
        `Registered fingers: ${known.length === 0 ? "(none)" : known.join(", ")}.`,
    );
  }
  return registerFinger(instance, created as FingerLike);
}

export interface FingerView {
  id: string;
  key: unknown;
  /** Rank in ascending key order, or -1 when the key vanished. */
  rank: number;
}

/** Live registry entries with their current rank, pruning handles the map invalidated. */
export function fingerList(instance: unknown): FingerView[] {
  const registry = registryOf(instance);
  const views: FingerView[] = [];
  for (const [id, record] of registry) {
    if (!isFingerAlive(record.handle)) {
      registry.delete(id);
      continue;
    }
    let rank = -1;
    try {
      rank = (instance as FingerMapLike).indexOf(record.handle.key);
    } catch {
      rank = -1;
    }
    views.push({ id, key: record.handle.key, rank });
  }
  views.sort((a, b) => (a.rank === b.rank ? a.id.localeCompare(b.id) : a.rank - b.rank));
  return views;
}

/** Compact registry text for the State panel / captions. */
export function fingerRegistryText(instance: unknown): string {
  const views = fingerList(instance);
  if (views.length === 0) return "(empty — call fingerAt(key) to create one)";
  return views.map((view) => `F@${labelOf(view.key)} #${view.rank}`).join("  ·  ");
}

/** Caption-friendly registry summary ("none" when empty, instead of the State-panel hint). */
export function fingerSummary(instance: unknown): string {
  const views = fingerList(instance);
  return views.length === 0 ? "none — call fingerAt(key)" : fingerRegistryText(instance);
}

/** One-line description of a returned finger. */
export function fingerText(instance: unknown, handle: unknown): string {
  if (!isFingerAlive(handle)) return "stale finger handle — it was invalidated by deleteAt/delete/join/splitAt";
  const key = (handle as FingerLike).key;
  let rank = -1;
  try {
    rank = (instance as FingerMapLike).indexOf(key);
  } catch {
    rank = -1;
  }
  return [
    `finger @ ${labelOf(key)}   rank ${rank}`,
    "",
    `// live Finger handle. In a finger parameter, type the key: "${fingerId(key)}".`,
    `// registry now: ${fingerRegistryText(instance)}`,
  ].join("\n");
}

/* -------------------------------------------------------------------------- */
/* Finger parameter + strip view                                               */
/* -------------------------------------------------------------------------- */

/** The key passed to `fingerAt` (creates a handle). */
export const fingerAtParam: ParamDescriptor = {
  name: "key",
  type: "K",
  required: true,
  kind: "value",
  placeholder: "50",
  description: "Key to locate; fingerAt returns undefined when the key is absent and registers the handle otherwise.",
};

export function fingerParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "finger key",
    required: true,
    kind: "value",
    placeholder: "50",
    description:
      `${description} The value is a key from the finger registry (State panel); the adapter resolves it to a live Finger, creating one with fingerAt(key) if needed.`,
  };
}

/**
 * HONEST VIEW: ordered content plus every registered finger's rank. Neither finger-tree
 * implementation exposes nodes, so the strip is the ordered map surface — which is exactly
 * what `findFrom` navigates from.
 */
export function renderFingerStrip(host: HTMLElement, instance: unknown, caption?: string): void {
  const entries = safeEntries(instance);
  if (entries === null) {
    renderEmpty(host, "instance consumed by join/splitAt — press Reset state");
    return;
  }
  if (entries.length === 0) {
    renderEmpty(host, "empty finger tree");
    return;
  }
  const keys = entries.map(([key]) => key);
  const fingers = fingerList(instance);
  const pointers = fingers
    .filter((view) => view.rank >= 0)
    .map((view) => ({ index: view.rank, label: `F@${labelOf(view.key)}`, tone: "hot" as const }));
  renderSequence(host, cellsFromValues(keys), {
    maxCells: 40,
    indices: true,
    pointers,
    caption:
      caption ??
      `${keys.length} keys in order · fingers: ${fingers.length === 0 ? "none" : fingerRegistryText(instance)}`,
  });
}

/** Finger distances between the first and last registered finger, for the State panel. */
export function fingerSpanText(instance: unknown): string {
  const views = fingerList(instance);
  if (views.length < 2) return "— (register two fingers)";
  const ranks = views.map((view) => view.rank).filter((rank) => rank >= 0);
  if (ranks.length < 2) return "—";
  return String(Math.max(...ranks) - Math.min(...ranks));
}

/* -------------------------------------------------------------------------- */
/* Split-off right half bookkeeping                                            */
/* -------------------------------------------------------------------------- */

/**
 * `splitAt` consumes the receiver and returns two new trees; the shell's "Make live" can
 * only keep one value, so the adapter returns the LEFT half and remembers the right one here
 * for the result text and the State panel.
 */
const splitOff = new WeakMap<object, string>();

export function rememberSplitOff(left: unknown, right: unknown): void {
  if (typeof left !== "object" || left === null) return;
  const entries = safeEntries(right);
  const keys = entries === null ? [] : entries.map(([key]) => labelOf(key));
  const shown = keys.slice(0, 16);
  const text =
    entries === null
      ? "(unavailable)"
      : `[${shown.join(", ")}${keys.length > shown.length ? `, … +${keys.length - shown.length}` : ""}]`;
  splitOff.set(left as object, text);
}

export function splitOffText(left: unknown): string | undefined {
  if (typeof left !== "object" || left === null) return undefined;
  return splitOff.get(left as object);
}
