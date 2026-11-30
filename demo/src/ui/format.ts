/** Parameter parsing and type-aware result formatting for the operation forms. */
import type { ParamDescriptor, ResultKind } from "../registry/types.ts";

export interface FormattedResult {
  text: string;
  kind: ResultKind;
  /** True when the display was shortened. */
  truncated: boolean;
}

export interface FormatOptions {
  /** Stable display name for a returned structure (constructor names are minified in builds). */
  containerLabel?: string;
}

const MAX_TEXT = 8000;
const MAX_ITEMS = 60;

function isIterator(value: unknown): value is Iterator<unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { next?: unknown }).next === "function" &&
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] === "function"
  );
}

function isContainerLike(value: unknown): value is { toArray(): unknown[] } {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { toArray?: unknown }).toArray === "function"
  );
}

/** One-line rendering of a value, quoting strings inside collections. */
export function inline(value: unknown, depth = 0): string {
  if (value === null) return "null";
  if (value === undefined) return "undefined";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number" || typeof value === "boolean" || typeof value === "bigint") {
    return String(value);
  }
  if (value instanceof Date) return value.toISOString();
  if (Array.isArray(value)) {
    if (depth > 2) return "[…]";
    const head = value.slice(0, 12).map((item) => inline(item, depth + 1));
    return `[${head.join(", ")}${value.length > 12 ? ", …" : ""}]`;
  }
  if (value instanceof Map) {
    if (depth > 1) return `Map(${value.size})`;
    const entries = [...value.entries()].slice(0, 8);
    return `Map(${value.size}) { ${entries
      .map(([key, item]) => `${inline(key, depth + 1)} => ${inline(item, depth + 1)}`)
      .join(", ")}${value.size > 8 ? ", …" : ""} }`;
  }
  if (value instanceof Set) {
    if (depth > 1) return `Set(${value.size})`;
    return `Set(${value.size}) { ${[...value].slice(0, 10).map((item) => inline(item, depth + 1)).join(", ")} }`;
  }
  if (ArrayBuffer.isView(value)) {
    return inline(Array.from(value as unknown as ArrayLike<number>), depth);
  }
  if (isContainerLike(value)) {
    try {
      return `${inline(value.toArray(), depth + 1)} (structure)`;
    } catch {
      return "(structure)";
    }
  }
  const name = (value as { constructor?: { name?: string } }).constructor?.name ?? "object";
  try {
    const json = JSON.stringify(value);
    if (json !== undefined && json.length <= 160 && depth < 2) return json;
  } catch {
    // fall through
  }
  return `{${name}}`;
}

function safeJson(value: unknown): string {
  try {
    return JSON.stringify(
      value,
      (_key, item: unknown) => {
        if (typeof item === "bigint") return `${item}n`;
        if (item instanceof Map) return Object.fromEntries(item as Map<unknown, unknown>);
        if (item instanceof Set) return [...(item as Set<unknown>)];
        return item;
      },
      2,
    );
  } catch {
    return inline(value);
  }
}

function clampText(text: string): { text: string; truncated: boolean } {
  if (text.length <= MAX_TEXT) return { text, truncated: false };
  return { text: `${text.slice(0, MAX_TEXT)}\n… (output truncated)`, truncated: true };
}

/** Collect an iterator into a display array, capped, without touching the source again. */
function drain(iterator: Iterator<unknown>): { items: unknown[]; more: boolean } {
  const items: unknown[] = [];
  for (let index = 0; index < MAX_ITEMS + 1; index += 1) {
    const step = iterator.next();
    if (step.done) return { items, more: false };
    if (index < MAX_ITEMS) items.push(step.value);
  }
  return { items, more: true };
}

export function formatResult(
  value: unknown,
  instance: unknown,
  hint: ResultKind = "auto",
  options: FormatOptions = {},
): FormattedResult {
  const finish = (text: string, kind: ResultKind): FormattedResult => {
    const clamped = clampText(text);
    return { text: clamped.text, kind, truncated: clamped.truncated };
  };

  if (hint === "void") {
    return finish("undefined   // no return value", "void");
  }
  // A non-void method can return undefined legitimately (`get` out of range, `pop` on an empty
  // container). Report that as a plain value, not as a missing return value.
  if (value === undefined) return finish("undefined", "scalar");
  if (value === instance) {
    return finish("this   // same live instance, mutated in place", "this");
  }
  if (value === null) return finish("null", "scalar");
  if (typeof value === "string") {
    return finish(hint === "string" || hint === "auto" ? value : JSON.stringify(value), "string");
  }
  if (typeof value === "boolean") return finish(String(value), "boolean");
  if (typeof value === "number" || typeof value === "bigint") {
    return finish(String(value), "number");
  }
  if (typeof value === "function") return finish(`[function ${value.name || "anonymous"}]`, "scalar");

  if (isContainerLike(value) && !Array.isArray(value)) {
    const label = options.containerLabel ?? "structure";
    try {
      const values = value.toArray();
      const text = `${label}  ${inline(values)}\n\n${values.length} element${values.length === 1 ? "" : "s"}`;
      return finish(text, "list");
    } catch (error) {
      return finish(
        `${label}  (toArray() threw: ${error instanceof Error ? error.message : String(error)})`,
        "json",
      );
    }
  }

  if (isIterator(value)) {
    const { items, more } = drain(value);
    return finish(
      `iterator → ${items.map((item) => inline(item)).join(", ")}${more ? ", …" : ""}\n\n${items.length}${more ? "+" : ""} value${items.length === 1 && !more ? "" : "s"} consumed from the iterator`,
      "iterator",
    );
  }

  if (Array.isArray(value)) {
    // An empty array has no length worth badging: `[0]  []` reads like malformed data.
    if (value.length === 0) return finish("[]", "list");
    return finish(`[${value.length}]  ${inline(value)}`, "list");
  }
  if (value instanceof Map) {
    const rows = [...value.entries()].slice(0, MAX_ITEMS).map(
      ([key, item]) => `${inline(key)} => ${inline(item)}`,
    );
    return finish(`Map(${value.size})\n${rows.join("\n")}`, "map");
  }
  if (value instanceof Set) {
    return finish(`Set(${value.size})\n${[...value].map((item) => inline(item)).join("\n")}`, "set");
  }
  if (ArrayBuffer.isView(value)) {
    return finish(inline(Array.from(value as unknown as ArrayLike<number>)), "list");
  }
  if (typeof value === "object") {
    const text = safeJson(value);
    return finish(text, hint === "entries" ? "entries" : "json");
  }
  return finish(String(value), hint);
}

/** Compact preview used by the State panel. */
export function preview(value: unknown, maxItems = MAX_ITEMS): string {
  if (Array.isArray(value)) {
    const head = value.slice(0, maxItems).map((item) => inline(item));
    return `[${head.join(", ")}${value.length > maxItems ? `, … +${value.length - maxItems}` : ""}]`;
  }
  if (value instanceof Map || value instanceof Set) return inline(value);
  if (typeof value === "string") {
    return value.length > 2000 ? `${value.slice(0, 2000)}…` : value;
  }
  return inline(value);
}

/** Parse one form field into an argument, applying the descriptor's rules. */
export function parseParam(param: ParamDescriptor, raw: string): unknown {
  const kind = param.kind ?? inferKind(param.type);
  const value = raw;
  if (value === "") {
    if (param.required && (kind === "json" || kind === "value" || kind === "number" || kind === "integer")) {
      throw new Error(`${param.name} is required`);
    }
    return undefined;
  }
  // A custom parser wins over the kind's default conversion — for EVERY kind, not just enum.
  // Contract (registry/types.ts): it receives the trimmed raw string, owns the conversion and
  // may throw to reject the input. Returning `undefined` is a legitimate "argument omitted".
  if (param.parse) return param.parse(value.trim());
  switch (kind) {
    case "string":
      return value;
    case "number": {
      const parsed = Number(value);
      if (!Number.isFinite(parsed)) throw new Error(`${param.name} must be a number`);
      return parsed;
    }
    case "integer": {
      const parsed = Number(value);
      if (!Number.isInteger(parsed)) throw new Error(`${param.name} must be an integer`);
      return parsed;
    }
    case "boolean":
      return value === "true" || value === "on" || value === "1";
    case "json": {
      try {
        return JSON.parse(value);
      } catch {
        throw new Error(`${param.name} must be valid JSON (try [1, 2, 3] or {"k": 1})`);
      }
    }
    case "value": {
      try {
        return JSON.parse(value);
      } catch {
        return value;
      }
    }
    case "enum":
      return value;
    default:
      return value;
  }
}

function inferKind(type: string): NonNullable<ParamDescriptor["kind"]> {
  const lower = type.toLowerCase();
  if (lower.includes("boolean")) return "boolean";
  if (lower.includes("number")) return "number";
  if (lower.includes("[]") || lower.includes("iterable") || lower.includes("json")) return "json";
  return "string";
}
