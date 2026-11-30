/**
 * OrderMaintenanceList — two-level label maintenance, driven from the UI through
 * tracked handle tokens.
 *
 * An OrderLabel is a node object, and the shell only hands methods text, so this
 * adapter keeps a per-instance handle table: every insertAfter registers its
 * returned handle as L0, L1, … and compare/get/delete resolve a token (or its
 * 0-based index) back to the object. The table is a WeakMap keyed by the live
 * instance, so reset/`Make live` never leaks handles between lists.
 */
import { OrderMaintenanceList } from "@ds/lists/index.ts";
import type { OrderLabel } from "@ds/lists/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { labelOf, renderSequence } from "../../viz/index.ts";
import { containerMethods, valueParam } from "./shared.ts";

const labelTables = new WeakMap<object, OrderLabel[]>();

const tokenFor = (index: number): string => `L${index}`;

function tableFor(list: OrderMaintenanceList<unknown>): OrderLabel[] {
  const key = list as unknown as object;
  let table = labelTables.get(key);
  if (!table) {
    table = [];
    labelTables.set(key, table);
  }
  return table;
}

/** Register a handle (idempotently) and return its token. */
function track(list: OrderMaintenanceList<unknown>, handle: OrderLabel): string {
  const table = tableFor(list);
  let index = table.indexOf(handle);
  if (index < 0) {
    table.push(handle);
    index = table.length - 1;
  }
  return tokenFor(index);
}

function tokenOf(list: OrderMaintenanceList<unknown>, handle: OrderLabel): string {
  const index = tableFor(list).indexOf(handle);
  return index < 0 ? "L?" : tokenFor(index);
}

/**
 * Turn a pasted token / index / JSON object into a live handle. `null` and
 * `undefined` stay null so insertAfter can mean "at the head".
 */
function resolveLabel(
  list: OrderMaintenanceList<unknown>,
  raw: unknown,
): OrderLabel | null {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === "object" && "label" in (raw as Record<string, unknown>)) {
    return resolveLabel(list, (raw as Record<string, unknown>).label);
  }
  let index = Number.NaN;
  if (typeof raw === "number") {
    index = raw;
  } else if (typeof raw === "string") {
    const text = raw.trim();
    const token = /^[Ll](\d+)$/.exec(text);
    if (token) index = Number(token[1]);
    else if (/^\d+$/.test(text)) index = Number(text);
  }
  const table = tableFor(list);
  if (!Number.isInteger(index) || index < 0 || index >= table.length) {
    throw new TypeError(
      `unknown label handle — use a token like "L${Math.max(table.length - 1, 0)}", its 0-based index, or {"label":"L0"} (${table.length} handle(s) tracked)`,
    );
  }
  return table[index];
}

/** Same as {@link resolveLabel} but rejects the null (head) case. */
function requireLabel(list: OrderMaintenanceList<unknown>, raw: unknown): OrderLabel {
  const handle = resolveLabel(list, raw);
  if (handle === null) {
    throw new TypeError("label is required — pass a live handle token such as L0");
  }
  return handle;
}

/**
 * A handle field. The `value` kind is the forgiving JSON kind: `{"label":"L2"}`
 * parses as JSON, `2` parses as a number, and `L2` — which is not JSON — falls
 * back to the raw token string. (`parse` overrides only apply to enum params in
 * this shell, so a `json` param could not accept a bare token.)
 */
const labelParam = (required: boolean, description: string): ParamDescriptor => ({
  name: "label",
  type: "OrderLabel",
  required,
  kind: "value",
  default: required ? undefined : "null",
  placeholder: required ? "L2" : "L2 (blank = head)",
  description,
});

interface OrderedCell {
  token: string;
  value: unknown;
}

/** Live handles in total order, via the list's own O(1) compare. */
function orderedHandles(list: OrderMaintenanceList<unknown>): OrderedCell[] {
  const live: Array<{ handle: OrderLabel; token: string }> = [];
  tableFor(list).forEach((handle, index) => {
    try {
      list.get(handle);
    } catch {
      return; // deleted handles throw ConsumedError; they are not part of the order
    }
    live.push({ handle, token: tokenFor(index) });
  });
  live.sort((left, right) => list.compare(left.handle, right.handle));
  return live.map((item) => ({
    token: item.token,
    value: safeGet(list, item.handle),
  }));
}

function safeGet(list: OrderMaintenanceList<unknown>, handle: OrderLabel): unknown {
  try {
    return list.get(handle);
  } catch {
    return undefined;
  }
}

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

export const orderMaintenanceList = defineStructure<OrderMaintenanceList<unknown>>({
  meta: {
    id: "order-maintenance-list",
    name: "OrderMaintenanceList",
    module: "lists",
    phase: 1,
    family: "Order-maintenance list",
    summary:
      "Doubly linked list with two-level labels that answers compare between any two elements in O(1), plus O(1) insert-after-a-handle and O(1) delete, without ever relabeling the whole list.",
    useCases:
      "Use OrderMaintenanceList when the question is \"which of these two elements comes first?\" and the answer must stay O(1) no matter how much the sequence changes: collaborative editors and CRDT-style position keys, dependency-free task ordering, drag-and-drop reordering, and any code that keeps a total order over items that are constantly inserted and deleted. Each insertAfter returns an opaque handle to the new node, and compare(handleA, handleB) is O(1) because it only compares a bucket tag and a local label; labels remain valid across the rare relabels, so stored handles never need to be refreshed. A plain sorted array cannot do this — comparisons are O(1) but inserts shift O(n) elements — and fractional indexing (string keys between neighbours) eventually runs out of precision or grows keys without bound. The price is bookkeeping: bucket splits and local relabels are amortized O(log n), the API forces you to keep and pass handles rather than indices, and deleting a handle consumes it so later use throws. If you only need sorted iteration and not pairwise order queries, a balanced tree or SortedList is simpler.",
    complexity: [
      { operation: "insertAfter", bound: "O(1) amortized", note: "midpoint label; rare O(log n) relabel or bucket split" },
      { operation: "delete", bound: "O(1)", note: "relink; the handle is consumed" },
      { operation: "compare", bound: "O(1)", note: "bucket tag first, then local label" },
      { operation: "get", bound: "O(1)" },
      { operation: "toArray / iteration", bound: "O(n)", note: "walks the chain in order" },
      { operation: "validate", bound: "O(n)", note: "checks both label levels" },
      { operation: "serialize", bound: "O(n)" },
      { operation: "clear", bound: "O(n)", note: "marks every handle consumed" },
    ],
    caveats: [
      "Handles are node objects, not indices: the demo addresses them by token (L0, L1, …) or index because a form cannot carry an object reference.",
      "A deleted handle is consumed — passing it to compare/get/delete throws ConsumedError; the token stays in the table but is no longer live.",
      "A handle only resolves against the list that produced it; a label from another list throws TypeError.",
      "Order is only observable through handles: toArray() and serialize() return values without their labels, and bucket/tag state is private.",
      "Relabels keep handles valid but mean the numeric tag inside a handle will change over time; never persist a raw tag.",
      "The demo's handle table is per-instance and rebuilt by the factory, so a fresh page starts at L0.",
    ],
    tags: ["order maintenance", "list labeling", "handles", "total order", "linked list"],
  },

  factory: {
    create: () => {
      const list = new OrderMaintenanceList<unknown>();
      let handle: OrderLabel | null = null;
      for (const value of [10, 20, 30, 40, 50]) {
        handle = list.insertAfter(handle, value);
        track(list, handle);
      }
      return list;
    },
    initialState:
      "Five values appended one after another as 10, 20, 30, 40, 50; each insertAfter returned a handle, tracked here as L0–L4.",
  },

  methods: [
    {
      name: "insertAfter",
      signature: "insertAfter(label: OrderLabel | null, value: T): OrderLabel",
      doc: "Insert a value immediately after a handle (null inserts at the head) and return the new handle.",
      params: [
        labelParam(
          false,
          "Handle to insert after, as a token (L2), a 0-based index, or {\"label\":\"L2\"}; leave blank for the head.",
        ),
        valueParam,
      ],
      invoke: (list, args) => {
        const handle = list.insertAfter(resolveLabel(list, optArg(args, 0)), arg(args, 1, "value"));
        track(list, handle);
        return handle;
      },
      resultKind: "custom",
      formatResult: (value, list) => {
        const handle = value as OrderLabel;
        return `${tokenOf(list, handle)}   // new OrderLabel handle for ${show(
          safeGet(list, handle),
        )} — pass this token to compare/get/delete`;
      },
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(label: OrderLabel): boolean",
      doc: "Unlink the node behind a handle, consuming it, and return whether it was removed.",
      params: [labelParam(true, "Handle to remove, as a token (L2), a 0-based index, or JSON.")],
      invoke: (list, args) => list.delete(requireLabel(list, arg(args, 0, "label"))),
      resultKind: "boolean",
      mutates: true,
      note: "The handle is consumed: reusing its token afterwards throws ConsumedError.",
    },
    {
      name: "compare",
      signature: "compare(a: OrderLabel, b: OrderLabel): number",
      doc: "Return a negative, zero or positive number giving the total order of two handles in O(1).",
      params: [
        { ...labelParam(true, "First handle (token or index)."), name: "a" },
        { ...labelParam(true, "Second handle (token or index)."), name: "b" },
      ],
      invoke: (list, args) =>
        list.compare(
          requireLabel(list, arg(args, 0, "a")),
          requireLabel(list, arg(args, 1, "b")),
        ),
      resultKind: "number",
      note: "a < b when negative; both handles must be live and belong to this list.",
    },
    {
      name: "get",
      signature: "get(label: OrderLabel): T | undefined",
      doc: "Return the value stored behind a live handle in O(1).",
      params: [labelParam(true, "Handle to read, as a token (L2) or a 0-based index.")],
      invoke: (list, args) => list.get(requireLabel(list, arg(args, 0, "label"))),
    },
    ...containerMethods<OrderMaintenanceList<unknown>>(),
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): OrderMaintenanceList<T>",
      doc: "Rebuild a list from a serialize() record; the demo re-appends the values so the returned list has tracked handles.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"OrderMaintenanceList","version":1,"values":[1,2,3]}',
          description: "Serialized OrderMaintenanceList record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const restored = OrderMaintenanceList.deserialize<unknown>(arg(args, 0, "json"));
        const tracked = new OrderMaintenanceList<unknown>();
        let handle: OrderLabel | null = null;
        for (const value of restored.toArray()) {
          handle = tracked.insertAfter(handle, value);
          track(tracked, handle);
        }
        return tracked;
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Ordered handles (tokens)",
    note:
      "Drawn from tracked handles sorted by the list's own O(1) compare. Bucket tags and local labels are private, so the cell sub-label is the demo's handle token, not the internal label.",
    render(host, list) {
      const ordered = orderedHandles(list);
      renderSequence(
        host,
        ordered.map((item) => ({ label: show(item.value), sub: item.token })),
        {
          maxCells: 48,
          caption: `total order · ${ordered.length} live handle(s) · compare(a, b) is O(1) between any two tokens`,
          emptyLabel: "no live handles — insertAfter from a blank label",
        },
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (list) => {
    const table = tableFor(list);
    const ordered = orderedHandles(list);
    const deleted = table.length - ordered.length;
    return [
      { label: "size", value: String(list.size) },
      { label: "tracked handles", value: String(table.length), hint: "registered by insertAfter on this page" },
      { label: "live handles", value: String(ordered.length) },
      { label: "consumed handles", value: String(deleted), hint: "deleted; reusing them throws ConsumedError" },
      { label: "compare", value: "O(1)", hint: "bucket tag, then local label — no relabeling on insert" },
      { label: "version", value: String(list.version) },
    ];
  },
});
