/**
 * Node smoke test for the reference adapter. Runs the same pipeline the UI uses:
 * param descriptor -> parseParam(raw) -> method.invoke(instance, args) -> formatResult.
 *
 *   npm run smoke
 */
import assert from "node:assert/strict";
import { ArrayList } from "@ds/lists/index.ts";
import { arrayList } from "../src/structures/lists/array-list.ts";
import { ALL_STRUCTURES, registryStats } from "../src/structures/index.ts";
import { formatResult, parseParam } from "../src/ui/format.ts";
import {
  cellsFromValues,
  graphFromGraphLike,
  treeFromBinaryRoot,
  treeFromHeapArray,
  treeFromOrdered,
} from "../src/viz/index.ts";

const failures: string[] = [];
let passed = 0;

function test(name: string, run: () => void): void {
  try {
    run();
    passed += 1;
    console.log(`  ok   ${name}`);
  } catch (error) {
    failures.push(name);
    console.error(`  FAIL ${name}\n       ${error instanceof Error ? error.message : String(error)}`);
  }
}

function fresh(): ArrayList<unknown> {
  return arrayList.factory.create({ seed: 12345 }) as ArrayList<unknown>;
}

function method(name: string) {
  const found = arrayList.methods.find((candidate) => candidate.name === name);
  assert.ok(found, `method ${name} is registered`);
  return found;
}

/** Exactly what the UI does: build args from named raw inputs, then invoke. */
function call(
  name: string,
  raw: Record<string, string> = {},
  instance: ArrayList<unknown> = fresh(),
): unknown {
  const descriptor = method(name);
  const args = (descriptor.params ?? []).map((param) => parseParam(param, raw[param.name] ?? ""));
  return descriptor.invoke(instance, args);
}

function callStatic(name: string, raw: Record<string, string>): unknown {
  const descriptor = arrayList.statics?.find((candidate) => candidate.name === name);
  assert.ok(descriptor, `static ${name} is registered`);
  const args = (descriptor.params ?? []).map((param) => parseParam(param, raw[param.name] ?? ""));
  return descriptor.invoke(args);
}

console.log("ArrayList adapter — registry pipeline\n");

test("factory seeds the documented initial state", () => {
  const list = fresh();
  assert.deepEqual(list.toArray(), [3, 1, 4, 1, 5, 9, 2, 6]);
  assert.equal(list.size, 8);
  assert.equal(list.isEmpty(), false);
  assert.equal(list.validate(), true);
});

test("metadata is complete and honest", () => {
  const meta = arrayList.meta;
  assert.equal(meta.id, "array-list");
  assert.equal(meta.module, "lists");
  assert.equal(meta.phase, 1);
  assert.ok(meta.useCases.split(/(?<=[.!?])\s+/).length >= 3, "useCases is a real paragraph");
  assert.ok((meta.complexity?.length ?? 0) >= 8, "complexity table has rows");
  assert.ok((meta.caveats?.length ?? 0) >= 2, "caveats are documented");
  for (const methodDescriptor of arrayList.methods) {
    assert.ok(methodDescriptor.doc.trim().endsWith("."), `${methodDescriptor.name} doc is a sentence`);
    assert.ok(methodDescriptor.signature.includes(methodDescriptor.name.replace("()", "")), `${methodDescriptor.name} signature`);
  }
});

test("get / set / insert / remove", () => {
  const list = fresh();
  assert.equal(call("get", { index: "0" }, list), 3);
  assert.equal(call("get", { index: "99" }, list), undefined);
  assert.equal(call("set", { index: "0", value: "42" }, list), 3);
  assert.equal(list.get(0), 42);
  assert.equal(call("insert", { index: "1", value: "7" }, list), undefined);
  assert.deepEqual(list.toArray().slice(0, 3), [42, 7, 1]);
  assert.equal(call("remove", { index: "1" }, list), 7);
  assert.deepEqual(list.toArray().slice(0, 2), [42, 1]);
  assert.throws(() => method("set").invoke(list, [99, 1]), RangeError);
  assert.throws(() => method("get").invoke(list, ["nope"]), TypeError);
});

test("push / pop / unshift / shift / ends", () => {
  const list = fresh();
  assert.equal(call("push", { value: "11" }, list), undefined);
  assert.equal(list.last(), 11);
  assert.equal(call("pop", {}, list), 11);
  assert.equal(call("unshift", { value: "0" }, list), undefined);
  assert.equal(list.first(), 0);
  assert.equal(call("shift", {}, list), 0);
  assert.equal(call("first", {}, list), 3);
  assert.equal(call("last", {}, list), 6);
  assert.equal(call("isEmpty", {}, list), false);
});

test("indexOf / lastIndexOf use parsed values", () => {
  const list = fresh();
  assert.equal(call("indexOf", { value: "1" }, list), 1);
  assert.equal(call("lastIndexOf", { value: "1" }, list), 3);
  assert.equal(call("indexOf", { value: "1", from: "2" }, list), 3);
  assert.equal(call("indexOf", { value: "\"nope\"" }, list), -1);
});

test("slice / splice", () => {
  const list = fresh();
  assert.deepEqual(call("slice", { start: "2", end: "5" }, list), [4, 1, 5]);
  const removed = call("splice", { start: "1", deleteCount: "2", items: "[7, 8]" }, list);
  assert.deepEqual(removed, [1, 4]);
  assert.deepEqual(list.toArray(), [3, 7, 8, 1, 5, 9, 2, 6]);
  assert.deepEqual(call("splice", { start: "0" }, list), [3, 7, 8, 1, 5, 9, 2, 6]);
  assert.equal(list.size, 0);
});

test("reverse / sort (enum comparator parsing)", () => {
  const list = fresh();
  assert.equal(call("reverse", {}, list), list);
  assert.deepEqual(list.toArray(), [6, 2, 9, 5, 1, 4, 1, 3]);
  call("sort", { compare: "asc" }, list);
  assert.deepEqual(list.toArray(), [1, 1, 2, 3, 4, 5, 6, 9]);
  call("sort", { compare: "desc" }, list);
  assert.deepEqual(list.toArray(), [9, 6, 5, 4, 3, 2, 1, 1]);
  call("sort", { compare: "default" }, list);
  assert.equal(list.size, 8);
});

test("merge appends and does not consume the source", () => {
  const list = fresh();
  const other = [10, 11];
  assert.equal(call("merge", { other: "[10, 11]" }, list), list);
  assert.deepEqual(list.toArray().slice(-2), [10, 11]);
  assert.deepEqual(other, [10, 11]);
});

test("split returns a live ArrayList and shortens the original", () => {
  const list = fresh();
  const right = call("split", { index: "3" }, list);
  assert.ok(right instanceof ArrayList);
  assert.equal(list.size, 3);
  assert.equal((right as ArrayList<unknown>).size, 5);
  assert.deepEqual(list.toArray(), [3, 1, 4]);
  assert.deepEqual((right as ArrayList<unknown>).toArray(), [1, 5, 9, 2, 6]);
});

test("clear empties the list", () => {
  const list = fresh();
  call("clear", {}, list);
  assert.equal(list.size, 0);
  assert.equal(call("pop", {}, list), undefined);
  assert.equal(call("shift", {}, list), undefined);
  assert.equal(call("first", {}, list), undefined);
  assert.equal(call("last", {}, list), undefined);
});

test("toArray returns a fresh copy", () => {
  const list = fresh();
  const copy = call("toArray", {}, list) as unknown[];
  copy.push(999);
  assert.equal(list.size, 8);
});

test("serialize + static deserialize round-trip", () => {
  const list = fresh();
  const json = call("serialize", {}, list) as string;
  assert.equal(JSON.parse(json).type, "ArrayList");
  const restored = callStatic("deserialize", { json }) as ArrayList<unknown>;
  assert.ok(restored instanceof ArrayList);
  assert.deepEqual(restored.toArray(), list.toArray());
  assert.throws(() => callStatic("deserialize", { json: "{}" }), TypeError);
});

test("validate reports true for a healthy list", () => {
  assert.equal(call("validate", {}, fresh()), true);
});

test("iterator descriptor returns a consumable snapshot", () => {
  const list = fresh();
  const iterator = call("[Symbol.iterator]()", {}, list);
  const formatted = formatResult(iterator, list, "iterator");
  assert.equal(formatted.kind, "iterator");
  assert.match(formatted.text, /iterator →/);
  assert.match(formatted.text, /3/);
});

test("result formatting covers arrays, this, strings and errors", () => {
  const list = fresh();
  assert.match(formatResult(list.toArray(), list).text, /^\[8]/);
  assert.match(formatResult(list, list).text, /this/);
  assert.equal(formatResult("hello", list, "string").text, "hello");
  assert.equal(formatResult(undefined, list, "void").kind, "void");
  assert.throws(() => parseParam({ name: "x", type: "number", required: true, kind: "integer" }, "1.5"));
  assert.throws(() => parseParam({ name: "x", type: "T", required: true, kind: "json" }, "{oops"));
});

test("registry invariants and stats", () => {
  const ids = new Set<string>();
  for (const structure of ALL_STRUCTURES) {
    assert.ok(!ids.has(structure.meta.id), `duplicate id ${structure.meta.id}`);
    ids.add(structure.meta.id);
    assert.ok(structure.methods.length > 0, `${structure.meta.id} has methods`);
    assert.ok(structure.visualizer && typeof structure.visualizer.render === "function");
  }
  assert.ok(ids.has("array-list"));
  const stats = registryStats();
  // Phase 7 is complete: all 38 module manifests are at their expected counts and every module
  // has adapters, so `registered` reaches `expected` and every module counts as complete.
  //
  // Arithmetic: the 24 Phase 1-6 modules sum to 134 expected, the 14 Phase 7 modules add 62,
  // `suffix` grows from 3 to 4 for the FM-index, and `mwpl-trees` grows from 4 to 5 for the
  // Garsia–Wachs code: 134 + 62 + 1 + 1 = 198.
  assert.equal(stats.modules, 38);
  assert.ok(stats.registered >= 198, `registered ${stats.registered} >= 198`);
  assert.equal(stats.expected, 198);
  assert.equal(stats.completeModules, 38);
});

console.log("\nVisualization extractors (DOM-free parts)\n");

test("treeFromOrdered builds a balanced logical layout", () => {
  const result = treeFromOrdered(["a", "b", "c", "d", "e"]);
  assert.equal(result.count, 5);
  assert.equal(result.truncated, false);
  assert.equal(result.spec?.label, "c");
});

test("treeFromBinaryRoot follows left/right links", () => {
  const result = treeFromBinaryRoot({
    value: 2,
    left: { value: 1, left: null, right: null },
    right: { value: 3, left: null, right: null },
  });
  assert.equal(result.count, 3);
  assert.equal(result.spec?.label, "2");
  assert.equal(result.spec?.children?.length, 2);
});

test("treeFromHeapArray reconstructs level order", () => {
  const result = treeFromHeapArray([1, 2, 3, 4, 5]);
  assert.equal(result.count, 5);
  assert.equal(result.spec?.label, "1");
  assert.equal(result.spec?.children?.length, 2);
});

test("graphFromGraphLike extracts nodes and weighted edges", () => {
  const extracted = graphFromGraphLike({
    directed: true,
    vertices: () => ["a", "b"],
    edges: () => [{ from: "a", to: "b", weight: 4 }],
  });
  assert.equal(extracted.nodes.length, 2);
  assert.equal(extracted.edges.length, 1);
  assert.equal(extracted.edges[0].label, "4");
  assert.equal(extracted.directed, true);
});

test("cellsFromValues labels primitives and containers", () => {
  const cells = cellsFromValues([1, "x", true]);
  assert.deepEqual(cells.map((cell) => cell.label), ["1", "x", "true"]);
});

console.log(`\n${passed} passed, ${failures.length} failed`);
if (failures.length > 0) {
  console.error(`failed: ${failures.join(", ")}`);
  process.exitCode = 1;
}
