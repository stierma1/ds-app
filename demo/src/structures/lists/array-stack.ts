/**
 * ArrayStack — LIFO adapter over the library's ring-buffer-backed stack.
 */
import { ArrayStack } from "@ds/lists/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { cellsFromValues, labelOf, renderSequence } from "../../viz/index.ts";
import { containerMethods, deserializeStatic, valueParam } from "./shared.ts";

const show = (value: unknown): string => (value === undefined ? "—" : labelOf(value));

export const arrayStack = defineStructure<ArrayStack<unknown>>({
  meta: {
    id: "array-stack",
    name: "ArrayStack",
    module: "lists",
    phase: 1,
    family: "LIFO stack",
    summary:
      "Last-in, first-out stack backed by an ArrayDeque: O(1) amortized push and pop at the top, with peek and a bottom-to-top toArray().",
    useCases:
      "Use ArrayStack for the classic LIFO jobs — expression evaluation, iterative DFS, bracket matching, undo stacks — where the only legal operations are push, pop and peek. Because the top is the deque's back, it inherits the ring buffer's contiguous layout: no per-element allocation, cheap iteration, and the same cache-friendly behaviour as ArrayList, while the narrow interface stops callers from reaching into the middle. Compared with using ArrayList directly, ArrayStack buys intent (no accidental O(n) insert) rather than speed; compared with a linked stack it avoids a node allocation per push but can pay an O(n) copy when the ring doubles. Reach for it when you want LIFO semantics documented by the type, not when you need indexability — peek only ever sees one element. If you need to inspect the whole stack, toArray() returns a fresh bottom-to-top copy and iteration walks the same order.",
    complexity: [
      { operation: "push", bound: "O(1) amortized", note: "O(n) when the ring doubles" },
      { operation: "pop", bound: "O(1) amortized", note: "may halve the ring (O(n))" },
      { operation: "peek", bound: "O(1)" },
      { operation: "isEmpty / size", bound: "O(1)" },
      { operation: "toArray / iteration", bound: "O(n)", note: "bottom → top" },
      { operation: "clear", bound: "O(1)" },
      { operation: "serialize / validate", bound: "O(n)" },
    ],
    caveats: [
      "push and pop are amortized O(1): a resize copies the whole ring, so a single call can be O(n).",
      "pop() and peek() return undefined on an empty stack instead of throwing — check isEmpty() when undefined is a legal element.",
      "There is no random access: the only element you can read is the top.",
      "toArray() and iteration go bottom-to-top, which is the reverse of pop order.",
      "undefined is rejected as an element value.",
    ],
    tags: ["stack", "lifo", "array", "ring buffer", "deque"],
  },

  factory: {
    create: () => {
      const stack = new ArrayStack<unknown>();
      for (const value of [3, 1, 4, 1, 5]) stack.push(value);
      return stack;
    },
    initialState:
      "Five values pushed bottom-to-top as 3, 1, 4, 1, 5, so the top is 5 and the next pop returns it.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Push a value onto the top of the stack in O(1) amortized.",
      params: [valueParam],
      invoke: (stack, args) => stack.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove and return the top value, or undefined when the stack is empty.",
      invoke: (stack) => stack.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Return the top value without removing it, or undefined when empty.",
      invoke: (stack) => stack.peek(),
    },
    ...containerMethods<ArrayStack<unknown>>(),
  ],

  statics: [deserializeStatic("ArrayStack", (json) => ArrayStack.deserialize(json))],

  visualizer: {
    view: "Stack strip (bottom → top)",
    render(host, stack) {
      const values = stack.toArray();
      renderSequence(host, cellsFromValues(values), {
        maxCells: 40,
        caption:
          values.length === 0
            ? "empty stack"
            : `bottom → top · ${values.length} element(s) · the rightmost cell is the top`,
        pointers:
          values.length === 0
            ? []
            : [{ index: values.length - 1, label: "top", tone: "accent" }],
        emptyLabel: "empty stack",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (stack) => [
    { label: "top", value: show(stack.peek()), hint: "next value popped" },
    { label: "bottom", value: show(stack.toArray()[0]) },
    { label: "depth", value: String(stack.size) },
    {
      label: "storage",
      value: "ring buffer (wrapped ArrayDeque)",
      hint: "capacity is not exposed; resizes are amortized",
    },
  ],
});
