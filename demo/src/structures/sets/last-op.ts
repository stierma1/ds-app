/**
 * Per-instance record of the last operation a set adapter ran, so the drawing can highlight the
 * value/bucket/path it touched. Keyed by instance in a WeakMap: nothing is shared between
 * structures, and resetting the live instance drops the record with it.
 */
import type { MethodDescriptor } from "../../registry/types.ts";

export interface SetOp {
  op: string;
  value?: unknown;
  other?: unknown;
  extra?: string;
}

const OPS = new WeakMap<object, SetOp>();

export function noteOp(instance: object, op: SetOp): void {
  OPS.set(instance, op);
}

export function lastOp(instance: object): SetOp | undefined {
  return OPS.get(instance);
}

/**
 * Wrap every method so a successful call records its name and first two arguments. One wrapper for
 * all set adapters keeps the method lists declarative.
 */
export function tracked<I extends object>(
  methods: readonly MethodDescriptor<I>[],
): readonly MethodDescriptor<I>[] {
  return methods.map((method) => ({
    ...method,
    invoke: (instance: I, args: readonly unknown[]) => {
      const result = method.invoke(instance, args);
      noteOp(instance, { op: method.name, value: args[0], other: args[1] });
      return result;
    },
  }));
}
