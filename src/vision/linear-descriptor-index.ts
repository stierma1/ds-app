import { parseSerialized, serializeRecord } from "../core/index.ts";
import {
  DescriptorIndexBase,
  assertOptionsObject,
  resolveMetric,
} from "./descriptor-index-base.ts";
import type {
  DescriptorMatch,
  DescriptorMetric,
  LinearDescriptorIndexOptions,
} from "./descriptor-index-types.ts";

export class LinearDescriptorIndex<T>
  extends DescriptorIndexBase<T>
{
  constructor(options: LinearDescriptorIndexOptions) {
    const input = assertOptionsObject(options);
    if (input.dimensions === undefined) {
      throw new TypeError("dimensions is required");
    }
    const dimensions = input.dimensions as number;
    const metric = resolveMetric(input.metric, "l2");
    super(dimensions, metric);
  }

  get exact(): boolean {
    return true;
  }

  protected override _knnSearch(
    query: Float64Array | Uint32Array,
    _k: number,
    maxDistance: number,
    _budget: number | undefined,
  ): DescriptorMatch<T>[] {
    const matches: DescriptorMatch<T>[] = [];
    for (const record of this._entries) {
      if (!record.alive) {
        continue;
      }
      const distance = this._distance(query, record.descriptor);
      if (distance <= maxDistance) {
        matches.push({
          index: record.id,
          value: record.value,
          distance,
        });
      }
    }
    return matches;
  }

  protected override _radiusSearch(
    query: Float64Array | Uint32Array,
    radius: number,
    _budget: number | undefined,
  ): DescriptorMatch<T>[] {
    const matches: DescriptorMatch<T>[] = [];
    for (const record of this._entries) {
      if (!record.alive) {
        continue;
      }
      const distance = this._distance(query, record.descriptor);
      if (distance <= radius) {
        matches.push({
          index: record.id,
          value: record.value,
          distance,
        });
      }
    }
    return matches;
  }

  override serialize(): string {
    const { entries, tombstones } = this._serializeBasePayload();
    return serializeRecord("LinearDescriptorIndex", {
      dimensions: this.dimensions,
      metric: this.metric,
      nextId: this._nextId,
      entries,
      tombstones,
    });
  }

  static deserialize<T>(json: unknown): LinearDescriptorIndex<T> {
    const record = parseSerialized(json, "LinearDescriptorIndex");
    const dimensions = record.dimensions;
    if (typeof dimensions !== "number") {
      throw new TypeError("dimensions must be a number");
    }
    const rawMetric = record.metric;
    if (typeof rawMetric !== "string") {
      throw new TypeError("metric must be a string");
    }
    const index = new LinearDescriptorIndex<T>({
      dimensions,
      metric: rawMetric as DescriptorMetric,
    });
    index._restoreBase(record);
    if (index.validate() !== true) {
      throw new TypeError("serialized linear descriptor index is malformed");
    }
    return index;
  }
}
