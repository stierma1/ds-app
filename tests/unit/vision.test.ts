import test from "node:test";
import assert from "node:assert/strict";
import {
  FenwickTree2D,
  MonotonicWindow,
  Raster,
  SeparableKernel,
  SparseTable2D,
  SummedAreaTable,
  slidingExtremum1D,
  slidingExtremum2D,
} from "../../src/vision/index.ts";
import type { BorderMode, RasterOptions } from "../../src/vision/index.ts";
import { UnsupportedError } from "../../src/core/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function referenceBorderIndex(index: number, size: number, mode: BorderMode): number {
  if (size === 1) return 0;
  if (mode === "clamp") return Math.min(size - 1, Math.max(0, index));
  if (mode === "wrap") return ((index % size) + size) % size;
  if (mode === "reflect") {
    const period = 2 * size;
    let v = index % period;
    if (v < 0) v += period;
    return v < size ? v : period - 1 - v;
  }
  const period = 2 * size - 2;
  let v = index % period;
  if (v < 0) v += period;
  return v < size ? v : period - v;
}

function referenceAt(
  raster: Raster,
  x: number,
  y: number,
  channel: number,
  mode: BorderMode,
  borderValue: number,
): number {
  if (
    mode === "constant" &&
    (x < 0 || y < 0 || x >= raster.width || y >= raster.height)
  ) {
    return borderValue;
  }
  const rx = referenceBorderIndex(x, raster.width, mode);
  const ry = referenceBorderIndex(y, raster.height, mode);
  return raster.get(rx, ry, channel);
}

function makeRaster(
  width: number,
  height: number,
  channels: number,
  seed: number,
  type: RasterOptions["type"] = "float64",
): Raster {
  const random = seeded(seed);
  const data = new Array<number>(width * height * channels);
  for (let index = 0; index < data.length; index++) {
    data[index] = Math.round((random() * 20 - 10) * 4) / 4;
  }
  return new Raster({ width, height, channels, type, data });
}

test("Raster construction, layout, views, and channel views", () => {
  const raster = Raster.from(4, 3, Array.from({ length: 24 }, (_, i) => i), {
    channels: 2,
  });
  assert.equal(raster.width, 4);
  assert.equal(raster.height, 3);
  assert.equal(raster.channels, 2);
  assert.equal(raster.type, "float32");
  assert.equal(raster.offset, 0);
  assert.equal(raster.rowStride, 8);
  assert.equal(raster.pixelStride, 2);
  assert.equal(raster.channelStride, 1);
  assert.equal(raster.isContiguous(), true);
  assert.equal(raster.index(2, 1, 1), 1 * 8 + 2 * 2 + 1);
  assert.equal(raster.get(2, 1, 1), 13);
  raster.set(2, 1, 99, 1);
  assert.equal(raster.get(2, 1, 1), 99);

  const view = raster.view(1, 0, 2, 3);
  assert.ok(view instanceof Raster);
  assert.equal(view.width, 2);
  assert.equal(view.height, 3);
  assert.equal(view.channels, 2);
  assert.equal(view.offset, 2);
  assert.equal(view.rowStride, 8);
  assert.equal(view.pixelStride, 2);
  assert.equal(view.isContiguous(), false);
  view.set(0, 0, 123, 0);
  assert.equal(raster.get(1, 0, 0), 123);
  const viewOfView = view.view(1, 1, 1, 2);
  assert.equal(viewOfView.offset, 2 + 8 + 2);
  assert.equal(viewOfView.get(0, 0, 1), raster.get(2, 1, 1));
  viewOfView.set(0, 0, -5, 1);
  assert.equal(raster.get(2, 1, 1), -5);

  const channel = raster.channel(1);
  assert.ok(channel instanceof Raster);
  assert.equal(channel.channels, 1);
  assert.equal(channel.offset, 1);
  assert.equal(channel.pixelStride, 2);
  assert.equal(channel.get(2, 1), raster.get(2, 1, 1));
  channel.set(2, 1, 7);
  assert.equal(raster.get(2, 1, 1), 7);
  assert.equal(raster.isContiguous(), true);

  const clone = raster.clone();
  assert.notEqual(clone.data, raster.data);
  assert.equal(clone.isContiguous(), true);
  assert.equal(clone.get(2, 1, 1), 7);

  const zeros = Raster.zeros(2, 3, { channels: 3, type: "uint16" });
  assert.equal(zeros.width * zeros.height * zeros.channels, 18);
  assert.equal(zeros.type, "uint16");
  assert.ok(zeros.data instanceof Uint16Array);
  assert.equal(zeros.get(1, 2, 2), 0);

  const backing = new Float64Array([1, 2, 3, 4]);
  const adopted = new Raster({
    width: 2,
    height: 2,
    type: "float64",
    data: backing,
    copy: false,
  });
  assert.equal(adopted.data, backing);
  backing[3] = 42;
  assert.equal(adopted.get(1, 1), 42);

  const copied = new Raster({
    width: 2,
    height: 2,
    type: "float64",
    data: [1, 2, 3, 4],
  });
  copied.set(0, 0, 9);
  assert.equal(copied.get(0, 0), 9);
  assert.throws(() => new Raster({ width: 2, height: 2, data: [1, 2, 3] }), RangeError);
  assert.throws(
    () =>
      new Raster({
        width: 2,
        height: 2,
        type: "uint8",
        data: new Float32Array(4),
        copy: false,
      }),
    TypeError,
  );
  assert.throws(
    () =>
      new Raster({
        width: 2,
        height: 2,
        type: "uint8",
        data: new ArrayLikeFake() as unknown as ArrayLike<number>,
        copy: false,
      }),
    TypeError,
  );
  assert.throws(() => new Raster({ width: 2, height: 2, channels: 4097 }), RangeError);
  assert.throws(() => new Raster({ width: 0, height: 2 }), RangeError);
  assert.throws(() => new Raster({ width: 2.5, height: 2 }), TypeError);
  assert.throws(() => new Raster({ width: 2, height: 2, type: "bad" as never }), TypeError);
});

class ArrayLikeFake {
  length = 4;
  0 = 1;
  1 = 2;
  2 = 3;
  3 = 4;
}

test("Raster border modes at all out-of-image regions", () => {
  const raster = Raster.from(3, 3, [1, 2, 3, 4, 5, 6, 7, 8, 9], {
    type: "uint8",
  });
  const modes: BorderMode[] = ["constant", "clamp", "reflect", "reflect101", "wrap"];

  assert.equal(raster.at(-1, -1, 0, { border: "constant" }), 0);
  assert.equal(
    raster.at(-1, -1, 0, { border: "constant", borderValue: -3 }),
    -3,
  );
  assert.equal(raster.at(4, 4, 0, { border: "clamp" }), 9);
  assert.equal(raster.at(-1, -1, 0, { border: "clamp" }), 1);
  assert.equal(raster.at(-1, 0, 0, { border: "reflect" }), 1);
  assert.equal(raster.at(3, 0, 0, { border: "reflect" }), 3);
  assert.equal(raster.at(-1, 0, 0, { border: "reflect101" }), 2);
  assert.equal(raster.at(3, 1, 0, { border: "reflect101" }), 5);
  assert.equal(raster.at(-1, 0, 0, { border: "wrap" }), 3);
  assert.equal(raster.at(3, 1, 0, { border: "wrap" }), 4);
  assert.equal(raster.at(1, -1, 0, { border: "reflect101" }), 5);
  assert.equal(raster.at(1, 3, 0, { border: "reflect101" }), 5);

  for (const mode of modes) {
    for (const borderValue of [0, 7]) {
      for (let y = -2; y <= 4; y++) {
        for (let x = -2; x <= 4; x++) {
          assert.equal(
            raster.at(x, y, 0, { border: mode, borderValue }),
            referenceAt(raster, x, y, 0, mode, borderValue),
            `mode=${mode} at (${x},${y})`,
          );
        }
      }
    }
  }

  assert.throws(() => raster.at(0.5 as never, 0), TypeError);
  assert.throws(() => raster.at("0" as never, 0), TypeError);
  assert.throws(() => raster.at(0, 0, 1), RangeError);
  assert.throws(() => raster.at(0, 0, 0, { border: "bad" as never }), TypeError);
  assert.throws(() => raster.at(0, 0, 0, { border: "constant", borderValue: NaN }), TypeError);
  assert.throws(() => raster.get(3, 0), RangeError);
  assert.throws(() => raster.get(-1, 0), RangeError);
  assert.throws(() => raster.index(0, 0, 1), RangeError);

  const clamped = new Raster({
    width: 2,
    height: 2,
    type: "uint8",
    data: [1, 2, 3, 4],
    border: "clamp",
    borderValue: 99,
  });
  assert.equal(clamped.border, "clamp");
  assert.equal(clamped.at(-1, -1), 1);
  assert.equal(clamped.sample(-10, -10), 1);
  assert.equal(
    clamped.at(-1, -1, 0, { border: "constant", borderValue: 5 }),
    5,
  );
  const cloned = clamped.clone();
  assert.equal(cloned.border, "clamp");
  assert.equal(cloned.borderValue, 99);
  assert.equal(cloned.at(-1, -1), 1);
});

test("Raster interpolation and resampling", () => {
  const raster = Raster.from(2, 2, [0, 1, 2, 3], { type: "float64" });
  assert.equal(raster.sample(0.5, 0.5, 0, { interpolation: "bilinear" }), 1.5);
  assert.equal(raster.sample(0.25, 0, 0, { interpolation: "bilinear" }), 0.25);
  assert.equal(raster.sample(0.49, 0.2, 0, { interpolation: "nearest" }), 0);
  assert.equal(raster.sample(0.51, 0.2, 0, { interpolation: "nearest" }), 1);

  const constant = Raster.zeros(4, 4, { type: "float64" }).fill(3);
  for (const interpolation of ["nearest", "bilinear", "bicubic"] as const) {
    assert.ok(
      Math.abs(constant.sample(1.37, 2.61, 0, { interpolation }) - 3) < 1e-9,
    );
  }
  const ramp = new Raster({
    width: 6,
    height: 6,
    type: "float64",
    data: Array.from({ length: 36 }, (_, i) => (i % 6) + 10 * Math.floor(i / 6)),
  });
  const bicubic = ramp.sample(2.3, 2.7, 0, { interpolation: "bicubic" });
  assert.ok(Math.abs(bicubic - (2.3 + 27)) < 1e-6, `got ${bicubic}`);

  assert.equal(raster.sample(3, 0, 0, { interpolation: "bilinear", border: "clamp" }), 1);
  assert.throws(() => raster.sample(0.5, 0.5, 0, { interpolation: "bad" as never }), TypeError);
  assert.throws(() => raster.sample(NaN, 0, 0), TypeError);
  assert.throws(() => raster.sample(0, Infinity, 0), TypeError);

  const resized = ramp.resize(3, 3);
  assert.equal(resized.width, 3);
  assert.equal(resized.height, 3);
  assert.equal(resized.type, "float64");

  const quad = Raster.from(4, 4, Array.from({ length: 16 }, (_, i) => i), {
    type: "float64",
  });
  const area = quad.resize(2, 2, { interpolation: "area" });
  assert.equal(area.type, "float32");
  assert.equal(area.get(0, 0), (0 + 1 + 4 + 5) / 4);
  assert.equal(area.get(1, 0), (2 + 3 + 6 + 7) / 4);
  assert.equal(area.get(0, 1), (8 + 9 + 12 + 13) / 4);
  assert.equal(area.get(1, 1), (10 + 11 + 14 + 15) / 4);
  assert.throws(() => quad.resize(5, 4, { interpolation: "area" }), RangeError);

  const down = quad.downsample2();
  assert.equal(down.width, 2);
  assert.equal(down.height, 2);
  assert.deepEqual(Array.from(down.data), [0, 2, 8, 10]);
  const up = down.upsample2();
  assert.equal(up.width, 4);
  assert.equal(up.height, 4);
  assert.deepEqual(Array.from(up.data), [0, 0, 2, 2, 0, 0, 2, 2, 8, 8, 10, 10, 8, 8, 10, 10]);
});

test("Raster conversion, gray, fill, copy, and validation", () => {
  const source = new Raster({
    width: 5,
    height: 1,
    type: "float64",
    data: [-10, 0.5, 1.5, 2.5, 20000],
  });
  const converted = source.convert("uint8");
  assert.equal(converted.type, "uint8");
  assert.ok(converted.data instanceof Uint8Array);
  assert.deepEqual(Array.from(converted.data), [0, 0, 2, 2, 255]);
  const scaled = source.convert("int16", { scale: 2, shift: -1 });
  assert.equal(scaled.type, "int16");
  assert.deepEqual(Array.from(scaled.data), [-21, 0, 2, 4, 32767]);
  assert.throws(() => source.convert("bad" as never), TypeError);
  assert.throws(() => source.convert("uint8", { scale: NaN }), TypeError);

  const int = new Raster({ width: 1, height: 1, type: "uint8" });
  assert.throws(() => int.set(0, 0, 1.5), RangeError);
  assert.throws(() => int.set(0, 0, 256), RangeError);
  assert.throws(() => int.set(0, 0, -1), RangeError);
  const floats = new Raster({ width: 1, height: 1, type: "float32" });
  assert.throws(() => floats.set(0, 0, NaN), TypeError);
  assert.throws(() => floats.set(0, 0, Infinity), TypeError);
  assert.throws(
    () => new Raster({ width: 1, height: 1, type: "float32", data: [NaN] }),
    TypeError,
  );
  assert.throws(
    () => new Raster({ width: 1, height: 1, type: "uint8", data: [1.5] }),
    RangeError,
  );
  assert.throws(
    () => new Raster({ width: 1, height: 1, type: "uint8", data: [300] }),
    RangeError,
  );

  const color = Raster.from(2, 1, [10, 20, 30, 40, 50, 60], { channels: 3 });
  const gray = color.toGray();
  assert.equal(gray.channels, 1);
  assert.ok(Math.abs(gray.get(0, 0) - (10 * 0.299 + 20 * 0.587 + 30 * 0.114)) < 1e-5);
  const weighted = color.toGray([1, 0, 0]);
  assert.equal(weighted.get(1, 0), 40);
  assert.throws(() => color.toGray([1, 0]), RangeError);
  assert.throws(() => color.toGray([1, 0, NaN]), TypeError);
  const rgba = Raster.from(1, 1, [10, 20, 30, 255], { channels: 4 });
  assert.ok(Math.abs(rgba.toGray().get(0, 0) - (10 * 0.299 + 20 * 0.587 + 30 * 0.114)) < 1e-5);

  const fill = Raster.zeros(2, 2, { channels: 2, type: "uint8" });
  fill.fill(7);
  assert.deepEqual(Array.from(fill.data), [7, 7, 7, 7, 7, 7, 7, 7]);
  fill.fill(3, 1);
  assert.deepEqual(Array.from(fill.data), [7, 3, 7, 3, 7, 3, 7, 3]);
  assert.throws(() => fill.fill(1.5), RangeError);
  assert.throws(() => fill.fill(1, 2), RangeError);

  const target = Raster.zeros(2, 2, { type: "float32" });
  target.copyFrom(Raster.from(2, 2, [1, 2, 3, 4]));
  assert.deepEqual(Array.from(target.data), [1, 2, 3, 4]);
  assert.throws(() => target.copyFrom(Raster.zeros(2, 3)), RangeError);
  assert.throws(() => target.copyFrom(Raster.zeros(2, 2, { channels: 2 })), RangeError);

  assert.equal(source.validate(), true);
  const badStride = source.clone();
  (badStride as unknown as { rowStride: number }).rowStride = 0;
  assert.notEqual(badStride.validate(), true);
  const badFloat = Raster.zeros(2, 2);
  (badFloat.data as Float32Array)[1] = NaN;
  assert.notEqual(badFloat.validate(), true);

  const roundTrip = Raster.deserialize(source.serialize());
  assert.ok(roundTrip instanceof Raster);
  assert.equal(roundTrip.type, "float64");
  assert.deepEqual(Array.from(roundTrip.data), Array.from(source.data));
  const view = Raster.from(3, 3, Array.from({ length: 9 }, (_, i) => i)).view(1, 1, 2, 2);
  const serializedView = JSON.parse(view.serialize());
  assert.equal(serializedView.type, "Raster");
  assert.equal(serializedView.version, 1);
  assert.equal(serializedView.width, 2);
  assert.equal(serializedView.height, 2);
  assert.deepEqual(serializedView.values, [4, 5, 7, 8]);
  const restoredView = Raster.deserialize(serializedView);
  assert.equal(restoredView.width, 2);
  assert.equal(restoredView.get(1, 1), 8);
  assert.throws(() => Raster.deserialize({ type: "Raster", version: 1, width: 2, height: 2, channels: 1, pixelType: "uint8", values: [1] }), TypeError);
  assert.throws(() => Raster.deserialize({ type: "Raster", version: 1, width: 1, height: 1, channels: 1, pixelType: "uint8", values: [300] }), RangeError);
  assert.throws(() => Raster.deserialize({ type: "Other", version: 1 }), TypeError);
});

test("SeparableKernel factories, validation, and serialization", () => {
  const gaussian = SeparableKernel.gaussian(1);
  assert.equal(gaussian.horizontal.length, 9);
  assert.equal(gaussian.vertical.length, 9);
  assert.ok(Math.abs(gaussian.horizontal.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  for (let i = 0; i < 9; i++) {
    assert.equal(gaussian.horizontal[i], gaussian.horizontal[8 - i]);
    assert.equal(gaussian.horizontal[i], gaussian.vertical[i]);
  }
  assert.equal(SeparableKernel.gaussian(1, { truncate: 2 }).horizontal.length, 5);
  assert.equal(SeparableKernel.gaussian(2.5).horizontal.length, 2 * Math.ceil(10) + 1);
  assert.throws(() => SeparableKernel.gaussian(0), RangeError);
  assert.throws(() => SeparableKernel.gaussian(-1), RangeError);
  assert.throws(() => SeparableKernel.gaussian(NaN), TypeError);
  assert.throws(() => SeparableKernel.gaussian(1, { truncate: 0 }), RangeError);
  assert.throws(() => SeparableKernel.gaussian(1, { truncate: NaN }), TypeError);

  const dx1 = SeparableKernel.gaussianDerivative(1, 1, "x");
  const dy1 = SeparableKernel.gaussianDerivative(1, 1, "y");
  assert.ok(Math.abs(dx1.horizontal.reduce((a, b) => a + b, 0)) < 1e-12);
  assert.ok(Math.abs(dx1.vertical.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.ok(Math.abs(dy1.horizontal.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.ok(Math.abs(dy1.vertical.reduce((a, b) => a + b, 0)) < 1e-12);
  assert.equal(dx1.horizontal[4], 0);
  assert.equal(dx1.horizontal[3], -dx1.horizontal[5]);
  assert.ok(dx1.horizontal[5] > 0);
  const dx2 = SeparableKernel.gaussianDerivative(1, 2, "x");
  assert.ok(Math.abs(dx2.horizontal.reduce((a, b) => a + b, 0)) < 1e-12);
  assert.ok(dx2.horizontal[4] < 0);
  assert.ok(dx2.horizontal[5] > 0);
  assert.throws(() => SeparableKernel.gaussianDerivative(1, 3 as never, "x"), TypeError);
  assert.throws(() => SeparableKernel.gaussianDerivative(1, 1, "z" as never), TypeError);

  const box = SeparableKernel.box(3);
  assert.deepEqual(Array.from(box.horizontal), [1 / 3, 1 / 3, 1 / 3]);
  assert.equal(box.vertical.length, 3);
  const boxRect = SeparableKernel.box(1, 5);
  assert.equal(boxRect.horizontal.length, 1);
  assert.ok(Math.abs(boxRect.vertical.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.throws(() => SeparableKernel.box(2), RangeError);
  assert.throws(() => SeparableKernel.box(0), RangeError);
  assert.throws(() => SeparableKernel.box(3, 4), RangeError);
  assert.throws(() => SeparableKernel.box(3.5), TypeError);

  const sobelX = SeparableKernel.sobel("x");
  const sobelY = SeparableKernel.sobel("y");
  assert.deepEqual(Array.from(sobelX.horizontal), [-1, 0, 1]);
  assert.deepEqual(Array.from(sobelX.vertical), [1, 2, 1]);
  assert.deepEqual(Array.from(sobelY.horizontal), [1, 2, 1]);
  assert.deepEqual(Array.from(sobelY.vertical), [-1, 0, 1]);
  const scharrX = SeparableKernel.scharr("x");
  const scharrY = SeparableKernel.scharr("y");
  assert.deepEqual(Array.from(scharrX.horizontal), [-1, 0, 1]);
  assert.deepEqual(Array.from(scharrX.vertical), [3, 10, 3]);
  assert.deepEqual(Array.from(scharrY.horizontal), [3, 10, 3]);
  assert.deepEqual(Array.from(scharrY.vertical), [-1, 0, 1]);
  assert.throws(() => SeparableKernel.sobel("z" as never), TypeError);
  assert.throws(() => SeparableKernel.scharr(undefined as never), TypeError);

  const custom = new SeparableKernel([1, 2, 1]);
  assert.deepEqual(Array.from(custom.vertical), [1, 2, 1]);
  const asymmetric = new SeparableKernel([1, 3, 2], [4, 5, 6]);
  assert.deepEqual(Array.from(asymmetric.horizontal), [1, 3, 2]);
  assert.deepEqual(Array.from(asymmetric.vertical), [4, 5, 6]);
  assert.throws(() => new SeparableKernel([]), RangeError);
  assert.throws(() => new SeparableKernel([1, 2]), RangeError);
  assert.throws(() => new SeparableKernel([1, 2, 1], [1, 2, 3, 4]), RangeError);
  assert.throws(() => new SeparableKernel([1, NaN, 1]), TypeError);
  assert.throws(() => new SeparableKernel([1, Infinity, 1]), TypeError);
  assert.throws(() => new SeparableKernel(null as never), TypeError);
  assert.equal(asymmetric.validate(), true);
  const corrupted = new SeparableKernel([1, 2, 1]);
  corrupted.horizontal[1] = NaN;
  assert.notEqual(corrupted.validate(), true);

  const restored = SeparableKernel.deserialize(asymmetric.serialize());
  assert.deepEqual(Array.from(restored.horizontal), [1, 3, 2]);
  assert.deepEqual(Array.from(restored.vertical), [4, 5, 6]);
  const parsed = JSON.parse(asymmetric.serialize());
  assert.equal(parsed.type, "SeparableKernel");
  assert.equal(parsed.version, 1);
  assert.throws(() => SeparableKernel.deserialize({ type: "SeparableKernel", version: 1, horizontal: [1, 2], vertical: [1, 2, 1] }), TypeError);
  assert.throws(() => SeparableKernel.deserialize({ type: "SeparableKernel", version: 1, horizontal: [1, 2, 1] }), TypeError);
  assert.throws(() => SeparableKernel.deserialize({ type: "SeparableKernel", version: 1, horizontal: [1, NaN, 1], vertical: [1, 2, 1] }), TypeError);
});

test("SeparableKernel.apply matches direct 2D correlation for every border mode", () => {
  const kernel = new SeparableKernel([0.2, 0.3, 0.5], [0.1, 0.6, 0.3]);
  const modes: BorderMode[] = ["constant", "clamp", "reflect", "reflect101", "wrap"];
  const source = makeRaster(5, 4, 2, 1234, "float64");
  for (const mode of modes) {
    for (const borderValue of [0, 2.5]) {
      const result = kernel.apply(source, { border: mode, borderValue });
      assert.equal(result.width, source.width);
      assert.equal(result.height, source.height);
      assert.equal(result.channels, source.channels);
      assert.equal(result.type, "float32");
      const cx = 1;
      const cy = 1;
      for (let y = 0; y < source.height; y++) {
        for (let x = 0; x < source.width; x++) {
          for (let channel = 0; channel < source.channels; channel++) {
            let expected = 0;
            for (let ky = 0; ky < 3; ky++) {
              for (let kx = 0; kx < 3; kx++) {
                expected +=
                  kernel.horizontal[kx] *
                  kernel.vertical[ky] *
                  referenceAt(
                    source,
                    x + kx - cx,
                    y + ky - cy,
                    channel,
                    mode,
                    borderValue,
                  );
              }
            }
            const actual = result.get(x, y, channel);
            assert.ok(
              Math.abs(actual - expected) < 1e-4,
              `mode=${mode} border=${borderValue} (${x},${y},${channel}): ${actual} vs ${expected}`,
            );
          }
        }
      }
    }
  }
});

test("SeparableKernel.apply outputs, aliasing, and known responses", () => {
  const ramp = new Raster({
    width: 7,
    height: 7,
    type: "float64",
    data: Array.from({ length: 49 }, (_, i) => (i % 7) + 4 * Math.floor(i / 7)),
  });
  const sobel = SeparableKernel.sobel("x");
  const sobelOut = sobel.apply(ramp, { border: "clamp" });
  assert.ok(Math.abs(sobelOut.get(3, 3) - 8) < 1e-5);
  const scharrOut = SeparableKernel.scharr("x").apply(ramp, { border: "clamp" });
  assert.ok(Math.abs(scharrOut.get(3, 3) - 32) < 1e-5);
  const sobelY = SeparableKernel.sobel("y").apply(ramp, { border: "clamp" });
  assert.ok(Math.abs(sobelY.get(3, 3) - 32) < 1e-5);

  const constant = Raster.zeros(5, 5, { type: "float64" }).fill(10);
  const derivative = SeparableKernel.gaussianDerivative(1, 1, "x").apply(constant);
  assert.ok(Math.abs(derivative.get(2, 2)) < 1e-9);
  const gaussOut = SeparableKernel.gaussian(1).apply(constant, { border: "clamp" });
  assert.ok(Math.abs(gaussOut.get(2, 2) - 10) < 1e-5);
  const gaussDx = SeparableKernel.gaussianDerivative(1, 1, "x").apply(ramp, {
    border: "clamp",
  });
  assert.ok(Math.abs(gaussDx.get(3, 3) - 1) < 0.05, `got ${gaussDx.get(3, 3)}`);

  const box = SeparableKernel.box(3);
  const boxed = box.apply(ramp, { border: "clamp", type: "float64" });
  assert.equal(boxed.type, "float64");
  assert.ok(Math.abs(boxed.get(3, 3) - (3 + 4 * 3)) < 1e-9);

  const aliased = ramp.clone();
  const expected = box.apply(ramp);
  const aliasedResult = box.apply(aliased, { out: aliased });
  assert.equal(aliasedResult, aliased);
  for (let y = 0; y < ramp.height; y++) {
    for (let x = 0; x < ramp.width; x++) {
      assert.ok(Math.abs(aliased.get(x, y) - expected.get(x, y)) < 1e-5);
    }
  }

  const out = Raster.zeros(7, 7, { type: "float64" });
  const filled = box.apply(ramp, { out });
  assert.equal(filled, out);
  assert.ok(Math.abs(out.get(3, 3) - (3 + 4 * 3)) < 1e-9);
  assert.throws(() => box.apply(ramp, { out: Raster.zeros(3, 3) }), RangeError);
  assert.throws(() => box.apply(ramp, { type: "bad" as never }), TypeError);
  assert.throws(() => box.apply(ramp, { border: "bad" as never }), TypeError);
  assert.throws(() => box.apply(ramp, { border: "constant", borderValue: NaN }), TypeError);
});

test("Raster integrates with the folded Part 41 extensions", () => {
  const raster = Raster.from(4, 3, Array.from({ length: 12 }, (_, i) => i), {
    type: "float32",
  });
  const extremum = slidingExtremum2D(raster, 3, 3, "max", { border: "clamp" });
  assert.ok(extremum instanceof Raster);
  assert.equal(extremum.width, 4);
  assert.equal(extremum.get(3, 2), 11);
});

function bruteBoxStats(
  raster: Raster,
  channel: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): { sum: number; count: number; sumSquares: number } {
  const cx0 = Math.max(0, x0);
  const cy0 = Math.max(0, y0);
  const cx1 = Math.min(raster.width - 1, x1);
  const cy1 = Math.min(raster.height - 1, y1);
  let sum = 0;
  let sumSquares = 0;
  let count = 0;
  for (let y = cy0; y <= cy1; y++) {
    for (let x = cx0; x <= cx1; x++) {
      const value = raster.get(x, y, channel);
      sum += value;
      sumSquares += value * value;
      count++;
    }
  }
  return { sum, count, sumSquares };
}

test("SummedAreaTable queries match brute force for random and degenerate shapes", () => {
  const shapes: Array<[number, number, number]> = [
    [1, 1, 1],
    [1, 5, 1],
    [5, 1, 1],
    [4, 3, 2],
    [7, 6, 1],
  ];
  const random = seeded(99);
  for (const [width, height, channels] of shapes) {
    const raster = makeRaster(width, height, channels, width * 31 + height * 7, "float64");
    for (let channel = 0; channel < channels; channel++) {
      const sat = new SummedAreaTable(raster, { channel, squared: true });
      assert.equal(sat.width, width);
      assert.equal(sat.height, height);
      assert.equal(sat.hasSquared, true);
      assert.equal(sat.validate(), true);
      for (let trial = 0; trial < 30; trial++) {
        const x0 = Math.floor(random() * (width + 4)) - 2;
        const y0 = Math.floor(random() * (height + 4)) - 2;
        const x1 = x0 + Math.floor(random() * (width + 3)) - 1;
        const y1 = y0 + Math.floor(random() * (height + 3)) - 1;
        const expected = bruteBoxStats(raster, channel, x0, y0, x1, y1);
        assert.ok(Math.abs(sat.sum(x0, y0, x1, y1) - expected.sum) < 1e-9);
        assert.ok(
          Math.abs(sat.sumSquares(x0, y0, x1, y1) - expected.sumSquares) < 1e-9,
        );
        if (expected.count === 0) {
          assert.throws(() => sat.mean(x0, y0, x1, y1), RangeError);
          assert.throws(() => sat.variance(x0, y0, x1, y1), RangeError);
        } else {
          const mean = expected.sum / expected.count;
          const variance = Math.max(
            0,
            expected.sumSquares / expected.count - mean * mean,
          );
          assert.ok(Math.abs(sat.mean(x0, y0, x1, y1) - mean) < 1e-9);
          assert.ok(
            Math.abs(sat.variance(x0, y0, x1, y1) - variance) < 1e-9,
          );
        }
      }
    }
  }
  const raster = makeRaster(4, 3, 1, 1234, "float64");
  const plain = new SummedAreaTable(raster);
  assert.equal(plain.hasSquared, false);
  assert.throws(() => plain.sumSquares(0, 0, 1, 1), UnsupportedError);
  assert.throws(() => plain.variance(0, 0, 1, 1), UnsupportedError);
  assert.equal(plain.sum(-10, -10, -1, -1), 0);
  assert.equal(plain.sum(0, 0, -1, 0), 0);
  assert.equal(plain.sum(-5, -5, 100, 100), plain.sum(0, 0, 3, 2));
  assert.throws(() => plain.sum(0.5, 0, 1, 1), TypeError);
  assert.throws(() => plain.sum(0, 0, NaN, 1), TypeError);
  assert.throws(() => plain.mean(10, 10, 20, 20), RangeError);
  assert.throws(() => new SummedAreaTable(raster, { channel: 1 }), RangeError);
  assert.throws(
    () => new SummedAreaTable(raster, { squared: 1 as never }),
    TypeError,
  );
  assert.throws(() => new SummedAreaTable(raster, { channel: 0.5 }), TypeError);

  const corrupted = new SummedAreaTable(raster, { squared: true });
  (corrupted as unknown as { _integral: Float64Array })._integral[3] += 1;
  assert.notEqual(corrupted.validate(), true);
  const corruptedSquares = new SummedAreaTable(raster, { squared: true });
  (corruptedSquares as unknown as { _squaredIntegral: Float64Array })._squaredIntegral[3] += 1;
  assert.notEqual(corruptedSquares.validate(), true);

  const parsed = JSON.parse(corruptedSquares.serialize());
  assert.equal(parsed.type, "SummedAreaTable");
  assert.equal(parsed.version, 1);
  assert.equal(parsed.squared, true);
  const restored = SummedAreaTable.deserialize(parsed);
  assert.equal(restored.validate(), true);
  assert.equal(restored.sum(1, 1, 2, 2), corruptedSquares.sum(1, 1, 2, 2));
  assert.equal(restored.variance(0, 0, 3, 2), 0 + corruptedSquares.variance(0, 0, 3, 2));
  assert.throws(
    () =>
      SummedAreaTable.deserialize({
        type: "SummedAreaTable",
        version: 1,
        width: 2,
        height: 2,
        squared: false,
        values: [1],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      SummedAreaTable.deserialize({
        type: "SummedAreaTable",
        version: 1,
        width: 1,
        height: 1,
        values: [1],
      }),
    TypeError,
  );
  assert.throws(
    () => SummedAreaTable.deserialize({ type: "Other", version: 1 }),
    TypeError,
  );
});

test("SummedAreaTable.boxFilter matches direct bordered box means", () => {
  const source = makeRaster(5, 4, 2, 4321, "float64");
  const modes: BorderMode[] = ["constant", "clamp", "reflect", "reflect101", "wrap"];
  const radii: Array<[number, number | undefined]> = [
    [0, undefined],
    [1, undefined],
    [2, undefined],
    [1, 2],
    [4, 5],
  ];
  for (const mode of modes) {
    for (const borderValue of mode === "constant" ? [0, 2.5] : [0]) {
      const sat = new SummedAreaTable(source, { channel: 1 });
      for (const [radiusX, radiusYOption] of radii) {
        const radiusY = radiusYOption === undefined ? radiusX : radiusYOption;
        const filtered = sat.boxFilter(radiusX, radiusYOption, {
          border: mode,
          borderValue,
        });
        assert.ok(filtered instanceof Raster);
        assert.equal(filtered.width, source.width);
        assert.equal(filtered.height, source.height);
        assert.equal(filtered.channels, 1);
        const area = (2 * radiusX + 1) * (2 * radiusY + 1);
        for (let y = 0; y < source.height; y++) {
          for (let x = 0; x < source.width; x++) {
            let total = 0;
            for (let dy = -radiusY; dy <= radiusY; dy++) {
              for (let dx = -radiusX; dx <= radiusX; dx++) {
                total += referenceAt(
                  source,
                  x + dx,
                  y + dy,
                  1,
                  mode,
                  borderValue,
                );
              }
            }
            const expected = total / area;
            const actual = filtered.get(x, y, 0);
            assert.ok(
              Math.abs(actual - expected) < 1e-4,
              `mode=${mode} border=${borderValue} r=${radiusX},${radiusY} (${x},${y}): ${actual} vs ${expected}`,
            );
          }
        }
      }
    }
  }
  const sat = new SummedAreaTable(source);
  const defaultRadius = sat.boxFilter(1);
  const explicitRadius = sat.boxFilter(1, 1);
  for (let y = 0; y < source.height; y++) {
    for (let x = 0; x < source.width; x++) {
      assert.equal(defaultRadius.get(x, y), explicitRadius.get(x, y));
    }
  }
  assert.throws(() => sat.boxFilter(-1), RangeError);
  assert.throws(() => sat.boxFilter(1.5), TypeError);
  assert.throws(() => sat.boxFilter(1, -1), RangeError);
  assert.throws(() => sat.boxFilter(1, 1, { border: "bad" as never }), TypeError);
  assert.throws(() => sat.boxFilter(1, 1, { borderValue: NaN }), TypeError);
});

test("SummedAreaTable constructor copies source values", () => {
  const backing = new Float64Array([1, 2, 3, 4]);
  const raster = new Raster({
    width: 2,
    height: 2,
    type: "float64",
    data: backing,
    copy: false,
  });
  const sat = new SummedAreaTable(raster);
  backing[0] = 100;
  assert.equal(sat.sum(0, 0, 1, 1), 10);
  assert.equal(sat.validate(), true);
});

test("FenwickTree2D matches brute force updates and queries", () => {
  const random = seeded(777);
  const width = 5;
  const height = 4;
  const values = new Float64Array(width * height);
  for (let index = 0; index < values.length; index++) {
    values[index] = Math.round((random() * 20 - 10) * 4) / 4;
  }
  const raster = Raster.from(width, height, values, { type: "float64" });
  const tree = FenwickTree2D.from(raster);
  assert.equal(tree.width, width);
  assert.equal(tree.height, height);
  assert.equal(tree.validate(), true);
  const model = Array.from(values);
  const expectedPrefix = (x: number, y: number): number => {
    let total = 0;
    for (let cy = 0; cy <= y; cy++) {
      for (let cx = 0; cx <= x; cx++) {
        total += model[cy * width + cx]!;
      }
    }
    return total;
  };
  const expectedRange = (x0: number, y0: number, x1: number, y1: number): number => {
    let total = 0;
    for (let cy = y0; cy <= y1; cy++) {
      for (let cx = x0; cx <= x1; cx++) {
        total += model[cy * width + cx]!;
      }
    }
    return total;
  };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      assert.ok(Math.abs(tree.prefix(x, y) - expectedPrefix(x, y)) < 1e-9);
      assert.ok(Math.abs(tree.get(x, y) - model[y * width + x]!) < 1e-9);
    }
  }
  for (let trial = 0; trial < 30; trial++) {
    const x0 = Math.floor(random() * width);
    const y0 = Math.floor(random() * height);
    const x1 = x0 + Math.floor(random() * (width - x0));
    const y1 = y0 + Math.floor(random() * (height - y0));
    assert.ok(
      Math.abs(tree.rangeSum(x0, y0, x1, y1) - expectedRange(x0, y0, x1, y1)) < 1e-9,
    );
  }
  for (let step = 0; step < 15; step++) {
    const x = Math.floor(random() * width);
    const y = Math.floor(random() * height);
    const delta = Math.round((random() * 10 - 5) * 4) / 4;
    tree.update(x, y, delta);
    model[y * width + x] = model[y * width + x]! + delta;
  }
  for (let step = 0; step < 5; step++) {
    const x = Math.floor(random() * width);
    const y = Math.floor(random() * height);
    const value = Math.round((random() * 20 - 10) * 4) / 4;
    tree.set(x, y, value);
    model[y * width + x] = value;
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      assert.ok(Math.abs(tree.get(x, y) - model[y * width + x]!) < 1e-9);
    }
  }
  assert.equal(tree.validate(), true);
  const restored = FenwickTree2D.deserialize<number>(tree.serialize());
  assert.equal(restored.validate(), true);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      assert.ok(Math.abs(restored.get(x, y) - tree.get(x, y)) < 1e-9);
    }
  }
  const plain = new FenwickTree2D<number>({
    width: 2,
    height: 2,
    add: (a, b) => a + b,
  });
  assert.throws(() => plain.rangeSum(0, 0, 1, 1), UnsupportedError);
  assert.throws(() => plain.get(0, 0), UnsupportedError);
  assert.throws(() => plain.set(0, 0, 1), UnsupportedError);
  assert.throws(() => tree.update(0, 0, NaN), TypeError);
  assert.throws(() => tree.update(width, 0, 1), RangeError);
  assert.throws(() => tree.prefix(-2, 0), RangeError);
  const corrupted = FenwickTree2D.from(raster);
  (corrupted as unknown as { _tree: number[] })._tree[5] =
    (corrupted as unknown as { _tree: number[] })._tree[5]! + 1;
  assert.notEqual(corrupted.validate(), true);
});

test("SparseTable2D min/max queries and arg queries match brute force", () => {
  for (const operation of ["min", "max"] as const) {
    for (const [width, height] of [
      [1, 1],
      [1, 6],
      [6, 1],
      [5, 4],
    ] as const) {
      const raster = makeRaster(width, height, 1, width * 101 + height * 17, "float64");
      const table = new SparseTable2D(raster, { operation });
      assert.equal(table.operation, operation);
      assert.equal(table.validate(), true);
      for (let y0 = 0; y0 < height; y0++) {
        for (let y1 = y0; y1 < height; y1++) {
          for (let x0 = 0; x0 < width; x0++) {
            for (let x1 = x0; x1 < width; x1++) {
              let bestValue = raster.get(x0, y0);
              let bestX = x0;
              let bestY = y0;
              for (let y = y0; y <= y1; y++) {
                for (let x = x0; x <= x1; x++) {
                  const value = raster.get(x, y);
                  const better =
                    operation === "min" ? value < bestValue : value > bestValue;
                  if (better) {
                    bestValue = value;
                    bestX = x;
                    bestY = y;
                  }
                }
              }
              assert.equal(table.query(x0, y0, x1, y1), bestValue);
              const arg = table.argQuery(x0, y0, x1, y1);
              assert.equal(arg[1] * width + arg[0], bestY * width + bestX);
            }
          }
        }
      }
      const restored = SparseTable2D.deserialize(table.serialize());
      assert.equal(restored.operation, operation);
      assert.equal(restored.validate(), true);
      assert.equal(restored.query(0, 0, width - 1, height - 1), table.query(0, 0, width - 1, height - 1));
      assert.throws(() => table.query(-1, 0, 0, 0), RangeError);
      assert.throws(() => table.query(0, 0, width, 0), RangeError);
      assert.throws(() => table.query(0.5, 0, 0, 0), TypeError);
      const corrupted = new SparseTable2D(raster, { operation });
      const levels = (corrupted as unknown as { _levels: Array<{ values: Float64Array }> })._levels;
      levels[0]!.values[0] = (levels[0]!.values[0] ?? 0) + 12345;
      assert.notEqual(corrupted.validate(), true);
    }
  }
  assert.throws(
    () => new SparseTable2D(makeRaster(2, 2, 1, 1), { operation: "bad" as never }),
    TypeError,
  );
});

test("MonotonicWindow matches a naive window including ties", () => {
  const random = seeded(2024);
  for (const operation of ["min", "max"] as const) {
    for (const capacity of [1, 3, 7]) {
      const window = new MonotonicWindow<number>({ capacity, operation });
      const stream: number[] = [];
      assert.equal(window.capacity, capacity);
      assert.equal(window.length, 0);
      assert.equal(window.extremum(), undefined);
      assert.equal(window.argExtremum(), undefined);
      for (let step = 0; step < 40; step++) {
        const value = Math.floor(random() * 5);
        stream.push(value);
        const pushed = window.push(value);
        const activeStart = Math.max(0, stream.length - capacity);
        let extreme = stream[activeStart]!;
        for (let index = activeStart + 1; index < stream.length; index++) {
          const candidate = stream[index]!;
          if (operation === "min" ? candidate <= extreme : candidate >= extreme) {
            extreme = candidate;
          }
        }
        let arg = activeStart;
        for (let index = activeStart; index < stream.length; index++) {
          if (stream[index] === extreme) {
            arg = index;
          }
        }
        assert.equal(pushed, extreme);
        assert.equal(window.extremum(), extreme);
        assert.equal(window.argExtremum(), arg);
        assert.equal(window.length, Math.min(stream.length, capacity));
        assert.equal(window.validate(), true);
      }
      const restored = MonotonicWindow.deserialize<number>(window.serialize());
      assert.equal(restored.validate(), true);
      assert.equal(restored.extremum(), window.extremum());
      assert.equal(restored.argExtremum(), window.argExtremum());
      assert.equal(restored.length, window.length);
      window.clear();
      assert.equal(window.length, 0);
      assert.equal(window.extremum(), undefined);
      assert.equal(window.push(5), 5);
      assert.equal(window.argExtremum(), 0);
      assert.equal(window.validate(), true);
    }
  }
  assert.throws(() => new MonotonicWindow({ capacity: 0 }), RangeError);
  assert.throws(() => new MonotonicWindow({ capacity: 1.5 }), TypeError);
  assert.throws(
    () => new MonotonicWindow({ capacity: 2, operation: "bad" as never }),
    TypeError,
  );
  assert.throws(
    () => MonotonicWindow.deserialize({ type: "MonotonicWindow", version: 1, capacity: 2, operation: "min", nextIndex: 0, entries: [[0]] }),
    TypeError,
  );
});

function referenceSliding1D(
  values: ArrayLike<number>,
  window: number,
  operation: "min" | "max",
  mode: BorderMode,
  borderValue: number | undefined,
): Float64Array {
  const n = values.length;
  const result = new Float64Array(n);
  const left = Math.floor(window / 2);
  const identity =
    borderValue === undefined
      ? operation === "min"
        ? Number.POSITIVE_INFINITY
        : Number.NEGATIVE_INFINITY
      : borderValue;
  for (let i = 0; i < n; i++) {
    let best =
      operation === "min"
        ? Number.POSITIVE_INFINITY
        : Number.NEGATIVE_INFINITY;
    for (let k = 0; k < window; k++) {
      const index = i - left + k;
      let value: number;
      if (index >= 0 && index < n) {
        value = values[index]!;
      } else if (mode === "constant") {
        value = identity;
      } else {
        value = values[referenceBorderIndex(index, n, mode)]!;
      }
      best =
        operation === "min" ? Math.min(best, value) : Math.max(best, value);
    }
    result[i] = best;
  }
  return result;
}

test("slidingExtremum1D and slidingExtremum2D match direct scans for every border mode", () => {
  const modes: BorderMode[] = ["constant", "clamp", "reflect", "reflect101", "wrap"];
  const values = [3, -1, 4, 1, 5, -2, 2, 0, 7];
  for (const operation of ["min", "max"] as const) {
    for (const window of [1, 2, 3, 4, 11]) {
      for (const mode of modes) {
        for (const borderValue of mode === "constant" ? [undefined, 6] : [undefined]) {
          const actual = slidingExtremum1D(values, window, operation, {
            border: mode,
            borderValue,
          });
          const expected = referenceSliding1D(
            values,
            window,
            operation,
            mode,
            borderValue,
          );
          assert.deepEqual(Array.from(actual), Array.from(expected));
        }
      }
    }
  }
  assert.throws(() => slidingExtremum1D(values, 0, "min"), RangeError);
  assert.throws(() => slidingExtremum1D(values, 2, "bad" as never), TypeError);
  assert.throws(() => slidingExtremum1D(values, 2, "min", { borderValue: NaN }), TypeError);
  assert.throws(() => slidingExtremum1D([1, NaN], 1, "min"), TypeError);

  const raster = makeRaster(5, 4, 2, 31415, "float64");
  for (const operation of ["min", "max"] as const) {
    for (const [windowX, windowY] of [
      [1, 1],
      [2, 3],
      [3, 2],
      [7, 6],
    ] as const) {
      for (const mode of modes) {
        for (const borderValue of mode === "constant" ? [undefined, 4] : [undefined]) {
          const actual = slidingExtremum2D(raster, windowX, windowY, operation, {
            border: mode,
            borderValue,
          });
          assert.equal(actual.width, raster.width);
          assert.equal(actual.height, raster.height);
          assert.equal(actual.channels, raster.channels);
          const leftX = Math.floor(windowX / 2);
          const leftY = Math.floor(windowY / 2);
          const identity =
            borderValue === undefined
              ? operation === "min"
                ? Number.POSITIVE_INFINITY
                : Number.NEGATIVE_INFINITY
              : borderValue;
          for (let y = 0; y < raster.height; y++) {
            for (let x = 0; x < raster.width; x++) {
              for (let channel = 0; channel < raster.channels; channel++) {
                let best =
                  operation === "min"
                    ? Number.POSITIVE_INFINITY
                    : Number.NEGATIVE_INFINITY;
                for (let ky = 0; ky < windowY; ky++) {
                  for (let kx = 0; kx < windowX; kx++) {
                    const sx = x - leftX + kx;
                    const sy = y - leftY + ky;
                    let value: number;
                    if (sx >= 0 && sx < raster.width && sy >= 0 && sy < raster.height) {
                      value = raster.get(sx, sy, channel);
                    } else if (mode === "constant") {
                      value = identity;
                    } else {
                      value = referenceAt(raster, sx, sy, channel, mode, 0);
                    }
                    best =
                      operation === "min"
                        ? Math.min(best, value)
                        : Math.max(best, value);
                  }
                }
                assert.equal(actual.get(x, y, channel), best);
              }
            }
          }
        }
      }
    }
  }
  assert.throws(() => slidingExtremum2D(raster, 0, 1, "min"), RangeError);
  assert.throws(() => slidingExtremum2D(raster, 1, 1, "bad" as never), TypeError);
});

import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  KeypointSet,
  ScaleSpacePyramid,
  describeKeypoints,
} from "../../src/vision/index.ts";
import type { Keypoint } from "../../src/vision/index.ts";

function makePyramidImage(width: number, height: number, seed = 123): Raster {
  const random = seeded(seed);
  const data = new Array<number>(width * height);
  for (let index = 0; index < data.length; index++) {
    data[index] = random() * 100;
  }
  return Raster.from(width, height, data, { type: "float32" });
}

test("ScaleSpacePyramid builds levels, DoG stack, sigma bookkeeping, and coordinate maps", () => {
  const image = makePyramidImage(32, 24, 77);
  const pyramid = new ScaleSpacePyramid(image, {
    octaves: 2,
    scalesPerOctave: 3,
    sigma0: 1.6,
    upsampleFirst: true,
  });
  assert.equal(pyramid.octaves, 2);
  assert.equal(pyramid.scalesPerOctave, 3);
  assert.equal(pyramid.levelsPerOctave, 6);
  assert.equal(pyramid.dogLevelsPerOctave, 5);
  assert.equal(pyramid.baseScale, 0.5);
  assert.equal(pyramid.level(0, 0).width, 64);
  assert.equal(pyramid.level(0, 0).height, 48);
  assert.equal(pyramid.level(1, 0).width, 32);
  assert.equal(pyramid.level(1, 0).height, 24);
  assert.equal(pyramid.level(0, 0).type, "float32");
  assert.equal(pyramid.level(0, 0).channels, 1);

  assert.ok(Math.abs(pyramid.sigma(0, 0) - 0.8) < 1e-12);
  assert.ok(Math.abs(pyramid.sigma(1, 0) - 1.6) < 1e-12);
  assert.ok(Math.abs(pyramid.sigma(1, 3) - 3.2) < 1e-12);
  assert.ok(Math.abs(pyramid.relativeSigma(3) - 3.2) < 1e-12);
  assert.ok(Math.abs(pyramid.octaveScale(1) - 1) < 1e-12);

  for (let octave = 0; octave < pyramid.octaves; octave++) {
    for (let index = 0; index < pyramid.dogLevelsPerOctave; index++) {
      const dog = pyramid.dog(octave, index);
      assert.equal(dog.width, pyramid.level(octave, index).width);
      for (const [x, y] of [
        [0, 0],
        [dog.width - 1, dog.height - 1],
        [dog.width >> 1, dog.height >> 1],
      ] as const) {
        assert.equal(
          dog.get(x, y),
          Math.fround(
            pyramid.level(octave, index + 1).get(x, y) -
              pyramid.level(octave, index).get(x, y),
          ),
        );
      }
    }
  }

  // Compare octave-0 level 2 with a direct incremental blur of the base level.
  const expected = SeparableKernel.gaussian(
    Math.sqrt(pyramid.relativeSigma(2) ** 2 - pyramid.relativeSigma(1) ** 2),
  ).apply(pyramid.level(0, 1), { border: "reflect101", type: "float32" });
  let maxError = 0;
  for (let y = 0; y < expected.height; y++) {
    for (let x = 0; x < expected.width; x++) {
      maxError = Math.max(maxError, Math.abs(expected.get(x, y) - pyramid.level(0, 2).get(x, y)));
    }
  }
  assert.ok(maxError < 1e-3, `max error ${maxError}`);

  for (let octave = 0; octave < pyramid.octaves; octave++) {
    for (const [x, y] of [[0, 0], [3, 2], [image.width - 1, image.height - 1]] as const) {
      const mapped = pyramid.toImage(octave, x, y);
      const roundTrip = pyramid.fromImage(octave, mapped[0], mapped[1]);
      assert.ok(Math.abs(roundTrip[0] - x) < 1e-12);
      assert.ok(Math.abs(roundTrip[1] - y) < 1e-12);
    }
  }
  const nearest = pyramid.nearestLevel(pyramid.sigma(0, 1));
  assert.deepEqual(nearest, { octave: 0, index: 1 });
  assert.equal(pyramid.nearestLevel(1e-9).octave, 0);
  assert.equal(pyramid.nearestLevel(1e-9).index, 0);

  assert.equal(pyramid.validate(), true);
  const badDog = pyramid.dog(0, 0);
  badDog.set(0, 0, badDog.get(0, 0) + 1);
  assert.notEqual(pyramid.validate(), true);

  const restored = ScaleSpacePyramid.deserialize(
    new ScaleSpacePyramid(image, { octaves: 2, scalesPerOctave: 3 }).serialize(),
  );
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.sigma(1, 2), pyramid.sigma(1, 2));

  const noDog = new ScaleSpacePyramid(image, {
    octaves: 1,
    scalesPerOctave: 2,
    upsampleFirst: false,
    dog: false,
  });
  assert.equal(noDog.dogLevelsPerOctave, 4);
  assert.throws(() => noDog.dog(0, 0), UnsupportedError);
  assert.equal(noDog.validate(), true);
  assert.equal(noDog.baseScale, 1);
  assert.equal(noDog.level(0, 0).width, 32);
});

test("ScaleSpacePyramid rejects invalid options and inputs", () => {
  const image = makePyramidImage(8, 8);
  assert.throws(() => new ScaleSpacePyramid(null as never), TypeError);
  assert.throws(() => new ScaleSpacePyramid(image, { octaves: 0 }), RangeError);
  assert.throws(() => new ScaleSpacePyramid(image, { scalesPerOctave: 1.5 }), TypeError);
  assert.throws(() => new ScaleSpacePyramid(image, { sigma0: 0 }), RangeError);
  assert.throws(() => new ScaleSpacePyramid(image, { assumedBlur: -1 }), RangeError);
  assert.throws(
    () => new ScaleSpacePyramid(image, { border: "bad" as never }),
    TypeError,
  );
  const pyramid = new ScaleSpacePyramid(image, { octaves: 1 });
  assert.throws(() => pyramid.level(1, 0), RangeError);
  assert.throws(() => pyramid.level(0, pyramid.levelsPerOctave), RangeError);
  assert.throws(() => pyramid.level(0.5, 0), TypeError);
  assert.throws(() => pyramid.sigma(0, -1), RangeError);
  assert.throws(() => pyramid.dog(0, pyramid.dogLevelsPerOctave), RangeError);
  assert.throws(() => pyramid.toImage(0, NaN, 0), TypeError);
  assert.throws(() => pyramid.nearestLevel(0), RangeError);
  assert.throws(
    () => ScaleSpacePyramid.deserialize({ type: "ScaleSpacePyramid", version: 1 }),
    TypeError,
  );
});

function keypointAt(
  x: number,
  y: number,
  response: number,
  extra: Partial<Keypoint> = {},
): Keypoint {
  return {
    x,
    y,
    scale: 1,
    orientation: 0,
    response,
    octave: 0,
    layer: 1,
    ...extra,
  };
}

function naiveTopK(keypoints: Keypoint[], k: number): number[] {
  return keypoints
    .map((_, index) => index)
    .sort((a, b) => {
      const ra = keypoints[a]!.response;
      const rb = keypoints[b]!.response;
      return ra !== rb ? rb - ra : a - b;
    })
    .slice(0, k);
}

function naiveGridSuppress(
  keypoints: Keypoint[],
  cellSize: number,
  perCell: number,
): number[] {
  const buckets = new Map<string, number[]>();
  keypoints.forEach((kp, index) => {
    const key = `${Math.floor(kp.x / cellSize)},${Math.floor(kp.y / cellSize)}`;
    const bucket = buckets.get(key) ?? [];
    buckets.set(key, bucket);
    bucket.push(index);
  });
  const chosen: number[] = [];
  for (const bucket of buckets.values()) {
    bucket.sort((a, b) => {
      const ra = keypoints[a]!.response;
      const rb = keypoints[b]!.response;
      return ra !== rb ? rb - ra : a - b;
    });
    chosen.push(...bucket.slice(0, perCell));
  }
  chosen.sort((a, b) => {
    const ra = keypoints[a]!.response;
    const rb = keypoints[b]!.response;
    return ra !== rb ? rb - ra : a - b;
  });
  return chosen;
}

function naiveAdaptiveSuppress(
  keypoints: Keypoint[],
  k: number,
  robustness: number,
): number[] {
  const radii = keypoints.map((kp, i) => {
    let best = Number.POSITIVE_INFINITY;
    keypoints.forEach((other, j) => {
      if (i === j) return;
      if (other.response > robustness * kp.response) {
        const dx = kp.x - other.x;
        const dy = kp.y - other.y;
        best = Math.min(best, Math.hypot(dx, dy));
      }
    });
    return best;
  });
  const ranked = keypoints
    .map((_, index) => index)
    .sort((a, b) => {
      const ra = radii[a]!;
      const rb = radii[b]!;
      if (ra !== rb) return ra > rb ? -1 : 1;
      const fa = keypoints[a]!.response;
      const fb = keypoints[b]!.response;
      return fa !== fb ? fb - fa : a - b;
    })
    .slice(0, k);
  ranked.sort((a, b) => {
    const fa = keypoints[a]!.response;
    const fb = keypoints[b]!.response;
    return fa !== fb ? fb - fa : a - b;
  });
  return ranked;
}

function naiveRadiusSuppress(keypoints: Keypoint[], radius: number): number[] {
  const order = keypoints
    .map((_, index) => index)
    .sort((a, b) => {
      const ra = keypoints[a]!.response;
      const rb = keypoints[b]!.response;
      return ra !== rb ? rb - ra : a - b;
    });
  const kept: number[] = [];
  for (const index of order) {
    const kp = keypoints[index]!;
    let suppress = false;
    for (const otherIndex of kept) {
      const other = keypoints[otherIndex]!;
      if (Math.hypot(kp.x - other.x, kp.y - other.y) <= radius) {
        suppress = true;
        break;
      }
    }
    if (!suppress) kept.push(index);
  }
  return kept;
}

test("KeypointSet stores columns, updates, selects, and serializes", () => {
  const set = new KeypointSet({ capacity: 2 });
  const first = set.push(keypointAt(1.5, 2.5, 5, { orientation: Number.NaN }));
  assert.equal(first, 0);
  assert.equal(set.x.length, 2);
  const oldX = set.x;
  set.push(keypointAt(3.5, 4.5, 4, { orientation: -1 }));
  set.push(keypointAt(5.5, 6.5, 3, { octave: 1, layer: -2 }));
  assert.notEqual(set.x, oldX);
  assert.equal(set.size, 3);
  assert.ok(set.x.length >= 3);
  assert.equal(set.get(0).x, 1.5);
  assert.ok(Number.isNaN(set.get(0).orientation));
  assert.deepEqual(set.get(2), {
    x: 5.5,
    y: 6.5,
    scale: 1,
    orientation: 0,
    response: 3,
    octave: 1,
    layer: -2,
  });
  set.set(1, keypointAt(7, 8, 9));
  assert.equal(set.get(1).response, 9);
  assert.throws(() => set.get(3), RangeError);
  assert.throws(() => set.get(0.5), TypeError);
  assert.throws(() => set.push(keypointAt(0, 0, Infinity)), TypeError);
  assert.throws(
    () => set.push(keypointAt(0, 0, 1, { orientation: Math.PI })),
    RangeError,
  );
  assert.throws(
    () => set.push(keypointAt(0, 0, 1, { octave: 40000 })),
    RangeError,
  );
  assert.throws(() => set.push(null as never), TypeError);

  const selected = set.select([2, 0, 2]);
  assert.equal(selected.size, 3);
  assert.deepEqual([...selected].map((kp) => kp.response), [3, 5, 3]);
  assert.throws(() => set.select([0, 9]), RangeError);
  assert.deepEqual(set.toArray(), [...set]);
  assert.throws(() => {
    const iterator = set[Symbol.iterator]();
    set.push(keypointAt(9, 9, 1));
    iterator.next();
  }, /modified/i);

  const serialized = JSON.parse(set.serialize());
  assert.equal(serialized.type, "KeypointSet");
  assert.equal(serialized.version, 1);
  assert.equal(serialized.x.length, set.size);
  const restored = KeypointSet.deserialize(set.serialize());
  assert.equal(restored.size, set.size);
  assert.deepEqual(restored.toArray(), set.toArray());
  assert.ok(Number.isNaN(restored.get(0).orientation));
  assert.equal(restored.validate(), true);

  assert.throws(
    () =>
      KeypointSet.deserialize({
        type: "KeypointSet",
        version: 1,
        x: [1],
        y: [2],
        scale: [1],
        orientation: [0],
        response: [1],
        octave: [0],
        layer: [0, 1],
      }),
    TypeError,
  );
});

test("KeypointSet suppression matches naive references and response ordering", () => {
  const random = seeded(2024);
  const keypoints: Keypoint[] = [];
  for (let index = 0; index < 60; index++) {
    keypoints.push(
      keypointAt(
        random() * 40 - 5,
        random() * 30 - 3,
        Math.round(random() * 10) / 2,
      ),
    );
  }
  const set = new KeypointSet();
  for (const keypoint of keypoints) set.push(keypoint);

  for (const k of [0, 1, 5, 20, 100]) {
    assert.deepEqual(
      Array.from(set.topK(k)),
      naiveTopK(keypoints, Math.min(k, keypoints.length)),
    );
  }
  assert.throws(() => set.topK(-1), RangeError);
  assert.throws(() => set.topK(1.5), TypeError);

  for (const cellSize of [2, 7.5, 50]) {
    for (const perCell of [1, 2, 5]) {
      assert.deepEqual(
        Array.from(set.gridSuppress(cellSize, perCell)),
        naiveGridSuppress(keypoints, cellSize, perCell),
      );
    }
  }
  assert.throws(() => set.gridSuppress(0, 1), RangeError);
  assert.throws(() => set.gridSuppress(1, 0), RangeError);

  for (const robustness of [0.9, 0.75, 1]) {
    for (const k of [1, 5, 25, 100]) {
      assert.deepEqual(
        Array.from(set.adaptiveSuppress(k, robustness)),
        naiveAdaptiveSuppress(keypoints, Math.min(k, keypoints.length), robustness),
      );
    }
  }
  assert.throws(() => set.adaptiveSuppress(1, 0), RangeError);
  assert.throws(() => set.adaptiveSuppress(1, 1.2), RangeError);

  for (const radius of [0, 2, 5, 15]) {
    assert.deepEqual(
      Array.from(set.radiusSuppress(radius)),
      naiveRadiusSuppress(keypoints, radius),
    );
  }
  assert.throws(() => set.radiusSuppress(-1), RangeError);
  assert.throws(() => set.radiusSuppress(Number.NaN), TypeError);

  // Deliberate corruption is detected.
  (set as unknown as { _size: number })._size = 1000;
  assert.notEqual(set.validate(), true);
});

test("DescriptorMatrix stores, normalizes, compares, selects, and serializes", () => {
  const matrix = new DescriptorMatrix(3, { capacity: 1 });
  assert.equal(matrix.dimensions, 3);
  assert.equal(matrix.push([3, 4, 0]), 0);
  assert.equal(matrix.push([0, 0, 0]), 1);
  assert.equal(matrix.push([1, -1, 1]), 2);
  assert.equal(matrix.size, 3);
  assert.deepEqual(Array.from(matrix.row(0)), [3, 4, 0]);
  const rowView = matrix.row(0);
  rowView[0] = 6;
  assert.equal(matrix.row(0)[0], 6);
  matrix.row(0)[0] = 3;

  assert.equal(matrix.distance(0, [0, 0, 0]), 5);
  assert.equal(matrix.distance(0, matrix, 1), 5);
  assert.equal(matrix.distance(0, [0, 0, 0], undefined, "l2squared"), 25);
  assert.ok(Math.abs(matrix.distance(0, [1, 0, 0], undefined, "cosine") - (1 - 0.6)) < 1e-6);
  assert.equal(matrix.distance(1, [0, 0, 0], undefined, "cosine"), 0);
  assert.equal(matrix.distance(1, [1, 0, 0], undefined, "cosine"), 1);
  assert.throws(() => matrix.distance(3, [0, 0, 0]), RangeError);
  assert.throws(() => matrix.distance(0, [0, 0]), RangeError);
  assert.throws(() => matrix.distance(0, [0, 0, 0], undefined, "bad" as never), TypeError);
  assert.throws(() => matrix.push([1, 2]), RangeError);
  assert.throws(() => matrix.push([1, 2, Number.NaN]), TypeError);
  assert.throws(() => matrix.push([1, 2, 1e300]), RangeError);

  const selected = matrix.select([2, 0, 2]);
  assert.equal(selected.size, 3);
  assert.deepEqual(Array.from(selected.row(0)), [1, -1, 1]);
  assert.deepEqual(Array.from(selected.row(1)), [3, 4, 0]);

  const normalized = new DescriptorMatrix(2);
  normalized.push([3, 4]);
  normalized.push([0, 0]);
  normalized.normalize();
  assert.ok(Math.abs(normalized.row(0)[0]! - 0.6) < 1e-6);
  assert.ok(Math.abs(normalized.row(0)[1]! - 0.8) < 1e-6);
  assert.deepEqual(Array.from(normalized.row(1)), [0, 0]);
  const root = new DescriptorMatrix(2);
  root.push([3, 4]);
  root.push([0, 0]);
  root.normalize("root");
  assert.ok(Math.abs(root.row(0)[0]! - Math.sqrt(3 / 7)) < 1e-6);
  assert.ok(Math.abs(root.row(0)[1]! - Math.sqrt(4 / 7)) < 1e-6);
  assert.deepEqual(Array.from(root.row(1)), [0, 0]);
  assert.throws(() => normalized.normalize("bad" as never), TypeError);
  const negative = new DescriptorMatrix(2);
  negative.push([-1, 2]);
  assert.throws(() => negative.normalize("root"), RangeError);
  assert.deepEqual(Array.from(negative.row(0)), [-1, 2]);

  const serialized = JSON.parse(matrix.serialize());
  assert.equal(serialized.type, "DescriptorMatrix");
  assert.equal(serialized.dimensions, 3);
  assert.equal(serialized.values.length, 9);
  const restored = DescriptorMatrix.deserialize(matrix.serialize());
  assert.deepEqual(restored.toArray(), matrix.toArray());
  assert.equal(restored.validate(), true);
  assert.throws(
    () => DescriptorMatrix.deserialize({ type: "DescriptorMatrix", version: 1, dimensions: 2, values: [1] }),
    TypeError,
  );

  const adopted = new Float32Array([1, 2, 3, 4]);
  const view = new DescriptorMatrix(2, { data: adopted, copy: false });
  assert.equal(view.data, adopted);
  assert.equal(view.size, 2);
  assert.equal(view.validate(), true);
  const copied = new DescriptorMatrix(2, { data: adopted, copy: true });
  assert.notEqual(copied.data, adopted);
  assert.equal(copied.size, 2);
  assert.throws(
    () => new DescriptorMatrix(2, { data: new Float64Array(4), copy: false }),
    TypeError,
  );
  assert.throws(() => new DescriptorMatrix(2, { data: new Float32Array(3), copy: false }), RangeError);
  assert.throws(() => new DescriptorMatrix(0), RangeError);

  (matrix as unknown as { _size: number })._size = 100;
  assert.notEqual(matrix.validate(), true);
});

test("BinaryDescriptorSet packs bits, computes Hamming distance, and serializes", () => {
  const bits = Array.from({ length: 64 }, (_, index) =>
    index === 0 || index === 31 || index === 32 || index === 63 ? 1 : 0,
  );
  const set = new BinaryDescriptorSet(64);
  assert.equal(set.bits, 64);
  assert.equal(set.wordsPerDescriptor, 2);
  assert.equal(set.push(bits), 0);
  assert.equal(set.push(new Uint32Array([1, 0x8000_0000])), 1);
  assert.deepEqual(Array.from(set.row(0)), [0x8000_0001, 0x8000_0001]);
  assert.equal(set.bit(0, 0), 1);
  assert.equal(set.bit(0, 31), 1);
  assert.equal(set.bit(0, 32), 1);
  assert.equal(set.bit(0, 1), 0);
  assert.equal(set.hamming(0, set, 1), 2);
  assert.equal(set.hamming(0, new Uint32Array([1, 0])), 3);
  assert.equal(set.hamming(1, set, 1), 0);
  assert.throws(() => set.bit(0, 64), RangeError);
  assert.throws(() => set.bit(0, -1), RangeError);
  assert.throws(() => set.push([1, 2, 3]), RangeError);
  assert.throws(() => set.push(new Array(64).fill(2)), RangeError);
  assert.throws(() => set.push([0, 1, 2]), RangeError);
  assert.throws(() => set.hamming(0, new Uint32Array([1])), RangeError);
  assert.throws(() => new BinaryDescriptorSet(31), RangeError);
  assert.throws(() => new BinaryDescriptorSet(0), RangeError);

  const selected = set.select([1, 0]);
  assert.deepEqual(Array.from(selected.row(0)), [1, 0x8000_0000]);
  assert.deepEqual(Array.from(selected.row(1)), [0x8000_0001, 0x8000_0001]);

  const serialized = JSON.parse(set.serialize());
  assert.equal(serialized.type, "BinaryDescriptorSet");
  assert.equal(serialized.bits, 64);
  assert.deepEqual(serialized.values, Array.from(set.data.subarray(0, 4)));
  const restored = BinaryDescriptorSet.deserialize(set.serialize());
  assert.deepEqual(restored.toArray(), set.toArray());
  assert.equal(restored.hamming(0, restored, 1), 2);
  assert.equal(restored.validate(), true);
  assert.throws(
    () => BinaryDescriptorSet.deserialize({ type: "BinaryDescriptorSet", version: 1, bits: 64, values: [1] }),
    TypeError,
  );

  (set as unknown as { _words: number })._words = 4;
  assert.notEqual(set.validate(), true);
});

function makePatternImage(width: number, height: number): Raster {
  const blobs = [
    [width * 0.3, height * 0.25, 0.22, 1.1],
    [width * 0.7, height * 0.4, 0.16, -0.9],
    [width * 0.45, height * 0.75, 0.19, 0.8],
    [width * 0.18, height * 0.62, 0.12, 0.6],
  ] as const;
  const data = new Array<number>(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let value = 100;
      for (const [cx, cy, sigma, amplitude] of blobs) {
        const dx = (x - cx) / (sigma * width);
        const dy = (y - cy) / (sigma * height);
        value += amplitude * 60 * Math.exp(-(dx * dx + dy * dy) / 2);
      }
      data[y * width + x] = value;
    }
  }
  return Raster.from(width, height, data, { type: "float32" });
}

test("describeKeypoints computes SIFT and RootSIFT descriptors", () => {
  const image = makePyramidImage(40, 40, 11);
  const keypoints = new KeypointSet();
  keypoints.push(
    keypointAt(20, 20, 8, {
      scale: 1.6,
      orientation: 0.3,
      octave: 0,
      layer: 1,
    }),
  );
  keypoints.push(
    keypointAt(22, 18, 7, {
      scale: 2,
      orientation: -0.7,
      octave: 0,
      layer: 2,
    }),
  );

  const result = describeKeypoints(image, keypoints);
  assert.equal(result.keypoints.size, 2);
  assert.equal(result.keypoints.validate(), true);
  assert.ok(
    Math.abs(result.keypoints.get(0).orientation - 0.3) < 1e-6,
  );
  assert.ok(
    Math.abs(result.keypoints.get(1).orientation + 0.7) < 1e-6,
  );
  assert.ok(result.descriptors instanceof DescriptorMatrix);
  const descriptors = result.descriptors as DescriptorMatrix;
  assert.equal(descriptors.dimensions, 128);
  assert.equal(descriptors.size, 2);
  assert.equal(descriptors.validate(), true);
  for (let row = 0; row < descriptors.size; row++) {
    const values = descriptors.row(row);
    let sumSquares = 0;
    for (const value of values) sumSquares += value * value;
    assert.ok(Math.abs(Math.sqrt(sumSquares) - 1) < 1e-5);
  }

  const rootResult = describeKeypoints(image, keypoints, {
    kind: "rootsift",
  });
  const root = rootResult.descriptors as DescriptorMatrix;
  const expected = DescriptorMatrix.deserialize(descriptors.serialize());
  expected.normalize("root");
  for (let row = 0; row < root.size; row++) {
    for (let index = 0; index < root.dimensions; index++) {
      assert.ok(
        Math.abs(root.row(row)[index]! - expected.row(row)[index]!) < 1e-5,
      );
    }
  }

  const custom = describeKeypoints(image, keypoints, {
    gridSize: 2,
    bins: 6,
    magnification: 2,
  });
  const customDescriptors = custom.descriptors as DescriptorMatrix;
  assert.equal(customDescriptors.dimensions, 24);
  assert.equal(customDescriptors.size, 2);

  const repeated = describeKeypoints(image, keypoints);
  assert.deepEqual(
    Array.from((repeated.descriptors as DescriptorMatrix).toArray()[0]!),
    Array.from(descriptors.row(0)),
  );

  const pyramid = new ScaleSpacePyramid(image, {
    octaves: 1,
    scalesPerOctave: 3,
  });
  const fromPyramid = describeKeypoints(image, keypoints, { pyramid });
  assert.deepEqual(
    Array.from((fromPyramid.descriptors as DescriptorMatrix).toArray()[0]!),
    Array.from(descriptors.row(0)),
  );

  const empty = describeKeypoints(image, new KeypointSet());
  assert.equal(empty.keypoints.size, 0);
  assert.equal((empty.descriptors as DescriptorMatrix).size, 0);
  assert.equal((empty.descriptors as DescriptorMatrix).dimensions, 128);

  const constant = Raster.zeros(16, 16, { type: "float32" }).fill(5);
  const constantKeypoints = new KeypointSet();
  constantKeypoints.push(
    keypointAt(7, 7, 3, {
      scale: 1.6,
      orientation: Number.NaN,
      octave: 0,
      layer: 1,
    }),
  );
  const constantResult = describeKeypoints(constant, constantKeypoints);
  assert.equal(constantResult.keypoints.get(0).orientation, 0);
  assert.deepEqual(
    Array.from((constantResult.descriptors as DescriptorMatrix).row(0)),
    new Array(128).fill(0),
  );
});

test("describeKeypoints assigns orientation from a gradient histogram", () => {
  const size = 32;
  const horizontal = Raster.from(
    size,
    size,
    Array.from({ length: size * size }, (_, index) => (index % size) * 2),
    { type: "float32" },
  );
  const vertical = Raster.from(
    size,
    size,
    Array.from(
      { length: size * size },
      (_, index) => Math.floor(index / size) * 2,
    ),
    { type: "float32" },
  );
  const keypoints = new KeypointSet();
  keypoints.push(
    keypointAt(16, 16, 5, {
      scale: 1.6,
      orientation: Number.NaN,
      octave: 0,
      layer: 1,
    }),
  );

  const horizontalResult = describeKeypoints(horizontal, keypoints);
  assert.equal(horizontalResult.keypoints.size, 1);
  const horizontalAngle = horizontalResult.keypoints.get(0).orientation;
  assert.ok(Number.isFinite(horizontalAngle));
  assert.ok(Math.abs(horizontalAngle) < 0.2);

  const verticalResult = describeKeypoints(vertical, keypoints);
  const verticalAngle = verticalResult.keypoints.get(0).orientation;
  assert.ok(Number.isFinite(verticalAngle));
  assert.ok(Math.abs(Math.abs(verticalAngle) - Math.PI / 2) < 0.2);
});

test("describeKeypoints SIFT descriptors are rotation invariant", () => {
  const size = 65;
  const image = makePatternImage(size, size);
  const rotatedData = new Array<number>(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      rotatedData[y * size + x] =
        image.get(size - 1 - x, size - 1 - y);
    }
  }
  const rotated = Raster.from(size, size, rotatedData, { type: "float32" });
  const original = new KeypointSet();
  original.push(
    keypointAt(32, 32, 6, {
      scale: 2,
      orientation: 0.5,
      octave: 0,
      layer: 1,
    }),
  );
  const turned = new KeypointSet();
  turned.push(
    keypointAt(32, 32, 6, {
      scale: 2,
      orientation: 0.5 + Math.PI >= Math.PI
        ? 0.5 - Math.PI
        : 0.5 + Math.PI,
      octave: 0,
      layer: 1,
    }),
  );
  const first = describeKeypoints(image, original)
    .descriptors as DescriptorMatrix;
  const second = describeKeypoints(rotated, turned)
    .descriptors as DescriptorMatrix;
  let maxDifference = 0;
  for (let index = 0; index < first.dimensions; index++) {
    maxDifference = Math.max(
      maxDifference,
      Math.abs(first.row(0)[index]! - second.row(0)[index]!),
    );
  }
  assert.ok(maxDifference < 1e-4, `max difference ${maxDifference}`);
});

test("describeKeypoints computes deterministic BRIEF descriptors", () => {
  const image = makePyramidImage(48, 48, 99);
  const keypoints = new KeypointSet();
  keypoints.push(
    keypointAt(24, 24, 6, {
      scale: 1.6,
      orientation: 0,
      octave: 0,
      layer: 1,
    }),
  );

  const result = describeKeypoints(image, keypoints, {
    kind: "brief",
    seed: 7,
  });
  assert.equal(result.keypoints.size, 1);
  assert.ok(Number.isFinite(result.keypoints.get(0).orientation));
  assert.ok(result.descriptors instanceof BinaryDescriptorSet);
  const descriptors = result.descriptors as BinaryDescriptorSet;
  assert.equal(descriptors.bits, 256);
  assert.equal(descriptors.wordsPerDescriptor, 8);
  assert.equal(descriptors.size, 1);
  assert.equal(descriptors.validate(), true);
  assert.equal(descriptors.hamming(0, descriptors, 0), 0);

  const repeated = describeKeypoints(image, keypoints, {
    kind: "brief",
    seed: 7,
  });
  assert.deepEqual(
    (repeated.descriptors as BinaryDescriptorSet).toArray(),
    descriptors.toArray(),
  );

  const reseeded = describeKeypoints(image, keypoints, {
    kind: "brief",
    seed: 8,
  });
  assert.notDeepEqual(
    (reseeded.descriptors as BinaryDescriptorSet).toArray(),
    descriptors.toArray(),
  );

  const custom = describeKeypoints(image, keypoints, {
    kind: "brief",
    seed: 7,
    bits: 64,
    patchSize: 15,
  });
  const customDescriptors = custom.descriptors as BinaryDescriptorSet;
  assert.equal(customDescriptors.bits, 64);
  assert.equal(customDescriptors.wordsPerDescriptor, 2);

  const constant = Raster.zeros(16, 16, { type: "float32" }).fill(4);
  const constantKeypoints = new KeypointSet();
  constantKeypoints.push(
    keypointAt(7, 7, 1, {
      scale: 1.6,
      orientation: 0,
      octave: 0,
      layer: 1,
    }),
  );
  const zero = describeKeypoints(constant, constantKeypoints, {
    kind: "brief",
    seed: 3,
  });
  assert.equal((zero.descriptors as BinaryDescriptorSet).hamming(
    0,
    new Uint32Array(8),
  ), 0);
});

test("describeKeypoints BRIEF descriptors are rotation invariant", () => {
  const size = 65;
  const image = makePatternImage(size, size);
  const rotatedData = new Array<number>(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      rotatedData[y * size + x] = image.get(size - 1 - x, size - 1 - y);
    }
  }
  const rotated = Raster.from(size, size, rotatedData, { type: "float32" });
  const original = new KeypointSet();
  original.push(
    keypointAt(32, 32, 6, {
      scale: 2,
      orientation: 0.5,
      octave: 0,
      layer: 1,
    }),
  );
  const turned = new KeypointSet();
  turned.push(
    keypointAt(32, 32, 6, {
      scale: 2,
      orientation: 0.5 - Math.PI,
      octave: 0,
      layer: 1,
    }),
  );
  const first = describeKeypoints(image, original, {
    kind: "brief",
    seed: 5,
  }).descriptors as BinaryDescriptorSet;
  const second = describeKeypoints(rotated, turned, {
    kind: "brief",
    seed: 5,
  }).descriptors as BinaryDescriptorSet;
  assert.equal(first.hamming(0, second, 0), 0);
});

test("describeKeypoints rejects invalid inputs and options", () => {
  const image = makePyramidImage(24, 24, 5);
  const keypoints = new KeypointSet();
  keypoints.push(
    keypointAt(12, 12, 4, {
      scale: 1.6,
      orientation: 0,
      octave: 0,
      layer: 1,
    }),
  );
  assert.throws(() => describeKeypoints(null as never, keypoints), TypeError);
  assert.throws(() => describeKeypoints(image, null as never), TypeError);
  assert.throws(() => describeKeypoints(image, keypoints, null as never), TypeError);
  assert.throws(
    () => describeKeypoints(image, keypoints, { kind: "bad" as never }),
    TypeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { gridSize: 0 }),
    RangeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { bins: 1.5 }),
    TypeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { magnification: 0 }),
    RangeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { clip: 0 }),
    RangeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { patchSize: 30 }),
    RangeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { bits: 31 }),
    RangeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { seed: 1.5 }),
    TypeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { border: "bad" as never }),
    TypeError,
  );
  assert.throws(
    () => describeKeypoints(image, keypoints, { pyramid: {} as never }),
    TypeError,
  );
  assert.throws(
    () =>
      describeKeypoints(image, keypoints, {
        assignOrientation: "yes" as never,
      }),
    TypeError,
  );

  const badLevel = new KeypointSet();
  badLevel.push(
    keypointAt(12, 12, 4, {
      scale: 1.6,
      orientation: 0,
      octave: 5,
      layer: 0,
    }),
  );
  assert.throws(() => describeKeypoints(image, badLevel), RangeError);

  const badScale = new KeypointSet();
  badScale.push(
    keypointAt(12, 12, 4, {
      scale: 0,
      orientation: 0,
      octave: 0,
      layer: 1,
    }),
  );
  assert.throws(() => describeKeypoints(image, badScale), RangeError);

  const silent = describeKeypoints(
    image,
    (() => {
      const set = new KeypointSet();
      set.push(
        keypointAt(12, 12, 4, {
          scale: 1.6,
          orientation: Number.NaN,
          octave: 0,
          layer: 1,
        }),
      );
      return set;
    })(),
    { assignOrientation: false },
  );
  assert.equal(silent.keypoints.get(0).orientation, 0);
});

test("describeKeypoints computes ORB rBRIEF descriptors", () => {
  const image = makePyramidImage(48, 48, 99);
  const keypoints = new KeypointSet();
  keypoints.push(
    keypointAt(24, 24, 6, {
      scale: 1.6,
      orientation: 0.4,
      octave: 0,
      layer: 1,
    }),
  );
  const result = describeKeypoints(image, keypoints, { kind: "orb" });
  assert.equal(result.keypoints.size, 1);
  assert.ok(
    Math.abs(result.keypoints.get(0).orientation - 0.4) < 1e-6,
  );
  assert.ok(result.descriptors instanceof BinaryDescriptorSet);
  const orb = result.descriptors as BinaryDescriptorSet;
  assert.equal(orb.bits, 256);
  assert.equal(orb.wordsPerDescriptor, 8);
  assert.equal(orb.validate(), true);
  assert.equal(orb.hamming(0, orb, 0), 0);

  const repeated = describeKeypoints(image, keypoints, {
    kind: "orb",
    seed: 123,
  });
  assert.deepEqual(
    (repeated.descriptors as BinaryDescriptorSet).toArray(),
    orb.toArray(),
  );

  const brief = describeKeypoints(image, keypoints, {
    kind: "brief",
    seed: 0,
  });
  assert.notDeepEqual(
    (brief.descriptors as BinaryDescriptorSet).toArray(),
    orb.toArray(),
  );

  const custom = describeKeypoints(image, keypoints, {
    kind: "orb",
    bits: 64,
    patchSize: 15,
  });
  const customOrb = custom.descriptors as BinaryDescriptorSet;
  assert.equal(customOrb.bits, 64);
  assert.equal(customOrb.wordsPerDescriptor, 2);

  const constant = Raster.zeros(16, 16, { type: "float32" }).fill(4);
  const constantKeypoints = new KeypointSet();
  constantKeypoints.push(
    keypointAt(7, 7, 1, {
      scale: 1.6,
      orientation: 0,
      octave: 0,
      layer: 1,
    }),
  );
  const zero = describeKeypoints(constant, constantKeypoints, {
    kind: "orb",
  });
  assert.equal(
    (zero.descriptors as BinaryDescriptorSet).hamming(
      0,
      new Uint32Array(8),
    ),
    0,
  );
});

test("describeKeypoints ORB descriptors are rotation invariant", () => {
  const size = 65;
  const image = makePatternImage(size, size);
  const rotatedData = new Array<number>(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      rotatedData[y * size + x] = image.get(size - 1 - x, size - 1 - y);
    }
  }
  const rotated = Raster.from(size, size, rotatedData, { type: "float32" });
  const original = new KeypointSet();
  original.push(
    keypointAt(32, 32, 6, {
      scale: 2,
      orientation: 0.5,
      octave: 0,
      layer: 1,
    }),
  );
  const turned = new KeypointSet();
  turned.push(
    keypointAt(32, 32, 6, {
      scale: 2,
      orientation: 0.5 - Math.PI,
      octave: 0,
      layer: 1,
    }),
  );
  const first = describeKeypoints(image, original, {
    kind: "orb",
  }).descriptors as BinaryDescriptorSet;
  const second = describeKeypoints(rotated, turned, {
    kind: "orb",
  }).descriptors as BinaryDescriptorSet;
  assert.equal(first.hamming(0, second, 0), 0);
});
