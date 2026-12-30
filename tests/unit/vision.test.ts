import test from "node:test";
import assert from "node:assert/strict";
import {
  Raster,
  SeparableKernel,
  slidingExtremum2D,
} from "../../src/vision/index.ts";
import type { BorderMode, RasterOptions } from "../../src/vision/index.ts";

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
        data: new ArrayLikeFake(),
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
