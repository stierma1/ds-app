import test from "node:test";
import assert from "node:assert/strict";

import {
  Complex,
  ConvolutionPlan,
  DCTPlan,
  FFTPlan,
  PowerSpectralDensity,
  RealFFTPlan,
  ShortTimeFourierTransform,
  Window,
  blackman,
  createWindow,
  hamming,
  hann,
  kaiser,
  periodogram,
  powerSpectrumFrequencies,
  rectangular,
  welch,
  windowCoherentGain,
  windowEnergy,
} from "../../src/numeric/index.ts";
import type { DCTNormalization, DCTType } from "../../src/numeric/index.ts";

function assertClose(
  actual: number,
  expected: number,
  tolerance = 1e-9,
  label = "",
): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)),
    `${label} ${actual} vs ${expected}`,
  );
}

function assertArrayClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance = 1e-9,
  label = "",
): void {
  assert.equal(actual.length, expected.length, `${label} length`);
  for (let index = 0; index < actual.length; index++) {
    assertClose(actual[index] as number, expected[index] as number, tolerance, `${label}[${index}]`);
  }
}

function directDft(input: ArrayLike<number>, inverse = false): Complex[] {
  const n = input.length;
  const sign = inverse ? 1 : -1;
  const scale = inverse ? 1 / n : 1;
  const result: Complex[] = [];
  for (let k = 0; k < n; k++) {
    let real = 0;
    let imaginary = 0;
    for (let j = 0; j < n; j++) {
      const angle = (sign * 2 * Math.PI * j * k) / n;
      real += (input[j] as number) * Math.cos(angle);
      imaginary += (input[j] as number) * Math.sin(angle);
    }
    result.push(new Complex(real * scale, imaginary * scale));
  }
  return result;
}

test("FFTPlan matches direct DFT across arbitrary lengths and round-trips", () => {
  const sizes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 16, 30, 97, 101, 100];
  for (const n of sizes) {
    const plan = new FFTPlan(n);
    assert.equal(plan.validate(), true, `validate ${n}`);
    const input = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      input[i] = Math.sin(0.37 * i) + 0.5 * Math.cos(1.9 * i + 0.2);
    }
    const forward = plan.forward(input);
    assert.equal(forward.length, n);
    if (n > 0) {
      const reference = directDft(input);
      for (let k = 0; k < n; k++) {
        assertClose(forward[k].real, reference[k].real, 1e-8, `n=${n} re k=${k}`);
        assertClose(forward[k].imaginary, reference[k].imaginary, 1e-8, `n=${n} im k=${k}`);
      }
    }
    const inverse = plan.inverse(forward);
    assert.equal(inverse.length, n);
    for (let i = 0; i < n; i++) {
      assertClose(inverse[i].real, input[i] ?? 0, 1e-8, `n=${n} inv re ${i}`);
      assertClose(inverse[i].imaginary, 0, 1e-8, `n=${n} inv im ${i}`);
    }
    const roundTrip = FFTPlan.deserialize(plan.serialize());
    assert.equal(roundTrip.size, n);
    assert.equal(roundTrip.validate(), true);
  }
  assert.equal(new FFTPlan(16).algorithm, "radix-2");
  assert.equal(new FFTPlan(12).algorithm, "mixed-radix");
  assert.equal(new FFTPlan(7).algorithm, "bluestein");
  assert.equal(new FFTPlan(7).bluesteinSize, 16);
  assert.deepEqual(new FFTPlan(12).factors, [2, 2, 3]);
  assert.deepEqual(new FFTPlan(12).radices, [2, 2, 3]);
});

test("FFTPlan accepts complex inputs, optional outputs, and preserves Parseval", () => {
  const plan = new FFTPlan(9);
  const input = [
    new Complex(1, 2),
    { real: 3, imaginary: -1 },
    { re: 0.5, im: 0.25 },
    4,
    -2,
    0.75,
    new Complex(-1, -1),
    2,
    0,
  ];
  const output = new Array<Complex>(9);
  const returned = plan.forward(input, output);
  assert.equal(returned, output);
  const exact = plan.forward(input);
  for (let k = 0; k < 9; k++) {
    assertClose(output[k].real, exact[k].real, 1e-12);
    assertClose(output[k].imaginary, exact[k].imaginary, 1e-12);
  }
  const recovered = plan.inverse(exact);
  for (let i = 0; i < 9; i++) {
    const element = input[i];
    const re = typeof element === "number" ? element : (element as { real?: number }).real ?? (element as { re?: number }).re ?? 0;
    const im =
      typeof element === "number"
        ? 0
        : (element as { imaginary?: number }).imaginary ??
          (element as { im?: number }).im ??
          0;
    assertClose(recovered[i].real, re, 1e-9);
    assertClose(recovered[i].imaginary, im, 1e-9);
  }
  const realPlan = new FFTPlan(8);
  const x = [1, 2, 3, 4, -1, 0, 2, -3];
  const xf = realPlan.forward(x);
  let timeEnergy = 0;
  let frequencyEnergy = 0;
  for (let i = 0; i < x.length; i++) {
    timeEnergy += (x[i] as number) ** 2;
    frequencyEnergy += xf[i].abs() ** 2;
  }
  assertClose(frequencyEnergy / 8, timeEnergy, 1e-9);
  assert.throws(() => plan.forward([1, 2]), RangeError);
  assert.throws(() => plan.forward(new Array(9).fill(Number.NaN)), TypeError);
});

test("RealFFTPlan returns packed or two-sided spectra and inverts", () => {
  for (const n of [0, 1, 2, 3, 4, 5, 8, 9, 12, 15, 16, 97]) {
    const oneSided = new RealFFTPlan(n);
    const twoSided = new RealFFTPlan(n, { twoSided: true });
    assert.equal(oneSided.validate(), true);
    const input = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      input[i] = Math.cos(0.21 * i) - 0.4 * Math.sin(0.9 * i);
    }
    const packed = oneSided.forward(input);
    const full = twoSided.forward(input);
    const complex = new FFTPlan(n).forward(input);
    assert.equal(packed.length, n === 0 ? 0 : Math.floor(n / 2) + 1);
    assert.equal(full.length, n);
    if (n > 0) {
      for (let k = 0; k < packed.length; k++) {
        assertClose(packed[k].real, complex[k].real, 1e-8, `real n=${n} re ${k}`);
        assertClose(packed[k].imaginary, complex[k].imaginary, 1e-8, `real n=${n} im ${k}`);
      }
      for (let k = 0; k < n; k++) {
        assertClose(full[k].real, complex[k].real, 1e-8, `two n=${n} re ${k}`);
        assertClose(full[k].imaginary, complex[k].imaginary, 1e-8, `two n=${n} im ${k}`);
      }
    }
    const recovered = oneSided.inverse(packed);
    const recoveredTwo = twoSided.inverse(full);
    assert.equal(recovered.length, n);
    for (let i = 0; i < n; i++) {
      assertClose(recovered[i] as number, input[i] as number, 1e-8, `inv n=${n} ${i}`);
      assertClose(recoveredTwo[i] as number, input[i] as number, 1e-8, `inv2 n=${n} ${i}`);
    }
    const restored = RealFFTPlan.deserialize(oneSided.serialize());
    assert.equal(restored.size, n);
    assert.equal(restored.twoSided, false);
    const restoredTwo = RealFFTPlan.deserialize(twoSided.serialize());
    assert.equal(restoredTwo.twoSided, true);
  }
});

test("ConvolutionPlan matches direct convolution and correlation across modes and methods", () => {
  const kernel = [1, 2, -1, 0.5];
  const signal = [2, -1, 3, 0, 4, -2, 1, 0.5, -3, 2, 1];
  const expectedFull = new Array<number>(signal.length + kernel.length - 1).fill(0);
  for (let i = 0; i < signal.length; i++) {
    for (let j = 0; j < kernel.length; j++) {
      expectedFull[i + j] += (signal[i] as number) * (kernel[j] as number);
    }
  }
  const reversed = [...kernel].reverse();
  const expectedCorr = new Array<number>(signal.length + kernel.length - 1).fill(0);
  for (let i = 0; i < signal.length; i++) {
    for (let j = 0; j < reversed.length; j++) {
      expectedCorr[i + j] += (signal[i] as number) * (reversed[j] as number);
    }
  }
  for (const method of ["fft", "direct"] as const) {
    const plan = new ConvolutionPlan(kernel, { method });
    assert.equal(plan.validate(), true);
    assertArrayClose(plan.convolve(signal), expectedFull, 1e-8, method);
    assertArrayClose(plan.convolution(signal, "full"), expectedFull, 1e-8, method);
    assertArrayClose(plan.overlapAdd(signal), expectedFull, 1e-8, `${method} ola`);
    assertArrayClose(plan.overlapSave(signal), expectedFull, 1e-8, `${method} ols`);
    assertArrayClose(plan.correlate(signal), expectedCorr, 1e-8, `${method} corr`);
    const same = plan.same(signal);
    const sameExpected = expectedFull.slice(Math.floor((kernel.length - 1) / 2), Math.floor((kernel.length - 1) / 2) + signal.length);
    assertArrayClose(same, sameExpected, 1e-8, `${method} same`);
    const valid = plan.valid(signal);
    const validExpected = expectedFull.slice(kernel.length - 1, kernel.length - 1 + signal.length - kernel.length + 1);
    assertArrayClose(valid, validExpected, 1e-8, `${method} valid`);
    const out = new Float64Array(signal.length + kernel.length - 1);
    const returned = plan.convolve(signal, out);
    assert.equal(returned, out);
    assertArrayClose(out, expectedFull, 1e-8, `${method} out`);
    const restored = ConvolutionPlan.deserialize(plan.serialize());
    assertArrayClose(restored.convolve(signal), expectedFull, 1e-8, `${method} roundtrip`);
  }
  const box = new ConvolutionPlan([1, 1, 1, 1], { fftSize: 8 });
  const boxExpected = new Array<number>(signal.length + 3).fill(0);
  for (let i = 0; i < signal.length; i++) {
    for (let j = 0; j < 4; j++) boxExpected[i + j] += signal[i] as number;
  }
  assertArrayClose(box.overlapAdd(signal, 3), boxExpected, 1e-8, "block add");
  assertArrayClose(box.overlapSave(signal, 3), boxExpected, 1e-8, "block save");
});

test("DCTPlan types I-IV match direct definitions and invert", () => {
  const sizes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12];
  for (const type of [2, 3, 4] as const) {
    for (const normalization of ["orthonormal", "unnormalized"] as const) {
      for (const n of sizes) {
        const plan = new DCTPlan(n, { type, normalization });
        assert.equal(plan.validate(), true);
        const x = new Array<number>(n);
        for (let i = 0; i < n; i++) {
          x[i] = Math.sin(0.3 * i + 0.1) + 0.2 * i;
        }
        const y = plan.forward(x);
        const direct = directDct(type, normalization, x);
        assertArrayClose(y, direct, 1e-8, `dct ${type} ${normalization} n=${n}`);
        const back = plan.inverse(y);
        if (n > 0) {
          assertArrayClose(back, x, 1e-8, `idct ${type} ${normalization} n=${n}`);
        }
        const restored = DCTPlan.deserialize(plan.serialize());
        assertArrayClose(restored.forward(x), y, 1e-12);
      }
    }
  }
  for (const normalization of ["orthonormal", "unnormalized"] as const) {
    for (const n of [2, 3, 4, 5, 6, 8, 9, 12]) {
      const plan = new DCTPlan(n, { type: 1, normalization });
      const x = new Array<number>(n);
      for (let i = 0; i < n; i++) x[i] = Math.sin(0.4 * i) - 0.1 * i;
      const y = plan.forward(x);
      assertArrayClose(y, directDct(1, normalization, x), 1e-8, `dct1 ${normalization} n=${n}`);
      assertArrayClose(plan.inverse(y), x, 1e-8, `idct1 ${normalization} n=${n}`);
    }
  }
  assert.throws(() => new DCTPlan(1, { type: 1 }), RangeError);
});

function directDct(
  type: DCTType,
  normalization: DCTNormalization,
  input: ArrayLike<number>,
): number[] {
  const n = input.length;
  const result = new Array<number>(n).fill(0);
  if (n === 0) return result;
  const orthonormal = normalization === "orthonormal";
  if (type === 1) {
    for (let k = 0; k < n; k++) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const weightInput = i === 0 || i === n - 1 ? 1 : 2;
        sum += weightInput * (input[i] as number) * Math.cos((Math.PI * i * k) / (n - 1));
      }
      if (!orthonormal) {
        result[k] = sum;
      } else {
        const scale = 1 / Math.sqrt(2 * (n - 1));
        let target = 0;
        const uk = k === 0 || k === n - 1 ? 1 : 2;
        for (let i = 0; i < n; i++) {
          const ui = i === 0 || i === n - 1 ? 1 : 2;
          target +=
            scale *
            Math.sqrt(ui * uk) *
            (input[i] as number) *
            Math.cos((Math.PI * i * k) / (n - 1));
        }
        result[k] = target;
      }
    }
    return result;
  }
  if (type === 2) {
    for (let k = 0; k < n; k++) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        sum += (input[i] as number) * Math.cos((Math.PI * k * (i + 0.5)) / n);
      }
      if (orthonormal) {
        sum *= k === 0 ? 1 / Math.sqrt(n) : Math.sqrt(2 / n);
      }
      result[k] = sum;
    }
    return result;
  }
  if (type === 3) {
    for (let k = 0; k < n; k++) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const weight = i === 0 ? 1 : 2;
        sum += weight * (input[i] as number) * Math.cos((Math.PI * i * (k + 0.5)) / n);
      }
      if (orthonormal) {
        let ortho = (input[0] as number) / Math.sqrt(n);
        for (let i = 1; i < n; i++) {
          ortho += Math.sqrt(2 / n) * (input[i] as number) * Math.cos((Math.PI * i * (k + 0.5)) / n);
        }
        result[k] = ortho;
      } else {
        result[k] = sum;
      }
    }
    return result;
  }
  for (let k = 0; k < n; k++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += (input[i] as number) * Math.cos((Math.PI * (i + 0.5) * (k + 0.5)) / n);
    }
    if (orthonormal) sum *= Math.sqrt(2 / n);
    result[k] = sum;
  }
  return result;
}

test("Windows make symmetry explicit and report gain and energy", () => {
  const periodic = hann(4);
  assertArrayClose(periodic, [0, 0.5, 1, 0.5], 1e-12);
  const symmetric = hann(5, { symmetry: "symmetric" });
  assertArrayClose(symmetric, [0, 0.5, 1, 0.5, 0], 1e-12);
  assertArrayClose(rectangular(3), [1, 1, 1], 1e-12);
  assertArrayClose(hamming(1), [1], 1e-12);
  assertArrayClose(blackman(1), [1], 1e-12);
  assertArrayClose(kaiser(1), [1], 1e-12);
  const kaiserWindow = kaiser(5, { beta: 6, symmetry: "symmetric" });
  assertClose(kaiserWindow[0] as number, kaiserWindow[4] as number, 1e-12);
  assertClose(kaiserWindow[2] as number, 1, 1e-12);
  assertClose(windowCoherentGain([1, 2, 3]), 2, 1e-12);
  assertClose(windowEnergy([1, 2, 3]), 14, 1e-12);
  const win = new Window("hann", 8);
  assert.equal(win.validate(), true);
  assert.equal(win.type, "hann");
  assert.equal(win.symmetry, "periodic");
  assert.equal(win.size, 8);
  assertArrayClose(win.toArray(), createWindow("hann", 8), 1e-12);
  assertClose(win.coherentGain(), 0.5, 1e-12);
  assertClose(win.energy(), 3, 1e-12);
  assert.equal(win.stats().size, 8);
  const restored = Window.deserialize(win.serialize());
  assertArrayClose(restored.toArray(), win.toArray(), 1e-12);
  assert.throws(() => hann(-1), RangeError);
  assert.throws(() => hann(2, { symmetry: "bad" as "periodic" }), TypeError);
  assert.throws(() => kaiser(4, -1), RangeError);
});

test("ShortTimeFourierTransform frames, magnitudes, power, frequencies, and serialization", () => {
  const signal = new Array<number>(32);
  for (let i = 0; i < signal.length; i++) {
    signal[i] = Math.cos((2 * Math.PI * 4 * i) / 32) + 0.2 * Math.sin((2 * Math.PI * 7 * i) / 32);
  }
  const stft = new ShortTimeFourierTransform({
    frameSize: 8,
    fftSize: 16,
    hopSize: 4,
    window: "rectangular",
    pad: false,
  });
  assert.equal(stft.validate(), true);
  assert.equal(stft.binCount, 9);
  assert.equal(stft.frameCount(signal), 7);
  assert.equal(stft.frameCount(32), 7);
  const frames = stft.frames(signal);
  assert.equal(frames.length, 7);
  assert.equal(frames[0].length, 8);
  const transformed = stft.transform(signal);
  assert.equal(transformed.length, 7);
  assert.equal(transformed[0].length, 9);
  const magnitude = stft.magnitude(signal);
  const power = stft.power(signal);
  assert.equal(magnitude.rows, 7);
  assert.equal(magnitude.columns, 9);
  assert.equal(power.rows, 7);
  for (let f = 0; f < 7; f++) {
    for (let k = 0; k < 9; k++) {
      assertClose(magnitude.get(f, k), transformed[f][k].abs(), 1e-9);
      assertClose(power.get(f, k), transformed[f][k].abs() ** 2, 1e-8);
    }
  }
  const freqs = stft.frequencies(32);
  assert.equal(freqs.length, 9);
  assertClose(freqs[1] as number, 2, 1e-12);
  const padded = new ShortTimeFourierTransform(8, { hopSize: 4, pad: true, twoSided: true });
  assert.equal(padded.binCount, 8);
  assert.equal(padded.frameCount(10), 3);
  assert.equal(padded.magnitude(signal).columns, 8);
  assert.equal(padded.validate(), true);
  const restored = ShortTimeFourierTransform.deserialize(stft.serialize());
  assert.equal(restored.frameSize, stft.frameSize);
  assert.equal(restored.fftSize, stft.fftSize);
  assert.equal(restored.hopSize, stft.hopSize);
  assertArrayClose(restored.magnitude(signal).toArray(), magnitude.toArray(), 1e-12);
  const custom = new ShortTimeFourierTransform({
    frameSize: 4,
    hopSize: 4,
    window: [1, 2, 3, 4],
  });
  assert.equal(custom.windowType, "custom");
  const customRestored = ShortTimeFourierTransform.deserialize(custom.serialize());
  assert.equal(customRestored.windowType, "custom");
  assertArrayClose(customRestored.window, [1, 2, 3, 4], 1e-12);
});

test("PowerSpectralDensity periodogram and Welch helpers match analytic sinusoid power", () => {
  const n = 64;
  const fs = 8;
  const bin = 5;
  const signal = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    signal[i] = Math.cos((2 * Math.PI * bin * i) / n);
  }
  const psd = new PowerSpectralDensity({
    frameSize: n,
    fftSize: n,
    hopSize: n / 2,
    sampleRate: fs,
    window: "rectangular",
  });
  assert.equal(psd.validate(), true);
  const estimate = psd.periodogram(signal);
  assert.equal(estimate.length, n / 2 + 1);
  // One-sided rectangular periodogram of a unit cosine: |X|^2 = (n/2)^2,
  // divided by fs * sum(w^2) = fs * n, doubled for the mirrored bin.
  assertClose(estimate[bin] as number, n / (2 * fs), 1e-9, "periodogram bin");
  // Frequency mapping.
  const frequencies = psd.frequencies();
  assert.equal(frequencies.length, n / 2 + 1);
  assertClose(frequencies[bin] as number, (bin * fs) / n, 1e-12);
  const welchEstimate = psd.welch(signal);
  assert.equal(welchEstimate.length, n / 2 + 1);
  // Welch averages overlapping frames of the same periodic signal; peak remains.
  const maxBin = (values: Float64Array): number => {
    let best = 0;
    for (let i = 1; i < values.length; i++) {
      if ((values[i] as number) > (values[best] as number)) best = i;
    }
    return best;
  };
  assert.equal(maxBin(welchEstimate), bin);
  assertClose(welchEstimate[bin] as number, estimate[bin] as number, 1e-9);
  const spectrumScaling = new PowerSpectralDensity({
    frameSize: n,
    fftSize: n,
    sampleRate: fs,
    window: "rectangular",
    scaling: "spectrum",
  }).periodogram(signal);
  assertClose(spectrumScaling[bin] as number, n / 2, 1e-9, "spectrum bin");
  const constant = new PowerSpectralDensity({
    frameSize: 8,
    fftSize: 8,
    window: "rectangular",
    detrend: "none",
  });
  const dc = constant.periodogram(new Array(8).fill(1));
  // density scaling: |8|^2 / (1 * 8) = 8 at DC.
  assertClose(dc[0] as number, 8, 1e-9);
  const detrended = constant.periodogram(new Array(8).fill(1), { detrend: "constant" });
  assertClose(detrended[0] as number, 0, 1e-9);
  const restored = PowerSpectralDensity.deserialize(psd.serialize());
  assertArrayClose(restored.periodogram(signal), estimate, 1e-12);
  assertArrayClose(periodogram(signal, { frameSize: n, fftSize: n, sampleRate: fs, window: "rectangular" }), estimate, 1e-12);
  assertArrayClose(welch(signal, { frameSize: n, fftSize: n, hopSize: n / 2, sampleRate: fs, window: "rectangular" }), welchEstimate, 1e-12);
  const f = powerSpectrumFrequencies(8, 16, false);
  assertArrayClose(f, [0, 2, 4, 6, 8], 1e-12);
});
