import {
  parseSerialized,
  readObject,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import {
  resolveBorderMode,
  type BorderMode,
} from "../core/raster.ts";
import { Raster } from "./raster.ts";
import { SeparableKernel } from "./separable-kernel.ts";

export interface ScaleSpaceOptions {
  octaves?: number;
  scalesPerOctave?: number;
  sigma0?: number;
  assumedBlur?: number;
  upsampleFirst?: boolean;
  border?: BorderMode;
  dog?: boolean;
}

interface ResolvedScaleSpaceOptions {
  octaves: number;
  scalesPerOctave: number;
  sigma0: number;
  assumedBlur: number;
  upsampleFirst: boolean;
  border: BorderMode;
  dog: boolean;
}

function assertOptions(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  return value as Record<string, unknown>;
}

function assertPositiveInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function assertPositiveNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function assertNonNegativeNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function defaultOctaves(width: number, height: number): number {
  const smallest = Math.min(width, height);
  if (smallest <= 1) {
    return 1;
  }
  return Math.max(1, Math.floor(Math.log2(smallest)) - 3);
}

function blurRaster(
  source: Raster,
  sigma: number,
  border: BorderMode,
): Raster {
  if (!(sigma > 0)) {
    return source.clone();
  }
  return SeparableKernel.gaussian(sigma).apply(source, {
    border,
    type: "float32",
  });
}

function makeBaseImage(source: Raster): Raster {
  if (source.channels > 1) {
    return source.toGray().convert("float32");
  }
  if (source.type === "float32") {
    return source.clone();
  }
  return source.convert("float32");
}

function octaveDimensions(
  width: number,
  height: number,
  octave: number,
): { width: number; height: number } {
  let w = width;
  let h = height;
  for (let level = 0; level < octave; level++) {
    w = Math.ceil(w / 2);
    h = Math.ceil(h / 2);
  }
  return { width: w, height: h };
}

type SerializedScaleSpaceSource = ReturnType<typeof JSON.parse>;

export class ScaleSpacePyramid {
  readonly octaves: number;
  readonly scalesPerOctave: number;
  readonly levelsPerOctave: number;
  readonly dogLevelsPerOctave: number;
  readonly baseScale: number;

  private readonly _source: Raster;
  private readonly _options: ResolvedScaleSpaceOptions;
  private readonly _levels: Raster[][];
  private readonly _dogs: Raster[][] | undefined;

  constructor(source: Raster, options: ScaleSpaceOptions = {}) {
    if (!(source instanceof Raster)) {
      throw new TypeError("source must be a Raster");
    }
    const input = assertOptions(options);
    const octaves =
      input.octaves === undefined
        ? defaultOctaves(source.width, source.height)
        : assertPositiveInteger(input.octaves, "octaves");
    const scalesPerOctave =
      input.scalesPerOctave === undefined
        ? 3
        : assertPositiveInteger(input.scalesPerOctave, "scalesPerOctave");
    const sigma0 =
      input.sigma0 === undefined
        ? 1.6
        : assertPositiveNumber(input.sigma0, "sigma0");
    const assumedBlur =
      input.assumedBlur === undefined
        ? 0.5
        : assertNonNegativeNumber(input.assumedBlur, "assumedBlur");
    const upsampleFirst =
      input.upsampleFirst === undefined
        ? true
        : assertBoolean(input.upsampleFirst, "upsampleFirst");
    const border = resolveBorderMode(input.border);
    const dog =
      input.dog === undefined ? true : assertBoolean(input.dog, "dog");

    const resolved: ResolvedScaleSpaceOptions = {
      octaves,
      scalesPerOctave,
      sigma0,
      assumedBlur,
      upsampleFirst,
      border,
      dog,
    };
    this._options = resolved;
    this.octaves = octaves;
    this.scalesPerOctave = scalesPerOctave;
    this.levelsPerOctave = scalesPerOctave + 3;
    this.dogLevelsPerOctave = scalesPerOctave + 2;
    this.baseScale = upsampleFirst ? 0.5 : 1;

    this._source = source.clone();

    let base = makeBaseImage(source);
    if (upsampleFirst) {
      base = base.resize(base.width * 2, base.height * 2, {
        interpolation: "bilinear",
        border: resolved.border,
      });
    }

    const levelsPerOctave = this.levelsPerOctave;
    const levels: Raster[][] = [];
    for (let octave = 0; octave < octaves; octave++) {
      let start: Raster;
      if (octave === 0) {
        const existing = assumedBlur / this.baseScale;
        const incremental =
          sigma0 > existing
            ? Math.sqrt(sigma0 * sigma0 - existing * existing)
            : 0;
        start = blurRaster(base, incremental, border);
      } else {
        const previous = levels[octave - 1] as Raster[];
        start = (previous[scalesPerOctave] as Raster).downsample2();
      }
      const octaveLevels = new Array<Raster>(levelsPerOctave);
      octaveLevels[0] = start;
      let previousRelative = sigma0;
      for (let index = 1; index < levelsPerOctave; index++) {
        const relative = sigma0 * Math.pow(2, index / scalesPerOctave);
        const incremental = Math.sqrt(
          Math.max(0, relative * relative - previousRelative * previousRelative),
        );
        octaveLevels[index] = blurRaster(
          octaveLevels[index - 1] as Raster,
          incremental,
          border,
        );
        previousRelative = relative;
      }
      levels.push(octaveLevels);
    }
    this._levels = levels;

    if (dog) {
      const dogLevels: Raster[][] = [];
      for (let octave = 0; octave < octaves; octave++) {
        const octaveLevels = levels[octave] as Raster[];
        const octaveDogs = new Array<Raster>(this.dogLevelsPerOctave);
        for (let index = 0; index < this.dogLevelsPerOctave; index++) {
          const first = octaveLevels[index] as Raster;
          const second = octaveLevels[index + 1] as Raster;
          const result = new Raster({
            width: first.width,
            height: first.height,
            channels: 1,
            type: "float32",
          });
          const firstData = first.data;
          const secondData = second.data;
          const targetData = result.data;
          for (let position = 0; position < targetData.length; position++) {
            targetData[position] =
              (secondData[position] as number) -
              (firstData[position] as number);
          }
          octaveDogs[index] = result;
        }
        dogLevels.push(octaveDogs);
      }
      this._dogs = dogLevels;
    } else {
      this._dogs = undefined;
    }
  }

  private assertOctave(octave: unknown): number {
    if (typeof octave !== "number" || !Number.isInteger(octave)) {
      throw new TypeError("octave must be an integer");
    }
    if (octave < 0 || octave >= this.octaves) {
      throw new RangeError("octave is out of range");
    }
    return octave;
  }

  private assertLevelIndex(index: unknown): number {
    if (typeof index !== "number" || !Number.isInteger(index)) {
      throw new TypeError("index must be an integer");
    }
    if (index < 0 || index >= this.levelsPerOctave) {
      throw new RangeError("index is out of range");
    }
    return index;
  }

  private assertDogIndex(index: unknown): number {
    if (typeof index !== "number" || !Number.isInteger(index)) {
      throw new TypeError("index must be an integer");
    }
    if (index < 0 || index >= this.dogLevelsPerOctave) {
      throw new RangeError("index is out of range");
    }
    return index;
  }

  private assertCoordinate(value: unknown, name: string): number {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name} must be a finite number`);
    }
    return value;
  }

  level(octave: number, index: number): Raster {
    const o = this.assertOctave(octave);
    const i = this.assertLevelIndex(index);
    return (this._levels[o] as Raster[])[i] as Raster;
  }

  dog(octave: number, index: number): Raster {
    const o = this.assertOctave(octave);
    const i = this.assertDogIndex(index);
    if (this._dogs === undefined) {
      throw new UnsupportedError("dog levels were not built");
    }
    return (this._dogs[o] as Raster[])[i] as Raster;
  }

  sigma(octave: number, index: number): number {
    const o = this.assertOctave(octave);
    const i = this.assertLevelIndex(index);
    return (
      this._options.sigma0 *
      Math.pow(2, o + i / this._options.scalesPerOctave) *
      this.baseScale
    );
  }

  relativeSigma(index: number): number {
    const i = this.assertLevelIndex(index);
    return this._options.sigma0 * Math.pow(2, i / this._options.scalesPerOctave);
  }

  octaveScale(octave: number): number {
    const o = this.assertOctave(octave);
    return this.baseScale * Math.pow(2, o);
  }

  toImage(octave: number, x: number, y: number): [number, number] {
    const scale = this.octaveScale(octave);
    const px = this.assertCoordinate(x, "x");
    const py = this.assertCoordinate(y, "y");
    return [(px + 0.5) * scale - 0.5, (py + 0.5) * scale - 0.5];
  }

  fromImage(octave: number, x: number, y: number): [number, number] {
    const scale = this.octaveScale(octave);
    const px = this.assertCoordinate(x, "x");
    const py = this.assertCoordinate(y, "y");
    return [(px + 0.5) / scale - 0.5, (py + 0.5) / scale - 0.5];
  }

  nearestLevel(sigma: number): { octave: number; index: number } {
    if (typeof sigma !== "number" || !Number.isFinite(sigma)) {
      throw new TypeError("sigma must be a finite number");
    }
    if (sigma <= 0) {
      throw new RangeError("sigma must be positive");
    }
    const base = this._options.sigma0 * this.baseScale;
    const position = Math.log2(sigma / base);
    const scales = this._options.scalesPerOctave;
    if (position <= 0) {
      return { octave: 0, index: 0 };
    }
    let octave = Math.floor(position + 1e-12);
    if (octave >= this.octaves - 1) {
      octave = this.octaves - 1;
      let index = Math.round((position - octave) * scales);
      if (index < 0) {
        index = 0;
      } else if (index >= this.levelsPerOctave) {
        index = this.levelsPerOctave - 1;
      }
      return { octave, index };
    }
    if (octave < 0) {
      octave = 0;
    }
    let index = Math.round((position - octave) * scales);
    if (index >= scales) {
      octave += 1;
      index = 0;
    }
    if (index < 0) {
      index = 0;
    } else if (index >= this.levelsPerOctave) {
      index = this.levelsPerOctave - 1;
    }
    return { octave, index };
  }

  validate(): true | string {
    if (!(this._source instanceof Raster)) {
      return "source must be a Raster";
    }
    if (this._source.validate() !== true) {
      return "source raster is malformed";
    }
    if (!Number.isInteger(this.octaves) || this.octaves < 1) {
      return "octaves must be a positive integer";
    }
    if (!Number.isInteger(this.scalesPerOctave) || this.scalesPerOctave < 1) {
      return "scalesPerOctave must be a positive integer";
    }
    if (this.levelsPerOctave !== this.scalesPerOctave + 3) {
      return "levelsPerOctave does not match scalesPerOctave";
    }
    if (this.dogLevelsPerOctave !== this.scalesPerOctave + 2) {
      return "dogLevelsPerOctave does not match scalesPerOctave";
    }
    if (!Number.isFinite(this._options.sigma0) || this._options.sigma0 <= 0) {
      return "sigma0 must be positive";
    }
    if (
      !Number.isFinite(this._options.assumedBlur) ||
      this._options.assumedBlur < 0
    ) {
      return "assumedBlur must be non-negative";
    }
    if (this._options.octaves !== this.octaves) {
      return "octave count does not match options";
    }
    if (this._options.scalesPerOctave !== this.scalesPerOctave) {
      return "scalesPerOctave does not match options";
    }
    const expectedBaseScale = this._options.upsampleFirst ? 0.5 : 1;
    if (this.baseScale !== expectedBaseScale) {
      return "baseScale does not match upsampleFirst";
    }
    if (!Array.isArray(this._levels) || this._levels.length !== this.octaves) {
      return "level octaves have the wrong shape";
    }
    const baseWidth =
      this._source.width * (this._options.upsampleFirst ? 2 : 1);
    const baseHeight =
      this._source.height * (this._options.upsampleFirst ? 2 : 1);
    for (let octave = 0; octave < this.octaves; octave++) {
      const octaveLevels = this._levels[octave];
      if (!Array.isArray(octaveLevels) || octaveLevels.length !== this.levelsPerOctave) {
        return "level count in an octave is wrong";
      }
      const expected = octaveDimensions(baseWidth, baseHeight, octave);
      for (let index = 0; index < octaveLevels.length; index++) {
        const level = octaveLevels[index];
        if (!(level instanceof Raster)) {
          return "a level is not a Raster";
        }
        if (
          level.width !== expected.width ||
          level.height !== expected.height ||
          level.channels !== 1 ||
          level.type !== "float32"
        ) {
          return "a level has the wrong shape or type";
        }
        if (level.validate() !== true) {
          return "a level raster is malformed";
        }
      }
    }
    if (this._options.dog) {
      if (!Array.isArray(this._dogs) || this._dogs.length !== this.octaves) {
        return "dog octaves have the wrong shape";
      }
      const dogs = this._dogs as Raster[][];
      for (let octave = 0; octave < this.octaves; octave++) {
        const octaveDogs: unknown = dogs[octave];
        const octaveLevels = this._levels[octave] as Raster[];
        if (
          !Array.isArray(octaveDogs) ||
          octaveDogs.length !== this.dogLevelsPerOctave
        ) {
          return "dog level count in an octave is wrong";
        }
        const dogLevels = octaveDogs as Raster[];
        for (let index = 0; index < this.dogLevelsPerOctave; index++) {
          const dog: unknown = dogLevels[index];
          if (!(dog instanceof Raster)) {
            return "a dog level is not a Raster";
          }
          const first = octaveLevels[index] as Raster;
          const second = octaveLevels[index + 1] as Raster;
          if (
            dog.width !== first.width ||
            dog.height !== first.height ||
            dog.channels !== 1 ||
            dog.type !== "float32"
          ) {
            return "a dog level has the wrong shape or type";
          }
          if (dog.validate() !== true) {
            return "a dog raster is malformed";
          }
          const total = dog.width * dog.height;
          const stride = Math.max(1, Math.floor(total / 4096));
          const dogData = dog.data;
          const firstData = first.data;
          const secondData = second.data;
          for (let position = 0; position < total; position += stride) {
            if (
              dogData[position] !==
              Math.fround(
                (secondData[position] as number) - (firstData[position] as number),
              )
            ) {
              return "a dog level does not match the difference of levels";
            }
          }
          if (total > 0) {
            const last = total - 1;
            if (
              dogData[last] !==
              Math.fround(
                (secondData[last] as number) - (firstData[last] as number),
              )
            ) {
              return "a dog level does not match the difference of levels";
            }
          }
        }
      }
    } else if (this._dogs !== undefined) {
      return "unexpected dog levels";
    }
    return true;
  }

  serialize(): string {
    const sourceRecord = JSON.parse(this._source.serialize()) as SerializedScaleSpaceSource;
    return serializeRecord("ScaleSpacePyramid", {
      source: sourceRecord,
      options: {
        octaves: this._options.octaves,
        scalesPerOctave: this._options.scalesPerOctave,
        sigma0: this._options.sigma0,
        assumedBlur: this._options.assumedBlur,
        upsampleFirst: this._options.upsampleFirst,
        border: this._options.border,
        dog: this._options.dog,
      },
    });
  }

  static deserialize(json: unknown): ScaleSpacePyramid {
    const record = parseSerialized(json, "ScaleSpacePyramid");
    const sourceRecord = readObject(record.source, "source");
    const optionsRecord = readObject(record.options, "options");
    const source = Raster.deserialize(sourceRecord);
    const pyramid = new ScaleSpacePyramid(
      source,
      optionsRecord as unknown as ScaleSpaceOptions,
    );
    if (pyramid.validate() !== true) {
      throw new TypeError("serialized scale space pyramid is malformed");
    }
    return pyramid;
  }
}
