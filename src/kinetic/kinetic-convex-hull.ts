import { KineticBase } from "./base.ts";
import type { KineticItem } from "./base.ts";
import type { KineticEvent } from "./event-queue.ts";
import { nextSignTime } from "./polynomial.ts";
import type { CertificatePolynomial } from "./polynomial.ts";
import type {
  KineticConvexHull as KineticConvexHullContract,
  KineticOptions,
} from "./types.ts";

type HullEvent = Record<string, never>;

/**
 * Kinetic convex hull in two dimensions. The maintained attribute is the set of
 * hull vertices for the right-limit of the current time, listed
 * counter-clockwise.
 *
 * Every current hull edge carries a certificate against every other point
 * (the point stays on the inner side of the directed edge), and every
 * consecutive hull triple carries a convexity certificate. When any certificate
 * fails the hull is recomputed from scratch at the event time and the
 * certificates are rebuilt. This reference implementation keeps exactness for
 * arbitrary polynomial motion at the cost of `O(nh)` certificates, rather than
 * the `O(log² n)` tournament update of the fully optimized structure.
 */
export class KineticConvexHull<T>
  extends KineticBase<T, HullEvent>
  implements KineticConvexHullContract<T>
{
  private _hull: number[] = [];

  constructor(options: KineticOptions) {
    super(options);
    if (options.dimensions !== 2) {
      throw new RangeError("KineticConvexHull requires dimensions: 2");
    }
  }

  /** O(h): hull vertex ids in counter-clockwise order at `now`. */
  hull(): number[] {
    return this.canonicalHull();
  }

  /**
   * Rotates the maintained cycle to start at the lexicographically smallest
   * vertex (x, then y, then id) at the current time, matching the canonical
   * output of the from-scratch monotone-chain build.
   */
  private canonicalHull(): number[] {
    const hull = this._hull;
    if (hull.length <= 1) {
      return [...hull];
    }
    let start = 0;
    for (let index = 1; index < hull.length; index++) {
      if (this.compareForHull(hull[index] as number, hull[start] as number) < 0) {
        start = index;
      }
    }
    if (start === 0) {
      return [...hull];
    }
    return hull.slice(start).concat(hull.slice(0, start));
  }

  private xPolynomial(id: number): CertificatePolynomial {
    return this.trajectoryPolynomial(id, 0);
  }

  private yPolynomial(id: number): CertificatePolynomial {
    return this.trajectoryPolynomial(id, 1);
  }

  /** Exact right-limit comparison of the (x, y) coordinates, then id. */
  private compareForHull(left: number, right: number): number {
    const x = this.xPolynomial(left).minus(this.xPolynomial(right))
      .rightSign(this._now);
    if (x !== 0) {
      return x;
    }
    const y = this.yPolynomial(left).minus(this.yPolynomial(right))
      .rightSign(this._now);
    if (y !== 0) {
      return y;
    }
    return left - right;
  }

  /** Whether two objects share both trajectories exactly (coincide forever). */
  private coincident(left: number, right: number): boolean {
    for (let dimension = 0; dimension < 2; dimension++) {
      const a = this.polynomial(left, dimension);
      const b = this.polynomial(right, dimension);
      const length = Math.max(a.length, b.length);
      for (let index = 0; index < length; index++) {
        if ((a[index] ?? 0) !== (b[index] ?? 0)) {
          return false;
        }
      }
    }
    return true;
  }

  /** Exact polynomial `cross(b - a, c - a)`. */
  private orientationPolynomial(
    a: number,
    b: number,
    c: number,
  ): CertificatePolynomial {
    const abx = this.xPolynomial(b).minus(this.xPolynomial(a));
    const aby = this.yPolynomial(b).minus(this.yPolynomial(a));
    const acx = this.xPolynomial(c).minus(this.xPolynomial(a));
    const acy = this.yPolynomial(c).minus(this.yPolynomial(a));
    return abx.times(acy).minus(aby.times(acx));
  }

  /** Exact right-limit orientation of three points. */
  private orientation(a: number, b: number, c: number): number {
    return this.orientationPolynomial(a, b, c).rightSign(this._now);
  }

  /**
   * Andrew's monotone chain under the right-limit order and orientation. Of a
   * group of objects with identical trajectories only the smallest id takes
   * part, so the chosen representative does not depend on which chain reaches
   * the vertex.
   */
  private computeHull(): number[] {
    const sorted = [...this._items.keys()].sort((left, right) =>
      this.compareForHull(left, right));
    const ids: number[] = [];
    for (const id of sorted) {
      const previous = ids[ids.length - 1];
      if (previous === undefined || !this.coincident(previous, id)) {
        ids.push(id);
      }
    }
    if (ids.length <= 1) {
      return ids;
    }
    const lower: number[] = [];
    for (const id of ids) {
      while (
        lower.length >= 2 &&
        this.orientation(
          lower[lower.length - 2] as number,
          lower[lower.length - 1] as number,
          id,
        ) <= 0
      ) {
        lower.pop();
      }
      lower.push(id);
    }
    const upper: number[] = [];
    for (let index = ids.length - 1; index >= 0; index--) {
      const id = ids[index] as number;
      while (
        upper.length >= 2 &&
        this.orientation(
          upper[upper.length - 2] as number,
          upper[upper.length - 1] as number,
          id,
        ) <= 0
      ) {
        upper.pop();
      }
      upper.push(id);
    }
    lower.pop();
    upper.pop();
    return lower.concat(upper);
  }

  private scheduleCertificate(
    key: string,
    polynomial: CertificatePolynomial,
    direction: number,
    schedule: boolean,
  ): number {
    const time = nextSignTime(polynomial, this._now, direction);
    if (schedule) {
      if (Number.isFinite(time)) {
        this._events.schedule(key, time, {});
      } else {
        this._events.cancel(key);
      }
    }
    return time;
  }

  /**
   * Collects (and optionally schedules) the certificates of the current hull.
   * Edge certificates require every other point to stay on the inner side of a
   * directed edge; triple certificates require consecutive vertices to stay a
   * strict left turn.
   */
  private collectCertificates(schedule: boolean): Map<string, number> {
    const times = new Map<string, number>();
    const hull = this._hull;
    if (hull.length < 2) {
      return times;
    }
    for (let index = 0; index < hull.length; index++) {
      const a = hull[index] as number;
      const b = hull[(index + 1) % hull.length] as number;
      for (const point of this._items.keys()) {
        if (point === a || point === b) {
          continue;
        }
        const key = `e:${a}:${b}:${point}`;
        const signed = this.orientationPolynomial(a, b, point);
        const time = this.scheduleCertificate(key, signed, -1, schedule);
        if (Number.isFinite(time)) {
          times.set(key, time);
        }
      }
    }
    if (hull.length >= 3) {
      for (let index = 0; index < hull.length; index++) {
        const a = hull[(index - 1 + hull.length) % hull.length] as number;
        const b = hull[index] as number;
        const c = hull[(index + 1) % hull.length] as number;
        const key = `v:${a}:${b}:${c}`;
        const turn = this.orientationPolynomial(a, b, c);
        const time = this.scheduleCertificate(key, turn, -1, schedule);
        if (Number.isFinite(time)) {
          times.set(key, time);
        }
      }
    }
    return times;
  }

  private rebuild(): void {
    this._hull = this.computeHull();
    this._events.clear();
    this.collectCertificates(true);
  }

  protected onInsert(id: number): void {
    void id;
    this.rebuild();
  }

  protected onDelete(item: KineticItem<T>): void {
    void item;
    this.rebuild();
  }

  protected onSetTrajectory(item: KineticItem<T>): void {
    void item;
    this.rebuild();
  }

  protected processEvent(event: KineticEvent<HullEvent>): boolean {
    void event;
    this.rebuild();
    return true;
  }

  protected validateStructure(): true | string {
    const seen = new Set<number>();
    for (const id of this._hull) {
      if (!this._items.has(id)) {
        return `hull references missing object ${id}`;
      }
      if (seen.has(id)) {
        return `hull contains object ${id} more than once`;
      }
      seen.add(id);
    }
    const expected = this.computeHull();
    const maintained = this.canonicalHull();
    if (expected.length !== maintained.length) {
      return "hull does not match a from-scratch computation";
    }
    for (let index = 0; index < expected.length; index++) {
      if (expected[index] !== maintained[index]) {
        return `hull vertex ${index} does not match a from-scratch computation`;
      }
    }
    const expectedTimes = this.collectCertificates(false);
    for (const [key, time] of expectedTimes) {
      if (!this.sameTime(time, this._events.timeFor(key))) {
        return `certificate ${key} is stale`;
      }
    }
    for (const key of this._events.keys()) {
      if (!expectedTimes.has(key)) {
        return `unexpected certificate ${key}`;
      }
    }
    return true;
  }
}
