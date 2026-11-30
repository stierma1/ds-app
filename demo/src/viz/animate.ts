/**
 * Layout transition helpers.
 *
 * Renderers rebuild their SVG on every operation (simple and leak-free) and animate
 * from the previous layout's node positions to the new ones. Previous positions live
 * in a WeakMap keyed by host element, so nothing outlives the page section.
 */
export interface Point {
  x: number;
  y: number;
}

const runs = new WeakMap<HTMLElement, number>();
const previous = new WeakMap<HTMLElement, Map<string, Point>>();

export function easeOutCubic(t: number): number {
  return 1 - (1 - t) ** 3;
}

export function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

/** Run an animation loop for `host`, cancelling any loop already running on it. */
export function animateLayout(
  host: HTMLElement,
  frame: (t: number) => void,
  duration = 260,
): void {
  const running = runs.get(host);
  if (running !== undefined) {
    cancelAnimationFrame(running);
    runs.delete(host);
  }
  if (duration <= 0 || prefersReducedMotion() || typeof requestAnimationFrame !== "function") {
    frame(1);
    return;
  }
  const start = performance.now();
  const step = (now: number): void => {
    const t = Math.min(1, (now - start) / duration);
    frame(easeOutCubic(t));
    if (t < 1) {
      runs.set(host, requestAnimationFrame(step));
    } else {
      runs.delete(host);
    }
  };
  runs.set(host, requestAnimationFrame(step));
}

/** Stop a running layout animation and forget cached positions for `host`. */
export function disposeLayout(host: HTMLElement): void {
  const running = runs.get(host);
  if (running !== undefined) {
    cancelAnimationFrame(running);
    runs.delete(host);
  }
  previous.delete(host);
}

/** Positions from the previous render of `host` (empty on first render). */
export function previousPositions(host: HTMLElement): ReadonlyMap<string, Point> {
  return previous.get(host) ?? new Map();
}

/** Record the positions just painted, for the next render to animate from. */
export function rememberPositions(host: HTMLElement, next: Map<string, Point>): void {
  previous.set(host, next);
}

export function lerpPoint(from: Point | undefined, to: Point, t: number): Point {
  if (!from) return to;
  return {
    x: from.x + (to.x - from.x) * t,
    y: from.y + (to.y - from.y) * t,
  };
}
