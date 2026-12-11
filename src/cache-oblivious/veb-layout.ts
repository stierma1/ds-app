/**
 * Van Emde Boas order for a perfect binary tree of `height` levels, indexed by
 * heap position (`0` is the root, children of `i` are `2i + 1` and `2i + 2`).
 * The top tree of `ceil(height / 2)` levels is laid out recursively first, then
 * every bottom subtree from left to right, so a root-to-leaf path crosses a
 * block boundary only `O(log_B n)` times for every block size `B`.
 *
 * O(n) time; the recursion depth is `O(log height)`.
 */
export function vebPositions(height: number): Int32Array {
  if (height <= 0) {
    return new Int32Array(0);
  }
  const slotCount = 2 ** height - 1;
  const positions = new Int32Array(slotCount);
  let next = 0;
  const place = (rootHeap: number, levels: number): void => {
    if (levels === 1) {
      positions[rootHeap] = next++;
      return;
    }
    const topHeight = Math.ceil(levels / 2);
    const bottomHeight = levels - topHeight;
    place(rootHeap, topHeight);
    // Leaves of the top tree, left to right: heap indices of depth
    // `topHeight - 1` below `rootHeap` are contiguous.
    const width = 2 ** (topHeight - 1);
    const first = (rootHeap + 1) * width - 1;
    for (let offset = 0; offset < width; offset++) {
      const topLeaf = first + offset;
      place(2 * topLeaf + 1, bottomHeight);
      place(2 * topLeaf + 2, bottomHeight);
    }
  };
  place(0, height);
  return positions;
}
