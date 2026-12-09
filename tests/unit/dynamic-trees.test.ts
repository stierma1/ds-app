import test from "node:test";
import assert from "node:assert/strict";

import {
  EulerTourTree,
  LinkCutTree,
  TopTree,
} from "../../src/index.ts";
import type {
  DynamicTreeOptions,
  NodeId,
} from "../../src/index.ts";

const numericOptions: DynamicTreeOptions<number, number> = {
  measure: (value) => value,
  combine: (a, b) => a + b,
  identity: 0,
};

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function randomInt(random: () => number, min: number, max: number): number {
  return min + Math.floor(random() * (max - min + 1));
}

function choose<T>(random: () => number, values: readonly T[]): T {
  return values[randomInt(random, 0, values.length - 1)] as T;
}

/** Naive rooted forest used as the differential reference. */
class ModelForest {
  readonly values = new Map<NodeId, number>();
  readonly adjacency = new Map<NodeId, Set<NodeId>>();
  readonly parentOf = new Map<NodeId, NodeId>();

  add(id: NodeId, value: number): void {
    this.values.set(id, value);
    this.adjacency.set(id, new Set());
  }

  delete(id: NodeId): boolean {
    if ((this.adjacency.get(id) as Set<NodeId>).size !== 0) {
      return false;
    }
    this.values.delete(id);
    this.adjacency.delete(id);
    this.parentOf.delete(id);
    return true;
  }

  set(id: NodeId, value: number): void {
    this.values.set(id, value);
  }

  root(v: NodeId): NodeId {
    let current = v;
    while (this.parentOf.has(current)) {
      current = this.parentOf.get(current) as NodeId;
    }
    return current;
  }

  link(child: NodeId, parent: NodeId): boolean {
    if (child === parent || this.parentOf.has(child)) {
      return false;
    }
    if (this.root(child) === this.root(parent)) {
      return false;
    }
    (this.adjacency.get(child) as Set<NodeId>).add(parent);
    (this.adjacency.get(parent) as Set<NodeId>).add(child);
    this.parentOf.set(child, parent);
    return true;
  }

  cut(child: NodeId): boolean {
    const parent = this.parentOf.get(child);
    if (parent === undefined) {
      return false;
    }
    (this.adjacency.get(child) as Set<NodeId>).delete(parent);
    (this.adjacency.get(parent) as Set<NodeId>).delete(child);
    this.parentOf.delete(child);
    return true;
  }

  evert(v: NodeId): void {
    if (!this.parentOf.has(v)) {
      return;
    }
    const visited = new Set<NodeId>([v]);
    this.parentOf.delete(v);
    const stack: NodeId[] = [v];
    while (stack.length !== 0) {
      const current = stack.pop() as NodeId;
      for (const neighbor of this.adjacency.get(current) as Set<NodeId>) {
        if (visited.has(neighbor)) {
          continue;
        }
        visited.add(neighbor);
        this.parentOf.set(neighbor, current);
        stack.push(neighbor);
      }
    }
  }

  connected(a: NodeId, b: NodeId): boolean {
    return this.root(a) === this.root(b);
  }

  lca(a: NodeId, b: NodeId): NodeId | undefined {
    if (!this.connected(a, b)) {
      return undefined;
    }
    const ancestors = new Set<NodeId>();
    let current: NodeId | undefined = a;
    while (current !== undefined) {
      ancestors.add(current);
      current = this.parentOf.get(current);
    }
    current = b;
    while (current !== undefined) {
      if (ancestors.has(current)) {
        return current;
      }
      current = this.parentOf.get(current);
    }
    return undefined;
  }

  pathNodes(a: NodeId, b: NodeId): NodeId[] {
    const ancestor = this.lca(a, b);
    if (ancestor === undefined) {
      throw new Error("path endpoints are disconnected");
    }
    const left: NodeId[] = [];
    let current: NodeId | undefined = a;
    while (current !== ancestor) {
      if (current === undefined) {
        throw new Error("path ancestor missing");
      }
      left.push(current);
      current = this.parentOf.get(current);
    }
    left.push(ancestor);
    const right: NodeId[] = [];
    current = b;
    while (current !== ancestor) {
      if (current === undefined) {
        throw new Error("path ancestor missing");
      }
      right.push(current);
      current = this.parentOf.get(current);
    }
    right.reverse();
    return left.concat(right);
  }

  subtreeNodes(v: NodeId): NodeId[] {
    const parent = this.parentOf.get(v);
    const found: NodeId[] = [];
    const stack: Array<[NodeId, NodeId | undefined]> = [[v, parent]];
    while (stack.length !== 0) {
      const [current, from] = stack.pop() as [NodeId, NodeId | undefined];
      found.push(current);
      for (const neighbor of this.adjacency.get(current) as Set<NodeId>) {
        if (neighbor !== from) {
          stack.push([neighbor, current]);
        }
      }
    }
    return found;
  }

  treeNodes(v: NodeId): NodeId[] {
    const root = this.root(v);
    const found: NodeId[] = [];
    const stack: Array<[NodeId, NodeId | undefined]> = [[root, undefined]];
    while (stack.length !== 0) {
      const [current, from] = stack.pop() as [NodeId, NodeId | undefined];
      found.push(current);
      for (const neighbor of this.adjacency.get(current) as Set<NodeId>) {
        if (neighbor !== from) {
          stack.push([neighbor, current]);
        }
      }
    }
    return found;
  }

  treeCount(): number {
    const roots = new Set<NodeId>();
    for (const id of this.values.keys()) {
      roots.add(this.root(id));
    }
    return roots.size;
  }
}

function sumValues(model: ModelForest, nodes: readonly NodeId[]): number {
  let total = 0;
  for (const id of nodes) {
    total += model.values.get(id) as number;
  }
  return total;
}

test("LinkCutTree links, cuts, queries, and validates the documented example", () => {
  const forest = new LinkCutTree<number, number>(numericOptions);
  const [a, b, c] = [forest.makeNode(1), forest.makeNode(2), forest.makeNode(3)];
  assert.equal(forest.link(b, a), true);
  assert.equal(forest.link(c, b), true);
  assert.equal(forest.link(c, b), false, "a non-root cannot be linked again");
  assert.equal(forest.link(a, c), false, "a link would create a cycle");
  assert.equal(forest.pathAggregate(a, c), 6);
  assert.equal(forest.pathLength(a, c), 2);
  assert.equal(forest.lca(a, c), a);
  assert.equal(forest.findRoot(a), a);
  assert.equal(forest.parent(c), b);
  assert.equal(forest.parent(a), undefined);
  assert.equal(forest.cut(c), true);
  assert.equal(forest.connected(a, c), false);
  assert.equal(forest.cut(c), false);
  assert.equal(forest.deleteNode(b), false);
  assert.equal(forest.deleteNode(c), true);
  assert.equal(forest.size, 2);
  assert.equal(forest.treeCount, 1);
  assert.equal(forest.validate(), true);
});

test("EulerTourTree answers subtree and tree aggregates after rerooting", () => {
  const forest = new EulerTourTree<number, number>({
    ...numericOptions,
    seed: 9,
  });
  const [a, b, c, d] = [
    forest.makeNode(1),
    forest.makeNode(2),
    forest.makeNode(3),
    forest.makeNode(4),
  ];
  assert.equal(forest.link(b, a), true);
  assert.equal(forest.link(c, b), true);
  assert.equal(forest.link(d, c), true);
  assert.equal(forest.subtreeAggregate(c), 7);
  assert.equal(forest.subtreeSize(c), 2);
  assert.equal(forest.treeAggregate(d), 10);
  assert.equal(forest.validate(), true);
  forest.reroot(c);
  assert.equal(forest.findRoot(a), c);
  assert.equal(forest.parent(a), b);
  assert.equal(forest.parent(b), c);
  assert.equal(forest.subtreeAggregate(c), 10);
  assert.equal(forest.subtreeSize(c), 4);
  assert.equal(forest.validate(), true);
});

test("TopTree combines path and subtree queries", () => {
  const forest = new TopTree<number, number>(numericOptions);
  const [a, b, c, d] = [
    forest.makeNode(1),
    forest.makeNode(2),
    forest.makeNode(3),
    forest.makeNode(4),
  ];
  forest.link(b, a);
  forest.link(c, b);
  forest.link(d, a);
  assert.equal(forest.pathAggregate(c, d), 10);
  assert.equal(forest.pathLength(c, d), 3);
  assert.equal(forest.lca(c, d), a);
  assert.equal(forest.subtreeAggregate(b), 5);
  assert.equal(forest.subtreeSize(b), 2);
  assert.equal(forest.treeAggregate(c), 10);
  assert.equal(forest.validate(), true);
});

test("LinkCutTree matches a naive forest under random link/cut/evert operations", () => {
  const random = seeded(0x25_0001);
  const forest = new LinkCutTree<number, number>(numericOptions);
  const model = new ModelForest();
  let nextValue = 1;

  for (let step = 0; step < 1200; step++) {
    const ids = [...model.values.keys()];
    const operation = randomInt(random, 0, 99);
    if (operation < 18 || ids.length < 2) {
      const value = nextValue++;
      const id = forest.makeNode(value);
      model.add(id, value);
      continue;
    }
    if (operation < 40) {
      const child = choose(random, ids);
      const parent = choose(random, ids);
      const expected = model.link(child, parent);
      assert.equal(forest.link(child, parent), expected, `link ${child}->${parent}`);
    } else if (operation < 56) {
      const child = choose(random, ids);
      const expected = model.cut(child);
      assert.equal(forest.cut(child), expected, `cut ${child}`);
    } else if (operation < 68) {
      const v = choose(random, ids);
      forest.evert(v);
      model.evert(v);
      const probe = choose(random, ids);
      assert.equal(forest.findRoot(probe), model.root(probe));
      continue;
    } else if (operation < 78) {
      const v = choose(random, ids);
      const value = nextValue++;
      forest.set(v, value);
      model.set(v, value);
    } else if (operation < 90) {
      const a = choose(random, ids);
      const b = choose(random, ids);
      if (model.connected(a, b)) {
        const expected = sumValues(model, model.pathNodes(a, b));
        assert.equal(forest.pathAggregate(a, b), expected, `path ${a}-${b}`);
        assert.equal(
          forest.pathLength(a, b),
          model.pathNodes(a, b).length - 1,
          `path length ${a}-${b}`,
        );
      } else {
        assert.throws(() => forest.pathAggregate(a, b), RangeError);
      }
    } else if (operation < 94) {
      const a = choose(random, ids);
      const b = choose(random, ids);
      assert.equal(forest.lca(a, b), model.lca(a, b), `lca ${a}-${b}`);
    } else if (operation < 99) {
      const v = choose(random, ids);
      const subtree = model.subtreeNodes(v);
      assert.equal(forest.subtreeAggregate(v), sumValues(model, subtree), `subtree ${v}`);
      assert.equal(forest.subtreeSize(v), subtree.length, `subtree size ${v}`);
      assert.equal(
        forest.treeAggregate(v),
        sumValues(model, model.treeNodes(v)),
        `tree ${v}`,
      );
    } else {
      const v = choose(random, ids);
      assert.equal(forest.findRoot(v), model.root(v));
      assert.equal(forest.parent(v), model.parentOf.get(v));
      assert.equal(forest.treeCount, model.treeCount());
    }
    assert.equal(forest.validate(), true, `step ${step}`);
  }
});

test("LinkCutTree lazy path updates accumulate and preserve the current root", () => {
  const random = seeded(0x25_0002);
  const forest = new LinkCutTree<number, number>({
    ...numericOptions,
    apply: (aggregate, delta, count) => aggregate + delta * count,
  });
  const model = new ModelForest();
  const extras = new Map<NodeId, number>();
  for (let value = 1; value <= 12; value++) {
    const id = forest.makeNode(value);
    model.add(id, value);
    extras.set(id, 0);
  }
  const ids = [...model.values.keys()];
  for (let index = 1; index < ids.length; index++) {
    assert.equal(forest.link(ids[index] as NodeId, ids[0] as NodeId), true);
    assert.equal(model.link(ids[index] as NodeId, ids[0] as NodeId), true);
  }

  for (let step = 0; step < 200; step++) {
    const a = choose(random, ids);
    const b = choose(random, ids);
    const delta = randomInt(random, -4, 7);
    const rootBefore = forest.findRoot(a);
    forest.pathUpdate(a, b, delta);
    assert.equal(forest.findRoot(a), rootBefore, "pathUpdate preserves the root");
    for (const id of model.pathNodes(a, b)) {
      extras.set(id, (extras.get(id) as number) + delta);
    }
    let expected = 0;
    const path = model.pathNodes(a, b);
    for (const id of path) {
      expected += (model.values.get(id) as number) + (extras.get(id) as number);
    }
    assert.equal(forest.pathAggregate(a, b), expected, `step ${step}`);
  }
  assert.equal(forest.validate(), true);
});

test("EulerTourTree matches a naive forest for subtree operations", () => {
  const random = seeded(0x25_0003);
  const options: DynamicTreeOptions<number, number> = {
    ...numericOptions,
    seed: 0x1234,
  };
  const forest = new EulerTourTree<number, number>(options);
  const model = new ModelForest();
  let nextValue = 1;

  for (let step = 0; step < 1200; step++) {
    const ids = [...model.values.keys()];
    const operation = randomInt(random, 0, 99);
    if (operation < 20 || ids.length < 2) {
      const value = nextValue++;
      const id = forest.makeNode(value);
      model.add(id, value);
      continue;
    }
    if (operation < 42) {
      const child = choose(random, ids);
      const parent = choose(random, ids);
      const expected = model.link(child, parent);
      assert.equal(forest.link(child, parent), expected, `link ${child}->${parent}`);
    } else if (operation < 58) {
      const child = choose(random, ids);
      const expected = model.cut(child);
      assert.equal(forest.cut(child), expected, `cut ${child}`);
    } else if (operation < 70) {
      const v = choose(random, ids);
      forest.reroot(v);
      model.evert(v);
      const probe = choose(random, ids);
      assert.equal(forest.findRoot(probe), model.root(probe));
      continue;
    } else if (operation < 80) {
      const v = choose(random, ids);
      const value = nextValue++;
      forest.set(v, value);
      model.set(v, value);
    } else if (operation < 92) {
      const v = choose(random, ids);
      const nodes = model.subtreeNodes(v);
      assert.equal(forest.subtreeAggregate(v), sumValues(model, nodes), `subtree ${v}`);
      assert.equal(forest.subtreeSize(v), nodes.length, `subtree size ${v}`);
    } else {
      const v = choose(random, ids);
      const nodes = model.treeNodes(v);
      assert.equal(forest.treeAggregate(v), sumValues(model, nodes), `tree ${v}`);
      assert.equal(forest.findRoot(v), model.root(v));
      assert.equal(forest.parent(v), model.parentOf.get(v));
      assert.equal(forest.treeCount, model.treeCount());
    }
    assert.equal(forest.validate(), true, `step ${step}`);
  }
});

test("TopTree matches a naive forest for mixed path and subtree operations", () => {
  const random = seeded(0x25_0004);
  const forest = new TopTree<number, number>(numericOptions);
  const model = new ModelForest();
  let nextValue = 1;

  for (let step = 0; step < 900; step++) {
    const ids = [...model.values.keys()];
    const operation = randomInt(random, 0, 99);
    if (operation < 16 || ids.length < 2) {
      const value = nextValue++;
      const id = forest.makeNode(value);
      model.add(id, value);
      continue;
    }
    if (operation < 36) {
      const child = choose(random, ids);
      const parent = choose(random, ids);
      const expected = model.link(child, parent);
      assert.equal(forest.link(child, parent), expected, `link ${child}->${parent}`);
    } else if (operation < 50) {
      const child = choose(random, ids);
      const expected = model.cut(child);
      assert.equal(forest.cut(child), expected, `cut ${child}`);
    } else if (operation < 62) {
      const v = choose(random, ids);
      forest.reroot(v);
      model.evert(v);
      continue;
    } else if (operation < 72) {
      const v = choose(random, ids);
      const value = nextValue++;
      forest.set(v, value);
      model.set(v, value);
    } else if (operation < 84) {
      const a = choose(random, ids);
      const b = choose(random, ids);
      if (model.connected(a, b)) {
        assert.equal(
          forest.pathAggregate(a, b),
          sumValues(model, model.pathNodes(a, b)),
          `path ${a}-${b}`,
        );
        assert.equal(forest.lca(a, b), model.lca(a, b), `lca ${a}-${b}`);
      } else {
        assert.throws(() => forest.pathAggregate(a, b), RangeError);
      }
    } else if (operation < 94) {
      const v = choose(random, ids);
      const nodes = model.subtreeNodes(v);
      assert.equal(forest.subtreeAggregate(v), sumValues(model, nodes), `subtree ${v}`);
      assert.equal(forest.subtreeSize(v), nodes.length);
    } else {
      const v = choose(random, ids);
      assert.equal(
        forest.treeAggregate(v),
        sumValues(model, model.treeNodes(v)),
      );
      assert.equal(forest.findRoot(v), model.root(v));
      assert.equal(forest.treeCount, model.treeCount());
    }
    assert.equal(forest.validate(), true, `step ${step}`);
  }
});

test("dynamic trees serialize and deserialize with stable handles", () => {
  const build = <F extends {
    makeNode(value: number): NodeId;
    link(child: NodeId, parent: NodeId): boolean;
    evert?(v: NodeId): void;
    reroot(v: NodeId): void;
  }>(forest: F): NodeId[] => {
    const ids = [1, 2, 3, 4, 5].map((value) => forest.makeNode(value));
    forest.link(ids[1] as NodeId, ids[0] as NodeId);
    forest.link(ids[2] as NodeId, ids[1] as NodeId);
    forest.link(ids[3] as NodeId, ids[0] as NodeId);
    forest.link(ids[4] as NodeId, ids[3] as NodeId);
    forest.reroot(ids[2] as NodeId);
    return ids;
  };

  const lct = new LinkCutTree<number, number>(numericOptions);
  const lctIds = build(lct);
  const lctCopy = LinkCutTree.deserialize<number, number>(
    lct.serialize(),
    numericOptions,
  );
  assert.deepEqual(
    lctIds.map((id) => lctCopy.get(id)),
    lctIds.map((id) => lct.get(id)),
  );
  assert.deepEqual(
    lctIds.map((id) => lctCopy.parent(id)),
    lctIds.map((id) => lct.parent(id)),
  );
  assert.equal(lctCopy.pathAggregate(lctIds[4] as NodeId, lctIds[1] as NodeId), 12);
  assert.equal(lctCopy.validate(), true);

  const ettOptions: DynamicTreeOptions<number, number> = { ...numericOptions, seed: 4 };
  const ett = new EulerTourTree<number, number>(ettOptions);
  const ettIds = build(ett);
  const ettCopy = EulerTourTree.deserialize<number, number>(
    ett.serialize(),
    ettOptions,
  );
  assert.deepEqual(
    ettIds.map((id) => ettCopy.parent(id)),
    ettIds.map((id) => ett.parent(id)),
  );
  assert.equal(ettCopy.subtreeAggregate(ettIds[3] as NodeId), 9);
  assert.equal(ettCopy.validate(), true);

  const top = new TopTree<number, number>(numericOptions);
  const topIds = build(top);
  const topCopy = TopTree.deserialize<number, number>(
    top.serialize(),
    numericOptions,
  );
  assert.deepEqual(
    topIds.map((id) => topCopy.parent(id)),
    topIds.map((id) => top.parent(id)),
  );
  assert.equal(topCopy.pathAggregate(topIds[4] as NodeId, topIds[1] as NodeId), 12);
  assert.equal(topCopy.validate(), true);
});

test("validate reports stale aggregates and inconsistent parent pointers", () => {
  const lct = new LinkCutTree<number, number>(numericOptions);
  const a = lct.makeNode(1);
  (
    (lct as unknown as {
      nodes: Map<NodeId, { aggregate: number }>;
    }).nodes.get(a) as { aggregate: number }
  ).aggregate = -1;
  assert.notEqual(lct.validate(), true);

  const ett = new EulerTourTree<number, number>({
    ...numericOptions,
    seed: 5,
  });
  const b = ett.makeNode(1);
  (
    ett as unknown as {
      nodes: Map<NodeId, { aggregate: number }>;
    }
  ).nodes.get(b)!.aggregate = -1;
  assert.notEqual(ett.validate(), true);
});

test("EulerTourTree rejects path queries and non-invertible monoids fall back", () => {
  const ett = new EulerTourTree<number, number>({
    ...numericOptions,
    seed: 8,
  });
  const a = ett.makeNode(1);
  const b = ett.makeNode(2);
  ett.link(b, a);
  assert.throws(() => ett.pathAggregate(a, b), /path queries/);
  assert.throws(() => ett.lca(a, b), /path queries/);

  const words = new LinkCutTree<string, string>({
    measure: (value) => value,
    combine: (left, right) => left + right,
    identity: "",
  });
  const x = words.makeNode("x");
  const y = words.makeNode("y");
  const z = words.makeNode("z");
  words.link(y, x);
  words.link(z, y);
  assert.equal(words.subtreeAggregate(y).length, 2);
  assert.equal(words.treeAggregate(x).length, 3);
  assert.equal(words.subtreeSize(y), 2);
  assert.equal(words.validate(), true);
});

test("long link-cut paths are built and queried without recursion", () => {
  const count = 100_000;
  const forest = new LinkCutTree<number, number>(numericOptions);
  const first = forest.makeNode(1);
  let previous = first;
  for (let index = 1; index < count; index++) {
    const node = forest.makeNode(1);
    assert.equal(forest.link(node, previous), true);
    previous = node;
  }
  assert.equal(forest.pathAggregate(first, previous), count);
  assert.equal(forest.pathLength(first, previous), count - 1);
  assert.equal(forest.lca(first, previous), first);
  forest.evert(previous);
  assert.equal(forest.pathAggregate(first, previous), count);
  assert.equal(forest.validate(), true);
});
