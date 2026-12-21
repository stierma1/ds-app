/**
 * A1 — IP Router workbench.
 *
 * Drives the real `IpRoutingSolver` (the exported `RoutingTable`) with its public API only:
 * `insert`, `delete`, `lookupRoute`, `toArray`, `serialize`/`deserialize` for engine
 * reselection. The engine internals are private, so the tree drawing is a binary trie
 * reconstructed from `toArray()` — labelled as such in the stage note.
 */
import {
  DEFAULT_STRUCTURE,
  IpRoutingSolver,
  addressToBits,
  formatAddress,
  longerRoute,
  parseAddress,
  parseCidr,
  prefixToBits,
  widthForFamily,
  type IpFamily,
  type RouteEntry,
  type RoutingStructure,
} from "@ds/applications/ip-router/index.ts";
import { haloText, truncate } from "../viz/svg.ts";
import {
  badge,
  createStage,
  createTicker,
  createToolbar,
  createWorkbench,
  errorMessage,
  htmlEl,
  legend,
  svgEl,
  theme,
} from "./kit.ts";
import type { InspectorTableRow, StageHandle, Ticker, Tone } from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Module data                                                                 */
/* -------------------------------------------------------------------------- */

interface EngineInfo {
  readonly id: RoutingStructure;
  readonly label: string;
  readonly note: string;
}

const ENGINES: readonly EngineInfo[] = [
  {
    id: "binary-trie",
    label: "Binary trie",
    note: "One bit per branch. A lookup can visit at most W nodes.",
  },
  {
    id: "patricia",
    label: "Patricia (path-compressed)",
    note: "Single-child chains are skipped; one comparison per compressed node, then a final prefix check.",
  },
  {
    id: "multibit",
    label: "Multibit (stride 8)",
    note: "Each node consumes 8 bits. At most 4 table reads for IPv4 (16 for IPv6).",
  },
  {
    id: "lc-trie",
    label: "LC-trie (level-compressed)",
    note: "Complete subtrees become wide branches; a lookup usually touches 4-5 branch nodes.",
  },
  {
    id: "lulea",
    label: "Lulea (16/8/8 levels)",
    note: "A bitmap plus rank/select indexes each level. Updates rebuild a level.",
  },
  {
    id: "binary-search",
    label: "Hash tables by prefix length",
    note: "Binary search over prefix lengths with marker entries. O(log W) expected hash probes.",
  },
];

function engineInfo(id: RoutingStructure): EngineInfo {
  return ENGINES.find((engine) => engine.id === id) ?? ENGINES[0];
}

interface Preset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly family: IpFamily;
  readonly routes: readonly (readonly [string, string])[];
  readonly destination: string;
}

const PRESETS: readonly Preset[] = [
  {
    id: "office",
    label: "Office network",
    description:
      "A small corporate routing table: a /8 core, two floors, a lab subnet, VPN space and the office LAN. 10.1.20.37 is chosen for the lab.",
    family: "ipv4",
    routes: [
      ["10.0.0.0/8", "core-gw"],
      ["10.1.0.0/16", "floor1-dist"],
      ["10.1.20.0/24", "lab-switch"],
      ["10.2.0.0/16", "floor2-dist"],
      ["172.16.0.0/12", "vpn-gw"],
      ["192.168.0.0/16", "office-core"],
      ["192.168.1.0/24", "office-lan"],
      ["192.168.50.0/24", "guest-wifi"],
    ],
    destination: "10.1.20.37",
  },
  {
    id: "adversarial",
    label: "Adversarial overlapping prefixes",
    description:
      "Every prefix starts at 10.0.0.0 and gets more specific down to a single host. The target is 10.0.0.0, the host at the bottom of the chain: the longest match wins even though the /8 was installed first.",
    family: "ipv4",
    routes: [
      ["10.0.0.0/8", "hop-a"],
      ["10.0.0.0/9", "hop-b"],
      ["10.0.0.0/16", "hop-c"],
      ["10.0.0.0/17", "hop-d"],
      ["10.0.0.0/24", "hop-e"],
      ["10.0.0.0/25", "hop-f"],
      ["10.0.0.0/26", "hop-g"],
      ["10.0.0.0/32", "host-h"],
      ["10.128.0.0/9", "hop-i"],
    ],
    destination: "10.0.0.0",
  },
  {
    id: "ipv6",
    label: "IPv6 edge",
    description:
      "An IPv6 provider edge: a /32 aggregate, provider /48s and a customer /64. The same solver runs the 128-bit address space; the destination is a host in one of the /64s.",
    family: "ipv6",
    routes: [
      ["2001:db8::/32", "isp-v6"],
      ["2001:db8:1::/48", "dc-v6"],
      ["2001:db8:1:2::/64", "lan-v6"],
      ["2001:db8:ff::/48", "lab-v6"],
      ["2001:db8:2::/48", "dc2-v6"],
      ["fe80::/10", "link-local"],
    ],
    destination: "2001:db8:1:2::42",
  },
];

const BASE_TICK_MS = 420;
const STAGE_WIDTH = 800;
const STAGE_HEIGHT = 470;
const TRIE_NOTE =
  "Tree reconstructed from RoutingTable.toArray() — engine internals are private, so this is a binary trie, not the engine's internal layout. The final match comes from table.lookupRoute().";

/* -------------------------------------------------------------------------- */
/* Reconstructed trie                                                          */
/* -------------------------------------------------------------------------- */

interface FullTrieNode {
  readonly depth: number;
  readonly bits: string;
  route?: RouteEntry<string>;
  child0?: FullTrieNode;
  child1?: FullTrieNode;
}

interface SigNode {
  readonly full: FullTrieNode;
  level: number;
  readonly children: SigNode[];
  x: number;
  y: number;
  boxW: number;
}

interface WalkState {
  readonly destLabel: string;
  readonly bits: string;
  result: RouteEntry<string> | undefined;
  readonly pathNodes: FullTrieNode[];
  /** Number of destination bits consumed so far (0..maxBitStep). */
  step: number;
  final: boolean;
  readonly maxBitStep: number;
  readonly totalSteps: number;
}

interface DemoState {
  preset: Preset;
  family: IpFamily;
  width: number;
  structure: RoutingStructure;
  table: IpRoutingSolver<string>;
  destText: string;
  walk: WalkState | null;
  trie: FullTrieNode | null;
  message: string;
  messageTone: Tone;
}

function buildFullTrie(routes: readonly RouteEntry<string>[], width: number): FullTrieNode {
  const root: FullTrieNode = { depth: 0, bits: "" };
  for (const route of routes) {
    const routeBits = prefixToBits(route.address, route.length, width);
    let node = root;
    for (let index = 0; index < routeBits.length; index += 1) {
      const bit = routeBits.charAt(index);
      let next = bit === "0" ? node.child0 : node.child1;
      if (!next) {
        next = { depth: index + 1, bits: routeBits.slice(0, index + 1) };
        if (bit === "0") node.child0 = next;
        else node.child1 = next;
      }
      node = next;
    }
    node.route = route;
  }
  return root;
}

function pathFor(root: FullTrieNode, bits: string): FullTrieNode[] {
  const path: FullTrieNode[] = [root];
  let node = root;
  for (const bit of bits) {
    const next = bit === "0" ? node.child0 : node.child1;
    if (!next) break;
    path.push(next);
    node = next;
  }
  return path;
}

function isSignificantFull(node: FullTrieNode): boolean {
  return node.route !== undefined || (node.child0 !== undefined && node.child1 !== undefined);
}

function nextSignificantFull(start: FullTrieNode): FullTrieNode | undefined {
  let current: FullTrieNode | undefined = start;
  while (current && !isSignificantFull(current)) {
    current = current.child0 ?? current.child1;
  }
  return current;
}

function buildSigTree(root: FullTrieNode): SigNode {
  const build = (full: FullTrieNode, level: number): SigNode => {
    const children: SigNode[] = [];
    for (const start of [full.child0, full.child1]) {
      if (!start) continue;
      const next = nextSignificantFull(start);
      if (next) children.push(build(next, level + 1));
    }
    return { full, level, children, x: 0, y: 0, boxW: 136 };
  };
  return build(root, 0);
}

function maxSigLevel(node: SigNode): number {
  let max = node.level;
  for (const child of node.children) max = Math.max(max, maxSigLevel(child));
  return max;
}

function layoutSigTree(root: SigNode, width: number, height: number): void {
  const countLeaves = (node: SigNode): number =>
    node.children.length === 0
      ? 1
      : node.children.reduce((sum, child) => sum + countLeaves(child), 0);
  const left = 36;
  const right = 36;
  const top = 42;
  const bottom = 28;
  const usable = Math.max(1, width - left - right);
  const leaves = Math.max(1, countLeaves(root));
  const spacing = usable / leaves;
  const boxW = Math.max(58, Math.min(136, spacing - 10));
  const maxLevel = maxSigLevel(root);
  const yStep = maxLevel > 0 ? Math.min(64, (height - top - bottom) / maxLevel) : 0;
  let leafCursor = 0;

  const place = (node: SigNode, level: number): void => {
    if (node.children.length === 0) {
      node.x = left + (leafCursor + 0.5) * spacing;
      leafCursor += 1;
    } else {
      for (const child of node.children) place(child, level + 1);
      node.x = node.children.reduce((sum, child) => sum + child.x, 0) / node.children.length;
    }
    node.level = level;
    node.y = top + level * yStep;
    node.boxW = boxW;
  };
  place(root, 0);
}

function countTrieNodes(node: FullTrieNode): number {
  return 1 + (node.child0 ? countTrieNodes(node.child0) : 0) + (node.child1 ? countTrieNodes(node.child1) : 0);
}

function candidateAt(walk: WalkState, consumed: number): RouteEntry<string> | undefined {
  let best: RouteEntry<string> | undefined;
  for (const node of walk.pathNodes) {
    if (node.depth <= consumed && node.route !== undefined) {
      const merged = longerRoute(best, node.route);
      if (merged !== undefined) best = merged as RouteEntry<string>;
    }
  }
  return best;
}

/* -------------------------------------------------------------------------- */
/* Workbench                                                                   */
/* -------------------------------------------------------------------------- */

function mountIpRouter(host: HTMLElement): AppInstance {
  const initialPreset = PRESETS[0];
  const initialTable = new IpRoutingSolver<string>({
    family: initialPreset.family,
    structure: DEFAULT_STRUCTURE,
  });
  for (const [prefix, nextHop] of initialPreset.routes) initialTable.insert(prefix, nextHop);

  const state: DemoState = {
    preset: initialPreset,
    family: initialPreset.family,
    width: widthForFamily(initialPreset.family),
    structure: DEFAULT_STRUCTURE,
    table: initialTable,
    destText: initialPreset.destination,
    walk: null,
    trie: null,
    message: "",
    messageTone: "muted",
  };
  state.trie = buildFullTrie(state.table.toArray(), state.width);

  let ticker: Ticker | null = null;
  let stage: StageHandle;
  let bitsHost: HTMLElement;
  let destInput: HTMLInputElement;
  let prefixInput: HTMLInputElement;
  let hopInput: HTMLInputElement;
  let engineSelect: HTMLSelectElement;
  let scenarioSelect: HTMLSelectElement;
  let scenarioNote: HTMLElement;
  let engineNote: HTMLElement;
  let messageEl: HTMLElement;

  const wb = createWorkbench(host, {
    code: "A1",
    name: "IP Router",
    tagline: "Longest-prefix match, one bit at a time.",
    summary:
      "Build a routing table, pick a forwarding engine, and watch a lookup walk the prefix trie to the most specific matching route.",
    useCases:
      "Every packet that enters a router is forwarded to a next hop chosen by the longest installed CIDR prefix that covers its destination. Core routers hold close to a million IPv4 prefixes plus IPv6 routes while forwarding tens of millions of packets per second and absorbing thousands of updates. The same longest-prefix primitive drives firewall policy, software switches, and any service that maps addresses to behaviour by CIDR block. This workbench lets you edit the table, swap engines, and step a destination through the trie one bit at a time.",
    solver: "IpRoutingSolver",
    stageTitle: "Reconstructed routing trie",
    stageAside: `${initialPreset.family === "ipv4" ? "IPv4" : "IPv6"} · ${state.width} bits`,
    stageNote: TRIE_NOTE,
    statsTitle: "Solver state",
    inspectorTitle: "Routing table",
    inspectorAside: `${state.table.size} installed · no default route`,
    logTitle: "Packet log",
    logCap: 120,
    transport: {
      label: "Bit walk",
      onPlay: () => playWalk(),
      onPause: () => pauseWalk(),
      onStep: () => stepWalk(),
      onReset: () => resetWalk(),
      onSpeed: (speed) => setSpeed(speed),
    },
  });

  ticker = createTicker(onTick, BASE_TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
  });

  /* Scenario / engine / destination controls */
  const controls = createToolbar({ ariaLabel: "Scenario, engine and destination" });
  wb.tools.append(controls.element);
  scenarioSelect = controls.select(
    "Scenario",
    PRESETS.map((preset) => ({ label: preset.label, value: preset.id })),
    initialPreset.id,
    (value) => loadPreset(value),
  );
  engineSelect = controls.select(
    "Engine",
    ENGINES.map((engine) => ({ label: engine.label, value: engine.id })),
    state.structure,
    (value) => changeEngine(value as RoutingStructure),
  );
  destInput = controls.text("Destination IP", {
    value: state.destText,
    placeholder: initialPreset.destination,
    onInput: (value) => onDestinationInput(value),
    onEnter: () => runLookup(),
  });
  controls.button("Run lookup", () => runLookup(), {
    primary: true,
    title: "Run the one-shot longest-prefix lookup",
  });

  /* Route editor */
  const routeBar = createToolbar({ ariaLabel: "Route table editor" });
  wb.tools.append(routeBar.element);
  prefixInput = routeBar.text("Prefix", {
    placeholder: "192.168.1.0/24",
    onInput: () => {},
    onEnter: () => addRoute(),
  });
  hopInput = routeBar.text("Next hop", {
    placeholder: "eth0",
    onInput: () => {},
    onEnter: () => addRoute(),
  });
  routeBar.button("Add route", () => addRoute(), {
    primary: true,
    title: "Insert or replace a route",
  });

  scenarioNote = htmlEl("p", { className: "wb-hint", text: initialPreset.description });
  engineNote = htmlEl("p", { className: "wb-hint", text: engineInfo(state.structure).note });
  messageEl = htmlEl("p", {
    className: "wb-msg",
    attrs: { role: "status", "aria-live": "polite" },
  });
  messageEl.hidden = true;
  wb.tools.append(scenarioNote, engineNote, messageEl);

  /* Stage + bit strip */
  bitsHost = htmlEl("div", { className: "wb-bits" });
  bitsHost.hidden = true;
  wb.stageHost.append(bitsHost);
  stage = createStage(wb.stageHost, {
    width: STAGE_WIDTH,
    height: STAGE_HEIGHT,
    padding: 0,
    world: { x: 0, y: 0, width: STAGE_WIDTH, height: STAGE_HEIGHT },
    ariaLabel: "Reconstructed binary trie for the routing table with the current lookup path highlighted",
    minWidth: 620,
  });
  wb.addCleanup(() => stage.dispose());

  legend(wb.legendHost, [
    { label: "Route entry (prefix → next hop)", color: theme.accent, shape: "square" },
    { label: "Transit branch", color: theme.nodeStroke, shape: "dot" },
    { label: "Lookup path", color: theme.accent, shape: "line" },
    { label: "Current bit / node", color: theme.hot, shape: "dot" },
    { label: "Winning prefix", color: theme.good, shape: "square" },
  ]);

  wb.log.append(
    `loaded scenario “${initialPreset.label}” (${initialPreset.routes.length} prefixes, ${initialPreset.family})`,
    "accent",
  );
  wb.log.append(`engine: ${engineInfo(state.structure).label} · press Run lookup or Step to start`, "muted");
  render();

  /* ---------------------------------------------------------------------- */
  /* Lookup walk                                                            */
  /* ---------------------------------------------------------------------- */

  function rebuildTrie(): void {
    state.trie = buildFullTrie(state.table.toArray(), state.width);
  }

  function stopPlayback(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
  }

  function updateMessage(): void {
    messageEl.textContent = state.message;
    messageEl.hidden = state.message.length === 0;
    messageEl.className = state.message.length === 0 ? "wb-msg" : `wb-msg wb-tone-${state.messageTone}`;
  }

  function clearMessage(): void {
    state.message = "";
    updateMessage();
  }

  function showMessage(text: string, tone: Tone): void {
    state.message = text;
    state.messageTone = tone;
    updateMessage();
  }

  function createWalk(): WalkState | null {
    let parsed: bigint;
    let label: string;
    try {
      parsed = parseAddress(state.destText.trim(), state.family);
      label = formatAddress(parsed, state.family);
    } catch (error) {
      showMessage(`Invalid destination — ${errorMessage(error)}`, "bad");
      wb.log.append(`rejected destination ${JSON.stringify(state.destText)}: ${errorMessage(error)}`, "bad");
      return null;
    }
    let trie = state.trie;
    if (!trie) {
      rebuildTrie();
      trie = state.trie;
    }
    if (!trie) return null;
    let result: RouteEntry<string> | undefined;
    try {
      result = state.table.lookupRoute(label);
    } catch (error) {
      showMessage(`Lookup failed — ${errorMessage(error)}`, "bad");
      return null;
    }
    const bits = addressToBits(parsed, state.width);
    const pathNodes = pathFor(trie, bits);
    const maxBitStep = pathNodes.length - 1;
    return {
      destLabel: label,
      bits,
      result,
      pathNodes,
      step: 0,
      final: false,
      maxBitStep,
      totalSteps: maxBitStep + 1,
    };
  }

  function advanceWalk(logStep: boolean): boolean {
    const walk = state.walk;
    if (!walk || walk.final) return false;
    if (walk.step < walk.maxBitStep) {
      walk.step += 1;
      const node = walk.pathNodes[walk.step];
      const candidate = candidateAt(walk, walk.step);
      if (logStep) {
        const bit = walk.bits.charAt(walk.step - 1);
        const parts = [`bit ${walk.step}/${walk.maxBitStep} = ${bit}`];
        if (node?.route) parts.push(`prefix ${node.route.prefix} covers target → candidate ${node.route.nextHop}`);
        else if (candidate) parts.push(`best so far ${candidate.prefix} → ${candidate.nextHop}`);
        else parts.push("no prefix covered yet");
        wb.log.append(parts.join(" · "), node?.route ? "accent" : "muted");
      }
      render();
      return true;
    }
    walk.final = true;
    try {
      walk.result = state.table.lookupRoute(walk.destLabel);
    } catch (error) {
      showMessage(`Lookup failed — ${errorMessage(error)}`, "bad");
      walk.result = undefined;
    }
    if (logStep) {
      if (walk.result) {
        wb.log.append(`lookup(${walk.destLabel}) → ${walk.result.prefix} via ${walk.result.nextHop}`, "good");
      } else {
        wb.log.append(`lookup(${walk.destLabel}) → no matching prefix; no default route → drop`, "bad");
      }
    }
    render();
    return true;
  }

  function onTick(): void {
    if (!state.walk) {
      stopPlayback();
      return;
    }
    advanceWalk(true);
    if (state.walk.final) stopPlayback();
  }

  function playWalk(): void {
    if (state.walk?.final) state.walk = null;
    if (!state.walk) {
      const created = createWalk();
      if (!created) {
        wb.transport?.setPlaying(false);
        render();
        return;
      }
      state.walk = created;
    }
    if (!ticker) {
      wb.transport?.setPlaying(false);
      return;
    }
    wb.transport?.setPlaying(true);
    wb.log.append("play · advancing one step at a time", "accent");
    render();
    ticker.start();
  }

  function pauseWalk(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
    wb.transport?.setStatus("Paused", "muted");
    wb.log.append("paused", "muted");
  }

  function stepWalk(): void {
    if (state.walk?.final) {
      wb.transport?.setStatus("Result is final — press Reset or Play to restart", "muted");
      return;
    }
    if (!state.walk) {
      const created = createWalk();
      if (!created) {
        state.walk = null;
        render();
        return;
      }
      state.walk = created;
    }
    if (ticker?.isRunning()) stopPlayback();
    advanceWalk(true);
  }

  function resetWalk(): void {
    stopPlayback();
    state.walk = null;
    clearMessage();
    wb.log.append("reset lookup", "muted");
    render();
  }

  function setSpeed(speed: number): void {
    if (!Number.isFinite(speed) || speed <= 0) return;
    ticker?.setInterval(BASE_TICK_MS / speed);
  }

  function runLookup(): void {
    stopPlayback();
    const created = createWalk();
    if (!created) {
      state.walk = null;
      render();
      return;
    }
    created.final = true;
    created.step = created.maxBitStep;
    try {
      created.result = state.table.lookupRoute(created.destLabel);
    } catch (error) {
      showMessage(`Lookup failed — ${errorMessage(error)}`, "bad");
      state.walk = null;
      render();
      return;
    }
    state.walk = created;
    clearMessage();
    if (created.result) {
      wb.log.append(`lookup(${created.destLabel}) → ${created.result.prefix} via ${created.result.nextHop}`, "good");
    } else {
      wb.log.append(`lookup(${created.destLabel}) → no match; no default route → drop`, "bad");
    }
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Editing                                                                 */
  /* ---------------------------------------------------------------------- */

  function onDestinationInput(value: string): void {
    const hadWalk = state.walk !== null;
    const hadMessage = state.message.length > 0;
    state.destText = value;
    if (hadWalk) {
      stopPlayback();
      state.walk = null;
    }
    if (hadMessage) {
      state.message = "";
      updateMessage();
    }
    if (hadWalk) render();
  }

  function loadPreset(presetId: string): void {
    const preset = PRESETS.find((item) => item.id === presetId) ?? PRESETS[0];
    stopPlayback();
    const nextTable = new IpRoutingSolver<string>({
      family: preset.family,
      structure: state.structure,
    });
    try {
      for (const [prefix, nextHop] of preset.routes) nextTable.insert(prefix, nextHop);
    } catch (error) {
      showMessage(`Could not load scenario — ${errorMessage(error)}`, "bad");
      wb.log.append(`scenario failed: ${errorMessage(error)}`, "bad");
      scenarioSelect.value = state.preset.id;
      return;
    }
    state.preset = preset;
    state.family = preset.family;
    state.width = widthForFamily(preset.family);
    state.table = nextTable;
    state.destText = preset.destination;
    state.walk = null;
    rebuildTrie();
    scenarioSelect.value = preset.id;
    destInput.value = preset.destination;
    destInput.placeholder = preset.destination;
    prefixInput.placeholder = preset.family === "ipv4" ? "192.168.1.0/24" : "2001:db8:1::/48";
    prefixInput.value = "";
    hopInput.value = "";
    scenarioNote.textContent = preset.description;
    clearMessage();
    wb.log.append(
      `scenario “${preset.label}” (${preset.routes.length} prefixes, ${preset.family}) · engine kept: ${engineInfo(state.structure).label}`,
      "accent",
    );
    render();
  }

  function changeEngine(next: RoutingStructure): void {
    if (next === state.structure) return;
    const previous = state.walk;
    const previousStep = previous?.step ?? 0;
    const previousFinal = previous?.final ?? false;
    let nextTable: IpRoutingSolver<string>;
    try {
      nextTable = IpRoutingSolver.deserialize(state.table.serialize(), { structure: next });
    } catch (error) {
      engineSelect.value = state.structure;
      showMessage(`Could not switch engine — ${errorMessage(error)}`, "bad");
      wb.log.append(`engine switch failed: ${errorMessage(error)}`, "bad");
      return;
    }
    stopPlayback();
    state.table = nextTable;
    state.structure = next;
    const info = engineInfo(next);
    engineNote.textContent = info.note;
    if (previous) {
      const restored = createWalk();
      if (restored) {
        restored.step = Math.min(previousStep, restored.maxBitStep);
        restored.final = previousFinal;
        state.walk = restored;
      } else {
        state.walk = null;
      }
    }
    clearMessage();
    wb.log.append(
      `engine → ${info.label} (${next}) via RoutingTable.deserialize(serialize(), { structure: "${next}" })`,
      "accent",
    );
    if (state.walk?.final) {
      const result = state.walk.result;
      wb.log.append(
        result
          ? `same routes, same answer: ${result.prefix} → ${result.nextHop}`
          : "same routes, same answer: no match → drop",
        result ? "good" : "bad",
      );
    }
    render();
  }

  function addRoute(): void {
    const prefixRaw = prefixInput.value.trim();
    const hopRaw = hopInput.value.trim();
    if (prefixRaw.length === 0) {
      showMessage("Enter a CIDR prefix, for example 192.168.1.0/24.", "bad");
      return;
    }
    if (hopRaw.length === 0) {
      showMessage("Enter a next hop for the route.", "bad");
      return;
    }
    let canonical: string;
    try {
      canonical = parseCidr(prefixRaw, state.family).prefix;
      state.table.insert(prefixRaw, hopRaw);
    } catch (error) {
      showMessage(`Could not add route — ${errorMessage(error)}`, "bad");
      wb.log.append(`rejected prefix ${JSON.stringify(prefixRaw)}: ${errorMessage(error)}`, "bad");
      return;
    }
    stopPlayback();
    state.walk = null;
    rebuildTrie();
    prefixInput.value = "";
    hopInput.value = "";
    showMessage(`Installed ${canonical} → ${hopRaw}.`, "good");
    wb.log.append(`insert(${JSON.stringify(canonical)}, ${JSON.stringify(hopRaw)})`, "good");
    render();
  }

  function deleteRoute(prefix: string): void {
    let removed: boolean;
    try {
      removed = state.table.delete(prefix);
    } catch (error) {
      showMessage(`Could not remove route — ${errorMessage(error)}`, "bad");
      return;
    }
    if (!removed) {
      showMessage(`Route ${prefix} is not installed.`, "muted");
      render();
      return;
    }
    stopPlayback();
    state.walk = null;
    rebuildTrie();
    clearMessage();
    wb.log.append(`delete(${JSON.stringify(prefix)})`, "hot");
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Rendering                                                               */
  /* ---------------------------------------------------------------------- */

  function render(): void {
    const walk = state.walk;
    const familyLabel = state.family === "ipv4" ? "IPv4" : "IPv6";
    wb.setStageAside(`${familyLabel} · ${state.width} bits`);

    const routes = state.table.toArray();
    const candidate = walk ? (walk.final ? walk.result : candidateAt(walk, walk.step)) : undefined;
    const trieNodes = state.trie ? countTrieNodes(state.trie) : 0;
    const longest = routes.reduce((max, route) => Math.max(max, route.length), 0);

    let lookupValue = "not run";
    let lookupTone: Tone = "muted";
    if (walk?.final) {
      if (walk.result) {
        lookupValue = `${walk.result.prefix} → ${walk.result.nextHop}`;
        lookupTone = "good";
      } else {
        lookupValue = "no match → drop";
        lookupTone = "bad";
      }
    } else if (walk) {
      if (candidate) {
        lookupValue = `best so far ${candidate.prefix} → ${candidate.nextHop}`;
        lookupTone = "accent";
      } else {
        lookupValue = "no prefix found yet";
      }
    }

    wb.stats.setRows([
      { key: "Scenario", value: state.preset.label, tone: "muted" },
      { key: "Engine", value: engineInfo(state.structure).label, tone: "accent" },
      { key: "Engine id", value: state.structure, tone: "muted" },
      { key: "Address family", value: `${familyLabel} · ${state.width}-bit`, tone: "muted" },
      { key: "Prefixes", value: String(state.table.size), tone: "muted" },
      { key: "Longest prefix", value: `${longest} / ${state.width}`, tone: "muted" },
      { key: "Trie (reconstructed)", value: `${trieNodes} nodes`, tone: "muted" },
      { key: "Lookup", value: lookupValue, tone: lookupTone },
      {
        key: "Walk",
        value: walk ? (walk.final ? "complete" : `${walk.step} / ${walk.maxBitStep} bits`) : "idle",
        tone: walk ? "hot" : "muted",
      },
    ]);

    const sortedRoutes = routes.slice().sort((left, right) => {
      if (left.length !== right.length) return right.length - left.length;
      if (left.address < right.address) return -1;
      if (left.address > right.address) return 1;
      return left.prefix < right.prefix ? -1 : left.prefix > right.prefix ? 1 : 0;
    });

    const tableRows: InspectorTableRow[] = sortedRoutes.map((route): InspectorTableRow => {
      const isMatch = walk?.final === true && walk.result?.prefix === route.prefix;
      const isCandidate = walk !== null && walk.final === false && candidate?.prefix === route.prefix;
      const status = isMatch
        ? badge("match", "good")
        : isCandidate
          ? badge("candidate", "accent")
          : htmlEl("span", { className: "wb-dash", text: "—" });
      const remove = htmlEl("button", {
        className: "wb-btn wb-btn-mini",
        text: "Remove",
        attrs: {
          type: "button",
          title: `Delete ${route.prefix}`,
          "aria-label": `Remove route ${route.prefix}`,
        },
      });
      remove.addEventListener("click", () => deleteRoute(route.prefix));
      return {
        id: route.prefix,
        cells: [
          htmlEl("code", { className: "wb-code-inline", text: route.prefix }),
          String(route.length),
          htmlEl("code", { className: "wb-code-inline", text: route.nextHop }),
          status,
          remove,
        ],
        tone: isMatch ? "good" : isCandidate ? "accent" : "muted",
        highlight: isMatch || isCandidate,
      };
    });

    const defaultPrefix = state.family === "ipv4" ? "0.0.0.0/0" : "::/0";
    const hasDefault = state.table.has(defaultPrefix);
    if (!hasDefault) {
      const dropped = walk?.final === true && walk.result === undefined;
      tableRows.push({
        id: "__default__",
        cells: [
          htmlEl("code", { className: "wb-code-inline", text: defaultPrefix }),
          "0",
          htmlEl("span", {
            className: "wb-dim",
            text: dropped ? "drop — no default route" : "not installed",
          }),
          dropped ? badge("drop", "bad") : htmlEl("span", { className: "wb-dash", text: "—" }),
          htmlEl("span", { className: "wb-dash", text: "—" }),
        ],
        tone: dropped ? "bad" : "muted",
        highlight: dropped,
      });
    }
    wb.inspector.setTable(
      ["Prefix", "Len", "Next hop", "Status", ""],
      tableRows,
      "No routes installed — add a prefix above.",
    );
    wb.inspector.setAside(
      `${state.table.size} installed${hasDefault ? "" : " · no default route"}`,
    );

    if (walk) {
      wb.transport?.setStepCount(walk.final ? walk.totalSteps : walk.step, walk.totalSteps);
      if (walk.final) {
        if (walk.result) {
          wb.transport?.setStatus(`Result: ${walk.result.prefix} → ${walk.result.nextHop}`, "good");
        } else {
          wb.transport?.setStatus("No matching prefix — no default route → drop", "bad");
        }
      } else {
        const suffix = candidate ? ` · best ${candidate.prefix}` : "";
        wb.transport?.setStatus(
          `Walking bit ${walk.step} of ${walk.maxBitStep}${suffix}`,
          candidate ? "accent" : "muted",
        );
      }
    } else {
      wb.transport?.setStepCount(0, 0);
      wb.transport?.setStatus("Idle — run a lookup or press Step", "muted");
    }

    drawBits(walk);
    drawTrie(walk);
    updateMessage();
  }

  function drawBits(walk: WalkState | null): void {
    if (!walk) {
      bitsHost.hidden = true;
      bitsHost.replaceChildren();
      return;
    }
    bitsHost.hidden = false;
    bitsHost.replaceChildren();
    const consumed = walk.final ? walk.maxBitStep : walk.step;
    const head = htmlEl("div", { className: "wb-bits-head" });
    head.append(htmlEl("span", { className: "wb-bits-title", text: `Destination bits · ${walk.destLabel}` }));
    let meta: string;
    if (walk.final) meta = walk.result ? `match ${walk.result.prefix}` : "walk complete · no match";
    else if (walk.step < walk.maxBitStep) meta = `bit ${walk.step + 1} of ${walk.maxBitStep}`;
    else meta = `all ${walk.maxBitStep} walk bits consumed — Step reveals the result`;
    head.append(htmlEl("span", { className: "wb-bits-meta", text: meta }));

    const strip = htmlEl("div", {
      className: "wb-bit-strip",
      attrs: { role: "group", "aria-label": `Destination bits of ${walk.destLabel}` },
    });
    for (let index = 0; index < walk.bits.length; index += 1) {
      const cell = htmlEl("span", { className: "wb-bit", text: walk.bits.charAt(index) });
      if (index < consumed) cell.classList.add("is-consumed");
      if (!walk.final && index === consumed && consumed < walk.maxBitStep) {
        cell.classList.add("is-current");
        cell.setAttribute("aria-current", "step");
      }
      if (index >= walk.maxBitStep) cell.classList.add("is-unwalked");
      if (walk.final && walk.result && index < walk.result.length) cell.classList.add("is-match");
      strip.append(cell);
    }
    bitsHost.append(head, strip);
  }

  function drawTrie(walk: WalkState | null): void {
    const trie = state.trie;
    stage.clear();
    if (!trie) return;
    const rootSig = buildSigTree(trie);
    layoutSigTree(rootSig, stage.width, stage.height);
    const edgeLayer = stage.layer("edges");
    const nodeLayer = stage.layer("nodes");
    const labelLayer = stage.layer("labels");

    const pathSigNodes = new Set<SigNode>();
    if (walk) {
      let node: SigNode | undefined = rootSig;
      while (node) {
        pathSigNodes.add(node);
        let next: SigNode | undefined;
        for (const child of node.children) {
          if (walk.bits.startsWith(child.full.bits)) {
            next = child;
            break;
          }
        }
        node = next;
      }
    }
    const consumed = walk ? (walk.final ? walk.maxBitStep : walk.step) : -1;

    const paintEdge = (parent: SigNode, child: SigNode): void => {
      const onPath = walk !== null && pathSigNodes.has(parent) && pathSigNodes.has(child);
      const completed = onPath && consumed >= child.full.depth;
      const current = onPath && walk !== null && !walk.final && consumed > parent.full.depth && consumed < child.full.depth;
      let stroke: string = theme.edge;
      let width = 1.4;
      let opacity = 0.75;
      if (completed) {
        stroke = theme.accent;
        width = 2.2;
        opacity = 1;
      }
      if (current) {
        stroke = theme.hot;
        width = 2.6;
        opacity = 1;
      }
      if (!onPath && walk) opacity = 0.4;
      else if (!onPath) opacity = 0.85;
      edgeLayer.append(
        svgEl("line", {
          x1: parent.x,
          y1: parent.y,
          x2: child.x,
          y2: child.y,
          stroke,
          "stroke-width": width,
          "stroke-linecap": "round",
          opacity,
        }),
      );
      const fullBits = child.full.bits.slice(parent.full.depth, child.full.depth);
      if (fullBits.length > 0) {
        const fill = current ? theme.hot : completed ? theme.accent : theme.faint;
        labelLayer.append(
          haloText((parent.x + child.x) / 2, (parent.y + child.y) / 2, truncate(fullBits, 12), {
            size: 9,
            mono: true,
            fill,
            weight: 600,
          }),
        );
      }
    };

    const paintNode = (node: SigNode): void => {
      const route = node.full.route;
      const onPath = walk !== null && pathSigNodes.has(node);
      const isCurrent = walk !== null && !walk.final && onPath && node.full.depth === consumed;
      const traversed =
        walk !== null &&
        onPath &&
        (node.full.depth < consumed || (walk.final && node.full.depth <= consumed));
      const isVisited = traversed && !isCurrent;
      const isWinner =
        walk !== null &&
        onPath &&
        walk.final &&
        walk.result !== undefined &&
        route?.prefix === walk.result.prefix;
      const dim = walk !== null && !onPath;

      let fill: string = theme.node;
      let stroke: string = route ? theme.accentLine : theme.nodeStroke;
      let strokeWidth = 1.4;
      if (isVisited) {
        fill = theme.accentSoft;
        stroke = theme.accent;
        strokeWidth = 2;
      }
      if (isCurrent) {
        fill = theme.hotSoft;
        stroke = theme.hot;
        strokeWidth = 2.4;
      }
      if (isWinner) {
        fill = theme.goodSoft;
        stroke = theme.good;
        strokeWidth = 2.4;
      }
      const titleParts = [
        route ? `${route.prefix} → ${route.nextHop}` : `branch at depth ${node.full.depth}`,
      ];
      if (isWinner) titleParts.push("winning prefix");
      else if (isCurrent) titleParts.push("current node");
      else if (isVisited) titleParts.push("on lookup path");

      const group = svgEl("g", { opacity: dim ? 0.5 : 1 });
      const title = svgEl("title");
      title.textContent = titleParts.join(" · ");
      group.append(title);

      if (route) {
        const w = node.boxW;
        const h = 34;
        group.append(
          svgEl("rect", {
            x: node.x - w / 2,
            y: node.y - h / 2,
            width: w,
            height: h,
            rx: 8,
            fill,
            stroke,
            "stroke-width": strokeWidth,
          }),
        );
        const prefixChars = Math.max(6, Math.floor((w - 8) / 5.4));
        const hopChars = Math.max(6, Math.floor((w - 8) / 5.2));
        const prefixText = svgEl(
          "text",
          {
            x: node.x,
            y: node.y - 6.5,
            "text-anchor": "middle",
            "dominant-baseline": "middle",
            fill: theme.text,
            "font-family": theme.mono,
            "font-size": 9.5,
          },
          [truncate(route.prefix, prefixChars)],
        );
        const hopText = svgEl(
          "text",
          {
            x: node.x,
            y: node.y + 7,
            "text-anchor": "middle",
            "dominant-baseline": "middle",
            fill: isWinner ? theme.good : theme.muted,
            "font-family": theme.font,
            "font-size": 9.5,
          },
          [truncate(`→ ${route.nextHop}`, hopChars)],
        );
        group.append(prefixText, hopText);
        nodeLayer.append(group);
        if (isWinner) {
          labelLayer.append(
            haloText(node.x, node.y - 27, "WIN", { size: 10, fill: theme.good, weight: 700 }),
          );
        }
      } else {
        group.append(
          svgEl("circle", {
            cx: node.x,
            cy: node.y,
            r: 8,
            fill,
            stroke,
            "stroke-width": strokeWidth,
          }),
        );
        nodeLayer.append(group);
        if (node.full.depth === 0) {
          labelLayer.append(
            haloText(node.x, node.y + 20, "root", { size: 9, fill: theme.muted, weight: 600 }),
          );
        }
      }
    };

    const visit = (node: SigNode, parent: SigNode | null): void => {
      if (parent) paintEdge(parent, node);
      paintNode(node);
      for (const child of node.children) visit(child, node);
    };
    visit(rootSig, null);
  }

  return {
    dispose() {
      stopPlayback();
      wb.dispose();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* App definition                                                              */
/* -------------------------------------------------------------------------- */

export const ipRouterApp: AppDefinition = {
  id: "ip-router",
  code: "A1",
  name: "IP Router",
  tagline: "Longest-prefix match, one bit at a time.",
  summary:
    "Build a routing table, pick a forwarding engine, and watch a lookup walk the prefix trie to the most specific matching route.",
  useCases:
    "Every packet that enters a router is forwarded to a next hop chosen by the longest installed CIDR prefix that covers its destination. Core routers hold close to a million IPv4 prefixes plus IPv6 routes while forwarding tens of millions of packets per second and absorbing thousands of updates. The same longest-prefix primitive drives firewall policy, software switches, and any service that maps addresses to behaviour by CIDR block. This workbench lets you edit the table, swap engines, and step a destination through the trie one bit at a time.",
  solver: "IpRoutingSolver",
  mount(host) {
    return mountIpRouter(host);
  },
};
