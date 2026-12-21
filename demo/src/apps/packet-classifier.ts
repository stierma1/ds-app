/**
 * A2 — Packet Classifier workbench.
 *
 * Drives the real `Classifier` (`PacketClassificationSolver`) through its public API only:
 * `addRule`, `deleteRule`, `entries`, `classify`, `clear`, `validate`, and
 * `Classifier.deserialize(classifier.serialize(), { structure })` for engine reselection.
 *
 * The rule walk, per-dimension checks and the 2-D prefix projection are reconstructed from
 * `entries()` and the documented precedence contract (highest priority wins, ties go to the
 * earlier insertion). Engine internals are private. Every displayed answer (WIN / no match) is
 * confirmed by calling `classify()` on the live classifier.
 */
import {
  Classifier,
  DEFAULT_PACKET_STRUCTURE,
  type Packet,
  type PacketStructure,
  type PortSpec,
  type ProtocolSpec,
  type RuleEntry,
  type RuleInput,
} from "@ds/applications/packet-classifier/index.ts";
import { haloText, truncate } from "../viz/svg.ts";
import {
  badge,
  createStage,
  createTicker,
  createToolbar,
  createWorkbench,
  htmlEl,
  legend,
  svgEl,
  theme,
} from "./kit.ts";
import type { StageHandle, Ticker, Tone } from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Module data                                                                 */
/* -------------------------------------------------------------------------- */

type RuleAction = "allow" | "deny";

interface EngineInfo {
  readonly id: PacketStructure;
  readonly label: string;
  readonly short: string;
  readonly note: string;
}

const ENGINES: readonly EngineInfo[] = [
  {
    id: "hierarchical-trie",
    label: "Hierarchical trie",
    short: "hier-trie",
    note: "Per-field prefix tries with backtracking across dimensions; built incrementally as rules are added.",
  },
  {
    id: "tuple-space",
    label: "Tuple space",
    short: "tuple-space",
    note: "Hashes rules into prefix tuples and probes only tuples the packet can match. The library default.",
  },
  {
    id: "hicuts",
    label: "HiCuts decision tree",
    short: "hicuts",
    note: "Cuts one dimension per tree level and scans small leaves. The engine's own tree is private; the walk here is reconstructed.",
  },
  {
    id: "bit-vector",
    label: "Bit vector",
    short: "bit-vector",
    note: "Intersects one bit vector per field; prefixes are expanded into bit positions and the layout is rebuilt lazily.",
  },
];

function engineInfo(id: PacketStructure): EngineInfo {
  return ENGINES.find((engine) => engine.id === id) ?? ENGINES[0];
}

interface PresetRule {
  readonly id: string;
  readonly priority: number;
  readonly src: string;
  readonly dst: string;
  readonly sport: PortSpec;
  readonly dport: PortSpec;
  /** A protocol name ("tcp", "udp", ...) or an 8-bit number; converted to ProtocolSpec on load. */
  readonly proto: string | number;
  readonly action: RuleAction;
}

interface PresetPacket {
  readonly src: string;
  readonly dst: string;
  readonly sport: number;
  readonly dport: number;
  readonly proto: number;
}

interface Preset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly rules: readonly PresetRule[];
  readonly packet: PresetPacket;
}

const PRESETS: readonly Preset[] = [
  {
    id: "corporate",
    label: "Corporate firewall",
    description:
      "Overlapping subnets with mixed actions. The default packet is from 10.1.2.10 to 198.51.100.25:443: the /24 deny carries priority 90 and beats the allow-web rule at priority 10, even though allow-web names the destination and port.",
    rules: [
      {
        id: "allow-web",
        priority: 10,
        src: "10.0.0.0/8",
        dst: "198.51.100.0/24",
        sport: "*",
        dport: 443,
        proto: "tcp",
        action: "allow",
      },
      {
        id: "allow-dns",
        priority: 50,
        src: "10.0.0.0/8",
        dst: "198.51.100.53/32",
        sport: "*",
        dport: 53,
        proto: "udp",
        action: "allow",
      },
      {
        id: "block-bad-host",
        priority: 90,
        src: "10.1.2.0/24",
        dst: "*",
        sport: "*",
        dport: "*",
        proto: "*",
        action: "deny",
      },
      {
        id: "guest-deny",
        priority: 60,
        src: "192.168.50.0/24",
        dst: "*",
        sport: "*",
        dport: "*",
        proto: "*",
        action: "deny",
      },
      {
        id: "allow-core-db",
        priority: 30,
        src: "10.0.0.0/8",
        dst: "10.20.0.0/16",
        sport: "*",
        dport: 5432,
        proto: "tcp",
        action: "allow",
      },
    ],
    packet: { src: "10.1.2.10", dst: "198.51.100.25", sport: 51515, dport: 443, proto: 6 },
  },
  {
    id: "datacenter",
    label: "Datacenter ACL",
    description:
      "Port ranges and tier rules. The default packet is an app server reaching its database on 5432. Change the destination port to 22: the any-source deny at priority 90 beats the more specific admin allow at priority 70.",
    rules: [
      {
        id: "deny-ssh-ingress",
        priority: 90,
        src: "0.0.0.0/0",
        dst: "10.20.0.0/16",
        sport: "*",
        dport: 22,
        proto: "tcp",
        action: "deny",
      },
      {
        id: "allow-admin-ssh",
        priority: 70,
        src: "10.0.0.0/8",
        dst: "10.20.0.0/16",
        sport: "*",
        dport: 22,
        proto: "tcp",
        action: "allow",
      },
      {
        id: "allow-app-to-db",
        priority: 50,
        src: "10.10.0.0/16",
        dst: "10.20.0.0/16",
        sport: [40000, 49999],
        dport: 5432,
        proto: "tcp",
        action: "allow",
      },
      {
        id: "allow-web-egress",
        priority: 20,
        src: "10.10.0.0/16",
        dst: "*",
        sport: "*",
        dport: [80, 443],
        proto: "tcp",
        action: "allow",
      },
      {
        id: "allow-icmp-ops",
        priority: 30,
        src: "10.10.0.0/16",
        dst: "10.20.0.0/16",
        sport: "*",
        dport: "*",
        proto: "icmp",
        action: "allow",
      },
    ],
    packet: { src: "10.10.5.20", dst: "10.20.7.9", sport: 41000, dport: 5432, proto: 6 },
  },
  {
    id: "adversarial",
    label: "Adversarial priorities",
    description:
      "Specificity is irrelevant. The host-specific allow at priority 60 has a /32 source, a narrow source-port range and an exact destination; the priority-100 deny has a /24 source and any source port. Both match the packet, so the deny wins. A priority-5 catch-all closes the list.",
    rules: [
      {
        id: "deny-from-subnet",
        priority: 100,
        src: "203.0.113.0/24",
        dst: "198.51.100.10/32",
        sport: "*",
        dport: 443,
        proto: "tcp",
        action: "deny",
      },
      {
        id: "allow-host-pair",
        priority: 60,
        src: "203.0.113.9/32",
        dst: "198.51.100.10/32",
        sport: [40000, 45000],
        dport: 443,
        proto: "tcp",
        action: "allow",
      },
      {
        id: "catch-all-deny",
        priority: 5,
        src: "*",
        dst: "*",
        sport: "*",
        dport: "*",
        proto: "*",
        action: "deny",
      },
    ],
    packet: { src: "203.0.113.9", dst: "198.51.100.10", sport: 41000, dport: 443, proto: 6 },
  },
  {
    id: "default-deny",
    label: "Default deny",
    description:
      "An allow-list over a catch-all default deny at the bottom of the priority order. The default packet goes to port 8080, matches nothing above the default, and lands on default-deny. Change the destination port to 80 to see allow-web win.",
    rules: [
      {
        id: "allow-web",
        priority: 20,
        src: "10.0.0.0/8",
        dst: "*",
        sport: "*",
        dport: 80,
        proto: "tcp",
        action: "allow",
      },
      {
        id: "allow-dns",
        priority: 20,
        src: "10.0.0.0/8",
        dst: "198.51.100.53/32",
        sport: "*",
        dport: 53,
        proto: "udp",
        action: "allow",
      },
      {
        id: "allow-https",
        priority: 20,
        src: "10.0.0.0/8",
        dst: "*",
        sport: "*",
        dport: 443,
        proto: "tcp",
        action: "allow",
      },
      {
        id: "default-deny",
        priority: 0,
        src: "*",
        dst: "*",
        sport: "*",
        dport: "*",
        proto: "*",
        action: "deny",
      },
    ],
    packet: { src: "10.0.0.5", dst: "198.51.100.53", sport: 51234, dport: 8080, proto: 6 },
  },
];

const BASE_TICK_MS = 560;
const STAGE_WIDTH = 900;
const STAGE_HEIGHT = 540;
const IPV4_SPACE = 4294967296;
const DIM_LABELS = ["src", "dst", "sport", "dport", "proto"] as const;
const DIM_HEADERS = ["S", "D", "SP", "DP", "P"] as const;
const STAGE_NOTE =
  "The precedence walk, dimension checks and 2-D prefix projection are reconstructed from Classifier.entries() and the priority contract (highest priority first, insertion order breaks ties). Engine internals are private. Every WIN / no-match answer is confirmed by Classifier.classify() on the live engine.";

const STYLE = `
.wb[data-workbench="A2"] .pc-packet-chips { display: flex; flex-wrap: wrap; gap: 6px; min-width: 0; }
.wb[data-workbench="A2"] .pc-chip { display: inline-flex; align-items: center; gap: 6px; max-width: 100%; min-width: 0; padding: 3px 8px; border: 1px solid var(--line); border-radius: 7px; background: rgba(255,255,255,0.02); color: var(--text); font-family: var(--mono); font-size: 11.5px; overflow-wrap: anywhere; }
.wb[data-workbench="A2"] .pc-chip-key { color: var(--faint); font-family: var(--font); font-size: 9.5px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; }
.wb[data-workbench="A2"] .pc-chip-answer { border-color: rgba(76, 194, 255, 0.45); background: var(--accent-soft); }
.wb[data-workbench="A2"] .pc-rules-area { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.wb[data-workbench="A2"] .pc-rules-area .wb-table-wrap { margin-top: 0; border: 1px solid var(--line); border-radius: 8px; background: #0a1119; }
.wb[data-workbench="A2"] .pc-rules { font-size: 11.5px; }
.wb[data-workbench="A2"] .pc-rules th { padding: 5px 7px; font-size: 9.5px; }
.wb[data-workbench="A2"] .pc-rules td { padding: 5px 7px; vertical-align: middle; }
.wb[data-workbench="A2"] .pc-rules tr.pc-current > td { background: rgba(255, 180, 84, 0.09); }
.wb[data-workbench="A2"] .pc-rules tr.pc-current > td:first-child { box-shadow: inset 3px 0 0 var(--hot); }
.wb[data-workbench="A2"] .pc-rules tr.pc-elim > td { opacity: 0.62; }
.wb[data-workbench="A2"] .pc-rules tr.pc-win > td { background: rgba(90, 212, 138, 0.08); }
.wb[data-workbench="A2"] .pc-rules tr.pc-win > td:first-child { box-shadow: inset 3px 0 0 var(--accent); }
.wb[data-workbench="A2"] .pc-rules tr.pc-candidate > td { background: rgba(76, 194, 255, 0.06); }
.wb[data-workbench="A2"] .pc-field { display: inline-flex; align-items: baseline; gap: 3px; white-space: nowrap; }
.wb[data-workbench="A2"] .pc-mark { font-family: var(--mono); font-size: 11px; font-weight: 700; }
.wb[data-workbench="A2"] .pc-mark-ok { color: var(--good); }
.wb[data-workbench="A2"] .pc-mark-no { color: var(--bad); }
.wb[data-workbench="A2"] .pc-mark-idle { color: var(--faint); }
.wb[data-workbench="A2"] .pc-status-out { color: var(--muted); font-size: 11px; white-space: nowrap; }
`;

/* -------------------------------------------------------------------------- */
/* Form/run types                                                              */
/* -------------------------------------------------------------------------- */

interface RuleFormFields {
  id: HTMLInputElement;
  priority: HTMLInputElement;
  src: HTMLInputElement;
  dst: HTMLInputElement;
  sport: HTMLInputElement;
  dport: HTMLInputElement;
  proto: HTMLInputElement;
  action: HTMLSelectElement;
}

interface PacketFormFields {
  src: HTMLInputElement;
  dst: HTMLInputElement;
  sport: HTMLInputElement;
  dport: HTMLInputElement;
  proto: HTMLInputElement;
}

interface RuleOutcome {
  readonly dims: readonly boolean[];
  readonly all: boolean;
}

interface RunState {
  readonly packet: Packet;
  readonly order: readonly RuleEntry<string>[];
  readonly outcomes: readonly RuleOutcome[];
  readonly winnerIndex: number;
  readonly stopIndex: number;
  readonly totalSteps: number;
  evaluated: number;
  final: boolean;
  finalAnswer: RuleEntry<string> | undefined;
  finalError: string | null;
}

interface EngineAnswer {
  readonly structure: PacketStructure;
  readonly short: string;
  readonly ruleId: string | null;
  readonly action: string | null;
  readonly error: string | null;
  readonly active: boolean;
}

interface DemoState {
  preset: Preset;
  structure: PacketStructure;
  classifier: Classifier<string>;
  run: RunState | null;
  agreement: EngineAnswer[];
  message: string;
  messageTone: Tone;
}

/* -------------------------------------------------------------------------- */
/* Pure helpers                                                                */
/* -------------------------------------------------------------------------- */

const PROTOCOL_NAMES: Readonly<Record<string, number>> = {
  icmp: 1,
  tcp: 6,
  udp: 17,
  gre: 47,
  esp: 50,
  ah: 51,
  icmpv6: 58,
  sctp: 132,
};

function actionTone(action: string): Tone {
  return action === "allow" ? "good" : "bad";
}

/** User-facing error text without the "Error: " prefix that `errorMessage` adds. */
function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function actionColor(action: string): string {
  return action === "allow" ? theme.good : theme.bad;
}

function parseIpv4(text: string): number {
  const parts = text.split(".");
  if (parts.length !== 4) throw new Error("not an IPv4 address");
  let value = 0;
  for (const part of parts) {
    if (!/^(0|[1-9][0-9]{0,2})$/.test(part)) throw new Error("not an IPv4 address");
    const octet = Number(part);
    if (octet > 255) throw new Error("not an IPv4 address");
    value = value * 256 + octet;
  }
  return value;
}

function formatIpv4(value: number): string {
  return [
    Math.floor(value / 16777216) % 256,
    Math.floor(value / 65536) % 256,
    Math.floor(value / 256) % 256,
    value % 256,
  ].join(".");
}

interface ParsedPrefix {
  readonly base: number;
  readonly hi: number;
  readonly length: number;
}

const WILDCARD_PREFIX: ParsedPrefix = { base: 0, hi: IPV4_SPACE - 1, length: 0 };

/** Parse "*" or a dotted-quad IPv4 CIDR. Never used to accept IPv6: this app is IPv4-only. */
function parsePrefixField(raw: string, label: string): ParsedPrefix {
  const text = raw.trim();
  if (text === "*") return WILDCARD_PREFIX;
  const slash = text.indexOf("/");
  const bad = (): Error =>
    new Error(`${label} must be "*" or a CIDR prefix like 10.0.0.0/8.`);
  if (slash <= 0 || slash !== text.lastIndexOf("/")) throw bad();
  const ipText = text.slice(0, slash);
  const lengthText = text.slice(slash + 1);
  if (!/^(0|[1-9][0-9]*)$/.test(lengthText)) throw bad();
  const length = Number(lengthText);
  if (length < 0 || length > 32) throw bad();
  let ip: number;
  try {
    ip = parseIpv4(ipText);
  } catch {
    throw bad();
  }
  const size = 2 ** (32 - length);
  const base = Math.floor(ip / size) * size;
  return { base, hi: base + size - 1, length };
}

function prefixLabel(canonical: string): string {
  return canonical === "0.0.0.0/0" ? "*" : canonical;
}

function protocolLabel(proto: number | "*"): string {
  if (proto === "*") return "*";
  for (const [name, number] of Object.entries(PROTOCOL_NAMES)) {
    if (number === proto) return name;
  }
  return String(proto);
}

function portRangeLabel(range: readonly [number, number]): string {
  if (range[0] === 0 && range[1] === 65535) return "*";
  return range[0] === range[1] ? String(range[0]) : `${range[0]}-${range[1]}`;
}

function readPacketAddress(raw: string, label: string): string {
  const text = raw.trim();
  if (text.length === 0) {
    throw new Error(`${label} is required — use a dotted-quad IPv4 address.`);
  }
  try {
    return formatIpv4(parseIpv4(text));
  } catch {
    throw new Error(`${label} must be a dotted-quad IPv4 address, e.g. 10.1.2.10.`);
  }
}

function readInteger(raw: string, label: string, max: number): number {
  const text = raw.trim();
  if (text.length === 0) throw new Error(`${label} is required (0-${max}).`);
  if (!/^[0-9]+$/.test(text)) throw new Error(`${label} must be a whole number 0-${max}.`);
  const value = Number(text);
  if (value < 0 || value > max) throw new Error(`${label} must be in 0-${max}.`);
  return value;
}

function readProtocolNumber(raw: string, label: string): number {
  const text = raw.trim().toLowerCase();
  if (text.length === 0) {
    throw new Error(`${label} is required — use tcp, udp, icmp, or a number 0-255.`);
  }
  const named = PROTOCOL_NAMES[text];
  if (named !== undefined) return named;
  if (!/^[0-9]+$/.test(text)) {
    throw new Error(`${label} must be a protocol name (tcp, udp, icmp) or a number 0-255.`);
  }
  const value = Number(text);
  if (value < 0 || value > 255) throw new Error(`${label} must be in 0-255.`);
  return value;
}

function readPortSpec(raw: string, label: string): PortSpec {
  const text = raw.trim();
  if (text.length === 0 || text === "*") return "*";
  const match = /^([0-9]+)(?:\s*[-:]\s*([0-9]+))?$/.exec(text);
  if (!match) {
    throw new Error(`${label} must be "*", a single port, or a range like 40000-49999.`);
  }
  const lo = Number(match[1]);
  const hi = match[2] === undefined ? lo : Number(match[2]);
  if (lo > 65535 || hi > 65535) throw new Error(`${label} port numbers must be in 0-65535.`);
  if (lo > hi) throw new Error(`${label} range must have lo <= hi.`);
  return lo === hi ? lo : [lo, hi];
}

function readProtocolSpec(raw: string): ProtocolSpec {
  const text = raw.trim();
  if (text.length === 0 || text === "*") return "*";
  return readProtocolNumber(text, "Protocol");
}

function readPriority(raw: string): number {
  const text = raw.trim();
  if (text.length === 0) throw new Error("Priority is required; higher numbers win.");
  const value = Number(text);
  if (!Number.isFinite(value)) throw new Error("Priority must be a finite number.");
  return value;
}

function precedenceOrder(entries: readonly RuleEntry<string>[]): RuleEntry<string>[] {
  return entries
    .map((entry, index) => ({ entry, index }))
    .sort((left, right) => {
      if (left.entry.priority !== right.entry.priority) {
        return right.entry.priority - left.entry.priority;
      }
      return left.index - right.index;
    })
    .map((item) => item.entry);
}

/** Reconstructed linear check of the five canonical fields. The engine's own path is private. */
function ruleDims(rule: RuleEntry<string>, packet: Packet): boolean[] {
  const src = parsePrefixField(rule.src, "src");
  const dst = parsePrefixField(rule.dst, "dst");
  const srcAddress = parseIpv4(packet.src);
  const dstAddress = parseIpv4(packet.dst);
  return [
    srcAddress >= src.base && srcAddress <= src.hi,
    dstAddress >= dst.base && dstAddress <= dst.hi,
    packet.sport >= rule.sport[0] && packet.sport <= rule.sport[1],
    packet.dport >= rule.dport[0] && packet.dport <= rule.dport[1],
    rule.proto === "*" || packet.proto === rule.proto,
  ];
}

function revealedWinnerIndex(run: RunState): number {
  if (run.evaluated === 0) return -1;
  if (run.final) {
    if (!run.finalAnswer) return -1;
    return run.order.findIndex((rule) => rule.id === run.finalAnswer?.id);
  }
  for (let index = 0; index < run.evaluated; index += 1) {
    if (run.outcomes[index]?.all) return index;
  }
  return -1;
}

function axisBounds(
  prefixes: readonly ParsedPrefix[],
  packetCoordinate: number | null,
): number[] {
  const values = new Set<number>([0, IPV4_SPACE]);
  for (const prefix of prefixes) {
    values.add(prefix.base);
    values.add(prefix.hi + 1);
  }
  if (packetCoordinate !== null) {
    values.add(packetCoordinate);
    values.add(packetCoordinate + 1);
  }
  return [...values].sort((left, right) => left - right);
}

function buildClassifier(preset: Preset, structure: PacketStructure): Classifier<string> {
  const classifier = new Classifier<string>({ structure });
  for (const rule of preset.rules) {
    classifier.addRule({
      id: rule.id,
      priority: rule.priority,
      src: rule.src,
      dst: rule.dst,
      sport: rule.sport,
      dport: rule.dport,
      proto: readProtocolSpec(String(rule.proto)),
      action: rule.action,
    });
  }
  return classifier;
}

function packetSummary(packet: Packet): string {
  return `${packet.src}:${packet.sport} → ${packet.dst}:${packet.dport} ${protocolLabel(packet.proto)}`;
}

function sweepChip(key: string, value: string): HTMLElement {
  const chip = htmlEl("span", { className: "pc-chip" });
  chip.append(
    htmlEl("span", { className: "pc-chip-key", text: key }),
    htmlEl("span", { text: value }),
  );
  return chip;
}

/* -------------------------------------------------------------------------- */
/* Workbench                                                                   */
/* -------------------------------------------------------------------------- */

function mountPacketClassifier(host: HTMLElement): AppInstance {
  const initialPreset = PRESETS[0];
  const initialState: DemoState = {
    preset: initialPreset,
    structure: DEFAULT_PACKET_STRUCTURE,
    classifier: buildClassifier(initialPreset, DEFAULT_PACKET_STRUCTURE),
    run: null,
    agreement: [],
    message: "",
    messageTone: "muted",
  };
  const state = initialState;

  let ticker: Ticker | null = null;
  let stage: StageHandle;
  let packetHost: HTMLElement;
  let rulesHost: HTMLElement;
  let scenarioSelect: HTMLSelectElement;
  let engineSelect: HTMLSelectElement;
  let scenarioNote: HTMLElement;
  let engineNote: HTMLElement;
  let messageEl: HTMLElement;
  let ruleFields: RuleFormFields;
  let packetFields: PacketFormFields;

  const wb = createWorkbench(host, {
    code: "A2",
    name: "Packet Classifier",
    tagline: "Which rule wins for this packet?",
    summary:
      "Edit a firewall rule set, choose a classification engine, and watch a packet walk the rules in priority order to its highest-priority matching rule.",
    useCases:
      "Firewalls and software switches classify every packet against a priority-ordered five-tuple rule set over source, destination, protocol and ports. The winner is the highest-priority rule that matches all five fields, so both correctness and lookup cost matter at line rate. This workbench lets you edit rules, design a packet, and follow its classification step by step while every displayed answer stays tied to the real solver's classify() call.",
    solver: "PacketClassificationSolver",
    stageTitle: "Precedence walk + 2-D prefix projection",
    stageAside: `${initialPreset.rules.length} rules · ${engineInfo(DEFAULT_PACKET_STRUCTURE).short}`,
    stageNote: STAGE_NOTE,
    statsTitle: "Solver state",
    inspectorTitle: "Inspector",
    inspectorAside: "reconstruction + live answer",
    logTitle: "Operation log",
    logCap: 150,
    transport: {
      label: "Rule walk",
      onPlay: () => playRun(),
      onPause: () => pauseRun(),
      onStep: () => stepRun(),
      onReset: () => resetRun(),
      onSpeed: (speed) => setSpeed(speed),
    },
  });

  const styleEl = document.createElement("style");
  styleEl.textContent = STYLE;
  wb.element.prepend(styleEl);

  ticker = createTicker(onTick, BASE_TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
  });

  /* Scenario / engine controls */
  const controls = createToolbar({ ariaLabel: "Scenario and classification engine" });
  wb.tools.append(controls.element);
  scenarioSelect = controls.select(
    "Scenario",
    PRESETS.map((preset) => ({ label: preset.label, value: preset.id })),
    state.preset.id,
    (value) => loadPreset(value),
  );
  engineSelect = controls.select(
    "Engine",
    ENGINES.map((engine) => ({ label: engine.label, value: engine.id })),
    state.structure,
    (value) => changeEngine(value as PacketStructure),
  );
  scenarioNote = htmlEl("p", { className: "wb-hint", text: initialPreset.description });
  engineNote = htmlEl("p", { className: "wb-hint", text: engineInfo(state.structure).note });
  wb.tools.append(scenarioNote, engineNote);

  const compact = (node: HTMLElement, width: string): void => {
    node.style.width = width;
    node.style.minWidth = "0";
  };

  /* Rule editor */
  const ruleBar = createToolbar({ ariaLabel: "Rule editor" });
  wb.tools.append(ruleBar.element);
  const idField = ruleBar.text("Rule id", {
    placeholder: "auto",
    onInput: () => {},
    onEnter: () => addRule(),
    width: "110px",
    hint: "optional",
  });
  const priorityField = ruleBar.text("Priority", {
    placeholder: "100",
    onInput: () => {},
    onEnter: () => addRule(),
    width: "78px",
    hint: "higher wins",
  });
  const ruleSrcField = ruleBar.text("Src CIDR", {
    placeholder: "10.0.0.0/8",
    onInput: () => {},
    onEnter: () => addRule(),
    width: "132px",
  });
  const ruleDstField = ruleBar.text("Dst CIDR", {
    placeholder: "0.0.0.0/0",
    onInput: () => {},
    onEnter: () => addRule(),
    width: "132px",
  });
  const ruleSportField = ruleBar.text("Src port", {
    placeholder: "any",
    onInput: () => {},
    onEnter: () => addRule(),
    width: "84px",
  });
  const ruleDportField = ruleBar.text("Dst port", {
    placeholder: "443",
    onInput: () => {},
    onEnter: () => addRule(),
    width: "84px",
  });
  const ruleProtoField = ruleBar.text("Proto", {
    placeholder: "tcp",
    onInput: () => {},
    onEnter: () => addRule(),
    width: "80px",
  });
  const actionField = ruleBar.select(
    "Action",
    [
      { label: "allow", value: "allow" },
      { label: "deny", value: "deny" },
    ],
    "allow",
    () => {},
  );
  for (const field of [
    idField,
    priorityField,
    ruleSrcField,
    ruleDstField,
    ruleSportField,
    ruleDportField,
    ruleProtoField,
    actionField,
  ]) {
    (field as HTMLElement).style.minWidth = "0";
  }
  compact(idField, "110px");
  compact(priorityField, "78px");
  compact(ruleSrcField, "132px");
  compact(ruleDstField, "132px");
  compact(ruleSportField, "84px");
  compact(ruleDportField, "84px");
  compact(ruleProtoField, "80px");
  compact(actionField, "92px");
  ruleBar.button("Add rule", () => addRule(), {
    primary: true,
    title: "Add or replace a five-tuple rule",
  });
  ruleBar.button("Clear rules", () => clearRules(), {
    title: "Call Classifier.clear()",
  });
  ruleBar.button("Restore scenario", () => loadPreset(state.preset.id), {
    title: "Reload the current scenario, discarding edits",
  });
  ruleFields = {
    id: idField,
    priority: priorityField,
    src: ruleSrcField,
    dst: ruleDstField,
    sport: ruleSportField,
    dport: ruleDportField,
    proto: ruleProtoField,
    action: actionField,
  };

  /* Packet editor */
  const packetBar = createToolbar({ ariaLabel: "Packet header" });
  wb.tools.append(packetBar.element);
  const packetSrcField = packetBar.text("Src IP", {
    value: initialPreset.packet.src,
    placeholder: "10.1.2.10",
    onInput: () => onPacketInput(),
    onEnter: () => classifyAction(),
    width: "132px",
  });
  const packetDstField = packetBar.text("Dst IP", {
    value: initialPreset.packet.dst,
    placeholder: "198.51.100.25",
    onInput: () => onPacketInput(),
    onEnter: () => classifyAction(),
    width: "132px",
  });
  const packetSportField = packetBar.text("Src port", {
    value: String(initialPreset.packet.sport),
    placeholder: "51515",
    onInput: () => onPacketInput(),
    onEnter: () => classifyAction(),
    width: "84px",
  });
  const packetDportField = packetBar.text("Dst port", {
    value: String(initialPreset.packet.dport),
    placeholder: "443",
    onInput: () => onPacketInput(),
    onEnter: () => classifyAction(),
    width: "84px",
  });
  const packetProtoField = packetBar.text("Proto", {
    value: protocolLabel(initialPreset.packet.proto),
    placeholder: "tcp",
    onInput: () => onPacketInput(),
    onEnter: () => classifyAction(),
    width: "80px",
  });
  for (const field of [
    packetSrcField,
    packetDstField,
    packetSportField,
    packetDportField,
    packetProtoField,
  ]) {
    (field as HTMLElement).style.minWidth = "0";
  }
  compact(packetSrcField, "132px");
  compact(packetDstField, "132px");
  compact(packetSportField, "84px");
  compact(packetDportField, "84px");
  compact(packetProtoField, "80px");
  packetBar.button("Classify", () => classifyAction(), {
    primary: true,
    title: "Call Classifier.classify() for this packet",
  });
  packetFields = {
    src: packetSrcField,
    dst: packetDstField,
    sport: packetSportField,
    dport: packetDportField,
    proto: packetProtoField,
  };

  messageEl = htmlEl("p", {
    className: "wb-msg",
    attrs: { role: "status", "aria-live": "polite" },
  });
  messageEl.hidden = true;
  wb.tools.append(messageEl);

  legend(wb.legendHost, [
    { label: "Allow rule", color: theme.good, shape: "square" },
    { label: "Deny rule", color: theme.bad, shape: "square" },
    { label: "Rule being evaluated / packet", color: theme.hot, shape: "dot" },
    { label: "Eliminated rule (dimmed)", color: theme.faint, shape: "dot" },
    { label: "Winner (ring + WIN)", color: theme.accent, shape: "line" },
  ]);

  /* Stage area: packet strip, SVG stage, rule table */
  packetHost = htmlEl("div", { className: "wb-bits" });
  packetHost.hidden = true;
  wb.stageHost.append(packetHost);
  stage = createStage(wb.stageHost, {
    width: STAGE_WIDTH,
    height: STAGE_HEIGHT,
    padding: 0,
    world: { x: 0, y: 0, width: STAGE_WIDTH, height: STAGE_HEIGHT },
    ariaLabel:
      "Reconstructed precedence walk and 2-D prefix projection for the installed rules and current packet",
    minWidth: 640,
  });
  wb.addCleanup(() => stage.dispose());
  rulesHost = htmlEl("div", { className: "pc-rules-area" });
  wb.stageHost.append(rulesHost);

  ruleFields.priority.value = "100";
  wb.log.append(
    `loaded scenario “${initialPreset.label}” (${initialPreset.rules.length} rules, ipv4)`,
    "accent",
  );
  wb.log.append(
    `engine: ${engineInfo(state.structure).label} (${state.structure}) · press Classify for the final answer, or Step/Play to walk the rules`,
    "muted",
  );
  render();

  /* ---------------------------------------------------------------------- */
  /* Messages                                                               */
  /* ---------------------------------------------------------------------- */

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

  /* ---------------------------------------------------------------------- */
  /* Playback and runs                                                      */
  /* ---------------------------------------------------------------------- */

  function stopPlayback(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
  }

  function readPacketInputs(): Packet {
    return {
      src: readPacketAddress(packetFields.src.value, "Source IP"),
      dst: readPacketAddress(packetFields.dst.value, "Destination IP"),
      sport: readInteger(packetFields.sport.value, "Source port", 65535),
      dport: readInteger(packetFields.dport.value, "Destination port", 65535),
      proto: readProtocolNumber(packetFields.proto.value, "Protocol"),
    };
  }

  function classifyPacket(packet: Packet): { answer: RuleEntry<string> | undefined; error: string | null } {
    try {
      return { answer: state.classifier.classify(packet), error: null };
    } catch (error) {
      return { answer: undefined, error: errorText(error) };
    }
  }

  function computeAgreement(packet: Packet): EngineAnswer[] {
    let serialized: string;
    try {
      serialized = state.classifier.serialize();
    } catch (error) {
      const failure = errorText(error);
      return ENGINES.map((engine) => ({
        structure: engine.id,
        short: engine.short,
        ruleId: null,
        action: null,
        error: failure,
        active: engine.id === state.structure,
      }));
    }
    return ENGINES.map((engine) => {
      const active = engine.id === state.structure;
      try {
        const classifier = active
          ? state.classifier
          : Classifier.deserialize<string>(serialized, { structure: engine.id });
        const answer = classifier.classify(packet);
        return {
          structure: engine.id,
          short: engine.short,
          ruleId: answer?.id ?? null,
          action: answer?.action ?? null,
          error: null,
          active,
        };
      } catch (error) {
        return {
          structure: engine.id,
          short: engine.short,
          ruleId: null,
          action: null,
          error: errorText(error),
          active,
        };
      }
    });
  }

  function agreementSummary(): { text: string; tone: Tone } {
    const rows = state.agreement;
    if (rows.length === 0) return { text: "not run", tone: "muted" };
    const errors = rows.filter((row) => row.error !== null).length;
    if (errors > 0) return { text: `${errors} engine error${errors === 1 ? "" : "s"}`, tone: "bad" };
    const active = rows.find((row) => row.active) ?? rows[0];
    if (!active) return { text: "not run", tone: "muted" };
    const agree = rows.filter(
      (row) => row.ruleId === active.ruleId && row.action === active.action,
    ).length;
    return {
      text: `${agree}/${rows.length} agree`,
      tone: agree === rows.length ? "good" : "bad",
    };
  }

  function createRun(packet: Packet): RunState {
    const order = precedenceOrder([...state.classifier.entries()]);
    const outcomes: RuleOutcome[] = order.map((rule) => {
      const dims = ruleDims(rule, packet);
      return { dims, all: dims.every((flag) => flag) };
    });
    const winnerIndex = outcomes.findIndex((outcome) => outcome.all);
    const stopIndex = winnerIndex >= 0 ? winnerIndex + 1 : order.length;
    return {
      packet,
      order,
      outcomes,
      winnerIndex,
      stopIndex,
      totalSteps: stopIndex + 1,
      evaluated: 0,
      final: false,
      finalAnswer: undefined,
      finalError: null,
    };
  }

  function createRunFromInputs(): RunState | null {
    let packet: Packet;
    try {
      packet = readPacketInputs();
    } catch (error) {
      showMessage(`Invalid packet — ${errorText(error)}`, "bad");
      wb.log.append(`rejected packet: ${errorText(error)}`, "bad");
      return null;
    }
    return createRun(packet);
  }

  function confirmRun(run: RunState): void {
    const result = classifyPacket(run.packet);
    run.final = true;
    run.finalAnswer = result.answer;
    run.finalError = result.error;
    state.agreement = result.error === null ? computeAgreement(run.packet) : [];
  }

  function answerKey(run: RunState): string {
    if (run.finalError !== null) return `error:${run.finalError}`;
    if (!run.finalAnswer) return "none";
    return `${run.finalAnswer.id}|${run.finalAnswer.action}`;
  }

  function answerText(run: RunState): string {
    if (run.finalError !== null) return `classify() error: ${run.finalError}`;
    if (!run.finalAnswer) return "no matching rule (undefined)";
    return `${run.finalAnswer.action} · ${run.finalAnswer.id}`;
  }

  function logAgreement(): void {
    const summary = agreementSummary();
    if (state.agreement.length === 0) return;
    wb.log.append(
      `engine agreement: ${summary.text} — ${engineInfo(state.structure).label} answer shown`,
      summary.tone === "bad" ? "bad" : "good",
    );
  }

  function logFinalConfirmation(run: RunState): void {
    if (run.finalError !== null) {
      wb.log.append(`classify() failed: ${run.finalError}`, "bad");
      return;
    }
    const candidate = run.winnerIndex >= 0 ? run.order[run.winnerIndex] : undefined;
    if (run.finalAnswer) {
      if (candidate && candidate.id === run.finalAnswer.id) {
        wb.log.append(
          `classify() confirms ${run.finalAnswer.id} → ${run.finalAnswer.action} (priority ${run.finalAnswer.priority})`,
          "good",
        );
      } else {
        wb.log.append(
          `engine disagreed with the reconstructed scan: scan expected ${candidate ? candidate.id : "no match"}, classify() returned ${run.finalAnswer.id} — showing the classify() answer`,
          "bad",
        );
      }
    } else if (candidate) {
      wb.log.append(
        `engine disagreed with the reconstructed scan: scan expected ${candidate.id}, classify() returned undefined — showing the classify() answer`,
        "bad",
      );
    } else {
      wb.log.append("classify() → undefined: no installed rule covers all five fields", "bad");
    }
    logAgreement();
  }

  function advanceRun(logStep: boolean): boolean {
    const run = state.run;
    if (!run || run.final) return false;
    if (run.evaluated < run.stopIndex) {
      const index = run.evaluated;
      const rule = run.order[index];
      const outcome = run.outcomes[index];
      run.evaluated = index + 1;
      if (logStep && rule && outcome) {
        if (outcome.all) {
          wb.log.append(
            `evaluated rule ${rule.id} [p${rule.priority}] — all five fields match → candidate winner, verify with classify()`,
            "accent",
          );
        } else {
          const miss = outcome.dims.findIndex((flag) => !flag);
          wb.log.append(
            `evaluated rule ${rule.id} [p${rule.priority}] — eliminated at ${DIM_LABELS[miss >= 0 ? miss : 0]}`,
            "muted",
          );
        }
      }
      render();
      return true;
    }
    confirmRun(run);
    if (logStep) logFinalConfirmation(run);
    render();
    return true;
  }

  function onTick(): void {
    if (!state.run) {
      stopPlayback();
      return;
    }
    advanceRun(true);
    if (state.run.final) {
      ticker?.stop();
      wb.transport?.setPlaying(false);
    }
  }

  function playRun(): void {
    if (state.run?.final) {
      state.run = null;
      state.agreement = [];
    }
    if (!state.run) {
      const created = createRunFromInputs();
      if (!created) {
        wb.transport?.setPlaying(false);
        state.run = null;
        render();
        return;
      }
      state.run = created;
      clearMessage();
    }
    if (!ticker) {
      wb.transport?.setPlaying(false);
      return;
    }
    wb.transport?.setPlaying(true);
    wb.log.append("play · one rule per step, then classify() confirms the answer", "accent");
    render();
    ticker.start();
  }

  function pauseRun(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
    wb.transport?.setStatus("Paused", "muted");
    wb.log.append("paused", "muted");
  }

  function stepRun(): void {
    if (state.run?.final) {
      wb.transport?.setStatus("Result is final — press Reset, Classify or Play to restart", "muted");
      return;
    }
    if (!state.run) {
      const created = createRunFromInputs();
      if (!created) {
        state.run = null;
        render();
        return;
      }
      state.run = created;
      clearMessage();
    }
    if (ticker?.isRunning()) stopPlayback();
    advanceRun(true);
  }

  function resetRun(): void {
    stopPlayback();
    state.run = null;
    state.agreement = [];
    clearMessage();
    wb.log.append("reset walk", "muted");
    render();
  }

  function setSpeed(speed: number): void {
    if (!Number.isFinite(speed) || speed <= 0) return;
    ticker?.setInterval(BASE_TICK_MS / speed);
  }

  function classifyAction(): void {
    stopPlayback();
    let packet: Packet;
    try {
      packet = readPacketInputs();
    } catch (error) {
      state.run = null;
      state.agreement = [];
      showMessage(`Invalid packet — ${errorText(error)}`, "bad");
      wb.log.append(`rejected packet: ${errorText(error)}`, "bad");
      render();
      return;
    }
    const run = createRun(packet);
    run.evaluated = run.stopIndex;
    state.run = run;
    confirmRun(run);
    clearMessage();
    if (run.finalError !== null) {
      wb.log.append(`classify(${packetSummary(packet)}) failed: ${run.finalError}`, "bad");
    } else if (run.finalAnswer) {
      wb.log.append(
        `classify(${packetSummary(packet)}) → ${run.finalAnswer.id} (${run.finalAnswer.action}, priority ${run.finalAnswer.priority})`,
        actionTone(run.finalAnswer.action),
      );
    } else {
      wb.log.append(
        `classify(${packetSummary(packet)}) → undefined (no rule covers all five fields)`,
        "bad",
      );
    }
    logAgreement();
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Editing                                                                */
  /* ---------------------------------------------------------------------- */

  function invalidateRun(): void {
    const hadRun = state.run !== null || state.agreement.length > 0;
    stopPlayback();
    state.run = null;
    state.agreement = [];
    if (hadRun) render();
  }

  function onPacketInput(): void {
    invalidateRun();
    if (state.message.length > 0) {
      state.message = "";
      updateMessage();
    }
  }

  function resetRuleEntryFields(): void {
    ruleFields.id.value = "";
    ruleFields.src.value = "";
    ruleFields.dst.value = "";
    ruleFields.sport.value = "";
    ruleFields.dport.value = "";
    ruleFields.proto.value = "";
  }

  function loadPreset(presetId: string): void {
    const preset = PRESETS.find((item) => item.id === presetId) ?? PRESETS[0];
    stopPlayback();
    let next: Classifier<string>;
    try {
      next = buildClassifier(preset, state.structure);
    } catch (error) {
      scenarioSelect.value = state.preset.id;
      showMessage(`Could not load scenario — ${errorText(error)}`, "bad");
      wb.log.append(`scenario failed: ${errorText(error)}`, "bad");
      return;
    }
    state.preset = preset;
    state.classifier = next;
    state.run = null;
    state.agreement = [];
    scenarioSelect.value = preset.id;
    scenarioNote.textContent = preset.description;
    engineNote.textContent = engineInfo(state.structure).note;
    packetFields.src.value = preset.packet.src;
    packetFields.dst.value = preset.packet.dst;
    packetFields.sport.value = String(preset.packet.sport);
    packetFields.dport.value = String(preset.packet.dport);
    packetFields.proto.value = protocolLabel(preset.packet.proto);
    resetRuleEntryFields();
    clearMessage();
    wb.log.append(
      `scenario “${preset.label}” loaded · ${preset.rules.length} rules · engine kept: ${engineInfo(state.structure).label}`,
      "accent",
    );
    render();
  }

  function changeEngine(next: PacketStructure): void {
    if (next === state.structure) return;
    const info = engineInfo(next);
    let nextClassifier: Classifier<string>;
    try {
      nextClassifier = Classifier.deserialize<string>(state.classifier.serialize(), {
        structure: next,
      });
    } catch (error) {
      engineSelect.value = state.structure;
      showMessage(`Could not switch engine — ${errorText(error)}`, "bad");
      wb.log.append(`engine switch failed: ${errorText(error)}`, "bad");
      return;
    }
    const wasFinal = state.run?.final === true;
    const previousAnswer = wasFinal && state.run ? answerKey(state.run) : null;
    stopPlayback();
    state.classifier = nextClassifier;
    state.structure = next;
    engineNote.textContent = info.note;
    let same: boolean | null = null;
    if (state.run?.final) {
      confirmRun(state.run);
      same = answerKey(state.run) === previousAnswer;
    } else if (state.run) {
      state.agreement = [];
    }
    clearMessage();
    wb.log.append(
      `engine → ${info.label} (${next}) via Classifier.deserialize(serialize(), { structure: "${next}" }) · ${state.classifier.size} rules preserved`,
      "accent",
    );
    if (wasFinal && state.run) {
      wb.log.append(
        same
          ? `same rules, same packet, same answer: ${answerText(state.run)}`
          : `answer changed — ${answerText(state.run)}`,
        same ? "good" : "bad",
      );
      logAgreement();
    } else if (state.run) {
      wb.log.append(
        `walk in progress — the final classify() confirmation will use ${engineInfo(state.structure).label}`,
        "muted",
      );
    }
    render();
  }

  function readRuleInput(): RuleInput<string> {
    const idText = ruleFields.id.value.trim();
    const priority = readPriority(ruleFields.priority.value);
    const src = ruleFields.src.value.trim();
    const dst = ruleFields.dst.value.trim();
    if (src.length === 0) throw new Error('src is required — use "*" for any source.');
    if (dst.length === 0) throw new Error('dst is required — use "*" for any destination.');
    parsePrefixField(src, "src");
    parsePrefixField(dst, "dst");
    const sport = readPortSpec(ruleFields.sport.value, "Source port");
    const dport = readPortSpec(ruleFields.dport.value, "Destination port");
    const proto = readProtocolSpec(ruleFields.proto.value);
    const action = ruleFields.action.value === "deny" ? "deny" : "allow";
    const input: RuleInput<string> = { priority, src, dst, sport, dport, proto, action };
    if (idText.length > 0) input.id = idText;
    return input;
  }

  function addRule(): void {
    let input: RuleInput<string>;
    try {
      input = readRuleInput();
    } catch (error) {
      showMessage(errorText(error), "bad");
      return;
    }
    const id = input.id;
    const existed = id !== undefined && state.classifier.hasRule(id);
    try {
      state.classifier.addRule(input);
    } catch (error) {
      showMessage(`Could not add rule — ${errorText(error)}`, "bad");
      wb.log.append(`rejected rule: ${errorText(error)}`, "bad");
      return;
    }
    stopPlayback();
    state.run = null;
    state.agreement = [];
    resetRuleEntryFields();
    clearMessage();
    showMessage(
      existed
        ? `Replaced rule ${id} — its insertion order is unchanged (that only matters for equal priorities).`
        : `Installed rule ${id ?? "(auto id)"} · ${input.action}, priority ${input.priority}.`,
      "good",
    );
    wb.log.append(
      existed
        ? `addRule(id "${id}", priority ${input.priority}, ${input.action}) — replaced in place`
        : `addRule(${id !== undefined ? `id "${id}", ` : ""}priority ${input.priority}, ${input.action})`,
      "good",
    );
    render();
  }

  function deleteRule(id: string): void {
    if (!state.classifier.hasRule(id)) {
      showMessage(`Rule ${id} is no longer installed.`, "muted");
      render();
      return;
    }
    try {
      state.classifier.deleteRule(id);
    } catch (error) {
      showMessage(`Could not remove rule — ${errorText(error)}`, "bad");
      return;
    }
    stopPlayback();
    state.run = null;
    state.agreement = [];
    clearMessage();
    wb.log.append(`deleteRule(${JSON.stringify(id)})`, "hot");
    render();
  }

  function clearRules(): void {
    if (state.classifier.size === 0) {
      showMessage("No rules to clear.", "muted");
      return;
    }
    stopPlayback();
    state.classifier.clear();
    state.run = null;
    state.agreement = [];
    clearMessage();
    wb.log.append("clear() — removed every rule", "hot");
    showMessage(
      "Cleared all rules. classify() now returns undefined for every packet until a rule is added.",
      "muted",
    );
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Rendering                                                              */
  /* ---------------------------------------------------------------------- */

  function render(): void {
    const entries = [...state.classifier.entries()];
    const order = precedenceOrder(entries);
    const run = state.run;
    const info = engineInfo(state.structure);

    wb.setStageAside(`${order.length} rule${order.length === 1 ? "" : "s"} · ${info.short}`);

    const agreement = agreementSummary();
    const answerLabel =
      run?.final
        ? run.finalError !== null
          ? "classify() failed"
          : run.finalAnswer
            ? `${run.finalAnswer.action} · ${run.finalAnswer.id}`
            : "no matching rule"
        : run
          ? "walking — not confirmed yet"
          : "not run";

    wb.stats.setRows([
      { key: "Scenario", value: state.preset.label, tone: "muted" },
      { key: "Rules", value: String(order.length), tone: "muted" },
      { key: "Engine", value: info.label, tone: "accent" },
      { key: "Structure", value: state.structure, tone: "muted" },
      {
        key: "Packet result",
        value: answerLabel,
        tone:
          run?.final === true
            ? run.finalError !== null
              ? "bad"
              : run.finalAnswer
                ? actionTone(run.finalAnswer.action)
                : "bad"
            : "muted",
      },
      { key: "Engine agreement", value: agreement.text, tone: agreement.tone },
    ]);

    const winningRule = run?.final ? run.finalAnswer : undefined;
    const winningIndex =
      winningRule && run
        ? run.order.findIndex((rule) => rule.id === winningRule.id)
        : -1;
    const lowerMatches =
      run && winningIndex >= 0
        ? run.order
            .filter((_rule, index) => index > winningIndex && run.outcomes[index]?.all === true)
            .map((rule) => rule.id)
        : [];
    const precedenceReason = winningRule
      ? lowerMatches.length > 0
        ? `priority ${winningRule.priority} beats ${lowerMatches.length} lower-priority full match${lowerMatches.length === 1 ? "" : "es"}: ${lowerMatches.join(", ")}`
        : `priority ${winningRule.priority} is the highest-priority full match`
      : "—";
    wb.inspector.setRows([
      {
        key: "Matched rule",
        value: run?.final
          ? run.finalError !== null
            ? "classify() failed"
            : winningRule
              ? winningRule.id
              : "no match"
          : run
            ? "pending confirmation"
            : "not run",
        tone: winningRule ? actionTone(winningRule.action) : "muted",
      },
      {
        key: "Action",
        value: winningRule ? winningRule.action : "—",
        tone: winningRule ? actionTone(winningRule.action) : "muted",
      },
      {
        key: "Priority",
        value: winningRule ? String(winningRule.priority) : "—",
        tone: "muted",
      },
      {
        key: "Precedence",
        value: precedenceReason,
        tone: winningRule ? "accent" : "muted",
      },
      {
        key: "Rules evaluated",
        value: run ? `${run.evaluated} of ${run.order.length}` : `0 of ${order.length}`,
        tone: run ? "hot" : "muted",
      },
      {
        key: "Rules remaining",
        value: run ? String(run.order.length - run.evaluated) : String(order.length),
        tone: "muted",
      },
      {
        key: "Rules in match",
        value: run?.final && winningRule ? "1" : "0",
        tone: run?.final && winningRule ? "accent" : "muted",
      },
      {
        key: "Answer source",
        value: run?.final
          ? `Classifier.classify() · ${state.structure}`
          : run
            ? "reconstruction — classify() pending"
            : "waiting for a packet",
        tone: run?.final ? "accent" : "muted",
      },
    ]);

    const engineRows = state.agreement.map((entry) => {
      const answer: Node = entry.error
        ? badge("error", "bad")
        : entry.ruleId
          ? htmlEl("span", {}, [
              badge(entry.action ?? "?", entry.action === "allow" ? "good" : "bad"),
              ` ${entry.ruleId}`,
            ])
          : htmlEl("span", { className: "wb-dim", text: "no match" });
      return {
        id: entry.structure,
        cells: [entry.short, answer],
        tone: entry.active ? ("accent" as Tone) : ("muted" as Tone),
        highlight: entry.active,
      };
    });
    wb.inspector.setTable(
      ["Engine", "Answer"],
      engineRows,
      "Classify a packet to compare every engine on the same rules.",
    );

    if (run) {
      if (run.final) {
        wb.transport?.setStepCount(run.totalSteps, run.totalSteps);
        if (run.finalError !== null) {
          wb.transport?.setStatus(`classify() failed — ${run.finalError}`, "bad");
        } else if (run.finalAnswer) {
          wb.transport?.setStatus(
            `classify() answer: ${run.finalAnswer.action} · ${run.finalAnswer.id}`,
            actionTone(run.finalAnswer.action),
          );
        } else {
          wb.transport?.setStatus("classify() → undefined — no rule covers all five fields", "bad");
        }
      } else {
        wb.transport?.setStepCount(run.evaluated, run.totalSteps);
        if (run.evaluated === 0) {
          wb.transport?.setStatus(
            `Idle · Step evaluates rule 1 of ${run.order.length}${run.order.length === 0 ? "" : ` (${run.order[0]?.id ?? ""})`}`,
            "muted",
          );
        } else if (run.evaluated < run.stopIndex) {
          wb.transport?.setStatus(
            `Evaluated ${run.evaluated} rule${run.evaluated === 1 ? "" : "s"} · next: ${run.order[run.evaluated]?.id ?? "?"}`,
            "accent",
          );
        } else {
          const candidate = revealedWinnerIndex(run);
          wb.transport?.setStatus(
            candidate >= 0
              ? `Candidate winner ${run.order[candidate]?.id ?? ""} — Step calls classify() to confirm`
              : `All ${run.order.length} rule${run.order.length === 1 ? "" : "s"} eliminated — Step calls classify() to confirm`,
            "accent",
          );
        }
      }
    } else {
      wb.transport?.setStepCount(0, 0);
      wb.transport?.setStatus(
        "Idle — Classify for the final answer, or Step/Play to walk the rules",
        "muted",
      );
    }

    renderPacketStrip(run);
    drawStage(order, run);
    renderRulesTable(order, run);
    updateMessage();
  }

  function renderPacketStrip(run: RunState | null): void {
    packetHost.replaceChildren();
    packetHost.hidden = run === null;
    if (!run) return;

    const head = htmlEl("div", { className: "wb-bits-head" });
    head.append(
      htmlEl("span", {
        className: "wb-bits-title",
        text: run.final ? "Packet · classified" : "Packet in flight",
      }),
      htmlEl("span", {
        className: "wb-bits-meta",
        text: run.final
          ? "answer confirmed by Classifier.classify()"
          : "walk is reconstructed; final step calls classify()",
      }),
    );
    const chips = htmlEl("div", { className: "pc-packet-chips" });
    chips.append(
      sweepChip("src", run.packet.src),
      sweepChip("dst", run.packet.dst),
      sweepChip("sport", String(run.packet.sport)),
      sweepChip("dport", String(run.packet.dport)),
      sweepChip("proto", protocolLabel(run.packet.proto)),
    );
    const answerChip = htmlEl("span", { className: "pc-chip pc-chip-answer" });
    answerChip.append(htmlEl("span", { className: "pc-chip-key", text: "answer" }));
    if (run.final) {
      if (run.finalError !== null) {
        answerChip.append(badge("classify() error", "bad"));
      } else if (run.finalAnswer) {
        answerChip.append(
          badge(run.finalAnswer.action, actionTone(run.finalAnswer.action)),
          htmlEl("span", { text: run.finalAnswer.id }),
        );
      } else {
        answerChip.append(badge("no match", "muted"));
      }
    } else {
      answerChip.append(badge("pending classify()", "muted"));
    }
    chips.append(answerChip);
    packetHost.append(head, chips);
  }

  function renderRulesTable(order: readonly RuleEntry<string>[], run: RunState | null): void {
    rulesHost.replaceChildren();
    rulesHost.append(
      htmlEl("p", {
        className: "wb-hint",
        text: "Rules in precedence order. Each field shows the rule value plus whether the current packet matches it (✓ / ✗ · = not classified yet). The order column is the elimination order; Step reveals it one rule at a time.",
      }),
    );
    const wrap = htmlEl("div", { className: "wb-table-wrap" });
    const table = htmlEl("table", { className: "wb-table pc-rules" });
    const thead = htmlEl("thead");
    const headRow = htmlEl("tr");
    for (const column of [
      "Order",
      "Rule",
      "Priority",
      "Action",
      "Src",
      "Dst",
      "Sport",
      "Dport",
      "Proto",
      "Status",
      "",
    ]) {
      headRow.append(htmlEl("th", { text: column }));
    }
    thead.append(headRow);
    table.append(thead);
    const tbody = htmlEl("tbody");

    if (order.length === 0) {
      const tr = htmlEl("tr");
      tr.append(
        htmlEl("td", {
          className: "wb-table-empty",
          text: "No rules installed — add one in the rule editor above, or restore the scenario.",
          attrs: { colspan: "11" },
        }),
      );
      tbody.append(tr);
    }

    order.forEach((rule, index) => {
      const outcome = run ? run.outcomes[index] : undefined;
      const dims = run ? ruleDims(rule, run.packet) : null;
      const evaluated = run !== null && index < run.evaluated;
      const isWinner = run?.final === true && run.finalAnswer?.id === rule.id;
      const candidate =
        run !== null && !run.final && evaluated && outcome?.all === true && run.outcomes[index]?.all === true;

      let statusNode: Node;
      let rowClass = "";
      if (!run) {
        statusNode = htmlEl("span", { className: "wb-dash", text: "—" });
      } else if (isWinner) {
        statusNode = badge("WIN", "good");
        rowClass = "pc-win";
      } else if (candidate) {
        statusNode = badge("match · verify", "accent");
        rowClass = "pc-candidate";
      } else if (evaluated && outcome?.all) {
        statusNode = htmlEl("span", { className: "pc-status-out", text: "engine disagreed" });
        rowClass = "pc-candidate";
      } else if (evaluated) {
        const miss = outcome ? outcome.dims.findIndex((flag) => !flag) : -1;
        statusNode = htmlEl("span", {
          className: "pc-status-out",
          text: `out · ${DIM_LABELS[miss >= 0 ? miss : 0]}`,
        });
        rowClass = !run.final && index === run.evaluated - 1 ? "pc-current" : "pc-elim";
      } else if (run.final) {
        statusNode = htmlEl("span", { className: "wb-dim", text: "unreached" });
        rowClass = "pc-elim";
      } else {
        statusNode = htmlEl("span", { className: "wb-dim", text: "pending" });
      }

      const fields: Array<{ value: string; title?: string; ok: boolean | null }> = [
        { value: prefixLabel(rule.src), title: rule.src, ok: dims ? dims[0] : null },
        { value: prefixLabel(rule.dst), title: rule.dst, ok: dims ? dims[1] : null },
        { value: portRangeLabel(rule.sport), title: `sport ${rule.sport[0]}..${rule.sport[1]}`, ok: dims ? dims[2] : null },
        { value: portRangeLabel(rule.dport), title: `dport ${rule.dport[0]}..${rule.dport[1]}`, ok: dims ? dims[3] : null },
        { value: protocolLabel(rule.proto), title: `proto ${protocolLabel(rule.proto)}`, ok: dims ? dims[4] : null },
      ];

      const tr = htmlEl("tr", { className: `wb-table-row pc-rule-row ${rowClass}`.trim() });
      tr.append(
        htmlEl("td", { text: String(index + 1) }),
        htmlEl("td", {}, [htmlEl("code", { className: "wb-code-inline", text: rule.id })]),
        htmlEl("td", {}, [htmlEl("code", { className: "wb-code-inline", text: String(rule.priority) })]),
        htmlEl("td", {}, [badge(rule.action, actionTone(rule.action))]),
      );
      for (const field of fields) {
        const cell = htmlEl("span", { className: "pc-field" });
        const valueEl = htmlEl("code", { className: "wb-code-inline", text: field.value });
        if (field.title) valueEl.setAttribute("title", field.title);
        const mark = htmlEl("span", {
          className:
            field.ok === null
              ? "pc-mark pc-mark-idle"
              : field.ok
                ? "pc-mark pc-mark-ok"
                : "pc-mark pc-mark-no",
          text: field.ok === null ? "·" : field.ok ? "✓" : "✗",
          attrs: {
            "aria-label":
              field.ok === null ? "not classified" : field.ok ? "matches packet" : "does not match packet",
          },
        });
        cell.append(valueEl, mark);
        tr.append(htmlEl("td", {}, [cell]));
      }
      tr.append(htmlEl("td", {}, [statusNode]));

      const remove = htmlEl("button", {
        className: "wb-btn wb-btn-mini",
        text: "Remove",
        attrs: {
          type: "button",
          title: `Delete ${rule.id}`,
          "aria-label": `Remove rule ${rule.id}`,
        },
      });
      remove.addEventListener("click", () => deleteRule(rule.id));
      tr.append(htmlEl("td", {}, [remove]));
      tbody.append(tr);
    });

    table.append(tbody);
    wrap.append(table);
    rulesHost.append(wrap);
  }

  /* ---------------------------------------------------------------------- */
  /* SVG stage                                                              */
  /* ---------------------------------------------------------------------- */

  interface TextOptions {
    size?: number;
    fill?: string;
    weight?: number;
    mono?: boolean;
    anchor?: "start" | "middle" | "end";
    spacing?: number;
  }

  function drawStage(order: readonly RuleEntry<string>[], run: RunState | null): void {
    stage.clear();
    const layer = stage.layer("draw");
    const W = STAGE_WIDTH;
    const H = STAGE_HEIGHT;
    const walkOrder: readonly RuleEntry<string>[] = run ? run.order : order;

    const addText = (
      parent: SVGElement,
      x: number,
      y: number,
      value: string,
      options: TextOptions = {},
    ): void => {
      parent.append(
        svgEl(
          "text",
          {
            x,
            y,
            fill: options.fill ?? theme.text,
            "font-family": options.mono ? theme.mono : theme.font,
            "font-size": options.size ?? 12,
            "font-weight": options.weight ?? 500,
            "text-anchor": options.anchor ?? "start",
            "dominant-baseline": "central",
            "letter-spacing": options.spacing,
          },
          [value],
        ),
      );
    };

    /* Header */
    addText(layer, 16, 20, "PACKET", { size: 10, weight: 700, fill: theme.muted, spacing: 1 });
    let headerLine = "No packet yet — press Classify for the final answer, or Step / Play to walk the rules.";
    let headerFill: string = theme.muted;
    if (run) {
      headerLine = `${run.packet.src}:${run.packet.sport} → ${run.packet.dst}:${run.packet.dport} · ${protocolLabel(run.packet.proto)}`;
      headerFill = theme.text;
    }
    addText(layer, 16, 44, headerLine, {
      size: 13,
      mono: run !== null,
      fill: headerFill,
      weight: run ? 600 : 500,
    });

    addText(layer, W - 16, 20, "ANSWER", {
      size: 10,
      weight: 700,
      fill: theme.muted,
      anchor: "end",
      spacing: 1,
    });
    let headerAnswer = "idle";
    let headerAnswerFill: string = theme.faint;
    if (run) {
      if (run.final) {
        if (run.finalError !== null) {
          headerAnswer = "classify() error";
          headerAnswerFill = theme.bad;
        } else if (run.finalAnswer) {
          headerAnswer = `${run.finalAnswer.action} · ${truncate(run.finalAnswer.id, 22)}`;
          headerAnswerFill = actionColor(run.finalAnswer.action);
        } else {
          headerAnswer = "no match";
          headerAnswerFill = theme.muted;
        }
      } else {
        headerAnswer = `evaluating · ${run.evaluated}/${run.stopIndex}`;
        headerAnswerFill = theme.hot;
      }
    }
    addText(layer, W - 16, 44, headerAnswer, {
      size: 13,
      mono: true,
      weight: 700,
      fill: headerAnswerFill,
      anchor: "end",
    });

    /* ----------------------------- walk panel ----------------------------- */
    layer.append(
      svgEl("rect", {
        x: 14,
        y: 74,
        width: 520,
        height: H - 88,
        rx: 10,
        fill: theme.panel,
        stroke: theme.line,
        "stroke-width": 1,
      }),
    );
    addText(layer, 26, 94, "PRECEDENCE WALK", {
      size: 10.5,
      weight: 700,
      fill: theme.accent,
      spacing: 1,
    });
    addText(layer, 26, 110, "highest priority first · insertion order breaks ties", {
      size: 10,
      fill: theme.faint,
    });

    const rowTop = 134;
    const rowLimit = H - 36;
    const available = rowLimit - rowTop;
    const MAX_ROWS = 18;
    const visible = Math.min(walkOrder.length, MAX_ROWS);
    const rowH = visible > 0 ? Math.min(38, available / visible) : 38;

    const dimCenters = [272, 296, 320, 344, 368];
    addText(layer, 34, 126, "#", { size: 9, weight: 700, fill: theme.faint, anchor: "middle" });
    addText(layer, 50, 126, "RULE", { size: 9, weight: 700, fill: theme.faint });
    addText(layer, 176, 126, "PRIO", { size: 9, weight: 700, fill: theme.faint });
    addText(layer, 218, 126, "ACTION", { size: 9, weight: 700, fill: theme.faint });
    for (let index = 0; index < DIM_HEADERS.length; index += 1) {
      addText(layer, dimCenters[index], 126, DIM_HEADERS[index], {
        size: 9,
        weight: 700,
        fill: theme.faint,
        anchor: "middle",
      });
    }
    addText(layer, 392, 126, "RESULT", { size: 9, weight: 700, fill: theme.faint });

    if (walkOrder.length === 0) {
      addText(layer, 26, rowTop + 30, "No rules installed — add a rule above to begin.", {
        size: 12,
        fill: theme.muted,
      });
    } else {
      const finalWinnerIndex = run?.final
        ? run.finalAnswer
          ? walkOrder.findIndex((rule) => rule.id === run.finalAnswer?.id)
          : -1
        : -1;

      for (let index = 0; index < visible; index += 1) {
        const rule = walkOrder[index];
        if (!rule) continue;
        const y = rowTop + index * rowH;
        const rowBoxH = rowH - 4;
        const cy = y + rowBoxH / 2;
        const outcome = run ? run.outcomes[index] : undefined;
        const evaluated = run !== null && index < run.evaluated;
        const isWinner = run?.final === true && run.finalAnswer?.id === rule.id;
        const candidate =
          run !== null && !run.final && evaluated && outcome?.all === true;
        const isCurrent =
          run !== null && !run.final && evaluated && index === run.evaluated - 1 && !candidate;
        const unreached = run !== null && run.final && !evaluated && !isWinner;

        let fill: string = "rgba(255,255,255,0.015)";
        let stroke: string = theme.line;
        let strokeWidth = 1;
        let opacity = 1;
        let dash: string | undefined;
        if (unreached) {
          opacity = 0.38;
        } else if (isWinner) {
          fill = theme.accentSoft;
          stroke = theme.accent;
          strokeWidth = 2;
        } else if (candidate) {
          fill = theme.accentSoft;
          stroke = theme.accent;
          strokeWidth = 1.8;
          dash = "4 3";
        } else if (isCurrent) {
          fill = theme.hotSoft;
          stroke = theme.hot;
          strokeWidth = 1.8;
        } else if (evaluated) {
          opacity = 0.6;
        }

        const row = svgEl("g", { opacity });
        const title = svgEl("title");
        title.textContent = `${rule.id} · priority ${rule.priority} · ${rule.action} · ${rule.src} → ${rule.dst} · sport ${portRangeLabel(rule.sport)} · dport ${portRangeLabel(rule.dport)} · proto ${protocolLabel(rule.proto)}`;
        row.append(title);
        row.append(
          svgEl("rect", {
            x: 24,
            y,
            width: 500,
            height: rowBoxH,
            rx: 6,
            fill,
            stroke,
            "stroke-width": strokeWidth,
            "stroke-dasharray": dash,
          }),
        );
        addText(row, 34, cy, `#${index + 1}`, { size: 10, mono: true, fill: theme.muted, anchor: "middle" });
        addText(row, 50, cy, truncate(rule.id, 16), {
          size: rowH < 26 ? 9.5 : 11,
          mono: true,
          weight: 600,
          fill: theme.text,
        });
        addText(row, 176, cy, `p${rule.priority}`, {
          size: rowH < 26 ? 9 : 10.5,
          mono: true,
          fill: theme.muted,
        });
        addText(row, 218, cy, rule.action, {
          size: rowH < 26 ? 9.5 : 11,
          weight: 700,
          fill: actionColor(rule.action),
        });

        const cellSide = Math.max(12, Math.min(20, rowH - 9));
        for (let dim = 0; dim < 5; dim += 1) {
          const cx = dimCenters[dim];
          let mark = "·";
          let cellFill = "rgba(255,255,255,0.02)";
          let cellStroke: string = theme.line;
          let markFill: string = theme.faint;
          if (evaluated && outcome) {
            const ok = outcome.dims[dim] === true;
            mark = ok ? "✓" : "✗";
            cellFill = ok ? theme.goodSoft : theme.badSoft;
            cellStroke = ok ? "rgba(90,212,138,0.45)" : "rgba(255,118,118,0.45)";
            markFill = ok ? theme.good : theme.bad;
          }
          row.append(
            svgEl("rect", {
              x: cx - cellSide / 2,
              y: cy - cellSide / 2,
              width: cellSide,
              height: cellSide,
              rx: 4,
              fill: cellFill,
              stroke: cellStroke,
              "stroke-width": 1,
            }),
          );
          addText(row, cx, cy, mark, {
            size: cellSide >= 18 ? 10.5 : 9,
            weight: 700,
            fill: markFill,
            anchor: "middle",
            mono: true,
          });
        }

        let resultText = "—";
        let resultFill: string = theme.faint;
        let resultWeight = 500;
        if (run) {
          if (isWinner) {
            resultText = "WIN";
            resultFill = theme.good;
            resultWeight = 700;
          } else if (candidate) {
            resultText = "MATCH";
            resultFill = theme.accent;
            resultWeight = 700;
          } else if (evaluated && outcome?.all) {
            resultText = "engine disagreed";
            resultFill = theme.bad;
          } else if (evaluated) {
            const miss = outcome ? outcome.dims.findIndex((flag) => !flag) : -1;
            resultText = `out · ${DIM_LABELS[miss >= 0 ? miss : 0]}`;
            resultFill = theme.muted;
          } else if (run.final) {
            resultText = "unreached";
            resultFill = theme.faint;
          } else {
            resultText = "pending";
            resultFill = theme.faint;
          }
        }
        addText(row, 392, cy, resultText, {
          size: rowH < 26 ? 9 : 10.5,
          fill: resultFill,
          weight: resultWeight,
        });
        layer.append(row);
      }

      if (walkOrder.length > visible) {
        addText(
          layer,
          26,
          H - 18,
          `+${walkOrder.length - visible} more rule${walkOrder.length - visible === 1 ? "" : "s"} — see the table below`,
          { size: 10, fill: theme.faint },
        );
      }
      void finalWinnerIndex;
    }

    /* --------------------------- projection panel -------------------------- */
    layer.append(
      svgEl("rect", {
        x: 548,
        y: 74,
        width: 338,
        height: H - 88,
        rx: 10,
        fill: theme.panel,
        stroke: theme.line,
        "stroke-width": 1,
      }),
    );
    addText(layer, 560, 94, "2-D PREFIX PROJECTION", {
      size: 10.5,
      weight: 700,
      fill: theme.accent,
      spacing: 1,
    });
    addText(layer, 560, 110, "src × dst · axes compressed at rule boundaries", {
      size: 10,
      fill: theme.faint,
    });

    const plotX = 568;
    const plotY = 128;
    const plotW = 306;
    const plotH = 268;
    const plotRight = plotX + plotW;
    const plotBottom = plotY + plotH;

    layer.append(
      svgEl("rect", {
        x: plotX,
        y: plotY,
        width: plotW,
        height: plotH,
        rx: 4,
        fill: "#0a1119",
        stroke: theme.line,
        "stroke-width": 1,
      }),
    );

    const srcPrefixes = order.map((rule) => parsePrefixField(rule.src, "src"));
    const dstPrefixes = order.map((rule) => parsePrefixField(rule.dst, "dst"));
    let packetSrc: number | null = null;
    let packetDst: number | null = null;
    if (run) {
      packetSrc = parseIpv4(run.packet.src);
      packetDst = parseIpv4(run.packet.dst);
    }
    const xBounds = axisBounds(srcPrefixes, packetSrc);
    const yBounds = axisBounds(dstPrefixes, packetDst);
    const xSegments = Math.max(1, xBounds.length - 1);
    const ySegments = Math.max(1, yBounds.length - 1);
    const xIndex = new Map<number, number>();
    const yIndex = new Map<number, number>();
    xBounds.forEach((value, index) => xIndex.set(value, index));
    yBounds.forEach((value, index) => yIndex.set(value, index));

    for (let index = 1; index < xBounds.length - 1; index += 1) {
      const x = plotX + (index / xSegments) * plotW;
      layer.append(
        svgEl("line", {
          x1: x,
          y1: plotY,
          x2: x,
          y2: plotBottom,
          stroke: theme.grid,
          "stroke-width": 0.6,
        }),
      );
    }
    for (let index = 1; index < yBounds.length - 1; index += 1) {
      const y = plotY + (index / ySegments) * plotH;
      layer.append(
        svgEl("line", {
          x1: plotX,
          y1: y,
          x2: plotRight,
          y2: y,
          stroke: theme.grid,
          "stroke-width": 0.6,
        }),
      );
    }

    const boxes = order.map((rule, index) => {
      const src = srcPrefixes[index];
      const dst = dstPrefixes[index];
      const xStart = xIndex.get(src.base) ?? 0;
      const xEnd = xIndex.get(src.hi + 1) ?? xSegments;
      const yStart = yIndex.get(dst.base) ?? 0;
      const yEnd = yIndex.get(dst.hi + 1) ?? ySegments;
      return {
        rule,
        x: plotX + (xStart / xSegments) * plotW,
        y: plotY + (yStart / ySegments) * plotH,
        width: ((xEnd - xStart) / xSegments) * plotW,
        height: ((yEnd - yStart) / ySegments) * plotH,
        color: actionColor(rule.action),
      };
    });

    for (let index = boxes.length - 1; index >= 0; index -= 1) {
      const box = boxes[index];
      if (!box) continue;
      const title = svgEl("title");
      title.textContent = `${box.rule.id} · priority ${box.rule.priority} · ${box.rule.action} · ${box.rule.src} × ${box.rule.dst}`;
      layer.append(
        svgEl(
          "rect",
          {
            x: box.x,
            y: box.y,
            width: box.width,
            height: box.height,
            rx: 2,
            fill: box.color,
            "fill-opacity": 0.08,
            stroke: box.color,
            "stroke-opacity": 0.55,
            "stroke-width": 1,
          },
          [title],
        ),
      );
    }

    let highlightId: string | null = null;
    let highlightKind: "winner" | "candidate" | "current" | null = null;
    if (run) {
      if (run.final) {
        highlightId = run.finalError === null ? (run.finalAnswer?.id ?? null) : null;
        highlightKind = highlightId ? "winner" : null;
      } else {
        const candidateIndex = revealedWinnerIndex(run);
        if (candidateIndex >= 0) {
          highlightId = run.order[candidateIndex]?.id ?? null;
          highlightKind = "candidate";
        } else if (run.evaluated > 0) {
          highlightId = run.order[run.evaluated - 1]?.id ?? null;
          highlightKind = "current";
        }
      }
    }

    for (const box of boxes) {
      const isCurrent = highlightKind === "current" && box.rule.id === highlightId;
      const isCandidate = highlightKind === "candidate" && box.rule.id === highlightId;
      const isWinner = highlightKind === "winner" && box.rule.id === highlightId;
      if (!isCurrent && !isCandidate && !isWinner) continue;
      const ring = isWinner || isCandidate ? theme.accent : theme.hot;
      layer.append(
        svgEl("rect", {
          x: box.x,
          y: box.y,
          width: box.width,
          height: box.height,
          rx: 2,
          fill: box.color,
          "fill-opacity": isWinner ? 0.22 : 0.14,
          stroke: ring,
          "stroke-width": isWinner ? 2.8 : 2,
          "stroke-dasharray": isCandidate ? "4 3" : undefined,
        }),
      );
      const label = isWinner ? `WIN · ${truncate(box.rule.id, 16)}` : isCandidate ? `match · ${truncate(box.rule.id, 16)}` : truncate(box.rule.id, 18);
      const lx = Math.min(plotRight - 6, box.x + 5);
      const ly = Math.max(plotY + 9, box.y + 9);
      layer.append(
        haloText(lx, ly, label, {
          size: 9,
          mono: true,
          fill: ring,
          anchor: "start",
          weight: 700,
        }),
      );
    }

    if (order.length === 0) {
      addText(layer, plotX + plotW / 2, plotY + plotH / 2, "No rules installed.", {
        size: 11,
        fill: theme.muted,
        anchor: "middle",
      });
    } else if (!run) {
      addText(layer, plotX + plotW / 2, plotY + plotH / 2, "Classify or Step to place the packet", {
        size: 10.5,
        fill: theme.faint,
        anchor: "middle",
      });
    }

    if (run && packetSrc !== null && packetDst !== null) {
      const xStart = (xIndex.get(packetSrc) ?? 0) / xSegments;
      const yStart = (yIndex.get(packetDst) ?? 0) / ySegments;
      const cellW = plotW / xSegments;
      const cellH = plotH / ySegments;
      const cellX = plotX + xStart * plotW;
      const cellY = plotY + yStart * plotH;
      const pointX = cellX + cellW / 2;
      const pointY = cellY + cellH / 2;
      layer.append(
        svgEl("rect", {
          x: cellX,
          y: cellY,
          width: cellW,
          height: cellH,
          fill: theme.hotSoft,
          stroke: theme.hot,
          "stroke-width": 1,
          "stroke-dasharray": "3 2",
        }),
      );
      layer.append(
        svgEl("line", {
          x1: pointX,
          y1: plotY,
          x2: pointX,
          y2: plotBottom,
          stroke: theme.hot,
          "stroke-width": 0.8,
          "stroke-dasharray": "2 3",
          opacity: 0.55,
        }),
        svgEl("line", {
          x1: plotX,
          y1: pointY,
          x2: plotRight,
          y2: pointY,
          stroke: theme.hot,
          "stroke-width": 0.8,
          "stroke-dasharray": "2 3",
          opacity: 0.55,
        }),
        svgEl("circle", {
          cx: pointX,
          cy: pointY,
          r: 8,
          fill: "none",
          stroke: theme.hot,
          "stroke-width": 1,
          opacity: 0.55,
        }),
        svgEl("circle", {
          cx: pointX,
          cy: pointY,
          r: 4.5,
          fill: theme.hot,
          stroke: "#0a1119",
          "stroke-width": 1.5,
        }),
      );
      const labelAnchor: "start" | "middle" | "end" =
        pointX > plotRight - 46 ? "end" : pointX < plotX + 46 ? "start" : "middle";
      layer.append(
        haloText(pointX, plotBottom + 14, formatIpv4(packetSrc), {
          size: 9,
          mono: true,
          fill: theme.hot,
          anchor: labelAnchor,
        }),
        haloText(plotX + 4, pointY - 9, `dst ${formatIpv4(packetDst)}`, {
          size: 9,
          mono: true,
          fill: theme.hot,
          anchor: "start",
        }),
      );
    }

    addText(layer, plotRight, 426, "src →", { size: 10, fill: theme.faint, anchor: "end" });
    addText(layer, plotX, 120, "dst ↑", { size: 10, fill: theme.faint });
    addText(layer, 560, 442, "Rectangle = one rule's src × dst prefixes.", {
      size: 9.5,
      fill: theme.faint,
    });
    addText(layer, 560, 456, "Green = allow, red = deny; packet cell is amber.", {
      size: 9.5,
      fill: theme.faint,
    });
    addText(layer, 560, 470, "Axes are compressed, not linear address space.", {
      size: 9.5,
      fill: theme.faint,
    });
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

const APP_INFO = {
  code: "A2",
  name: "Packet Classifier",
  tagline: "Which rule wins for this packet?",
  summary:
    "Edit a firewall rule set, choose a classification engine, and watch a packet walk the rules in priority order to its highest-priority matching rule.",
  useCases:
    "Firewalls and software switches classify every packet against a priority-ordered five-tuple rule set over source, destination, protocol and ports. The winner is the highest-priority rule that matches all five fields, so both correctness and lookup cost matter at line rate. This workbench lets you edit rules, design a packet, and follow its classification step by step while every displayed answer stays tied to the real solver's classify() call.",
  solver: "PacketClassificationSolver",
} as const;

export const packetClassifierApp: AppDefinition = {
  id: "packet-classifier",
  ...APP_INFO,
  mount(host) {
    return mountPacketClassifier(host);
  },
};
