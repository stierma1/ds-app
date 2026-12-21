/**
 * Demo shell: sidebar, hash routing, operation forms, live visualization, state panel.
 *
 * The shell knows nothing about individual structures. It reads `StructureGroup[]`
 * from ./structures/index.ts and renders whatever adapters are registered there.
 */
import {
  MODULES,
  MODULE_BY_ID,
  PHASES,
  WORKSTREAM_BY_ID,
  modulesByPhase,
} from "./registry/modules.ts";
import type { ModuleManifest, PhaseInfo, WorkstreamId } from "./registry/modules.ts";
import type {
  AnyStructure,
  ModuleId,
  MethodDescriptor,
  ParamDescriptor,
  SnapshotField,
  StaticMethodDescriptor,
} from "./registry/types.ts";
import { ALL_STRUCTURES, groupForModule, registryStats } from "./structures/index.ts";
import { badge, byId, errorMessage, hashString, htmlEl, panel } from "./ui/dom.ts";
import { formatResult, parseParam, preview } from "./ui/format.ts";
import type { FormattedResult } from "./ui/format.ts";
import type { ResultKind } from "./registry/types.ts";
import { APPS, APP_BY_ID } from "./apps/index.ts";
import type { AppDefinition, AppInstance } from "./apps/types.ts";
import "./apps/kit.css";

interface ActiveViz {
  def: AnyStructure;
  host: HTMLElement;
}

interface AppState {
  instances: Map<string, unknown>;
  seeds: Map<string, number>;
  selectedId: string | null;
  search: string;
  activeDef: AnyStructure | null;
  activeViz: ActiveViz | null;
  vizHost: HTMLElement | null;
  stateBody: HTMLElement | null;
  activeApp: AppInstance | null;
  activeAppId: string | null;
}

const state: AppState = {
  instances: new Map(),
  seeds: new Map(),
  selectedId: null,
  search: "",
  activeDef: null,
  activeViz: null,
  vizHost: null,
  stateBody: null,
  activeApp: null,
  activeAppId: null,
};

let fieldCounter = 0;
let vizObserver: ResizeObserver | null = null;
let lastVizWidth = 0;

/* -------------------------------------------------------------------------- */
/* Instance lifecycle                                                          */
/* -------------------------------------------------------------------------- */

function seedFor(id: string): number {
  const cached = state.seeds.get(id);
  if (cached !== undefined) return cached;
  const seed = hashString(id) || 1;
  state.seeds.set(id, seed);
  return seed;
}

function instanceFor(def: AnyStructure): unknown {
  const id = def.meta.id;
  if (!state.instances.has(id)) {
    state.instances.set(id, def.factory.create({ seed: seedFor(id) }));
  }
  return state.instances.get(id);
}

function resetInstance(def: AnyStructure): void {
  const id = def.meta.id;
  const existing = state.instances.get(id);
  if (existing !== undefined && def.factory.reset) {
    def.factory.reset(existing, { seed: seedFor(id) });
  } else {
    state.instances.delete(id);
    instanceFor(def);
  }
}

function disposeActiveViz(): void {
  vizObserver?.disconnect();
  vizObserver = null;
  if (!state.activeViz) return;
  try {
    state.activeViz.def.visualizer.dispose?.(state.activeViz.host);
  } catch {
    // A broken dispose must never block navigation.
  }
  state.activeViz = null;
}

function disposeActiveApp(): void {
  if (state.activeApp) {
    try {
      state.activeApp.dispose();
    } catch {
      // A broken dispose must never block navigation.
    }
  }
  state.activeApp = null;
  state.activeAppId = null;
}

/* -------------------------------------------------------------------------- */
/* Small utilities                                                             */
/* -------------------------------------------------------------------------- */

function asRecord(value: unknown): Record<string, unknown> {
  return value as Record<string, unknown>;
}

function callMethod(instance: unknown, name: string): unknown {
  const fn = asRecord(instance)[name];
  if (typeof fn !== "function") throw new Error(`${name}() is not available`);
  return (fn as (...args: unknown[]) => unknown).call(instance);
}

function phaseInfo(phase: number): PhaseInfo | undefined {
  return PHASES.find((item) => item.phase === phase);
}

function workstreamLabel(owner: WorkstreamId): string {
  return WORKSTREAM_BY_ID.get(owner)?.title ?? owner;
}

function structureHaystack(structure: AnyStructure): string {
  const meta = structure.meta;
  return [meta.id, meta.name, meta.family, meta.summary, meta.module, ...(meta.tags ?? [])]
    .join(" ")
    .toLowerCase();
}

function kindTone(kind: ResultKind): "accent" | "muted" | "hot" | "good" | "bad" {
  switch (kind) {
    case "number":
    case "list":
    case "map":
    case "set":
    case "entries":
      return "accent";
    case "boolean":
    case "custom":
      return "good";
    case "iterator":
    case "this":
      return "hot";
    case "void":
      return "muted";
    default:
      return "muted";
  }
}

/* -------------------------------------------------------------------------- */
/* Routing                                                                     */
/* -------------------------------------------------------------------------- */

interface ParsedHash {
  appId?: string;
  moduleId?: string;
  structureId?: string;
}

function readHash(): ParsedHash {
  const raw = location.hash.replace(/^#\/?/, "").trim();
  if (raw === "") return {};
  const parts = raw.split("/").filter(Boolean);
  if (parts[0] === "apps") return { appId: parts[1] ?? "" };
  const [, ...rest] = parts;
  return { moduleId: parts[0], structureId: rest[0] };
}

function writeHash(moduleId: string, structureId: string, replace = false): void {
  const hash = `#/${moduleId}/${structureId}`;
  if (location.hash === hash) return;
  if (replace) {
    history.replaceState(null, "", hash);
  } else {
    location.hash = hash;
  }
}

function writeAppHash(appId: string, replace = false): void {
  const hash = `#/apps/${appId}`;
  if (location.hash === hash) return;
  if (replace) {
    history.replaceState(null, "", hash);
  } else {
    location.hash = hash;
  }
}

function route(): void {
  const { appId, moduleId, structureId } = readHash();

  if (appId !== undefined) {
    const id = appId || APPS[0]?.id || "";
    const app = id ? APP_BY_ID.get(id) : undefined;
    if (app) {
      if (appId === "") writeAppHash(app.id, true);
      renderApp(app);
      return;
    }
    renderAppMissing(appId);
    return;
  }

  let def: AnyStructure | undefined;

  if (structureId) {
    def = ALL_STRUCTURES.find((item) => item.meta.id === structureId);
    if (def && moduleId && def.meta.module !== moduleId) def = undefined;
  }

  if (!def && moduleId) {
    const module = MODULE_BY_ID.get(moduleId as ModuleId);
    const group = groupForModule(moduleId);
    if (module && group) {
      if (group.structures.length > 0) {
        const first = group.structures[0];
        writeHash(group.module, first.meta.id, true);
        renderStructure(first);
        return;
      }
      renderPendingModule(module);
      return;
    }
  }

  if (def) {
    if (moduleId !== def.meta.module) writeHash(def.meta.module, def.meta.id, true);
    renderStructure(def);
    return;
  }

  if (ALL_STRUCTURES.length > 0) {
    const first = ALL_STRUCTURES[0];
    writeHash(first.meta.module, first.meta.id, true);
    renderStructure(first);
    return;
  }
  renderEmptyApp();
}

/* -------------------------------------------------------------------------- */
/* Page: application workbench                                                 */
/* -------------------------------------------------------------------------- */

function renderApp(app: AppDefinition): void {
  disposeActiveViz();
  disposeActiveApp();
  state.activeDef = null;
  state.selectedId = null;

  const page = htmlEl("div", { className: "page app-page" });
  const host = htmlEl("div", { className: "app-host" });
  page.append(host);
  const main = byId("main");
  main.replaceChildren(page);
  main.scrollTop = 0;

  let instance: AppInstance | null = null;
  try {
    instance = app.mount(host);
  } catch (error) {
    // An app owns its DOM; a mount failure must not take the shell down. The error is reported
    // in place and the previous app has already been disposed.
    host.replaceChildren(
      htmlEl("div", {
        className: "viz-error",
        text: `Application failed to mount — ${errorMessage(error)}`,
      }),
    );
    console.error(error);
  }
  state.activeApp = instance;
  state.activeAppId = app.id;

  byId("crumb").replaceChildren(
    htmlEl("a", { className: "crumb-link", text: "Applications", attrs: { href: "#/apps" } }),
    htmlEl("span", { className: "crumb-sep", text: "/" }),
    htmlEl("span", { className: "crumb-current", text: `${app.code} · ${app.name}` }),
  );
  byId("topbar-note").textContent = `Applications · ${app.code} · ${app.solver}`;
  document.title = `${app.code} ${app.name} · ds-app applications`;
  renderSidebar();
}

function renderAppMissing(appId: string): void {
  disposeActiveViz();
  disposeActiveApp();
  state.activeDef = null;
  state.selectedId = null;

  const page = htmlEl("div", { className: "page app-page" });
  page.append(
    htmlEl("header", { className: "page-head" }, [
      htmlEl("h1", { text: "Application not found" }),
      htmlEl("p", {
        className: "summary",
        text: `No workbench is registered for ${JSON.stringify(appId)}. The Applications list has the five available workbenches.`,
      }),
    ]),
  );
  const grid = htmlEl("div", { className: "pending-modules" });
  for (const app of APPS) {
    grid.append(
      htmlEl("a", { className: "pending-card", attrs: { href: `#/apps/${app.id}` } }, [
        htmlEl("span", { className: "pending-card-title", text: `${app.code} · ${app.name}` }),
        htmlEl("span", { className: "pending-card-count", text: app.solver }),
      ]),
    );
  }
  page.append(grid);
  byId("main").replaceChildren(page);
  byId("crumb").replaceChildren(htmlEl("span", { className: "crumb-current", text: "Applications" }));
  byId("topbar-note").textContent = "Applications";
  document.title = "Application not found · ds-app applications";
  renderSidebar();
}

/* -------------------------------------------------------------------------- */
/* Page: structure                                                             */
/* -------------------------------------------------------------------------- */

function renderStructure(def: AnyStructure): void {
  disposeActiveViz();
  disposeActiveApp();
  state.activeDef = def;
  state.selectedId = def.meta.id;

  const meta = def.meta;
  const module = MODULE_BY_ID.get(meta.module);
  const phase = phaseInfo(meta.phase);
  const instance = instanceFor(def);

  const page = htmlEl("div", { className: "page" });
  page.append(
    structureHeader(def),
    overviewSection(def, instance),
    liveSection(def),
    operationsSection(def),
  );
  const extras = extrasSection(def);
  if (extras) page.append(extras);
  page.append(apiSection(def));

  const main = byId("main");
  main.replaceChildren(page);
  main.scrollTop = 0;

  byId("crumb").replaceChildren(
    htmlEl("a", {
      className: "crumb-link",
      text: module?.title ?? meta.module,
      attrs: { href: `#/${meta.module}` },
    }),
    htmlEl("span", { className: "crumb-sep", text: "/" }),
    htmlEl("span", { className: "crumb-current", text: meta.name }),
  );
  byId("topbar-note").textContent = `${phase?.title ?? `Phase ${meta.phase}`} · ${module?.title ?? meta.module}`;
  document.title = `${meta.name} · ds-app visualizer`;

  state.vizHost = page.querySelector<HTMLElement>("#viz-host");
  state.stateBody = page.querySelector<HTMLElement>("#state-body");
  if (state.vizHost) {
    state.activeViz = { def, host: state.vizHost };
    lastVizWidth = state.vizHost.clientWidth;
    vizObserver = new ResizeObserver(() => {
      const width = state.vizHost?.clientWidth ?? 0;
      if (Math.abs(width - lastVizWidth) > 4) {
        lastVizWidth = width;
        refreshLive();
      }
    });
    vizObserver.observe(state.vizHost);
  }
  refreshLive();
  renderSidebar();
}

function structureHeader(def: AnyStructure): HTMLElement {
  const meta = def.meta;
  const module = MODULE_BY_ID.get(meta.module);
  const phase = phaseInfo(meta.phase);
  const header = htmlEl("header", { className: "page-head" });

  header.append(
    htmlEl("div", { className: "eyebrow" }, [
      htmlEl("span", { className: `phase-dot phase-${meta.phase}`, attrs: { "aria-hidden": "true" } }),
      htmlEl("span", {
        text: `${phase?.title ?? `Phase ${meta.phase}`} · ${module?.title ?? meta.module}`,
      }),
    ]),
  );

  const actions = htmlEl("div", { className: "head-actions" });
  const reset = htmlEl("button", {
    className: "btn btn-ghost",
    text: "Reset state",
    attrs: { type: "button", title: "Recreate the factory's initial instance" },
  });
  reset.addEventListener("click", () => {
    resetInstance(def);
    renderStructure(def);
  });
  actions.append(reset);

  const titleRow = htmlEl("div", { className: "title-row" }, [
    htmlEl("h1", { text: meta.name }),
    badge(meta.family, "accent"),
    badge(`phase ${meta.phase}`, "muted"),
    badge(`owner ${module?.owner ?? "?"}`, "muted"),
    actions,
  ]);
  header.append(titleRow, htmlEl("p", { className: "summary", text: meta.summary }));
  return header;
}

function overviewSection(def: AnyStructure, instance: unknown): HTMLElement {
  const meta = def.meta;
  const module = MODULE_BY_ID.get(meta.module);
  const phase = phaseInfo(meta.phase);
  const grid = htmlEl("div", { className: "overview" });

  const prose = panel("When to use it", { className: "prose-panel" });
  prose.body.append(htmlEl("p", { text: meta.useCases }));
  grid.append(prose.section);

  const facts = panel("At a glance", { className: "facts-panel" });
  const list = htmlEl("dl", { className: "facts" });
  const fact = (label: string, value: string, code = false): void => {
    list.append(
      htmlEl("div", { className: "fact" }, [
        htmlEl("dt", { text: label }),
        htmlEl("dd", {
          className: code ? "fact-code" : undefined,
          text: value,
        }),
      ]),
    );
  };
  fact("Module", module?.title ?? meta.module);
  fact("Phase", phase ? `${phase.phase} — ${phase.title.replace(/^Phase \d+ — /, "")}` : String(meta.phase));
  fact("Family", meta.family);
  fact("Registry id", meta.id, true);
  fact("Workstream", module ? `${module.owner} — ${workstreamLabel(module.owner)}` : "—");
  if (def.factory.initialState) fact("Initial state", def.factory.initialState);
  if (meta.tags?.length) fact("Tags", meta.tags.join(", "));
  let size: unknown;
  try {
    size = asRecord(instance).size;
  } catch {
    size = undefined;
  }
  if (typeof size === "number") fact("Current size", String(size));
  facts.body.append(list);
  grid.append(facts.section);
  return grid;
}

function liveSection(def: AnyStructure): HTMLElement {
  const grid = htmlEl("div", { className: "live-grid" });
  const viz = panel("Live state", {
    className: "viz-panel",
    aside: def.visualizer.view ?? "view",
  });

  if (def.visualizer.note) {
    viz.body.append(htmlEl("p", { className: "viz-note", text: def.visualizer.note }));
  }
  const host = htmlEl("div", {
    className: "viz-host",
    attrs: { id: "viz-host", role: "img", "aria-label": `${def.meta.name} visualization` },
  });
  viz.body.append(host);
  if (def.factory.initialState) {
    viz.body.append(
      htmlEl("p", { className: "viz-foot" }, [
        htmlEl("span", { className: "viz-foot-label", text: "Start:" }),
        htmlEl("span", { text: def.factory.initialState }),
      ]),
    );
  }

  const statePanel = panel("State", { className: "state-panel" });
  const stateBody = htmlEl("div", { className: "state-body", attrs: { id: "state-body" } });
  statePanel.body.append(stateBody);

  grid.append(viz.section, statePanel.section);
  return grid;
}

/* -------------------------------------------------------------------------- */
/* Live refresh: visualization + state                                         */
/* -------------------------------------------------------------------------- */

function refreshLive(): void {
  const def = state.activeDef;
  const host = state.vizHost;
  const body = state.stateBody;
  if (!def || !host || !body) return;

  let instance: unknown;
  try {
    instance = instanceFor(def);
  } catch (error) {
    // The factory itself failed. Never leave the previous drawing (or state) claiming to be the
    // current one: report the failure in place instead of throwing out of the render pass.
    host.replaceChildren(
      htmlEl("div", { className: "viz-error", text: `instance error — ${errorMessage(error)}` }),
    );
    body.replaceChildren(
      htmlEl("p", { className: "state-note", text: `No live instance: ${errorMessage(error)}` }),
    );
    return;
  }

  let snapshot: SnapshotField[] = [];
  try {
    snapshot = [...(def.deriveState?.(instance) ?? [])];
  } catch (error) {
    snapshot = [{ label: "deriveState()", value: errorMessage(error) }];
  }

  // The panel host persists across renders, so a visualizer that prepends a caption would stack
  // one more per pass. Drop last pass's top-level captions before painting: every visualizer
  // recreates its own caption on this pass, and captions nested inside persistent sub-parts are
  // left alone (they are the adapter's own slots).
  for (const child of Array.from(host.children)) {
    if (child.classList.contains("viz-caption")) child.remove();
  }

  try {
    def.visualizer.render(host, instance, { seed: seedFor(def.meta.id), snapshot });
  } catch (error) {
    host.replaceChildren(
      htmlEl("div", { className: "viz-error", text: `visualizer error — ${errorMessage(error)}` }),
    );
  }
  renderStatePanel(def, instance, snapshot, body);
}

function renderStatePanel(
  def: AnyStructure,
  instance: unknown,
  snapshot: readonly SnapshotField[],
  body: HTMLElement,
): void {
  body.replaceChildren();
  const mode = def.meta.state ?? "auto";

  if (snapshot.length > 0) {
    const derived = htmlEl("div", { className: "state-group" });
    derived.append(htmlEl("h3", { className: "state-group-title", text: "Derived" }));
    for (const field of snapshot) {
      derived.append(stateRow(field.label, field.value, field.hint));
    }
    body.append(derived);
  }

  if (mode !== "plain") {
    const record = asRecord(instance);
    const hasToArray = typeof record.toArray === "function";
    const hasSerialize = typeof record.serialize === "function";
    const hasIsEmpty = typeof record.isEmpty === "function";
    const hasValidate = typeof record.validate === "function";

    if (hasToArray || hasSerialize || hasIsEmpty) {
      const group = htmlEl("div", { className: "state-group" });
      group.append(htmlEl("h3", { className: "state-group-title", text: "Container" }));

      const size = record.size;
      if (typeof size === "number") group.append(stateRow("size", String(size)));

      if (mode !== "index" && hasIsEmpty) {
        try {
          group.append(stateRow("isEmpty()", String(callMethod(instance, "isEmpty"))));
        } catch (error) {
          group.append(stateRow("isEmpty()", errorMessage(error), "threw"));
        }
      }

      if (hasToArray) {
        try {
          const values = callMethod(instance, "toArray");
          group.append(stateRow("toArray()", preview(values), "fresh shallow copy"));
        } catch (error) {
          group.append(stateRow("toArray()", errorMessage(error), "threw"));
        }
      }

      if (hasValidate) {
        try {
          const result = callMethod(instance, "validate");
          group.append(
            stateRow("validate()", result === true ? "true" : String(result), "invariant check"),
          );
        } catch (error) {
          group.append(stateRow("validate()", errorMessage(error), "threw"));
        }
      }
      body.append(group);

      if (hasSerialize) {
        const serializeGroup = htmlEl("div", { className: "state-group" });
        serializeGroup.append(htmlEl("h3", { className: "state-group-title", text: "Serialized" }));
        try {
          const serialized = callMethod(instance, "serialize");
          serializeGroup.append(
            htmlEl("pre", { className: "state-pre", text: preview(serialized) }),
          );
        } catch (error) {
          serializeGroup.append(
            htmlEl("pre", { className: "state-pre is-error", text: errorMessage(error) }),
          );
        }
        body.append(serializeGroup);
      }
    } else if (mode === "auto") {
      body.append(
        htmlEl("p", {
          className: "state-note",
          text: "This structure is not a Container: it has no size/toArray/serialize surface. Only derived state is shown.",
        }),
      );
    }
  }

  if (body.childElementCount === 0) {
    body.append(htmlEl("p", { className: "state-note", text: "No state exposed by this adapter." }));
  }
}

function stateRow(label: string, value: string, hint?: string): HTMLElement {
  const row = htmlEl("div", { className: "state-row" });
  if (hint) row.title = hint;
  row.append(
    htmlEl("span", { className: "state-key", text: label }),
    htmlEl("span", { className: "state-val", text: value }),
  );
  return row;
}

/* -------------------------------------------------------------------------- */
/* Operations                                                                  */
/* -------------------------------------------------------------------------- */

function operationsSection(def: AnyStructure): HTMLElement {
  const total = def.methods.length + (def.statics?.length ?? 0);
  const ops = panel("Operations", {
    className: "ops-panel",
    aside: `${total} wired`,
  });
  ops.body.append(
    htmlEl("p", {
      className: "ops-hint",
      text: "Every public method is wired to the live instance. Inputs are parsed using each parameter's kind; thrown errors appear in the result box instead of breaking the page.",
    }),
  );

  if (def.statics?.length) {
    ops.body.append(htmlEl("h3", { className: "ops-subhead", text: "Static / factory" }));
    const grid = htmlEl("div", { className: "ops-grid" });
    for (const method of def.statics) grid.append(staticCard(def, method));
    ops.body.append(grid);
  }

  ops.body.append(htmlEl("h3", { className: "ops-subhead", text: "Instance methods" }));
  const grid = htmlEl("div", { className: "ops-grid" });
  for (const method of def.methods) grid.append(methodCard(def, method));
  ops.body.append(grid);
  return ops.section;
}

interface FieldControl {
  param: ParamDescriptor;
  root: HTMLElement;
  getRaw: () => string;
}

function buildField(param: ParamDescriptor): FieldControl {
  fieldCounter += 1;
  const id = `field-${fieldCounter}`;
  const root = htmlEl("label", {
    className: `field${param.required ? " is-required" : ""}`,
    attrs: { for: id },
  });
  const top = htmlEl("span", { className: "field-top" }, [
    htmlEl("span", { className: "field-name", text: param.name }),
    htmlEl("span", {
      className: "field-type",
      text: param.required ? param.type : `${param.type} · optional`,
    }),
  ]);
  root.append(top);

  let getRaw: () => string;
  const kind = param.kind ?? "string";

  if (kind === "enum") {
    const select = htmlEl("select", { className: "field-input", attrs: { id } });
    if (!param.required) {
      select.append(htmlEl("option", { text: "(default)", attrs: { value: "" } }));
    }
    for (const choice of param.choices ?? []) {
      select.append(htmlEl("option", { text: choice.label, attrs: { value: choice.value } }));
    }
    root.append(select);
    getRaw = () => select.value;
  } else if (kind === "boolean") {
    const input = htmlEl("input", {
      className: "field-check",
      attrs: { id, type: "checkbox" },
    });
    root.append(input);
    getRaw = () => (input.checked ? "true" : "");
  } else {
    const input = htmlEl("input", {
      className: "field-input",
      attrs: {
        id,
        type: "text",
        inputmode: kind === "number" || kind === "integer" ? "numeric" : undefined,
        placeholder:
          param.placeholder ??
          (param.default !== undefined ? `default: ${param.default}` : ""),
        title: param.description ?? "",
        autocomplete: "off",
        spellcheck: "false",
      },
    });
    root.append(input);
    getRaw = () => input.value;
  }

  if (param.description) {
    root.append(htmlEl("span", { className: "field-desc", text: param.description }));
  }
  return { param, root, getRaw };
}

function methodCard(def: AnyStructure, method: MethodDescriptor): HTMLElement {
  const card = htmlEl("article", {
    className: `method${method.runnable === false ? " is-disabled" : ""}`,
    attrs: { "data-method": method.name },
  });
  card.append(
    htmlEl("div", { className: "method-head" }, [
      htmlEl("code", { className: "method-sig", text: method.signature }),
      method.mutates ? badge("mutates", "hot") : null,
      method.returnsInstance ? badge("new instance", "good") : null,
    ].filter((node): node is HTMLElement => node !== null)),
    htmlEl("p", { className: "method-doc", text: method.doc }),
  );

  const controls = (method.params ?? []).map(buildField);
  if (controls.length > 0) {
    const fields = htmlEl("div", { className: "fields" });
    for (const control of controls) fields.append(control.root);
    card.append(fields);
  }

  const actions = htmlEl("div", { className: "method-actions" });
  const run = htmlEl("button", {
    className: "btn btn-run",
    text: "Run",
    attrs: { type: "button" },
  });
  if (method.runnable === false) run.disabled = true;
  actions.append(run);
  if (method.note) actions.append(htmlEl("span", { className: "method-note", text: method.note }));
  card.append(actions);

  const result = htmlEl("div", { className: "result" });
  result.hidden = true;
  card.append(result);

  const execute = (): void => {
    result.hidden = false;
    result.className = "result";
    let instance: unknown;
    try {
      instance = instanceFor(def);
    } catch (error) {
      showResultError(result, error);
      refreshLive();
      return;
    }
    let args: unknown[];
    try {
      args = controls.map((control) => parseParam(control.param, control.getRaw()));
    } catch (error) {
      showResultError(result, error);
      refreshLive();
      return;
    }
    let value: unknown;
    try {
      value = method.invoke(instance, args);
    } catch (error) {
      showResultError(result, error);
      // A throw still repaints: the live instance may have changed before it threw, and the shell
      // must not leave a drawing from an earlier successful operation on screen as if it were the
      // result of this one. The shell keeps no last-operation state of its own, so re-rendering
      // from the instance clears everything the shell owns; adapter-owned "last op" traces are
      // re-derived by the adapter on this same pass.
      refreshLive();
      return;
    }
    showResultValue(result, method, value, instance, def.meta.name);
    if (method.returnsInstance) attachMakeLive(result, value, def);
    refreshLive();
  };

  run.addEventListener("click", execute);
  for (const control of controls) {
    control.root.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !(event.target instanceof HTMLSelectElement)) {
        event.preventDefault();
        execute();
      }
    });
  }
  return card;
}

function staticCard(def: AnyStructure, method: StaticMethodDescriptor): HTMLElement {
  const card = htmlEl("article", { className: "method method-static" });
  card.append(
    htmlEl("div", { className: "method-head" }, [
      htmlEl("code", { className: "method-sig", text: method.signature }),
      badge("static", "muted"),
      method.returnsInstance ? badge("new instance", "good") : null,
    ].filter((node): node is HTMLElement => node !== null)),
    htmlEl("p", { className: "method-doc", text: method.doc }),
  );

  const controls = (method.params ?? []).map(buildField);
  if (controls.length > 0) {
    const fields = htmlEl("div", { className: "fields" });
    for (const control of controls) fields.append(control.root);
    card.append(fields);
  }

  const actions = htmlEl("div", { className: "method-actions" });
  const run = htmlEl("button", { className: "btn btn-run", text: "Run", attrs: { type: "button" } });
  actions.append(run);
  card.append(actions);

  const result = htmlEl("div", { className: "result" });
  result.hidden = true;
  card.append(result);

  const execute = (): void => {
    result.hidden = false;
    result.className = "result";
    let args: unknown[];
    try {
      args = controls.map((control) => parseParam(control.param, control.getRaw()));
    } catch (error) {
      showResultError(result, error);
      refreshLive();
      return;
    }
    let value: unknown;
    try {
      value = method.invoke(args);
    } catch (error) {
      showResultError(result, error);
      // Same rule as instance methods: a throw still repaints the live visualization.
      refreshLive();
      return;
    }
    const formatted: FormattedResult = method.formatResult
      ? { text: method.formatResult(value), kind: "custom", truncated: false }
      : formatResult(value, undefined, method.resultKind, { containerLabel: def.meta.name });
    renderResult(result, formatted);
    if (method.returnsInstance) attachMakeLive(result, value, def);
    refreshLive();
  };
  run.addEventListener("click", execute);
  for (const control of controls) {
    control.root.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !(event.target instanceof HTMLSelectElement)) {
        event.preventDefault();
        execute();
      }
    });
  }
  return card;
}

function showResultValue(
  result: HTMLElement,
  method: MethodDescriptor,
  value: unknown,
  instance: unknown,
  structureName: string,
): void {
  const formatted: FormattedResult = method.formatResult
    ? { text: method.formatResult(value, instance), kind: "custom", truncated: false }
    : formatResult(value, instance, method.resultKind, { containerLabel: structureName });
  renderResult(result, formatted);
}

function renderResult(result: HTMLElement, formatted: FormattedResult): void {
  result.replaceChildren(
    htmlEl("div", { className: "result-head" }, [
      htmlEl("span", { className: "result-label", text: "result" }),
      badge(formatted.kind, kindTone(formatted.kind)),
      formatted.truncated ? badge("truncated", "muted") : null,
    ].filter((node): node is HTMLElement => node !== null)),
    htmlEl("pre", { className: "result-text", text: formatted.text || "(empty)" }),
  );
}

function showResultError(result: HTMLElement, error: unknown): void {
  result.classList.add("is-error");
  result.replaceChildren(
    htmlEl("div", { className: "result-head" }, [
      htmlEl("span", { className: "result-label", text: "threw" }),
      badge("error", "bad"),
    ]),
    htmlEl("pre", { className: "result-text", text: errorMessage(error) }),
  );
}

/**
 * True when a returned value is itself a live structure the shell could adopt. Capability-based
 * and deliberately narrow — the four surfaces the registry actually returns instances with:
 * container-like `toArray()`, graph-like `vertices()`/`edges()`, prefix-code-like `codes()`.
 * Plain records, arrays, Maps/Sets and primitives are no-ops even if they carry other functions.
 */
export function isLiveInstance(value: unknown): boolean {
  if (typeof value !== "object" || value === null) return false;
  if (Array.isArray(value) || value instanceof Map || value instanceof Set) return false;
  const record = asRecord(value);
  return (
    typeof record.toArray === "function" ||
    typeof record.vertices === "function" ||
    typeof record.edges === "function" ||
    typeof record.codes === "function"
  );
}

function attachMakeLive(result: HTMLElement, value: unknown, def: AnyStructure): void {
  if (!isLiveInstance(value)) return;
  // Label from the registry name, never constructor.name: class names are minified in builds.
  const label = def.meta.name;
  const button = htmlEl("button", {
    className: "btn btn-small",
    text: "Use as live instance",
    attrs: {
      type: "button",
      title: `Replace the live instance with this returned ${label} (a new instance)`,
      "aria-label": `Use returned ${label} as the live instance`,
    },
  });
  button.addEventListener("click", () => {
    state.instances.set(def.meta.id, value);
    refreshLive();
    button.disabled = true;
    button.textContent = "Now live";
  });
  result.append(button);
}

/* -------------------------------------------------------------------------- */
/* Extras: complexity + caveats                                                */
/* -------------------------------------------------------------------------- */

function extrasSection(def: AnyStructure): HTMLElement | null {
  const meta = def.meta;
  if (!meta.complexity?.length && !meta.caveats?.length) return null;
  const grid = htmlEl("div", { className: "extras" });

  if (meta.complexity?.length) {
    const panelParts = panel("Complexity", { className: "complexity-panel" });
    const table = htmlEl("table", { className: "complexity-table" });
    table.append(
      htmlEl("thead", {}, [
        htmlEl("tr", {}, [
          htmlEl("th", { text: "Operation" }),
          htmlEl("th", { text: "Bound" }),
          htmlEl("th", { text: "Notes" }),
        ]),
      ]),
    );
    const tbody = htmlEl("tbody");
    for (const row of meta.complexity) {
      tbody.append(
        htmlEl("tr", {}, [
          htmlEl("td", { className: "op-cell", text: row.operation }),
          htmlEl("td", {}, [htmlEl("code", { className: "bound", text: row.bound })]),
          htmlEl("td", { className: "note-cell", text: row.note ?? "" }),
        ]),
      );
    }
    table.append(tbody);
    panelParts.body.append(table);
    grid.append(panelParts.section);
  }

  if (meta.caveats?.length) {
    const panelParts = panel("Caveats", { className: "caveats-panel" });
    const list = htmlEl("ul", { className: "caveat-list" });
    for (const caveat of meta.caveats) list.append(htmlEl("li", { text: caveat }));
    panelParts.body.append(list);
    grid.append(panelParts.section);
  }
  return grid;
}

/* -------------------------------------------------------------------------- */
/* API reference                                                               */
/* -------------------------------------------------------------------------- */

function apiSection(def: AnyStructure): HTMLElement {
  const details = htmlEl("details", {
    className: "panel api-panel",
    attrs: { id: "api-reference" },
  });
  details.open = true;
  details.append(
    htmlEl("summary", { className: "api-summary" }, [
      htmlEl("span", { className: "api-title", text: "API reference" }),
      htmlEl("span", {
        className: "panel-aside",
        text: `${def.methods.length} instance · ${def.statics?.length ?? 0} static`,
      }),
    ]),
  );

  const body = htmlEl("div", { className: "api-body" });
  const addRow = (
    signature: string,
    doc: string,
    params: readonly ParamDescriptor[] | undefined,
    isStatic: boolean,
  ): void => {
    const row = htmlEl("div", { className: "api-row" });
    const sig = htmlEl("div", { className: "api-sig" }, [
      htmlEl("code", { text: signature }),
      isStatic ? badge("static", "muted") : badge("instance", "muted"),
    ]);
    row.append(sig, htmlEl("p", { className: "api-doc", text: doc }));
    if (params?.length) {
      row.append(
        htmlEl("div", { className: "api-params" }, [
          htmlEl("span", { className: "api-params-label", text: "params" }),
          htmlEl("span", {
            text: params
              .map(
                (param) =>
                  `${param.name}: ${param.type}${param.required ? "" : "?"}${param.description ? ` — ${param.description}` : ""}`,
              )
              .join("  ·  "),
          }),
        ]),
      );
    }
    body.append(row);
  };

  for (const method of def.statics ?? []) {
    addRow(method.signature, method.doc, method.params, true);
  }
  for (const method of def.methods) {
    addRow(method.signature, method.doc, method.params, false);
  }
  details.append(body);
  return details;
}

/* -------------------------------------------------------------------------- */
/* Page: pending module / empty app                                            */
/* -------------------------------------------------------------------------- */

function renderPendingModule(module: ModuleManifest): void {
  disposeActiveViz();
  disposeActiveApp();
  state.activeDef = null;
  state.selectedId = null;
  const group = groupForModule(module.id);
  const owner = WORKSTREAM_BY_ID.get(module.owner);
  const phase = phaseInfo(module.phase);
  const page = htmlEl("div", { className: "page pending-page" });

  page.append(
    htmlEl("header", { className: "page-head" }, [
      htmlEl("div", { className: "eyebrow" }, [
        htmlEl("span", { className: `phase-dot phase-${module.phase}`, attrs: { "aria-hidden": "true" } }),
        htmlEl("span", { text: `${phase?.title ?? `Phase ${module.phase}`} · queued` }),
      ]),
      htmlEl("div", { className: "title-row" }, [
        htmlEl("h1", { text: module.title }),
        badge(`target ${module.expected}`, "muted"),
        badge(`owner ${module.owner}`, "hot"),
      ]),
      htmlEl("p", { className: "summary", text: module.blurb }),
    ]),
  );

  const pending = panel("Not built yet", { className: "pending-panel" });
  pending.body.append(
    htmlEl("p", {
      text: `This module is queued for workstream ${module.owner} — ${owner?.title ?? "unassigned"}. Target: ${module.expected} structures; currently registered: ${group?.structures.length ?? 0}.`,
    }),
    htmlEl("p", {
      text: "The owning builder adds adapter files under demo/src/structures/" + module.id + "/ and registers them in that directory's index.ts. The shell picks them up with no other changes.",
    }),
    htmlEl("p", {}, [
      htmlEl("span", { text: "Reference pattern: " }),
      htmlEl("a", {
        className: "text-link",
        text: "demo/src/structures/lists/array-list.ts",
        attrs: { href: "#/lists/array-list" },
      }),
      htmlEl("span", { text: " (live ArrayList demo)." }),
    ]),
  );
  page.append(pending.section);

  const groupGrid = htmlEl("div", { className: "pending-modules" });
  for (const sibling of MODULES.filter((item) => item.phase === module.phase)) {
    const siblingGroup = groupForModule(sibling.id);
    const count = siblingGroup?.structures.length ?? 0;
    groupGrid.append(
      htmlEl("a", {
        className: `pending-card${count > 0 ? " is-ready" : ""}`,
        attrs: { href: `#/${sibling.id}` },
      }, [
        htmlEl("span", { className: "pending-card-title", text: sibling.title }),
        htmlEl("span", {
          className: "pending-card-count",
          text: `${count}/${sibling.expected}`,
        }),
      ]),
    );
  }
  page.append(
    htmlEl("section", { className: "panel" }, [
      htmlEl("div", { className: "panel-head" }, [htmlEl("h2", { text: "Elsewhere in this phase" })]),
      htmlEl("div", { className: "panel-body" }, [groupGrid]),
    ]),
  );

  const main = byId("main");
  main.replaceChildren(page);
  main.scrollTop = 0;
  byId("crumb").replaceChildren(
    htmlEl("span", { className: "crumb-current", text: module.title }),
  );
  byId("topbar-note").textContent = `${phase?.title ?? `Phase ${module.phase}`} · queued for ${module.owner}`;
  document.title = `${module.title} · ds-app visualizer`;
  renderSidebar();
}

function renderEmptyApp(): void {
  disposeActiveViz();
  disposeActiveApp();
  state.activeDef = null;
  const page = htmlEl("div", { className: "page" }, [
    htmlEl("h1", { text: "No structures registered" }),
    htmlEl("p", {
      className: "summary",
      text: "The registry is empty. Add an adapter to demo/src/structures/lists/array-list.ts and register it in demo/src/structures/lists/index.ts.",
    }),
  ]);
  byId("main").replaceChildren(page);
  renderSidebar();
}

/* -------------------------------------------------------------------------- */
/* Sidebar                                                                     */
/* -------------------------------------------------------------------------- */

function appHaystack(app: AppDefinition): string {
  return [app.id, app.code, app.name, app.tagline, app.summary, app.solver]
    .join(" ")
    .toLowerCase();
}

function appsSection(query: string): HTMLElement | null {
  const matching = APPS.filter((app) => !query || appHaystack(app).includes(query));
  if (matching.length === 0) return null;
  const section = htmlEl("section", {
    className: "nav-apps",
    attrs: { "aria-label": "Applications" },
  });
  const head = htmlEl("div", { className: "nav-apps-head" });
  head.append(
    htmlEl("span", { className: "nav-apps-title", text: "Applications" }),
    htmlEl("span", { className: "nav-apps-count", text: "A1–A5" }),
  );
  section.append(head);
  for (const app of matching) {
    const active = state.activeAppId === app.id;
    const button = htmlEl("button", {
      className: `nav-app${active ? " is-active" : ""}`,
      attrs: { type: "button", title: `${app.code} · ${app.solver} — ${app.tagline}` },
    });
    button.append(
      htmlEl("span", { className: "nav-app-code", text: app.code }),
      htmlEl("span", { className: "nav-app-name", text: app.name }),
    );
    button.addEventListener("click", () => {
      closeSidebar();
      if (state.activeAppId === app.id) renderApp(app);
      else writeAppHash(app.id);
    });
    section.append(button);
  }
  return section;
}

function renderSidebar(): void {
  const nav = byId("nav");
  nav.replaceChildren();
  const query = state.search.trim().toLowerCase();
  const appsNav = appsSection(query);
  if (appsNav) nav.append(appsNav);
  let visibleModules = 0;

  for (const { phase, modules } of modulesByPhase()) {
    const phaseBlock = htmlEl("div", { className: "nav-phase" });
    const items = htmlEl("div", { className: "nav-phase-items" });
    let visibleInPhase = 0;

    for (const module of modules) {
      const group = groupForModule(module.id);
      const structures = group?.structures ?? [];
      const moduleMatch =
        !query ||
        `${module.title} ${module.id} ${module.blurb}`.toLowerCase().includes(query);
      const matches = structures.filter(
        (structure) => moduleMatch || structureHaystack(structure).includes(query),
      );
      if (query && matches.length === 0 && !moduleMatch) continue;
      visibleInPhase += 1;
      items.append(moduleRow(module, structures, matches, query));
    }

    if (visibleInPhase === 0) continue;
    visibleModules += visibleInPhase;
    phaseBlock.append(
      htmlEl("div", { className: "nav-phase-title" }, [
        htmlEl("span", { className: `phase-dot phase-${phase.phase}`, attrs: { "aria-hidden": "true" } }),
        htmlEl("span", { text: phase.title }),
      ]),
      items,
    );
    nav.append(phaseBlock);
  }

  if (visibleModules === 0 && !appsNav) {
    nav.append(
      htmlEl("div", {
        className: "nav-empty",
        text: `No structures or applications match “${state.search.trim()}”.`,
      }),
    );
  }

  const stats = registryStats();
  const coverage = byId("coverage");
  coverage.replaceChildren(
    htmlEl("div", { className: "coverage-row" }, [
      htmlEl("span", { className: "coverage-label", text: "coverage" }),
      htmlEl("span", {
        className: "coverage-value",
        text: `${stats.registered} / ${stats.expected}`,
      }),
    ]),
    htmlEl("div", { className: "coverage-bar", attrs: { role: "progressbar" } }, [
      htmlEl("span", {
        className: "coverage-fill",
        attrs: {
          style: `width:${Math.min(100, Math.round((stats.registered / Math.max(1, stats.expected)) * 100))}%`,
        },
      }),
    ]),
  );
}

function moduleRow(
  module: ModuleManifest,
  structures: readonly AnyStructure[],
  matches: readonly AnyStructure[],
  query: string,
): HTMLElement {
  const row = htmlEl("section", {
    className: `nav-module${structures.length === 0 ? " is-pending" : ""}`,
  });
  const done = structures.length >= module.expected;
  const head = htmlEl("div", { className: "nav-module-head" }, [
    htmlEl("span", { className: "nav-module-title", text: module.title }),
    htmlEl("span", {
      className: `nav-count${done ? " is-done" : ""}`,
      text: `${structures.length}/${module.expected}`,
      attrs: { title: `${module.owner} · ${module.blurb}` },
    }),
  ]);
  row.append(head);

  if (structures.length === 0) {
    row.append(
      htmlEl("div", { className: "nav-pending", text: `queued · ${module.owner}` }),
    );
    return row;
  }

  for (const structure of query ? matches : structures) {
    const active = structure.meta.id === state.selectedId;
    const button = htmlEl("button", {
      className: `nav-item${active ? " is-active" : ""}`,
      attrs: {
        type: "button",
        "data-structure": structure.meta.id,
        title: structure.meta.summary,
      },
    });
    button.append(
      htmlEl("span", { className: "nav-item-name", text: structure.meta.name }),
      htmlEl("span", { className: "nav-item-family", text: structure.meta.family }),
    );
    button.addEventListener("click", () => {
      closeSidebar();
      if (state.selectedId === structure.meta.id) {
        renderStructure(structure);
      } else {
        writeHash(structure.meta.module, structure.meta.id);
      }
    });
    row.append(button);
  }
  return row;
}

/* -------------------------------------------------------------------------- */
/* Chrome                                                                      */
/* -------------------------------------------------------------------------- */

function closeSidebar(): void {
  document.body.classList.remove("sidebar-open");
}

function toggleSidebar(): void {
  document.body.classList.toggle("sidebar-open");
}

function wireChrome(): void {
  const search = byId<HTMLInputElement>("search");
  search.value = state.search;
  search.addEventListener("input", () => {
    state.search = search.value;
    renderSidebar();
  });

  byId("menu-toggle").addEventListener("click", toggleSidebar);
  byId("scrim").addEventListener("click", closeSidebar);

  window.addEventListener("keydown", (event) => {
    const target = event.target;
    const typing =
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement;
    if (event.key === "/" && !typing) {
      event.preventDefault();
      search.focus();
      search.select();
    }
    if (event.key === "Escape" && document.activeElement === search) {
      search.value = "";
      state.search = "";
      renderSidebar();
      search.blur();
    }
  });

  window.addEventListener("hashchange", route);

  // Additive hook: a visualizer that mutates the live instance outside a shell action (the
  // kinetic time sliders are the first user) dispatches `dsh:viz-refresh` on its viz host. The
  // shell then re-runs the full live refresh, so the State panel is re-derived in step with the
  // drawing instead of staying frozen at the previous slice. `preventDefault()` marks the event
  // handled, letting the dispatcher skip its viz-only fallback repaint.
  window.addEventListener("dsh:viz-refresh", (event) => {
    event.preventDefault();
    refreshLive();
  });
}

export function startApp(): void {
  const stats = registryStats();
  byId("topbar-note").textContent = `${MODULES.length} modules · ${stats.registered} structures registered`;
  wireChrome();
  route();
}
