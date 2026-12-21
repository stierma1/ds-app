/**
 * Applications registry (A1-A5). These are not structure adapters and are deliberately kept
 * out of `src/structures/index.ts`, so `registryStats()` still counts the 198 structure pages.
 */
import { ipRouterApp } from "./ip-router.ts";
import { packetClassifierApp } from "./packet-classifier.ts";
import { webGraphApp } from "./web-graph.ts";
import { layoutApp } from "./layout.ts";
import { floorplanApp } from "./floorplan.ts";
import type { AppDefinition } from "./types.ts";

export const APPS: readonly AppDefinition[] = [
  ipRouterApp,
  packetClassifierApp,
  webGraphApp,
  layoutApp,
  floorplanApp,
];

export const APP_BY_ID: ReadonlyMap<string, AppDefinition> = new Map(
  APPS.map((app) => [app.id, app]),
);
