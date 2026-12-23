/**
 * Applications registry (A1-A9). These are not structure adapters and are deliberately kept
 * out of `src/structures/index.ts`, so `registryStats()` still counts the 198 structure pages.
 */
import { ipRouterApp } from "./ip-router.ts";
import { packetClassifierApp } from "./packet-classifier.ts";
import { webGraphApp } from "./web-graph.ts";
import { layoutApp } from "./layout.ts";
import { floorplanApp } from "./floorplan.ts";
import { graphicsApp } from "./graphics.ts";
import { gisApp } from "./gis.ts";
import { collisionApp } from "./collision.ts";
import { computationalGeometryApp } from "./computational-geometry.ts";
import type { AppDefinition } from "./types.ts";

export const APPS: readonly AppDefinition[] = [
  ipRouterApp,
  packetClassifierApp,
  webGraphApp,
  layoutApp,
  floorplanApp,
  graphicsApp,
  gisApp,
  collisionApp,
  computationalGeometryApp,
];

export const APP_BY_ID: ReadonlyMap<string, AppDefinition> = new Map(
  APPS.map((app) => [app.id, app]),
);
