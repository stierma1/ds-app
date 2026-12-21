/**
 * Contract for the five Applications workbenches (A1-A5).
 *
 * Unlike the structure adapters, an app owns its entire interactive surface: it receives a
 * mount host and builds its own scenario controls, stage, transport, inspector and log. The
 * shell only routes to it and calls `dispose()` when the user navigates away.
 */
export interface AppInstance {
  /** Stop timers, observers and any other resources owned by the mounted app. */
  dispose(): void;
}

export interface AppDefinition {
  /** URL id, used as `#/apps/<id>`. */
  readonly id: string;
  /** Short course code shown in the sidebar and workbench header, for example `"A1"`. */
  readonly code: string;
  readonly name: string;
  /** One-line promise shown under the title. */
  readonly tagline: string;
  /** Two or three sentences describing the interactive workbench. */
  readonly summary: string;
  /** A real 3-6 sentence use-case paragraph: who solves this problem and why it matters. */
  readonly useCases: string;
  /** Primary library entry point, for example `"IpRoutingSolver"`. */
  readonly solver: string;
  /** Build the complete workbench inside `host` and return its lifecycle handle. */
  mount(host: HTMLElement): AppInstance;
}
