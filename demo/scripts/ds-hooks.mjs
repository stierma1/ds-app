/** Maps the demo's `@ds/*` alias onto the library source for Node's type stripping. */
const SRC = new URL("../../src/", import.meta.url).href;

export async function resolve(specifier, context, nextResolve) {
  if (specifier.startsWith("@ds/")) {
    return nextResolve(new URL(specifier.slice(4), SRC).href, context);
  }
  return nextResolve(specifier, context);
}
