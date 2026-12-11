/**
 * Runs a builder on deserialized input and reports any validation failure as a
 * `TypeError`, as the common serialization contract requires for malformed payloads.
 */
export function rebuildFromPayload<T>(build: () => T): T {
  try {
    return build();
  } catch (error) {
    if (error instanceof RangeError) {
      throw new TypeError(`invalid serialized payload: ${error.message}`);
    }
    throw error;
  }
}
