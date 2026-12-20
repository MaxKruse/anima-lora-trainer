import { describe, expect, test } from "bun:test";
import { LatestGate } from "./latest";

describe("LatestGate", () => {
  test("only the newest request token is current", () => {
    const gate = new LatestGate();
    const first = gate.next();
    const second = gate.next();
    expect(gate.isCurrent(first)).toBe(false);
    expect(gate.isCurrent(second)).toBe(true);
  });

  test("invalidate makes the in-flight token stale", () => {
    const gate = new LatestGate();
    const token = gate.next();
    gate.invalidate();
    expect(gate.isCurrent(token)).toBe(false);
  });
});
