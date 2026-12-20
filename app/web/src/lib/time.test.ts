import { describe, expect, test } from "bun:test";
import { formatRelativeTime } from "./time";

const NOW = 2_000_000_000;

describe("formatRelativeTime", () => {
  test("recent timestamps read just now", () => {
    expect(formatRelativeTime(NOW, NOW)).toBe("just now");
    expect(formatRelativeTime(NOW - 30, NOW)).toBe("just now");
    expect(formatRelativeTime(NOW - 59, NOW)).toBe("just now");
  });

  test("minutes, hours and days", () => {
    expect(formatRelativeTime(NOW - 60, NOW)).toBe("1m ago");
    expect(formatRelativeTime(NOW - 300, NOW)).toBe("5m ago");
    expect(formatRelativeTime(NOW - 3599, NOW)).toBe("59m ago");
    expect(formatRelativeTime(NOW - 3600, NOW)).toBe("1h ago");
    expect(formatRelativeTime(NOW - 3 * 3600 - 59 * 60, NOW)).toBe("3h ago");
    expect(formatRelativeTime(NOW - 86399, NOW)).toBe("23h ago");
    expect(formatRelativeTime(NOW - 86400, NOW)).toBe("1d ago");
    expect(formatRelativeTime(NOW - 2 * 86400 - 3600, NOW)).toBe("2d ago");
    expect(formatRelativeTime(NOW - 7 * 86400 + 1, NOW)).toBe("6d ago");
  });

  test("older timestamps fall back to a local absolute date", () => {
    const old = new Date(2025, 4, 3, 12, 0, 0).getTime() / 1000;
    expect(formatRelativeTime(old, old + 7 * 86400)).toBe("2025-05-03");
    expect(formatRelativeTime(old, old + 30 * 86400)).toBe("2025-05-03");
  });

  test("future timestamps clamp to just now and invalid input is unknown", () => {
    expect(formatRelativeTime(NOW + 500, NOW)).toBe("just now");
    expect(formatRelativeTime(Number.NaN, NOW)).toBe("unknown");
    expect(formatRelativeTime(NOW, Number.NaN)).toBe("unknown");
  });
});
