import { describe, expect, test } from "bun:test";
import { loadStored, saveStored, type KeyValueStorage } from "./storage";

function memoryStorage(): KeyValueStorage {
  const map = new Map<string, string>();
  return {
    getItem: (key) => map.get(key) ?? null,
    setItem: (key, value) => void map.set(key, value),
    removeItem: (key) => void map.delete(key),
  };
}

describe("stored drafts", () => {
  test("round-trips JSON values", () => {
    const storage = memoryStorage();
    saveStored("draft", { a: 1 }, storage);
    expect(loadStored("draft", { a: 0 }, storage)).toEqual({ a: 1 });
  });

  test("falls back on missing or corrupt values", () => {
    const storage = memoryStorage();
    expect(loadStored("missing", "fallback", storage)).toBe("fallback");
    storage.setItem("bad", "{not json");
    expect(loadStored("bad", "fallback", storage)).toBe("fallback");
  });

  test("works without any storage", () => {
    expect(loadStored("key", 7, null)).toBe(7);
    expect(() => saveStored("key", 7, null)).not.toThrow();
  });
});
