import { describe, expect, test } from "bun:test";
import { ApiError, readableError } from "./errors";

describe("readableError", () => {
  test("extracts FastAPI detail strings", () => {
    const error = new ApiError(400, JSON.stringify({ detail: "dataset not validated" }));
    expect(readableError(error)).toBe("dataset not validated");
  });

  test("extracts validation detail arrays", () => {
    const error = new ApiError(
      422,
      JSON.stringify({ detail: [{ loc: ["body", "runs"], msg: "Field required" }] }),
    );
    expect(readableError(error)).toBe("runs: Field required");
  });

  test("falls back to plain response text", () => {
    expect(readableError(new ApiError(500, "trainer unavailable"))).toBe("trainer unavailable");
  });
});
