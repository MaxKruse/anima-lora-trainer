import { expect, test } from "bun:test";
import { api } from "./api";

test("saveCaption posts the encoded image path and empty deletion value", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  let method = "";
  let body = "";
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    requested = String(input);
    method = init?.method ?? "GET";
    body = String(init?.body ?? "");
    return new Response(JSON.stringify({ caption: null }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    await api.saveCaption("my data", "img/a b.jpg", "");
    expect(requested).toBe("/api/datasets/my%20data/caption?p=img%2Fa%20b.jpg");
    expect(method).toBe("POST");
    expect(JSON.parse(body)).toEqual({ caption: "" });
  } finally {
    globalThis.fetch = originalFetch;
  }
});
