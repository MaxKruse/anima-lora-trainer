import { expect, test } from "bun:test";
import { api, type Capabilities } from "./api";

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

test("capabilities fetches the backend capability snapshot", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  const payload: Capabilities = {
    sidecars: { download: true, enhance: false },
    missing: ["enhance"],
    sidecars_dir: "/app/bin",
  };
  globalThis.fetch = (async (input: string | URL | Request) => {
    requested = String(input);
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    const caps = await api.capabilities();
    expect(requested).toBe("/api/capabilities");
    expect(caps).toEqual(payload);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("openFolder encodes the optional subfolder", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  globalThis.fetch = (async (input: string | URL | Request) => {
    requested = String(input);
    return new Response(JSON.stringify({ opened: "sample/img" }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    await api.openFolder("my data", "img/sub");
    expect(requested).toBe("/api/datasets/my%20data/open?p=img%2Fsub");
  } finally {
    globalThis.fetch = originalFetch;
  }
});
