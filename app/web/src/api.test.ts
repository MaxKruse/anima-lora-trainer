import { expect, test } from "bun:test";
import { api, type Capabilities, type UpdateCheckView } from "./api";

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

test("updateCheck fetches the latest release comparison", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  let method = "";
  const payload: UpdateCheckView = {
    current_version: "1.0.0",
    latest_version: "1.1.0",
    update_available: true,
    url: "https://github.com/MaxKruse/anima-lora-trainer/releases/tag/v1.1.0",
    published_at: "2026-12-19T10:00:00Z",
    notes: "notes",
    checked_at: 1700000000,
    error: null,
  };
  globalThis.fetch = (async (
    input: string | URL | Request,
    init?: RequestInit,
  ) => {
    requested = String(input);
    method = init?.method ?? "GET";
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    const view = await api.updateCheck();
    expect(requested).toBe("/api/update-check");
    expect(method).toBe("GET");
    expect(view).toEqual(payload);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("openUrl posts the release URL", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  let method = "";
  let body = "";
  const url = "https://github.com/MaxKruse/anima-lora-trainer/releases/tag/v1.1.0";
  globalThis.fetch = (async (
    input: string | URL | Request,
    init?: RequestInit,
  ) => {
    requested = String(input);
    method = init?.method ?? "GET";
    body = String(init?.body ?? "");
    return new Response(JSON.stringify({ opened: url }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    const result = await api.openUrl(url);
    expect(requested).toBe("/api/open-url");
    expect(method).toBe("POST");
    expect(JSON.parse(body)).toEqual({ url });
    expect(result.opened).toBe(url);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("dataset URLs encode spaces and non-ASCII names and paths", async () => {
  const originalFetch = globalThis.fetch;
  const requested: string[] = [];
  globalThis.fetch = (async (input: string | URL | Request) => {
    requested.push(String(input));
    return new Response(JSON.stringify({}), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  const name = "Anima Studio Café データ";
  const encoded = "Anima%20Studio%20Caf%C3%A9%20%E3%83%87%E3%83%BC%E3%82%BF";
  const image = "img/写真 01.jpg";
  const encodedImage = "img%2F%E5%86%99%E7%9C%9F%2001.jpg";
  try {
    await api.dataset(name);
    await api.datasetImages(name);
    await api.datasetCaption(name, image);
    await api.validate(name, { training_type: "character", batch_size: 4 });
    expect(requested).toEqual([
      `/api/datasets/${encoded}`,
      `/api/datasets/${encoded}/images`,
      `/api/datasets/${encoded}/caption?p=${encodedImage}`,
      `/api/datasets/${encoded}/validate`,
    ]);
    expect(api.fileUrl(name, image)).toBe(
      `/api/datasets/${encoded}/file?p=${encodedImage}`,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("createDataset posts the new dataset name", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  let method = "";
  let body = "";
  globalThis.fetch = (async (
    input: string | URL | Request,
    init?: RequestInit,
  ) => {
    requested = String(input);
    method = init?.method ?? "GET";
    body = String(init?.body ?? "");
    return new Response(JSON.stringify({}), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    await api.createDataset("new set");
    expect(requested).toBe("/api/datasets");
    expect(method).toBe("POST");
    expect(JSON.parse(body)).toEqual({ name: "new set" });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("jobs polls the list without curves", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  globalThis.fetch = (async (input: string | URL | Request) => {
    requested = String(input);
    return new Response(JSON.stringify([]), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    const list = await api.jobs();
    expect(requested).toBe("/api/jobs?include_curves=false");
    expect(list).toEqual([]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("retryLowerBatch posts to the job retry route", async () => {
  const originalFetch = globalThis.fetch;
  let requested = "";
  let method = "";
  let body = "";
  const payload = {
    job_id: "train-new",
    batch_size: 2,
    previous_batch_size: 4,
  };
  globalThis.fetch = (async (
    input: string | URL | Request,
    init?: RequestInit,
  ) => {
    requested = String(input);
    method = init?.method ?? "GET";
    body = String(init?.body ?? "");
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  try {
    const result = await api.retryLowerBatch("train-old");
    expect(requested).toBe("/api/jobs/train-old/retry-lower");
    expect(method).toBe("POST");
    expect(JSON.parse(body)).toEqual({});
    expect(result).toEqual(payload);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
