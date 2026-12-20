import { describe, expect, test } from "bun:test";
import type { JobView } from "../api";
import { JobStreamClient, type JobStreamEvent } from "./jobStream";

const view = (patch: Partial<JobView> = {}): JobView => ({
  id: "job-1",
  kind: "train",
  label: "Demo",
  dataset: "demo",
  training_type: "character",
  status: "running",
  started_at: 100,
  finished_at: null,
  runs: [],
  loss: [],
  lr: [],
  exit_code: null,
  error: null,
  disk_job: false,
  event_count: 1,
  ...patch,
});

class FakeSource {
  closed = false;
  onopen: (() => void) | null = null;
  onmessage: ((message: { lastEventId: string; data: string }) => void) | null =
    null;
  onerror: (() => void) | null = null;

  constructor(readonly url: string) {}

  close() {
    this.closed = true;
  }

  open() {
    this.onopen?.();
  }

  message(id: string, payload: unknown) {
    this.onmessage?.({ lastEventId: id, data: JSON.stringify(payload) });
  }

  fail() {
    this.onerror?.();
  }
}

function setup(options: { terminal?: boolean } = {}) {
  const sources: FakeSource[] = [];
  const events: JobStreamEvent[] = [];
  const calls = { open: 0, disconnected: 0, end: 0 };
  const scheduled: { id: number; ms: number; fn: () => void }[] = [];
  let nextTimer = 1;
  let terminal = options.terminal ?? false;
  const timers = {
    setTimeout: (fn: () => void, ms: number) => {
      const id = nextTimer++;
      scheduled.push({ id, ms, fn });
      return id;
    },
    clearTimeout: (id: number) => {
      const index = scheduled.findIndex((timer) => timer.id === id);
      if (index >= 0) scheduled.splice(index, 1);
    },
  };
  const client = new JobStreamClient(
    "job-1",
    {
      onOpen: () => {
        calls.open += 1;
      },
      onEvent: (event) => {
        events.push(event);
      },
      onDisconnected: () => {
        calls.disconnected += 1;
      },
      onEnd: () => {
        calls.end += 1;
      },
      isTerminal: () => terminal,
    },
    (url) => {
      const source = new FakeSource(url);
      sources.push(source);
      return source as unknown as EventSource;
    },
    timers,
  );
  return {
    client,
    sources,
    events,
    calls,
    scheduled,
    setTerminal: (value: boolean) => {
      terminal = value;
    },
  };
}

describe("job SSE stream reconnect", () => {
  test("streams events and drops replayed ids", () => {
    const { client, sources, events } = setup();
    client.start();
    expect(sources[0].url).toBe("/api/jobs/job-1/stream?after=0");

    sources[0].message("1", { type: "log", line: "one" });
    sources[0].message("1", { type: "log", line: "one" });
    sources[0].message("2", { type: "log", line: "two" });

    expect(events).toEqual([
      { type: "log", line: "one" },
      { type: "log", line: "two" },
    ]);
  });

  test("reconnects after the last id with growing backoff", () => {
    const { client, sources, scheduled, calls } = setup();
    client.start();
    sources[0].message("3", { type: "log", line: "a" });
    sources[0].fail();

    expect(sources[0].closed).toBe(true);
    expect(calls.disconnected).toBe(1);
    expect(scheduled.map((timer) => timer.ms)).toEqual([500]);

    scheduled.shift()!.fn();
    expect(sources.length).toBe(2);
    expect(sources[1].url).toBe("/api/jobs/job-1/stream?after=3");

    sources[1].fail();
    expect(scheduled.map((timer) => timer.ms)).toEqual([1000]);

    scheduled.shift()!.fn();
    expect(sources[2].url).toBe("/api/jobs/job-1/stream?after=3");

    sources[2].open();
    expect(calls.open).toBe(1);
    sources[2].message("4", { type: "log", line: "b" });
    sources[2].fail();
    expect(scheduled.map((timer) => timer.ms)).toEqual([500]);

    scheduled.shift()!.fn();
    expect(sources.length).toBe(4);
    expect(sources[3].url).toBe("/api/jobs/job-1/stream?after=4");
  });

  test("does not retry once the job is terminal", () => {
    const { client, sources, scheduled, calls } = setup({ terminal: true });
    client.start();
    sources[0].fail();

    expect(calls.disconnected).toBe(1);
    expect(calls.end).toBe(0);
    expect(sources[0].closed).toBe(true);
    expect(scheduled.length).toBe(0);
  });

  test("done ends the stream and closes without retry", () => {
    const { client, sources, scheduled, calls } = setup();
    client.start();
    sources[0].message("2", { type: "done", status: "completed" });

    expect(calls.end).toBe(1);
    expect(sources[0].closed).toBe(true);
    expect(scheduled.length).toBe(0);
    sources[0].fail();
    expect(calls.disconnected).toBe(0);
  });

  test("a terminal status event ends the stream", () => {
    const { client, sources, events, calls } = setup();
    client.start();
    sources[0].message("5", {
      type: "status",
      view: view({ status: "failed", finished_at: 5 }),
    });

    expect(events.length).toBe(1);
    expect(events[0].type).toBe("status");
    expect(calls.end).toBe(1);
    expect(sources[0].closed).toBe(true);
  });

  test("stop cancels a pending reconnect", () => {
    const { client, sources, scheduled } = setup();
    client.start();
    sources[0].fail();
    expect(scheduled.length).toBe(1);

    client.stop();
    expect(scheduled.length).toBe(0);
    expect(sources.length).toBe(1);
  });
});
