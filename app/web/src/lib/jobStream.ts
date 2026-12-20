import { api, type JobView } from "../api";
import {
  classifyEventId,
  isTerminalStatus,
  streamReconnectDelay,
} from "./jobs";

export type JobStreamEvent =
  | { type: "log"; line: string }
  | { type: "status"; view: JobView };

export interface JobStreamCallbacks {
  onOpen: () => void;
  onEvent: (event: JobStreamEvent) => void;
  onDisconnected: () => void;
  /** The stream is over: done received, terminal status seen, or stopped. */
  onEnd: () => void;
  /** Whether the job already reached a terminal state (poll or SSE). */
  isTerminal: () => boolean;
}

export type EventSourceFactory = (url: string) => EventSource;

export interface JobStreamTimers {
  setTimeout: (fn: () => void, ms: number) => number;
  clearTimeout: (handle: number) => void;
}

const defaultSource: EventSourceFactory = (url) => new EventSource(url);

const defaultTimers: JobStreamTimers = {
  setTimeout: (fn, ms) => window.setTimeout(fn, ms),
  clearTimeout: (handle) => window.clearTimeout(handle),
};

/**
 * One job's SSE stream with cursor-based reconnect (0.15).
 *
 * Events carry id: <seq>; the client resumes with ?after=<last seq> after a
 * dropped connection (EventSource's own retry is disabled by closing the
 * source on error), with bounded backoff from streamReconnectDelay. The
 * cursor advances only on accepted events, so replays never duplicate log
 * lines. The stream stops on done, on a terminal status event, or when the
 * caller reports the job is terminal.
 */
export class JobStreamClient {
  private source: EventSource | null = null;
  private retryTimer: number | null = null;
  private lastSeq = 0;
  private attempt = 0;
  private stopped = false;

  constructor(
    private readonly jobId: string,
    private readonly callbacks: JobStreamCallbacks,
    private readonly createSource: EventSourceFactory = defaultSource,
    private readonly timers: JobStreamTimers = defaultTimers,
  ) {}

  start(): void {
    this.connect();
  }

  stop(): void {
    this.stopped = true;
    this.closeSource();
    this.clearRetry();
  }

  private connect(): void {
    if (this.stopped) return;
    this.closeSource();
    const source = this.createSource(
      api.jobStreamUrl(this.jobId, this.lastSeq),
    );
    this.source = source;
    source.onopen = () => {
      if (this.stopped || source !== this.source) return;
      this.attempt = 0;
      this.callbacks.onOpen();
    };
    source.onmessage = (message) => this.handleMessage(source, message);
    source.onerror = () => this.handleError(source);
  }

  private handleMessage(source: EventSource, message: MessageEvent): void {
    if (this.stopped || source !== this.source) return;
    this.attempt = 0;
    const gate = classifyEventId(this.lastSeq, message.lastEventId);
    this.lastSeq = gate.seq;
    if (!gate.accept) return;
    let raw: { type?: string; line?: unknown; view?: JobView };
    try {
      raw = JSON.parse(message.data) as typeof raw;
    } catch {
      return;
    }
    if (!raw || typeof raw !== "object") return;
    if (raw.type === "log" && typeof raw.line === "string") {
      this.callbacks.onEvent({ type: "log", line: raw.line });
    } else if (raw.type === "status" && raw.view) {
      this.callbacks.onEvent({ type: "status", view: raw.view });
      if (isTerminalStatus(raw.view.status)) this.finish();
    } else if (raw.type === "done") {
      this.finish();
    }
  }

  private handleError(source: EventSource): void {
    if (this.stopped || source !== this.source) return;
    this.closeSource();
    this.callbacks.onDisconnected();
    if (this.callbacks.isTerminal()) {
      this.stop();
      return;
    }
    this.scheduleReconnect();
  }

  private scheduleReconnect(): void {
    if (this.stopped || this.retryTimer !== null) return;
    const delay = streamReconnectDelay(this.attempt);
    this.attempt += 1;
    this.retryTimer = this.timers.setTimeout(() => {
      this.retryTimer = null;
      this.connect();
    }, delay);
  }

  private finish(): void {
    this.stop();
    this.callbacks.onEnd();
  }

  private closeSource(): void {
    if (this.source) {
      this.source.close();
      this.source = null;
    }
  }

  private clearRetry(): void {
    if (this.retryTimer !== null) {
      this.timers.clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
  }
}
