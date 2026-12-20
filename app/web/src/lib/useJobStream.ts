import { useCallback, useEffect, useRef, useState } from "react";
import { api, type JobView } from "../api";
import { JobStreamClient } from "./jobStream";
import {
  appendLogLines,
  isTerminalStatus,
  mergeJobView,
} from "./jobs";

const LOG_LINE_CAP = 2000;
const LOG_FLUSH_MS = 50;

export interface JobStreamState {
  live: JobView;
  logs: string[];
  streamClosed: boolean;
}

interface LogBuffer {
  logs: string[];
  setLogs: (lines: string[]) => void;
  resetLogs: () => void;
  queueLog: (line: string) => void;
  flushLogs: () => void;
  clearLogs: () => void;
}

type SetLive = (value: JobView | ((prev: JobView) => JobView)) => void;

interface StreamControls extends LogBuffer {
  setLive: SetLive;
  setStreamClosed: (closed: boolean) => void;
  terminalRef: { current: boolean };
}

function useLogBuffer(): LogBuffer {
  const [logs, setLogs] = useState<string[]>([]);
  const buffer = useRef<string[]>([]);
  const timer = useRef<number | null>(null);

  const clearTimer = useCallback(() => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
  }, []);

  const flushLogs = useCallback(() => {
    clearTimer();
    const batch = buffer.current;
    if (batch.length === 0) return;
    buffer.current = [];
    setLogs((prev) => appendLogLines(prev, batch, LOG_LINE_CAP));
  }, [clearTimer]);

  const clearLogs = useCallback(() => {
    clearTimer();
    buffer.current = [];
  }, [clearTimer]);

  const resetLogs = useCallback(() => setLogs([]), []);

  const queueLog = useCallback(
    (line: string) => {
      buffer.current.push(line);
      if (timer.current === null) {
        timer.current = window.setTimeout(() => {
          timer.current = null;
          flushLogs();
        }, LOG_FLUSH_MS);
      }
    },
    [flushLogs],
  );

  return { logs, setLogs, resetLogs, queueLog, flushLogs, clearLogs };
}

function useStreamConnection(job: JobView, controls: StreamControls): void {
  const {
    setLive,
    setStreamClosed,
    terminalRef,
    resetLogs,
    queueLog,
    flushLogs,
    clearLogs,
  } = controls;
  useEffect(() => {
    setLive(job);
    resetLogs();
    setStreamClosed(false);
    terminalRef.current = isTerminalStatus(job.status);
    const client = new JobStreamClient(job.id, {
      isTerminal: () => terminalRef.current,
      onOpen: () => setStreamClosed(false),
      onDisconnected: () => setStreamClosed(true),
      onEnd: () => {
        flushLogs();
        setStreamClosed(true);
      },
      onEvent: (event) => {
        if (event.type === "log") {
          queueLog(event.line);
          return;
        }
        if (isTerminalStatus(event.view.status)) terminalRef.current = true;
        setLive((prev) => mergeJobView(prev, event.view));
      },
    });
    client.start();
    return () => {
      client.stop();
      clearLogs();
    };
    // Reopen only when the shown job changes; job.id is the stream identity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id]);
}

function usePollFallback(
  job: JobView,
  streamClosed: boolean,
  controls: StreamControls,
): void {
  const { setLive, terminalRef } = controls;
  useEffect(() => {
    if (isTerminalStatus(job.status)) terminalRef.current = true;
    if (!streamClosed) return;
    setLive((prev) =>
      job.event_count >= prev.event_count ? mergeJobView(prev, job) : prev,
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job, streamClosed]);
}

function useDiskLogSeed(job: JobView, logs: LogBuffer): void {
  const { setLogs } = logs;
  useEffect(() => {
    if (!job.disk_job) return;
    let stale = false;
    api
      .jobLog(job.id)
      .then((result) => {
        if (!stale && result.lines.length > 0) setLogs(result.lines);
      })
      .catch(() => {});
    return () => {
      stale = true;
    };
  }, [job.id, job.disk_job]);
}

/** Live job view + batched log lines + SSE reconnect for one job. */
export function useJobStream(job: JobView): JobStreamState {
  const [live, setLive] = useState<JobView>(job);
  const [streamClosed, setStreamClosed] = useState(false);
  const terminalRef = useRef(isTerminalStatus(job.status));
  const logs = useLogBuffer();
  const controls: StreamControls = {
    ...logs,
    setLive,
    setStreamClosed,
    terminalRef,
  };
  usePollFallback(job, streamClosed, controls);
  useDiskLogSeed(job, logs);
  useStreamConnection(job, controls);
  return { live, logs: logs.logs, streamClosed };
}
