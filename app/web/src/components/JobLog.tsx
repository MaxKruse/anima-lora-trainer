import { useLayoutEffect, useRef, useState } from "react";

const FOLLOW_TOP_THRESHOLD = 8;

interface JobLogProps {
  logs: string[];
  streamClosed: boolean;
  disconnected: boolean;
  copied: boolean;
  onCopy: () => void;
}

/**
 * Job log pane with the newest line at the top and a viewport that grows with
 * the job detail. Following means staying at the top; scrolling down pauses it
 * until "Jump to newest".
 */
export default function JobLog({
  logs,
  streamClosed,
  disconnected,
  copied,
  onCopy,
}: JobLogProps) {
  const [follow, setFollow] = useState(true);
  const logRef = useRef<HTMLPreElement>(null);

  useLayoutEffect(() => {
    if (follow && logRef.current) logRef.current.scrollTop = 0;
  }, [logs, follow]);

  const jumpToNewest = () => {
    setFollow(true);
    if (logRef.current) logRef.current.scrollTop = 0;
  };

  const display = logs.length
    ? logs.slice().reverse().join("\n")
    : streamClosed
      ? "(no output)"
      : "(replaying output…)";

  return (
    <div className="panel flex min-h-[28rem] min-w-0 flex-col p-3">
      <div className="flex items-center gap-2">
        <div className="label">Log</div>
        {!follow && (
          <button className="btn btn-sm" onClick={jumpToNewest}>
            Jump to newest
          </button>
        )}
        <button
          className="btn btn-sm ml-auto"
          onClick={onCopy}
          disabled={logs.length === 0}
        >
          {copied ? "Copied" : "Copy log"}
        </button>
      </div>
      <pre
        ref={logRef}
        tabIndex={0}
        aria-label="Job log, newest first"
        onScroll={() => {
          const el = logRef.current;
          if (!el) return;
          const atTop = el.scrollTop <= FOLLOW_TOP_THRESHOLD;
          if (atTop !== follow) setFollow(atTop);
        }}
        className="mt-2 min-h-0 flex-1 overflow-auto whitespace-pre-wrap rounded bg-bg p-2 font-mono text-xs leading-relaxed text-fg"
      >
        {display}
      </pre>
      {disconnected && (
        <p className="mt-1 text-[11px] text-warn">
          live stream disconnected - refreshing from poll
        </p>
      )}
    </div>
  );
}
