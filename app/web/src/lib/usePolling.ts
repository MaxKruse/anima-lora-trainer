import { useEffect, useRef } from "react";

/**
 * Call `fn` immediately and every `intervalMs`, pausing while the page is
 * hidden (a background window should not hammer the backend).
 */
export function usePolling(fn: () => void, intervalMs: number): void {
  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    const run = () => {
      if (!document.hidden) fnRef.current();
    };
    run();
    const timer = setInterval(run, intervalMs);
    document.addEventListener("visibilitychange", run);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", run);
    };
  }, [intervalMs]);
}
