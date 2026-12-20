/**
 * Relative time for dataset cards ("just now", "5m ago", "3h ago",
 * "2d ago"); timestamps a week or older fall back to a local YYYY-MM-DD
 * date. Future timestamps (clock skew) clamp to "just now".
 */
export function formatRelativeTime(
  epochSeconds: number,
  nowSeconds: number,
): string {
  if (!Number.isFinite(epochSeconds) || !Number.isFinite(nowSeconds)) {
    return "unknown";
  }
  const delta = Math.max(0, nowSeconds - epochSeconds);
  if (delta < 60) return "just now";
  if (delta < 3600) return `${Math.floor(delta / 60)}m ago`;
  if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`;
  if (delta < 7 * 86400) return `${Math.floor(delta / 86400)}d ago`;
  return formatAbsoluteDate(epochSeconds);
}

/** Local calendar date (`YYYY-MM-DD`) for old activity timestamps. */
export function formatAbsoluteDate(epochSeconds: number): string {
  const date = new Date(epochSeconds * 1000);
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}
