import type { ImageEntry } from "../api";

/** Tiles rendered per grid page; "Show more" adds one page. */
export const GRID_PAGE_SIZE = 120;

/**
 * How many tiles to render for `total` filtered images when `shown` is the
 * requested count: whole pages, at least one page, never more than total.
 */
export function gridWindowSize(
  total: number,
  shown: number,
  pageSize = GRID_PAGE_SIZE,
): number {
  const safeTotal = Math.max(0, Math.floor(total));
  const safePage = Math.max(1, Math.floor(pageSize));
  const safeShown = Math.max(0, Math.floor(shown));
  const pages = Math.max(1, Math.ceil(safeShown / safePage));
  return Math.min(safeTotal, pages * safePage);
}

/**
 * True when both lists describe the same images (same order and fields).
 * Unchanged polls keep the previous array identity so the grid does not
 * re-render; additions, removals, edits and caption changes yield false.
 */
export function sameImageList(a: ImageEntry[], b: ImageEntry[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (
      x.path !== y.path ||
      x.name !== y.name ||
      x.subfolder !== y.subfolder ||
      x.width !== y.width ||
      x.height !== y.height ||
      x.size_bytes !== y.size_bytes ||
      x.has_caption !== y.has_caption ||
      x.has_tags !== y.has_tags
    ) {
      return false;
    }
  }
  return true;
}
