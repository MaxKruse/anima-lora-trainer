import type { CropBox } from "./types";

/** Smallest allowed crop in source pixels (a 16px crop is still a training
 * image; smaller selections are accidental drags). */
export const MIN_CROP = 16;
/** Max crop rotation (degrees). Tilt-correction range; a full quarter-turn
 * is a transpose (a different feature). */
export const MAX_TILT_DEG = 45;

const clamp = (v: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, v));

/** Rotation about the crop center, clamped to +/-MAX_TILT_DEG, rounded to 0.1°. */
export function clampAngle(a: number): number {
  if (!Number.isFinite(a)) return 0;
  return Math.round(clamp(a, -MAX_TILT_DEG, MAX_TILT_DEG) * 10) / 10;
}

/** The crop's center in source px. */
export function cropCenter(c: CropBox): { x: number; y: number } {
  return { x: c.x + c.w / 2, y: c.y + c.h / 2 };
}

/** Axis-aligned bounding box of the (possibly tilted) crop, in source px.
 * Sizes are ceiled to integer pixels; the export extracts exactly this
 * region first, then un-tilts it. Expects an already-normalized crop (its
 * bbox fits the frame). */
export function cropBBox(c: CropBox): { x: number; y: number; w: number; h: number } {
  const a = (Math.abs(c.angle) * Math.PI) / 180;
  const co = Math.cos(a);
  const si = Math.sin(a);
  const w = Math.ceil(c.w * co + c.h * si);
  const h = Math.ceil(c.w * si + c.h * co);
  const { x, y } = cropCenter(c);
  return { x: Math.round(x - w / 2), y: Math.round(y - h / 2), w, h };
}

/** Bounding-box size of a w x h crop at the given angle (same ceil as cropBBox). */
const fitSize = (w: number, h: number, angle: number) => {
  const a = (Math.abs(angle) * Math.PI) / 180;
  const co = Math.cos(a);
  const si = Math.sin(a);
  return { w: Math.ceil(w * co + h * si), h: Math.ceil(w * si + h * co) };
};

/**
 * Clamp a crop to the frame, enforce the minimum size, and round x/y/w/h.
 * Like clipmaker's version, but without the even-pixel parity (that is a
 * yuv420p video concern - JPEG and PNG accept odd dims and offsets).
 *
 * A tilted crop is shrunk and re-centered so its INTEGER bounding box stays
 * inside the frame (the export crops the evened box first, so that is the
 * size that must fit). A frame too small for the 16px minimum at the tilt
 * gets a sub-minimum crop instead - a working crop beats a minimum size that
 * cannot fit.
 *
 * Returns null for degenerate input (non-finite, or a box that cannot hold
 * at least 2x2 px even after clamping). A zero w/h means the full frame
 * extent.
 */
export function normalizeCrop(srcW: number, srcH: number, c: CropBox): CropBox | null {
  const vals = [srcW, srcH, c.x, c.y, c.w, c.h];
  if (vals.some((v) => !Number.isFinite(v))) return null;

  const angle = clampAngle(c.angle);
  let w = clamp(Math.round(c.w), 0, Math.floor(srcW));
  let h = clamp(Math.round(c.h), 0, Math.floor(srcH));
  w = w === 0 ? Math.floor(srcW) : w;
  h = h === 0 ? Math.floor(srcH) : h;
  if (w < 2 || h < 2) return null;

  const floor = (v: number, frame: number) =>
    v < MIN_CROP ? Math.min(MIN_CROP, Math.max(2, frame)) : v;
  w = floor(w, Math.floor(srcW));
  h = floor(h, Math.floor(srcH));

  let x = clamp(Math.round(c.x), 0, Math.floor(srcW) - w);
  let y = clamp(Math.round(c.y), 0, Math.floor(srcH) - h);

  if (angle !== 0) {
    let f = fitSize(w, h, angle);
    // shrink so the bbox fits the frame; the 16px floor can still overflow a
    // tiny frame at a large angle (a 16px crop at 45 deg needs ~24px) - there
    // a sub-minimum crop is the lesser evil
    if (f.w > srcW || f.h > srcH) {
      const k = Math.min(srcW / f.w, srcH / f.h);
      w = Math.max(2, Math.floor(w * k));
      h = Math.max(2, Math.floor(h * k));
      f = fitSize(w, h, angle);
      if (f.w > srcW || f.h > srcH) {
        const k2 = Math.min(srcW / f.w, srcH / f.h);
        w = Math.max(2, Math.floor(w * k2));
        h = Math.max(2, Math.floor(h * k2));
        f = fitSize(w, h, angle);
      }
    }
    // center the crop on the clamped target while the bbox stays in frame
    let cx = clamp(x + w / 2, f.w / 2, srcW - f.w / 2);
    let cy = clamp(y + h / 2, f.h / 2, srcH - f.h / 2);
    x = Math.round(cx - w / 2);
    y = Math.round(cy - h / 2);
    x = clamp(x, 0, Math.floor(srcW) - w);
    y = clamp(y, 0, Math.floor(srcH) - h);
    // rounding can still push the integer bbox 1px out; shrink until it fits
    for (let guard = 0; guard < 8; guard++) {
      const bb = cropBBox({ x, y, w, h, angle });
      if (bb.x >= 0 && bb.y >= 0 && bb.x + bb.w <= srcW && bb.y + bb.h <= srcH) break;
      w = Math.max(2, w - 1);
      h = Math.max(2, h - 1);
      f = fitSize(w, h, angle);
      cx = clamp(x + w / 2, f.w / 2, srcW - f.w / 2);
      cy = clamp(y + h / 2, f.h / 2, srcH - f.h / 2);
      x = clamp(Math.round(cx - w / 2), 0, Math.floor(srcW) - w);
      y = clamp(Math.round(cy - h / 2), 0, Math.floor(srcH) - h);
    }
  }
  return { x, y, w, h, angle };
}

/** True when the crop is an unrotated full-frame box (export copies through). */
export function isFullFrame(c: CropBox, srcW: number, srcH: number): boolean {
  return c.angle === 0 && c.x === 0 && c.y === 0 && c.w === srcW && c.h === srcH;
}
