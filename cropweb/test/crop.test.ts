import { describe, expect, test } from "bun:test";
import { MAX_TILT_DEG, MIN_CROP, clampAngle, cropBBox, isFullFrame, normalizeCrop } from "../src/lib/crop";
import type { CropBox } from "../src/lib/types";

const box = (x: number, y: number, w: number, h: number, angle = 0): CropBox => ({ x, y, w, h, angle });

describe("normalizeCrop (axis-aligned)", () => {
  test("passes a valid in-frame crop through, rounded", () => {
    expect(normalizeCrop(1000, 800, box(10.4, 20.9, 200, 150))).toEqual(box(10, 21, 200, 150));
  });

  test("clamps a crop that overflows the frame", () => {
    const c = normalizeCrop(1000, 800, box(900, 700, 300, 300))!;
    expect(c.x + c.w).toBeLessThanOrEqual(1000);
    expect(c.y + c.h).toBeLessThanOrEqual(800);
    expect(c.w).toBe(300);
    expect(c.x).toBe(700);
  });

  test("clamps negative origins to 0", () => {
    expect(normalizeCrop(1000, 800, box(-50, -10, 100, 100))).toEqual(box(0, 0, 100, 100));
  });

  test("floors tiny crops to MIN_CROP", () => {
    const c = normalizeCrop(1000, 800, box(10, 10, 3, 4))!;
    expect(c.w).toBe(MIN_CROP);
    expect(c.h).toBe(MIN_CROP);
  });

  test("never grows a crop beyond a tiny frame", () => {
    expect(normalizeCrop(10, 8, box(0, 0, 10, 8))).toEqual(box(0, 0, 10, 8));
  });

  test("zero w/h means the full frame extent", () => {
    expect(normalizeCrop(100, 80, box(0, 0, 0, 0))).toEqual(box(0, 0, 100, 80));
  });

  test("returns null for non-finite input", () => {
    expect(normalizeCrop(100, 100, box(NaN, 0, 10, 10))).toBeNull();
    expect(normalizeCrop(100, Infinity, box(0, 0, 10, 10))).toBeNull();
  });

  test("returns null for a box that cannot hold 2x2 px", () => {
    expect(normalizeCrop(100, 100, box(0, 0, 1, 1))).toBeNull();
    expect(normalizeCrop(1, 100, box(0, 0, 1, 50))).toBeNull();
  });
});

describe("clampAngle", () => {
  test("clamps to the tilt range and rounds to 0.1", () => {
    expect(clampAngle(0)).toBe(0);
    expect(clampAngle(90)).toBe(MAX_TILT_DEG);
    expect(clampAngle(-120)).toBe(-MAX_TILT_DEG);
    expect(clampAngle(12.3456)).toBe(12.3);
    expect(clampAngle(Number.NaN)).toBe(0);
    expect(clampAngle(Number.POSITIVE_INFINITY)).toBe(0);
  });
});

describe("normalizeCrop (tilted)", () => {
  test("keeps a small tilt, re-centered so the bbox stays in frame", () => {
    const c = normalizeCrop(1000, 800, box(0, 0, 100, 50, 20))!;
    const bb = cropBBox(c);
    expect(bb.x).toBeGreaterThanOrEqual(0);
    expect(bb.y).toBeGreaterThanOrEqual(0);
    expect(bb.x + bb.w).toBeLessThanOrEqual(1000);
    expect(bb.y + bb.h).toBeLessThanOrEqual(800);
    expect(c.angle).toBe(20);
  });

  test("shrinks an oversized tilt to fit the frame", () => {
    // a 1000x800 crop at 45 deg needs ~1273x1273: it must shrink to fit 1000x800
    const c = normalizeCrop(1000, 800, box(0, 0, 1000, 800, 45))!;
    const bb = cropBBox(c);
    expect(bb.w).toBeLessThanOrEqual(1000);
    expect(bb.h).toBeLessThanOrEqual(800);
    expect(c.w).toBeLessThan(1000);
  });

  test("tilt on a tiny frame gets a sub-minimum crop", () => {
    const c = normalizeCrop(18, 18, box(1, 1, 16, 16, 45))!;
    const bb = cropBBox(c);
    expect(bb.w).toBeLessThanOrEqual(18);
    expect(bb.h).toBeLessThanOrEqual(18);
    expect(c.w).toBeLessThan(MIN_CROP);
  });
});

describe("cropBBox", () => {
  test("is the box itself at angle 0", () => {
    expect(cropBBox(box(10, 20, 100, 50))).toEqual({ x: 10, y: 20, w: 100, h: 50 });
  });

  test("grows with the tilt and stays centered on the crop", () => {
    const bb = cropBBox(box(100, 100, 100, 50, 45));
    expect(bb.w).toBeGreaterThan(100);
    expect(bb.h).toBeGreaterThan(50);
    // concentric with the crop center within the integer-bbox rounding
    expect(Math.abs(bb.x + bb.w / 2 - 150)).toBeLessThan(1);
    expect(Math.abs(bb.y + bb.h / 2 - 125)).toBeLessThan(1);
  });
});

describe("isFullFrame", () => {
  test("detects full-frame crops; a tilt is never full-frame", () => {
    expect(isFullFrame(box(0, 0, 100, 50), 100, 50)).toBe(true);
    expect(isFullFrame(box(1, 0, 100, 50), 100, 50)).toBe(false);
    expect(isFullFrame(box(0, 0, 100, 50, 5), 100, 50)).toBe(false);
  });
});
