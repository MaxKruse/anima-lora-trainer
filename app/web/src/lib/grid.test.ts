import { describe, expect, test } from "bun:test";
import type { ImageEntry } from "../api";
import { GRID_PAGE_SIZE, gridWindowSize, sameImageList } from "./grid";

const image = (patch: Partial<ImageEntry> = {}): ImageEntry => ({
  path: "img/a.jpg",
  name: "a.jpg",
  subfolder: "",
  width: 8,
  height: 8,
  size_bytes: 100,
  has_caption: true,
  has_tags: false,
  ...patch,
});

describe("gridWindowSize", () => {
  test("renders whole pages, at least one, clamped to the total", () => {
    expect(GRID_PAGE_SIZE).toBe(120);
    expect(gridWindowSize(1000, 0)).toBe(120);
    expect(gridWindowSize(1000, 120)).toBe(120);
    expect(gridWindowSize(1000, 130)).toBe(240);
    expect(gridWindowSize(1000, 240)).toBe(240);
    expect(gridWindowSize(1000, 2000)).toBe(1000);
    expect(gridWindowSize(50, 120)).toBe(50);
    expect(gridWindowSize(0, 120)).toBe(0);
    expect(gridWindowSize(1000, 1, 200)).toBe(200);
  });
});

describe("sameImageList", () => {
  test("identical lists and the same reference are equal", () => {
    const list = [image()];
    expect(sameImageList(list, list)).toBe(true);
    expect(sameImageList([image()], [image()])).toBe(true);
  });

  test("any field, order or length change is detected", () => {
    expect(sameImageList([image()], [image({ has_caption: false })])).toBe(false);
    expect(sameImageList([image()], [image({ has_tags: true })])).toBe(false);
    expect(sameImageList([image()], [image({ size_bytes: 99 })])).toBe(false);
    expect(sameImageList([image()], [image({ width: 9 })])).toBe(false);
    expect(sameImageList([image()], [image({ subfolder: "outfit" })])).toBe(false);
    expect(sameImageList([image()], [image({ path: "img/b.jpg" })])).toBe(false);
    expect(sameImageList([image()], [])).toBe(false);
    expect(
      sameImageList(
        [image(), image({ path: "img/b.jpg" })],
        [image({ path: "img/b.jpg" }), image()],
      ),
    ).toBe(false);
  });
});
