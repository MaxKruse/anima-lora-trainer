import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";

const css = readFileSync(new URL("../index.css", import.meta.url), "utf8");

/** Text inside the first `{...}` block that follows `marker`. */
function blockAfter(source: string, marker: string): string {
  const markerIndex = source.indexOf(marker);
  if (markerIndex === -1) throw new Error(`missing block: ${marker}`);
  const start = source.indexOf("{", markerIndex + marker.length - 1);
  if (start === -1) throw new Error(`missing block: ${marker}`);
  let depth = 0;
  for (let index = start; index < source.length; index++) {
    if (source[index] === "{") depth++;
    else if (source[index] === "}") {
      depth--;
      if (depth === 0) return source.slice(start + 1, index);
    }
  }
  throw new Error(`unclosed block: ${marker}`);
}

describe("reduced motion", () => {
  const motion = blockAfter(css, "@media (prefers-reduced-motion: reduce)");

  test("disables animations, transitions and smooth scroll globally", () => {
    expect(motion).toMatch(/\*,\s*\*::before,\s*\*::after/);
    expect(motion).toMatch(/animation:\s*none\s*!important/);
    expect(motion).toMatch(/transition:\s*none\s*!important/);
    expect(motion).toMatch(/scroll-behavior:\s*auto\s*!important/);
  });

  test("keeps the indeterminate progress bar as a static visible state", () => {
    const bar = blockAfter(motion, ".progress-indeterminate");
    expect(bar).toMatch(/width:\s*100%/);
    expect(bar).toMatch(/opacity:\s*0\.6/);
    expect(bar).not.toMatch(/animation:/);
  });
});

describe("focus visibility", () => {
  test("shared buttons and inputs keep their focus-visible rings", () => {
    expect(blockAfter(css, ".btn {")).toMatch(/focus-visible:ring-2/);
    expect(blockAfter(css, ".btn {")).toMatch(/focus-visible:outline-none/);
    expect(blockAfter(css, ".input {")).toMatch(/focus-visible:ring-2/);
  });

  test("bare links and buttons get a base focus-visible outline", () => {
    expect(css).toMatch(/:where\([^)]*a[^)]*button[^)]*\):focus-visible/);
    expect(css).toMatch(/outline:\s*2px solid var\(--color-accent\)/);
  });
});

describe("shared notice style", () => {
  test("warning notices use one component class", () => {
    const notice = blockAfter(css, ".notice-warn {");
    expect(notice).toMatch(/border-warn\/40/);
    expect(notice).toMatch(/bg-warn\/10/);
    expect(notice).toMatch(/text-warn/);
  });

  test("info notices use one component class with the accent tone", () => {
    const notice = blockAfter(css, ".notice-info {");
    expect(notice).toMatch(/border-accent\/40/);
    expect(notice).toMatch(/bg-accent\/10/);
    expect(notice).toMatch(/text-xs/);
  });
});
