import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import {
  contrastRatio,
  parseColorTokens,
  parseHexColor,
  relativeLuminance,
} from "./contrast";

const css = readFileSync(new URL("../index.css", import.meta.url), "utf8");
const tokens = parseColorTokens(css);

const SURFACES = ["bg", "panel", "panel2"] as const;
// Structural tokens (border, track) are not text; these are every color
// token the UI actually renders as text, including chip tones on panel2.
const TEXT_TOKENS = ["fg", "muted", "accent", "ok", "warn", "danger"] as const;
const REQUIRED_TOKENS = [
  ...SURFACES,
  ...TEXT_TOKENS,
  "border",
  "track",
] as const;

describe("contrast math", () => {
  test("parseHexColor accepts short and long hex and rejects junk", () => {
    expect(parseHexColor("#abc")).toEqual({
      r: 0xaa,
      g: 0xbb,
      b: 0xcc,
    });
    expect(parseHexColor("0b0d10")).toEqual({ r: 0x0b, g: 0x0d, b: 0x10 });
    expect(() => parseHexColor("#12")).toThrow("invalid hex color");
    expect(() => parseHexColor("nope")).toThrow("invalid hex color");
  });

  test("relative luminance covers the black and white extremes", () => {
    expect(relativeLuminance(parseHexColor("#000000"))).toBe(0);
    expect(relativeLuminance(parseHexColor("#ffffff"))).toBeCloseTo(1, 6);
  });

  test("contrast ratio spans 1:1 to 21:1", () => {
    const black = parseHexColor("#000000");
    const white = parseHexColor("#ffffff");
    expect(contrastRatio(black, white)).toBeCloseTo(21, 5);
    expect(contrastRatio(black, black)).toBe(1);
    expect(contrastRatio(white, black)).toBeCloseTo(21, 5);
  });
});

describe("design token contrast", () => {
  test("index.css defines every design token the UI reads", () => {
    expect(Object.keys(tokens)).toEqual(
      expect.arrayContaining([...REQUIRED_TOKENS]),
    );
  });

  test("every text token meets WCAG AA 4.5:1 on every surface", () => {
    for (const foreground of TEXT_TOKENS) {
      for (const surface of SURFACES) {
        const ratio = contrastRatio(
          parseHexColor(tokens[foreground]),
          parseHexColor(tokens[surface]),
        );
        if (ratio < 4.5) {
          throw new Error(
            `${foreground} on ${surface} is ${ratio.toFixed(2)}:1, below 4.5:1`,
          );
        }
      }
    }
  });

  test("chip tones stay readable on the panel2 chip background", () => {
    for (const tone of ["muted", "ok", "warn", "danger", "accent"]) {
      const ratio = contrastRatio(
        parseHexColor(tokens[tone]),
        parseHexColor(tokens.panel2),
      );
      if (ratio < 4.5) {
        throw new Error(
          `chip tone ${tone} on panel2 is ${ratio.toFixed(2)}:1, below 4.5:1`,
        );
      }
    }
  });
});
