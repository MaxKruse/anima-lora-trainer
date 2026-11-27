import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import sharp from "sharp";
import yauzl from "yauzl";
import { ExportError, buildZip, imageMeta } from "../src/lib/export";
import type { FileEntry } from "../src/lib/types";

let dir: string;
beforeAll(async () => {
  dir = await mkdtemp(path.join(tmpdir(), "cropweb-export-"));
  // 64x40 red square
  const png = await sharp({ create: { width: 64, height: 40, channels: 3, background: { r: 255, g: 0, b: 0 } } })
    .png()
    .toBuffer();
  const { writeFile } = await import("node:fs/promises");
  await writeFile(path.join(dir, "a.png"), png);
  await writeFile(path.join(dir, "a.txt"), "1girl, solo");
  await writeFile(path.join(dir, "notes.md"), "# readme");
});
afterAll(async () => {
  await rm(dir, { recursive: true, force: true }).catch(() => {});
});

const entry = (p: string, kind: FileEntry["kind"], width?: number, height?: number): FileEntry => ({
  path: p,
  kind,
  size: 0,
  width: width ?? null,
  height: height ?? null,
});

async function zipNames(out: string): Promise<string[]> {
  return new Promise<string[]>((resolve, reject) => {
    yauzl.open(out, { lazyEntries: true }, (err, zip) => {
      if (err || !zip) return reject(err ?? new Error("no zip"));
      const names: string[] = [];
      zip.on("entry", (e: yauzl.Entry) => {
        names.push(e.fileName);
        zip.readEntry();
      });
      zip.on("end", () => resolve(names));
      zip.on("error", reject);
      zip.readEntry();
    });
  });
}

async function zipEntryBytes(out: string, name: string): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    yauzl.open(out, { lazyEntries: true }, (err, zip) => {
      if (err || !zip) return reject(err ?? new Error("no zip"));
      zip.on("entry", (e: yauzl.Entry) => {
        if (e.fileName !== name) {
          zip.readEntry();
          return;
        }
        zip.openReadStream(e, (err2, stream) => {
          if (err2 || !stream) return reject(err2 ?? new Error("no stream"));
          const chunks: Buffer[] = [];
          stream.on("data", (c: Buffer) => chunks.push(c));
          stream.on("end", () => resolve(Buffer.concat(chunks)));
          stream.on("error", reject);
        });
      });
      zip.on("error", reject);
      zip.readEntry();
    });
  });
}

describe("imageMeta", () => {
  test("reads display dimensions", async () => {
    const m = await imageMeta(path.join(dir, "a.png"));
    expect(m.broken).toBeUndefined();
    expect(m.width).toBe(64);
    expect(m.height).toBe(40);
  });

  test("flags undecodable files as broken", async () => {
    const { writeFile } = await import("node:fs/promises");
    const bad = path.join(dir, "bad.png");
    await writeFile(bad, "not an image");
    const m = await imageMeta(bad);
    expect(m.broken).toBe(true);
  });

  test("applies EXIF orientation to display dims", async () => {
    const { writeFile } = await import("node:fs/promises");
    // stored 64x40 landscape, EXIF says "rotate 90 CW" -> displays 40x64
    const oriented = await sharp({ create: { width: 64, height: 40, channels: 3, background: { r: 0, g: 255, b: 0 } } })
      .withMetadata({ orientation: 6 })
      .jpeg()
      .toBuffer();
    const p = path.join(dir, "oriented.jpg");
    await writeFile(p, oriented);
    const m = await imageMeta(p);
    expect(m.width).toBe(40);
    expect(m.height).toBe(64);
  });
});

describe("buildZip", () => {
  test("copies uncropped files byte-identical", async () => {
    const out = path.join(dir, "out-copy.zip");
    const files = [entry("a.png", "image", 64, 40), entry("a.txt", "other"), entry("notes.md", "other")];
    const result = await buildZip(dir, files, {}, out);
    expect(result).toEqual({ total: 3, cropped: 0 });
    expect((await zipNames(out)).sort()).toEqual(["a.png", "a.txt", "notes.md"]);

    const origPng = await readFile(path.join(dir, "a.png"));
    const zipPng = await zipEntryBytes(out, "a.png");
    expect(zipPng.equals(origPng)).toBe(true);
    const txt = await zipEntryBytes(out, "a.txt");
    expect(txt.toString()).toBe("1girl, solo");
  });

  test("re-encodes cropped images at the crop size", async () => {
    const out = path.join(dir, "out-crop.zip");
    const files = [entry("a.png", "image", 64, 40), entry("a.txt", "other")];
    const result = await buildZip(dir, files, { "a.png": { x: 8, y: 4, w: 32, h: 20, angle: 0 } }, out);
    expect(result).toEqual({ total: 2, cropped: 1 });
    const cropped = await zipEntryBytes(out, "a.png");
    const m = await sharp(cropped).metadata();
    expect(m.format).toBe("png");
    expect(m.width).toBe(32);
    expect(m.height).toBe(20);
    // and the crop content: our red square stays red
    const { data } = await sharp(cropped).raw().toBuffer({ resolveWithObject: true });
    expect(data[0]).toBe(255);
    expect(data[1]).toBe(0);
  });

  test("full-frame crop copies instead of re-encoding", async () => {
    const out = path.join(dir, "out-full.zip");
    const files = [entry("a.png", "image", 64, 40)];
    const result = await buildZip(dir, files, { "a.png": { x: 0, y: 0, w: 64, h: 40, angle: 0 } }, out);
    expect(result.cropped).toBe(0);
    const orig = await readFile(path.join(dir, "a.png"));
    expect((await zipEntryBytes(out, "a.png")).equals(orig)).toBe(true);
  });

  test("crop on a non-croppable format is an error, not a silent passthrough", async () => {
    const { writeFile } = await import("node:fs/promises");
    const tiff = await sharp({ create: { width: 32, height: 32, channels: 3, background: { r: 1, g: 2, b: 3 } } })
      .tiff()
      .toBuffer();
    await writeFile(path.join(dir, "x.tiff"), tiff);
    const out = path.join(dir, "out-bad.zip");
    const files = [entry("x.tiff", "image", 32, 32)];
    await expect(buildZip(dir, files, { "x.tiff": { x: 0, y: 0, w: 10, h: 10, angle: 0 } }, out)).rejects.toThrow(ExportError);
  });

  test("out-of-frame crop gets clamped, not rejected", async () => {
    const out = path.join(dir, "out-clamp.zip");
    const files = [entry("a.png", "image", 64, 40)];
    const result = await buildZip(dir, files, { "a.png": { x: 50, y: 30, w: 40, h: 16, angle: 0 } }, out);
    expect(result.cropped).toBe(1);
    const cropped = await zipEntryBytes(out, "a.png");
    const m = await sharp(cropped).metadata();
    // clamped to x=24,y=24 (50+40 > 64, 30+16 > 40)
    expect(m.width).toBe(40);
    expect(m.height).toBe(16);
  });

  test("tilted crop exports straightened at exactly w x h", async () => {
    const out = path.join(dir, "out-tilt.zip");
    const files = [entry("a.png", "image", 64, 40)];
    const result = await buildZip(dir, files, { "a.png": { x: 24, y: 12, w: 16, h: 16, angle: 30 } }, out);
    expect(result.cropped).toBe(1);
    const cropped = await zipEntryBytes(out, "a.png");
    const m = await sharp(cropped).metadata();
    expect({ w: m.width, h: m.height }).toEqual({ w: 16, h: 16 });
    const { data } = await sharp(cropped).raw().toBuffer({ resolveWithObject: true });
    expect(data[0]).toBe(255);
    expect(data[1]).toBe(0);
  });
});
