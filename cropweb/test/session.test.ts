import { afterAll, describe, expect, test } from "bun:test";
import { Readable } from "node:stream";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import {
  createSession,
  isValidSessionId,
  listSessions,
  loadSession,
  newSessionId,
  safeRelPath,
  sweepStale,
  updateSession,
  validateCrops,
} from "../src/lib/session";

const roots: string[] = [];
async function tmpRoot(): Promise<string> {
  const r = await mkdtemp(path.join(tmpdir(), "cropweb-test-"));
  roots.push(r);
  return r;
}
afterAll(async () => {
  for (const r of roots) await rm(r, { recursive: true, force: true }).catch(() => {});
});

const fileStream = (data: string | Buffer) => Readable.from(Buffer.from(data));

describe("safeRelPath", () => {
  test("accepts plain and nested names", () => {
    expect(safeRelPath("001.jpg")).toBe("001.jpg");
    expect(safeRelPath("outfit-a/001.jpg")).toBe("outfit-a/001.jpg");
  });
  test("normalizes backslashes and leading junk", () => {
    expect(safeRelPath("img\\001.jpg")).toBe("img/001.jpg");
    expect(safeRelPath("/img/001.jpg")).toBe("img/001.jpg");
    expect(safeRelPath("./img/001.jpg")).toBe("img/001.jpg");
    expect(safeRelPath("img/./001.jpg")).toBe("img/001.jpg");
  });
  test("rejects traversal and empty", () => {
    expect(safeRelPath("../001.jpg")).toBeNull();
    expect(safeRelPath("a/../../001.jpg")).toBeNull();
    expect(safeRelPath("")).toBeNull();
    expect(safeRelPath("/")).toBeNull();
    expect(safeRelPath("a/b/c/../../../x.jpg")).toBeNull();
  });
});

describe("session lifecycle", () => {
  test("create, load, update crops, list", async () => {
    const root = await tmpRoot();
    const id = newSessionId();
    expect(isValidSessionId(id)).toBe(true);
    expect(isValidSessionId("../x")).toBe(false);

    await createSession(
      id,
      "emiru",
      [
        { relPath: "001.jpg", stream: fileStream("fake-jpeg") },
        { relPath: "001.txt", stream: fileStream("1girl, solo") },
        { relPath: "outfit-a/002.jpg", stream: fileStream("fake-jpeg-2") },
      ],
      root,
    );

    const info = await loadSession(id, root);
    expect(info).not.toBeNull();
    expect(info!.name).toBe("emiru");
    expect(info!.files.map((f) => f.path).sort()).toEqual(["001.jpg", "001.txt", "outfit-a/002.jpg"]);
    // 001.jpg is an image by extension; its fake bytes make sharp fail -> broken
    const img = info!.files.find((f) => f.path === "001.jpg")!;
    expect(img.kind).toBe("image");
    expect(img.broken).toBe(true);
    const txt = info!.files.find((f) => f.path === "001.txt")!;
    expect(txt.kind).toBe("other");

    // crops for broken/missing files are dropped
    const updated = await updateSession(
      id,
      { crops: { "001.jpg": { x: 1, y: 1, w: 10, h: 10, angle: 0 }, "nope.jpg": { x: 0, y: 0, w: 5, h: 5, angle: 0 } } },
      root,
    );
    expect(Object.keys(updated!.crops)).toEqual([]);

    const listed = await listSessions(root);
    expect(listed.map((s) => s.id)).toEqual([id]);
    expect(listed[0].files).toBe(3);
  });

  test("validateCrops normalizes against on-disk dims", async () => {
    const root = await tmpRoot();
    const id = newSessionId();
    // real images so dimensions are known: 64x40 png
    const sharp = (await import("sharp")).default;
    const png = await sharp({ create: { width: 64, height: 40, channels: 3, background: { r: 10, g: 20, b: 30 } } })
      .png()
      .toBuffer();
    await createSession(id, "t", [{ relPath: "a.png", stream: fileStream(Buffer.from(png)) }], root);

    const info = await loadSession(id, root);
    expect(info!.files[0].width).toBe(64);
    expect(info!.files[0].height).toBe(40);

    // out-of-frame box gets clamped; full-frame box is dropped
    const clean = validateCrops(info!.files, {
      "a.png": { x: 50, y: 30, w: 50, h: 50, angle: 0 },
      "b.png": { x: 0, y: 0, w: 64, h: 40, angle: 0 },
    });
    expect(Object.keys(clean)).toEqual(["a.png"]);
    expect(clean["a.png"]!.w).toBeLessThanOrEqual(64);
    expect(clean["a.png"]!.x + clean["a.png"]!.w).toBeLessThanOrEqual(64);
    expect(clean["a.png"]!.y + clean["a.png"]!.h).toBeLessThanOrEqual(40);
  });

  test("sweepStale removes old sessions, keeps fresh ones", async () => {
    const root = await tmpRoot();
    const old = newSessionId();
    const fresh = newSessionId();
    await createSession(old, "old", [{ relPath: "a.jpg", stream: fileStream("x") }], root);
    await createSession(fresh, "fresh", [{ relPath: "b.jpg", stream: fileStream("x") }], root);
    // backdate the old session
    const metaFile = path.join(root, old, "meta.json");
    const meta = JSON.parse(await readFile(metaFile, "utf8")) as { updatedAt: number };
    meta.updatedAt = Date.now() - 25 * 3600 * 1000;
    await writeFile(metaFile, JSON.stringify(meta));

    await sweepStale(root);
    expect(await loadSession(old, root)).toBeNull();
    expect(await loadSession(fresh, root)).not.toBeNull();
  });
});
