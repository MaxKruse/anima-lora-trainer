import { promises as fsp, createWriteStream } from "node:fs";
import type { Dirent } from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { pipeline } from "node:stream/promises";
import type { Readable } from "node:stream";
import { isFullFrame, normalizeCrop } from "./crop";
import { imageMeta } from "./export";
import type { CropMap, FileEntry, SessionInfo } from "./types";
import { isImagePath } from "./types";

export const UPLOADS_DIR = path.join(process.cwd(), ".uploads");
/** Sessions are work-in-progress, not user data: gone after a day. */
export const SESSION_TTL_MS = 24 * 3600 * 1000;
export const MAX_FILES = 500;

const META_NAME = "meta.json";
const CROPS_NAME = "crops.json";
const ID_RE = /^[a-f0-9]{8}$/;

export function newSessionId(): string {
  return crypto.randomBytes(4).toString("hex");
}

export function isValidSessionId(id: string): boolean {
  return ID_RE.test(id);
}

/**
 * Sanitize an uploaded file's relative path. Accepts "/" or "\" separators
 * and strips "./" segments, but rejects any ".." outright: silently renaming
 * a traversal path would hide a client bug, so the upload fails instead.
 */
export function safeRelPath(p: string): string | null {
  const parts = p.replace(/\\/g, "/").split("/");
  if (parts.some((s) => s === "..")) return null;
  const segs = parts.filter((s) => s && s !== ".");
  if (!segs.length || segs.length > 8 || segs.join("/").length > 300) return null;
  return segs.join("/");
}

export function sessionDir(id: string, root: string = UPLOADS_DIR): string {
  if (!isValidSessionId(id)) throw new Error(`invalid session id: ${id}`);
  return path.join(root, id);
}

async function writeJsonAtomic(file: string, obj: unknown): Promise<void> {
  const tmp = `${file}.${crypto.randomBytes(3).toString("hex")}.tmp`;
  await fsp.writeFile(tmp, JSON.stringify(obj, null, 1));
  try {
    await fsp.rename(tmp, file);
  } catch (e) {
    await fsp.rm(tmp, { force: true });
    throw e;
  }
}

async function readJson<T>(file: string): Promise<T | null> {
  try {
    return JSON.parse(await fsp.readFile(file, "utf8")) as T;
  } catch {
    return null;
  }
}

/** Walk the session dir; files under "." and hidden dotfiles are ours, skipped. */
export async function walkFiles(dir: string): Promise<string[]> {
  const out: string[] = [];
  const rec = async (cur: string) => {
    for (const e of await fsp.readdir(cur, { withFileTypes: true })) {
      const abs = path.join(cur, e.name);
      if (e.isDirectory()) {
        if (e.name.startsWith(".")) continue;
        await rec(abs);
      } else if (e.isFile() && e.name !== META_NAME && e.name !== CROPS_NAME) {
        const rel = path.relative(dir, abs).split(path.sep).join("/");
        if (!rel.startsWith(".")) out.push(rel);
      }
    }
  };
  await rec(dir);
  return out;
}

export async function createSession(
  id: string,
  name: string,
  inputs: { relPath: string; stream: Readable }[],
  root: string = UPLOADS_DIR,
): Promise<void> {
  const dir = sessionDir(id, root);
  await fsp.mkdir(dir, { recursive: true });
  for (const f of inputs) {
    const dest = path.join(dir, f.relPath);
    await fsp.mkdir(path.dirname(dest), { recursive: true });
    await pipeline(f.stream, createWriteStream(dest));
  }
  const now = Date.now();
  await writeJsonAtomic(path.join(dir, META_NAME), {
    id,
    name,
    createdAt: now,
    updatedAt: now,
  });
  await writeJsonAtomic(path.join(dir, CROPS_NAME), {});
}

export async function loadSession(id: string, root: string = UPLOADS_DIR): Promise<SessionInfo | null> {
  const dir = sessionDir(id, root);
  const meta = await readJson<{ id: string; name: string; createdAt: number; updatedAt: number }>(
    path.join(dir, META_NAME),
  );
  if (!meta) return null;
  const files: FileEntry[] = [];
  for (const rel of await walkFiles(dir)) {
    const abs = path.join(dir, rel);
    const st = await fsp.stat(abs);
    const entry: FileEntry = { path: rel, kind: "other", size: st.size, width: null, height: null };
    if (isImagePath(rel)) {
      const m = await imageMeta(abs);
      entry.kind = "image";
      if (!m.broken) {
        entry.width = m.width;
        entry.height = m.height;
      } else {
        entry.broken = true;
      }
    }
    files.push(entry);
  }
  const stored = (await readJson<CropMap>(path.join(dir, CROPS_NAME))) ?? {};
  return {
    id,
    name: meta.name,
    createdAt: meta.createdAt,
    updatedAt: meta.updatedAt,
    files,
    crops: validateCrops(files, stored),
  };
}

/**
 * Re-validate a stored crop map against on-disk dimensions: every box is
 * re-normalized, so stale client state can never yield an out-of-frame crop.
 * Full-frame boxes are dropped (they mean "copy through").
 */
export function validateCrops(files: FileEntry[], stored: CropMap): CropMap {
  const clean: CropMap = {};
  for (const [p, c] of Object.entries(stored)) {
    const f = files.find((x) => x.path === p && x.kind === "image");
    if (!f || !f.width || !f.height || !c) continue;
    const n = normalizeCrop(f.width, f.height, c);
    if (n && !isFullFrame(n, f.width, f.height)) clean[p] = n;
  }
  return clean;
}

export async function updateSession(
  id: string,
  patch: { name?: string; crops?: CropMap },
  root: string = UPLOADS_DIR,
): Promise<SessionInfo | null> {
  const cur = await loadSession(id, root);
  if (!cur) return null;
  if (patch.name !== undefined) {
    const name = patch.name.trim().slice(0, 100) || "dataset";
    cur.name = name;
    cur.updatedAt = Date.now();
    const dir = sessionDir(id, root);
    const meta = await readJson<Record<string, unknown>>(path.join(dir, META_NAME));
    await writeJsonAtomic(path.join(dir, META_NAME), { ...(meta ?? {}), id, name: cur.name, updatedAt: cur.updatedAt });
  }
  if (patch.crops !== undefined) {
    await writeJsonAtomic(path.join(sessionDir(id, root), CROPS_NAME), patch.crops);
    cur.crops = validateCrops(cur.files, patch.crops);
  }
  return cur;
}

export async function listSessions(root: string = UPLOADS_DIR): Promise<{ id: string; name: string; updatedAt: number; files: number }[]> {
  let entries: Dirent[];
  try {
    entries = await fsp.readdir(root, { withFileTypes: true });
  } catch {
    return [];
  }
  const out: { id: string; name: string; updatedAt: number; files: number }[] = [];
  for (const e of entries) {
    if (!e.isDirectory() || !ID_RE.test(e.name)) continue;
    const meta = await readJson<{ id: string; name: string; updatedAt: number }>(path.join(root, e.name, META_NAME));
    if (!meta) continue;
    out.push({ id: meta.id, name: meta.name, updatedAt: meta.updatedAt, files: (await walkFiles(path.join(root, e.name))).length });
  }
  return out.sort((a, b) => b.updatedAt - a.updatedAt);
}

export async function deleteSession(id: string, root: string = UPLOADS_DIR): Promise<boolean> {
  const dir = sessionDir(id, root);
  try {
    await fsp.rm(dir, { recursive: true, force: true });
    return true;
  } catch {
    return false;
  }
}

/**
 * Drop sessions untouched for SESSION_TTL_MS (dirs without meta are stale
 * garbage too). Fire-and-forget at server start, also before each upload.
 */
export async function sweepStale(root: string = UPLOADS_DIR): Promise<void> {
  const cutoff = Date.now() - SESSION_TTL_MS;
  let entries: Dirent[];
  try {
    entries = await fsp.readdir(root, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    if (!e.isDirectory()) continue;
    const dir = path.join(root, e.name);
    const meta = ID_RE.test(e.name) ? await readJson<{ updatedAt?: number }>(path.join(dir, META_NAME)) : null;
    const updated = meta?.updatedAt ?? 0;
    if (updated < cutoff) await fsp.rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

sweepStale().catch(() => {});
