import { Readable } from "node:stream";
import type { ReadableStream } from "node:stream/web";
import { promises as fsp } from "node:fs";
import {
  MAX_FILES,
  createSession,
  listSessions,
  loadSession,
  newSessionId,
  safeRelPath,
  sessionDir,
  sweepStale,
} from "@/lib/session";

export const runtime = "nodejs";

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

/**
 * POST - create a session from a multipart upload.
 * Fields (parallel arrays, order-aligned):
 *   files: File[]    paths: string[] (relative posix path, "" = flat name)
 *   name:  string    session/dataset name
 */
export async function POST(req: Request): Promise<Response> {
  await sweepStale().catch(() => {});
  let fd: FormData;
  try {
    fd = await req.formData();
  } catch {
    return json(400, { error: "multipart/form-data body required" });
  }

  const files = fd.getAll("files");
  const paths = fd.getAll("paths");
  if (!files.length || files.length !== paths.length) {
    return json(400, { error: `"files" and "paths" must be parallel non-empty arrays` });
  }
  if (files.length > MAX_FILES) {
    return json(400, { error: `too many files (max ${MAX_FILES})` });
  }

  const name = String(fd.get("name") ?? "").trim().slice(0, 100) || "dataset";
  const id = newSessionId();
  const dir = sessionDir(id);
  const inputs: { relPath: string; stream: Readable }[] = [];

  try {
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      if (!(f instanceof File) || f.size === 0) {
        return json(400, { error: `file ${i}: not a file or empty` });
      }
      const rel = safeRelPath(String(paths[i]) || f.name);
      if (!rel) return json(400, { error: `file ${i}: unsafe path ${JSON.stringify(String(paths[i]))}` });
      if (inputs.some((x) => x.relPath === rel)) return json(400, { error: `duplicate path: ${rel}` });
      // DOM-lib stream vs node:stream/web differ in lib declarations; fromWeb takes either at runtime
      const webStream = f.stream() as unknown as ReadableStream;
      inputs.push({ relPath: rel, stream: Readable.fromWeb(webStream) });
    }
    await fsp.mkdir(dir, { recursive: true });
    await createSession(id, name, inputs);
  } catch (e) {
    await fsp.rm(dir, { recursive: true, force: true }).catch(() => {});
    return json(500, { error: `upload failed: ${e instanceof Error ? e.message : String(e)}` });
  }

  const info = await loadSession(id);
  if (!info) return json(500, { error: "session vanished after upload" });
  return json(200, info);
}

export async function GET(): Promise<Response> {
  return json(200, { sessions: await listSessions() });
}
