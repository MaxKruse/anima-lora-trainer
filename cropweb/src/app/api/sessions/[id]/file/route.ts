import { createReadStream } from "node:fs";
import { promises as fsp } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { safeRelPath, sessionDir } from "@/lib/session";

export const runtime = "nodejs";

type Ctx = { params: Promise<{ id: string }> };

const MIME: Record<string, string> = {
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".webp": "image/webp",
  ".avif": "image/avif",
  ".gif": "image/gif",
  ".bmp": "image/bmp",
  ".tif": "image/tiff",
  ".tiff": "image/tiff",
  ".txt": "text/plain; charset=utf-8",
  ".tags": "text/plain; charset=utf-8",
};

/**
 * GET ?p=<relpath> - serve one session file (the <img> source for previews).
 * Deliberately skips loadSession (which re-probes every image via sharp):
 * per-thumbnail requests must stay a single stat. Files are immutable for
 * the session's lifetime -> strong cache.
 */
export async function GET(req: Request, ctx: Ctx): Promise<Response> {
  const { id } = await ctx.params;
  let dir: string;
  try {
    dir = sessionDir(id);
  } catch {
    return new Response("not found", { status: 404 });
  }

  const p = new URL(req.url).searchParams.get("p") ?? "";
  const rel = safeRelPath(p);
  if (!rel) return new Response("not found", { status: 404 });

  const abs = path.join(dir, rel);
  const st = await fsp.stat(abs).catch(() => null);
  if (!st || !st.isFile()) return new Response("not found", { status: 404 });

  const rs = createReadStream(abs);
  const web = Readable.toWeb(rs) as unknown as ReadableStream;
  return new Response(web, {
    headers: {
      "Content-Type": MIME[path.extname(rel).toLowerCase()] ?? "application/octet-stream",
      "Content-Length": String(st.size),
      "Cache-Control": "public, max-age=31536000, immutable",
    },
  });
}
