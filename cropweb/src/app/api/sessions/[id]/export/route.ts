import { createReadStream } from "node:fs";
import { promises as fsp } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { finished } from "node:stream";
import { buildZip, ExportError } from "@/lib/export";
import { isValidSessionId, loadSession, sessionDir } from "@/lib/session";
import type { CropMap } from "@/lib/types";

export const runtime = "nodejs";

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

type Ctx = { params: Promise<{ id: string }> };

/**
 * POST { fileName?, crops? } -> the whole session as a zip download.
 * `crops` overrides the stored map (the editor sends its live state, so an
 * unsaved close cannot lose the last crop); either way every box is
 * re-normalized against on-disk dimensions by buildZip.
 */
export async function POST(req: Request, ctx: Ctx): Promise<Response> {
  const { id } = await ctx.params;
  if (!isValidSessionId(id)) return json(400, { error: "invalid session id" });
  const info = await loadSession(id);
  if (!info) return json(404, { error: "session not found" });

  let body: { fileName?: unknown; crops?: unknown } = {};
  try {
    body = (await req.json()) as { fileName?: unknown; crops?: unknown };
  } catch {
    // no body: use stored crops, default name
  }
  const crops: CropMap =
    body.crops && typeof body.crops === "object" && !Array.isArray(body.crops) ? (body.crops as CropMap) : info.crops;

  const raw = typeof body.fileName === "string" && body.fileName.trim() ? body.fileName.trim() : `${info.name}-cropped`;
  const base = raw.slice(0, 150);
  const fileName = base.toLowerCase().endsWith(".zip") ? base : `${base}.zip`;
  if (!path.basename(fileName) || fileName !== path.basename(fileName)) {
    return json(400, { error: "fileName must be a bare file name" });
  }

  const dir = sessionDir(id);
  const out = path.join(dir, `.export-${Date.now()}.zip`);
  try {
    const result = await buildZip(dir, info.files, crops, out);
    const rs = createReadStream(out);
    const web = Readable.toWeb(rs) as unknown as ReadableStream;
    const res = new Response(web, {
      headers: {
        // chunked: Next strips Content-Length for stream bodies
        "Content-Type": "application/zip",
        "Content-Disposition": `attachment; filename="${encodeURIComponent(fileName).replaceAll("%20", "_")}"`,
        "X-Export-Cropped": String(result.cropped),
        "X-Export-Total": String(result.total),
      },
    });
    // the zip is a throwaway: gone once the download finishes or is aborted
    void finished(rs, () => fsp.rm(out, { force: true }).catch(() => {}));
    return res;
  } catch (e) {
    await fsp.rm(out, { force: true }).catch(() => {});
    if (e instanceof ExportError) return json(400, { error: e.message });
    return json(500, { error: `export failed: ${e instanceof Error ? e.message : String(e)}` });
  }
}
