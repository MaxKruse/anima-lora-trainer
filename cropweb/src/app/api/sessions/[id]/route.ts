import { deleteSession, isValidSessionId, loadSession, updateSession } from "@/lib/session";
import type { CropMap } from "@/lib/types";

export const runtime = "nodejs";

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

type Ctx = { params: Promise<{ id: string }> };

export async function GET(_req: Request, ctx: Ctx): Promise<Response> {
  const { id } = await ctx.params;
  if (!isValidSessionId(id)) return json(400, { error: "invalid session id" });
  const info = await loadSession(id);
  if (!info) return json(404, { error: "session not found" });
  return json(200, info);
}

/** PUT { name?, crops? } - partial update. Crops are re-validated server-side. */
export async function PUT(req: Request, ctx: Ctx): Promise<Response> {
  const { id } = await ctx.params;
  if (!isValidSessionId(id)) return json(400, { error: "invalid session id" });
  let body: { name?: unknown; crops?: unknown };
  try {
    body = (await req.json()) as { name?: unknown; crops?: unknown };
  } catch {
    return json(400, { error: "JSON body required" });
  }

  const patch: { name?: string; crops?: CropMap } = {};
  if (body.name !== undefined) {
    if (typeof body.name !== "string") return json(400, { error: "name must be a string" });
    patch.name = body.name;
  }
  if (body.crops !== undefined) {
    if (typeof body.crops !== "object" || body.crops === null || Array.isArray(body.crops)) {
      return json(400, { error: "crops must be an object" });
    }
    patch.crops = body.crops as CropMap;
  }
  if (!patch.name && !patch.crops) return json(400, { error: "nothing to update" });

  const info = await updateSession(id, patch);
  if (!info) return json(404, { error: "session not found" });
  return json(200, info);
}

export async function DELETE(_req: Request, ctx: Ctx): Promise<Response> {
  const { id } = await ctx.params;
  if (!isValidSessionId(id)) return json(400, { error: "invalid session id" });
  const ok = await deleteSession(id);
  return ok ? json(200, { ok: true }) : json(404, { error: "session not found" });
}
