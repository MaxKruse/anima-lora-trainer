export class ApiError extends Error {
  readonly status: number;
  readonly body: string;

  constructor(status: number, body: string) {
    super(`HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

function formatDetail(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail)) return null;
  const messages = detail.map((item) => {
    if (typeof item === "string") return item;
    if (!item || typeof item !== "object") return String(item);
    const entry = item as { loc?: unknown; msg?: unknown };
    const message = typeof entry.msg === "string" ? entry.msg : String(entry.msg ?? "Invalid value");
    const location = Array.isArray(entry.loc)
      ? entry.loc.filter((part) => part !== "body").join(".")
      : "";
    return location ? `${location}: ${message}` : message;
  });
  return messages.join("; ");
}

function responseMessage(body: string): string | null {
  const text = body.trim();
  if (!text) return null;
  try {
    const parsed = JSON.parse(text) as unknown;
    if (parsed && typeof parsed === "object") {
      const record = parsed as { detail?: unknown; error?: unknown; message?: unknown };
      return (
        formatDetail(record.detail) ??
        (typeof record.error === "string" ? record.error : null) ??
        (typeof record.message === "string" ? record.message : null)
      );
    }
    if (typeof parsed === "string") return parsed;
  } catch {
    // Plain-text proxy/server errors are already readable.
  }
  return text;
}

export function readableError(error: unknown): string {
  if (error instanceof ApiError) return responseMessage(error.body) ?? error.message;
  if (error instanceof Error) return error.message;
  return String(error);
}
