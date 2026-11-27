"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import CropEditor from "@/components/CropEditor";
import type { Aspect } from "@/components/CropOverlay";
import type { CropBox, CropMap, FileEntry, SessionInfo } from "@/lib/types";

// module-level handle for the folder picker (its ref callback sets
// webkitdirectory imperatively - see setFolderInput)
const folderInput = { current: null as HTMLInputElement | null };

const fileUrl = (id: string, p: string) => `/api/sessions/${id}/file?p=${encodeURIComponent(p)}`;

interface PickedFile {
  file: File;
  path: string;
}

/** webkitdirectory paths include the selected folder's own name ("img/001.jpg");
 *  drop-folder paths already start below it. If every path shares one top
 *  segment, it is the selected folder and gets stripped so the zip extracts
 *  directly over a dataset img/ folder. */
function stripTopFolder(picked: PickedFile[]): PickedFile[] {
  const firsts = new Set(picked.map((p) => p.path.split("/")[0]));
  const allNested = picked.every((p) => p.path.includes("/"));
  if (!allNested || firsts.size !== 1) return picked;
  return picked.map((p) => ({ ...p, path: p.path.slice(p.path.indexOf("/") + 1) }));
}

/**
 * webkit GetAsEntry shapes. The standard lib's FileSystemEntry is stale
 * (isFile/isDirectory typed string|null vs the boolean every browser
 * returns), so the drop path works with these local types.
 */
interface DTReader {
  readEntries: (success: (e: DTEntry[]) => void, error?: (e: DOMException) => void) => void;
}
interface DTEntry {
  readonly isFile: boolean;
  readonly isDirectory: boolean;
  readonly isLocale: boolean;
  readonly name: string;
  file: (success: (f: File) => void, error?: (e: DOMException) => void) => void;
  createReader: () => DTReader;
}

/** readEntries delivers batches; loop until empty. */
async function readAllEntries(reader: DTReader): Promise<DTEntry[]> {
  const out: DTEntry[] = [];
  for (;;) {
    const batch = await new Promise<DTEntry[]>((res, rej) => reader.readEntries(res, rej));
    if (!batch.length) return out;
    out.push(...batch);
  }
}

/**
 * The standard lib's webkitGetAsEntry returns its stale FileSystemEntry; read
 * the same runtime method through the local DTEntry shape instead.
 */
const getEntry = (it: DataTransferItem): DTEntry | null => {
  const source = it as unknown as { webkitGetAsEntry?: () => DTEntry | null };
  return source.webkitGetAsEntry?.() ?? null;
};

/** Recursively enumerate dropped folders via webkitGetAsEntry. */
async function fromDrop(dt: DataTransfer): Promise<PickedFile[]> {
  const out: PickedFile[] = [];
  const walk = async (entry: DTEntry, prefix: string): Promise<void> => {
    if (entry.isFile) {
      const file = await new Promise<File>((res, rej) => entry.file(res, rej));
      out.push({ file, path: prefix + file.name });
      return;
    }
    if (!entry.isDirectory) return;
    const reader = entry.createReader();
    for (const e of await readAllEntries(reader)) await walk(e, prefix + entry.name + "/");
  };
  for (const it of Array.from(dt.items)) {
    const entry = getEntry(it);
    if (entry) await walk(entry, "");
    else {
      const f = it.getAsFile();
      if (f) out.push({ file: f, path: f.name });
    }
  }
  return out;
}

export default function Page() {
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [booted, setBooted] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState("dataset");
  const [editing, setEditing] = useState<string | null>(null);
  const [aspect, setAspect] = useState<Aspect>("free");
  const [dragOver, setDragOver] = useState(false);
  const filesRef = useRef<HTMLInputElement | null>(null);
  // webkitdirectory is not a typed React attribute; set it imperatively
  const setFolderInput = (el: HTMLInputElement | null): void => {
    folderInput.current = el;
    el?.setAttribute("webkitdirectory", "");
    el?.setAttribute("directory", "");
  };

  // restore the newest session after a refresh (state is on disk)
  useEffect(() => {
    (async () => {
      try {
        const r = await fetch("/api/sessions");
        const { sessions } = (await r.json()) as { sessions: { id: string }[] };
        if (sessions.length) {
          const r2 = await fetch(`/api/sessions/${sessions[0].id}`);
          if (r2.ok) {
            const info = (await r2.json()) as SessionInfo;
            setSession(info);
            setName(info.name);
          }
        }
      } catch {
        // no sessions yet - the empty state is the correct view
      } finally {
        setBooted(true);
      }
    })();
  }, []);

  const doUpload = useCallback(async (picked: PickedFile[]) => {
    if (!picked.length) return;
    setBusy(`uploading ${picked.length} file${picked.length === 1 ? "" : "s"}...`);
    setError(null);
    try {
      const fd = new FormData();
      for (const p of picked) {
        fd.append("files", p.file);
        fd.append("paths", p.path);
      }
      fd.append("name", name);
      const r = await fetch("/api/sessions", { method: "POST", body: fd });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.error ?? `HTTP ${r.status}`);
      const info = body as SessionInfo;
      setSession(info);
      setName(info.name);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }, [name]);

  const fromFileInput = (files: FileList | null): void => {
    if (!files?.length) return;
    const picked = Array.from(files).map((f) => ({
      file: f,
      path: f.webkitRelativePath || f.name,
    }));
    void doUpload(stripTopFolder(picked));
  };

  const saveCrops = useCallback(async (next: CropMap) => {
    setSession((s) => (s ? { ...s, crops: next } : s));
    if (!session) return;
    await fetch(`/api/sessions/${session.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ crops: next }),
    }).catch(() => {});
  }, [session]);

  const setCropFor = (path: string, c: CropBox | null): void => {
    if (!session) return;
    const next = { ...session.crops };
    if (c) next[path] = c;
    else delete next[path];
    void saveCrops(next);
  };

  const exportZip = async (): Promise<void> => {
    if (!session) return;
    setBusy("packing zip...");
    setError(null);
    try {
      const r = await fetch(`/api/sessions/${session.id}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ crops: session.crops }),
      });
      if (!r.ok) {
        const b = (await r.json().catch(() => null)) as { error?: string } | null;
        throw new Error(b?.error ?? `HTTP ${r.status}`);
      }
      const cd = r.headers.get("Content-Disposition") ?? "";
      const m = cd.match(/filename="([^"]+)"/);
      const dlName = m ? decodeURIComponent(m[1]) : `${session.name}-cropped.zip`;
      const blob = await r.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = dlName;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const newSession = async (): Promise<void> => {
    if (!session) return;
    await fetch(`/api/sessions/${session.id}`, { method: "DELETE" }).catch(() => {});
    setSession(null);
    setEditing(null);
    setError(null);
  };

  const rename = async (): Promise<void> => {
    if (!session || !name.trim() || name === session.name) return;
    const next = name.trim().slice(0, 100);
    setSession({ ...session, name: next });
    await fetch(`/api/sessions/${session.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: next }),
    }).catch(() => {});
  };

  const images = session?.files.filter((f) => f.kind === "image") ?? [];
  const others = session?.files.filter((f) => f.kind !== "image") ?? [];
  const croppedCount = session ? Object.keys(session.crops).length : 0;
  const editingFile = editing && session ? session.files.find((f) => f.path === editing) : undefined;

  return (
    <div className="mx-auto max-w-6xl px-4 py-6">
      <header className="mb-5 flex flex-wrap items-end gap-3">
        <div>
          <h1 className="text-lg font-semibold">Dataset Cropper</h1>
          <p className="text-xs text-muted">
            upload a dataset folder, crop each image, export as zip - extract over <span className="font-mono">img/</span>
          </p>
        </div>
        <div className="ml-auto flex items-center gap-2">
          {session && (
            <>
              <input
                className="input w-44"
                value={name}
                onChange={(e) => setName(e.target.value)}
                onBlur={rename}
                onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
                aria-label="dataset name"
              />
              <span className="chip">{images.length} images</span>
              <span className="chip text-accent">{croppedCount} cropped</span>
              <span className="chip">{others.length} files</span>
              <button className="btn btn-primary" onClick={() => void exportZip()} disabled={!!busy || !images.length}>
                {busy === "packing zip..." ? "packing..." : "Export zip"}
              </button>
              <button className="btn btn-danger btn-sm" onClick={() => void newSession()} disabled={!!busy}>
                New
              </button>
            </>
          )}
        </div>
      </header>

      {error && (
        <div className="mb-4 flex items-center gap-3 rounded-md border border-danger/50 bg-danger/10 px-3 py-2 text-sm text-danger">
          <span className="flex-1">{error}</span>
          <button className="btn btn-sm" onClick={() => setError(null)}>
            dismiss
          </button>
        </div>
      )}

      {!session && !busy && booted && (
        <div className="panel flex flex-col items-center gap-4 p-10">
          <div
            className={`flex w-full max-w-xl flex-col items-center gap-3 rounded-lg border-2 border-dashed px-6 py-10 text-center ${dragOver ? "border-accent bg-accent/5" : "border-border"}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              void fromDrop(e.dataTransfer).then(doUpload);
            }}
          >
            <p className="text-sm text-muted">
              Drop the dataset <span className="font-mono">img/</span> folder or its files here
              <br />
              images + caption files, subfolders included
            </p>
            <div className="flex gap-2">
              <button className="btn" onClick={() => folderInput.current?.click()} disabled={!!busy}>
                Choose folder
              </button>
              <button className="btn" onClick={() => filesRef.current?.click()} disabled={!!busy}>
                Choose files
              </button>
            </div>
          </div>
          <label className="flex items-center gap-2">
            <span className="label">Dataset name</span>
            <input className="input w-44" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <input
            ref={setFolderInput}
            type="file"
            multiple
            hidden
            onChange={(e) => {
              fromFileInput(e.target.files);
              e.target.value = "";
            }}
          />
          <input
            ref={filesRef}
            type="file"
            multiple
            hidden
            accept="image/*,.txt,.tags"
            onChange={(e) => {
              fromFileInput(e.target.files);
              e.target.value = "";
            }}
          />
        </div>
      )}

      {busy && <p className="py-8 text-center text-sm text-muted">{busy}</p>}

      {session && !busy && (
        <>
          <div className="flex flex-wrap items-start gap-3">
            {images.map((f) => (
              <ImageCard
                key={f.path}
                session={session}
                file={f}
                crop={session.crops[f.path] ?? null}
                onOpen={() => setEditing(f.path)}
              />
            ))}
          </div>
          {others.length > 0 && (
            <details className="mt-4">
              <summary className="cursor-pointer text-xs text-muted">
                {others.length} non-image file{others.length === 1 ? "" : "s"} (passed through unchanged)
              </summary>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {others.map((f) => (
                  <span key={f.path} className="chip" title={f.path}>
                    {f.path}
                  </span>
                ))}
              </div>
            </details>
          )}
        </>
      )}

      {editingFile && editingFile.kind === "image" && editingFile.width && editingFile.height && (
        <CropEditor
          src={fileUrl(session!.id, editingFile.path)}
          srcW={editingFile.width}
          srcH={editingFile.height}
          label={editingFile.path}
          crop={session!.crops[editingFile.path] ?? null}
          aspect={aspect}
          onAspect={setAspect}
          onChange={(c) => setCropFor(editingFile.path, c)}
          onClose={() => setEditing(null)}
        />
      )}
    </div>
  );
}

function ImageCard({
  session,
  file,
  crop,
  onOpen,
}: {
  session: SessionInfo;
  file: FileEntry;
  crop: CropBox | null;
  onOpen: () => void;
}) {
  const disabled = file.broken || !file.width || !file.height;
  return (
    <button
      className="panel group relative w-36 shrink-0 overflow-hidden text-left"
      onClick={onOpen}
      disabled={disabled}
      title={disabled ? `${file.path} (unreadable - passed through unchanged)` : `crop ${file.path}`}
    >
      <div className="relative w-full overflow-hidden" style={{ aspectRatio: `${file.width ?? 1} / ${file.height ?? 1}` }}>
        <img
          src={fileUrl(session.id, file.path)}
          alt={file.path}
          loading="lazy"
          className="absolute inset-0 h-full w-full object-cover"
        />
        {crop && file.width && file.height && (
          <div
            className="pointer-events-none absolute"
            style={{
              left: `${(crop.x / file.width) * 100}%`,
              top: `${(crop.y / file.height) * 100}%`,
              width: `${(crop.w / file.width) * 100}%`,
              height: `${(crop.h / file.height) * 100}%`,
              transform: crop.angle ? `rotate(${crop.angle}deg)` : undefined,
              transformOrigin: "center",
              boxShadow: "0 0 0 9999px rgba(0,0,0,0.45)",
              outline: "1px solid var(--color-accent)",
            }}
          />
        )}
      </div>
      <div className="px-2 py-1.5">
        <div className="truncate text-xs">{file.path.split("/").pop()}</div>
        <div className="flex justify-between text-[10px] text-muted">
          <span>
            {file.width}x{file.height}
          </span>
          {file.broken ? (
            <span className="text-warn">unreadable</span>
          ) : crop ? (
            <span className="text-accent">
              {crop.w}x{crop.h}
            </span>
          ) : (
            <span>full</span>
          )}
        </div>
      </div>
    </button>
  );
}
