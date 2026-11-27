import { createWriteStream } from "node:fs";
import path from "node:path";
import yazl from "yazl";
import sharp from "sharp";
import type { Metadata } from "sharp";
import { cropBBox, isFullFrame, normalizeCrop } from "./crop";
import type { CropMap, FileEntry } from "./types";

/**
 * Formats sharp can crop AND re-encode. Others (.gif/.bmp/.tif/.tiff) pass
 * through untouched - a crop set on them is rejected by buildZip, because
 * silently shipping an uncropped file would corrupt the dataset pairing.
 */
const CROPPABLE_EXTS: Record<string, true> = { ".jpg": true, ".jpeg": true, ".png": true, ".webp": true, ".avif": true };
/** Re-encode JPEG at 90: visually lossless for training art, keeps files sane. */
const JPEG_QUALITY = 90;

export class ExportError extends Error {
  constructor(msg: string) {
    super(msg);
    this.name = "ExportError";
  }
}

/**
 * Display dimensions of an image (EXIF orientation applied - what the browser
 * shows). null when the file cannot be decoded.
 */
export async function imageMeta(
  absPath: string,
): Promise<{ width: number; height: number; broken?: boolean }> {
  let m: Metadata;
  try {
    m = await sharp(absPath).metadata();
  } catch {
    return { width: 0, height: 0, broken: true };
  }
  // sharp reports EXIF orientation as a number (5-8 swap the display axes)
  // or, depending on version, as the string name
  const o = m.orientation;
  const swap =
    o === 5 || o === 6 || o === 7 || o === 8 ||
    ["right-top", "left-bottom", "right-bottom", "left-top"].includes(o == null ? "" : String(o));
  return {
    width: swap ? (m.height ?? 0) : (m.width ?? 0),
    height: swap ? (m.width ?? 0) : (m.height ?? 0),
  };
}

function encodeTo(s: sharp.Sharp, ext: string): sharp.Sharp {
  switch (ext) {
    case ".jpg":
    case ".jpeg":
      return s.jpeg({ quality: JPEG_QUALITY });
    case ".png":
      return s.png();
    case ".webp":
      return s.webp({ quality: JPEG_QUALITY });
    case ".avif":
      return s.avif({ quality: JPEG_QUALITY });
    default:
      throw new ExportError(`cropping ${ext} files is not supported (use jpg/jpeg/png/webp/avif)`);
  }
}

export interface BuildResult {
  total: number;
  cropped: number;
}

/**
 * Assemble the export zip into `out`. Every uploaded file becomes one entry at
 * its relative path, so the zip extracts 1:1 over a dataset `img/` folder.
 * Cropped images are re-encoded in their own format; all other files are
 * added from disk byte-identical.
 *
 * The zip is written to a file first (entries are built before the stream
 * starts) so the HTTP response can carry a Content-Length and a failed
 * build never produces a half-zip download.
 */
export async function buildZip(
  dir: string,
  files: FileEntry[],
  crops: CropMap,
  out: string,
): Promise<BuildResult> {
  // @types/yazl still describes the v2 shape; yazl 3's ZipFile IS the output
  // stream (a Transform), which we pipe below
  const zip = new yazl.ZipFile();
  const errors: Error[] = [];
  zip.on("error", (e) => errors.push(e instanceof Error ? e : new Error(String(e))));

  const sorted = [...files].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  let cropped = 0;
  for (const f of sorted) {
    const abs = path.join(dir, f.path);
    const box = f.kind === "image" && f.width && f.height && crops[f.path]
      ? normalizeCrop(f.width, f.height, crops[f.path]!)
      : null;
    if (box && !isFullFrame(box, f.width!, f.height!)) {
      const ext = path.extname(f.path).toLowerCase();
      if (!CROPPABLE_EXTS[ext]) {
        throw new ExportError(`${f.path}: ${ext} cannot be cropped in place`);
      }
      // rotate() applies EXIF orientation first, so crop coords (display
      // space, what the user sees) land on the right pixels; the output is
      // orientation-free, which is what the training pipeline wants.
      // A tilted crop is straightened, not exported tilted (clipmaker's
      // recipe): extract the crop's axis-aligned bbox, rotate it about the
      // crop center by -angle (the canvas expands around the center), then
      // extract the centered w x h - at angle 0 this is a plain extract.
      let s = sharp(abs).rotate();
      if (box.angle === 0) {
        s = s.extract({ left: box.x, top: box.y, width: box.w, height: box.h });
      } else {
        // rotate() expands the canvas around the center, but metadata() on a
        // pending chain reports the SOURCE dims - compute the rotated size
        // ourselves (same ceil as the crop model; libvips matches within 1px,
        // the clamped centering absorbs it)
        const bb = cropBBox(box);
        const a = (Math.abs(box.angle) * Math.PI) / 180;
        const rw = Math.ceil(bb.w * Math.cos(a) + bb.h * Math.sin(a));
        const rh = Math.ceil(bb.w * Math.sin(a) + bb.h * Math.cos(a));
        const rot = s
          .extract({ left: bb.x, top: bb.y, width: bb.w, height: bb.h })
          .rotate(-box.angle);
        const left = Math.max(0, Math.min(rw - box.w, Math.floor((rw - box.w) / 2)));
        const top = Math.max(0, Math.min(rh - box.h, Math.floor((rh - box.h) / 2)));
        s = rot.extract({ left, top, width: box.w, height: box.h });
      }
      const buf = await encodeTo(s, ext).toBuffer();
      zip.addBuffer(buf, f.path);
      cropped++;
    } else {
      zip.addFile(abs, f.path);
    }
  }

  const output = createWriteStream(out);
  zip.outputStream.pipe(output);
  zip.end();
  const done = Promise.withResolvers<void>();
  output.on("close", done.resolve);
  output.on("error", done.reject);
  await done.promise;
  if (errors.length) throw errors[0];
  return { total: sorted.length, cropped };
}
