/** Shared between client and server - keep node-free. */

/** Crop in source pixels. x/y/w/h are the axis-aligned base box; angle is a
 * rotation about the box center in degrees (0 = axis-aligned, positive =
 * clockwise). The export straightens it: output is the crop content at 0°,
 * sized w x h. */
export interface CropBox {
  x: number;
  y: number;
  w: number;
  h: number;
  angle: number;
}

/** relPath -> crop; null/absent = full frame (file passes through unchanged). */
export type CropMap = Record<string, CropBox | null>;

const IMAGE_EXTS: Record<string, true> = {
  ".jpg": true,
  ".jpeg": true,
  ".png": true,
  ".webp": true,
  ".avif": true,
  ".gif": true,
  ".bmp": true,
  ".tif": true,
  ".tiff": true,
};

export function isImagePath(p: string): boolean {
  const dot = p.lastIndexOf(".");
  if (dot < 0) return false;
  return Boolean(IMAGE_EXTS[p.slice(dot).toLowerCase()]);
}

export interface FileEntry {
  /** posix path relative to the session root, e.g. "outfit-a/001.jpg" */
  path: string;
  kind: "image" | "other";
  size: number;
  /** display dimensions (EXIF orientation applied), null when unreadable */
  width: number | null;
  height: number | null;
  /** image file that could not be decoded; passed through, not croppable */
  broken?: boolean;
}

export interface SessionInfo {
  id: string;
  name: string;
  createdAt: number;
  updatedAt: number;
  files: FileEntry[];
  crops: CropMap;
}
