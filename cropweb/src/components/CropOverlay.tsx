"use client";

import { useRef } from "react";
import { MIN_CROP, cropCenter, normalizeCrop } from "@/lib/crop";
import type { CropBox } from "@/lib/types";

export type Aspect = "free" | "1:1" | "source";

const ratioOf = (a: Aspect, srcW: number, srcH: number): number =>
  a === "free" ? 0 : a === "1:1" ? 1 : srcW / srcH;

type Handle = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";
type DragKind = Handle | "move" | "draw" | "rot";

const HANDLES: { id: Handle; x: string; y: string; cursor: string }[] = [
  { id: "nw", x: "0%", y: "0%", cursor: "nwse-resize" },
  { id: "n", x: "50%", y: "0%", cursor: "ns-resize" },
  { id: "ne", x: "100%", y: "0%", cursor: "nesw-resize" },
  { id: "e", x: "100%", y: "50%", cursor: "ew-resize" },
  { id: "se", x: "100%", y: "100%", cursor: "nwse-resize" },
  { id: "s", x: "50%", y: "100%", cursor: "ns-resize" },
  { id: "sw", x: "0%", y: "100%", cursor: "nesw-resize" },
  { id: "w", x: "0%", y: "50%", cursor: "ew-resize" },
];

interface Props {
  /** rendered width of the <img> in CSS px - the root sits exactly over it */
  dispW: number;
  srcW: number;
  srcH: number;
  crop: CropBox | null;
  aspect: Aspect;
  onChange: (c: CropBox | null) => void;
}

/**
 * Crop editor drawn over the image. Interaction model from clipmaker's
 * CropOverlay: draw, move, 8 resize handles, a rotation handle (tilt
 * correction, clamped to +/-45 deg, straightened on export), aspect lock.
 * The crop is stored in source pixels (what sharp receives); all geometry
 * here converts to/from display px.
 */
export default function CropOverlay({ dispW, srcW, srcH, crop, aspect, onChange }: Props) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const drag = useRef<{ kind: DragKind; sx: number; sy: number; prev: CropBox | null } | null>(null);

  const s = dispW / srcW; // display px per source px

  const toSrc = (e: React.PointerEvent) => {
    const r = rootRef.current!.getBoundingClientRect();
    return { x: (e.clientX - r.left) / s, y: (e.clientY - r.top) / s };
  };

  // Express a source-frame point in the crop's own (unrotated) frame: rotate
  // it about the crop center by -angle, where the crop reads as axis-aligned.
  const toLocal = (p: { x: number; y: number }, ref: CropBox | null) => {
    if (!ref || ref.angle === 0) return p;
    const c = cropCenter(ref);
    const a = (ref.angle * Math.PI) / 180;
    const dx = p.x - c.x;
    const dy = p.y - c.y;
    return {
      x: c.x + dx * Math.cos(a) + dy * Math.sin(a),
      y: c.y - dx * Math.sin(a) + dy * Math.cos(a),
    };
  };

  const inside = (p: { x: number; y: number }, c: CropBox) =>
    p.x >= c.x && p.x <= c.x + c.w && p.y >= c.y && p.y <= c.y + c.h;

  const onDown = (e: React.PointerEvent) => {
    e.preventDefault();
    const h = (e.target as HTMLElement).dataset?.handle as DragKind | undefined;
    const pSrc = toSrc(e);
    const kind: DragKind = h ?? (crop && inside(toLocal(pSrc, crop), crop) ? "move" : "draw");
    // draw/move/rot read the source frame; the resize handles read the crop's
    // local (unrotated) frame
    const p = kind === "rot" || kind === "move" || kind === "draw" ? pSrc : toLocal(pSrc, crop);
    drag.current = { kind, sx: p.x, sy: p.y, prev: crop };
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const o = d.prev!;
    const pSrc = toSrc(e);
    const p = d.kind === "rot" || d.kind === "move" || d.kind === "draw" ? pSrc : toLocal(pSrc, o);
    const dx = p.x - d.sx;
    const dy = p.y - d.sy;

    if (d.kind === "rot") {
      // turn the crop about its center: the handle's new angle minus its rest angle
      const c = cropCenter(o);
      const rest = Math.atan2(-o.h / 2, o.w / 2);
      const ang = ((Math.atan2(p.y - c.y, p.x - c.x) - rest) * 180) / Math.PI;
      const n = normalizeCrop(srcW, srcH, { x: o.x, y: o.y, w: o.w, h: o.h, angle: ang });
      if (n) onChange(n);
      return;
    }

    let box: { x: number; y: number; w: number; h: number };
    if (d.kind === "draw") {
      let w = Math.abs(p.x - d.sx);
      let h = Math.abs(p.y - d.sy);
      const r = ratioOf(aspect, srcW, srcH);
      if (r) {
        if (w / Math.max(h, 0.001) > r) w = h * r;
        else h = w / r;
      }
      box = { x: p.x >= d.sx ? d.sx : d.sx - w, y: p.y >= d.sy ? d.sy : d.sy - h, w, h };
    } else if (d.kind === "move") {
      box = { x: o.x + dx, y: o.y + dy, w: o.w, h: o.h };
    } else {
      let { x, y, w, h } = o;
      if (d.kind === "w" || d.kind === "nw" || d.kind === "sw") {
        w = o.w - dx;
        x = o.x + dx;
      }
      if (d.kind === "e" || d.kind === "ne" || d.kind === "se") w = o.w + dx;
      if (d.kind === "n" || d.kind === "nw" || d.kind === "ne") {
        h = o.h - dy;
        y = o.y + dy;
      }
      if (d.kind === "s" || d.kind === "sw" || d.kind === "se") h = o.h + dy;
      const r = ratioOf(aspect, srcW, srcH);
      if (r > 0) {
        // re-anchor to the opposite corner/edge so the ratio holds
        if (w < 0) w = 0;
        if (h < 0) h = 0;
        if (w / Math.max(h, 0.001) > r) w = h * r;
        else h = w / r;
        if (d.kind === "nw") {
          x = o.x + o.w - w;
          y = o.y + o.h - h;
        }
        if (d.kind === "ne") {
          x = o.x;
          y = o.y + o.h - h;
        }
        if (d.kind === "sw") {
          x = o.x + o.w - w;
          y = o.y;
        }
        if (d.kind === "se") {
          x = o.x;
          y = o.y;
        }
        if (d.kind === "n" || d.kind === "s") {
          w = h * r;
          x = o.x + (o.w - w) / 2;
        }
        if (d.kind === "e" || d.kind === "w") {
          h = w / r;
          y = o.y + (o.h - h) / 2;
        }
      }
      box = { x, y, w, h };
    }
    box.w = Math.max(MIN_CROP, box.w);
    box.h = Math.max(MIN_CROP, box.h);
    // a fresh draw is axis-aligned; a move/resize keeps the crop's tilt
    const n = normalizeCrop(srcW, srcH, { ...box, angle: d.kind === "draw" ? 0 : o.angle });
    if (n) onChange(n);
  };

  const onUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.kind !== "draw") return;
    // a tiny draw is a click: keep the old crop, or plant a minimum box
    const p = toSrc(e);
    if (Math.abs(p.x - d.sx) < 3 && Math.abs(p.y - d.sy) < 3) {
      if (d.prev) onChange(d.prev);
      else {
        const n = normalizeCrop(srcW, srcH, { x: d.sx, y: d.sy, w: MIN_CROP, h: MIN_CROP, angle: 0 });
        if (n) onChange(n);
      }
    }
  };

  // a lost pointer capture (cancelled touch) must not leave a stale drag live
  const onCancel = () => {
    drag.current = null;
  };

  const cs = (v: number) => `${v * s}px`;

  return (
    <div
      ref={rootRef}
      className="absolute inset-0 z-10 cursor-crosshair touch-none select-none"
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerCancel={onCancel}
      onLostPointerCapture={onCancel}
    >
      {crop && (
        <div
          className="absolute"
          style={{
            left: cs(crop.x),
            top: cs(crop.y),
            width: cs(crop.w),
            height: cs(crop.h),
            transform: `rotate(${crop.angle}deg)`,
            transformOrigin: "center",
            boxShadow: "0 0 0 9999px rgba(0,0,0,0.55)",
            outline: "1px solid var(--color-accent)",
            cursor: "move",
          }}
        >
          {HANDLES.map((h) => (
            <div
              key={h.id}
              data-handle={h.id}
              className="absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-[2px] border border-black/40 bg-accent"
              style={{ left: h.x, top: h.y, cursor: h.cursor }}
            />
          ))}
          {/* Rotation handle, just outside the NE corner: grab and drag to
           * tilt the crop about its center. */}
          <div
            data-handle="rot"
            title="drag to rotate"
            className="absolute h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-black/40 bg-accent"
            style={{ left: "calc(100% + 12px)", top: "-12px", cursor: "grab" }}
          />
        </div>
      )}
    </div>
  );
}
