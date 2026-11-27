"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import CropOverlay, { type Aspect } from "./CropOverlay";
import type { CropBox } from "@/lib/types";

interface Props {
  src: string;
  srcW: number;
  srcH: number;
  label: string;
  crop: CropBox | null;
  aspect: Aspect;
  onAspect: (a: Aspect) => void;
  onChange: (c: CropBox | null) => void;
  onClose: () => void;
}

/**
 * Full-screen crop editor. The <img> renders at its natural aspect ratio
 * (max-constrained); the wrapper shrink-wraps it so the overlay's box is
 * exactly the image - no stage/frame offset math.
 */
export default function CropEditor({ src, srcW, srcH, label, crop, aspect, onAspect, onChange, onClose }: Props) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [dispW, setDispW] = useState(0);

  useLayoutEffect(() => {
    const img = imgRef.current;
    if (!img) return;
    const measure = () => setDispW(img.getBoundingClientRect().width);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(img);
    return () => ro.disconnect();
  }, [src]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="panel flex max-h-full w-[min(94vw,1080px)] flex-col overflow-hidden">
        <div className="flex items-center gap-3 border-b border-border px-3 py-2">
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-medium">{label}</div>
            <div className="font-mono text-[11px] text-muted">
              {crop ? (
                <>
                  crop <span className="text-accent">{crop.w}x{crop.h}</span> at {crop.x},{crop.y}
                  {crop.angle ? <span className="text-accent"> @ {crop.angle > 0 ? "+" : ""}{crop.angle}°</span> : null} /
                </>
              ) : (
                "no crop - exports unchanged"
              )}{" "}
              {srcW}x{srcH}
            </div>
          </div>
          <label className="flex items-center gap-1.5">
            <span className="label">Aspect</span>
            <select className="input" value={aspect} onChange={(e) => onAspect(e.target.value as Aspect)}>
              <option value="free">free</option>
              <option value="1:1">1:1</option>
              <option value="source">source</option>
            </select>
          </label>
          <button className="btn btn-sm" onClick={() => onChange(null)} disabled={!crop}>
            Reset
          </button>
          <button className="btn btn-primary btn-sm" onClick={onClose}>
            Done
          </button>
        </div>
        <div className="flex min-h-0 flex-1 items-center justify-center bg-bg p-4">
          <div className="relative">
            <img
              ref={imgRef}
              src={src}
              alt={label}
              draggable={false}
              className="block max-h-[70vh] max-w-full select-none"
            />
            {dispW > 0 && (
              <CropOverlay
                dispW={dispW}
                srcW={srcW}
                srcH={srcH}
                crop={crop}
                aspect={aspect}
                onChange={onChange}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
