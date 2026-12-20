import { api, type ImageEntry } from "../api";

export default function ImageGrid({
  images,
  name,
  onSelect,
}: {
  images: ImageEntry[];
  name: string;
  onSelect: (e: ImageEntry) => void;
}) {
  return (
    <div className="grid grid-cols-3 gap-2 md:grid-cols-5 xl:grid-cols-7">
      {images.map((img) => (
        <button
          key={img.path}
          onClick={() => onSelect(img)}
          className="group relative cursor-pointer overflow-hidden rounded-md border border-border bg-panel2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
          title={img.path}
          aria-label={`${img.subfolder ? `${img.subfolder}/` : ""}${img.name}${
            img.has_caption ? "" : ", no caption"
          }`}
        >
          <img
            src={api.fileUrl(name, img.path)}
            alt={img.name}
            loading="lazy"
            className="aspect-square w-full object-cover transition-opacity group-hover:opacity-80"
          />
          {!img.has_caption && (
            <span className="chip chip-danger absolute right-1 top-1 !px-1.5 !py-0">
              no caption
            </span>
          )}
          <span className="absolute bottom-0 left-0 right-0 truncate bg-bg/80 px-1 font-mono text-[10px] text-muted">
            {img.subfolder ? `${img.subfolder}/` : ""}
            {img.name}
          </span>
        </button>
      ))}
    </div>
  );
}
