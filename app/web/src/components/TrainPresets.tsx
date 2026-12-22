import type { TrainPreset } from "../lib/train";

export default function TrainPresets({
  presets,
  selected,
  name,
  onSelect,
  onNameChange,
  onSave,
  onDelete,
}: {
  presets: TrainPreset[];
  selected: string;
  name: string;
  onSelect: (name: string) => void;
  onNameChange: (value: string) => void;
  onSave: () => void;
  onDelete: () => void;
}) {
  return (
    <div className="border-t border-border pt-3">
      <div className="label">Presets</div>
      <div className="mt-1 flex gap-2">
        <select
          className="input flex-1"
          value={selected}
          onChange={(e) => onSelect(e.target.value)}
          aria-label="Load preset"
        >
          <option value="">load preset…</option>
          {presets.map((p) => (
            <option key={p.name} value={p.name}>
              {p.name} ({p.stages.length} stage{p.stages.length > 1 ? "s" : ""}, {p.type})
            </option>
          ))}
        </select>
        <button className="btn btn-sm" onClick={onDelete} disabled={!selected}>
          Delete
        </button>
      </div>
      <div className="mt-2 flex gap-2">
        <input
          className="input flex-1"
          value={name}
          onChange={(e) => onNameChange(e.target.value)}
          aria-label="Preset name"
          placeholder="preset name - saves type, stages and advanced params"
        />
        <button className="btn btn-sm" onClick={onSave}>
          Save
        </button>
      </div>
    </div>
  );
}
