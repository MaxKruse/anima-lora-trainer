import { api, type Dataset } from "../api";
import { groupLoras } from "../lib/loras";

export default function LorasSection({ ds }: { ds: Dataset }) {
  // groupLoras attaches each checkpoint to its final run (by <run>-stepNNNN
  // naming), so A/B/sweep outputs never duplicate or borrow a sibling's chart.
  const groups = groupLoras(ds.loras);
  if (groups.length === 0) return null;

  return (
    <div className="panel mb-3 p-3">
      <div className="label">Trained LoRAs</div>
      {groups.map((g) => (
        <div key={g.key} className="mt-2 flex items-start gap-3">
          {g.final?.chart && (
            <img
              src={api.fileUrl(ds.name, g.final.chart)}
              alt={`${g.final.name} training chart`}
              className="h-24 shrink-0 rounded border border-border"
            />
          )}
          <div className="text-xs">
            {g.final ? (
              <>
                <div className="font-mono text-sm text-fg">{g.final.name}</div>
                <div className="text-muted">
                  {g.final.size_mb} MB ·{" "}
                  {new Date(g.final.modified * 1000).toLocaleDateString()}
                  {g.final.training_type ? ` · ${g.final.training_type}` : ""}
                </div>
              </>
            ) : (
              <div className="text-muted">checkpoints only - no final model</div>
            )}
            {g.checkpoints.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {g.checkpoints.map((c) => (
                  <span key={c.file} className="chip" title={c.path}>
                    {c.name}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}
