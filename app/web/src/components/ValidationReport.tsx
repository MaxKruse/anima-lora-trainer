import type { ValidationMarker } from "../api";
import { validationFolderLabel } from "../lib/validation";

export default function ValidationReport({
  marker,
  stale,
}: {
  marker: ValidationMarker;
  stale: boolean;
}) {
  return (
    <div className="panel mb-3 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="label">Validation</span>
        <span className="text-xs text-muted">{marker.validated_at}</span>
        <span className="chip">
          {marker.tags_covered ? "clean metadata swap enabled" : "no clean .tags"}
        </span>
        <span className="chip">batch {marker.params.batch_size}</span>
        <span className="chip">max steps {marker.params.max_steps}</span>
      </div>
      {stale && (
        <p className="mt-2 text-xs text-warn">
          {marker.fingerprint
            ? "The dataset changed since this validation - run Validate again before training."
            : "This validation predates dataset fingerprinting - run Validate again to enable training."}
        </p>
      )}
      <table className="mt-2 w-full max-w-lg text-xs">
        <thead>
          <tr className="text-left text-muted">
            <th className="py-0.5 pr-3 font-medium">folder</th>
            <th className="py-0.5 pr-3 font-medium">images</th>
            <th className="py-0.5 font-medium">captions</th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {marker.subsets.map((s) => (
            <tr key={s.folder}>
              <td className="py-0.5 pr-3">{validationFolderLabel(s.folder)}</td>
              <td className="py-0.5 pr-3">{s.images}</td>
              <td className="py-0.5">{s.captions}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {marker.warnings.length > 0 && (
        <ul className="mt-2 list-inside list-disc text-xs text-warn">
          {marker.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
