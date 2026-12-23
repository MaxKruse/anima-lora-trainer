import { batchSizeAdvice } from "../lib/trainGuidance";
import { NumField } from "./fields";

/** The batch size input plus dataset-size advice and a one-click apply. */
export default function BatchSizeField({
  value,
  images,
  onChange,
  onUse,
}: {
  value: string;
  images: number | null | undefined;
  onChange: (value: string) => void;
  onUse: (value: number) => void;
}) {
  const advice = batchSizeAdvice(images);
  const current = Number(value);
  const outside = advice !== null && !advice.options.includes(current);
  const needsChange = advice !== null && advice.preferred !== current;
  return (
    <div>
      <NumField label="batch size" value={value} onChange={onChange} />
      {advice && (
        <p
          className={
            "mt-1 flex flex-wrap items-center gap-2 text-xs " +
            (outside ? "text-warn" : "text-muted")
          }
        >
          <span>{advice.label}</span>
          {needsChange && (
            <button
              className="btn btn-sm"
              onClick={() => onUse(advice.preferred)}
            >
              Use {advice.preferred}
            </button>
          )}
        </p>
      )}
    </div>
  );
}
