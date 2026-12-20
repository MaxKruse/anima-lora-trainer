import type { Dataset } from "../api";
import { validationStatus } from "../lib/validation";

export default function ValidationChip({
  dataset,
}: {
  dataset: Pick<
    Dataset,
    "validated" | "validation_stale" | "validation" | "validation_stale_reason"
  >;
}) {
  const status = validationStatus(dataset);
  return (
    <span
      className={
        "chip shrink-0 " + (status.tone === "ok" ? "chip-ok" : "chip-warn")
      }
      title={status.title}
    >
      {status.label}
    </span>
  );
}
