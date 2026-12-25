import type { Dataset } from "../api";
import { deriveLoraName } from "../lib/naming";
import type { TrainType } from "../lib/train";
import { staleReasonText } from "../lib/validation";
import BatchSizeField from "./BatchSizeField";
import { SelectField } from "./fields";

const TRAIN_TYPES: TrainType[] = ["character", "style", "concept"];

/** Dataset, type, LoRA name and batch size inputs of the Train page. */
export default function TrainPlanFields({
  datasets,
  dataset,
  selected,
  type,
  name,
  nameId,
  batchSize,
  stageCount,
  onDatasetChange,
  onTypeChange,
  onNameChange,
  onBatchSizeChange,
  onUseBatchSize,
  onOpenDataset,
}: {
  datasets: Dataset[];
  dataset: string;
  selected: Dataset | undefined;
  type: TrainType;
  name: string;
  nameId: string;
  batchSize: string;
  stageCount: number;
  onDatasetChange: (name: string) => void;
  onTypeChange: (type: TrainType) => void;
  onNameChange: (name: string) => void;
  onBatchSizeChange: (value: string) => void;
  onUseBatchSize: (value: number) => void;
  onOpenDataset: (name: string) => void;
}) {
  const effectiveName =
    name.trim() || (dataset ? deriveLoraName(dataset, type) : "");
  return (
    <>
      <div>
        <SelectField
          label="Dataset"
          value={dataset}
          options={datasets.map((d) => ({
            value: d.name,
            label: `${d.name} (${d.images} images${
              d.validated ? "" : " - NOT validated"
            })`,
          }))}
          onChange={onDatasetChange}
        />
        {selected && !selected.validated && (
          <p className="mt-1 flex flex-wrap items-center gap-2 text-xs text-warn">
            <span>
              {selected.validation_stale
                ? staleReasonText(selected)
                : "This dataset has not been validated - run Validate before training."}
            </span>
            <button className="btn btn-sm" onClick={() => onOpenDataset(dataset)}>
              Open dataset to validate
            </button>
          </p>
        )}
      </div>

      <div>
        <div className="label">Type</div>
        <div className="mt-1 flex gap-2">
          {TRAIN_TYPES.map((t) => (
            <button
              key={t}
              className={"btn btn-sm" + (type === t ? " btn-primary" : "")}
              onClick={() => onTypeChange(t)}
              aria-pressed={type === t}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      <div>
        <label className="label block" htmlFor={nameId}>
          LoRA name (default: derived from dataset + type)
        </label>
        <input
          id={nameId}
          className="input mt-1 w-full"
          value={name}
          onChange={(e) => onNameChange(e.target.value)}
          placeholder="derived from dataset + type"
          maxLength={64}
        />
        <p className="mt-1 text-xs text-muted">
          if set: letters, digits, _ and - only, up to 64 characters
          {effectiveName && (
            <>
              {" "}
              · saves as{" "}
              <code className="font-mono">
                out/{effectiveName}.safetensors
                {stageCount > 1
                  ? ` (earlier stages: _stage1 ... _stage${stageCount - 1})`
                  : ""}
              </code>
            </>
          )}
        </p>
      </div>

      <BatchSizeField
        value={batchSize}
        images={selected?.images}
        onChange={onBatchSizeChange}
        onUse={onUseBatchSize}
      />
    </>
  );
}
