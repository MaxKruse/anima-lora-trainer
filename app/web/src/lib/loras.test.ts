import { describe, expect, test } from "bun:test";
import type { Lora } from "../api";
import { groupLoras } from "./loras";

const lora = (name: string, checkpoint = false): Lora => ({
  name,
  file: `${name}.safetensors`,
  path: `out/${name}.safetensors`,
  chart: null,
  config: null,
  training_type: null,
  is_checkpoint: checkpoint,
  size_mb: 1,
  modified: 1,
});

describe("groupLoras", () => {
  test("keeps checkpoints with their own run", () => {
    const groups = groupLoras([
      lora("A"),
      lora("A-step00000100", true),
      lora("B"),
      lora("B-step00000200", true),
    ]);
    expect(groups).toHaveLength(2);
    expect(groups[0].final?.name).toBe("A");
    expect(groups[0].checkpoints.map((l) => l.name)).toEqual(["A-step00000100"]);
    expect(groups[1].final?.name).toBe("B");
    expect(groups[1].checkpoints.map((l) => l.name)).toEqual(["B-step00000200"]);
  });

  test("renders checkpoint-only runs instead of dropping them", () => {
    const groups = groupLoras([lora("orphan-step00000100", true)]);
    expect(groups).toHaveLength(1);
    expect(groups[0].final).toBeNull();
    expect(groups[0].checkpoints).toHaveLength(1);
  });
});
