import { describe, expect, test } from "bun:test";
import {
  deriveLoraName,
  isValidDatasetName,
  isValidLoraName,
} from "./naming";

describe("naming rules", () => {
  test("dataset names follow the backend charset", () => {
    expect(isValidDatasetName("trevobutevil")).toBe(true);
    expect(isValidDatasetName("my dataset_1")).toBe(true);
    expect(isValidDatasetName("bad/name")).toBe(false);
    expect(isValidDatasetName("")).toBe(false);
    expect(isValidDatasetName(".")).toBe(false);
    expect(isValidDatasetName("x".repeat(65))).toBe(false);
  });

  test("LoRA names reject path characters", () => {
    expect(isValidLoraName("Emiru-Anima")).toBe(true);
    expect(isValidLoraName("../evil")).toBe(false);
    expect(isValidLoraName("x".repeat(65))).toBe(false);
  });

  test("derived LoRA names mirror derive_lora_name", () => {
    expect(deriveLoraName("emiru", "character")).toBe("Emiru-Anima");
    expect(deriveLoraName("some_name", "style")).toBe("SomeName-Style-Anima");
    expect(deriveLoraName("trap_doms_girl", "concept")).toBe("TrapDomsGirl-Concept");
    expect(deriveLoraName("blob cg", "character")).toBe("BlobCg-Anima");
  });
});
